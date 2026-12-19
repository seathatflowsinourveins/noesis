"""Fail-closed TradingView Pine v6 alert bridge (Pydantic v2, semi_auto_confirmed=False)."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import stat
import sys
import threading
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast, get_args
from zoneinfo import ZoneInfo

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None  # type: ignore[assignment]

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from tier0_sota import engine as _eng
from tier0_sota import risk as _risk
from tier0_sota.live import ranking_contract as _rc
from tier0_sota.live.stage_manifest import is_valid_sha256_hex as _is_valid_sha256_hex

DEFAULT_MANIFEST_DIR = (
    Path(
        os.environ.get("TIER0_DATA_ROOT")
        or ("Z:/sota-data" if os.name == "nt" else str(Path.home() / "sota-data"))
    )
    / "manifests"
)
DEFAULT_STAGED_PATH = DEFAULT_MANIFEST_DIR / "staged_tv_presets.json"
DEFAULT_PACK_STAGED_PATH = DEFAULT_MANIFEST_DIR / "tv_sota_pack" / "staged_tv_presets.json"
DEFAULT_WATCHLIST_PATH = DEFAULT_MANIFEST_DIR / "live_watchlist_manifest.json"
DEFAULT_MOVERS_PATH = DEFAULT_MANIFEST_DIR / "live_whole_market_movers_manifest.json"
FORBIDDEN_ENDPOINT_MARKERS = ("4001", "7496", "8798", "8796", "9223")
FORBIDDEN_LIVE_PORTS: frozenset[int] = frozenset(int(p) for p in FORBIDDEN_ENDPOINT_MARKERS)
_MIN_FORBIDDEN_PORT = min(FORBIDDEN_LIVE_PORTS)
_MAX_FORBIDDEN_PORT = max(FORBIDDEN_LIVE_PORTS)
_PORT_ALT = "|".join(re.escape(port) for port in FORBIDDEN_ENDPOINT_MARKERS)
_LIVE_ALPACA_RE = re.compile(r"(?<![a-z0-9-])(?:api|live)\.alpaca\.markets(?![a-z0-9-])")
_DECIMAL_STRING_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}\.\d+(?:z|[+-]\d{2}:?\d{2})?\b")
_UUID_TOKEN_RE = re.compile(
    r"(?<![0-9a-z:])[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![0-9a-z])"
)
_HEX_DIGEST_TOKEN_RE = re.compile(
    r"(?<![0-9a-z:])(?=[0-9a-f]{16,64}(?![0-9a-z]))(?=[0-9a-f]*[a-f])[0-9a-f]{16,64}"
)
_HEX_ALERT_ID_RE = re.compile(
    r"^(?:[0-9a-f]{16,64}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$",
    re.IGNORECASE,
)
_FRACTIONAL_DECIMAL_TOKEN_RE = re.compile(r"(?<![0-9a-z:.])\d+\.(?:0*[1-9]\d*)(?![0-9a-z.])")
_FORBIDDEN_PORT_RE = re.compile(r"(?<!\d)(?:" + _PORT_ALT + r")(?!\d)")
_COLON_PORT_RE = re.compile(r":(?:" + _PORT_ALT + r")(?:\.0+)?(?![0-9])")
_LABELED_PORT_RE = re.compile(
    r"(?<![a-z0-9])(?:--?)?(?:"
    r"(?:port|cdp|endpoint|host|gateway|broker|relay|socket|listen|bind)(?:[_\-.]?(?:port|num|id))?[\s:=_-]+"
    r"|(?:port|cdp|live|endpoint)[_-]?"
    r")(?:" + _PORT_ALT + r")(?:\.0+)?(?![0-9])"
)
_ENDPOINT_KEY_RE = re.compile(
    r"(?:^|[_\-.])(?:port|ports|endpoint|endpoints|host|hosts|url|urls|uri|uris|"
    r"cdp|broker|gateway|socket|addr|address|target|proxy|relay|webhook|server|listen|bind)"
    r"(?:$|[_\-.]|\d)",
    re.IGNORECASE,
)
_ENDPOINT_KEY_EXEMPT_PRICE_KEYS: frozenset[str] = frozenset({"reconcile_target_price"})
_REFUSE_LIVE_ENDPOINT_MSG = "Refused live broker endpoint or port marker in alert payload"
MAX_INPUT_AGE_MS = 15 * 60_000

_Archetype = Literal[
    "EARLY_EP_MOMENTUM_BURST",
    "VCP_BREAKOUT",
    "VCP_COIL",
    "PEAD_DRIFT",
    "PARABOLIC_TOP",
    "EXTREME_REVERSAL",
    "EXHAUSTION_HAMMER",
    "CRASH_ALIGNMENT",
    "HIDDEN_VOL_ACCUM",
    "PEAK_REVERSAL",
]
_ScriptKind = Literal["indicator", "strategy"]
_VenueProfile = Literal[
    "IBKR_PAPER_4002",
    "ALPACA_PAPER_200",
    "ALPACA_PAPER_1000",
    "IBKR_LIVE_3000",
    "ALPACA_LIVE_PRO_LINE_1000",
    "ALPACA_LIVE_ELITE_SMART_ROUTER",
]
_LIVE_VENUE_PROFILES: frozenset[str] = frozenset(
    {
        "IBKR_LIVE_3000",
        "ALPACA_LIVE_PRO_LINE_1000",
        "ALPACA_LIVE_ELITE_SMART_ROUTER",
    }
)
_PAPER_VENUE_PROFILES: frozenset[str] = frozenset(
    {
        "IBKR_PAPER_4002",
        "ALPACA_PAPER_200",
        "ALPACA_PAPER_1000",
    }
)
_NY_TZ = ZoneInfo("America/New_York")
_TV_CLIENT_ORDER_RE = re.compile(r"^noesis-tv-([0-9a-f]{16})$", re.IGNORECASE)
_HEX_ALERT_ID_RE = re.compile(r"^[0-9a-f]{16}$", re.IGNORECASE)
_ARCHIVE_STALE_AGE_HOURS = 18.0
_EXECUTED_STATUS_TOKENS: frozenset[str] = frozenset(
    {"EXECUTED", "FILLED", "SUBMITTED", "CONFIRMED", "CLOSED", "ACTIVE", "ACCEPTED"}
)
_SESSION_EXEC_MECHANISM: dict[str, str] = {
    "RTH": "NATIVE_BROKER_STOP_MARKET_RATCHET",
    "PRE_MARKET": "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT",
    "AFTER_HOURS": "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT",
    "OVERNIGHT": "SYNTHETIC_BOATS_COLLARED_LIMIT",
}
_VALID_SESSIONS_24X5: frozenset[str] = frozenset({"PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"})
_ELIGIBLE_ALPACA_TIF: frozenset[str] = frozenset({"DAY", "GTC"})
_SESSION_PROTECTIVE_MECHANISM: dict[str, str] = {
    "RTH": "GTC_NATIVE_STOP_RATCHET",
    "PRE_MARKET": "SUPERVISED_STOP_COLLARED_DAY_LIMIT",
    "AFTER_HOURS": "SUPERVISED_STOP_COLLARED_DAY_LIMIT",
    "OVERNIGHT": "SUPERVISED_STOP_COLLARED_DAY_LIMIT",
}
_IntakeSource = Literal["tradingview_pine_v6", "alpaca_sip", "alpaca_boats"]
_Source = Literal[
    "tradingview_pine_v6",
    "prewall_lake",
    "alpaca_sip",
    "alpaca_boats",
    "alpaca_overnight",
    "alpaca_sip_boats_overnight",
    "alpaca_screener",
    "finra_trf_exchange_d",
    "ibkr_paper_4002",
    "nautilus_trader",
]

_DUCKDB_BASE_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS tv_staged_presets ("
    "alert_id VARCHAR PRIMARY KEY, symbol VARCHAR, side VARCHAR, qty INTEGER, "
    "venue VARCHAR, session VARCHAR, order_type VARCHAR, trigger_price DOUBLE, "
    "stop_price DOUBLE, limit_collar_bps DOUBLE, trailing_schedule VARCHAR, "
    "semi_auto_confirmed BOOLEAN, data_source VARCHAR, source VARCHAR, "
    "staged_at_utc VARCHAR)"
)
_DUCKDB_ALTER_STMTS: tuple[str, ...] = (
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS setup_archetype VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS macro_regime INTEGER",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS rvol DOUBLE",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS darkpool_trf_ratio DOUBLE",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS hidden_volume_ratio DOUBLE",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS vol_buildup_ratio DOUBLE",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS unusual_volume_buildup BOOLEAN",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS peak_confirmed BOOLEAN",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS pair_symbol VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS action_gate VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS reverse_short_mode VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS script_kind VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS order_preset_id VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS venue_profile VARCHAR",
    "ALTER TABLE tv_staged_presets ADD COLUMN IF NOT EXISTS status VARCHAR",
)
_DUCKDB_INSERT_SQL = (
    "INSERT OR REPLACE INTO tv_staged_presets ("
    "alert_id, symbol, side, qty, venue, session, order_type, trigger_price, "
    "stop_price, limit_collar_bps, trailing_schedule, semi_auto_confirmed, "
    "data_source, source, staged_at_utc, setup_archetype, macro_regime, rvol, "
    "darkpool_trf_ratio, hidden_volume_ratio, vol_buildup_ratio, "
    "unusual_volume_buildup, peak_confirmed, pair_symbol, action_gate, "
    "reverse_short_mode, script_kind, order_preset_id, venue_profile, status) VALUES ("
    "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_DUCKDB_CONTRACTS_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS tv_staged_preset_contracts ("
    "alert_id VARCHAR PRIMARY KEY, contract_schema_version VARCHAR, input_form VARCHAR, "
    "venue VARCHAR, venue_profile VARCHAR, session VARCHAR, execution_mechanism VARCHAR, "
    "protective_order_mechanism VARCHAR, broker_entry_order_json VARCHAR, "
    "broker_protective_order_json VARCHAR, market_data_source_policy_json VARCHAR, "
    "contract_json VARCHAR, updated_at_utc VARCHAR)"
)
_DUCKDB_CONTRACTS_INSERT_SQL = (
    "INSERT OR REPLACE INTO tv_staged_preset_contracts ("
    "alert_id, contract_schema_version, input_form, venue, venue_profile, session, "
    "execution_mechanism, protective_order_mechanism, broker_entry_order_json, "
    "broker_protective_order_json, market_data_source_policy_json, contract_json, "
    "updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_CONTRACT_SCHEMA_VERSION = "tier0.staged-preset-contract.v1"
_ALPACA_OTO_MIN_STOP_DISTANCE = Decimal("0.01")
# Matches tier0_sota.live.paper_farm.RTH_ENTRY_COLLAR_PCT (5 bps).
_RTH_ENTRY_COLLAR_PCT = Decimal("0.0005")
_STAGED_DERIVED_BROKER_FIELDS: frozenset[str] = frozenset(
    {
        "broker_entry_order",
        "protective_order_mechanism",
        "broker_protective_order",
        "market_data_source_policy",
    }
)
_STAGED_LOCK_ATTEMPTS = 60  # merit.exclusive_file_lock backs off to 0.5 s: about 29 s
_STAGED_PATH_LOCKS_GUARD = threading.Lock()
_STAGED_PATH_LOCKS: dict[Path, threading.RLock] = {}
_STAGED_LOCK_LOCAL = threading.local()


def _get_staged_path_rlock(lock_path: Path) -> threading.RLock:
    with _STAGED_PATH_LOCKS_GUARD:
        lock = _STAGED_PATH_LOCKS.get(lock_path)
        if lock is None:
            lock = threading.RLock()
            _STAGED_PATH_LOCKS[lock_path] = lock
        return lock


class TvAlertV1(BaseModel):
    """Strict Pydantic v2 contract for tier0.tv-alert.v1 webhook payloads."""

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_null_optional_fields(cls, value: Any) -> Any:
        """Refuse explicit null values on wire fields to match schema_v1.json."""
        if not isinstance(value, Mapping):
            return value
        null_keys = [str(k) for k, v in value.items() if v is None and str(k) in cls.model_fields]
        if null_keys:
            joined = ", ".join(sorted(null_keys))
            raise ValueError(f"Explicit null is not allowed in TvAlertV1 payload fields: {joined}")
        return value

    @model_validator(mode="before")
    @classmethod
    def _accept_staged_derived_broker_fields(cls, value: Any) -> Any:
        """Allow persisted staged v1 rows (with alert_id) to carry derived broker metadata."""
        if not isinstance(value, Mapping):
            return value
        if not any(k in value for k in _STAGED_DERIVED_BROKER_FIELDS):
            return value
        aid = value.get("alert_id")
        if not isinstance(aid, str) or not _HEX_ALERT_ID_RE.match(aid.strip()):
            return value
        cleaned = dict(value)
        for key in _STAGED_DERIVED_BROKER_FIELDS:
            if key not in cleaned:
                continue
            raw_val = cleaned[key]
            if key == "protective_order_mechanism":
                if not isinstance(raw_val, str) or not raw_val.strip():
                    raise ValueError(
                        "protective_order_mechanism must be a non-empty string on staged v1 rows"
                    )
            elif not isinstance(raw_val, Mapping):
                raise ValueError(f"{key} must be a mapping on staged v1 rows")
            cleaned.pop(key)
        return cleaned

    alert_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{16}$")
    schema_version: Literal["tier0.tv-alert.v1"]
    symbol: str = Field(min_length=1, max_length=16)
    ts_utc_ms: StrictInt = Field(ge=0)
    bar_confirmed: Literal[True]
    side: Literal["BUY", "SELL"]
    qty: Literal[1]
    venue: Literal["IBKR", "ALPACA"] | None = None
    venue_profile: _VenueProfile | None = None
    session: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"]
    order_type: Literal["STOP_MARKET", "STOP_LIMIT"]
    trigger_price: Decimal = Field(gt=0, lt=Decimal("1e9"))
    stop_price: Decimal = Field(gt=0, lt=Decimal("1e9"))
    stop_distance_pct: float | None = Field(default=None, ge=0.0, le=0.02)
    limit_collar_bps: Decimal = Field(ge=0, le=100)
    trailing_schedule: Literal["tight_near_lossless", "baseline", "wide_natr_adaptive"]
    natr_pct: Decimal = Field(gt=0, le=Decimal("1"))
    auto_reverse: StrictBool
    auto_reentry: StrictBool
    reentry_cooldown_secs: StrictInt = Field(ge=60, le=86400)
    strategy_id: str = Field(min_length=1)
    semi_auto_confirmed: Literal[False] | None = None
    staged_at_utc: datetime | None = None
    shortable: StrictBool | None = None
    easy_to_borrow: StrictBool | None = None
    setup_archetype: _Archetype | None = None
    macro_regime: Literal[-1, 0, 1] | None = None
    rvol: float | None = Field(default=None, ge=0.0)
    darkpool_trf_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    hidden_volume_ratio: float | None = Field(default=None, ge=0.0)
    vol_buildup_ratio: float | None = Field(default=None, ge=0.0)
    unusual_volume_buildup: StrictBool | None = None
    peak_confirmed: StrictBool | None = None
    is_leveraged_or_inverse: StrictBool | None = None
    pair_symbol: str | None = Field(default=None, min_length=1, max_length=16)
    script_kind: _ScriptKind | None = None
    order_preset_id: str | None = Field(default=None, min_length=1, max_length=64)
    data_source: _Source | None = None
    calibrated_category: str | None = Field(default=None, min_length=1, max_length=64)
    min_trailing_pct: float | None = Field(default=None, gt=0.0, le=0.20)
    technical_alignment_score: float | None = Field(default=None, ge=0.0, le=100.0)
    execution_mechanism: str | None = Field(default=None, min_length=1, max_length=64)
    auto_reverse_policy: str | None = Field(default=None, min_length=1, max_length=64)
    r_lock_levels: dict[str, Any] | None = None
    session_order_presets: dict[str, dict[str, Any]] | None = None
    momentum_trigger_reason: dict[str, Any] | None = None

    @field_validator("qty", mode="before")
    @classmethod
    def _require_integer_qty(cls, value: Any) -> Any:
        if type(value) is not int:
            raise ValueError("qty must be the integer 1")
        return value

    @field_validator("bar_confirmed", "semi_auto_confirmed", mode="before")
    @classmethod
    def _require_boolean_flag(cls, value: Any) -> Any:
        if not isinstance(value, bool):
            raise ValueError("confirmation flag must be boolean")
        return value

    @field_validator("trigger_price", "stop_price", "natr_pct", "limit_collar_bps", mode="before")
    @classmethod
    def _reject_bool(cls, v: Any) -> Any:
        return _preflight_numeric_token(v, label="numeric alert field", allow_zero=True)

    @field_validator(
        "stop_distance_pct",
        "rvol",
        "darkpool_trf_ratio",
        "hidden_volume_ratio",
        "vol_buildup_ratio",
        "min_trailing_pct",
        "technical_alignment_score",
        mode="before",
    )
    @classmethod
    def _reject_bool_optional_float(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("numeric alert field must not be bool")
        return v

    @field_validator("symbol", mode="before")
    @classmethod
    def _clean_symbol(cls, v: Any) -> str:
        s = str(v).strip().upper()
        if not s or not s.replace(".", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid symbol: {v!r}")
        return s

    @field_validator("order_preset_id", mode="before")
    @classmethod
    def _clean_order_preset_id(cls, v: Any) -> Any:
        if v is None:
            return None
        s = str(v).strip()
        if not s:
            raise ValueError("order_preset_id must not be blank")
        return s


TV_DISPLAY_ALERT_SCHEMA_VERSION = "tier0.tv-display-alert.v1"
_DisplayAlertSignal = Literal[
    "PURE_UPSTREAM_EARLY_IGNITION_LONG",
    "PURE_UPSTREAM_EARLY_IGNITION_SHORT",
    "PURE_UPSTREAM_CHASE_EXHAUSTION_WARN",
]
_DISPLAY_SIGNAL_EXPECTED_SIDE: dict[str, str] = {
    "PURE_UPSTREAM_EARLY_IGNITION_LONG": "BUY",
    "PURE_UPSTREAM_EARLY_IGNITION_SHORT": "SELL",
    "PURE_UPSTREAM_CHASE_EXHAUSTION_WARN": "NONE",
}


class TvDisplayAlertV1(BaseModel):
    """Strict fail-closed read-only contract for tier0.tv-display-alert.v1 display alerts.

    Matches the 3 confirmed-bar `alertcondition()` payloads emitted by
    `pine/pure_upstream/tier0_pure_upstream_sota_24x5.pine`. Strictly non-executing and
    non-stageable (`paper_only=True`, `semi_auto_confirmed=False`, `order_eligible=False`).
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _reject_explicit_null_fields(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        null_keys = [str(k) for k, v in value.items() if v is None and str(k) in cls.model_fields]
        if null_keys:
            joined = ", ".join(sorted(null_keys))
            raise ValueError(
                f"Explicit null is not allowed in TvDisplayAlertV1 payload fields: {joined}"
            )
        return value

    schema_version: Literal["tier0.tv-display-alert.v1"]
    signal: _DisplayAlertSignal
    symbol: str = Field(min_length=1, max_length=16)
    bar_confirmed: Literal[True]
    side: Literal["BUY", "SELL", "NONE"]
    trigger_price: Decimal = Field(gt=0, lt=Decimal("1e9"))
    qty: Literal[1]
    paper_only: Literal[True]
    semi_auto_confirmed: Literal[False]
    order_eligible: Literal[False]
    data_source: Literal["tradingview_pine_v6"]

    @field_validator("qty", mode="before")
    @classmethod
    def _require_integer_qty(cls, value: Any) -> Any:
        if type(value) is not int:
            raise ValueError("qty must be the integer 1")
        return value

    @field_validator(
        "bar_confirmed",
        "paper_only",
        "semi_auto_confirmed",
        "order_eligible",
        mode="before",
    )
    @classmethod
    def _require_strict_bool(cls, value: Any) -> Any:
        if type(value) is not bool:
            raise ValueError("display alert safety flag must be a strict boolean")
        return value

    @field_validator("trigger_price", mode="before")
    @classmethod
    def _require_finite_non_bool_price(cls, value: Any) -> Any:
        return _preflight_numeric_token(value, label="trigger_price", allow_zero=False)

    @field_validator("symbol", mode="before")
    @classmethod
    def _clean_symbol(cls, value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"Invalid symbol type: {type(value).__name__}")
        s = value.strip().upper()
        if not s or not s.replace(".", "").replace("-", "").isalnum():
            raise ValueError(f"Invalid symbol: {value!r}")
        return s

    @model_validator(mode="after")
    def _verify_signal_side_parity(self) -> TvDisplayAlertV1:
        expected_side = _DISPLAY_SIGNAL_EXPECTED_SIDE[self.signal]
        if self.side != expected_side:
            raise ValueError(
                f"Display alert signal {self.signal!r} requires side={expected_side!r}, "
                f"got {self.side!r}"
            )
        return self


def is_tv_display_alert_payload(payload: Any) -> bool:
    """Return True when payload declares read-only schema tier0.tv-display-alert.v1."""
    return (
        isinstance(payload, Mapping)
        and payload.get("schema_version") == TV_DISPLAY_ALERT_SCHEMA_VERSION
    )


_MAX_JSON_PAYLOAD_BYTES = 10_000_000
_MAX_JSON_NUMBER_TOKEN_LEN = 512
_MAX_JSON_INT_TOKEN_LEN = 64
_MAX_EXACT_DECIMAL_RAW_DIGITS = 512
_MAX_EXACT_DECIMAL_SIG_DIGITS = 64
_GOVERNED_EXACT_DECIMAL_KEYS: frozenset[str] = frozenset(
    {"trigger_price", "stop_price", "natr_pct", "limit_collar_bps"}
)
_NUMERIC_EXP_TOKEN_RE = re.compile(r"^[^eE]*[eE]([+-]?[0-9]+)$")


class _JsonDecimal(Decimal):
    """Marker Decimal produced by JSON float parsing so governed vs metadata keys split cleanly."""


def _preflight_bounded_decimal(
    value: Decimal, *, label: str = "trigger_price", allow_zero: bool = False
) -> None:
    """Reject non-finite, extreme-exponent, or over-precision Decimals in O(1) memory."""
    if not value.is_finite():
        raise ValueError(f"{label} must be finite")
    if sys.getsizeof(value) > 4096:
        raise ValueError(f"{label} exceeds supported exact decimal size")
    if value.is_zero():
        if allow_zero:
            return
        raise ValueError(f"{label} must be strictly positive")
    if value.is_signed():
        raise ValueError(f"{label} must be strictly positive")
    adj = value.adjusted()
    if adj < -330 or adj >= 9 or value >= Decimal("1000000000"):
        raise ValueError(
            f"{label} cannot be represented within (0, 1e9) without float underflow or "
            "upper-bound overflow"
        )
    sign, digits, exponent = value.as_tuple()
    if sign or not isinstance(exponent, int):
        raise ValueError(f"{label} must be a positive finite Decimal")
    n_digits = len(digits)
    if n_digits > _MAX_EXACT_DECIMAL_RAW_DIGITS:
        raise ValueError(f"{label} exceeds supported exact decimal precision")
    start = 0
    while start < n_digits and digits[start] == 0:
        start += 1
    end = n_digits
    while end > start and digits[end - 1] == 0:
        end -= 1
    sig_len = end - start
    trimmed_exp = exponent + (n_digits - end)
    if sig_len > _MAX_EXACT_DECIMAL_SIG_DIGITS or trimmed_exp < -330 or trimmed_exp >= 9:
        raise ValueError(f"{label} exceeds supported exact decimal precision")


def _preflight_numeric_token(
    value: Any, *, label: str = "numeric alert field", allow_zero: bool = False
) -> Any:
    """Preflight string/Decimal/float numeric tokens in O(1) memory before Pydantic/Fraction."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must not be bool")
    if isinstance(value, str):
        if len(value) > _MAX_JSON_NUMBER_TOKEN_LEN:
            raise ValueError(f"{label} token exceeds max {_MAX_JSON_NUMBER_TOKEN_LEN} characters")
        stripped = value.strip()
        exp_match = _NUMERIC_EXP_TOKEN_RE.match(stripped)
        if exp_match is not None:
            exp_txt = exp_match.group(1).lstrip("+")
            if len(exp_txt.lstrip("-")) > 4:
                raise ValueError(
                    f"{label} cannot be represented within (0, 1e9) without float underflow "
                    "or upper-bound overflow"
                )
            exp_int = int(exp_txt)
            if exp_int < -400 or exp_int > 20:
                raise ValueError(
                    f"{label} cannot be represented within (0, 1e9) without float underflow "
                    "or upper-bound overflow"
                )
        try:
            dec = Decimal(stripped)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid {label} token: {value!r}") from exc
        _preflight_bounded_decimal(dec, label=label, allow_zero=allow_zero)
        return stripped
    if isinstance(value, Decimal):
        _preflight_bounded_decimal(value, label=label, allow_zero=allow_zero)
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite")
        _preflight_bounded_decimal(Decimal(str(value)), label=label, allow_zero=allow_zero)
        return str(value)
    if isinstance(value, int):
        if value < 0 or (value == 0 and not allow_zero) or value >= 1_000_000_000:
            raise ValueError(f"{label} outside supported finite domain (0, 1e9)")
        return value
    return value


def _reject_json_constant(token: str) -> Any:
    """Reject NaN/Infinity/-Infinity JSON constants fail-closed."""
    raise ValueError(f"Non-finite JSON constant not allowed: {token!r}")


def _parse_json_int_strict(text: str) -> int:
    """Decode JSON integers with an O(1) token-length cap."""
    if len(text) > _MAX_JSON_INT_TOKEN_LEN:
        raise ValueError(f"JSON integer token exceeds {_MAX_JSON_INT_TOKEN_LEN} characters")
    return int(text)


def _parse_json_decimal_marker(text: str) -> _JsonDecimal:
    """Decode JSON floats as O(1)-bounded exact ``_JsonDecimal`` tokens."""
    if len(text) > _MAX_JSON_NUMBER_TOKEN_LEN:
        raise ValueError(f"JSON numeric token exceeds {_MAX_JSON_NUMBER_TOKEN_LEN} characters")
    try:
        value = _JsonDecimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid JSON decimal number: {text!r}") from exc
    if not value.is_finite():
        raise ValueError(f"Non-finite JSON number not allowed: {text!r}")
    return value


def _coerce_json_decimal_value(value: Any, *, keep_exact: bool) -> Any:
    """Convert ``_JsonDecimal`` to exact ``Decimal`` or finite ``float`` recursively."""
    if isinstance(value, _JsonDecimal):
        if keep_exact:
            return Decimal(value)
        flt = float(value)
        if not math.isfinite(flt):
            raise ValueError(f"Non-finite JSON float value not allowed: {value!r}")
        return flt
    if isinstance(value, list):
        return [_coerce_json_decimal_value(v, keep_exact=keep_exact) for v in value]
    if isinstance(value, dict):
        return {k: _coerce_json_decimal_value(v, keep_exact=keep_exact) for k, v in value.items()}
    return value


_STAGED_STORE_DECIMAL_KEYS: frozenset[str] = frozenset(
    {
        "trigger_price",
        "stop_price",
        "natr_pct",
        "limit_collar_bps",
        "entry_limit_price",
        "initial_stop_price",
        "limit_price",
    }
)


def _format_decimal_hash_token(value: Decimal) -> str:
    """Format a finite Decimal with trimmed trailing zeros, immune to Context overflow."""
    if not value.is_finite():
        raise ValueError(f"Non-finite Decimal token: {value!r}")
    sign, digits, exp = value.as_tuple()
    if not isinstance(exp, int):
        raise ValueError(f"Non-integer exponent Decimal: {value!r}")
    n_digits = len(digits)
    start = 0
    while start < n_digits and digits[start] == 0:
        start += 1
    if start == n_digits:
        return "0"
    end = n_digits
    while end > start and digits[end - 1] == 0:
        end -= 1
    sig_digits = "".join(str(d) for d in digits[start:end])
    adj_exp = exp + (n_digits - end)
    neg = "-" if sign else ""
    if -12 <= adj_exp <= 0:
        if adj_exp == 0:
            return f"{neg}{sig_digits}"
        pos = len(sig_digits) + adj_exp
        if pos > 0:
            return f"{neg}{sig_digits[:pos]}.{sig_digits[pos:]}"
        return f"{neg}0.{'0' * (-pos)}{sig_digits}"
    if 0 < adj_exp <= 12:
        return f"{neg}{sig_digits}{'0' * adj_exp}"
    return f"{neg}{sig_digits}e{adj_exp}"


def _require_float_roundtrip_exact(value: Decimal, label: str) -> Decimal:
    flt = float(value)
    if not math.isfinite(flt) or Decimal(str(flt)) != value:
        raise ValueError(f"{label} {value} loses precision on float serialization")
    return value


def _finalize_parsed_json_tree(
    value: Any,
    *,
    preserve_decimal_floats: bool = False,
    exact_governed_fields: bool = False,
    exact_decision11_payload: bool = False,
    exact_staged_store: bool = False,
    _is_governed_alert_obj: bool = False,
    _in_decision11_envelope: bool = False,
) -> Any:
    """Resolve ``_JsonDecimal`` markers strictly at governed alert scope (depth-safe)."""
    if isinstance(value, _JsonDecimal):
        return _coerce_json_decimal_value(value, keep_exact=preserve_decimal_floats)
    if isinstance(value, list):
        return [
            _finalize_parsed_json_tree(
                item,
                preserve_decimal_floats=preserve_decimal_floats,
                exact_governed_fields=exact_governed_fields,
                exact_decision11_payload=exact_decision11_payload,
                exact_staged_store=exact_staged_store,
                _is_governed_alert_obj=_is_governed_alert_obj,
                _in_decision11_envelope=_in_decision11_envelope,
            )
            for item in value
        ]
    if isinstance(value, dict):
        if preserve_decimal_floats:
            return {k: _coerce_json_decimal_value(v, keep_exact=True) for k, v in value.items()}
        if exact_staged_store:
            out_staged: dict[str, Any] = {}
            for k, v in value.items():
                if k in _STAGED_STORE_DECIMAL_KEYS and isinstance(v, _JsonDecimal):
                    out_staged[k] = Decimal(v)
                else:
                    out_staged[k] = _finalize_parsed_json_tree(
                        v,
                        preserve_decimal_floats=False,
                        exact_governed_fields=False,
                        exact_decision11_payload=False,
                        exact_staged_store=True,
                    )
            return out_staged
        out: dict[str, Any] = {}
        for k, v in value.items():
            if (
                exact_governed_fields
                and _is_governed_alert_obj
                and k in _GOVERNED_EXACT_DECIMAL_KEYS
            ):
                if isinstance(v, _JsonDecimal):
                    out[k] = Decimal(v)
                else:
                    out[k] = _coerce_json_decimal_value(v, keep_exact=False)
                continue
            if exact_decision11_payload and k == "payload" and isinstance(v, dict):
                out[k] = _finalize_parsed_json_tree(
                    v,
                    preserve_decimal_floats=False,
                    exact_governed_fields=True,
                    exact_decision11_payload=False,
                    _is_governed_alert_obj=True,
                    _in_decision11_envelope=False,
                )
                continue
            if (
                exact_decision11_payload
                and not _in_decision11_envelope
                and k == "alerts"
                and isinstance(v, list)
            ):
                out[k] = [
                    _finalize_parsed_json_tree(
                        alert_entry,
                        preserve_decimal_floats=False,
                        exact_governed_fields=False,
                        exact_decision11_payload=True,
                        _is_governed_alert_obj=False,
                        _in_decision11_envelope=True,
                    )
                    for alert_entry in v
                ]
                continue
            out[k] = _finalize_parsed_json_tree(
                v,
                preserve_decimal_floats=False,
                exact_governed_fields=False,
                exact_decision11_payload=False,
                _is_governed_alert_obj=False,
                _in_decision11_envelope=False,
            )
        return out
    return value


def _strict_unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON object keys fail-closed while preserving order."""
    result: dict[str, Any] = {}
    for key, val in items:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = val
    return result


def _loads_strict_json(
    raw_text: str,
    *,
    preserve_decimal_floats: bool = False,
    exact_governed_fields: bool = False,
    exact_decision11_payload: bool = False,
    exact_staged_store: bool = False,
) -> Any:
    """Parse JSON strictly: bounded size/tokens, unique keys, no NaN/Infinity.

    When ``exact_governed_fields=True`` (stageable alert intake), governed numeric keys
    (``trigger_price``, ``stop_price``, ``natr_pct``) preserve exact ``Decimal`` precision ONLY
    at the governed alert object itself while nested metadata (like ``momentum_trigger_reason``)
    decodes as finite JSON ``float``. When ``exact_decision11_payload=True``, governed keys inside
    ``envelope["payload"]`` or ``manifest["alerts"][i]["payload"]`` retain exact ``Decimal``
    precision. Read-only display alerts opt into ``preserve_decimal_floats=True``.
    """
    if len(raw_text.encode("utf-8")) > _MAX_JSON_PAYLOAD_BYTES:
        raise ValueError(f"JSON payload exceeds max {_MAX_JSON_PAYLOAD_BYTES} bytes")
    try:
        parsed = json.loads(
            raw_text,
            object_pairs_hook=_strict_unique_object,
            parse_constant=_reject_json_constant,
            parse_int=_parse_json_int_strict,
            parse_float=_parse_json_decimal_marker,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    return _finalize_parsed_json_tree(
        parsed,
        preserve_decimal_floats=preserve_decimal_floats,
        exact_governed_fields=exact_governed_fields,
        exact_decision11_payload=exact_decision11_payload,
        exact_staged_store=exact_staged_store,
        _is_governed_alert_obj=exact_governed_fields and not exact_decision11_payload,
        _in_decision11_envelope=False,
    )


def _validate_strict_json_value(
    value: Any,
    *,
    path: str = "$",
    allow_decimal_keys: frozenset[str] = frozenset(),
    _in_decision11_payload: bool = False,
    _propagate_decimal_keys: bool = False,
) -> None:
    """Recursively reject non-str mapping keys, non-finite floats, huge ints, and non-JSON types."""
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        if value.bit_length() > 214 or len(str(value)) > _MAX_JSON_INT_TOKEN_LEN:
            raise ValueError(
                f"Integer exceeds bounded {_MAX_JSON_INT_TOKEN_LEN}-digit JSON limit at {path}"
            )
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float at {path}")
        return
    if isinstance(value, Decimal):
        _preflight_bounded_decimal(value, label=f"Decimal at {path}", allow_zero=True)
        if allow_decimal_keys:
            return
        raise ValueError(
            f"Value at {path} is not strictly JSON-serializable ({type(value).__name__})"
        )
    if isinstance(value, list):
        for idx, item in enumerate(value):
            _validate_strict_json_value(
                item,
                path=f"{path}[{idx}]",
                _in_decision11_payload=_in_decision11_payload,
            )
        return
    if isinstance(value, Mapping):
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError(
                    f"Non-string mapping key {k!r} ({type(k).__name__}) refused at {path}"
                )
            if isinstance(v, Decimal):
                if k in allow_decimal_keys:
                    _preflight_bounded_decimal(v, label=f"{path}.{k}", allow_zero=True)
                    continue
                raise ValueError(
                    f"Value at {path}.{k} is not strictly JSON-serializable ({type(v).__name__})"
                )
            child_allow = (
                allow_decimal_keys
                if _propagate_decimal_keys
                else (
                    (_GOVERNED_EXACT_DECIMAL_KEYS | {"limit_collar_bps"})
                    if (_in_decision11_payload and k == "payload" and isinstance(v, Mapping))
                    else frozenset()
                )
            )
            child_d11 = _in_decision11_payload and k == "alerts" and isinstance(v, list)
            _validate_strict_json_value(
                v,
                path=f"{path}.{k}",
                allow_decimal_keys=child_allow,
                _in_decision11_payload=child_d11,
                _propagate_decimal_keys=_propagate_decimal_keys,
            )
        return
    raise ValueError(f"Value at {path} is not strictly JSON-serializable ({type(value).__name__})")


_DARWIN_ROOT_SYMLINK_TARGETS: frozenset[str] = (
    frozenset({"/private/var", "/private/tmp", "/private/etc"})
    if sys.platform == "darwin"
    else frozenset()
)


def _require_native_bridge_path(path: Path) -> None:
    """Enforce native FS check (rejects symlinks, symlink ancestors, 9p, drvfs)."""
    p = Path(path)
    for probe in (p, Path(os.path.abspath(os.fspath(p)))):
        for ancestor in (probe, *probe.parents):
            if ancestor.is_symlink():
                if (
                    ancestor.parent == Path("/")
                    and os.path.realpath(ancestor) in _DARWIN_ROOT_SYMLINK_TARGETS
                ):
                    continue
                raise ValueError(f"Refusing symlink path (redirected diagnostic path): {path}")
    from tier0_sota.tv import publisher

    publisher._require_native(p)


def _format_decimal_exact_no_round(value: Decimal) -> str:
    """Format a finite positive Decimal without ambient rounding or large-coefficient expansion.

    Supported exact display domain: ``0 < float(value) < 1e9``, ``<= 512`` raw tuple digits,
    ``<= 64`` significant digits, and normalized exponent in ``[-330, 9]``.
    """
    _preflight_bounded_decimal(value, label="trigger_price")
    sign, digits, exponent = value.as_tuple()
    if sign or not isinstance(exponent, int):
        raise ValueError("trigger_price must be a positive finite Decimal")
    n_digits = len(digits)
    if n_digits > _MAX_EXACT_DECIMAL_RAW_DIGITS:
        raise ValueError(
            f"trigger_price exceeds max {_MAX_EXACT_DECIMAL_RAW_DIGITS} raw decimal digits"
        )
    start = 0
    while start < n_digits and digits[start] == 0:
        start += 1
    if start == n_digits:
        raise ValueError("trigger_price must be strictly positive")
    end = n_digits
    while end > start and digits[end - 1] == 0:
        end -= 1
    sig_len = end - start
    exp = exponent + (n_digits - end)
    if sig_len > _MAX_EXACT_DECIMAL_SIG_DIGITS or exp < -330 or exp > 9:
        raise ValueError("trigger_price exceeds supported exact decimal precision")
    stripped = "".join(str(d) for d in digits[start:end])
    if exp >= 0:
        return stripped + ("0" * exp)
    pos = sig_len + exp
    if pos > 0:
        return f"{stripped[:pos]}.{stripped[pos:]}"
    return "0." + ("0" * (-pos)) + stripped


def validate_tv_display_alert_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a read-only tier0.tv-display-alert.v1 payload fail-closed (never stageable)."""
    if not isinstance(payload, Mapping):
        raise ValueError("Display alert payload must be a mapping")
    _validate_strict_json_value(payload, path="$", allow_decimal_keys=frozenset({"trigger_price"}))
    if "trigger_price" in payload:
        _preflight_numeric_token(payload.get("trigger_price"), label="trigger_price")
    refuse_live_endpoints(payload)
    try:
        m = TvDisplayAlertV1.model_validate(dict(payload))
    except ValidationError as exc:
        raise ValueError(f"Invalid TV display alert schema: {exc}") from exc

    trig_float = float(m.trigger_price)
    if not math.isfinite(trig_float) or trig_float <= 0.0 or trig_float >= 1e9:
        trig_preview = format(m.trigger_price, ".17g")
        raise ValueError(
            f"trigger_price {trig_preview!r} cannot be represented within (0, 1e9) without "
            "float underflow or upper-bound overflow"
        )
    trig_exact = _format_decimal_exact_no_round(m.trigger_price)
    digest_src = (
        f"{TV_DISPLAY_ALERT_SCHEMA_VERSION}:{m.signal}:{m.symbol}:{m.side}:{trig_exact}:{m.qty}"
    )
    display_alert_id = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
    return {
        "display_alert_id": display_alert_id,
        "schema_version": TV_DISPLAY_ALERT_SCHEMA_VERSION,
        "signal": m.signal,
        "symbol": m.symbol,
        "bar_confirmed": True,
        "side": m.side,
        "trigger_price": trig_float,
        "trigger_price_decimal": trig_exact,
        "qty": 1,
        "paper_only": True,
        "semi_auto_confirmed": False,
        "order_eligible": False,
        "live_execution_enabled": False,
        "read_only_display": True,
        "stageable": False,
        "data_source": m.data_source,
    }


def _build_read_only_display_alert_receipt(items: Sequence[Any]) -> dict[str, Any]:
    """Validate a non-empty batch of display alerts and build a canonical non-executing receipt."""
    if not items:
        raise ValueError("Display alert input list must not be empty")
    validated_display = [
        validate_tv_display_alert_payload(cast(Mapping[str, Any], item)) for item in items
    ]
    return {
        "ok": True,
        "mode": "read_only_display_alert",
        "staged_count": 0,
        "presets": [],
        "display_alert_count": len(validated_display),
        "display_alerts": validated_display,
        "paper_only": True,
        "semi_auto_confirmed": False,
        "order_eligible": False,
        "live_execution_enabled": False,
    }


def _is_forbidden_decimal(val: Decimal) -> bool:
    return (
        val.is_finite()
        and _MIN_FORBIDDEN_PORT <= val <= _MAX_FORBIDDEN_PORT
        and val == val.to_integral_value()
        and int(val) in FORBIDDEN_LIVE_PORTS
    )


def _check_endpoint_str(text: str, *, key_is_endpoint: bool = False) -> None:
    s = text.strip().lower()
    if not s:
        return
    if ("alpaca" in s and "paper-api" not in s and "markets" in s) or _LIVE_ALPACA_RE.search(s):
        raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)
    if _DECIMAL_STRING_RE.fullmatch(s):
        if not key_is_endpoint:
            return
        try:
            if _is_forbidden_decimal(Decimal(s)):
                raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)
        except InvalidOperation:
            if _FORBIDDEN_PORT_RE.search(s):
                raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG) from None
        return
    if _COLON_PORT_RE.search(s) or _LABELED_PORT_RE.search(s):
        raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)
    if key_is_endpoint:
        scrubbed = _ISO_TS_RE.sub(" ", s)
        scrubbed = _UUID_TOKEN_RE.sub(" ", scrubbed)
        scrubbed = _HEX_DIGEST_TOKEN_RE.sub(" ", scrubbed)
        scrubbed = _FRACTIONAL_DECIMAL_TOKEN_RE.sub(" ", scrubbed)
        if _FORBIDDEN_PORT_RE.search(scrubbed):
            raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)


def refuse_live_endpoints(payload: Mapping[str, Any]) -> None:
    """Reject any live broker host or forbidden live/CDP port marker in alert payloads.

    Forbidden ports (4001/7496/8796/8798/9223) are refused strictly in URL/host `:PORT`
    syntax, explicit port/cdp/endpoint/live markers, or values under endpoint/port/host/url/cdp
    keys — never false-positiving on arbitrary numeric prices, timestamps, volumes, or hex IDs.
    """
    raw = json.dumps(
        dict(payload), default=lambda x: "<DEC>" if isinstance(x, Decimal) else str(x)
    ).lower()
    live_alpaca = "alpaca" in raw and "paper-api" not in raw and "markets" in raw
    if live_alpaca or _LIVE_ALPACA_RE.search(raw):
        raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)

    stack: list[tuple[Any, bool]] = [(payload, False)]
    while stack:
        val, in_endpoint_ctx = stack.pop()
        if val is None or isinstance(val, bool):
            continue
        if isinstance(val, Mapping):
            for k, v in val.items():
                key_str = str(k)
                _check_endpoint_str(key_str, key_is_endpoint=False)
                is_endpoint_key = key_str.lower() not in _ENDPOINT_KEY_EXEMPT_PRICE_KEYS and bool(
                    _ENDPOINT_KEY_RE.search(key_str)
                )
                child_ctx = in_endpoint_ctx or is_endpoint_key
                stack.append((v, child_ctx))
        elif isinstance(val, str):
            _check_endpoint_str(val, key_is_endpoint=in_endpoint_ctx)
        elif isinstance(val, (bytes, bytearray)):
            _check_endpoint_str(
                val.decode("utf-8", errors="ignore"), key_is_endpoint=in_endpoint_ctx
            )
        elif isinstance(val, (Sequence, set, frozenset)):
            for item in val:
                stack.append((item, in_endpoint_ctx))
        elif isinstance(val, int):
            if in_endpoint_ctx and val in FORBIDDEN_LIVE_PORTS:
                raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)
        elif isinstance(val, float):
            if (
                in_endpoint_ctx
                and math.isfinite(val)
                and _MIN_FORBIDDEN_PORT <= val <= _MAX_FORBIDDEN_PORT
                and val.is_integer()
                and int(val) in FORBIDDEN_LIVE_PORTS
            ):
                raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)
        elif isinstance(val, Decimal):
            if in_endpoint_ctx and _is_forbidden_decimal(val):
                raise ValueError(_REFUSE_LIVE_ENDPOINT_MSG)
        else:
            _check_endpoint_str(str(val), key_is_endpoint=in_endpoint_ctx)


def _check_bar_start(ts_utc_ms: int, session: str) -> None:
    opened_in = _eng.classify_us_equity_session_et((ts_utc_ms - 60_000) * 1_000_000)
    if opened_in == "CLOSED":
        raise ValueError("Alert minute began while XNYS was closed")
    if session == "OVERNIGHT" and opened_in != session:
        raise ValueError(f"OVERNIGHT alert minute began in {opened_in}")


def compute_session_initial_stop(
    ref_price: Decimal,
    side: _risk.Side,
    *,
    venue: str,
    session: str,
    max_loss_pct: Decimal,
) -> Decimal:
    """Initial stop capped from the reference price and, on an Alpaca RTH OTO, its entry limit.

    The validator holds an Alpaca RTH stop within the cap of both the trigger and the 5 bps entry
    limit. That limit normally lies beyond the trigger, but Rule-612 rounding puts it on the near
    side of a sub-penny trigger. The tighter of the two capped stops is inside both.
    """
    stop = _risk.compute_capped_stop_price(ref_price, side, max_loss_pct=max_loss_pct)
    if venue.strip().upper() != "ALPACA" or session.strip().upper() != "RTH":
        return stop
    from_limit = _risk.compute_capped_stop_price(
        _eng.compute_collared_entry_limit_price(ref_price, side, _RTH_ENTRY_COLLAR_PCT),
        side,
        max_loss_pct=max_loss_pct,
    )
    return max(stop, from_limit) if side == "LONG" else min(stop, from_limit)


def _check_manifest_ssr_not_active_or_corrupt(
    symbol: str,
    watchlist_manifest: Mapping[str, Any] | None,
    wl_entry: Mapping[str, Any] | None,
    *,
    now_ms: int,
) -> None:
    """Fail-closed SSR Reg SHO Rule 201 & corrupt manifest SSR guard on SELL staging."""
    if watchlist_manifest is None and wl_entry is None:
        return
    from tier0_sota.live.execution import _collect_manifest_ssr_active_symbols
    from tier0_sota.live.paper_farm import is_row_ssr_active

    ssr_map: dict[str, str] = {}
    sym_u = str(symbol or "").strip().upper()
    if watchlist_manifest is not None:
        raw_corrupt = watchlist_manifest.get("ssr_state_corrupt")
        if "ssr_state_corrupt" in watchlist_manifest and raw_corrupt not in (None, False):
            raise ValueError(f"SELL preset rejected due to corrupt SSR manifest for {symbol}")
        ssr_map, corrupt = _collect_manifest_ssr_active_symbols(
            watchlist_manifest, persisted_ssr_map={}
        )
        if corrupt:
            raise ValueError(f"SELL preset rejected due to corrupt SSR manifest for {symbol}")
    now_dt = datetime.fromtimestamp(now_ms / 1000.0, tz=UTC)
    check_rows: list[Mapping[str, Any]] = []
    if isinstance(wl_entry, Mapping):
        check_rows.append(wl_entry)
    if watchlist_manifest is not None and sym_u:
        for me in watchlist_manifest.get("entries") or ():
            if isinstance(me, Mapping) and str(me.get("symbol", "")).strip().upper() == sym_u:
                check_rows.append(me)
    if not check_rows:
        if is_row_ssr_active(
            wl_entry,
            symbol=symbol,
            ssr_active_until_by_symbol=ssr_map or None,
            now_utc=now_dt,
        ):
            raise ValueError(f"SELL preset rejected by SSR active guard for {symbol}")
    else:
        for chk_row in check_rows:
            raw_row_ssr = chk_row.get("ssr_active")
            if "ssr_active" in chk_row and raw_row_ssr not in (None, False):
                raise ValueError(f"SELL preset rejected by SSR active guard for {symbol}")
            if is_row_ssr_active(
                chk_row,
                symbol=symbol,
                ssr_active_until_by_symbol=ssr_map or None,
                now_utc=now_dt,
            ):
                raise ValueError(f"SELL preset rejected by SSR active guard for {symbol}")


def _legacy_price_hash_variants(px: Decimal) -> set[str]:
    """Return canonical + float + tick-quantized legacy string tokens without altering value."""
    out = {_format_decimal_hash_token(px), str(float(px)), str(px)}
    for tick in (Decimal("0.01"), Decimal("0.0001")):
        q_px = px.quantize(tick)
        if q_px == px:
            out.add(str(q_px))
    return out


def _legacy_and_canonical_alert_ids_v1(
    *,
    symbol: str,
    ts_utc_ms: int,
    side: str,
    session: str,
    trigger_price: Any,
    stop_price: Any,
    trailing_schedule: str,
) -> tuple[str, set[str]]:
    """Return canonical Decimal-normalized v1 alert_id plus historical legacy equivalents."""
    trig_d = _parse_strict_finite_decimal(trigger_price, "trigger_price")
    stop_d = _parse_strict_finite_decimal(stop_price, "stop_price")
    canon_t = _format_decimal_hash_token(trig_d)
    canon_s = _format_decimal_hash_token(stop_d)
    canon_src = f"{symbol}:{ts_utc_ms}:{side}:{session}:{canon_t}:{canon_s}:{trailing_schedule}"
    canon_id = hashlib.sha256(canon_src.encode("utf-8")).hexdigest()[:16]

    t_variants = _legacy_price_hash_variants(trig_d)
    s_variants = _legacy_price_hash_variants(stop_d)
    legacy_ids: set[str] = {canon_id}
    for tv in t_variants:
        for sv in s_variants:
            src_v = f"{symbol}:{ts_utc_ms}:{side}:{session}:{tv}:{sv}:{trailing_schedule}"
            legacy_ids.add(hashlib.sha256(src_v.encode("utf-8")).hexdigest()[:16])
    return canon_id, legacy_ids


def _preset_alert_id_family(preset: Mapping[str, Any]) -> set[str]:
    """Compute canonical and historical legacy alert_id equivalents for terminal replay checks."""
    out: set[str] = set()
    aid = str(preset.get("alert_id") or "").strip().lower()
    if aid:
        out.add(aid)
    sym = str(preset.get("symbol") or "").strip().upper()
    ts_ms = _opt_db_int(preset.get("ts_utc_ms"))
    side = str(preset.get("side") or "").strip().upper()
    sess = str(preset.get("session") or "").strip().upper()
    sched = str(preset.get("trailing_schedule") or "").strip()
    tp = preset.get("trigger_price")
    sp = preset.get("stop_price")
    if sym and ts_ms is not None and side and sess and sched and tp is not None and sp is not None:
        try:
            _, fam = _legacy_and_canonical_alert_ids_v1(
                symbol=sym,
                ts_utc_ms=ts_ms,
                side=side,
                session=sess,
                trigger_price=tp,
                stop_price=sp,
                trailing_schedule=sched,
            )
            out.update(fam)
            vp = str(preset.get("venue_profile") or "").strip().upper()
            collar = preset.get("limit_collar_bps")
            if vp and collar is not None:
                trig_d = _parse_strict_finite_decimal(tp, "trigger_price")
                stop_d = _parse_strict_finite_decimal(sp, "stop_price")
                col_f = float(collar)
                for ts_cand in (ts_ms, 0):
                    for tv in _legacy_price_hash_variants(trig_d):
                        for sv in _legacy_price_hash_variants(stop_d):
                            for cv in {str(col_f), str(collar)}:
                                ms = (
                                    f"minimal:{sym}:{ts_cand}:{side}:{sess}:{vp}:"
                                    f"{tv}:{sv}:{sched}:{cv}"
                                )
                                out.add(hashlib.sha256(ms.encode("utf-8")).hexdigest()[:16])
        except (ValueError, InvalidOperation, TypeError):
            pass
    return out


def _is_same_session_instance(row_dt: datetime, now_dt: datetime, session: str) -> bool:
    """Verify staged alert belongs to the active session instance (class + ET session day)."""
    row_et = row_dt.astimezone(_NY_TZ)
    now_et = now_dt.astimezone(_NY_TZ)
    sess = session.strip().upper()
    if sess in _VALID_SESSIONS_24X5:
        row_sess = _eng.classify_us_equity_session_et(
            int(row_dt.astimezone(UTC).timestamp() * 1_000_000_000)
        )
        if row_sess != sess:
            return False
    if sess == "OVERNIGHT":
        # Shift -20h so [20:00 day D, 04:00 day D+1) maps to day D.
        return (row_et - timedelta(hours=20)).date() == (now_et - timedelta(hours=20)).date()
    return row_et.date() == now_et.date()


def _check_live_intake(
    m: TvAlertV1,
    venue: str,
    now_ms: int,
    prof: _eng.SessionProtectionProfile,
    wl_entry: Mapping[str, Any] | None,
    expected_source: _IntakeSource,
    watchlist_manifest: Mapping[str, Any] | None = None,
) -> None:
    if m.data_source != expected_source:
        raise ValueError(f"Live TV intake requires {expected_source}")
    if m.venue_profile in _LIVE_VENUE_PROFILES:
        raise ValueError(f"Refused Stage-5 LIVE venue_profile {m.venue_profile!r} on live intake")
    if (
        m.semi_auto_confirmed is not False
        or m.strategy_id != "SignalExecutionStrategy"
        or not (m.auto_reverse and m.auto_reentry)
    ):
        raise ValueError("Live TV strategy, confirmation, or auto-reverse settings invalid")
    if m.ts_utc_ms % 60_000 or not 0 <= now_ms - m.ts_utc_ms <= MAX_INPUT_AGE_MS:
        raise ValueError("Expected a recent confirmed whole-minute bar close")
    if _eng.classify_us_equity_session_et(m.ts_utc_ms * 1_000_000) != m.session:
        raise ValueError("Alert session disagrees with XNYS bar close")
    _check_bar_start(m.ts_utc_ms, m.session)
    if _eng.classify_us_equity_session_et(now_ms * 1_000_000) != m.session:
        raise ValueError("Alert session disagrees with current XNYS session")
    route_side: _risk.Side = "LONG" if m.side == "BUY" else "SHORT"
    expected_stop = _risk.compute_capped_stop_price(
        m.trigger_price, route_side, max_loss_pct=prof.initial_max_loss_pct
    )
    # The harness's own producers send the session initial stop, which on Alpaca RTH can be
    # tighter than the trigger-based one. It is never looser.
    accepted_stops = {
        expected_stop,
        compute_session_initial_stop(
            m.trigger_price,
            route_side,
            venue=venue,
            session=m.session,
            max_loss_pct=prof.initial_max_loss_pct,
        ),
    }
    if m.stop_price not in accepted_stops:
        raise ValueError(f"Stop disagrees with Rule-612 initial stop {expected_stop}")
    if m.side == "SELL":
        _check_manifest_ssr_not_active_or_corrupt(
            m.symbol, watchlist_manifest, wl_entry, now_ms=now_ms
        )
        expected_src = {"ALPACA": "alpaca_paper_asset", "IBKR": "ibkr_paper_4002"}[venue]
        if (
            not wl_entry
            or wl_entry.get("borrow_source") != expected_src
            or not all(wl_entry.get(k) is True for k in ("shortable", "easy_to_borrow"))
        ):
            raise ValueError(f"No affirmative {venue} watchlist borrow evidence for SELL")
        _parse_borrow_observation_utc(wl_entry.get("borrow_as_of_utc"), now_ms=now_ms)


def _render_json_decimal_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        _require_float_roundtrip_exact(obj, "Decimal JSON field")
        return float(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _coerce_json_render_decimals(value: Any) -> Any:
    if isinstance(value, Decimal):
        _require_float_roundtrip_exact(value, "Decimal JSON field")
        return float(value)
    if isinstance(value, list):
        return [_coerce_json_render_decimals(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _coerce_json_render_decimals(v) for k, v in value.items()}
    return value


def _render_strict_json_text(payload: Any) -> str:
    """Validate, serialize, and bound staged JSON output so writers match _loads_strict_json."""
    coerced = _coerce_json_render_decimals(payload)
    _validate_strict_json_value(coerced, path="$")
    rendered = json.dumps(coerced, indent=2, allow_nan=False) + "\n"
    rendered_bytes = len(rendered.encode("utf-8"))
    if rendered_bytes > _MAX_JSON_PAYLOAD_BYTES:
        raise ValueError(
            f"Rendered JSON payload ({rendered_bytes} bytes) exceeds max "
            f"{_MAX_JSON_PAYLOAD_BYTES} bytes"
        )
    return rendered


def _atomic_write_json(path: Path, payload: Any, *, pre_rendered_text: str | None = None) -> Path:
    if path.is_dir():
        raise ValueError("Expected a file destination")
    _require_native_bridge_path(path)
    rendered = (
        pre_rendered_text if pre_rendered_text is not None else _render_strict_json_text(payload)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f"{path.name}.tmp.") as td:
        tmp = Path(td) / path.name
        tmp.write_text(rendered, encoding="utf-8")
        os.replace(tmp, path)
    return path


def _resolve_tv_audit_duckdb_path(staged_path: Path) -> Path:
    pack_dir = staged_path.parent / "tv_sota_pack"
    if pack_dir.is_dir():
        return pack_dir / "tv_half_auto_audit.duckdb"
    return staged_path.parent / "tv_half_auto_audit.duckdb"


def _load_watchlist_manifest(watchlist_path: Path) -> Mapping[str, Any] | None:
    """Load watchlist manifest strictly, falling back to whole-market movers for default path."""
    target: Path | None = None
    if watchlist_path.is_symlink() or any(anc.is_symlink() for anc in watchlist_path.parents):
        _require_native_bridge_path(watchlist_path)
    if watchlist_path.is_file():
        target = watchlist_path
    elif watchlist_path == DEFAULT_WATCHLIST_PATH:
        if DEFAULT_MOVERS_PATH.is_symlink() or any(
            anc.is_symlink() for anc in DEFAULT_MOVERS_PATH.parents
        ):
            _require_native_bridge_path(DEFAULT_MOVERS_PATH)
        if DEFAULT_MOVERS_PATH.is_file():
            target = DEFAULT_MOVERS_PATH
    if target is None:
        return None
    _require_native_bridge_path(target)
    loaded = _loads_strict_json(
        _read_regular_bytes_nofollow(target).decode("utf-8"), preserve_decimal_floats=False
    )
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Watchlist manifest must be a JSON object: {target}")
    return cast(Mapping[str, Any], loaded)


def _lookup_watchlist_entry(
    watchlist_manifest: Mapping[str, Any] | None, symbol: str
) -> Mapping[str, Any] | None:
    """Return the conservatively merged entry dict across all normalized symbol matches."""
    sym_u = str(symbol or "").strip().upper()
    if not sym_u:
        return None
    matches = [
        e
        for e in (watchlist_manifest or {}).get("entries", [])
        if isinstance(e, Mapping) and str(e.get("symbol", "")).strip().upper() == sym_u
    ]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    merged = dict(matches[0])
    for alt in matches[1:]:
        if alt.get("shortable") is not True:
            merged["shortable"] = alt.get("shortable")
        if alt.get("easy_to_borrow") is not True:
            merged["easy_to_borrow"] = alt.get("easy_to_borrow")
        if "ssr_active" in alt and alt.get("ssr_active") not in (None, False):
            merged["ssr_active"] = alt.get("ssr_active")
        if alt.get("ssr_active_until_date") is not None and (
            "ssr_active_until_date" not in merged
            or str(alt.get("ssr_active_until_date")) > str(merged.get("ssr_active_until_date"))
        ):
            merged["ssr_active_until_date"] = alt.get("ssr_active_until_date")
        if alt.get("borrow_source") != merged.get("borrow_source") or not alt.get(
            "borrow_as_of_utc"
        ):
            merged["borrow_source"] = alt.get("borrow_source")
            merged["borrow_as_of_utc"] = alt.get("borrow_as_of_utc")
    return merged


def _opt_db_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    return float(val)


def _opt_db_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    return int(val)


def _opt_db_bool(val: Any) -> bool | None:
    return val if isinstance(val, bool) else None


def _opt_db_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s or None


def extract_active_preset_contract(
    preset: Mapping[str, Any], *, input_form: str | None = None
) -> dict[str, Any]:
    """Build canonical active broker/protection/source contract for a staged preset."""
    sess = str(preset.get("session") or "RTH").strip().upper()
    sop = preset.get("session_order_presets")
    active_sp = sop.get(sess) if isinstance(sop, Mapping) and sess in sop else None
    entry_order = (
        preset.get("broker_entry_order")
        if isinstance(preset.get("broker_entry_order"), Mapping)
        else (
            active_sp.get("broker_entry_order")
            if isinstance(active_sp, Mapping)
            and isinstance(active_sp.get("broker_entry_order"), Mapping)
            else None
        )
    )
    prot_order = (
        preset.get("broker_protective_order")
        if isinstance(preset.get("broker_protective_order"), Mapping)
        else (
            active_sp.get("broker_protective_order")
            if isinstance(active_sp, Mapping)
            and isinstance(active_sp.get("broker_protective_order"), Mapping)
            else None
        )
    )
    src_policy = (
        preset.get("market_data_source_policy")
        if isinstance(preset.get("market_data_source_policy"), Mapping)
        else (
            active_sp.get("market_data_source_policy")
            if isinstance(active_sp, Mapping)
            and isinstance(active_sp.get("market_data_source_policy"), Mapping)
            else None
        )
    )
    prot_mech = (
        _opt_db_str(preset.get("protective_order_mechanism"))
        or (
            _opt_db_str(active_sp.get("protective_order_mechanism"))
            if isinstance(active_sp, Mapping)
            else None
        )
        or _SESSION_PROTECTIVE_MECHANISM.get(sess, "unknown")
    )
    exec_mech = (
        _opt_db_str(preset.get("execution_mechanism"))
        or (
            _opt_db_str(active_sp.get("execution_mechanism"))
            if isinstance(active_sp, Mapping)
            else None
        )
        or _SESSION_EXEC_MECHANISM.get(sess, "unknown")
    )
    inferred_form = input_form or (
        "tv_alert_v1" if preset.get("schema_version") == "tier0.tv-alert.v1" else "minimal"
    )
    return {
        "contract_schema_version": _CONTRACT_SCHEMA_VERSION,
        "alert_id": _opt_db_str(preset.get("alert_id")),
        "input_form": inferred_form,
        "symbol": str(preset.get("symbol") or "").strip().upper(),
        "side": str(preset.get("side") or "").strip().upper(),
        "qty": int(preset.get("qty") or 1),
        "venue": str(preset.get("venue") or "IBKR").strip().upper(),
        "venue_profile": _opt_db_str(preset.get("venue_profile")),
        "session": sess,
        "order_type": _opt_db_str(preset.get("order_type")),
        "trigger_price": _opt_db_float(preset.get("trigger_price")),
        "stop_price": _opt_db_float(preset.get("stop_price")),
        "entry_limit_price": (
            _opt_db_float(active_sp.get("entry_limit_price"))
            if isinstance(active_sp, Mapping) and active_sp.get("entry_limit_price") is not None
            else _opt_db_float(preset.get("entry_limit_price"))
        ),
        "limit_collar_bps": _opt_db_float(preset.get("limit_collar_bps")),
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "execution_mechanism": exec_mech,
        "protective_order_mechanism": prot_mech,
        "broker_entry_order": dict(entry_order) if entry_order is not None else None,
        "broker_protective_order": dict(prot_order) if prot_order is not None else None,
        "market_data_source_policy": dict(src_policy) if src_policy is not None else None,
    }


def _preset_pending_content_sha256(preset: Mapping[str, Any]) -> str:
    """Hash canonical preset contents excluding transient wall timestamps."""
    ignored = {"staged_at_utc"}
    if preset.get("schema_version") is None:
        try:
            sym = str(preset.get("symbol") or "").strip().upper()
            side = str(preset.get("side") or "").strip().upper()
            sess = str(preset.get("session") or "").strip().upper()
            vp = str(preset.get("venue_profile") or "").strip().upper()
            sched = str(preset.get("trailing_schedule") or "").strip()
            tp = _parse_strict_finite_decimal(preset.get("trigger_price"), "tp")
            sp = _parse_strict_finite_decimal(preset.get("stop_price"), "sp")
            col = preset.get("limit_collar_bps")
            col_f = float(col) if col is not None and not isinstance(col, bool) else None
            aid = str(preset.get("alert_id") or "").strip().lower()
            if col_f is not None:
                for cv in {str(col_f), str(col)}:
                    t_h = _format_decimal_hash_token(tp)
                    s_h = _format_decimal_hash_token(sp)
                    z_src = f"minimal:{sym}:0:{side}:{sess}:{vp}:{t_h}:{s_h}:{sched}:{cv}"
                    if hashlib.sha256(z_src.encode("utf-8")).hexdigest()[:16].lower() == aid:
                        ignored.add("ts_utc_ms")
                        break
        except (ValueError, InvalidOperation, TypeError):
            pass
    return _canonical_json_sha256({k: v for k, v in preset.items() if k not in ignored})


def persist_tv_presets_duckdb(
    duckdb_path: Path,
    presets: Sequence[Mapping[str, Any]],
    *,
    source: str = "tv_bridge",
    meta_by_alert_id: Mapping[str, Mapping[str, Any]] | None = None,
    status: str | None = None,
    input_form: str | None = None,
    pending_publication_alert_ids: Sequence[str] | None = None,
) -> None:
    """Batch-persist schema-validated semi-auto TV presets (qty=1, semi_auto_confirmed=False)."""
    if not presets:
        return
    rows: list[tuple[Any, ...]] = []
    contract_rows: list[tuple[Any, ...]] = []
    now_iso = datetime.now(UTC).isoformat()
    for preset in presets:
        refuse_live_endpoints(preset)
        qty_val = preset.get("qty")
        if (
            preset.get("semi_auto_confirmed") is not False
            or type(qty_val) is not int
            or qty_val != 1
            or ("paper_only" in preset and preset.get("paper_only") is not True)
            or (
                "live_execution_enabled" in preset
                and preset.get("live_execution_enabled") is not False
            )
            or ("order_eligible" in preset and preset.get("order_eligible") is not False)
        ):
            raise ValueError(
                "Refused TV audit persistence unless qty=1, paper_only, and confirmation locks hold"
            )
        aid = str(preset["alert_id"]).strip().lower()
        meta = (
            (meta_by_alert_id or {}).get(aid)
            or (meta_by_alert_id or {}).get(str(preset["alert_id"]))
            or {}
        )
        row_status = (
            _opt_db_str(status or meta.get("status") or preset.get("status")) or "ACTIVE_STAGED"
        )
        eff_vp = _opt_db_str(preset.get("venue_profile") or meta.get("venue_profile"))
        venue_row = str(preset.get("venue") or "IBKR").strip().upper()
        if row_status == "ACTIVE_STAGED" and (
            eff_vp is None
            or eff_vp in _LIVE_VENUE_PROFILES
            or eff_vp not in _PAPER_VENUE_PROFILES
            or not eff_vp.startswith(f"{venue_row}_")
        ):
            raise ValueError(
                f"Refused ACTIVE_STAGED audit persistence for non-paper venue_profile "
                f"{eff_vp!r} (venue={venue_row!r})"
            )
        c_doc = extract_active_preset_contract(preset, input_form=input_form)
        raw_ds = _opt_db_str(preset.get("data_source"))
        default_ds = "tradingview_pine_v6" if c_doc["input_form"] == "tv_alert_v1" else "unknown"
        rows.append(
            (
                aid,
                str(preset["symbol"]),
                str(preset["side"]),
                int(preset["qty"]),
                str(preset.get("venue") or "IBKR"),
                str(preset["session"]),
                str(preset["order_type"]),
                float(preset["trigger_price"]),
                float(preset["stop_price"]),
                float(preset.get("limit_collar_bps") or 0.0),
                str(preset["trailing_schedule"]),
                False,
                raw_ds or default_ds,
                source,
                str(preset.get("staged_at_utc") or now_iso),
                _opt_db_str(preset.get("setup_archetype") or meta.get("archetype")),
                _opt_db_int(preset.get("macro_regime")),
                _opt_db_float(preset.get("rvol")),
                _opt_db_float(preset.get("darkpool_trf_ratio")),
                _opt_db_float(preset.get("hidden_volume_ratio")),
                _opt_db_float(preset.get("vol_buildup_ratio")),
                _opt_db_bool(preset.get("unusual_volume_buildup")),
                _opt_db_bool(preset.get("peak_confirmed")),
                _opt_db_str(preset.get("pair_symbol") or meta.get("pair_symbol")),
                _opt_db_str(meta.get("action_gate")),
                _opt_db_str(meta.get("reverse_short_mode")),
                _opt_db_str(preset.get("script_kind") or meta.get("script_kind")),
                _opt_db_str(preset.get("order_preset_id") or meta.get("order_preset_id")),
                _opt_db_str(preset.get("venue_profile") or meta.get("venue_profile")),
                row_status,
            )
        )
        if (
            c_doc["broker_entry_order"] is not None
            or c_doc["broker_protective_order"] is not None
            or c_doc["market_data_source_policy"] is not None
        ):
            contract_rows.append(
                (
                    aid,
                    c_doc["contract_schema_version"],
                    c_doc["input_form"],
                    c_doc["venue"],
                    c_doc["venue_profile"],
                    c_doc["session"],
                    c_doc["execution_mechanism"],
                    c_doc["protective_order_mechanism"],
                    json.dumps(c_doc["broker_entry_order"], sort_keys=True),
                    json.dumps(c_doc["broker_protective_order"], sort_keys=True),
                    json.dumps(c_doc["market_data_source_policy"], sort_keys=True),
                    json.dumps(c_doc, sort_keys=True),
                    now_iso,
                )
            )

    from tier0_sota.live.paper_farm import open_bounded_duckdb

    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = duckdb_path.with_name("tv_staged_presets.parquet")
    eff_manifest_dir = (
        duckdb_path.parent.parent
        if duckdb_path.parent.name == "tv_sota_pack"
        else duckdb_path.parent
    )
    exec_ledger_ids = _collect_executed_tv_alert_ids(eff_manifest_dir)
    pending_digest_map = {
        str(p["alert_id"]).strip().lower(): _preset_pending_content_sha256(p) for p in presets
    }
    with _staged_path_rlock_only(duckdb_path), open_bounded_duckdb(duckdb_path) as conn:
        conn.execute(_DUCKDB_BASE_SCHEMA_SQL)
        for alter_sql in _DUCKDB_ALTER_STMTS:
            conn.execute(alter_sql)
        conn.execute(_DUCKDB_CONTRACTS_SCHEMA_SQL)
        if pending_publication_alert_ids:
            conn.execute(_DUCKDB_PENDING_PUBLICATIONS_SCHEMA_SQL)
            conn.execute(
                "ALTER TABLE tv_staged_pending_publications "
                "ADD COLUMN IF NOT EXISTS content_sha256 VARCHAR"
            )
        existing_exec_rows = conn.execute(
            "SELECT alert_id FROM tv_staged_presets "
            "WHERE upper(COALESCE(status, '')) = 'EXECUTED_ARCHIVED'"
        ).fetchall()
        terminal_ids = {
            str(r[0]).strip().lower() for r in existing_exec_rows if r and r[0]
        } | exec_ledger_ids
        for p_item, r_tup in zip(presets, rows, strict=True):
            r_aid = str(r_tup[0]).strip().lower()
            r_stat = str(r_tup[-1]).strip().upper()
            if r_stat != "EXECUTED_ARCHIVED":
                fam = _preset_alert_id_family(p_item) | {r_aid}
                if fam & terminal_ids:
                    raise ValueError(f"Refused reactivation of EXECUTED_ARCHIVED alert_id {r_aid}")
        with TemporaryDirectory(dir=duckdb_path.parent, prefix="tv_staged_presets.tmp.") as td:
            tmp_pq = Path(td) / "tv_staged_presets.parquet"
            bak_pq = Path(td) / "tv_staged_presets.parquet.bak"
            had_prior_pq = False
            replaced_pq = False
            conn.execute("BEGIN TRANSACTION")
            try:
                if pending_publication_alert_ids:
                    conn.executemany(
                        "INSERT OR REPLACE INTO tv_staged_pending_publications "
                        "(alert_id, started_at_utc, content_sha256) VALUES (?, ?, ?)",
                        [
                            (
                                str(aid).strip().lower(),
                                now_iso,
                                pending_digest_map.get(str(aid).strip().lower(), ""),
                            )
                            for aid in pending_publication_alert_ids
                        ],
                    )
                conn.executemany(_DUCKDB_INSERT_SQL, rows)
                if contract_rows:
                    conn.executemany(_DUCKDB_CONTRACTS_INSERT_SQL, contract_rows)
                conn.table("tv_staged_presets").write_parquet(str(tmp_pq))
                if os.path.lexists(parquet_path):
                    st_dest = os.lstat(os.fspath(parquet_path))
                    if stat.S_ISDIR(st_dest.st_mode):
                        raise IsADirectoryError(
                            f"Refusing non-regular TV Parquet destination: {parquet_path}"
                        )
                    if stat.S_ISLNK(st_dest.st_mode):
                        raise OSError(f"Refusing symlink TV Parquet destination: {parquet_path}")
                    bak_pq.write_bytes(_read_regular_bytes_nofollow(parquet_path))
                    had_prior_pq = True
                os.replace(tmp_pq, parquet_path)
                replaced_pq = True
                conn.execute("COMMIT")
            except Exception:
                if replaced_pq:
                    with suppress(Exception):
                        if had_prior_pq and bak_pq.is_file():
                            os.replace(bak_pq, parquet_path)
                        else:
                            parquet_path.unlink(missing_ok=True)
                with suppress(Exception):
                    conn.execute("ROLLBACK")
                raise


def persist_tv_preset_duckdb(
    duckdb_path: Path,
    preset: Mapping[str, Any],
    *,
    source: str = "tv_bridge",
    meta: Mapping[str, Any] | None = None,
    status: str | None = None,
    input_form: str | None = None,
) -> None:
    """Persist a schema-validated semi-auto TV preset (qty=1, semi_auto_confirmed=False)."""
    meta_map = {str(preset["alert_id"]): meta} if meta and "alert_id" in preset else None
    persist_tv_presets_duckdb(
        duckdb_path,
        [preset],
        source=source,
        meta_by_alert_id=meta_map,
        status=status,
        input_form=input_form,
    )


def load_tv_staged_preset_audit_record(duckdb_path: Path, alert_id: str) -> dict[str, Any] | None:
    """Read back a staged preset + canonical active contract from a fresh DuckDB connection."""
    aid = str(alert_id or "").strip()
    if not aid or not duckdb_path.is_file():
        return None
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    with open_bounded_duckdb(duckdb_path, read_only=True) as conn:
        tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tv_staged_presets" not in tables:
            return None
        col_names = [str(r[0]) for r in conn.execute("DESCRIBE tv_staged_presets").fetchall()]
        row = conn.execute("SELECT * FROM tv_staged_presets WHERE alert_id = ?", [aid]).fetchone()
        if row is None:
            return None
        rec: dict[str, Any] = dict(zip(col_names, row, strict=True))
        if "tv_staged_preset_contracts" in tables:
            crow = conn.execute(
                "SELECT contract_schema_version, input_form, execution_mechanism, "
                "protective_order_mechanism, broker_entry_order_json, "
                "broker_protective_order_json, market_data_source_policy_json, contract_json "
                "FROM tv_staged_preset_contracts WHERE alert_id = ?",
                [aid],
            ).fetchone()
            if crow is not None:
                rec["contract_schema_version"] = crow[0]
                rec["input_form"] = crow[1]
                rec["execution_mechanism"] = crow[2]
                rec["protective_order_mechanism"] = crow[3]
                rec["broker_entry_order"] = json.loads(crow[4]) if crow[4] else None
                rec["broker_protective_order"] = json.loads(crow[5]) if crow[5] else None
                rec["market_data_source_policy"] = json.loads(crow[6]) if crow[6] else None
                rec["contract"] = json.loads(crow[7]) if crow[7] else None
                return rec
        rec.setdefault("contract_schema_version", "unknown")
        rec.setdefault("input_form", "unknown")
        rec.setdefault("execution_mechanism", "unknown")
        rec.setdefault("protective_order_mechanism", "unknown")
        rec.setdefault("broker_entry_order", None)
        rec.setdefault("broker_protective_order", None)
        rec.setdefault("market_data_source_policy", None)
        rec.setdefault("contract", None)
        return rec


@contextmanager
def _acquire_single_os_lock(
    lock_path: Path, *, attempts: int = _STAGED_LOCK_ATTEMPTS
) -> Generator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    path_lock = _get_staged_path_rlock(lock_path)
    depths: dict[Path, int] | None = getattr(_STAGED_LOCK_LOCAL, "depths", None)
    if depths is None:
        depths = {}
        _STAGED_LOCK_LOCAL.depths = depths
    with path_lock:
        cur_depth = depths.get(lock_path, 0)
        if cur_depth > 0:
            depths[lock_path] = cur_depth + 1
            try:
                yield
            finally:
                depths[lock_path] -= 1
            return
        if _fcntl is not None:
            with lock_path.open("a+", encoding="utf-8") as lock_fh:
                _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
                depths[lock_path] = 1
                try:
                    yield
                finally:
                    depths.pop(lock_path, None)
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)
            return
        from tier0_sota.live.merit import exclusive_file_lock

        with exclusive_file_lock(lock_path, attempts=attempts):
            depths[lock_path] = 1
            try:
                yield
            finally:
                depths.pop(lock_path, None)


@contextmanager
def _staged_path_rlock_only(
    target_path: Path, *, attempts: int = _STAGED_LOCK_ATTEMPTS
) -> Generator[None]:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    lp = target_path.with_name(f".{target_path.name}.lock").resolve()
    with _acquire_single_os_lock(lp, attempts=attempts):
        yield


@contextmanager
def _staged_file_lock(
    staged_path: Path, *, attempts: int = _STAGED_LOCK_ATTEMPTS
) -> Generator[None]:
    """Serialize staged JSON + shared DuckDB read/merge/write across threads & processes."""
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    db_path = _resolve_tv_audit_duckdb_path(staged_path)
    lock_paths = sorted(
        {
            staged_path.with_name(f".{staged_path.name}.lock").resolve(),
            db_path.with_name(f".{db_path.name}.lock").resolve(),
        }
    )
    if len(lock_paths) == 1:
        with _acquire_single_os_lock(lock_paths[0], attempts=attempts):
            yield
        return
    with (
        _acquire_single_os_lock(lock_paths[0], attempts=attempts),
        _acquire_single_os_lock(lock_paths[1], attempts=attempts),
    ):
        yield


def _validate_staged_price_stop_contract(
    row: Mapping[str, Any],
    *,
    label: str,
    require_prices: bool = True,
    allow_entry_limit_base: bool = False,
) -> None:
    """Enforce side ordering, Rule-612 stop tick parity, and <=2% stop cap on stored items."""
    tp = row.get("trigger_price")
    sp = row.get("stop_price")
    if tp is None and sp is None and not require_prices:
        return
    if isinstance(tp, bool) or not isinstance(tp, (int, float, Decimal)):
        raise ValueError(f"{label} missing finite positive trigger_price: {tp!r}")
    if isinstance(sp, bool) or not isinstance(sp, (int, float, Decimal)):
        raise ValueError(f"{label} missing finite positive stop_price: {sp!r}")
    tp_dec = _parse_strict_finite_decimal(tp, f"{label}.trigger_price")
    sp_dec = _parse_strict_finite_decimal(sp, f"{label}.stop_price")
    if tp_dec <= Decimal("0") or sp_dec <= Decimal("0"):
        raise ValueError(f"{label} trigger_price/stop_price must be strictly positive")
    _require_float_roundtrip_exact(tp_dec, f"{label}.trigger_price")
    _require_float_roundtrip_exact(sp_dec, f"{label}.stop_price")
    side = str(row.get("side") or "").strip().upper()
    if side not in {"BUY", "SELL"}:
        raise ValueError(f"{label} invalid side for price/stop validation: {side!r}")
    route_side: _risk.Side = "LONG" if side == "BUY" else "SHORT"
    if side == "BUY" and sp_dec >= tp_dec:
        raise ValueError(f"{label} violates BUY stop < trigger")
    if side == "SELL" and sp_dec <= tp_dec:
        raise ValueError(f"{label} violates SELL stop > trigger")
    q_stop = _risk.quantize_rule_612(sp_dec, side=route_side, is_stop=True)
    if sp_dec != q_stop:
        raise ValueError(f"{label} has off-grid Rule-612 stop_price {sp_dec} (expected {q_stop})")

    sess = str(row.get("session") or "").strip().upper()
    sp_map = row.get("session_order_presets")
    active_sp = sp_map.get(sess) if isinstance(sp_map, Mapping) else None
    if isinstance(active_sp, Mapping) and active_sp.get("initial_stop_price") is not None:
        init_d = _parse_strict_finite_decimal(
            active_sp.get("initial_stop_price"), f"{label}.initial_stop_price"
        )
        _require_float_roundtrip_exact(init_d, f"{label}.initial_stop_price")
        if init_d != q_stop:
            raise ValueError(
                f"{label} nested initial_stop_price {init_d} disagrees with stop_price {q_stop}"
            )

    # Validate derived/supplied entry_limit_price strictly against Rule-612 and profile.
    eff_allow_entry_base = allow_entry_limit_base and (
        row.get("schema_version") is None and row.get("input_form") != "tv_alert_v1"
    )
    lim_candidates: list[Decimal] = []
    if isinstance(active_sp, Mapping) and active_sp.get("entry_limit_price") is not None:
        raw_al = active_sp.get("entry_limit_price")
        al_d = _parse_strict_finite_decimal(raw_al, f"{label}.active_sp.entry_limit_price")
        _require_float_roundtrip_exact(al_d, f"{label}.active_sp.entry_limit_price")
        q_al = _risk.quantize_rule_612(al_d, side=route_side, is_stop=False)
        if al_d != q_al:
            raise ValueError(
                f"{label} active entry_limit_price {al_d} violates Rule-612 grid (expected {q_al})"
            )
        lim_candidates.append(al_d)
    if row.get("entry_limit_price") is not None:
        rl_d = _parse_strict_finite_decimal(
            row.get("entry_limit_price"), f"{label}.entry_limit_price"
        )
        _require_float_roundtrip_exact(rl_d, f"{label}.entry_limit_price")
        q_rl = _risk.quantize_rule_612(rl_d, side=route_side, is_stop=False)
        if rl_d != q_rl:
            raise ValueError(
                f"{label} entry_limit_price {rl_d} violates Rule-612 grid (expected {q_rl})"
            )
        lim_candidates.append(rl_d)
    if len(lim_candidates) == 2 and lim_candidates[0] != lim_candidates[1]:
        raise ValueError(
            f"{label} row entry_limit_price {lim_candidates[1]} disagrees with active preset "
            f"{lim_candidates[0]}"
        )
    if lim_candidates and sess in _VALID_SESSIONS_24X5:
        natr_raw = row.get("natr_pct")
        natr_for_prof = (
            _parse_strict_finite_decimal(natr_raw, f"{label}.natr_pct")
            if natr_raw is not None and not isinstance(natr_raw, bool)
            else Decimal("0.020")
        )
        _, prof_map = _eng.select_pooled_trailing_schedule(natr_for_prof)
        sess_prof = _eng.get_session_protection_profile(sess, prof_map)
        venue_u = str(row.get("venue") or "").strip().upper()
        entry_collar = (
            sess_prof.limit_collar_pct
            if sess != "RTH"
            else (_RTH_ENTRY_COLLAR_PCT if venue_u == "ALPACA" else Decimal("0"))
        )
        expected_lim = _eng.compute_collared_entry_limit_price(tp_dec, route_side, entry_collar)
        accepted_lims = {expected_lim}
        if sess == "RTH":
            accepted_lims.add(
                _eng.compute_collared_entry_limit_price(tp_dec, route_side, _RTH_ENTRY_COLLAR_PCT)
            )
            accepted_lims.add(
                _eng.compute_collared_entry_limit_price(tp_dec, route_side, Decimal("0"))
            )
        if lim_candidates[0] not in accepted_lims:
            raise ValueError(
                f"{label} entry_limit_price {lim_candidates[0]} disagrees with session profile "
                f"expected {sorted(accepted_lims)}"
            )

    exceeds_trigger_cap = abs(Fraction(tp_dec) - Fraction(q_stop)) > Fraction(
        _risk.MAX_STOP_LOSS_PCT
    ) * Fraction(tp_dec)
    if exceeds_trigger_cap:
        entry_limit_ok = False
        if eff_allow_entry_base and lim_candidates:
            lim_dec = lim_candidates[0]
            if lim_dec > Decimal("0"):
                init_ok = True
                if isinstance(active_sp, Mapping):
                    init_raw = active_sp.get("initial_stop_price")
                    if init_raw is None or isinstance(init_raw, bool):
                        init_ok = False
                    else:
                        init_dec = _parse_strict_finite_decimal(
                            init_raw, f"{label}.initial_stop_price"
                        )
                        init_ok = init_dec == q_stop
                side_order_ok = q_stop < lim_dec if side == "BUY" else q_stop > lim_dec
                if (
                    init_ok
                    and side_order_ok
                    and abs(Fraction(lim_dec) - Fraction(q_stop))
                    <= Fraction(_risk.MAX_STOP_LOSS_PCT) * Fraction(lim_dec)
                ):
                    entry_limit_ok = True
        if not entry_limit_ok:
            raise ValueError(f"{label} stop distance exceeds {_risk.MAX_STOP_LOSS_PCT}")
    for lim_chk in lim_candidates:
        if (side == "BUY" and q_stop >= lim_chk) or (side == "SELL" and q_stop <= lim_chk):
            raise ValueError(
                f"{label} stop_price {q_stop} violates causal {side} direction vs "
                f"executable entry_limit_price {lim_chk}"
            )
        if abs(Fraction(lim_chk) - Fraction(q_stop)) > Fraction(_risk.MAX_STOP_LOSS_PCT) * Fraction(
            lim_chk
        ):
            raise ValueError(
                f"{label} executable entry_limit_price {lim_chk} stop distance exceeds "
                f"{_risk.MAX_STOP_LOSS_PCT}"
            )


def _validate_broker_entry_order_lock(order_obj: Any, *, label: str) -> None:
    """Enforce qty==1 and fail-closed paper safety inside broker order metadata."""
    if order_obj is None:
        return
    if not isinstance(order_obj, Mapping):
        raise ValueError(f"{label} broker order metadata must be a mapping")
    if "qty" in order_obj:
        oq = order_obj.get("qty")
        if type(oq) is not int or oq != 1:
            raise ValueError(f"{label} broker order violates qty=1 lock: {oq!r}")
    if (
        "live_execution_enabled" in order_obj
        and order_obj.get("live_execution_enabled") is not False
    ):
        raise ValueError(f"{label} broker order violates live_execution_enabled=False lock")
    if "paper_only" in order_obj and order_obj.get("paper_only") is not True:
        raise ValueError(f"{label} broker order violates paper_only=True lock")
    if "semi_auto_confirmed" in order_obj and order_obj.get("semi_auto_confirmed") is not False:
        raise ValueError(f"{label} broker order violates semi_auto_confirmed=False lock")
    if "order_eligible" in order_obj and order_obj.get("order_eligible") is not False:
        raise ValueError(f"{label} broker order violates order_eligible=False lock")
    refuse_live_endpoints(order_obj)


def _validate_nested_preset_safety_locks(item: Mapping[str, Any], *, label: str) -> None:
    """Enforce paper/qty/confirm locks across top-level and ALL nested session/broker dicts."""
    _validate_broker_entry_order_lock(
        item.get("broker_entry_order"), label=f"{label}.broker_entry_order"
    )
    _validate_broker_entry_order_lock(
        item.get("broker_protective_order"), label=f"{label}.broker_protective_order"
    )
    sop = item.get("session_order_presets")
    if sop is not None:
        if not isinstance(sop, Mapping):
            raise ValueError(f"{label} session_order_presets must be a mapping")
        for s_key, s_obj in sop.items():
            if not isinstance(s_obj, Mapping):
                raise ValueError(f"{label} session_order_presets[{s_key!r}] must be a mapping")
            if "qty" in s_obj and (type(s_obj.get("qty")) is not int or s_obj.get("qty") != 1):
                raise ValueError(f"{label} ({s_key}) violates qty=1 lock")
            if "paper_only" in s_obj and s_obj.get("paper_only") is not True:
                raise ValueError(f"{label} ({s_key}) violates paper_only=True lock")
            if (
                "live_execution_enabled" in s_obj
                and s_obj.get("live_execution_enabled") is not False
            ):
                raise ValueError(f"{label} ({s_key}) violates live_execution_enabled=False lock")
            if "semi_auto_confirmed" in s_obj and s_obj.get("semi_auto_confirmed") is not False:
                raise ValueError(f"{label} ({s_key}) violates semi_auto_confirmed=False lock")
            if "order_eligible" in s_obj and s_obj.get("order_eligible") is not False:
                raise ValueError(f"{label} ({s_key}) violates order_eligible=False lock")
            _validate_broker_entry_order_lock(
                s_obj.get("broker_entry_order"), label=f"{label} ({s_key}).broker_entry_order"
            )
            _validate_broker_entry_order_lock(
                s_obj.get("broker_protective_order"),
                label=f"{label} ({s_key}).broker_protective_order",
            )
            refuse_live_endpoints(s_obj)


def _validate_existing_staged_preset_row(
    item: Any, *, contract: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Fail-closed validation of every pre-existing staged row before re-publishing."""
    if not isinstance(item, Mapping):
        raise ValueError("Pre-existing staged preset entry must be a JSON object")
    aid = str(item.get("alert_id") or "").strip().lower()
    if not aid or not _HEX_ALERT_ID_RE.fullmatch(aid):
        raise ValueError(f"Pre-existing staged preset has invalid alert_id: {aid!r}")
    if type(item.get("qty")) is not int or item.get("qty") != 1:
        raise ValueError(f"Pre-existing staged preset {aid} violates qty=1 lock")
    if item.get("semi_auto_confirmed") is not False:
        raise ValueError(
            f"Pre-existing staged preset {aid} violates semi_auto_confirmed=False lock"
        )
    if (
        ("paper_only" in item and item.get("paper_only") is not True)
        or ("live_execution_enabled" in item and item.get("live_execution_enabled") is not False)
        or ("order_eligible" in item and item.get("order_eligible") is not False)
    ):
        raise ValueError(f"Pre-existing staged preset {aid} violates paper-only safety lock")
    if "bar_confirmed" in item and item.get("bar_confirmed") is not True:
        raise ValueError(f"Pre-existing staged preset {aid} violates bar_confirmed lock")
    venue_u = str(item.get("venue") or "").strip().upper()
    vp = item.get("venue_profile")
    if not isinstance(vp, str) or vp not in _PAPER_VENUE_PROFILES:
        raise ValueError(f"Pre-existing staged preset {aid} has non-paper venue_profile {vp!r}")
    if venue_u and not vp.startswith(f"{venue_u}_"):
        raise ValueError(
            f"Pre-existing staged preset {aid} venue_profile {vp!r} "
            f"disagrees with venue {venue_u!r}"
        )
    _validate_nested_preset_safety_locks(item, label=f"Pre-existing staged preset {aid}")
    sop = item.get("session_order_presets")
    if isinstance(sop, Mapping):
        sess_u = str(item.get("session") or "").strip().upper()
        active_sp = sop.get(sess_u) if sess_u in sop else None
        if isinstance(active_sp, Mapping):
            if (
                ("paper_only" in active_sp and active_sp.get("paper_only") is not True)
                or (
                    "live_execution_enabled" in active_sp
                    and active_sp.get("live_execution_enabled") is not False
                )
                or (
                    "semi_auto_confirmed" in active_sp
                    and active_sp.get("semi_auto_confirmed") is not False
                )
            ):
                raise ValueError(
                    f"Pre-existing staged preset {aid} ({sess_u}) violates nested safety lock"
                )
            for om_key in ("order_type", "order_mode"):
                if active_sp.get(om_key) is not None and (
                    str(active_sp.get(om_key)).strip().upper()
                    != str(item.get("order_type") or "").strip().upper()
                ):
                    raise ValueError(
                        f"Pre-existing staged preset {aid} ({sess_u}) {om_key} "
                        "disagrees with order_type"
                    )
            for cb_key in ("limit_collar_bps", "collar_bps"):
                if (
                    active_sp.get(cb_key) is not None
                    and item.get("limit_collar_bps") is not None
                    and _parse_strict_finite_decimal(
                        active_sp.get(cb_key), f"{aid}.{sess_u}.{cb_key}"
                    )
                    != _parse_strict_finite_decimal(
                        item.get("limit_collar_bps"), f"{aid}.limit_collar_bps"
                    )
                ):
                    raise ValueError(
                        f"Pre-existing staged preset {aid} ({sess_u}) {cb_key} disagrees with "
                        f"limit_collar_bps"
                    )
            _validate_broker_entry_order_lock(
                active_sp.get("broker_entry_order"),
                label=f"Pre-existing staged preset {aid} ({sess_u})",
            )
    refuse_live_endpoints(item)
    _validate_strict_json_value(
        item,
        path=f"$.presets[{aid}]",
        allow_decimal_keys=_STAGED_STORE_DECIMAL_KEYS,
        _propagate_decimal_keys=True,
    )
    is_v1_schema = item.get("schema_version") == "tier0.tv-alert.v1"
    is_minimal_form = (
        item.get("schema_version") is None
        and isinstance(contract, Mapping)
        and contract.get("input_form") == "minimal"
    )
    if isinstance(contract, Mapping) and is_v1_schema and contract.get("input_form") == "minimal":
        raise ValueError(
            f"Pre-existing staged preset {aid} has tier0.tv-alert.v1 schema with minimal contract"
        )
    _validate_staged_price_stop_contract(
        item,
        label=f"Pre-existing staged preset {aid}",
        require_prices=True,
        allow_entry_limit_base=is_minimal_form,
    )
    return dict(item)


def _validate_existing_staged_contract_entry(
    key: Any, val: Any, *, row: Mapping[str, Any] | None = None
) -> tuple[str, dict[str, Any]]:
    """Fail-closed validation of every pre-existing preset_contracts_by_alert_id entry."""
    k_str = str(key).strip() if type(key) is str else ""
    if not k_str or not _HEX_ALERT_ID_RE.fullmatch(k_str):
        raise ValueError(f"Pre-existing contract key is invalid: {key!r}")
    if not isinstance(val, Mapping):
        raise ValueError(f"Pre-existing contract {k_str} must be a JSON object")
    if (
        val.get("alert_id") is not None
        and str(val.get("alert_id")).strip().lower() != k_str.lower()
    ):
        raise ValueError(
            f"Pre-existing contract {k_str} alert_id {val.get('alert_id')!r} mismatches key"
        )
    if type(val.get("qty")) is not int or val.get("qty") != 1:
        raise ValueError(f"Pre-existing contract {k_str} violates qty=1 lock")
    if val.get("semi_auto_confirmed") is not False:
        raise ValueError(f"Pre-existing contract {k_str} violates semi_auto_confirmed=False lock")
    if (
        val.get("live_execution_enabled") is not False
        or ("paper_only" in val and val.get("paper_only") is not True)
        or ("order_eligible" in val and val.get("order_eligible") is not False)
    ):
        raise ValueError(f"Pre-existing contract {k_str} violates paper-only/order_eligible lock")
    if "venue_profile" in val and val.get("venue_profile") is not None:
        vp = val.get("venue_profile")
        if not isinstance(vp, str) or vp not in _PAPER_VENUE_PROFILES:
            raise ValueError(f"Pre-existing contract {k_str} has non-paper venue_profile {vp!r}")
    _validate_broker_entry_order_lock(
        val.get("broker_entry_order"), label=f"Pre-existing contract {k_str}"
    )
    if row is not None:
        if val.get("alert_id") is None:
            raise ValueError(f"Pre-existing contract {k_str} missing internal alert_id binding")
        row_sym = str(row.get("symbol") or "").strip().upper()
        c_sym = str(val.get("symbol") or "").strip().upper()
        if row_sym and c_sym != row_sym:
            raise ValueError(
                f"Pre-existing contract {k_str} symbol {c_sym!r} mismatches preset {row_sym!r}"
            )
        row_side = str(row.get("side") or "").strip().upper()
        c_side = str(val.get("side") or "").strip().upper()
        if row_side and c_side != row_side:
            raise ValueError(
                f"Pre-existing contract {k_str} side {c_side!r} mismatches preset {row_side!r}"
            )
        row_sess = str(row.get("session") or "").strip().upper()
        c_sess = str(val.get("session") or "").strip().upper()
        if row_sess and c_sess != row_sess:
            raise ValueError(
                f"Pre-existing contract {k_str} session {c_sess!r} mismatches preset {row_sess!r}"
            )
        row_eo = row.get("broker_entry_order")
        c_eo = val.get("broker_entry_order")
        if isinstance(row_eo, Mapping) and isinstance(c_eo, Mapping) and row_eo != c_eo:
            raise ValueError(f"Pre-existing contract {k_str} broker_entry_order mismatches preset")
        for _pf_key in ("trigger_price", "stop_price", "limit_collar_bps"):
            rv = row.get(_pf_key)
            cv = val.get(_pf_key)
            if (
                rv is not None
                and cv is not None
                and _parse_strict_finite_decimal(rv, _pf_key)
                != _parse_strict_finite_decimal(cv, f"contract.{_pf_key}")
            ):
                raise ValueError(
                    f"Pre-existing contract {k_str} {_pf_key}={cv!r} mismatches preset {rv!r}"
                )
        if row.get("schema_version") == "tier0.tv-alert.v1" and val.get("input_form") == "minimal":
            raise ValueError(
                f"Pre-existing contract {k_str} claims minimal input_form on tier0.tv-alert.v1"
            )
    refuse_live_endpoints(val)
    _validate_strict_json_value(
        val, path=f"$.contracts[{k_str}]", allow_decimal_keys=_STAGED_STORE_DECIMAL_KEYS
    )
    c_is_minimal = val.get("input_form") == "minimal" and (
        row is None or row.get("schema_version") is None
    )
    _validate_staged_price_stop_contract(
        val,
        label=f"Pre-existing contract {k_str}",
        require_prices=False,
        allow_entry_limit_base=c_is_minimal,
    )
    return k_str, dict(val)


def _load_and_validate_existing_staged_store(
    staged_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Read and strictly validate top-level flags, rows, and contracts from staged JSON store."""
    if not _assert_regular_if_present(staged_path, label="staged preset file"):
        return {}, {}
    raw_existing_text = _read_regular_bytes_nofollow(staged_path).decode("utf-8")
    loaded = _loads_strict_json(raw_existing_text, exact_staged_store=True)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Existing staged presets file is not a JSON object: {staged_path}")
    if "schema_version" in loaded and loaded.get("schema_version") != "tier0.staged-tv-presets.v1":
        raise ValueError(
            f"Unsupported staged preset store schema_version: {loaded.get('schema_version')!r}"
        )
    if (
        ("paper_only" in loaded and loaded.get("paper_only") is not True)
        or (
            "live_execution_enabled" in loaded and loaded.get("live_execution_enabled") is not False
        )
        or ("semi_auto_confirmed" in loaded and loaded.get("semi_auto_confirmed") is not False)
        or ("order_eligible" in loaded and loaded.get("order_eligible") is not False)
    ):
        raise ValueError(
            "Existing staged preset store violates top-level paper-only/confirmation lock"
        )
    refuse_live_endpoints(loaded)

    raw_contracts = loaded.get("preset_contracts_by_alert_id")
    raw_contracts_map: Mapping[str, Any] = {}
    if raw_contracts is not None:
        if not isinstance(raw_contracts, Mapping):
            raise ValueError("Existing preset_contracts_by_alert_id must be a mapping")
        raw_contracts_map = raw_contracts

    merged_presets: dict[str, dict[str, Any]] = {}
    raw_existing_presets = loaded.get("presets")
    if raw_existing_presets is not None:
        if not isinstance(raw_existing_presets, list):
            raise ValueError("Existing staged presets 'presets' field must be a list")
        raw_contracts_lower = {
            str(k).strip().lower(): v for k, v in raw_contracts_map.items() if type(k) is str
        }
        for item in raw_existing_presets:
            raw_aid = (
                str(item.get("alert_id") or "").strip().lower() if isinstance(item, Mapping) else ""
            )
            raw_c = raw_contracts_lower.get(raw_aid) if raw_aid else None
            validated_item = _validate_existing_staged_preset_row(
                item, contract=raw_c if isinstance(raw_c, Mapping) else None
            )
            aid = str(validated_item["alert_id"]).strip().lower()
            validated_item["alert_id"] = aid
            if aid in merged_presets:
                raise ValueError(f"Duplicate alert_id in existing staged presets store: {aid!r}")
            merged_presets[aid] = validated_item

    merged_contracts: dict[str, dict[str, Any]] = {}
    for k, v in raw_contracts_map.items():
        ck, cv = _validate_existing_staged_contract_entry(
            k, v, row=merged_presets.get(str(k).strip().lower()) if type(k) is str else None
        )
        ck_low = ck.lower()
        cv["alert_id"] = ck_low
        if ck_low in merged_contracts:
            raise ValueError(f"Duplicate contract key in staged store: {ck!r}")
        merged_contracts[ck_low] = cv
    return merged_presets, merged_contracts


def _persist_staged_preset_batch_locked(
    staged_path: Path,
    presets: Sequence[Mapping[str, Any]],
    *,
    source: str,
    status: str = "ACTIVE_STAGED",
    input_form: str = "tv_alert_v1",
) -> list[dict[str, Any]]:
    """Pre-validate prior store + merged JSON BEFORE committing DuckDB/Parquet & staged JSON."""
    if not presets:
        raise ValueError("Cannot persist an empty preset batch")
    if status != "ACTIVE_STAGED":
        raise ValueError(f"Active staged store refuses non-ACTIVE_STAGED batch status {status!r}")
    _require_native_bridge_path(staged_path)
    audit_db = _resolve_tv_audit_duckdb_path(staged_path)
    _require_native_bridge_path(audit_db)

    prepared: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    seen_batch_digests: dict[str, str] = {}
    for preset in presets:
        aid = str(preset.get("alert_id") or "").strip().lower()
        if not aid or not _HEX_ALERT_ID_RE.fullmatch(aid):
            raise ValueError("Staged preset must carry a stable non-empty hex alert_id")
        p_norm = dict(preset)
        p_norm["alert_id"] = aid
        p_digest = _preset_pending_content_sha256(p_norm)
        if aid in seen_batch_digests:
            if seen_batch_digests[aid] != p_digest:
                raise ValueError(f"Duplicate alert_id in staged batch: {aid!r}")
            continue
        seen_batch_digests[aid] = p_digest
        refuse_live_endpoints(p_norm)
        qty_val = p_norm.get("qty")
        vp_chk = _opt_db_str(p_norm.get("venue_profile"))
        v_chk = str(p_norm.get("venue") or "IBKR").strip().upper()
        if (
            p_norm.get("semi_auto_confirmed") is not False
            or type(qty_val) is not int
            or qty_val != 1
            or ("paper_only" in p_norm and p_norm.get("paper_only") is not True)
            or (
                "live_execution_enabled" in p_norm
                and p_norm.get("live_execution_enabled") is not False
            )
            or ("order_eligible" in p_norm and p_norm.get("order_eligible") is not False)
            or vp_chk is None
            or vp_chk not in _PAPER_VENUE_PROFILES
            or not vp_chk.startswith(f"{v_chk}_")
        ):
            raise ValueError(f"Staged preset {aid} violates qty=1 / paper-only safety locks")
        _validate_nested_preset_safety_locks(p_norm, label=f"Staged preset {aid}")
        _validate_strict_json_value(
            p_norm,
            path=f"$.preset[{aid}]",
            allow_decimal_keys=_STAGED_STORE_DECIMAL_KEYS,
        )
        _validate_staged_price_stop_contract(
            p_norm,
            label=f"Staged preset {aid}",
            require_prices=True,
            allow_entry_limit_base=(
                input_form == "minimal" and p_norm.get("schema_version") is None
            ),
        )
        contract = extract_active_preset_contract(p_norm, input_form=input_form)
        prepared.append((aid, p_norm, contract))

    eff_manifest_dir = (
        staged_path.parent.parent
        if staged_path.parent.name == "tv_sota_pack"
        else staged_path.parent
    )
    with _staged_file_lock(staged_path):
        merged_presets, merged_contracts = _load_and_validate_existing_staged_store(staged_path)
        (
            _active_audit_ids,
            archived_audit_ids,
            pending_digests,
            executed_archived_ids,
        ) = _load_audit_staged_state_full(audit_db)
        exec_evidence_ids = _collect_executed_tv_alert_ids(eff_manifest_dir)
        executed_all = executed_archived_ids | exec_evidence_ids
        # Reconcile archived/executed rows (full legacy+canonical family) surviving on JSON.
        archived_low = {a.lower() for a in archived_audit_ids}
        for stale_arch in list(merged_presets.keys()):
            stale_fam = _preset_alert_id_family(merged_presets[stale_arch]) | {stale_arch.lower()}
            if stale_fam & executed_all or stale_fam & archived_low:
                merged_presets.pop(stale_arch, None)
                merged_contracts.pop(stale_arch, None)
        stale_pending: list[str] = []
        unresolved_pending: dict[str, str] = {}
        for p_aid, p_digest in pending_digests.items():
            p_low = p_aid.lower()
            matched_row = next(
                (
                    row
                    for ek, row in merged_presets.items()
                    if ek.lower() == p_low or p_low in _preset_alert_id_family(row)
                ),
                None,
            )
            if p_low in archived_low or (
                matched_row is not None
                and bool(p_digest)
                and _preset_pending_content_sha256(matched_row) == p_digest
            ):
                stale_pending.append(p_aid)
            else:
                unresolved_pending[p_low] = p_digest
        if stale_pending:
            _clear_staged_publications_pending(audit_db, sorted(stale_pending))

        batch_aids = [aid for aid, _, _ in prepared]
        for aid, p_copy, contract in prepared:
            aid_fam = _preset_alert_id_family(p_copy) | {aid.lower()}
            if aid_fam & executed_all:
                raise ValueError(f"Refused reactivation of EXECUTED_ARCHIVED alert_id {aid}")
            pend_hit = next((pk for pk in aid_fam if pk in unresolved_pending), None)
            if pend_hit is not None:
                exp_dig = unresolved_pending[pend_hit]
                if not exp_dig or _preset_pending_content_sha256(p_copy) != exp_dig:
                    raise ValueError(
                        f"Pending publication digest mismatch during recovery for alert_id {aid}"
                    )
            for ek in list(merged_presets.keys()):
                if ek != aid and (
                    (_preset_alert_id_family(merged_presets[ek]) | {ek.lower()}) & aid_fam
                ):
                    merged_presets.pop(ek, None)
                    merged_contracts.pop(ek, None)
            merged_presets[aid] = p_copy
            merged_contracts[aid] = contract

        merged_doc = {
            "schema_version": "tier0.staged-tv-presets.v1",
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "paper_only": True,
            "semi_auto_confirmed": False,
            "live_execution_enabled": False,
            "presets": list(merged_presets.values()),
            "preset_contracts_by_alert_id": merged_contracts,
        }
        rendered_json = _render_strict_json_text(merged_doc)

        persist_tv_presets_duckdb(
            audit_db,
            [p_copy for _, p_copy, _ in prepared],
            source=source,
            status=status,
            input_form=input_form,
            pending_publication_alert_ids=batch_aids,
        )
        _atomic_write_json(staged_path, merged_doc, pre_rendered_text=rendered_json)
        _clear_staged_publications_pending(audit_db, batch_aids)
    return [c for _, _, c in prepared]


def persist_staged_preset_record(
    staged_path: Path,
    preset: Mapping[str, Any],
    *,
    source: str,
    status: str = "ACTIVE_STAGED",
    input_form: str = "tv_alert_v1",
) -> dict[str, Any]:
    """Commit DuckDB audit first, then merge-upsert staged JSON preserving valid prior tickets."""
    return _persist_staged_preset_batch_locked(
        staged_path,
        [preset],
        source=source,
        status=status,
        input_form=input_form,
    )[0]


def sync_tv_audit_duckdb_snapshot(duckdb_path: Path) -> bool:
    """Idempotently migrate an existing TV audit DuckDB to 30 cols and export Parquet snapshot."""
    if not duckdb_path.is_file():
        return False
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    parquet_path = duckdb_path.with_name("tv_staged_presets.parquet")
    with _staged_path_rlock_only(duckdb_path), open_bounded_duckdb(duckdb_path) as conn:
        conn.execute(_DUCKDB_BASE_SCHEMA_SQL)
        for alter_sql in _DUCKDB_ALTER_STMTS:
            conn.execute(alter_sql)
        with TemporaryDirectory(dir=duckdb_path.parent, prefix="tv_staged_presets.tmp.") as td:
            tmp_pq = Path(td) / "tv_staged_presets.parquet"
            conn.table("tv_staged_presets").write_parquet(str(tmp_pq))
            os.replace(tmp_pq, parquet_path)
    return True


def load_tv_audit_summary(duckdb_path: Path) -> dict[str, Any]:
    """Read-only summary of tv_half_auto_audit.duckdb without creating missing files."""
    empty: dict[str, Any] = {
        "audit_rows": 0,
        "by_source": {},
        "by_status": {},
        "distinct_symbols": [],
        "parquet_snapshot_present": duckdb_path.with_name("tv_staged_presets.parquet").is_file(),
    }
    if not duckdb_path.is_file():
        return empty
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    try:
        with open_bounded_duckdb(duckdb_path, read_only=True) as conn:
            tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
            if "tv_staged_presets" not in tables:
                return empty
            col_names = {str(r[0]) for r in conn.execute("DESCRIBE tv_staged_presets").fetchall()}
            total_row = conn.execute(
                "SELECT COUNT(DISTINCT alert_id) FROM tv_staged_presets"
            ).fetchone()
            by_src_rows = conn.execute(
                "SELECT COALESCE(source, 'unknown'), COUNT(DISTINCT alert_id) "
                "FROM tv_staged_presets GROUP BY 1 ORDER BY 1"
            ).fetchall()
            by_status_rows = (
                conn.execute(
                    "SELECT COALESCE(status, 'ACTIVE_STAGED'), COUNT(DISTINCT alert_id) "
                    "FROM tv_staged_presets GROUP BY 1 ORDER BY 1"
                ).fetchall()
                if "status" in col_names
                else []
            )
            sym_rows = conn.execute(
                "SELECT DISTINCT symbol FROM tv_staged_presets "
                "WHERE symbol IS NOT NULL ORDER BY symbol"
            ).fetchall()
    except OSError:
        return empty
    return {
        "audit_rows": int(total_row[0]) if total_row and total_row[0] is not None else 0,
        "by_source": {str(src): int(cnt) for src, cnt in by_src_rows},
        "by_status": {str(st): int(cnt) for st, cnt in by_status_rows},
        "distinct_symbols": [str(r[0]) for r in sym_rows],
        "parquet_snapshot_present": duckdb_path.with_name("tv_staged_presets.parquet").is_file(),
    }


def _resolve_default_paper_venue_profile(venue: str) -> str:
    vu = venue.strip().upper()
    if vu == "IBKR":
        return "IBKR_PAPER_4002"
    from tier0_sota.live.paper_farm import resolve_alpaca_paper_venue_profile

    return resolve_alpaca_paper_venue_profile()[0]


def _parse_strict_finite_decimal(value: Any, name: str) -> Decimal:
    """Parse finite non-bool numeric value into Decimal after exponent preflight."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if not isinstance(value, (str, int, float, Decimal)):
        raise ValueError(f"Invalid {name}: {value!r}")
    _preflight_numeric_token(value, label=name, allow_zero=True)
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {name}: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{name} must be finite, got {value!r}")
    return dec


def validate_native_trailing_stop_params(
    *,
    trail_price: Any = None,
    trail_percent: Any = None,
    ref_price: Any = None,
    session: str = "RTH",
) -> tuple[Decimal | None, Decimal | None]:
    """Enforce RTH-only, exclusive, finite positive-after-quantization trail within cap."""
    sess = str(session or "").strip().upper()
    if sess != "RTH":
        raise ValueError(
            f"Native trailing stop is unsupported in off-hours session {sess!r}; RTH only"
        )
    has_price = trail_price is not None
    has_pct = trail_percent is not None
    if has_price == has_pct:
        raise ValueError("Specify exactly one of trail_price or trail_percent")
    if has_pct:
        pct_d = _parse_strict_finite_decimal(trail_percent, "trail_percent")
        max_pct = _risk.MAX_STOP_LOSS_PCT * Decimal("100")
        if pct_d <= Decimal("0") or pct_d > max_pct:
            raise ValueError(f"trail_percent {pct_d} must be in (0, {max_pct}]")
        q_pct = pct_d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if q_pct <= Decimal("0") or q_pct > max_pct:
            raise ValueError(
                f"Quantized trail_percent {q_pct} (from {pct_d}) outside (0, {max_pct}]"
            )
        return None, q_pct
    price_d = _parse_strict_finite_decimal(trail_price, "trail_price")
    if price_d <= Decimal("0"):
        raise ValueError(f"trail_price must be strictly positive, got {price_d}")
    if ref_price is None:
        raise ValueError("ref_price is required to enforce strategy cap for trail_price")
    ref_d = _parse_strict_finite_decimal(ref_price, "ref_price")
    if ref_d <= Decimal("0"):
        raise ValueError(f"ref_price must be strictly positive, got {ref_d}")
    max_price = ref_d * _risk.MAX_STOP_LOSS_PCT
    if price_d > max_price:
        raise ValueError(
            f"trail_price {price_d} exceeds strategy cap {max_price} "
            f"({_risk.MAX_STOP_LOSS_PCT * Decimal('100')}% of {ref_d})"
        )
    tick = _risk.tick_size_for(ref_d)
    q_price = price_d.quantize(tick, rounding=ROUND_HALF_UP)
    if q_price <= Decimal("0") or q_price > max_price:
        raise ValueError(
            f"Quantized trail_price {q_price} (from {price_d}) outside (0, {max_price}]"
        )
    return q_price, None


def build_validated_alpaca_rth_trailing_stop_request(
    *,
    symbol: str,
    qty: int,
    side: str,
    client_order_id: str,
    trail_price: Any = None,
    trail_percent: Any = None,
    ref_price: Any = None,
    time_in_force: str = "DAY",
    session: str = "RTH",
    extended_hours: bool = False,
) -> Any:
    """Build a fail-closed RTH TrailingStopOrderRequest enforcing positive trail & cap."""
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import TrailingStopOrderRequest

    sym = TvAlertV1._clean_symbol(symbol)
    if isinstance(qty, bool) or type(qty) is not int or qty < 1:
        raise ValueError(f"Trailing stop requires positive whole-share integer qty, got {qty!r}")
    side_u = str(side or "").strip().upper()
    if side_u in {"BUY", "LONG"}:
        exit_side = OrderSide.SELL
    elif side_u in {"SELL", "SHORT"}:
        exit_side = OrderSide.BUY
    else:
        raise ValueError(f"Unsupported side: {side!r}")
    if not isinstance(extended_hours, bool) or extended_hours is not False:
        raise ValueError(
            f"Native TrailingStopOrderRequest requires extended_hours=False, got {extended_hours!r}"
        )
    tif_u = str(time_in_force or "").strip().upper()
    if tif_u not in _ELIGIBLE_ALPACA_TIF:
        raise ValueError(
            "Native TrailingStopOrderRequest requires time_in_force in DAY/GTC, "
            f"got {time_in_force!r}"
        )
    cid = str(client_order_id or "").strip()
    if not cid:
        raise ValueError("client_order_id must be non-empty")

    q_price, q_pct = validate_native_trailing_stop_params(
        trail_price=trail_price,
        trail_percent=trail_percent,
        ref_price=ref_price,
        session=session,
    )
    tif_enum = TimeInForce.DAY if tif_u == "DAY" else TimeInForce.GTC
    if q_pct is not None:
        return TrailingStopOrderRequest(
            symbol=sym,
            qty=qty,
            side=exit_side,
            trail_percent=float(q_pct),
            time_in_force=tif_enum,
            extended_hours=False,
            client_order_id=cid,
        )
    if q_price is None:
        raise ValueError("Specify exactly one of trail_price or trail_percent")
    return TrailingStopOrderRequest(
        symbol=sym,
        qty=qty,
        side=exit_side,
        trail_price=float(q_price),
        time_in_force=tif_enum,
        extended_hours=False,
        client_order_id=cid,
    )


def _r_lock_ladder_from_stop(
    *, entry_limit: Decimal, be_price: Decimal, stop_price: Decimal, side: _risk.Side
) -> tuple[Decimal, Decimal, Decimal]:
    """+1R/+2R/+3R lock prices for an entry limit and its accepted stop.

    The same arithmetic as tier0_sota.live.paper_farm.build_symbol_24x5_session_presets, so a
    preset whose stop is the profile default keeps the ladder that builder published.
    """
    sign = Decimal("1") if side == "LONG" else Decimal("-1")
    tick = _risk.tick_size_for(entry_limit)
    risk_r = max(tick, abs(entry_limit - stop_price))

    def beyond(price: Decimal, floor: Decimal) -> bool:
        return price > floor if side == "LONG" else price < floor

    def rung(r_multiple: str) -> Decimal:
        return _risk.quantize_rule_612(
            max(_risk.TICK_SUB_DOLLAR, entry_limit + sign * Decimal(r_multiple) * risk_r),
            side=side,
            is_stop=True,
        )

    lock1 = rung("0.45")
    if not beyond(lock1, be_price):
        step = max(
            tick,
            (Decimal("0.10") * risk_r).quantize(
                tick, rounding=ROUND_CEILING if side == "LONG" else ROUND_FLOOR
            ),
        )
        lock1 = _risk.quantize_rule_612(
            max(_risk.TICK_SUB_DOLLAR, be_price + sign * step), side=side, is_stop=True
        )
        if not beyond(lock1, be_price):
            lock1 = max(_risk.TICK_SUB_DOLLAR, be_price + sign * tick)
    lock2 = rung("1.35")
    if not beyond(lock2, lock1):
        lock2 = max(_risk.TICK_SUB_DOLLAR, lock1 + sign * tick)
    lock3 = rung("2.35")
    if not beyond(lock3, lock2):
        lock3 = max(_risk.TICK_SUB_DOLLAR, lock2 + sign * tick)
    return lock1, lock2, lock3


def sync_active_session_stop_and_collar(
    session_presets: Mapping[str, dict[str, Any]],
    *,
    session: str,
    route_side: _risk.Side,
    stop_price: Decimal,
    limit_collar_pct: Decimal,
) -> dict[str, Any]:
    """Align active session stop, stop-limit collar, and R-lock ladder with validated stop_price."""
    sess = session.strip().upper()
    active_sp = session_presets[sess]
    active_sp["initial_stop_price"] = float(stop_price)
    if sess == "RTH":
        active_sp["stop_limit_price"] = None
    else:
        active_sp["stop_limit_price"] = float(
            _eng.compute_collared_limit_price(stop_price, route_side, limit_collar_pct)
        )
    lock1, lock2, lock3 = _r_lock_ladder_from_stop(
        entry_limit=Decimal(str(active_sp["entry_limit_price"])),
        be_price=Decimal(str(active_sp["be_plus_fee_price"])),
        stop_price=stop_price,
        side=route_side,
    )
    active_sp["lock_at_1r"] = float(lock1)
    active_sp["lock_at_2r"] = float(lock2)
    active_sp["lock_at_3r"] = float(lock3)
    return active_sp


def validate_rth_oto_stop_feasibility(
    *,
    venue: str,
    session: str,
    route_side: _risk.Side,
    ref_price: Decimal,
    entry_limit_price: Decimal,
    stop_price: Decimal,
    profile_stop_price: Decimal | None = None,
) -> None:
    """Enforce executable entry-limit & trigger stop <= MAX_STOP_LOSS_PCT across ALL sessions."""
    vu = venue.strip().upper()
    sess_u = session.strip().upper()
    stops_to_check: list[Decimal] = [stop_price]
    if profile_stop_price is not None and profile_stop_price != stop_price:
        stops_to_check.append(profile_stop_price)
    is_alp_rth = vu == "ALPACA" and sess_u == "RTH"
    if vu == "IBKR" and sess_u == "RTH":
        for s_px in stops_to_check:
            if (route_side == "LONG" and s_px >= entry_limit_price) or (
                route_side == "SHORT" and s_px <= entry_limit_price
            ):
                raise ValueError(
                    f"{sess_u} stop {s_px} violates causal {route_side} direction from "
                    f"entry_limit_price {entry_limit_price}"
                )
            lim_exceeds = abs(Fraction(entry_limit_price) - Fraction(s_px)) > Fraction(
                _risk.MAX_STOP_LOSS_PCT
            ) * Fraction(entry_limit_price)
            if lim_exceeds:
                raise ValueError(
                    f"{sess_u} stop {s_px} exceeds immutable risk cap {_risk.MAX_STOP_LOSS_PCT} "
                    f"from executable entry_limit_price {entry_limit_price}"
                )
        return
    bases_to_check: tuple[tuple[str, Decimal], ...] = (
        (("entry_limit_price", entry_limit_price), ("trigger_price", ref_price))
        if is_alp_rth
        else (("entry_limit_price", entry_limit_price),)
    )
    for base_label, base_px in bases_to_check:
        for s_px in stops_to_check:
            if is_alp_rth:
                if route_side == "LONG":
                    if s_px > base_px - _ALPACA_OTO_MIN_STOP_DISTANCE:
                        raise ValueError(
                            f"RTH OTO BUY stop {s_px} violates Alpaca minimum $0.01 distance "
                            f"from {base_label} {base_px}"
                        )
                elif s_px < base_px + _ALPACA_OTO_MIN_STOP_DISTANCE:
                    raise ValueError(
                        f"RTH OTO SELL stop {s_px} violates Alpaca minimum $0.01 distance "
                        f"from {base_label} {base_px}"
                    )
            if abs(Fraction(base_px) - Fraction(s_px)) > Fraction(
                _risk.MAX_STOP_LOSS_PCT
            ) * Fraction(base_px):
                raise ValueError(
                    f"{sess_u} stop {s_px} exceeds immutable risk cap {_risk.MAX_STOP_LOSS_PCT} "
                    f"from {base_label} {base_px}"
                )


def validate_session_preset_contract(
    *,
    session: Any,
    side: Any,
    venue: Any,
    qty: Any,
    natr_pct: Any,
    order_type: Any = None,
    limit_collar_bps: Any = None,
    trailing_schedule: Any = None,
    wire_fields: Mapping[str, Any] | None = None,
    ref_price: Decimal | None = None,
    semi_auto_confirmed: Any = None,
    live_execution_enabled: Any = None,
    paper_only: Any = None,
    validate_local_stop_price: bool = False,
) -> dict[str, Any]:
    """Unified fail-closed session contract for both minimal and TradingView v1 presets."""
    if isinstance(qty, bool) or type(qty) is not int or qty != 1:
        raise ValueError(f"Semi-auto preset requires whole-share qty == 1, got {qty!r}")
    if semi_auto_confirmed is not None and semi_auto_confirmed is not False:
        raise ValueError(
            f"Semi-auto preset requires semi_auto_confirmed=False, got {semi_auto_confirmed!r}"
        )
    if live_execution_enabled is not None and live_execution_enabled is not False:
        raise ValueError(
            "Semi-auto preset requires live_execution_enabled=False, "
            f"got {live_execution_enabled!r}"
        )
    if paper_only is not None and paper_only is not True:
        raise ValueError(f"Semi-auto preset requires paper_only=True, got {paper_only!r}")

    sd_raw = str(side or "").strip().upper()
    if sd_raw not in {"BUY", "SELL", "LONG", "SHORT"}:
        raise ValueError(f"Unsupported side {side!r}")
    out_side: Literal["BUY", "SELL"] = "BUY" if sd_raw in {"BUY", "LONG"} else "SELL"
    route_side: _risk.Side = "LONG" if out_side == "BUY" else "SHORT"

    sess = str(session or "").strip().upper()
    if sess not in _VALID_SESSIONS_24X5:
        raise ValueError(f"Unsupported or closed session {session!r}")

    vu = str(venue or "").strip().upper()
    if vu not in {"IBKR", "ALPACA"}:
        raise ValueError(f"TV preset venue must be IBKR or ALPACA, got {venue!r}")

    if vu == "ALPACA" and route_side == "SHORT" and sess == "OVERNIGHT":
        raise ValueError(
            "ALPACA overnight SHORT unsupported: "
            "ALPACA_OVERNIGHT_SHORT_UNSUPPORTED_ROUTE_IBKR_OR_INVERSE"
        )

    natr_d = _parse_strict_finite_decimal(natr_pct, "natr_pct")
    if natr_d <= Decimal("0") or natr_d > Decimal("1"):
        raise ValueError(f"Invalid natr_pct: {natr_d!r} (expected in (0, 1])")

    expected_sched, profiles = _eng.select_pooled_trailing_schedule(natr_d)
    prof = _eng.get_session_protection_profile(sess, profiles)

    if trailing_schedule is not None:
        if not isinstance(trailing_schedule, str):
            raise ValueError(f"Invalid trailing_schedule: {trailing_schedule!r}")
        req_sched = trailing_schedule.strip()
        if req_sched not in _eng.POOLED_TRAILING_SCHEDULES:
            raise ValueError(f"Unsupported trailing_schedule: {req_sched!r}")
        if req_sched != expected_sched:
            raise ValueError(
                f"trailing_schedule {req_sched!r} mismatches NATR (expected {expected_sched!r})"
            )
    else:
        req_sched = expected_sched

    if order_type is not None:
        if not isinstance(order_type, str):
            raise ValueError(f"Invalid order_type: {order_type!r}")
        eff_order_type = order_type.strip().upper()
    else:
        eff_order_type = prof.order_mode

    if sess != "RTH" and eff_order_type != "STOP_LIMIT":
        raise ValueError(f"Off-hours session {sess} requires STOP_LIMIT, got {eff_order_type!r}")
    if eff_order_type != prof.order_mode:
        raise ValueError(
            f"Order type {eff_order_type!r} disagrees with native session profile "
            f"{prof.order_mode!r} for {sess}"
        )

    expected_collar_bps = prof.limit_collar_pct * Decimal("10000")
    if limit_collar_bps is None:
        if sess != "RTH":
            raise ValueError(
                f"Off-hours session {sess} requires explicit finite limit_collar_bps > 0 "
                f"(expected {expected_collar_bps})"
            )
        collar_d = expected_collar_bps
    else:
        collar_d = _parse_strict_finite_decimal(limit_collar_bps, "limit_collar_bps")
        if not (Decimal("0") <= collar_d <= Decimal("100")):
            raise ValueError(f"limit_collar_bps must be between 0 and 100, got {collar_d}")
        if sess != "RTH" and collar_d <= Decimal("0"):
            raise ValueError(
                f"Off-hours session {sess} requires STOP_LIMIT with limit_collar_bps > 0, "
                f"got {collar_d}"
            )
        if collar_d != expected_collar_bps:
            raise ValueError(
                f"limit_collar_bps {collar_d} disagrees with native session profile "
                f"{expected_collar_bps} for {sess}"
            )

    validated_local_stop: Decimal | None = None
    if wire_fields is not None:
        is_ext = sess != "RTH"
        expected_tif = "DAY" if is_ext else "GTC"
        expected_cls = "SIMPLE" if is_ext else "OTO"

        if "manual_confirmation" in wire_fields and wire_fields["manual_confirmation"] is not None:
            mc_val = wire_fields["manual_confirmation"]
            if not isinstance(mc_val, bool) or mc_val is not True:
                raise ValueError(
                    f"Semi-auto staging requires manual_confirmation=True, got {mc_val!r}"
                )

        for borrow_key in ("shortable", "easy_to_borrow"):
            if borrow_key in wire_fields and wire_fields[borrow_key] is not None:
                b_val = wire_fields[borrow_key]
                if not isinstance(b_val, bool):
                    raise ValueError(f"{borrow_key} must be boolean, got {b_val!r}")
                if out_side == "SELL" and b_val is False:
                    raise ValueError(
                        f"SELL preset rejected for non-ETB symbol ({borrow_key}=False)"
                    )

        if "extended_hours" in wire_fields and wire_fields["extended_hours"] is not None:
            ext_val = wire_fields["extended_hours"]
            if not isinstance(ext_val, bool):
                raise ValueError(f"extended_hours must be boolean, got {ext_val!r}")
            if ext_val is not is_ext:
                raise ValueError(
                    f"Contradictory extended_hours={ext_val!r} for session {sess} "
                    f"(expected {is_ext!r})"
                )
        if "outside_rth" in wire_fields and wire_fields["outside_rth"] is not None:
            out_rth = wire_fields["outside_rth"]
            if not isinstance(out_rth, bool):
                raise ValueError(f"outside_rth must be boolean, got {out_rth!r}")
            if out_rth is not is_ext:
                raise ValueError(
                    f"Contradictory outside_rth={out_rth!r} for session {sess} "
                    f"(expected {is_ext!r})"
                )
        tif_vals: set[str] = set()
        for tif_key in ("time_in_force", "tif"):
            if tif_key in wire_fields and wire_fields[tif_key] is not None:
                raw_tif = wire_fields[tif_key]
                if not isinstance(raw_tif, str) or not raw_tif.strip():
                    raise ValueError(f"{tif_key} must be a non-empty string, got {raw_tif!r}")
                tif_u = raw_tif.strip().upper()
                if tif_u != expected_tif:
                    raise ValueError(
                        f"Contradictory {tif_key}={raw_tif!r} for {sess}; "
                        f"effective broker entry requires {expected_tif}"
                    )
                tif_vals.add(tif_u)
        if len(tif_vals) > 1:
            raise ValueError(f"Conflicting time_in_force and tif fields: {sorted(tif_vals)}")
        if "order_class" in wire_fields and wire_fields["order_class"] is not None:
            raw_cls = wire_fields["order_class"]
            if not isinstance(raw_cls, str) or not raw_cls.strip():
                raise ValueError(f"order_class must be a non-empty string, got {raw_cls!r}")
            cls_u = raw_cls.strip().upper()
            if cls_u != expected_cls:
                raise ValueError(
                    f"Contradictory order_class={raw_cls!r} for {sess}; "
                    f"effective broker entry requires {expected_cls}"
                )
        for leg_key in ("stop_loss", "take_profit"):
            if leg_key in wire_fields and wire_fields[leg_key] is not None:
                raise ValueError(
                    f"Unsupported native leg override {leg_key!r} on regular staging path"
                )
        if "notional" in wire_fields and wire_fields["notional"] is not None:
            raise ValueError("notional sizing is unsupported; semi-auto staging requires qty == 1")
        if "type" in wire_fields and wire_fields["type"] is not None:
            raw_type = wire_fields["type"]
            if not isinstance(raw_type, str) or not raw_type.strip():
                raise ValueError(f"order wire type must be a non-empty string, got {raw_type!r}")
            type_u = raw_type.strip().upper()
            if type_u != "LIMIT":
                raise ValueError(
                    f"Contradictory wire type={raw_type!r} for {sess}; "
                    "effective broker entry requires LIMIT"
                )
        has_tp = "trail_price" in wire_fields and wire_fields["trail_price"] is not None
        has_tpct = "trail_percent" in wire_fields and wire_fields["trail_percent"] is not None
        if has_tp or has_tpct:
            raise ValueError(
                "Native trailing stop fields (trail_price/trail_percent) are not accepted on "
                "the regular staging path; use build_validated_alpaca_rth_trailing_stop_request"
            )
        if "limit_price" in wire_fields and wire_fields["limit_price"] is not None:
            lim_d = _parse_strict_finite_decimal(wire_fields["limit_price"], "limit_price")
            if lim_d <= Decimal("0"):
                raise ValueError(f"limit_price must be strictly positive, got {lim_d}")
            if ref_price is not None:
                entry_collar = prof.limit_collar_pct if is_ext else _RTH_ENTRY_COLLAR_PCT
                expected_lim = _eng.compute_collared_entry_limit_price(
                    ref_price, route_side, entry_collar
                )
                if lim_d != expected_lim:
                    raise ValueError(
                        f"Contradictory limit_price={lim_d} for {sess}; "
                        f"effective broker entry limit is {expected_lim}"
                    )
        if (
            validate_local_stop_price
            and "stop_price" in wire_fields
            and wire_fields["stop_price"] is not None
        ):
            raw_stop_d = _parse_strict_finite_decimal(wire_fields["stop_price"], "stop_price")
            if raw_stop_d <= Decimal("0"):
                raise ValueError(f"stop_price must be strictly positive, got {raw_stop_d}")
            q_stop = _risk.quantize_rule_612(raw_stop_d, side=route_side, is_stop=True)
            if raw_stop_d != q_stop:
                raise ValueError(
                    f"Off-grid stop_price {raw_stop_d} violates Rule-612 initial stop tick "
                    f"(expected {q_stop})"
                )
            if ref_price is not None:
                _preflight_bounded_decimal(ref_price, label="ref_price", allow_zero=False)
                if out_side == "BUY" and (raw_stop_d >= ref_price or q_stop >= ref_price):
                    raise ValueError(
                        f"BUY stop {raw_stop_d} (quantized {q_stop}) must be < trigger {ref_price}"
                    )
                if out_side == "SELL" and min(raw_stop_d, q_stop) <= ref_price:
                    raise ValueError(
                        f"SELL stop {raw_stop_d} (quantized {q_stop}) must be > trigger {ref_price}"
                    )
                eff_entry_collar = (
                    prof.limit_collar_pct
                    if is_ext
                    else (_RTH_ENTRY_COLLAR_PCT if vu == "ALPACA" else Decimal("0"))
                )
                eff_entry_lim = _eng.compute_collared_entry_limit_price(
                    ref_price, route_side, eff_entry_collar
                )
                if (out_side == "BUY" and q_stop >= eff_entry_lim) or (
                    out_side == "SELL" and q_stop <= eff_entry_lim
                ):
                    raise ValueError(
                        f"{out_side} stop {q_stop} violates causal direction from "
                        f"entry_limit_price {eff_entry_lim}"
                    )
                for _bl, _bp in (("ref_price", ref_price), ("entry_limit_price", eff_entry_lim)):
                    if abs(Fraction(_bp) - Fraction(q_stop)) > Fraction(
                        _risk.MAX_STOP_LOSS_PCT
                    ) * Fraction(_bp):
                        raise ValueError(
                            f"stop_price {q_stop} exceeds immutable {_risk.MAX_STOP_LOSS_PCT} cap "
                            f"from {_bl} {_bp}"
                        )
            validated_local_stop = q_stop

    return {
        "session": sess,
        "out_side": out_side,
        "route_side": route_side,
        "venue": vu,
        "natr_pct": natr_d,
        "trailing_schedule": req_sched,
        "profile": prof,
        "order_type": eff_order_type,
        "limit_collar_bps": float(collar_d),
        "validated_stop_price": validated_local_stop,
    }


def build_session_broker_metadata(
    session: str,
    *,
    venue: str = "ALPACA",
    ts_utc_ms: int | None = None,
    data_source: str | None = None,
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
) -> dict[str, Any]:
    """Build venue-accurate broker entry, protective order, and market-data source metadata."""
    sess = str(session or "").strip().upper()
    if sess not in _VALID_SESSIONS_24X5:
        raise ValueError(f"Unsupported or closed session {session!r}")
    vu = str(venue or "ALPACA").strip().upper()
    if vu not in {"IBKR", "ALPACA"}:
        raise ValueError(f"Unsupported venue {venue!r}")
    is_ext = sess != "RTH"
    is_alpaca = vu == "ALPACA"

    ref_ns = (
        int(ts_utc_ms) * 1_000_000
        if isinstance(ts_utc_ms, int) and not isinstance(ts_utc_ms, bool) and ts_utc_ms >= 0
        else time.time_ns()
    )
    dt_et = datetime.fromtimestamp(ref_ns / 1_000_000_000, tz=UTC).astimezone(_NY_TZ)
    post_cutover = dt_et.date() >= _eng.SIP_23X5_CUTOVER_DATE
    is_dark_window = sess == "OVERNIGHT" and _eng.is_sip_dark_boats_overnight_window_et(ref_ns)

    if sess != "OVERNIGHT":
        scheduled_primary = "alpaca_sip" if is_alpaca else "ibkr_realtime"
        fallback_feed: str | None = None
        policy_mode = "SIP_PRIMARY" if is_alpaca else "IBKR_PRIMARY"
        exec_mech = _SESSION_EXEC_MECHANISM[sess]
    elif not post_cutover:
        scheduled_primary = "alpaca_boats" if is_alpaca else "ibkr_overnight"
        fallback_feed = None
        policy_mode = "PRE_CUTOVER_BOATS_PRIMARY"
        exec_mech = "SYNTHETIC_BOATS_COLLARED_LIMIT"
    elif is_dark_window:
        scheduled_primary = "alpaca_boats" if is_alpaca else "ibkr_overnight"
        fallback_feed = None
        policy_mode = "POST_CUTOVER_2000_2100_ET_BOATS_PRIMARY"
        exec_mech = "SYNTHETIC_BOATS_COLLARED_LIMIT"
    else:
        scheduled_primary = "alpaca_sip" if is_alpaca else "ibkr_overnight"
        fallback_feed = "alpaca_boats" if is_alpaca else None
        policy_mode = "POST_CUTOVER_SIP_23X5_PRIMARY_WITH_BOATS_FALLBACK"
        exec_mech = "SYNTHETIC_SIP_23X5_COLLARED_LIMIT"

    declared = (
        str(data_source).strip() if isinstance(data_source, str) and data_source.strip() else None
    )
    has_obs = (
        isinstance(observed_data_source, str)
        and bool(observed_data_source.strip())
        and isinstance(observed_data_ts_utc_ms, int)
        and not isinstance(observed_data_ts_utc_ms, bool)
        and observed_data_ts_utc_ms >= 0
    )
    observed_src = observed_data_source.strip() if has_obs and observed_data_source else "unknown"
    observed_ts = observed_data_ts_utc_ms if has_obs else None
    protective_mech = _SESSION_PROTECTIVE_MECHANISM[sess]

    if is_alpaca:
        broker_entry_order: dict[str, Any] = {
            "venue": "ALPACA",
            "order_type": "LIMIT",
            "order_class": "SIMPLE" if is_ext else "OTO",
            "time_in_force": "DAY" if is_ext else "GTC",
            "eligible_time_in_force": ["DAY"] if is_ext else ["GTC"],
            "extended_hours": is_ext,
            "qty": 1,
            "attached_stop_loss": not is_ext,
            "broker_request_class": "LimitOrderRequest",
            "alpaca_request_class": "LimitOrderRequest",
        }
        broker_protective_order: dict[str, Any] = (
            {
                "venue": "ALPACA",
                "mechanism": protective_mech,
                "local_protection_label": "STOP_LIMIT",
                "order_type": "LIMIT",
                "time_in_force": "DAY",
                "extended_hours": True,
                "broker_request_class": "LimitOrderRequest",
                "alpaca_request_class": "LimitOrderRequest",
                "attached_on_entry_class": None,
                "native_trailing_on_normal_path": False,
                "optional_native_trailing_request_class": None,
            }
            if is_ext
            else {
                "venue": "ALPACA",
                "mechanism": protective_mech,
                "local_protection_label": "STOP_MARKET",
                "order_type": "STOP",
                "time_in_force": "GTC",
                "extended_hours": False,
                "broker_request_class": "StopOrderRequest",
                "alpaca_request_class": "StopOrderRequest",
                "attached_on_entry_class": "OTO",
                "native_trailing_on_normal_path": False,
                "optional_native_trailing_request_class": "TrailingStopOrderRequest",
            }
        )
    else:
        broker_entry_order = {
            "venue": "IBKR",
            "order_type": "LIMIT",
            "order_class": "SIMPLE" if is_ext else "OTO",
            "time_in_force": "DAY" if is_ext else "GTC",
            "eligible_time_in_force": ["DAY"] if is_ext else ["GTC"],
            "extended_hours": is_ext,
            "outside_rth": is_ext,
            "qty": 1,
            "attached_stop_loss": not is_ext,
            "broker_request_class": "IBKR_LMT_OUTSIDE_RTH" if is_ext else "IBKR_LMT_ORDER",
            "alpaca_request_class": None,
        }
        broker_protective_order = (
            {
                "venue": "IBKR",
                "mechanism": protective_mech,
                "local_protection_label": "STOP_LIMIT",
                "order_type": "STOP_LIMIT",
                "time_in_force": "DAY",
                "extended_hours": True,
                "outside_rth": True,
                "broker_request_class": "IBKR_STP_LMT_OUTSIDE_RTH",
                "alpaca_request_class": None,
                "attached_on_entry_class": None,
                "native_trailing_on_normal_path": False,
                "optional_native_trailing_request_class": None,
            }
            if is_ext
            else {
                "venue": "IBKR",
                "mechanism": protective_mech,
                "local_protection_label": "STOP_MARKET",
                "order_type": "STOP",
                "time_in_force": "GTC",
                "extended_hours": False,
                "outside_rth": False,
                "broker_request_class": "IBKR_STP_ORDER",
                "alpaca_request_class": None,
                "attached_on_entry_class": "OTO",
                "native_trailing_on_normal_path": False,
                "optional_native_trailing_request_class": "IBKR_TRAIL_ORDER",
            }
        )

    market_data_source_policy: dict[str, Any] = {
        "session": sess,
        "venue": vu,
        "scheduled_primary_feed": scheduled_primary,
        "fallback_feed": fallback_feed,
        "observed_data_source": observed_src,
        "observed_data_ts_utc_ms": observed_ts,
        "active_market_data_source": observed_src,
        "declared_data_source": declared,
        "policy_mode": policy_mode,
        "sip_23x5_cutover_date": _eng.SIP_23X5_CUTOVER_DATE.isoformat(),
        "post_cutover_sip_23x5_active": post_cutover,
        "sip_dark_window_et": "20:00-21:00" if sess == "OVERNIGHT" else None,
        "legacy_execution_mechanism_label": _SESSION_EXEC_MECHANISM[sess],
    }
    return {
        "execution_mechanism": exec_mech,
        "broker_entry_order": broker_entry_order,
        "protective_order_mechanism": protective_mech,
        "broker_protective_order": broker_protective_order,
        "market_data_source_policy": market_data_source_policy,
    }


def enrich_session_order_presets_with_broker_metadata(
    session_presets: Mapping[str, Mapping[str, Any]],
    *,
    venue: str = "ALPACA",
    ts_utc_ms: int | None = None,
    data_source: str | None = None,
    active_session: str | None = None,
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Attach venue-accurate broker entry/protection/source metadata to each session entry."""
    vu = str(venue or "ALPACA").strip().upper()
    active_u = str(active_session or "").strip().upper() or None
    enriched: dict[str, dict[str, Any]] = {}
    for sess_key, raw_entry in session_presets.items():
        sess_u = str(sess_key).strip().upper()
        entry_copy = dict(raw_entry)
        if sess_u in _VALID_SESSIONS_24X5:
            is_active = active_u is None or sess_u == active_u
            sess_ds = data_source if is_active else None
            sess_obs = observed_data_source if is_active else None
            sess_obs_ts = observed_data_ts_utc_ms if is_active else None
            meta = build_session_broker_metadata(
                sess_u,
                venue=vu,
                ts_utc_ms=ts_utc_ms,
                data_source=sess_ds,
                observed_data_source=sess_obs,
                observed_data_ts_utc_ms=sess_obs_ts,
            )
            entry_copy.update(meta)
            is_ext = sess_u != "RTH"
            if vu == "ALPACA":
                entry_copy["alpaca_order_request"] = (
                    "LimitOrderRequest(order_class=SIMPLE, time_in_force=DAY, "
                    "extended_hours=True) + SupervisedCollaredDayLimitExit"
                    if is_ext
                    else "LimitOrderRequest(order_class=OTO, time_in_force=GTC, "
                    "extended_hours=False) + StopOrderRequest(GTC)"
                )
                entry_copy["broker_order_request"] = entry_copy["alpaca_order_request"]
                entry_copy["optional_native_trailing_request"] = (
                    None if is_ext else "TrailingStopOrderRequest"
                )
            else:
                entry_copy["alpaca_order_request"] = None
                entry_copy["broker_order_request"] = (
                    "IBKR_LMT_OUTSIDE_RTH(DAY) + IBKR_STP_LMT_OUTSIDE_RTH"
                    if is_ext
                    else "IBKR_LMT_ORDER(GTC, OTO) + IBKR_STP_ORDER(GTC)"
                )
                entry_copy["optional_native_trailing_request"] = (
                    None if is_ext else "IBKR_TRAIL_ORDER"
                )
        enriched[sess_key] = entry_copy
    return enriched


def _build_staged_session_order_presets(
    *,
    symbol: str,
    side: _risk.Side,
    ref_price: Decimal,
    natr_pct: Decimal,
    venue_profile: str,
    wl_entry: Mapping[str, Any] | None = None,
    min_trailing_pct: float | None = None,
    archetype: str = "EARLY_EP_MOMENTUM_BURST",
    pair_symbol: str | None = None,
    venue: str = "ALPACA",
    ts_utc_ms: int | None = None,
    data_source: str | None = None,
    active_session: str | None = None,
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build 4-session 24/5 lossless trailing order presets via upstream paper_farm SSOT."""
    from tier0_sota.live.paper_farm import build_symbol_24x5_session_presets

    spread_bps = (wl_entry or {}).get("spread_bps")
    cal_trail = (
        min_trailing_pct
        if min_trailing_pct is not None
        else _opt_db_float((wl_entry or {}).get("min_trailing_pct"))
    )
    alp_vp = venue_profile if venue_profile in {"ALPACA_PAPER_200", "ALPACA_PAPER_1000"} else None
    alp_rpm = (
        1000 if alp_vp == "ALPACA_PAPER_1000" else (200 if alp_vp == "ALPACA_PAPER_200" else None)
    )
    raw_presets = build_symbol_24x5_session_presets(
        symbol=symbol,
        side=side,
        ref_price=ref_price,
        natr_pct=natr_pct,
        spread_bps=spread_bps,
        calibrated_min_trailing_pct=cal_trail,
        archetype=archetype,
        alpaca_venue_profile=alp_vp,
        alpaca_max_rpm=alp_rpm,
        inverse_hedge_symbol=pair_symbol,
        venue=venue,
    )
    return enrich_session_order_presets_with_broker_metadata(
        raw_presets,
        venue=venue,
        ts_utc_ms=ts_utc_ms,
        data_source=data_source,
        active_session=active_session,
        observed_data_source=observed_data_source,
        observed_data_ts_utc_ms=observed_data_ts_utc_ms,
    )


def _extract_tv_alert_id_from_token(token: Any) -> str | None:
    if not isinstance(token, str):
        return None
    s = token.strip()
    if not s:
        return None
    m = _TV_CLIENT_ORDER_RE.match(s)
    if m:
        return m.group(1).lower()
    return None


def _collect_executed_tv_alert_ids(manifest_dir: Path) -> set[str]:
    """Collect alert_ids already submitted/filled across Paper Farm status JSON & DuckDB ledgers."""
    executed: set[str] = set()
    if not manifest_dir.is_dir():
        return executed

    exec_status_path = manifest_dir / "paper_farm_execution_status.json"
    if exec_status_path.exists() or exec_status_path.is_symlink():
        _require_native_bridge_path(exec_status_path)
        doc = _loads_strict_json(
            _read_regular_bytes_nofollow(exec_status_path).decode("utf-8"),
            preserve_decimal_floats=False,
        )
        if not isinstance(doc, Mapping):
            raise ValueError(f"Execution status manifest must be a JSON object: {exec_status_path}")
        if isinstance(doc, Mapping):
            for key in (
                "active_positions",
                "recent_orders",
                "orders",
                "executed_alerts",
                "closed_positions",
            ):
                bucket = doc.get(key)
                rows: list[Any] = []
                if isinstance(bucket, Sequence) and not isinstance(bucket, (str, bytes)):
                    rows = list(bucket)
                elif isinstance(bucket, Mapping):
                    rows = list(bucket.values())
                for item in rows:
                    if isinstance(item, str):
                        aid = _extract_tv_alert_id_from_token(item)
                        if aid:
                            executed.add(aid)
                        elif _HEX_ALERT_ID_RE.match(item.strip()):
                            executed.add(item.strip().lower())
                        continue
                    if not isinstance(item, Mapping):
                        continue
                    for cid_key in ("client_order_id", "broker_order_id", "order_id"):
                        aid = _extract_tv_alert_id_from_token(item.get(cid_key))
                        if aid:
                            executed.add(aid)
                    raw_aid = item.get("alert_id")
                    if isinstance(raw_aid, str) and _HEX_ALERT_ID_RE.match(raw_aid.strip()):
                        st = str(item.get("status") or item.get("state") or "").strip().upper()
                        if not st or st in _EXECUTED_STATUS_TOKENS or key == "active_positions":
                            executed.add(raw_aid.strip().lower())

    from tier0_sota.live.paper_farm import open_bounded_duckdb

    for db_path in sorted(manifest_dir.glob("*.duckdb")):
        if db_path.name == "tv_half_auto_audit.duckdb":
            continue
        try:
            with open_bounded_duckdb(db_path, read_only=True) as conn:
                tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
                if "paper_entry_decisions" in tables:
                    for (cid,) in conn.execute(
                        "SELECT DISTINCT client_order_id FROM paper_entry_decisions "
                        "WHERE client_order_id LIKE 'noesis-tv-%'"
                    ).fetchall():
                        aid = _extract_tv_alert_id_from_token(cid)
                        if aid:
                            executed.add(aid)
                if "paper_wire_orders" in tables:
                    wire_cols = {
                        str(r[0]) for r in conn.execute("DESCRIBE paper_wire_orders").fetchall()
                    }
                    if "client_order_id" in wire_cols:
                        for (cid,) in conn.execute(
                            "SELECT DISTINCT client_order_id FROM paper_wire_orders "
                            "WHERE client_order_id LIKE 'noesis-tv-%'"
                        ).fetchall():
                            aid = _extract_tv_alert_id_from_token(cid)
                            if aid:
                                executed.add(aid)
        except Exception as exc:
            msg_low = str(exc).lower()
            if "conflicting lock" in msg_low or "could not set lock" in msg_low:
                raise ValueError(
                    f"Execution evidence DuckDB {db_path.name} locked/unreadable fail-closed: {exc}"
                ) from exc
            raise ValueError(
                f"Execution evidence DuckDB {db_path.name} unreadable fail-closed: {exc}"
            ) from exc
    return executed


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else None


def prune_and_archive_staged_presets(
    *,
    staged_path: Path = DEFAULT_PACK_STAGED_PATH,
    manifest_dir: Path | None = None,
    duckdb_path: Path | None = None,
    now_utc: datetime | None = None,
    active_session: str | None = None,
    max_age_ms: int | None = None,
    executed_alert_ids: Iterable[str] | None = None,
    always_write: bool = False,
    _allow_kept_revalidation_defer: bool = False,
    _commit_staged_write: bool = True,
    _commit_duckdb_archive: bool = True,
    _kept_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prune expired, legacy, and already-executed presets from staged_tv_presets.json.

    Archives pruned rows into tv_half_auto_audit.duckdb with explicit status:
      - EXECUTED_ARCHIVED: alert already submitted/filled in Paper Farm ledgers
      - LEGACY_PRUNED: missing or non-paper venue_profile (or invalid qty/confirmation)
      - EXPIRED_SESSION: cross-session alert or stale age beyond current trading day/window
    """
    eff_manifest_dir = (
        manifest_dir
        if manifest_dir is not None
        else (
            staged_path.parent.parent
            if staged_path.parent.name == "tv_sota_pack"
            else staged_path.parent
        )
    )
    eff_duckdb = (
        duckdb_path if duckdb_path is not None else _resolve_tv_audit_duckdb_path(staged_path)
    )
    ts_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    now_ms = int(ts_now.timestamp() * 1000)
    cur_sess = (
        active_session.strip().upper()
        if isinstance(active_session, str) and active_session.strip()
        else _eng.classify_us_equity_session_et(now_ms * 1_000_000)
    )

    pruned_counts: dict[str, int] = {
        "EXPIRED_SESSION": 0,
        "EXECUTED_ARCHIVED": 0,
        "LEGACY_PRUNED": 0,
    }
    _require_native_bridge_path(staged_path)
    _require_native_bridge_path(eff_duckdb)
    with _staged_file_lock(staged_path):
        if not staged_path.is_file():
            return {
                "ok": True,
                "staged_path": str(staged_path),
                "duckdb_path": str(eff_duckdb),
                "active_session": cur_sess,
                "kept_count": 0,
                "archived_count": 0,
                "refused_count": 0,
                "refused_records": [],
                "pruned_counts": pruned_counts,
                "archived_alert_ids": [],
                "kept_alert_ids": [],
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
            }

        try:
            raw_doc = _loads_strict_json(
                _read_regular_bytes_nofollow(staged_path).decode("utf-8"),
                exact_staged_store=True,
            )
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError(
                f"Unable to read staged presets manifest {staged_path}: {exc}"
            ) from exc
        if not isinstance(raw_doc, Mapping):
            raise ValueError(f"Existing staged presets file is not a JSON object: {staged_path}")
        if (
            "schema_version" in raw_doc
            and raw_doc.get("schema_version") != "tier0.staged-tv-presets.v1"
        ):
            raise ValueError(
                f"Unsupported staged preset store schema_version: {raw_doc.get('schema_version')!r}"
            )
        if (
            ("paper_only" in raw_doc and raw_doc.get("paper_only") is not True)
            or (
                "live_execution_enabled" in raw_doc
                and raw_doc.get("live_execution_enabled") is not False
            )
            or (
                "semi_auto_confirmed" in raw_doc and raw_doc.get("semi_auto_confirmed") is not False
            )
            or ("order_eligible" in raw_doc and raw_doc.get("order_eligible") is not False)
        ):
            raise ValueError(
                "Existing staged preset store violates top-level paper-only/confirmation lock"
            )
        top_meta = {
            k: v for k, v in raw_doc.items() if k not in {"presets", "preset_contracts_by_alert_id"}
        }
        refuse_live_endpoints(top_meta)
        raw_presets_val = raw_doc.get("presets")
        if raw_presets_val is None:
            raw_presets = []
        elif not isinstance(raw_presets_val, list):
            raise ValueError("Existing staged presets 'presets' field must be a list")
        else:
            raw_presets = raw_presets_val
        raw_contracts = raw_doc.get("preset_contracts_by_alert_id")
        if raw_contracts is not None and not isinstance(raw_contracts, Mapping):
            raise ValueError("Existing preset_contracts_by_alert_id must be a mapping")
        existing_contracts: dict[str, Any] = {}
        rows_by_aid: dict[str, Mapping[str, Any]] = {}
        dup_probe_ids: set[str] = set()
        for r_probe in raw_presets:
            if not isinstance(r_probe, Mapping):
                raise ValueError("Pre-existing staged preset entry must be a JSON object")
            p_aid = str(r_probe.get("alert_id") or "").strip()
            p_aid_low = p_aid.lower()
            if p_aid_low:
                if p_aid_low in dup_probe_ids:
                    raise ValueError(
                        f"Duplicate alert_id in existing staged presets store: {p_aid!r}"
                    )
                dup_probe_ids.add(p_aid_low)
                rows_by_aid[p_aid] = r_probe
        if isinstance(raw_contracts, Mapping):
            for ck_raw, cv_raw in raw_contracts.items():
                ck, cv = _validate_existing_staged_contract_entry(
                    ck_raw,
                    cv_raw,
                    row=rows_by_aid.get(str(ck_raw).strip()) if type(ck_raw) is str else None,
                )
                existing_contracts[ck] = cv
        exec_ids = _collect_executed_tv_alert_ids(eff_manifest_dir)
        if executed_alert_ids is not None:
            for tok in executed_alert_ids:
                if not isinstance(tok, str) or not tok.strip():
                    continue
                extracted = _extract_tv_alert_id_from_token(tok)
                exec_ids.add(extracted or tok.strip().lower())

        kept: list[dict[str, Any]] = []
        archived_records: list[tuple[dict[str, Any], str]] = []
        archived_summary: list[dict[str, str]] = []
        seen_ids: set[str] = set()

        for raw_item in raw_presets:
            if not isinstance(raw_item, Mapping):
                continue
            item = dict(raw_item)
            aid = str(item.get("alert_id") or "").strip()
            aid_low = aid.lower()
            sym = str(item.get("symbol") or "").strip().upper()
            if aid_low and aid_low in seen_ids:
                continue
            if aid_low:
                seen_ids.add(aid_low)

            vp = str(item.get("venue_profile") or "").strip().upper()
            row_sess = str(item.get("session") or "").strip().upper()
            row_qty = item.get("qty")
            row_confirmed = item.get("semi_auto_confirmed")
            row_ts_ms = _opt_db_int(item.get("ts_utc_ms"))
            staged_dt = _parse_iso_utc(item.get("staged_at_utc"))

            item_fam = (
                (_preset_alert_id_family(item) | {aid_low})
                if aid_low
                else _preset_alert_id_family(item)
            )
            archive_status: str | None = None
            if aid_low and (item_fam & exec_ids):
                archive_status = "EXECUTED_ARCHIVED"
            elif (
                not vp
                or vp not in _PAPER_VENUE_PROFILES
                or row_confirmed is not False
                or type(row_qty) is not int
                or row_qty != 1
            ):
                archive_status = "LEGACY_PRUNED"
            elif (
                row_sess != cur_sess
                or (
                    row_ts_ms is not None
                    and not _is_same_session_instance(
                        datetime.fromtimestamp(row_ts_ms / 1000.0, tz=UTC), ts_now, cur_sess
                    )
                )
                or (
                    staged_dt is not None
                    and (
                        staged_dt > ts_now + timedelta(seconds=1)
                        or not _is_same_session_instance(staged_dt, ts_now, cur_sess)
                    )
                )
                or (
                    max_age_ms is not None
                    and row_ts_ms is not None
                    and now_ms - row_ts_ms > max_age_ms
                )
                or (
                    staged_dt is not None
                    and ts_now - staged_dt > timedelta(hours=_ARCHIVE_STALE_AGE_HOURS)
                )
            ):
                archive_status = "EXPIRED_SESSION"

            if archive_status is not None:
                pruned_counts[archive_status] += 1
                archived_records.append((item, archive_status))
            else:
                kept.append(item)

        safe_to_archive: list[dict[str, Any]] = []
        archive_meta: dict[str, dict[str, Any]] = {}
        refused_records: list[dict[str, str]] = []
        for rec, st in archived_records:
            aid = str(rec.get("alert_id") or "").strip()
            sym = str(rec.get("symbol") or "").strip().upper()
            if not aid or not rec.get("symbol") or not rec.get("side") or not rec.get("session"):
                refused_records.append(
                    {
                        "alert_id": aid,
                        "symbol": sym,
                        "status": st,
                        "reason": "Missing required alert fields (alert_id/symbol/side/session)",
                    }
                )
                continue
            if (
                rec.get("semi_auto_confirmed") is not False
                or type(rec.get("qty")) is not int
                or rec.get("qty") != 1
            ):
                refused_records.append(
                    {
                        "alert_id": aid,
                        "symbol": sym,
                        "status": st,
                        "reason": "Invalid semi_auto_confirmed or qty for archive",
                    }
                )
                continue
            if not _HEX_ALERT_ID_RE.fullmatch(aid):
                refused_records.append(
                    {
                        "alert_id": aid,
                        "symbol": sym,
                        "status": st,
                        "reason": f"Invalid alert_id for archive: {aid!r}",
                    }
                )
                continue
            if (
                ("paper_only" in rec and rec.get("paper_only") is not True)
                or (
                    "live_execution_enabled" in rec
                    and rec.get("live_execution_enabled") is not False
                )
                or ("order_eligible" in rec and rec.get("order_eligible") is not False)
            ):
                refused_records.append(
                    {
                        "alert_id": aid,
                        "symbol": sym,
                        "status": st,
                        "reason": "Archive row violates paper-only/order_eligible lock",
                    }
                )
                continue
            try:
                refuse_live_endpoints(rec)
                _validate_broker_entry_order_lock(
                    rec.get("broker_entry_order"), label=f"Archive preset {aid}"
                )
                _validate_strict_json_value(
                    rec,
                    path=f"$.archive[{aid}]",
                    allow_decimal_keys=_STAGED_STORE_DECIMAL_KEYS,
                    _propagate_decimal_keys=True,
                )
                arc_c = existing_contracts.get(aid)
                arc_minimal = rec.get("schema_version") != "tier0.tv-alert.v1" and (
                    not isinstance(arc_c, Mapping) or arc_c.get("input_form") == "minimal"
                )
                _validate_staged_price_stop_contract(
                    rec,
                    label=f"Archive preset {aid}",
                    require_prices=True,
                    allow_entry_limit_base=arc_minimal,
                )
            except ValueError as exc:
                refused_records.append(
                    {
                        "alert_id": aid,
                        "symbol": sym,
                        "status": st,
                        "reason": str(exc),
                    }
                )
                continue
            safe_to_archive.append(rec)
            archived_summary.append({"alert_id": aid, "symbol": sym, "status": st})
            archive_meta[aid] = {
                "status": st,
                "venue_profile": rec.get("venue_profile"),
                "archetype": rec.get("setup_archetype"),
                "pair_symbol": rec.get("pair_symbol"),
                "script_kind": rec.get("script_kind"),
                "order_preset_id": rec.get("order_preset_id"),
            }
        kept_contracts: dict[str, Any] = {}
        validated_kept: list[dict[str, Any]] = []
        for kept_item in kept:
            kept_aid = str(kept_item.get("alert_id") or "").strip()
            existing_c = existing_contracts.get(kept_aid)
            sop_k = kept_item.get("session_order_presets")
            defer_this = _allow_kept_revalidation_defer and (
                not isinstance(sop_k, Mapping) or len(sop_k) < 4
            )
            if defer_this:
                # Never defer paper-only, confirmation, qty==1, or venue_profile invariants!
                kvp = kept_item.get("venue_profile")
                if (
                    not _HEX_ALERT_ID_RE.fullmatch(kept_aid)
                    or type(kept_item.get("qty")) is not int
                    or kept_item.get("qty") != 1
                    or kept_item.get("semi_auto_confirmed") is not False
                    or kept_item.get("paper_only") is False
                    or ("paper_only" in kept_item and kept_item.get("paper_only") is not True)
                    or (
                        "live_execution_enabled" in kept_item
                        and kept_item.get("live_execution_enabled") is not False
                    )
                    or (
                        "order_eligible" in kept_item
                        and kept_item.get("order_eligible") is not False
                    )
                    or (
                        "venue_profile" in kept_item
                        and kvp is not None
                        and (not isinstance(kvp, str) or kvp not in _PAPER_VENUE_PROFILES)
                    )
                ):
                    raise ValueError(
                        f"Kept staged preset {kept_aid!r} violates immutable safety/paper lock"
                    )
                _validate_broker_entry_order_lock(
                    kept_item.get("broker_entry_order"),
                    label=f"Kept staged preset {kept_aid}",
                )
            else:
                kept_item = _validate_existing_staged_preset_row(
                    kept_item,
                    contract=existing_c if isinstance(existing_c, Mapping) else None,
                )
            validated_kept.append(kept_item)
            if kept_aid:
                if isinstance(existing_c, Mapping):
                    kept_contracts[kept_aid] = dict(existing_c)
                else:
                    kept_contracts[kept_aid] = extract_active_preset_contract(kept_item)
        kept = validated_kept

        out_doc: dict[str, Any] | None = None
        rendered_out: str | None = None
        if archived_records or always_write:
            out_doc = {
                "schema_version": "tier0.staged-tv-presets.v1",
                "updated_at_utc": ts_now.isoformat(),
                "last_pruned_at_utc": ts_now.isoformat(),
                "active_session": cur_sess,
                "paper_only": True,
                "semi_auto_confirmed": False,
                "live_execution_enabled": False,
                "pruned_counts": pruned_counts,
                "presets": kept,
                "preset_contracts_by_alert_id": kept_contracts,
            }
            rendered_out = _render_strict_json_text(out_doc)

        if _kept_out is not None:
            _kept_out["presets"] = [dict(k) for k in kept]
            _kept_out["contracts"] = dict(kept_contracts)
            _kept_out["safe_to_archive"] = [dict(s) for s in safe_to_archive]
            _kept_out["archive_meta"] = dict(archive_meta)

        if safe_to_archive and _commit_duckdb_archive:
            persist_tv_presets_duckdb(
                eff_duckdb,
                safe_to_archive,
                source="tv_bridge_prune",
                meta_by_alert_id=archive_meta,
            )

        if out_doc is not None and _commit_staged_write:
            _atomic_write_json(staged_path, out_doc, pre_rendered_text=rendered_out)

    return {
        "ok": True,
        "staged_path": str(staged_path),
        "duckdb_path": str(eff_duckdb),
        "active_session": cur_sess,
        "kept_count": len(kept),
        "archived_count": len(safe_to_archive),
        "refused_count": len(refused_records),
        "refused_records": refused_records,
        "pruned_counts": pruned_counts,
        "archived_alert_ids": archived_summary,
        "kept_alert_ids": [str(p.get("alert_id") or "") for p in kept],
        "paper_only": True,
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
    }


def _parse_borrow_observation_utc(raw_obs: Any, *, now_ms: int) -> None:
    """Validate non-empty, tz-aware, non-stale, non-future borrow observation timestamp."""
    if not isinstance(raw_obs, str) or not raw_obs.strip():
        raise ValueError("Missing or invalid watchlist borrow observation time")
    try:
        obs = datetime.fromisoformat(raw_obs.strip())
    except ValueError as exc:
        raise ValueError("Missing or invalid watchlist borrow observation time") from exc
    if obs.tzinfo is None:
        raise ValueError("Stale or future watchlist borrow observation")
    obs_ms = int(obs.timestamp() * 1000)
    if not 0 <= now_ms - obs_ms <= MAX_INPUT_AGE_MS:
        raise ValueError("Stale or future watchlist borrow observation")


def _require_affirmative_short_borrow(
    symbol: str,
    *,
    venue: str,
    wl_entry: Mapping[str, Any] | None,
    now_ms: int,
) -> None:
    expected_src = {"ALPACA": "alpaca_paper_asset", "IBKR": "ibkr_paper_4002"}[venue]
    if not wl_entry:
        raise ValueError(
            f"SELL preset rejected by watchlist borrow gate "
            f"(no affirmative {venue} borrow evidence) for {symbol}"
        )
    if wl_entry.get("shortable") is not True or wl_entry.get("easy_to_borrow") is not True:
        raise ValueError(f"SELL preset rejected by watchlist borrow gate for {symbol}")
    if wl_entry.get("borrow_source") != expected_src:
        raise ValueError(
            f"SELL preset rejected by watchlist borrow gate "
            f"(no affirmative {venue} borrow evidence; source mismatch) for {symbol}"
        )
    _parse_borrow_observation_utc(wl_entry.get("borrow_as_of_utc"), now_ms=now_ms)


def _check_non_live_short_borrow(
    symbol: str,
    *,
    venue: str,
    wl_entry: Mapping[str, Any] | None,
    now_ms: int,
    require_affirmative_borrow: bool = True,
    watchlist_manifest: Mapping[str, Any] | None = None,
) -> None:
    """Enforce short borrow and SSR gates for non-live SELL staging."""
    _check_manifest_ssr_not_active_or_corrupt(symbol, watchlist_manifest, wl_entry, now_ms=now_ms)
    if require_affirmative_borrow:
        _require_affirmative_short_borrow(symbol, venue=venue, wl_entry=wl_entry, now_ms=now_ms)
        return
    if wl_entry is None:
        return
    if wl_entry.get("shortable") is not True or wl_entry.get("easy_to_borrow") is not True:
        raise ValueError(f"SELL preset rejected by watchlist borrow gate for {symbol}")
    if "borrow_as_of_utc" in wl_entry:
        _parse_borrow_observation_utc(wl_entry.get("borrow_as_of_utc"), now_ms=now_ms)


def validate_tv_alert_payload(
    payload: Mapping[str, Any],
    *,
    watchlist_manifest: Mapping[str, Any] | None = None,
    venue: str = "IBKR",
    live_intake: bool = False,
    require_affirmative_borrow: bool = True,
    expected_source: _IntakeSource = "tradingview_pine_v6",
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Validate a tier0.tv-alert.v1 payload fail-closed and return normalized staged preset."""
    if not isinstance(payload, Mapping):
        raise ValueError("Alert payload must be a mapping")
    _validate_strict_json_value(
        payload,
        path="$",
        allow_decimal_keys=_GOVERNED_EXACT_DECIMAL_KEYS | {"limit_collar_bps"},
    )
    for _gk in ("trigger_price", "stop_price", "natr_pct", "limit_collar_bps"):
        if _gk in payload:
            _preflight_numeric_token(
                payload.get(_gk), label=_gk, allow_zero=(_gk == "limit_collar_bps")
            )
    refuse_live_endpoints(payload)
    try:
        m = TvAlertV1.model_validate(dict(payload))
    except ValidationError as exc:
        raise ValueError(f"Invalid TV alert schema: {exc}") from exc

    route_side: _risk.Side = "LONG" if m.side == "BUY" else "SHORT"
    vu = venue.strip().upper()
    if vu not in {"IBKR", "ALPACA"}:
        raise ValueError(f"TV preset venue must be IBKR or ALPACA, got {venue!r}")
    if m.venue is not None and m.venue != vu:
        raise ValueError("Alert venue disagrees with routed venue")
    if m.venue_profile is not None and not m.venue_profile.startswith(f"{vu}_"):
        raise ValueError(
            f"Alert venue_profile {m.venue_profile!r} disagrees with routed venue {vu!r}"
        )

    contract = validate_session_preset_contract(
        session=m.session,
        side=m.side,
        venue=vu,
        qty=m.qty,
        natr_pct=m.natr_pct,
        order_type=m.order_type,
        limit_collar_bps=m.limit_collar_bps,
        trailing_schedule=m.trailing_schedule,
        wire_fields=payload,
        ref_price=m.trigger_price,
        semi_auto_confirmed=m.semi_auto_confirmed,
    )
    prof = contract["profile"]

    q_stop = _risk.quantize_rule_612(m.stop_price, side=route_side, is_stop=True)
    if m.stop_price != q_stop:
        raise ValueError(
            f"Off-grid stop_price {m.stop_price} violates Rule-612 initial stop tick "
            f"(expected {q_stop})"
        )
    if m.side == "BUY" and q_stop >= m.trigger_price:
        raise ValueError(
            f"BUY stop {m.stop_price} (quantized {q_stop}) must be < trigger {m.trigger_price}"
        )
    if m.side == "SELL" and min(m.stop_price, q_stop) <= m.trigger_price:
        raise ValueError(
            f"SELL stop {m.stop_price} (quantized {q_stop}) must be > trigger {m.trigger_price}"
        )
    stop_dist_pct = abs(m.trigger_price - q_stop) / m.trigger_price
    if abs(Fraction(m.trigger_price) - Fraction(q_stop)) > Fraction(
        _risk.MAX_STOP_LOSS_PCT
    ) * Fraction(m.trigger_price):
        raise ValueError(f"Stop distance {stop_dist_pct} exceeds {_risk.MAX_STOP_LOSS_PCT}")

    wl_entry = _lookup_watchlist_entry(watchlist_manifest, m.symbol)
    eff_now_ms = now_ms if now_ms is not None else (time.time_ns() // 1_000_000)
    if live_intake:
        if m.side == "SELL":
            if m.shortable is False or m.easy_to_borrow is False:
                raise ValueError(f"SELL preset rejected for non-ETB symbol {m.symbol}")
            if wl_entry is not None and (
                wl_entry.get("shortable") is not True or wl_entry.get("easy_to_borrow") is not True
            ):
                raise ValueError(f"SELL preset rejected by watchlist borrow gate for {m.symbol}")
        _check_live_intake(
            m,
            vu,
            eff_now_ms,
            prof,
            wl_entry,
            expected_source,
            watchlist_manifest=watchlist_manifest,
        )
    elif m.side == "SELL":
        if m.shortable is False or m.easy_to_borrow is False:
            raise ValueError(f"SELL preset rejected for non-ETB symbol {m.symbol}")
        _check_non_live_short_borrow(
            m.symbol,
            venue=vu,
            wl_entry=wl_entry,
            now_ms=eff_now_ms,
            require_affirmative_borrow=require_affirmative_borrow,
            watchlist_manifest=watchlist_manifest,
        )

    resolved_vp = m.venue_profile or _resolve_default_paper_venue_profile(vu)
    trig_norm = _format_decimal_hash_token(m.trigger_price)
    stop_norm = _format_decimal_hash_token(q_stop)
    digest_src = (
        f"{m.symbol}:{m.ts_utc_ms}:{m.side}:{m.session}:"
        f"{trig_norm}:{stop_norm}:{m.trailing_schedule}"
    )
    staged_alert_id = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
    eff_obs_src = observed_data_source
    eff_obs_ts = observed_data_ts_utc_ms
    raw_pol = payload.get("market_data_source_policy")
    if (
        eff_obs_src is None
        and eff_obs_ts is None
        and m.alert_id == staged_alert_id
        and isinstance(raw_pol, Mapping)
    ):
        # Replay of a staged v1 row, which arrives without its out-of-band quote. Rebuild the
        # quote observation only from what the row itself carries and this validator can
        # check: its alert_id is the digest of its own fields, its declared data_source is the
        # observed feed, and that feed is one the fixed quote schedule allows for this bar. The
        # rebuilt policy is still compared field by field with the stored one below. The
        # observation is the row's own statement (audit metadata; no order path reads it).
        cand_obs_src = raw_pol.get("observed_data_source")
        cand_obs_ts = raw_pol.get("observed_data_ts_utc_ms")
        if (
            isinstance(cand_obs_src, str)
            and cand_obs_src.strip() == m.data_source
            and type(cand_obs_ts) is int
            and cand_obs_ts >= 0
        ):
            # Quotes are always read from Alpaca feeds, whatever venue the row routes to.
            quote_pol = build_session_broker_metadata(
                m.session, venue="ALPACA", ts_utc_ms=m.ts_utc_ms
            )["market_data_source_policy"]
            if m.data_source in (quote_pol["scheduled_primary_feed"], quote_pol["fallback_feed"]):
                eff_obs_src = m.data_source
                eff_obs_ts = cand_obs_ts

    session_presets = _build_staged_session_order_presets(
        symbol=m.symbol,
        side=route_side,
        ref_price=m.trigger_price,
        natr_pct=m.natr_pct,
        venue_profile=resolved_vp,
        wl_entry=wl_entry,
        min_trailing_pct=m.min_trailing_pct,
        archetype=m.setup_archetype or "EARLY_EP_MOMENTUM_BURST",
        pair_symbol=m.pair_symbol,
        venue=vu,
        ts_utc_ms=m.ts_utc_ms,
        data_source=m.data_source,
        active_session=m.session,
        observed_data_source=eff_obs_src,
        observed_data_ts_utc_ms=eff_obs_ts,
    )
    active_sp = sync_active_session_stop_and_collar(
        session_presets,
        session=m.session,
        route_side=route_side,
        stop_price=q_stop,
        limit_collar_pct=prof.limit_collar_pct,
    )
    validate_rth_oto_stop_feasibility(
        venue=vu,
        session=m.session,
        route_side=route_side,
        ref_price=m.trigger_price,
        entry_limit_price=Decimal(str(active_sp["entry_limit_price"])),
        stop_price=q_stop,
    )
    for derived_key in _STAGED_DERIVED_BROKER_FIELDS:
        if derived_key in payload and payload[derived_key] != active_sp[derived_key]:
            raise ValueError(
                f"Contradictory {derived_key} in v1 payload; does not match active "
                f"{m.session} broker contract"
            )
    eff_min_trail = round(float(active_sp["min_trailing_pct"]), 6)
    r_locks: dict[str, Any] = {
        "be_plus_fee_price": active_sp["be_plus_fee_price"],
        "lock_at_1r": active_sp["lock_at_1r"],
        "lock_at_2r": active_sp["lock_at_2r"],
        "lock_at_3r": active_sp["lock_at_3r"],
        "fast_sell_non_noise_reverse_trigger": active_sp["fast_sell_non_noise_reverse_trigger"],
    }
    cal_cat = (
        m.calibrated_category
        or _opt_db_str((wl_entry or {}).get("calibrated_category"))
        or _opt_db_str((wl_entry or {}).get("potential_category"))
        or m.setup_archetype
    )
    ta_score = (
        m.technical_alignment_score
        if m.technical_alignment_score is not None
        else _opt_db_float((wl_entry or {}).get("technical_alignment_score"))
    )
    if ta_score is not None and not (0.0 <= ta_score <= 100.0):
        ta_score = None
    eff_rvol = (
        m.rvol
        if m.rvol is not None
        else _opt_db_float(
            (wl_entry or {}).get("rvol_normalized")
            if (wl_entry or {}).get("rvol_normalized") is not None
            else (wl_entry or {}).get("rvol")
        )
    )
    eff_trf = (
        m.darkpool_trf_ratio
        if m.darkpool_trf_ratio is not None
        else _opt_db_float((wl_entry or {}).get("darkpool_trf_ratio"))
    )
    reason_raw: dict[str, Any] = {
        k: v
        for k, v in (
            ("calibrated_category", cal_cat),
            ("setup_archetype", m.setup_archetype),
            ("rvol", round(eff_rvol, 3) if eff_rvol is not None else None),
            (
                "darkpool_trf_ratio",
                round(eff_trf, 4) if eff_trf is not None and 0.0 <= eff_trf <= 1.0 else None,
            ),
            ("technical_alignment_score", round(ta_score, 2) if ta_score is not None else None),
        )
        if v is not None
    }
    if m.momentum_trigger_reason:
        reason_raw = {**m.momentum_trigger_reason, **reason_raw}

    trig_f = float(m.trigger_price)
    stop_f = float(q_stop)
    stop_dist_f = float(stop_dist_pct)
    natr_f = float(m.natr_pct)
    if (
        not math.isfinite(trig_f)
        or trig_f <= 0.0
        or trig_f >= 1e9
        or Decimal(str(trig_f)) != m.trigger_price
    ):
        raise ValueError(
            f"Serialized trigger_price {m.trigger_price} loses precision or overflows (0, 1e9)"
        )
    if (
        not math.isfinite(stop_f)
        or stop_f <= 0.0
        or stop_f >= 1e9
        or Decimal(str(stop_f)) != q_stop
    ):
        raise ValueError(f"Serialized stop_price {q_stop} loses precision or overflows (0, 1e9)")
    if m.side == "BUY" and stop_f >= trig_f:
        raise ValueError(
            f"Serialized BUY stop {stop_f} must stay strictly < trigger {trig_f} after float cast"
        )
    if m.side == "SELL" and stop_f <= trig_f:
        raise ValueError(
            f"Serialized SELL stop {stop_f} must stay strictly > trigger {trig_f} after float cast"
        )
    if not math.isfinite(natr_f) or natr_f <= 0.0 or Decimal(str(natr_f)) != m.natr_pct:
        raise ValueError(
            f"Serialized natr_pct {m.natr_pct} must stay positive, finite, and lossless"
        )
    collar_f = float(m.limit_collar_bps)
    if (
        not math.isfinite(collar_f)
        or collar_f < 0.0
        or collar_f > 100.0
        or Decimal(str(collar_f)) != m.limit_collar_bps
    ):
        raise ValueError(
            f"Serialized limit_collar_bps {m.limit_collar_bps} "
            "loses precision or overflows [0, 100]"
        )
    if not math.isfinite(stop_dist_f) or stop_dist_f <= 0.0:
        raise ValueError(f"Serialized stop_distance_pct {stop_dist_pct} must stay positive")

    staged: dict[str, Any] = {
        "alert_id": staged_alert_id,
        "schema_version": m.schema_version,
        "symbol": m.symbol,
        "ts_utc_ms": m.ts_utc_ms,
        "bar_confirmed": True,
        "side": m.side,
        "qty": 1,
        "venue": vu,
        "venue_profile": resolved_vp,
        "session": m.session,
        "order_type": m.order_type,
        "trigger_price": trig_f,
        "stop_price": stop_f,
        "stop_distance_pct": stop_dist_f,
        "limit_collar_bps": collar_f
        if m.order_type == "STOP_LIMIT"
        else float(prof.limit_collar_pct * 10_000),
        "trailing_schedule": m.trailing_schedule,
        "natr_pct": natr_f,
        "auto_reverse": m.auto_reverse,
        "auto_reentry": m.auto_reentry,
        "reentry_cooldown_secs": m.reentry_cooldown_secs,
        "strategy_id": m.strategy_id,
        "semi_auto_confirmed": False,
        "staged_at_utc": datetime.fromtimestamp(eff_now_ms / 1000, tz=UTC).isoformat(),
        "min_trailing_pct": eff_min_trail,
        "execution_mechanism": str(
            active_sp.get("execution_mechanism")
            or _SESSION_EXEC_MECHANISM.get(m.session, "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT")
        ),
        "broker_entry_order": active_sp["broker_entry_order"],
        "protective_order_mechanism": active_sp["protective_order_mechanism"],
        "broker_protective_order": active_sp["broker_protective_order"],
        "market_data_source_policy": active_sp["market_data_source_policy"],
        "auto_reverse_policy": m.auto_reverse_policy or "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE",
        "r_lock_levels": r_locks,
        "session_order_presets": session_presets,
    }
    optional_fields: tuple[tuple[str, Any], ...] = (
        ("data_source", m.data_source),
        ("pair_symbol", m.pair_symbol),
        ("setup_archetype", m.setup_archetype),
        ("macro_regime", m.macro_regime),
        ("rvol", m.rvol),
        ("darkpool_trf_ratio", m.darkpool_trf_ratio),
        ("hidden_volume_ratio", m.hidden_volume_ratio),
        ("vol_buildup_ratio", m.vol_buildup_ratio),
        ("unusual_volume_buildup", m.unusual_volume_buildup),
        ("peak_confirmed", m.peak_confirmed),
        ("is_leveraged_or_inverse", m.is_leveraged_or_inverse),
        ("shortable", m.shortable),
        ("easy_to_borrow", m.easy_to_borrow),
        ("script_kind", m.script_kind),
        ("order_preset_id", m.order_preset_id),
        ("calibrated_category", cal_cat),
        ("technical_alignment_score", round(ta_score, 2) if ta_score is not None else None),
        ("momentum_trigger_reason", reason_raw or None),
    )
    for key, val in optional_fields:
        if val is not None:
            staged[key] = val
    return staged


def stage_tv_alert_preset(
    payload: Mapping[str, Any],
    *,
    staged_path: Path = DEFAULT_STAGED_PATH,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    venue: str = "IBKR",
    live_intake: bool = False,
    require_affirmative_borrow: bool = True,
    expected_source: _IntakeSource = "tradingview_pine_v6",
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
    now_ms: int | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Validate, prune stale/executed on live intake, deduplicate, and atomically stage preset."""
    if not require_affirmative_borrow:
        raise ValueError(
            "Refusing require_affirmative_borrow=False on writable stage_tv_alert_preset"
        )
    eff_now_ms = (
        now_ms
        if now_ms is not None
        else (int(now_utc.astimezone(UTC).timestamp() * 1000) if now_utc is not None else None)
    )
    wl_data = _load_watchlist_manifest(watchlist_path)
    preset = validate_tv_alert_payload(
        payload,
        watchlist_manifest=wl_data,
        venue=venue,
        live_intake=live_intake,
        require_affirmative_borrow=require_affirmative_borrow,
        expected_source=expected_source,
        observed_data_source=observed_data_source,
        observed_data_ts_utc_ms=observed_data_ts_utc_ms,
        now_ms=eff_now_ms,
    )
    if eff_now_ms is None and not live_intake:
        replay_ts_ms = preset.get("ts_utc_ms")
        if type(replay_ts_ms) is int and 0 < replay_ts_ms <= (time.time_ns() // 1_000_000):
            preset["staged_at_utc"] = datetime.fromtimestamp(
                replay_ts_ms / 1000, tz=UTC
            ).isoformat()
    # Preview may replay a historical bar under an overnight profile, but cannot
    # stage a sub-minute, closed-market, or cross-session bell bar.
    if not live_intake and preset["session"] == "OVERNIGHT":
        close_ms = preset["ts_utc_ms"]
        if close_ms % 60_000 != 0:
            raise ValueError("Expected a confirmed whole-minute bar close")
        close_session = _eng.classify_us_equity_session_et(close_ms * 1_000_000)
        if close_session == "CLOSED":
            raise ValueError("Cannot stage an OVERNIGHT bar while XNYS was closed")
        _check_bar_start(close_ms, close_session)
    _require_native_bridge_path(staged_path)
    try:
        _validate_strict_json_value(preset, path="$")
        json.dumps(preset, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Staged preset is not strictly JSON-serializable: {exc}") from exc
    with _staged_file_lock(staged_path):
        if live_intake and staged_path.is_file():
            prune_now = (
                now_utc.astimezone(UTC)
                if now_utc is not None
                else datetime.fromtimestamp(
                    (eff_now_ms / 1000.0)
                    if eff_now_ms is not None
                    else (time.time_ns() / 1_000_000_000),
                    tz=UTC,
                )
            )
            prune_and_archive_staged_presets(
                staged_path=staged_path,
                now_utc=prune_now,
            )
        persist_staged_preset_record(
            staged_path,
            preset,
            source="tv_bridge",
            status="ACTIVE_STAGED",
            input_form="tv_alert_v1",
        )
    return preset


def _stage_tv_alert_batch(
    items: Sequence[Any],
    *,
    staged_path: Path = DEFAULT_STAGED_PATH,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    venue: str = "IBKR",
    live_intake: bool = False,
    require_affirmative_borrow: bool = True,
    now_ms: int | None = None,
    now_utc: datetime | None = None,
) -> list[dict[str, Any]]:
    """Validate an entire alert batch fail-closed before committing atomically to all stores."""
    if not require_affirmative_borrow:
        raise ValueError(
            "Refusing require_affirmative_borrow=False on writable _stage_tv_alert_batch"
        )
    if not items:
        raise ValueError("Empty alert batch refused")
    if len(items) == 1:
        item = items[0]
        if not isinstance(item, Mapping):
            raise ValueError("Alert batch entry must be a JSON object")
        return [
            stage_tv_alert_preset(
                item,
                staged_path=staged_path,
                watchlist_path=watchlist_path,
                venue=venue,
                live_intake=live_intake,
                require_affirmative_borrow=require_affirmative_borrow,
                now_ms=now_ms,
                now_utc=now_utc,
            )
        ]
    _require_native_bridge_path(staged_path)
    wl_manifest = _load_watchlist_manifest(watchlist_path)
    wall_now_ms = time.time_ns() // 1_000_000
    eff_now_ms = (
        now_ms
        if now_ms is not None
        else (int(now_utc.astimezone(UTC).timestamp() * 1000) if now_utc is not None else None)
    )
    validated: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("Alert batch entry must be a JSON object")
        preset = validate_tv_alert_payload(
            item,
            watchlist_manifest=wl_manifest,
            venue=venue,
            live_intake=live_intake,
            require_affirmative_borrow=require_affirmative_borrow,
            now_ms=eff_now_ms,
        )
        if eff_now_ms is None and not live_intake:
            replay_ts_ms = preset.get("ts_utc_ms")
            if type(replay_ts_ms) is int and 0 < replay_ts_ms <= wall_now_ms:
                preset["staged_at_utc"] = datetime.fromtimestamp(
                    replay_ts_ms / 1000, tz=UTC
                ).isoformat()
        if not live_intake and preset["session"] == "OVERNIGHT":
            close_ms = preset["ts_utc_ms"]
            if close_ms % 60_000 != 0:
                raise ValueError("Expected a confirmed whole-minute bar close")
            close_session = _eng.classify_us_equity_session_et(close_ms * 1_000_000)
            if close_session == "CLOSED":
                raise ValueError("Cannot stage an OVERNIGHT bar while XNYS was closed")
            _check_bar_start(close_ms, close_session)
        try:
            _validate_strict_json_value(preset, path="$")
            json.dumps(preset, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Staged preset is not strictly JSON-serializable: {exc}") from exc
        validated.append(preset)

    with _staged_file_lock(staged_path):
        if live_intake and staged_path.is_file():
            prune_now = (
                now_utc.astimezone(UTC)
                if now_utc is not None
                else datetime.fromtimestamp(
                    (eff_now_ms / 1000.0) if eff_now_ms is not None else (wall_now_ms / 1000.0),
                    tz=UTC,
                )
            )
            prune_and_archive_staged_presets(
                staged_path=staged_path,
                now_utc=prune_now,
            )
        _persist_staged_preset_batch_locked(
            staged_path,
            validated,
            source="tv_bridge",
            status="ACTIVE_STAGED",
            input_form="tv_alert_v1",
        )
    return validated


def _build_alpaca_paper_data_client() -> Any:
    """Build an authenticated Alpaca market data client using paper-profile env credentials."""
    from alpaca.data.historical import StockHistoricalDataClient

    from tier0_sota.live.scanner import resolve_alpaca_env_creds

    key, sec = resolve_alpaca_env_creds("ALPACA_PA1")
    if not key or not sec:
        raise RuntimeError(
            "Missing Alpaca paper data credentials (run under `fnox exec --profile paper`)"
        )
    if key.upper().startswith("AK"):
        raise PermissionError("Refused live AK* Alpaca key in observational quote fetch")
    return StockHistoricalDataClient(key, sec)


def _extract_valid_quote(
    raw_quote: Any, *, now_utc: datetime, max_age_secs: float
) -> dict[str, Any]:
    """Validate bid/ask positivity, ordering, and quote freshness fail-closed."""
    bid = float(getattr(raw_quote, "bid_price", 0.0) or 0.0)
    ask = float(getattr(raw_quote, "ask_price", 0.0) or 0.0)
    if bid <= 0.0 or ask <= 0.0 or ask < bid:
        raise ValueError(f"Invalid quote prices (bid={bid}, ask={ask})")
    q_ts = getattr(raw_quote, "timestamp", None)
    if not isinstance(q_ts, datetime):
        raise ValueError("Quote is missing UTC timestamp")
    q_utc = q_ts.replace(tzinfo=UTC) if q_ts.tzinfo is None else q_ts.astimezone(UTC)
    age_secs = (now_utc - q_utc).total_seconds()
    if not -2.0 <= age_secs <= max_age_secs:
        raise ValueError(f"Stale or future quote (age_secs={age_secs:.2f}s, max={max_age_secs}s)")
    return {
        "bid": round(bid, 4),
        "ask": round(ask, 4),
        "mid": round((bid + ask) / 2.0, 4),
        "timestamp_utc": q_utc.isoformat(),
        "timestamp_utc_ms": int(q_utc.timestamp() * 1000),
        "age_secs": round(max(0.0, age_secs), 3),
    }


def fetch_live_quote_stage_inputs(
    symbol: str,
    *,
    side: Literal["BUY", "SELL"] = "BUY",
    venue: str = "ALPACA",
    venue_profile: str | None = None,
    watchlist_path: Path = DEFAULT_MOVERS_PATH,
    data_client: Any | None = None,
    now_utc: datetime | None = None,
    max_quote_age_secs: float = 60.0,
) -> dict[str, Any]:
    """Fetch a live BOATS (overnight) or SIP quote and build a fail-closed staged payload."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockLatestQuoteRequest

    sym = TvAlertV1._clean_symbol(symbol)
    if not sym:
        raise ValueError("Symbol must be non-empty")
    side_u = side.strip().upper()
    if side_u not in {"BUY", "SELL"}:
        raise ValueError(f"Side must be BUY or SELL, got {side!r}")
    vu = venue.strip().upper()
    if vu not in {"IBKR", "ALPACA"}:
        raise ValueError(f"TV preset venue must be IBKR or ALPACA, got {venue!r}")

    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    now_ms = int(now.timestamp() * 1000)
    bar_ms = (now_ms // 60_000) * 60_000
    session = _eng.classify_us_equity_session_et(now_ms * 1_000_000)
    if session == "CLOSED":
        raise ValueError("Refused live quote stage while XNYS 24/5 session is CLOSED")
    if vu == "ALPACA" and side_u == "SELL" and session == "OVERNIGHT":
        raise ValueError(
            "ALPACA overnight SHORT unsupported: "
            "ALPACA_OVERNIGHT_SHORT_UNSUPPORTED_ROUTE_IBKR_OR_INVERSE"
        )
    if session == "OVERNIGHT":
        _check_bar_start(bar_ms, session)

    wl_data = _load_watchlist_manifest(watchlist_path)
    wl_entry = _lookup_watchlist_entry(wl_data, sym) or {}
    natr_raw = wl_entry.get("natr_pct")
    try:
        natr_f = float(natr_raw) if natr_raw is not None else 0.015
    except (TypeError, ValueError):
        natr_f = 0.015
    if not math.isfinite(natr_f) or natr_f <= 0.0:
        natr_f = 0.015
    natr_dec = max(Decimal("0.001"), min(Decimal("0.50"), Decimal(str(round(natr_f, 6)))))

    client = data_client if data_client is not None else _build_alpaca_paper_data_client()
    now_ns = now_ms * 1_000_000
    dt_et = now.astimezone(_NY_TZ)
    post_cutover = dt_et.date() >= _eng.SIP_23X5_CUTOVER_DATE
    is_dark_window = session == "OVERNIGHT" and _eng.is_sip_dark_boats_overnight_window_et(now_ns)
    feed_plan: list[tuple[Any, str, _IntakeSource]]
    if session != "OVERNIGHT":
        feed_plan = [(DataFeed.SIP, "sip", "alpaca_sip")]
    elif not post_cutover or is_dark_window:
        feed_plan = [(DataFeed.BOATS, "boats", "alpaca_boats")]
    else:
        feed_plan = [
            (DataFeed.SIP, "sip", "alpaca_sip"),
            (DataFeed.BOATS, "boats", "alpaca_boats"),
        ]

    q_info: dict[str, Any] | None = None
    raw_quote: Any = None
    feed_label = ""
    observed_source: _IntakeSource = "alpaca_sip"
    last_err: Exception | None = None
    for candidate_feed, candidate_label, candidate_source in feed_plan:
        try:
            quotes_resp = client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=sym, feed=candidate_feed)
            )
            if not isinstance(quotes_resp, Mapping) or sym not in quotes_resp:
                raise ValueError(f"Missing live {candidate_label.upper()} quote for {sym}")
            response_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
            q_info = _extract_valid_quote(
                quotes_resp[sym], now_utc=response_now, max_age_secs=max_quote_age_secs
            )
            raw_quote = quotes_resp[sym]
            feed_label = candidate_label
            observed_source = candidate_source
            break
        except Exception as exc:
            last_err = exc
            continue
    if q_info is None:
        if last_err is not None:
            raise last_err
        raise ValueError(f"Missing live quote for {sym}")

    sip_ref_px: float | None = None
    boats_vs_sip_usd: float | None = None
    boats_vs_sip_bps: float | None = None
    if session == "OVERNIGHT" and feed_label == "sip":
        sip_ref_px = q_info["mid"]
    elif session == "OVERNIGHT" and (not post_cutover or is_dark_window):
        try:
            sip_resp = client.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=sym, feed=DataFeed.SIP)
            )
            if isinstance(sip_resp, Mapping) and sym in sip_resp:
                sip_q = sip_resp[sym]
                sip_bid = float(getattr(sip_q, "bid_price", 0.0) or 0.0)
                sip_ask = float(getattr(sip_q, "ask_price", 0.0) or 0.0)
                if sip_bid > 0.0 and sip_ask > 0.0:
                    sip_ref_px = round((sip_bid + sip_ask) / 2.0, 4)
        except Exception:
            sip_ref_px = None

    # Every request is done: this is the instant the caller acts on. The checks above ran when
    # the quote arrived, and the SIP reference read can take long after that, so the session
    # and the quote's age are established again here and the stated age is the age now.
    return_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    return_session = _eng.classify_us_equity_session_et(
        int(return_now.timestamp() * 1000) * 1_000_000
    )
    if return_session != session:
        raise ValueError(
            f"Refused live quote stage: session changed from {session} to {return_session} "
            "during the quote fetch"
        )
    q_info = _extract_valid_quote(raw_quote, now_utc=return_now, max_age_secs=max_quote_age_secs)

    ref_px = q_info["ask"] if side_u == "BUY" else q_info["bid"]
    if feed_label == "boats" and sip_ref_px is not None and sip_ref_px > 0.0:
        boats_vs_sip_usd = round(ref_px - sip_ref_px, 4)
        boats_vs_sip_bps = round(((ref_px - sip_ref_px) / sip_ref_px) * 10_000.0, 2)

    sched_name, profiles = _eng.select_pooled_trailing_schedule(natr_dec)
    prof = _eng.get_session_protection_profile(session, profiles)
    route_side: _risk.Side = "LONG" if side_u == "BUY" else "SHORT"
    ref_dec = Decimal(str(ref_px))
    stop_dec = compute_session_initial_stop(
        ref_dec, route_side, venue=vu, session=session, max_loss_pct=prof.initial_max_loss_pct
    )
    resolved_vp = (
        venue_profile.strip().upper() if venue_profile else _resolve_default_paper_venue_profile(vu)
    )
    arch = (
        str(
            wl_entry.get("setup_archetype")
            or wl_entry.get("potential_category")
            or "EARLY_EP_MOMENTUM_BURST"
        )
        .strip()
        .upper()
    )
    if arch not in get_args(_Archetype):
        arch = "EARLY_EP_MOMENTUM_BURST"

    payload: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": sym,
        "ts_utc_ms": bar_ms,
        "bar_confirmed": True,
        "side": side_u,
        "qty": 1,
        "venue": vu,
        "venue_profile": resolved_vp,
        "session": session,
        "order_type": prof.order_mode,
        "trigger_price": ref_px,
        "stop_price": float(stop_dec),
        "limit_collar_bps": float(prof.limit_collar_pct * 10_000),
        "trailing_schedule": sched_name,
        "natr_pct": float(natr_dec),
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "setup_archetype": arch,
        "script_kind": "indicator",
        "data_source": observed_source,
    }
    if wl_entry.get("pair_symbol"):
        payload["pair_symbol"] = str(wl_entry["pair_symbol"]).strip().upper()
    return {
        "ok": True,
        "symbol": sym,
        "side": side_u,
        "venue": vu,
        "venue_profile": resolved_vp,
        "session": session,
        "feed": feed_label,
        "observed_data_source": observed_source,
        "observed_data_ts_utc_ms": q_info["timestamp_utc_ms"],
        "quote": {
            **q_info,
            "entry_ref": ref_px,
            "stop_price": float(stop_dec),
            "limit_collar_bps": float(prof.limit_collar_pct * 10_000),
            "sip_reference_price": sip_ref_px,
            "boats_vs_sip_delta_usd": boats_vs_sip_usd,
            "boats_vs_sip_delta_bps": boats_vs_sip_bps,
        },
        "payload": payload,
    }


def stage_symbol_from_live_quote(
    symbol: str,
    *,
    side: Literal["BUY", "SELL"] = "BUY",
    staged_path: Path = DEFAULT_PACK_STAGED_PATH,
    watchlist_path: Path = DEFAULT_MOVERS_PATH,
    venue: str = "ALPACA",
    venue_profile: str | None = None,
    data_client: Any | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Stage a fresh zero-manual-price BOATS/SIP preset (qty=1, semi_auto_confirmed=False)."""
    quote_res = fetch_live_quote_stage_inputs(
        symbol,
        side=side,
        venue=venue,
        venue_profile=venue_profile,
        watchlist_path=watchlist_path,
        data_client=data_client,
        now_utc=now_utc,
    )
    preset = stage_tv_alert_preset(
        quote_res["payload"],
        staged_path=staged_path,
        watchlist_path=watchlist_path,
        venue=venue,
        live_intake=False,
        expected_source=cast(_IntakeSource, quote_res["payload"]["data_source"]),
        observed_data_source=quote_res["observed_data_source"],
        observed_data_ts_utc_ms=quote_res["observed_data_ts_utc_ms"],
        now_utc=now_utc,
    )
    return {
        "ok": True,
        "reused": False,
        "alert_id": preset["alert_id"],
        "feed": quote_res["feed"],
        "quote": quote_res["quote"],
        "preset": preset,
    }


def resolve_or_stage_symbol_alert(
    symbol_or_alert_id: str,
    *,
    side: Literal["BUY", "SELL"] | None = None,
    staged_path: Path = DEFAULT_PACK_STAGED_PATH,
    watchlist_path: Path = DEFAULT_MOVERS_PATH,
    venue: str | None = None,
    venue_profile: str | None = None,
    refresh_quote: bool = False,
    data_client: Any | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Resolve an active staged alert_id or stage a fresh BOATS/SIP preset for a symbol."""
    raw = symbol_or_alert_id.strip()
    if not raw:
        raise ValueError("symbol_or_alert_id must be non-empty")
    _require_native_bridge_path(staged_path)
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    now_ms_reuse = int(now.timestamp() * 1000)
    req_vp_norm = (
        str(venue_profile).strip().upper()
        if isinstance(venue_profile, str) and venue_profile.strip()
        else None
    )
    wl_manifest_reuse: Mapping[str, Any] | None = None

    def _row_is_valid_reusable(
        row: Any,
        *,
        require_session: str | None = None,
        require_venue_profile: str | None = None,
    ) -> bool:
        if not isinstance(row, Mapping):
            return False
        aid = str(row.get("alert_id") or "").strip()
        if not _HEX_ALERT_ID_RE.fullmatch(aid):
            return False
        if row.get("schema_version") != "tier0.tv-alert.v1":
            return False
        if type(row.get("qty")) is not int or row.get("qty") != 1:
            return False
        if row.get("semi_auto_confirmed") is not False:
            return False
        if (
            ("paper_only" in row and row.get("paper_only") is not True)
            or ("live_execution_enabled" in row and row.get("live_execution_enabled") is not False)
            or ("order_eligible" in row and row.get("order_eligible") is not False)
        ):
            return False
        if row.get("bar_confirmed") is not True:
            return False
        side_norm = str(row.get("side") or "").strip().upper()
        if side_norm not in {"BUY", "SELL"}:
            return False
        venue_norm = str(row.get("venue") or "").strip().upper()
        if venue_norm not in {"IBKR", "ALPACA"}:
            return False
        vp = row.get("venue_profile")
        if (
            not isinstance(vp, str)
            or vp not in _PAPER_VENUE_PROFILES
            or not vp.startswith(f"{venue_norm}_")
        ):
            return False
        if require_venue_profile is not None and vp != require_venue_profile:
            return False
        ds = row.get("data_source")
        if not isinstance(ds, str) or ds.strip() not in {
            "tradingview_pine_v6",
            "alpaca_sip",
            "alpaca_boats",
            "alpaca_overnight",
            "alpaca_sip_boats_overnight",
            "alpaca_screener",
            "prewall_lake",
        }:
            return False
        sess_norm = str(row.get("session") or "").strip().upper()
        if sess_norm not in _VALID_SESSIONS_24X5:
            return False
        trailing_sched = str(row.get("trailing_schedule") or "").strip()
        if trailing_sched not in {"tight_near_lossless", "baseline", "wide_natr_adaptive"}:
            return False
        try:
            refuse_live_endpoints(row)
            _validate_nested_preset_safety_locks(row, label="reused")
            _validate_strict_json_value(
                row,
                path="$.reused",
                allow_decimal_keys=_STAGED_STORE_DECIMAL_KEYS,
                _propagate_decimal_keys=True,
            )
            _validate_staged_price_stop_contract(
                row,
                label="reused",
                require_prices=True,
                allow_entry_limit_base=(row.get("schema_version") != "tier0.tv-alert.v1"),
            )
            tp_exact = _parse_strict_finite_decimal(row["trigger_price"], "reused.trigger_price")
            sp_exact = _parse_strict_finite_decimal(row["stop_price"], "reused.stop_price")
            sop_r = row.get("session_order_presets")
            if (
                isinstance(sop_r, Mapping)
                and sess_norm in sop_r
                and isinstance(sop_r[sess_norm], Mapping)
            ):
                active_sop = sop_r[sess_norm]
                _validate_broker_entry_order_lock(
                    active_sop.get("broker_entry_order"), label=f"reused ({sess_norm})"
                )
                if active_sop.get("initial_stop_price") is not None:
                    init_sop = _parse_strict_finite_decimal(
                        active_sop.get("initial_stop_price"), "reused.initial_stop_price"
                    )
                    if init_sop != sp_exact:
                        return False
                if (
                    ("paper_only" in active_sop and active_sop.get("paper_only") is not True)
                    or (
                        "live_execution_enabled" in active_sop
                        and active_sop.get("live_execution_enabled") is not False
                    )
                    or (
                        "semi_auto_confirmed" in active_sop
                        and active_sop.get("semi_auto_confirmed") is not False
                    )
                ):
                    return False
                for om_k in ("order_type", "order_mode"):
                    if active_sop.get(om_k) is not None and (
                        str(active_sop.get(om_k)).strip().upper()
                        != str(row.get("order_type") or "").strip().upper()
                    ):
                        return False
                for cb_k in ("limit_collar_bps", "collar_bps"):
                    if active_sop.get(cb_k) is not None and (
                        _parse_strict_finite_decimal(active_sop.get(cb_k), f"reused.sop.{cb_k}")
                        != _parse_strict_finite_decimal(
                            row.get("limit_collar_bps"), "reused.limit_collar_bps"
                        )
                    ):
                        return False
            validate_session_preset_contract(
                session=sess_norm,
                side=side_norm,
                venue=venue_norm,
                qty=row.get("qty"),
                natr_pct=row.get("natr_pct"),
                order_type=row.get("order_type"),
                limit_collar_bps=row.get("limit_collar_bps"),
                trailing_schedule=trailing_sched,
                wire_fields=row,
                ref_price=tp_exact,
                semi_auto_confirmed=row.get("semi_auto_confirmed"),
                live_execution_enabled=row.get("live_execution_enabled"),
                paper_only=row.get("paper_only"),
                validate_local_stop_price=True,
            )
            if side_norm == "SELL":
                nonlocal wl_manifest_reuse
                if wl_manifest_reuse is None:
                    wl_manifest_reuse = _load_watchlist_manifest(watchlist_path)
                row_sym_chk = str(row.get("symbol") or "").strip().upper()
                wl_entry_reuse = _lookup_watchlist_entry(wl_manifest_reuse, row_sym_chk)
                _check_manifest_ssr_not_active_or_corrupt(
                    row_sym_chk, wl_manifest_reuse, wl_entry_reuse, now_ms=now_ms_reuse
                )
                _require_affirmative_short_borrow(
                    row_sym_chk,
                    venue=venue_norm,
                    wl_entry=wl_entry_reuse,
                    now_ms=now_ms_reuse,
                )
        except ValueError:
            return False
        ts_ms = row.get("ts_utc_ms")
        if type(ts_ms) is not int or ts_ms <= 0:
            return False
        row_sym = str(row.get("symbol") or "").strip().upper()
        tp_norm = _format_decimal_hash_token(tp_exact)
        sp_norm = _format_decimal_hash_token(sp_exact)
        digest_src = (
            f"{row_sym}:{ts_ms}:{side_norm}:{sess_norm}:{tp_norm}:{sp_norm}:{trailing_sched}"
        )
        expected_aid = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
        if aid.lower() != expected_aid:
            return False
        row_dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
        age_secs = (now - row_dt).total_seconds()
        max_reuse_secs = float(_ARCHIVE_STALE_AGE_HOURS * 3600)
        if age_secs < 0.0 or age_secs > max_reuse_secs:
            return False
        if not _is_same_session_instance(row_dt, now, sess_norm):
            return False
        staged_dt = _parse_iso_utc(row.get("staged_at_utc"))
        if staged_dt is not None and (
            staged_dt > now + timedelta(seconds=1)
            or not _is_same_session_instance(staged_dt, now, sess_norm)
        ):
            return False
        return require_session is None or sess_norm == require_session

    def _collect_blocked_reuse_ids() -> set[str]:
        eff_manifest_dir = (
            staged_path.parent.parent
            if staged_path.parent.name == "tv_sota_pack"
            else staged_path.parent
        )
        blocked = _collect_executed_tv_alert_ids(eff_manifest_dir)
        audit_db = _resolve_tv_audit_duckdb_path(staged_path)
        _, arch_ids, pend_dig, exec_ids = _load_audit_staged_state_full(audit_db)
        blocked |= {a.lower() for a in arch_ids} | exec_ids | {p.lower() for p in pend_dig}
        return blocked

    def _read_reusable_candidates(cand_path: Path) -> list[Any]:
        if not cand_path.is_file() or cand_path.is_symlink():
            return []
        try:
            _require_native_bridge_path(cand_path)
            doc = _loads_strict_json(
                _read_regular_bytes_nofollow(cand_path).decode("utf-8"),
                exact_staged_store=True,
            )
        except (OSError, UnicodeDecodeError, ValueError):
            return []
        if (
            not isinstance(doc, Mapping)
            or doc.get("paper_only") is not True
            or doc.get("live_execution_enabled") is not False
            or doc.get("semi_auto_confirmed") is not False
            or ("order_eligible" in doc and doc.get("order_eligible") is not False)
        ):
            return []
        raw_presets = doc.get("presets")
        return list(raw_presets) if isinstance(raw_presets, list) else []

    req_side_u = side.strip().upper() if isinstance(side, str) and side.strip() else None
    req_venue_u = venue.strip().upper() if isinstance(venue, str) and venue.strip() else None
    cur_sess = _eng.classify_us_equity_session_et(int(now.timestamp() * 1_000_000_000))
    if _HEX_ALERT_ID_RE.fullmatch(raw):
        target_aid = raw.lower()
        if cur_sess == "CLOSED":
            raise ValueError(f"Active valid staged preset not found for alert_id={target_aid}")
        blocked_ids = _collect_blocked_reuse_ids()
        if target_aid in blocked_ids:
            raise ValueError(f"Active valid staged preset not found for alert_id={target_aid}")
        for cand_path in (staged_path, staged_path.parent / "staged_scan_presets.json"):
            for row in _read_reusable_candidates(cand_path):
                if (
                    _row_is_valid_reusable(
                        row,
                        require_session=cur_sess,
                        require_venue_profile=req_vp_norm,
                    )
                    and str(row.get("alert_id") or "").strip().lower() == target_aid
                    and not (_preset_alert_id_family(row) & blocked_ids)
                    and (
                        req_side_u is None
                        or str(row.get("side") or "").strip().upper() == req_side_u
                    )
                    and (
                        req_venue_u is None
                        or str(row.get("venue") or "").strip().upper() == req_venue_u
                    )
                ):
                    return {
                        "ok": True,
                        "reused": True,
                        "alert_id": target_aid,
                        "preset": _coerce_json_render_decimals(dict(row)),
                    }
        raise ValueError(f"Active valid staged preset not found for alert_id={target_aid}")

    sym = TvAlertV1._clean_symbol(raw)
    side_u = req_side_u or "BUY"
    vu = req_venue_u or "ALPACA"
    if not refresh_quote and cur_sess != "CLOSED":
        blocked_ids = _collect_blocked_reuse_ids()
        for cand_path in (staged_path, staged_path.parent / "staged_scan_presets.json"):
            for row in _read_reusable_candidates(cand_path):
                if (
                    _row_is_valid_reusable(
                        row,
                        require_session=cur_sess,
                        require_venue_profile=req_vp_norm,
                    )
                    and not (_preset_alert_id_family(row) & blocked_ids)
                    and str(row.get("symbol") or "").strip().upper() == sym
                    and str(row.get("side") or "").strip().upper() == side_u
                    and str(row.get("venue") or "").strip().upper() == vu
                ):
                    return {
                        "ok": True,
                        "reused": True,
                        "alert_id": str(row["alert_id"]).strip().lower(),
                        "preset": _coerce_json_render_decimals(dict(row)),
                    }
    return stage_symbol_from_live_quote(
        sym,
        side=cast(Literal["BUY", "SELL"], side_u),
        staged_path=staged_path,
        watchlist_path=watchlist_path,
        venue=vu,
        venue_profile=venue_profile,
        data_client=data_client,
        # The caller's clock, not the reading taken above: with none injected the quote's age
        # is measured when its response arrives.
        now_utc=now_utc,
    )


def ingest_alerts_file(
    alert_file: Path,
    *,
    staged_path: Path = DEFAULT_STAGED_PATH,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    venue: str = "IBKR",
    live_intake: bool = False,
) -> list[dict[str, Any]]:
    """Ingest one alert JSON object or list of alert objects from disk strictly & atomically."""
    _require_native_bridge_path(alert_file)
    raw_text = _read_regular_bytes_nofollow(alert_file).decode("utf-8")
    raw = _loads_strict_json(raw_text, preserve_decimal_floats=False, exact_governed_fields=True)
    items = raw if isinstance(raw, list) else [raw]
    return _stage_tv_alert_batch(
        items,
        staged_path=staged_path,
        watchlist_path=watchlist_path,
        venue=venue,
        live_intake=live_intake,
    )


def _first_hint_rank_score(entry: Mapping[str, Any]) -> float:
    """Rank First-Hint Unusual Volume candidates cleanly (pre-wall calibration aligned)."""
    for key in ("first_hint_score", "score"):
        raw = entry.get(key)
        if (
            isinstance(raw, (int, float))
            and not isinstance(raw, bool)
            and math.isfinite(float(raw))
        ):
            return float(raw)
    rvol = max(0.0, float(entry.get("rvol_normalized") or entry.get("rvol") or 0.0))
    vbr = max(0.0, float(entry.get("vol_buildup_ratio") or 1.0))
    move = abs(float(entry.get("session_move_pct") or 0.0))
    dvol_m = max(
        0.0, float(entry.get("cum_dollar_volume_m") or entry.get("dollar_volume_m") or 0.0)
    )
    trf = max(0.0, min(1.0, float(entry.get("darkpool_trf_ratio") or 0.0)))
    return (
        14.0 * math.log1p(rvol)
        + 3.0 * vbr
        + 5.0 * move
        + 4.0 * math.log1p(dvol_m / 10.0)
        + 10.0 * trf
    )


def _extract_first_hint_candidates(movers_doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract and rank First-Hint unusual-volume candidates from movers manifest."""
    explicit = movers_doc.get("first_hint_unusual_volume_movers")
    if isinstance(explicit, list) and explicit:
        raw_rows = [dict(r) for r in explicit if isinstance(r, Mapping)]
    else:
        entries = movers_doc.get("entries")
        raw_rows = []
        if isinstance(entries, list):
            for r in entries:
                if not isinstance(r, Mapping):
                    continue
                vbr = float(r.get("vol_buildup_ratio") or 0.0)
                rvol = float(r.get("rvol_normalized") or r.get("rvol") or 0.0)
                cat = str(r.get("potential_category") or "").strip().upper()
                if (
                    r.get("first_hint_uv_ignition") is True
                    or r.get("unusual_volume_buildup") is True
                    or cat == "FIRST_HINT_UV_IGNITION"
                    or (vbr >= 1.8 and rvol >= 1.5)
                ):
                    raw_rows.append(dict(r))

    best_by_sym: dict[str, tuple[float, dict[str, Any]]] = {}
    for row in raw_rows:
        raw_sym = str(row.get("symbol") or "").strip()
        if not raw_sym:
            continue
        sym = TvAlertV1._clean_symbol(raw_sym)
        rank_val = _first_hint_rank_score(row)
        prev = best_by_sym.get(sym)
        if prev is None or rank_val > prev[0]:
            best_by_sym[sym] = (rank_val, row)

    ordered = sorted(best_by_sym.values(), key=lambda pair: pair[0], reverse=True)
    return [row for _, row in ordered]


def stage_first_hint_top_candidates(
    *,
    top_n: int = 5,
    staged_path: Path = DEFAULT_PACK_STAGED_PATH,
    watchlist_path: Path = DEFAULT_MOVERS_PATH,
    venue: str = "IBKR",
    venue_profile: str | None = None,
    live_intake: bool = False,
    min_decisive_score: float = 70.0,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Stage top decisive First-Hint movers through strict TvAlertV1 validation & disarm."""
    from tier0_sota.live.scanner import evaluate_decisive_moment_and_quality

    if top_n < 1:
        raise ValueError(f"top_n must be >= 1, got {top_n}")
    vu = venue.strip().upper()
    if vu not in {"IBKR", "ALPACA"}:
        raise ValueError(f"TV preset venue must be IBKR or ALPACA, got {venue!r}")
    if not watchlist_path.is_file():
        raise ValueError(f"Missing watchlist/movers manifest: {watchlist_path}")

    movers_doc = _load_watchlist_manifest(watchlist_path) or {}
    candidates = _extract_first_hint_candidates(movers_doc)
    resolved_vp = (
        venue_profile.strip().upper() if venue_profile else _resolve_default_paper_venue_profile(vu)
    )
    fallback_dt = (now_utc or datetime.now(UTC)).astimezone(UTC)
    macro_doc = movers_doc.get("macro_regime")
    manifest_regime: int | None = None
    if isinstance(macro_doc, Mapping) and macro_doc.get("regime") in (-1, 0, 1):
        manifest_regime = int(macro_doc["regime"])
    raw_mtf_sync = movers_doc.get("market_indicator_mtf_sync")
    eff_mtf_sync: Mapping[str, Any] | None = (
        raw_mtf_sync
        if isinstance(raw_mtf_sync, Mapping)
        else (
            {"mtf_sync_state": "STRONG_LONG"}
            if manifest_regime == 1
            else ({"mtf_sync_state": "STRONG_SHORT"} if manifest_regime == -1 else None)
        )
    )

    staged: list[dict[str, Any]] = []
    disarmed_records: list[dict[str, Any]] = []
    valid_archetypes = frozenset(get_args(_Archetype))
    for row in candidates:
        sym = TvAlertV1._clean_symbol(row["symbol"])
        side_raw = str(row.get("side") or "BUY").strip().upper()
        side_u: Literal["BUY", "SELL"] = "SELL" if side_raw == "SELL" else "BUY"
        computed_dec = evaluate_decisive_moment_and_quality(row, mtf_sync=eff_mtf_sync, side=side_u)
        explicit_sc = row.get("decisive_confidence_score")
        dec_score = (
            float(explicit_sc)
            if isinstance(explicit_sc, (int, float)) and not isinstance(explicit_sc, bool)
            else float(computed_dec["decisive_confidence_score"])
        )
        dec_reasons = (
            [str(x) for x in row["disarm_reasons"]]
            if isinstance(row.get("disarm_reasons"), Sequence)
            and not isinstance(row.get("disarm_reasons"), (str, bytes))
            else list(computed_dec["disarm_reasons"])
        )
        dec_mode = str(row.get("decisive_setup_mode") or computed_dec["decisive_setup_mode"])
        conf_tier = str(row.get("confidence_tier") or computed_dec["confidence_tier"])
        qual_tier = str(row.get("symbol_quality_tier") or computed_dec["symbol_quality_tier"])
        cash_alloc_raw = row.get("recommended_cash_alloc_pct")
        cash_alloc_pct = (
            float(cash_alloc_raw)
            if isinstance(cash_alloc_raw, (int, float)) and not isinstance(cash_alloc_raw, bool)
            else float(computed_dec["recommended_cash_alloc_pct"])
        )
        spread_val = row.get("spread_bps")
        if (
            isinstance(spread_val, (int, float))
            and not isinstance(spread_val, bool)
            and float(spread_val) > 35.0
        ):
            tok = f"WIDE_SPREAD_NOISE({float(spread_val):.1f}bps)"
            if tok not in dec_reasons:
                dec_reasons.append(tok)
        if dec_score < min_decisive_score or dec_reasons or dec_mode == "DISARMED_FALSE_ALARM":
            reasons_out = dec_reasons or [
                f"DECISIVE_SCORE_BELOW_MIN({dec_score:.1f}<{min_decisive_score:g})"
            ]
            disarmed_records.append(
                {
                    "symbol": sym,
                    "decisive_confidence_score": round(dec_score, 2),
                    "reasons": reasons_out,
                }
            )
            continue
        if len(staged) >= top_n:
            continue
        raw_px = row.get("trigger_price") or row.get("last_price") or row.get("close")
        if raw_px is None or isinstance(raw_px, bool):
            raise ValueError(f"First-Hint candidate {sym} missing numeric trigger/last price")
        trig_px = float(raw_px)
        if not math.isfinite(trig_px) or trig_px <= 0.0:
            raise ValueError(f"First-Hint candidate {sym} has invalid price {raw_px!r}")

        ts_raw = row.get("bar_close_utc") or movers_doc.get("generated_at_utc")
        if isinstance(ts_raw, str) and ts_raw.strip():
            bar_dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00")).astimezone(UTC)
        else:
            bar_dt = fallback_dt
        bar_ms = (int(bar_dt.timestamp() * 1000) // 60_000) * 60_000
        session = _eng.classify_us_equity_session_et(bar_ms * 1_000_000)
        if session == "CLOSED":
            raise ValueError(
                f"Refused First-Hint staging for {sym} while XNYS 24/5 session is CLOSED"
            )
        if session == "OVERNIGHT":
            _check_bar_start(bar_ms, session)

        natr_raw = row.get("natr_pct")
        natr_f = (
            float(natr_raw)
            if isinstance(natr_raw, (int, float))
            and not isinstance(natr_raw, bool)
            and float(natr_raw) > 0.0
            else 0.015
        )
        natr_dec = max(Decimal("0.001"), min(Decimal("0.50"), Decimal(str(round(natr_f, 6)))))
        sched_name, profiles = _eng.select_pooled_trailing_schedule(natr_dec)
        prof = _eng.get_session_protection_profile(session, profiles)
        route_side: _risk.Side = "LONG" if side_u == "BUY" else "SHORT"
        trig_dec = Decimal(str(round(trig_px, 4)))
        stop_dec = compute_session_initial_stop(
            trig_dec,
            route_side,
            venue=vu,
            session=session,
            max_loss_pct=prof.initial_max_loss_pct,
        )

        arch_cand = str(row.get("setup_archetype") or "").strip().upper()
        arch = arch_cand if arch_cand in valid_archetypes else "EARLY_EP_MOMENTUM_BURST"
        cal_cat = (
            str(
                row.get("calibrated_category")
                or row.get("potential_category")
                or "FIRST_HINT_UV_IGNITION"
            )
            .strip()
            .upper()[:64]
        )
        data_source: _IntakeSource = "alpaca_boats" if session == "OVERNIGHT" else "alpaca_sip"

        payload: dict[str, Any] = {
            "schema_version": "tier0.tv-alert.v1",
            "symbol": sym,
            "ts_utc_ms": bar_ms,
            "bar_confirmed": True,
            "side": side_u,
            "qty": 1,
            "venue": vu,
            "venue_profile": resolved_vp,
            "session": session,
            "order_type": prof.order_mode,
            "trigger_price": round(trig_px, 4),
            "stop_price": float(stop_dec),
            "limit_collar_bps": float(prof.limit_collar_pct * 10_000),
            "trailing_schedule": sched_name,
            "natr_pct": float(natr_dec),
            "auto_reverse": True,
            "auto_reentry": True,
            "reentry_cooldown_secs": 60,
            "strategy_id": "SignalExecutionStrategy",
            "semi_auto_confirmed": False,
            "setup_archetype": arch,
            "calibrated_category": cal_cat,
            "unusual_volume_buildup": True,
            "script_kind": "indicator",
            "data_source": data_source,
        }
        rvol_raw = (
            row.get("rvol_normalized")
            if row.get("rvol_normalized") is not None
            else row.get("rvol")
        )
        if (
            isinstance(rvol_raw, (int, float))
            and not isinstance(rvol_raw, bool)
            and float(rvol_raw) >= 0.0
        ):
            payload["rvol"] = round(float(rvol_raw), 3)
        vbr_raw = row.get("vol_buildup_ratio")
        if (
            isinstance(vbr_raw, (int, float))
            and not isinstance(vbr_raw, bool)
            and float(vbr_raw) >= 0.0
        ):
            payload["vol_buildup_ratio"] = round(float(vbr_raw), 3)
        hvr_raw = row.get("hidden_volume_ratio")
        if (
            isinstance(hvr_raw, (int, float))
            and not isinstance(hvr_raw, bool)
            and float(hvr_raw) >= 0.0
        ):
            payload["hidden_volume_ratio"] = round(float(hvr_raw), 3)
        trf_raw = row.get("darkpool_trf_ratio")
        if (
            isinstance(trf_raw, (int, float))
            and not isinstance(trf_raw, bool)
            and 0.0 <= float(trf_raw) <= 1.0
        ):
            payload["darkpool_trf_ratio"] = round(float(trf_raw), 4)
        if manifest_regime is not None:
            payload["macro_regime"] = manifest_regime
        if row.get("pair_symbol"):
            payload["pair_symbol"] = str(row["pair_symbol"]).strip().upper()
        payload["momentum_trigger_reason"] = {
            "decisive_confidence_score": round(dec_score, 2),
            "confidence_tier": conf_tier,
            "decisive_setup_mode": dec_mode,
            "symbol_quality_tier": qual_tier,
            "recommended_cash_alloc_pct": round(cash_alloc_pct, 2),
            "disarm_reasons": dec_reasons,
        }

        staged.append(
            stage_tv_alert_preset(
                payload,
                staged_path=staged_path,
                watchlist_path=watchlist_path,
                venue=vu,
                live_intake=live_intake,
                expected_source=data_source,
            )
        )

    return {
        "ok": True,
        "staged_count": len(staged),
        "disarmed_false_alarms_count": len(disarmed_records),
        "disarm_reasons": disarmed_records,
        "decisive_min_score": float(min_decisive_score),
        "top_n": top_n,
        "venue": vu,
        "semi_auto_confirmed": False,
        "paper_only": True,
        "presets": staged,
    }


DECISION11_INTAKE_SCHEMA_VERSION = "tier0.tv-decision11-intake.v1"
DECISION11_INTAKE_DB_FILENAME = "tv_decision11_intake.duckdb"
DECISION11_OUTCOME_ACCEPTED = "ACCEPTED_FIRST_RECEIPT"
DECISION11_OUTCOME_DUPLICATE = "DUPLICATE_IDEMPOTENT_RETRY"
DECISION11_OUTCOME_ID_CONFLICT = "REJECTED_ID_CONFLICT"
DECISION11_OUTCOME_CALIBRATION_ABSTAIN = "REJECTED_CALIBRATION_ABSTAIN"
DECISION11_OUTCOME_UNANIMITY_NOT_SATISFIED = "REJECTED_UNANIMITY_NOT_SATISFIED"
DECISION11_OUTCOME_UNENTITLED_ENTRY = "REJECTED_UNENTITLED_ENTRY_SOURCE"
DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE = "REJECTED_GOVERNING_ROW_INELIGIBLE"
DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED = "REJECTED_RECEIPT_FRESHNESS_FAILED"
DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED = "REJECTED_ENTRY_TRIGGER_NOT_SATISFIED"
DECISION11_OUTCOME_UNRECOGNIZED_ENTRY_TYPE = "REJECTED_UNRECOGNIZED_ENTRY_TYPE"
DECISION11_OUTCOME_INVALID_ENVELOPE = "REJECTED_INVALID_ENVELOPE"

DECISION11_MEGA_TREND_ENTRY_ALERT_TYPES: frozenset[str] = frozenset(
    {
        "MEGA_TREND_MTF_UNANIMOUS",
    }
)
DECISION11_NON_MEGA_ENTRY_ALERT_TYPES: frozenset[str] = frozenset(
    {
        "EARLY_EXTREME_VOL_BREAKPOINT",
        "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE",
        "APPROACHING_REVERSAL_EARLY_WARN",
    }
)
DECISION11_RECOGNIZED_ENTRY_ALERT_TYPES: frozenset[str] = (
    DECISION11_MEGA_TREND_ENTRY_ALERT_TYPES | DECISION11_NON_MEGA_ENTRY_ALERT_TYPES
)

_Decision11SourceKind = Literal["LICENSED_LOCAL", "ORIGINAL_SYNTHETIC"]
_Decision11TransferMode = Literal["MANUAL", "UNATTENDED"]
_Decision11EventDisposition = Literal["ENTRY", "DIAGNOSTIC"]
_Decision11Side = Literal["BUY", "SELL"]
_Decision11Timeframe = Literal["1m", "5m", "15m", "1h", "1D"]
_Decision11PaperRoute = Literal["ALPACA_PAPER_1000", "ALPACA_PAPER_200", "IBKR_PAPER_4002"]

_DECISION11_SIDE_TO_CALIBRATION_SIDE: dict[str, str] = {"BUY": "LONG", "SELL": "SHORT"}
_DECISION11_SIDE_TO_DIRECTION: dict[str, int] = {"BUY": 1, "SELL": -1}
_DECISION11_USE_RIGHTS_REF_KEYS: tuple[str, str] = ("entitlement_ref", "use_rights_ref")
_DECISION11_ALL_PRIMARY_EQUITY_SOURCES: frozenset[str] = frozenset().union(
    *_rc._PRIMARY_EQUITY_SOURCES_BY_FEED.values()
)

_DECISION11_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.-]{0,15}$")
_DECISION11_PROHIBITED_ORIGIN_RE = re.compile(
    r"(?:tradingview|tv_|tv:|scrape|scraped|scraping|browser_dom|chrome_dom|"
    r"playwright|selenium|yfinance|yahoo|(?<![a-z0-9])cdp(?![a-z0-9]))",
    re.IGNORECASE,
)
_DECISION11_SCRAPE_ORIGIN_RE = re.compile(
    r"(?:scrape|scraped|scraping|browser_dom|chrome_dom|"
    r"playwright|selenium|yfinance|yahoo|(?<![a-z0-9])cdp(?![a-z0-9]))",
    re.IGNORECASE,
)
_DECISION11_SYNTHETIC_ORIGIN_RE = re.compile(
    r"(?:original_synthetic|(?<![a-z0-9])(?:synthetic|fixture|mock|simulated|"
    r"fictional|dummy|stub|fake)(?![a-z0-9]))",
    re.IGNORECASE,
)
_DECISION11_UNATTRIBUTABLE_USE_RIGHTS_REFS: frozenset[str] = frozenset(
    {
        "",
        "none",
        "null",
        "unknown",
        "unverified",
        "self_asserted",
        "n/a",
        "na",
    }
)
_DECISION11_WIRE_FORBIDDEN_ANNOTATIONS: frozenset[str] = frozenset(
    {
        "annotation",
        "annotations",
        "event_id",
        "published_at_utc",
        "published_at_et",
        "companion_published_at_utc",
        "publication",
    }
)

_DUCKDB_INTAKE_RECEIPTS_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS tv_intake_receipts ("
    "event_id VARCHAR PRIMARY KEY, "
    "payload_sha256 VARCHAR NOT NULL, "
    "event_disposition VARCHAR NOT NULL, "
    "source_kind VARCHAR NOT NULL, "
    "transfer_mode VARCHAR NOT NULL, "
    "scan_id VARCHAR NOT NULL, "
    "symbol VARCHAR NOT NULL, "
    "side VARCHAR NOT NULL, "
    "alert_type VARCHAR NOT NULL, "
    "bar_timeframe VARCHAR NOT NULL, "
    "bar_close_utc_ms BIGINT NOT NULL, "
    "paper_route VARCHAR NOT NULL, "
    "lane_profile VARCHAR NOT NULL, "
    "calibration_status_by_side VARCHAR NOT NULL, "
    "actionable_preset_emitted BOOLEAN NOT NULL, "
    "received_at_utc VARCHAR NOT NULL)"
)
_DUCKDB_INTAKE_ATTEMPTS_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS tv_intake_attempts ("
    "attempt_seq BIGINT PRIMARY KEY, "
    "event_id VARCHAR, "
    "payload_sha256 VARCHAR NOT NULL, "
    "outcome VARCHAR NOT NULL, "
    "is_duplicate BOOLEAN NOT NULL, "
    "actionable_preset_emitted BOOLEAN NOT NULL, "
    "reason VARCHAR, "
    "attempted_at_utc VARCHAR NOT NULL)"
)
_DUCKDB_INTAKE_RECEIPT_INSERT_SQL = (
    "INSERT INTO tv_intake_receipts ("
    "event_id, payload_sha256, event_disposition, source_kind, transfer_mode, "
    "scan_id, symbol, side, alert_type, bar_timeframe, bar_close_utc_ms, "
    "paper_route, lane_profile, calibration_status_by_side, "
    "actionable_preset_emitted, received_at_utc"
    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_DUCKDB_INTAKE_ATTEMPT_INSERT_SQL = (
    "INSERT INTO tv_intake_attempts ("
    "attempt_seq, event_id, payload_sha256, outcome, is_duplicate, "
    "actionable_preset_emitted, reason, attempted_at_utc"
    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
)


def _contains_prohibited_origin_mark(value: Any) -> bool:
    """Return True if any nested text carries TradingView/scrape/browser-DOM origin marks."""
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if _DECISION11_PROHIBITED_ORIGIN_RE.search(cur):
                return True
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if isinstance(k, str) and _DECISION11_PROHIBITED_ORIGIN_RE.search(k):
                    return True
                stack.append(v)
        elif isinstance(cur, (list, tuple, set, frozenset)):
            stack.extend(cur)
    return False


def _contains_scrape_origin_mark(value: Any) -> bool:
    """Return True if any nested text carries scrape/browser-DOM/unofficial-feed origin marks."""
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if _DECISION11_SCRAPE_ORIGIN_RE.search(cur):
                return True
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if isinstance(k, str) and _DECISION11_SCRAPE_ORIGIN_RE.search(k):
                    return True
                stack.append(v)
        elif isinstance(cur, (list, tuple, set, frozenset)):
            stack.extend(cur)
    return False


def _contains_synthetic_origin_mark(value: Any) -> bool:
    """Return True if any nested text or key carries synthetic/fixture/mock/simulated origin."""
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            if _DECISION11_SYNTHETIC_ORIGIN_RE.search(cur):
                return True
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if (
                    isinstance(k, str)
                    and _DECISION11_SYNTHETIC_ORIGIN_RE.search(k)
                    and v is not None
                ):
                    return True
                stack.append(v)
        elif isinstance(cur, (list, tuple, set, frozenset)):
            stack.extend(cur)
    return False


def _contains_forbidden_wire_annotation(value: Any) -> bool:
    """Return True if a governed publisher wire carries forbidden governance annotation keys."""
    stack: list[Any] = [value]
    while stack:
        cur = stack.pop()
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if isinstance(k, str) and k in _DECISION11_WIRE_FORBIDDEN_ANNOTATIONS:
                    return True
                stack.append(v)
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return False


def _validate_use_rights_ref(
    value: str | None,
    *,
    field_name: str,
    allow_synthetic: bool = False,
) -> str | None:
    """Validate an explicit entitlement/use-rights reference fail-closed."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")
    cleaned = value.strip()
    if not cleaned or cleaned != value:
        raise ValueError(f"{field_name} must be non-blank without surrounding whitespace")
    if _rc._EVIDENCE_ID_RE.fullmatch(cleaned) is None:
        raise ValueError(f"{field_name} has invalid reference syntax: {value!r}")
    norm = re.sub(r"[\s\-]+", "_", cleaned.lower())
    if norm in _DECISION11_UNATTRIBUTABLE_USE_RIGHTS_REFS:
        raise ValueError(f"{field_name} must name an attributable use-rights reference: {value!r}")
    if _contains_prohibited_origin_mark(cleaned):
        raise ValueError(f"Prohibited origin mark in {field_name}: {value!r}")
    if not allow_synthetic and _contains_synthetic_origin_mark(cleaned):
        raise ValueError(f"Synthetic origin mark in {field_name}: {value!r}")
    return cleaned


def _normalize_finality_source(raw: Any) -> str:
    """Normalize a bar producer finality_source token identically to ranking_contract."""
    if not isinstance(raw, str):
        return ""
    return re.sub(r"[\s\-]+", "_", raw.strip().lower())


def _extract_slot_finality_source(slot: Mapping[str, Any]) -> str:
    receipt = slot.get("producer_finality")
    if not isinstance(receipt, Mapping):
        return ""
    return _normalize_finality_source(receipt.get("finality_source", receipt.get("source_kind")))


def _extract_slot_source_ref(slot: Mapping[str, Any]) -> str | None:
    receipt = slot.get("producer_finality")
    raw = slot.get("source_ref")
    if raw is None and isinstance(receipt, Mapping):
        raw = receipt.get("source_ref")
    return _rc._nonblank_text(raw)


def _match_entitled_primary_source(
    text: str,
    entitled_primary_sources: frozenset[str],
) -> str | None:
    """Match a bar source token or source_ref to one declared entitled primary equity source."""
    norm = text.strip().lower()
    if not norm:
        return None
    for src in sorted(entitled_primary_sources, key=len, reverse=True):
        if norm == src or norm.startswith((f"{src}:", f"{src}_", f"{src}/", f"{src}-", f"{src}.")):
            return src
    return None


def _canonical_json_default(value: Any) -> Any:
    """Serialize bounded governed Decimals canonically without collapsing off-grid precision."""
    if isinstance(value, Decimal):
        _preflight_bounded_decimal(value, label="canonical Decimal", allow_zero=True)
        flt = float(value)
        if math.isfinite(flt) and Decimal(str(flt)) == value:
            return flt
        return {"__exact_decimal__": _format_decimal_hash_token(value)}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _normalize_canonical_decimals(value: Any) -> Any:
    """Normalize trailing zeros on Decimals before fallback hashing without Context overflow."""
    if isinstance(value, Decimal):
        if value.is_finite():
            return f"Decimal({_format_decimal_hash_token(value)})"
        return value
    if isinstance(value, list):
        return [_normalize_canonical_decimals(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_normalize_canonical_decimals(v) for v in value)
    if isinstance(value, Mapping):
        return {k: _normalize_canonical_decimals(v) for k, v in value.items()}
    return value


def _canonical_json_sha256(obj: Any) -> str:
    """Deterministic SHA-256 over canonical JSON (trailing-zero normalized fallback if non-JSON)."""
    try:
        serialized = json.dumps(
            obj,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=_canonical_json_default,
        )
    except (TypeError, ValueError):
        serialized = repr(_normalize_canonical_decimals(obj))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _authorized_lane_profiles_for_route(paper_route: str) -> frozenset[str]:
    """Return authorized paper-only lane profiles for a paper_route from paper_farm SSOT."""
    from tier0_sota.live.paper_farm import ALPACA_LANE_PROFILES, IBKR_PAPER_ACCOUNT

    if paper_route in {"ALPACA_PAPER_1000", "ALPACA_PAPER_200"}:
        return frozenset(ALPACA_LANE_PROFILES.keys())
    if paper_route == "IBKR_PAPER_4002":
        return frozenset({IBKR_PAPER_ACCOUNT})
    return frozenset()


def _validate_governed_publisher_wire(
    wire_raw: Mapping[str, Any],
    *,
    symbol: str,
    side: str,
    bar_close_utc_ms: int,
    alert_type: str,
    paper_route: str,
) -> TvAlertV1:
    """Validate an optional nested publisher TvAlertV1 wire and bind it to the intake event."""
    if not isinstance(wire_raw, Mapping):
        raise ValueError("payload must be a mapping matching governed TvAlertV1 wire")
    if _contains_forbidden_wire_annotation(wire_raw):
        raise ValueError("Governed wire payload must not contain forbidden governance annotations")
    if _contains_scrape_origin_mark(wire_raw):
        raise ValueError("Prohibited scrape/DOM origin mark in payload wire")
    if wire_raw.get("symbol") != symbol:
        raise ValueError(
            f"payload.symbol {wire_raw.get('symbol')!r} differs from canonical symbol {symbol!r}"
        )
    wire = TvAlertV1.model_validate(dict(wire_raw))
    if (wire.side, wire.symbol, wire.ts_utc_ms, wire.calibrated_category) != (
        side,
        symbol,
        bar_close_utc_ms,
        alert_type,
    ):
        raise ValueError(
            "Nested publisher wire identity (side, symbol, ts_utc_ms, calibrated_category) "
            "mismatches envelope identity"
        )
    if wire.semi_auto_confirmed not in (None, False):
        raise ValueError("Nested publisher wire must keep semi_auto_confirmed=False")
    if wire.venue_profile is not None and wire.venue_profile != paper_route:
        raise ValueError(
            f"Nested publisher wire venue_profile {wire.venue_profile!r} "
            f"disagrees with paper_route {paper_route!r}"
        )
    expected_venue = "IBKR" if paper_route == "IBKR_PAPER_4002" else "ALPACA"
    if wire.venue is not None and wire.venue != expected_venue:
        raise ValueError(
            f"Nested publisher wire venue {wire.venue!r} disagrees with "
            f"paper_route {paper_route!r} ({expected_venue!r})"
        )
    if wire.session != "RTH" and (wire.order_type != "STOP_LIMIT" or wire.limit_collar_bps <= 0):
        raise ValueError("Off-hours publisher wire requires STOP_LIMIT with positive collar")
    route_side: _risk.Side = "LONG" if wire.side == "BUY" else "SHORT"
    q_stop = _risk.quantize_rule_612(wire.stop_price, side=route_side, is_stop=True)
    if wire.stop_price != q_stop:
        raise ValueError(
            f"Off-grid stop_price {wire.stop_price} in Decision-11 wire violates Rule-612 "
            f"(expected {q_stop})"
        )
    if wire.side == "BUY" and (
        wire.stop_price >= wire.trigger_price or q_stop >= wire.trigger_price
    ):
        raise ValueError(
            f"BUY stop {wire.stop_price} (quantized {q_stop}) in Decision-11 wire "
            f"must be < trigger {wire.trigger_price}"
        )
    if wire.side == "SELL" and min(wire.stop_price, q_stop) <= wire.trigger_price:
        raise ValueError(
            f"SELL stop {wire.stop_price} (quantized {q_stop}) in Decision-11 wire "
            f"must be > trigger {wire.trigger_price}"
        )
    for lbl, val in (
        ("trigger_price", wire.trigger_price),
        ("stop_price", wire.stop_price),
        ("natr_pct", wire.natr_pct),
        ("limit_collar_bps", wire.limit_collar_bps),
    ):
        flt = float(val)
        if not math.isfinite(flt) or Decimal(str(flt)) != val:
            raise ValueError(f"Decision-11 wire {lbl} {val} loses precision on float serialization")
        if lbl != "limit_collar_bps" and flt <= 0.0:
            raise ValueError(f"Decision-11 wire {lbl} must be > 0, got {val}")
    validate_session_preset_contract(
        session=wire.session,
        side=wire.side,
        venue=expected_venue,
        qty=wire.qty,
        natr_pct=wire.natr_pct,
        order_type=wire.order_type,
        limit_collar_bps=wire.limit_collar_bps,
        trailing_schedule=wire.trailing_schedule,
        wire_fields=wire_raw,
        ref_price=wire.trigger_price,
        semi_auto_confirmed=wire.semi_auto_confirmed,
        live_execution_enabled=wire_raw.get("live_execution_enabled"),
        paper_only=wire_raw.get("paper_only"),
        validate_local_stop_price=True,
    )
    eff_entry_collar = (
        wire.limit_collar_bps / Decimal("10000")
        if wire.session != "RTH"
        else (_RTH_ENTRY_COLLAR_PCT if expected_venue == "ALPACA" else Decimal("0"))
    )
    eff_entry_lim = _eng.compute_collared_entry_limit_price(
        wire.trigger_price, route_side, eff_entry_collar
    )
    validate_rth_oto_stop_feasibility(
        venue=expected_venue,
        session=wire.session,
        route_side=route_side,
        ref_price=wire.trigger_price,
        entry_limit_price=eff_entry_lim,
        stop_price=q_stop,
    )
    return wire


class Decision11AcquisitionEvidence(BaseModel):
    """Strict fail-closed acquisition provenance for Decision-11 local bridge intake."""

    model_config = ConfigDict(strict=True, extra="forbid")

    market_data_feed: str
    feed_sources: list[str]
    entitled_source_present: bool = False
    entitlement_ref: str | None = None
    use_rights_ref: str | None = None
    synthetic_generator_id: str | None = None
    synthetic_seed: int | None = None
    universe_scanned: int | None = None

    @field_validator("market_data_feed")
    @classmethod
    def _nonblank_feed(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("acquisition_evidence.market_data_feed must be non-blank")
        if _contains_prohibited_origin_mark(cleaned):
            raise ValueError(f"Prohibited origin mark in market_data_feed: {value!r}")
        return cleaned

    @field_validator("feed_sources")
    @classmethod
    def _nonempty_sources(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("acquisition_evidence.feed_sources must be non-empty")
        cleaned: list[str] = []
        for item in value:
            tok = item.strip()
            if not tok:
                raise ValueError("acquisition_evidence.feed_sources must not contain blanks")
            if _contains_prohibited_origin_mark(tok):
                raise ValueError(f"Prohibited origin mark in feed_sources: {item!r}")
            cleaned.append(tok)
        return cleaned

    @field_validator("entitlement_ref")
    @classmethod
    def _clean_entitlement_ref(cls, value: str | None) -> str | None:
        return _validate_use_rights_ref(
            value,
            field_name="acquisition_evidence.entitlement_ref",
            allow_synthetic=False,
        )

    @field_validator("use_rights_ref")
    @classmethod
    def _clean_use_rights_ref(cls, value: str | None) -> str | None:
        return _validate_use_rights_ref(
            value,
            field_name="acquisition_evidence.use_rights_ref",
            allow_synthetic=False,
        )

    @field_validator("synthetic_generator_id")
    @classmethod
    def _clean_generator_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("acquisition_evidence.synthetic_generator_id must be non-blank")
        if _contains_prohibited_origin_mark(cleaned):
            raise ValueError(f"Prohibited origin mark in synthetic_generator_id: {value!r}")
        return cleaned

    @field_validator("universe_scanned")
    @classmethod
    def _nonneg_universe(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError("acquisition_evidence.universe_scanned must be >= 0")
        return value


class Decision11IntakeEnvelope(BaseModel):
    """Strict Pydantic v2 permitted-source envelope for Decision-11 local bridge intake."""

    model_config = ConfigDict(strict=True, extra="forbid")

    schema_version: Literal["tier0.tv-decision11-intake.v1"] = DECISION11_INTAKE_SCHEMA_VERSION
    source_kind: _Decision11SourceKind
    transfer_mode: _Decision11TransferMode
    acquisition_evidence: Decision11AcquisitionEvidence
    generated_at_utc: str
    scan_code_digest: str
    scan_id: str
    symbol: str
    id: str | None = None
    side: _Decision11Side
    event_disposition: _Decision11EventDisposition
    alert_type: str
    bar_timeframe: _Decision11Timeframe
    bar_close_utc_ms: StrictInt = Field(ge=0)
    bar_slot: dict[str, Any]
    one_minute_bar_slot: dict[str, Any] | None = None
    mtf_bar_slots: dict[str, dict[str, Any]] | None = None
    scan_clock_evidence: dict[str, Any] | None = None
    trigger_evidence: dict[str, Any] | None = None
    payload: dict[str, Any] | None = None
    event_id: str
    paper_route: _Decision11PaperRoute
    lane_profile: str
    paper_only: Literal[True]
    live_execution_enabled: Literal[False]

    @field_validator("paper_only", "live_execution_enabled", mode="before")
    @classmethod
    def _require_literal_bool_flag(cls, value: Any) -> Any:
        if type(value) is not bool:
            raise ValueError(f"Boolean safety flag must be literal bool, got {value!r}")
        return value

    @field_validator("generated_at_utc")
    @classmethod
    def _validate_generated_at(cls, value: str) -> str:
        if _rc._parse_utc_instant(value) is None:
            raise ValueError(f"generated_at_utc must be strict UTC ISO-8601, got {value!r}")
        return value

    @field_validator("scan_code_digest")
    @classmethod
    def _validate_scan_digest(cls, value: str) -> str:
        if not _is_valid_sha256_hex(value):
            raise ValueError("scan_code_digest must be a 64-char lowercase SHA-256 hex digest")
        return value

    @field_validator("alert_type")
    @classmethod
    def _validate_alert_type(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned != value or len(cleaned) > 128 or "|" in cleaned:
            raise ValueError(f"Invalid alert_type: {value!r}")
        if _contains_prohibited_origin_mark(cleaned):
            raise ValueError(f"Prohibited origin mark in alert_type: {value!r}")
        return cleaned

    @field_validator("event_id")
    @classmethod
    def _validate_event_id_hex(cls, value: str) -> str:
        if not _is_valid_sha256_hex(value):
            raise ValueError("event_id must be a 64-char lowercase SHA-256 hex digest")
        return value

    @field_validator("lane_profile")
    @classmethod
    def _validate_lane_profile_nonblank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or cleaned != value:
            raise ValueError(f"Invalid lane_profile: {value!r}")
        return cleaned

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> Decision11IntakeEnvelope:
        # 1. Scan identity binding via ranking_contract.build_scan_id
        expected_scan_id = _rc.build_scan_id(self.generated_at_utc, self.scan_code_digest)
        if self.scan_id != expected_scan_id:
            raise ValueError(
                f"scan_id {self.scan_id!r} does not match expected {expected_scan_id!r}"
            )

        # 2. Canonical symbol identity via ranking_contract.resolve_canonical_symbol_identity
        sym_row: dict[str, Any] = {"symbol": self.symbol}
        if self.id is not None:
            sym_row["id"] = self.id
        sym_res = _rc.resolve_canonical_symbol_identity(sym_row)
        canonical_symbol = sym_res.canonical_symbol
        if canonical_symbol is None or not _DECISION11_SYMBOL_RE.fullmatch(canonical_symbol):
            raise ValueError(
                f"Malformed canonical symbol identity: {sym_res.malformed_reason or self.symbol!r}"
            )
        self.symbol = canonical_symbol

        # 3. Acquisition entitlement & source_kind verification (P1 #1)
        acq = self.acquisition_evidence
        if self.source_kind == "LICENSED_LOCAL":
            if acq.entitled_source_present is not True:
                raise ValueError(
                    "LICENSED_LOCAL intake requires "
                    "acquisition_evidence.entitled_source_present=True"
                )
            if acq.synthetic_generator_id is not None or acq.synthetic_seed is not None:
                raise ValueError(
                    "LICENSED_LOCAL intake must not declare synthetic_generator_id or "
                    "synthetic_seed provenance"
                )
            if _contains_synthetic_origin_mark(acq.market_data_feed) or any(
                _contains_synthetic_origin_mark(src) for src in acq.feed_sources
            ):
                raise ValueError("LICENSED_LOCAL acquisition_evidence contains synthetic origin")
            rc_acq = _rc._acquisition_evidence(
                {
                    "market_data_feed": acq.market_data_feed,
                    "feed_sources": acq.feed_sources,
                    "universe_scanned": acq.universe_scanned,
                    "generated_at_utc": self.generated_at_utc,
                    "scan_code_digest": self.scan_code_digest,
                }
            )
            if rc_acq["entitled_source_present"] is not True:
                raise ValueError(
                    "LICENSED_LOCAL acquisition_evidence failed ranking_contract entitlement "
                    f"(feed={acq.market_data_feed!r}, sources={acq.feed_sources!r})"
                )
        else:
            if acq.entitled_source_present is not False:
                raise ValueError(
                    "ORIGINAL_SYNTHETIC intake must not assert entitled_source_present=True"
                )
            if acq.market_data_feed.lower() != "original_synthetic":
                raise ValueError(
                    "ORIGINAL_SYNTHETIC intake requires market_data_feed='original_synthetic', "
                    f"got {acq.market_data_feed!r}"
                )
            if not all(src.lower().startswith("original_synthetic") for src in acq.feed_sources):
                raise ValueError(
                    "ORIGINAL_SYNTHETIC feed_sources must start with 'original_synthetic'"
                )
            if not acq.synthetic_generator_id:
                raise ValueError(
                    "ORIGINAL_SYNTHETIC intake requires explicit non-blank synthetic_generator_id"
                )

        # 4. Authorized paper-only route & lane_profile pairing
        if self.paper_route not in _PAPER_VENUE_PROFILES:
            raise ValueError(f"Unauthorized paper_route: {self.paper_route!r}")
        authorized_lanes = _authorized_lane_profiles_for_route(self.paper_route)
        if self.lane_profile not in authorized_lanes:
            raise ValueError(
                f"Unauthorized or mismatched lane_profile {self.lane_profile!r} "
                f"for paper_route {self.paper_route!r}"
            )

        # 5. Exact six-part event_id verification via ranking_contract.compute_tv_alert_event_id
        #    using canonical BUY/SELL side matching publisher.py:2283 byte-for-byte (P1 #4).
        expected_event_id = _rc.compute_tv_alert_event_id(
            alert_type=self.alert_type,
            symbol=canonical_symbol,
            side=self.side,
            bar_timeframe=self.bar_timeframe,
            bar_close_utc_ms=self.bar_close_utc_ms,
            event_disposition=self.event_disposition,
        )
        if self.event_id != expected_event_id:
            raise ValueError(
                f"event_id {self.event_id!r} mismatches computed six-part digest "
                f"{expected_event_id!r}"
            )

        # 6. Bar slot, clock evidence, and trigger evidence prohibited origin marks check
        if _contains_prohibited_origin_mark(self.bar_slot):
            raise ValueError("Prohibited TradingView or scrape origin mark in bar_slot")
        if self.one_minute_bar_slot is not None and _contains_prohibited_origin_mark(
            self.one_minute_bar_slot
        ):
            raise ValueError("Prohibited TradingView or scrape origin mark in one_minute_bar_slot")
        if self.mtf_bar_slots is not None and _contains_prohibited_origin_mark(self.mtf_bar_slots):
            raise ValueError("Prohibited TradingView or scrape origin mark in mtf_bar_slots")
        if self.scan_clock_evidence is not None and _contains_prohibited_origin_mark(
            self.scan_clock_evidence
        ):
            raise ValueError("Prohibited origin mark in scan_clock_evidence")
        if self.trigger_evidence is not None and _contains_prohibited_origin_mark(
            self.trigger_evidence
        ):
            raise ValueError("Prohibited origin mark in trigger_evidence")

        # 7. Reject synthetic/fixture/mock/simulated bar provenance under LICENSED_LOCAL (P1 #1)
        if self.source_kind == "LICENSED_LOCAL":
            if _contains_synthetic_origin_mark(self.bar_slot):
                raise ValueError(
                    "LICENSED_LOCAL bar_slot must not carry synthetic/fixture/mock/simulated origin"
                )
            if self.one_minute_bar_slot is not None and _contains_synthetic_origin_mark(
                self.one_minute_bar_slot
            ):
                raise ValueError(
                    "LICENSED_LOCAL one_minute_bar_slot must not carry "
                    "synthetic/fixture/mock/simulated origin"
                )
            if self.mtf_bar_slots is not None and _contains_synthetic_origin_mark(
                self.mtf_bar_slots
            ):
                raise ValueError(
                    "LICENSED_LOCAL mtf_bar_slots must not carry "
                    "synthetic/fixture/mock/simulated origin"
                )
            if self.trigger_evidence is not None and _contains_synthetic_origin_mark(
                self.trigger_evidence
            ):
                raise ValueError(
                    "LICENSED_LOCAL trigger_evidence must not carry "
                    "synthetic/fixture/mock/simulated origin"
                )

        # 8. Optional governed publisher TvAlertV1 wire cross-check (P1 #4)
        if self.payload is not None:
            _validate_governed_publisher_wire(
                self.payload,
                symbol=canonical_symbol,
                side=self.side,
                bar_close_utc_ms=int(self.bar_close_utc_ms),
                alert_type=self.alert_type,
                paper_route=self.paper_route,
            )

        return self


def _assert_bar_slot_consistency(
    *,
    tf: str,
    symbol: str,
    scan_id: str,
    target_raw: Mapping[str, Any],
    target_eval: Mapping[str, Any],
    mtf_raw: Mapping[str, Any],
    mtf_eval: Mapping[str, Any],
) -> None:
    """Assert single attributable vote, close, and source provenance across duplicate bar copies."""
    is_daily = tf == _rc.DAILY_TIMEFRAME_SLOT
    close_key = "prior_close_utc" if is_daily else "bar_close_utc"
    if is_daily:
        mtf_closed = (
            mtf_eval.get("prior_bar_state") == _rc.BAR_STATE_CLOSED
            and mtf_eval.get("reason") is None
            and mtf_eval.get("vote") is not None
            and mtf_eval.get("source_ref") is not None
        )
    else:
        mtf_closed = (
            mtf_eval.get("bar_state") == _rc.BAR_STATE_CLOSED
            and mtf_eval.get("bar_complete") is True
            and mtf_eval.get("finality_attested") is True
            and mtf_eval.get("reason") is None
            and mtf_eval.get("vote") is not None
            and mtf_eval.get("source_ref") is not None
        )
    if not mtf_closed:
        raise ValueError(
            f"mtf_bar_slots[{tf!r}] failed closed consistency with target bar_slot "
            f"(reason={mtf_eval.get('reason')!r})"
        )

    target_close = _rc._parse_utc_instant(target_eval.get(close_key))
    mtf_close = _rc._parse_utc_instant(mtf_eval.get(close_key))
    if target_close is None or mtf_close is None or mtf_close != target_close:
        raise ValueError(
            f"mtf_bar_slots[{tf!r}] close {mtf_eval.get(close_key)!r} "
            f"disagrees with target bar_slot close {target_eval.get(close_key)!r}"
        )

    target_vote = target_eval.get("vote")
    mtf_vote = mtf_eval.get("vote")
    if target_vote is None or mtf_vote != target_vote:
        raise ValueError(
            f"mtf_bar_slots[{tf!r}] vote {mtf_vote!r} disagrees with target bar_slot "
            f"vote {target_vote!r}"
        )

    target_ref = target_eval.get("source_ref")
    mtf_ref = mtf_eval.get("source_ref")
    if not isinstance(target_ref, str) or mtf_ref != target_ref:
        raise ValueError(
            f"mtf_bar_slots[{tf!r}] source_ref {mtf_ref!r} disagrees with target bar_slot "
            f"source_ref {target_ref!r}"
        )

    target_fin = target_raw.get("producer_finality")
    mtf_fin = mtf_raw.get("producer_finality")
    if not isinstance(target_fin, Mapping) or not isinstance(mtf_fin, Mapping):
        raise ValueError(f"mtf_bar_slots[{tf!r}] missing producer_finality for consistency join")

    # Projection gives the outer source_ref precedence, so compare the raw, explicitly supplied
    # producer_finality.source_ref of both copies before it is normalized away: every explicit
    # receipt reference must equal the other copy's receipt reference and both outer references.
    explicit_fin_refs = [
        fin.get("source_ref") for fin in (target_fin, mtf_fin) if fin.get("source_ref") is not None
    ]
    if explicit_fin_refs:
        observed_refs = [
            *explicit_fin_refs,
            *(
                raw.get("source_ref")
                for raw in (target_raw, mtf_raw)
                if raw.get("source_ref") is not None
            ),
        ]
        if any(not isinstance(ref, str) for ref in observed_refs) or len(set(observed_refs)) != 1:
            raise ValueError(
                f"mtf_bar_slots[{tf!r}] producer_finality.source_ref "
                f"{mtf_fin.get('source_ref')!r} contradicts target bar_slot "
                f"producer_finality.source_ref {target_fin.get('source_ref')!r} or an outer "
                "source_ref of the duplicated target evidence"
            )

    target_sym = _rc._nonblank_text(target_fin.get("symbol"))
    mtf_sym = _rc._nonblank_text(mtf_fin.get("symbol"))
    if (
        target_sym is None
        or mtf_sym is None
        or target_sym.upper() != symbol
        or mtf_sym.upper() != symbol
    ):
        raise ValueError(f"mtf_bar_slots[{tf!r}] finality symbol disagrees with {symbol!r}")
    if target_fin.get("interval") != tf or mtf_fin.get("interval") != tf:
        raise ValueError(f"mtf_bar_slots[{tf!r}] finality interval disagrees with {tf!r}")
    if target_fin.get("scan_id") != scan_id or mtf_fin.get("scan_id") != scan_id:
        raise ValueError(f"mtf_bar_slots[{tf!r}] finality scan_id disagrees with {scan_id!r}")

    target_fsrc = _extract_slot_finality_source(target_raw)
    mtf_fsrc = _extract_slot_finality_source(mtf_raw)
    if not target_fsrc or mtf_fsrc != target_fsrc:
        raise ValueError(
            f"mtf_bar_slots[{tf!r}] finality_source {mtf_fsrc!r} disagrees with target "
            f"bar_slot finality_source {target_fsrc!r}"
        )

    for ref_key in ("entitlement_ref", "use_rights_ref"):
        t_val = target_raw.get(ref_key, target_fin.get(ref_key))
        m_val = mtf_raw.get(ref_key, mtf_fin.get(ref_key))
        if t_val != m_val:
            raise ValueError(
                f"mtf_bar_slots[{tf!r}] {ref_key} {m_val!r} disagrees with target "
                f"bar_slot {ref_key} {t_val!r}"
            )


def _assert_slot_explicit_finality_ref(label: str, slot: Mapping[str, Any]) -> None:
    """Reject a slot whose explicit producer_finality.source_ref contradicts its own outer ref.

    ``ranking_contract`` projects the outer ``source_ref`` with precedence over the receipt's,
    so a contradictory nested reference would otherwise vanish. An explicitly supplied receipt
    reference must be a non-blank string equal, byte for byte, to the slot's outer reference
    whenever the slot states one.
    """
    fin = slot.get("producer_finality")
    if not isinstance(fin, Mapping) or "source_ref" not in fin:
        return
    fin_ref = fin["source_ref"]
    if not isinstance(fin_ref, str) or not fin_ref.strip():
        raise ValueError(
            f"{label} producer_finality.source_ref must be a non-blank string, got {fin_ref!r}"
        )
    outer_ref = slot.get("source_ref")
    if outer_ref is not None and outer_ref != fin_ref:
        raise ValueError(
            f"{label} producer_finality.source_ref {fin_ref!r} contradicts its own outer "
            f"source_ref {outer_ref!r}"
        )


def _assert_held_slot_finality_ref(label: str, slot: Mapping[str, Any], interval: str) -> None:
    """Reject a receiver-held slot whose nested receipt reference contradicts its outer one.

    ``ranking_contract`` projects a held slot with its outer ``source_ref`` taking precedence,
    which would hide a nested producer receipt naming another minute or another primary feed.
    The nested reference must be a non-blank string and either equal the outer reference, or,
    when the outer reference is timeframe-scoped (``<feed:...:symbol>:<interval>``), name the
    same feed-and-symbol prefix followed by this slot's own closed-bar instant.
    """
    fin = slot.get("producer_finality")
    if not isinstance(fin, Mapping) or "source_ref" not in fin:
        return
    nested = fin["source_ref"]
    if not isinstance(nested, str) or not nested.strip():
        raise ValueError(
            f"{label} producer_finality.source_ref must be a non-blank string, got {nested!r}"
        )
    outer = slot.get("source_ref")
    if outer is None or outer == nested:
        return
    if isinstance(outer, str) and outer.endswith(f":{interval}"):
        prefix = outer[: -len(interval) - 1]
        if prefix and nested.startswith(f"{prefix}:"):
            nested_at = _rc._parse_utc_instant(nested[len(prefix) + 1 :])
            close_key = (
                "prior_close_utc" if interval == _rc.DAILY_TIMEFRAME_SLOT else "bar_close_utc"
            )
            slot_close = _rc._parse_utc_instant(slot.get(close_key, fin.get(close_key)))
            if nested_at is not None and slot_close is not None and nested_at == slot_close:
                return
    raise ValueError(
        f"{label} producer_finality.source_ref {nested!r} contradicts its outer source_ref "
        f"{outer!r} (different primary feed or bar)"
    )


def _held_ranked_rows_ref_error(rows: Sequence[tuple[str, Mapping[str, Any]]]) -> str | None:
    """The first contradictory target reference among receiver-held ranked rows, if any."""
    for label, row in rows:
        slots = row.get("mtf_bar_slots")
        if not isinstance(slots, Mapping):
            continue
        for tf, slot in slots.items():
            if not isinstance(slot, Mapping):
                continue
            interval = slot.get("interval") if isinstance(slot.get("interval"), str) else str(tf)
            try:
                _assert_held_slot_finality_ref(f"{label}.mtf_bar_slots[{tf!r}]", slot, interval)
            except ValueError:
                return f"GOVERNING_HELD_TARGET_REF_CONTRADICTION:{label}:{tf}"
    return None


def _evaluate_decision11_bar_finality(
    envelope: Decision11IntakeEnvelope,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Verify closed-bar finality via ranking_contract and optional 5-slot MTF inventory."""
    if _rc._is_placeholder_slot(envelope.bar_slot):
        raise ValueError("Placeholder bar_slot is rejected on Decision-11 intake")

    # Every slot's own explicit receipt reference is checked before projection gives the outer
    # source_ref precedence, whether or not the optional inventory duplicates the target.
    _assert_slot_explicit_finality_ref("bar_slot", envelope.bar_slot)
    if envelope.one_minute_bar_slot is not None:
        _assert_slot_explicit_finality_ref("one_minute_bar_slot", envelope.one_minute_bar_slot)
    for tf, mtf_slot in (envelope.mtf_bar_slots or {}).items():
        if isinstance(mtf_slot, Mapping):
            _assert_slot_explicit_finality_ref(f"mtf_bar_slots[{tf!r}]", mtf_slot)

    one_m_eval: dict[str, Any] | None = None
    if envelope.bar_timeframe in _rc.INTRADAY_TIMEFRAME_SLOTS:
        bar_eval = _rc.evaluate_bar_finality(
            envelope.bar_slot,
            expected_symbol=envelope.symbol,
            expected_interval=envelope.bar_timeframe,
            expected_scan_id=envelope.scan_id,
            as_of_utc=envelope.generated_at_utc,
        )
        if (
            bar_eval["bar_state"] != _rc.BAR_STATE_CLOSED
            or bar_eval["bar_complete"] is not True
            or bar_eval["finality_attested"] is not True
            or bar_eval["reason"] is not None
            or bar_eval["vote"] is None
        ):
            raise ValueError(
                "Bar finality check failed closed: "
                f"bar_state={bar_eval['bar_state']!r}, reason={bar_eval['reason']!r}"
            )
        attested_close = _rc._parse_utc_instant(bar_eval["bar_close_utc"])
    else:
        if envelope.one_minute_bar_slot is None or _rc._is_placeholder_slot(
            envelope.one_minute_bar_slot
        ):
            raise ValueError("1D Decision-11 intake requires attested closed one_minute_bar_slot")
        one_m_eval = _rc.evaluate_bar_finality(
            envelope.one_minute_bar_slot,
            expected_symbol=envelope.symbol,
            expected_interval="1m",
            expected_scan_id=envelope.scan_id,
            as_of_utc=envelope.generated_at_utc,
        )
        if (
            one_m_eval["bar_state"] != _rc.BAR_STATE_CLOSED
            or one_m_eval["bar_complete"] is not True
            or one_m_eval["finality_attested"] is not True
            or one_m_eval["reason"] is not None
            or one_m_eval["vote"] is None
        ):
            raise ValueError(
                "1D intake 1m dependency failed closed: "
                f"bar_state={one_m_eval['bar_state']!r}, reason={one_m_eval['reason']!r}"
            )
        bar_eval = _rc.evaluate_daily_bar_finality(
            envelope.bar_slot,
            expected_symbol=envelope.symbol,
            expected_scan_id=envelope.scan_id,
            as_of_utc=envelope.generated_at_utc,
            one_minute_slot=one_m_eval,
        )
        if (
            bar_eval["prior_bar_state"] != _rc.BAR_STATE_CLOSED
            or bar_eval["reason"] is not None
            or bar_eval["vote"] is None
            or bar_eval["source_ref"] is None
        ):
            raise ValueError(
                "Daily bar finality check failed closed: "
                f"prior_bar_state={bar_eval['prior_bar_state']!r}, reason={bar_eval['reason']!r}"
            )
        attested_close = _rc._parse_utc_instant(bar_eval["prior_close_utc"])

    if attested_close is None:
        raise ValueError("Attested bar close instant missing or malformed")
    attested_us = _rc._instant_us(attested_close)
    if attested_us % 1000 != 0 or attested_us // 1000 != envelope.bar_close_utc_ms:
        raise ValueError(
            f"bar_close_utc_ms {envelope.bar_close_utc_ms} disagrees with attested bar close "
            f"{attested_close.isoformat()} ({attested_us // 1000} ms)"
        )

    mtf_inventory: dict[str, Any] | None = None
    if envelope.mtf_bar_slots is not None:
        mtf_inventory = _rc.evaluate_mtf_bar_inventory(
            envelope.mtf_bar_slots,
            symbol=envelope.symbol,
            scan_id=envelope.scan_id,
            as_of_utc=envelope.generated_at_utc,
        )
        raw_matching_slot = envelope.mtf_bar_slots.get(envelope.bar_timeframe)
        if raw_matching_slot is not None:
            eval_matching_slot = mtf_inventory["slots"].get(envelope.bar_timeframe)
            if not isinstance(raw_matching_slot, Mapping) or not isinstance(
                eval_matching_slot, Mapping
            ):
                raise ValueError(
                    f"mtf_bar_slots[{envelope.bar_timeframe!r}] malformed for target bar join"
                )
            _assert_bar_slot_consistency(
                tf=envelope.bar_timeframe,
                symbol=envelope.symbol,
                scan_id=envelope.scan_id,
                target_raw=envelope.bar_slot,
                target_eval=bar_eval,
                mtf_raw=raw_matching_slot,
                mtf_eval=eval_matching_slot,
            )
        if (
            envelope.bar_timeframe == _rc.DAILY_TIMEFRAME_SLOT
            and envelope.one_minute_bar_slot is not None
            and one_m_eval is not None
            and "1m" in envelope.mtf_bar_slots
        ):
            raw_1m_slot = envelope.mtf_bar_slots.get("1m")
            eval_1m_slot = mtf_inventory["slots"].get("1m")
            if not isinstance(raw_1m_slot, Mapping) or not isinstance(eval_1m_slot, Mapping):
                raise ValueError("mtf_bar_slots['1m'] malformed for 1D 1m dependency join")
            _assert_bar_slot_consistency(
                tf="1m",
                symbol=envelope.symbol,
                scan_id=envelope.scan_id,
                target_raw=envelope.one_minute_bar_slot,
                target_eval=one_m_eval,
                mtf_raw=raw_1m_slot,
                mtf_eval=eval_1m_slot,
            )
    return bar_eval, mtf_inventory


def _verify_entry_bar_provenance(
    envelope: Decision11IntakeEnvelope,
    bar_eval: Mapping[str, Any],
    mtf_inventory: Mapping[str, Any] | None,
) -> str | None:
    """Authenticate ENTRY bar provenance against declared entitled acquisition & use-rights ref."""
    acq = envelope.acquisition_evidence
    if envelope.source_kind != "LICENSED_LOCAL" or acq.entitled_source_present is not True:
        return f"ENTRY_REQUIRES_LICENSED_LOCAL_ENTITLED_SOURCE:{envelope.source_kind}"
    if acq.synthetic_generator_id is not None or acq.synthetic_seed is not None:
        return "ENTRY_SYNTHETIC_GENERATOR_FORBIDDEN_WITH_LICENSED_LOCAL"
    if acq.entitlement_ref is None and acq.use_rights_ref is None:
        return "ENTRY_MISSING_NON_SYNTHETIC_USE_RIGHTS_OR_ENTITLEMENT_REF"

    feed_lower = acq.market_data_feed.lower()
    declared_sources = frozenset(src.lower() for src in acq.feed_sources)
    compatible_primary = _rc._PRIMARY_EQUITY_SOURCES_BY_FEED.get(feed_lower, frozenset())
    entitled_primary = frozenset(declared_sources & compatible_primary)
    if not entitled_primary:
        return f"ENTRY_NO_ENTITLED_PRIMARY_EQUITY_SOURCE:{acq.market_data_feed}"

    if envelope.mtf_bar_slots is not None and mtf_inventory is not None:
        for tf in _rc.MTF_TIMEFRAME_SLOTS:
            raw_slot = envelope.mtf_bar_slots.get(tf)
            if isinstance(raw_slot, Mapping) and _contains_synthetic_origin_mark(raw_slot):
                return f"ENTRY_SYNTHETIC_ORIGIN_IN_MTF_SLOT:{tf}"
    slots_to_check = _counted_entry_bar_slots(envelope, mtf_inventory)

    _ = bar_eval
    for label, slot in slots_to_check:
        if _contains_synthetic_origin_mark(slot):
            return f"ENTRY_SYNTHETIC_ORIGIN_IN_BAR:{label}"
        fsrc = _extract_slot_finality_source(slot)
        sref = _extract_slot_source_ref(slot)
        if not fsrc or sref is None:
            return f"ENTRY_BAR_MISSING_ATTRIBUTABLE_SOURCE:{label}"
        matched_fsrc = _match_entitled_primary_source(fsrc, entitled_primary)
        matched_sref = _match_entitled_primary_source(sref, entitled_primary)
        if matched_fsrc is None or matched_sref is None:
            return (
                f"ENTRY_BAR_SOURCE_NOT_JOINED_TO_ENTITLED_ACQUISITION:{label}:"
                f"finality={fsrc},ref={sref}"
            )
        if matched_fsrc != matched_sref:
            return (
                f"ENTRY_BAR_FINALITY_AND_REF_SOURCE_MISMATCH:{label}:{matched_fsrc}!={matched_sref}"
            )
        fin = slot.get("producer_finality")
        fin_map: Mapping[str, Any] = fin if isinstance(fin, Mapping) else {}
        for ref_key, acq_val in (
            ("entitlement_ref", acq.entitlement_ref),
            ("use_rights_ref", acq.use_rights_ref),
        ):
            slot_val = slot.get(ref_key, fin_map.get(ref_key))
            if slot_val is not None:
                try:
                    cleaned = _validate_use_rights_ref(
                        slot_val,
                        field_name=f"{label}.{ref_key}",
                        allow_synthetic=False,
                    )
                except ValueError:
                    return f"ENTRY_BAR_INVALID_USE_RIGHTS_REF:{label}:{ref_key}"
                if acq_val is not None and cleaned != acq_val:
                    return f"ENTRY_BAR_USE_RIGHTS_REF_MISMATCH:{label}:{ref_key}"
    return None


def _counted_entry_bar_slots(
    envelope: Decision11IntakeEnvelope,
    mtf_inventory: Mapping[str, Any] | None,
) -> list[tuple[str, Mapping[str, Any]]]:
    """The incoming bar records an ENTRY counts: the target, its 1m dependency, voting slots."""
    slots: list[tuple[str, Mapping[str, Any]]] = [("bar_slot", envelope.bar_slot)]
    if envelope.one_minute_bar_slot is not None:
        slots.append(("one_minute_bar_slot", envelope.one_minute_bar_slot))
    if envelope.mtf_bar_slots is not None and mtf_inventory is not None:
        mtf_slots_eval = mtf_inventory.get("slots")
        for tf in _rc.MTF_TIMEFRAME_SLOTS:
            raw_slot = envelope.mtf_bar_slots.get(tf)
            if not isinstance(raw_slot, Mapping):
                continue
            eval_slot = mtf_slots_eval.get(tf) if isinstance(mtf_slots_eval, Mapping) else None
            is_counted = (
                isinstance(eval_slot, Mapping)
                and (
                    eval_slot.get("vote") is not None
                    or eval_slot.get("bar_state") == _rc.BAR_STATE_CLOSED
                    or eval_slot.get("prior_bar_state") == _rc.BAR_STATE_CLOSED
                )
            ) or isinstance(raw_slot.get("producer_finality"), Mapping)
            if is_counted:
                slots.append((f"mtf_bar_slots[{tf}]", raw_slot))
    return slots


def _resolve_retained_use_rights_refs(
    envelope: Decision11IntakeEnvelope,
    *,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
    retained_acquisition_evidence: Mapping[str, Any] | None,
) -> tuple[dict[str, str], str | None]:
    """The single use-rights reference per key the receiver's own producer records attest.

    Read only from evidence the receiver holds independently of the incoming envelope: the
    explicit ``retained_acquisition_evidence``, the held movers and ranking documents (and an
    ``acquisition_evidence`` mapping inside either) and the raw bar records of the held
    canonical candidate rows. Every attested value must be a valid, attributable,
    non-synthetic reference, and all values for one key must agree byte for byte.
    """
    sources: list[tuple[str, Mapping[str, Any]]] = []
    if retained_acquisition_evidence is not None:
        sources.append(("retained_acquisition_evidence", retained_acquisition_evidence))
    for label, doc in (("movers_doc", movers_doc), ("ranking_doc", ranking_doc)):
        if isinstance(doc, Mapping):
            sources.append((label, doc))
            nested = doc.get("acquisition_evidence")
            if isinstance(nested, Mapping):
                sources.append((f"{label}.acquisition_evidence", nested))
    held_rows: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(candidate, Mapping):
        held_rows.append(("candidate", candidate))
    held_rows.extend(
        (f"scan_candidate[{idx}]", row)
        for idx, row in enumerate(
            _collect_symbol_candidates_from_scan(envelope.symbol, ranking_doc, movers_doc)
        )
    )
    for row_label, row in held_rows:
        slots = row.get("mtf_bar_slots")
        if not isinstance(slots, Mapping):
            continue
        for tf, slot in slots.items():
            if not isinstance(slot, Mapping):
                continue
            sources.append((f"{row_label}.mtf_bar_slots[{tf}]", slot))
            fin = slot.get("producer_finality")
            if isinstance(fin, Mapping):
                sources.append((f"{row_label}.mtf_bar_slots[{tf}].producer_finality", fin))

    held: dict[str, str] = {}
    for label, src in sources:
        for key in _DECISION11_USE_RIGHTS_REF_KEYS:
            raw = src.get(key)
            if raw is None:
                continue
            try:
                cleaned = _validate_use_rights_ref(
                    raw, field_name=f"{label}.{key}", allow_synthetic=False
                )
            except ValueError:
                return {}, f"ENTRY_RETAINED_USE_RIGHTS_REF_INVALID:{label}:{key}"
            if cleaned is None:
                continue
            previous = held.get(key)
            if previous is not None and previous != cleaned:
                return {}, f"ENTRY_RETAINED_USE_RIGHTS_REF_CONFLICT:{key}:{label}"
            held[key] = cleaned
    return held, None


def _verify_entry_retained_producer_binding(
    envelope: Decision11IntakeEnvelope,
    *,
    gate: Mapping[str, Any],
    mtf_inventory: Mapping[str, Any] | None,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
    retained_acquisition_evidence: Mapping[str, Any] | None,
) -> str | None:
    """Bind the counted primary source and use-rights reference to retained producer evidence.

    The incoming acquisition declaration and the incoming bars only describe themselves. An
    ENTRY counts them only when (1) the incoming primary equity sources and the exact primary
    named by every counted bar are among the primary sources the governing scan the receiver
    holds actually lists, never merely another primary its feed permits, and (2) every
    incoming entitlement or use-rights reference equals, byte for byte, the reference the
    receiver's own producer records attest for that key.
    """
    gate_acq = gate.get("acquisition_evidence")
    if not isinstance(gate_acq, Mapping):
        return "ENTRY_RETAINED_ACQUISITION_EVIDENCE_MISSING"
    held_feed = _rc._nonblank_text(gate_acq.get("market_data_feed"))
    held_sources_raw = gate_acq.get("feed_sources")
    if (
        held_feed is None
        or not isinstance(held_sources_raw, list)
        or not held_sources_raw
        or any(_rc._nonblank_text(src) is None for src in held_sources_raw)
    ):
        return "ENTRY_RETAINED_ACQUISITION_EVIDENCE_MALFORMED"
    held_feed_lower = held_feed.lower()
    held_sources = frozenset(str(src).strip().lower() for src in held_sources_raw)
    acq = envelope.acquisition_evidence
    if held_feed_lower != acq.market_data_feed.lower():
        return f"ENTRY_RETAINED_FEED_MISMATCH:{held_feed}!={acq.market_data_feed}"

    if retained_acquisition_evidence is not None:
        if not isinstance(retained_acquisition_evidence, Mapping):
            return "ENTRY_RETAINED_ACQUISITION_EVIDENCE_MALFORMED"
        kept_feed = _rc._nonblank_text(retained_acquisition_evidence.get("market_data_feed"))
        kept_sources_raw = retained_acquisition_evidence.get("feed_sources")
        if (
            kept_feed is None
            or kept_feed.lower() != held_feed_lower
            or not isinstance(kept_sources_raw, list)
            or any(_rc._nonblank_text(src) is None for src in kept_sources_raw)
            or frozenset(str(src).strip().lower() for src in kept_sources_raw) != held_sources
        ):
            return "ENTRY_RETAINED_ACQUISITION_DISAGREES_WITH_GOVERNING_SCAN"

    compatible = _rc._PRIMARY_EQUITY_SOURCES_BY_FEED.get(held_feed_lower, frozenset())
    held_primary = frozenset(held_sources & compatible)
    if not held_primary:
        return f"ENTRY_RETAINED_NO_PRIMARY_EQUITY_SOURCE:{held_feed}"
    incoming_primary = frozenset(src.lower() for src in acq.feed_sources) & compatible
    if not incoming_primary or not incoming_primary <= held_primary:
        return (
            "ENTRY_ACQUISITION_PRIMARY_NOT_RETAINED:"
            f"incoming={sorted(incoming_primary)},retained={sorted(held_primary)}"
        )

    counted = _counted_entry_bar_slots(envelope, mtf_inventory)
    for label, slot in counted:
        for text in (_extract_slot_finality_source(slot), _extract_slot_source_ref(slot) or ""):
            exact = _match_entitled_primary_source(text, _DECISION11_ALL_PRIMARY_EQUITY_SOURCES)
            if exact is None or exact not in held_primary or exact not in incoming_primary:
                return (
                    f"ENTRY_BAR_PRIMARY_NOT_RETAINED:{label}:{exact or text!r}:"
                    f"retained={sorted(held_primary)}"
                )

    held_refs, refs_err = _resolve_retained_use_rights_refs(
        envelope,
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        candidate=candidate,
        retained_acquisition_evidence=retained_acquisition_evidence,
    )
    if refs_err is not None:
        return refs_err
    if not held_refs:
        return "ENTRY_RETAINED_PRODUCER_USE_RIGHTS_REF_MISSING"
    for key in _DECISION11_USE_RIGHTS_REF_KEYS:
        incoming_val = getattr(acq, key)
        if incoming_val is not None and held_refs.get(key) != incoming_val:
            return f"ENTRY_USE_RIGHTS_REF_NOT_RETAINED:acquisition_evidence:{key}"
    for label, slot in counted:
        fin = slot.get("producer_finality")
        fin_map: Mapping[str, Any] = fin if isinstance(fin, Mapping) else {}
        for key in _DECISION11_USE_RIGHTS_REF_KEYS:
            for value in (slot.get(key), fin_map.get(key)):
                if value is not None and held_refs.get(key) != value:
                    return f"ENTRY_USE_RIGHTS_REF_NOT_RETAINED:{label}:{key}"
    return None


DECISION11_GATE_CLOCK_BINDING_KEY = "decision11_producer_clock_binding"
DECISION11_GATE_CLOCK_BINDING_SCHEMA = "tier0.tv-decision11-gate-clock-binding.v2"
_DECISION11_PRODUCED_FRESHNESS_FIELDS: tuple[str, ...] = (
    "produced_timebase_id",
    "produced_wall_utc",
    "produced_local_us",
)


def _gate_producer_clock_binding(
    gate: Mapping[str, Any],
    producer_clock: Mapping[str, Any] | None,
    ranked_candidates_by_symbol: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> dict[str, Any]:
    """An immutable canonical binding of a gate to the exact evidence it was evaluated on.

    It snapshots the producer observation, the governing scan identity and every canonical
    ranked candidate row (raw slot records, side and ranked trigger objects included) of the
    held scan, with canonical digests over each and over the gate's own results.
    """
    snapshot = copy.deepcopy(dict(producer_clock)) if isinstance(producer_clock, Mapping) else None
    ranked = {
        str(sym): [copy.deepcopy(dict(row)) for row in rows]
        for sym, rows in (ranked_candidates_by_symbol or {}).items()
    }
    scan_pair = gate.get("scan_pair_result")
    pair_gen = scan_pair.get("generated_at_utc") if isinstance(scan_pair, Mapping) else None
    pair_digest = scan_pair.get("scan_code_digest") if isinstance(scan_pair, Mapping) else None
    scan_id = (
        _rc.build_scan_id(pair_gen, pair_digest)
        if isinstance(pair_gen, str) and isinstance(pair_digest, str)
        else None
    )
    return {
        "schema_version": DECISION11_GATE_CLOCK_BINDING_SCHEMA,
        "governing_scan_id": scan_id,
        "retained_producer_clock": snapshot,
        "retained_producer_clock_sha256": _canonical_json_sha256(snapshot),
        "ranked_candidates_by_symbol": ranked,
        "ranked_candidates_sha256": _canonical_json_sha256(ranked),
        "freshness_result_sha256": _canonical_json_sha256(gate.get("freshness_result")),
        "scan_pair_sha256": _canonical_json_sha256(scan_pair),
    }


def _verify_gate_binding_integrity(
    gate: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """The gate's binding when present, schema-current and consistent with its own digests."""
    if not isinstance(gate, Mapping):
        return None, "RECEIPT_FRESHNESS_CACHED_GATE_UNBOUND"
    binding = gate.get(DECISION11_GATE_CLOCK_BINDING_KEY)
    if not isinstance(binding, Mapping) or (
        binding.get("schema_version") != DECISION11_GATE_CLOCK_BINDING_SCHEMA
    ):
        return None, "RECEIPT_FRESHNESS_CACHED_GATE_UNBOUND"
    bound = binding.get("retained_producer_clock")
    ranked = binding.get("ranked_candidates_by_symbol")
    gate_fresh = gate.get("freshness_result")
    if (
        not isinstance(bound, Mapping)
        or not isinstance(ranked, Mapping)
        or not isinstance(gate_fresh, Mapping)
        or not isinstance(binding.get("governing_scan_id"), str)
        or binding.get("retained_producer_clock_sha256") != _canonical_json_sha256(bound)
        or binding.get("ranked_candidates_sha256") != _canonical_json_sha256(ranked)
        or binding.get("freshness_result_sha256") != _canonical_json_sha256(gate_fresh)
        or binding.get("scan_pair_sha256") != _canonical_json_sha256(gate.get("scan_pair_result"))
    ):
        return None, "RECEIPT_FRESHNESS_CACHED_GATE_BINDING_INVALID"
    return binding, None


def evaluate_decision11_governing_gate(
    *,
    ranking_doc: Mapping[str, Any],
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    expected_code_digest: str | None = None,
    release_dir: Path | None = None,
    observed_clock: Mapping[str, Any] | None = None,
    explicit_relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate the shared ranking gate for Decision-11 intake and bind its producer clock.

    The result is ``ranking_contract.evaluate_shared_ranking_gate`` plus
    ``decision11_producer_clock_binding``: a snapshot of the exact ``scan_clock_evidence`` the
    gate's freshness was evaluated on, the governing scan ID, a snapshot of every canonical
    ranked candidate row of the held scan, and canonical digests over each and over the gate's
    freshness and scan-pair results. ``ingest_decision11_intake_event`` accepts a cached gate
    only with this binding, only when the retained producer observation it is given is that
    same observation in every field, and only on the ranked evidence of this same scan: a
    separately supplied ``candidate`` must equal one of the bound ranked rows.
    """
    gate = _rc.evaluate_shared_ranking_gate(
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        standalone_ranking_doc=standalone_ranking_doc,
        expected_code_digest=expected_code_digest,
        release_dir=release_dir,
        observed_clock=observed_clock,
        source_ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
        bound_provenance=bound_provenance,
        offset_evidence=offset_evidence,
        calibration_pin=calibration_pin,
        calibration_raw_bytes=calibration_raw_bytes,
        calibration_expected_sha256=calibration_expected_sha256,
        calibration_expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
    )
    producer_clock = (
        ranking_doc.get("scan_clock_evidence") if isinstance(ranking_doc, Mapping) else None
    )
    gate[DECISION11_GATE_CLOCK_BINDING_KEY] = _gate_producer_clock_binding(
        gate,
        producer_clock,
        _ranked_rows_by_symbol(
            ranking_doc=ranking_doc,
            movers_doc=movers_doc,
            standalone_ranking_doc=standalone_ranking_doc,
        ),
    )
    return gate


def _verify_gate_producer_clock_binding(
    gate: Mapping[str, Any] | None,
    retained_clock: Mapping[str, Any],
    *,
    receiver_clock_evidence: Mapping[str, Any],
    require_binding: bool,
) -> str | None:
    """Check a gate was evaluated on exactly the retained producer observation."""
    if not isinstance(gate, Mapping):
        return "RECEIPT_FRESHNESS_CACHED_GATE_UNBOUND" if require_binding else None
    binding = gate.get(DECISION11_GATE_CLOCK_BINDING_KEY)
    gate_fresh = gate.get("freshness_result")
    if binding is None and not require_binding:
        # Defensive: a gate without a binding is still held to the retained timebase.
        if isinstance(gate_fresh, Mapping) and _rc._nonblank_text(
            gate_fresh.get("produced_timebase_id")
        ) != _rc._nonblank_text(retained_clock.get("timebase_id")):
            return "RECEIPT_FRESHNESS_CACHED_GATE_CLOCK_MISMATCH"
        return None
    verified, integrity_err = _verify_gate_binding_integrity(gate)
    if integrity_err is not None or verified is None or not isinstance(gate_fresh, Mapping):
        return integrity_err or "RECEIPT_FRESHNESS_CACHED_GATE_BINDING_INVALID"
    bound = verified["retained_producer_clock"]
    if not _rc._json_strict_equal(bound, retained_clock) or verified.get(
        "retained_producer_clock_sha256"
    ) != _canonical_json_sha256(retained_clock):
        return "RECEIPT_FRESHNESS_CACHED_GATE_CLOCK_MISMATCH"
    probe = _rc.evaluate_clock_freshness(bound, receiver_clock_evidence)
    if any(
        gate_fresh.get(field) != probe.get(field) for field in _DECISION11_PRODUCED_FRESHNESS_FIELDS
    ):
        return "RECEIPT_FRESHNESS_CACHED_GATE_CLOCK_MISMATCH"
    return None


def _resolve_and_verify_receipt_freshness(
    envelope: Decision11IntakeEnvelope,
    *,
    bar_eval: Mapping[str, Any],
    mtf_inventory: Mapping[str, Any] | None,
    scan_clock_evidence: Mapping[str, Any] | None,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    governing_gate: Mapping[str, Any] | None,
    receiver_clock_evidence: Mapping[str, Any],
    clock_offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None,
    explicit_relative_error_bound_us: int | None,
    bound_provenance: str | None,
    cached_gate_only: bool = False,
    now_utc: datetime | None = None,
) -> tuple[dict[str, Any], str | None]:
    """Evaluate receipt-time clock freshness and closed-at-receipt on receiver's proven timebase.

    The producer observation is taken only from what the receiver retained independently: the
    ``scan_clock_evidence`` keyword and the clock evidence of the held ranking and movers
    documents. An incoming envelope's ``scan_clock_evidence`` is never authoritative; when
    present it must equal the retained observation exactly. The governing gate must carry the
    exact producer observation it was evaluated on (``evaluate_decision11_governing_gate``),
    and that observation must equal the retained one in every field; a cached gate with no
    such binding (``cached_gate_only``) is refused.
    """
    retained: list[Mapping[str, Any]] = []
    if scan_clock_evidence is not None:
        if not isinstance(scan_clock_evidence, Mapping):
            return (
                _rc.evaluate_clock_freshness(None, receiver_clock_evidence),
                "RECEIPT_FRESHNESS_SCAN_CLOCK_MALFORMED",
            )
        retained.append(scan_clock_evidence)
    for doc in (ranking_doc, movers_doc):
        if isinstance(doc, Mapping) and doc.get("scan_clock_evidence") is not None:
            doc_clock = doc.get("scan_clock_evidence")
            if not isinstance(doc_clock, Mapping):
                return (
                    _rc.evaluate_clock_freshness(None, receiver_clock_evidence),
                    "RECEIPT_FRESHNESS_SCAN_CLOCK_MALFORMED",
                )
            retained.append(doc_clock)
    candidates = retained

    if not candidates:
        fresh = _rc.evaluate_clock_freshness(
            None,
            receiver_clock_evidence,
            ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
            explicit_relative_error_bound_us=explicit_relative_error_bound_us,
            bound_provenance=bound_provenance,
            offset_evidence=clock_offset_evidence,
        )
        return fresh, "RECEIPT_FRESHNESS_SCAN_CLOCK_MISSING"

    chosen_scan_clock = candidates[0]
    for other in candidates[1:]:
        if not _rc._json_strict_equal(chosen_scan_clock, other):
            fresh = _rc.evaluate_clock_freshness(
                None,
                receiver_clock_evidence,
                ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
                explicit_relative_error_bound_us=explicit_relative_error_bound_us,
                bound_provenance=bound_provenance,
                offset_evidence=clock_offset_evidence,
            )
            return fresh, "RECEIPT_FRESHNESS_SCAN_CLOCK_CONFLICT"

    if envelope.scan_clock_evidence is not None and not _rc._json_strict_equal(
        envelope.scan_clock_evidence, chosen_scan_clock
    ):
        fresh = _rc.evaluate_clock_freshness(
            None,
            receiver_clock_evidence,
            ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
            explicit_relative_error_bound_us=explicit_relative_error_bound_us,
            bound_provenance=bound_provenance,
            offset_evidence=clock_offset_evidence,
        )
        return (
            fresh,
            f"RECEIPT_FRESHNESS_INCOMING_SCAN_CLOCK_MISMATCH:{_rc.UNAVAILABLE_CLOCK_UNVERIFIED}",
        )

    binding_err = _verify_gate_producer_clock_binding(
        governing_gate,
        chosen_scan_clock,
        receiver_clock_evidence=receiver_clock_evidence,
        require_binding=cached_gate_only,
    )
    if binding_err is not None:
        fresh = _rc.evaluate_clock_freshness(
            None,
            receiver_clock_evidence,
            ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
            explicit_relative_error_bound_us=explicit_relative_error_bound_us,
            bound_provenance=bound_provenance,
            offset_evidence=clock_offset_evidence,
        )
        return fresh, f"{binding_err}:{_rc.UNAVAILABLE_CLOCK_UNVERIFIED}"

    if _contains_prohibited_origin_mark(chosen_scan_clock):
        fresh = _rc.evaluate_clock_freshness(None, receiver_clock_evidence)
        return fresh, "RECEIPT_FRESHNESS_SCAN_CLOCK_PROHIBITED_ORIGIN"

    recv_wall_dt = _rc._parse_utc_instant(receiver_clock_evidence.get("wall_utc"))
    if recv_wall_dt is None:
        fresh = _rc.evaluate_clock_freshness(None, receiver_clock_evidence)
        return fresh, "RECEIPT_FRESHNESS_RECEIVER_CLOCK_MALFORMED"
    eff_now_r = (now_utc or datetime.now(UTC)).astimezone(UTC)
    if recv_wall_dt > eff_now_r:
        fresh = _rc.evaluate_clock_freshness(None, receiver_clock_evidence)
        return fresh, "RECEIPT_FRESHNESS_FUTURE_RECEIVER_CLOCK"
    if (eff_now_r - recv_wall_dt).total_seconds() > _rc.SOURCE_FRESHNESS_CEILING_SECONDS:
        fresh = _rc.evaluate_clock_freshness(None, receiver_clock_evidence)
        return fresh, "RECEIPT_FRESHNESS_STALE_RECEIVER_CLOCK"
    env_gen_at = _rc._parse_utc_instant(envelope.generated_at_utc)
    clock_gen_at = _rc._parse_utc_instant(chosen_scan_clock.get("generated_at_utc"))
    bound_ok = (
        chosen_scan_clock.get(_rc.SCAN_CODE_DIGEST_FIELD) == envelope.scan_code_digest
        and env_gen_at is not None
        and clock_gen_at is not None
        and clock_gen_at == env_gen_at
    )
    fresh = _rc.evaluate_clock_freshness(
        chosen_scan_clock if bound_ok else None,
        receiver_clock_evidence,
        ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
        bound_provenance=bound_provenance,
        offset_evidence=clock_offset_evidence,
    )
    if not bound_ok:
        return fresh, "RECEIPT_FRESHNESS_SCAN_CLOCK_UNBOUND"

    lower_us = fresh.get("lower_bound_us")
    upper_us = fresh.get("upper_bound_us")
    produced_us = fresh.get("produced_local_us")
    observed_us = fresh.get("observed_local_us")
    if (
        fresh.get("available") is not True
        or fresh.get("verdict") != _rc.FRESHNESS_AVAILABLE
        or fresh.get("reason") is not None
        or not isinstance(lower_us, int)
        or not isinstance(upper_us, int)
        or not isinstance(produced_us, int)
        or not isinstance(observed_us, int)
        or lower_us < 0
        or upper_us >= _rc.SOURCE_FRESHNESS_CEILING_US
    ):
        verdict = fresh.get("verdict") or _rc.UNAVAILABLE_CLOCK_UNVERIFIED
        return fresh, f"RECEIPT_FRESHNESS_REJECTED:{verdict}"

    target_close_us = int(envelope.bar_close_utc_ms) * 1000
    bar_age_lower_us = lower_us + (produced_us - target_close_us)
    if bar_age_lower_us < 0 or (
        fresh.get("same_timebase") is True and target_close_us > observed_us
    ):
        return fresh, "RECEIPT_BAR_NOT_CLOSED_AT_RECEIPT"

    # Also verify every closed bar in bar_eval / mtf_inventory has closed by receipt time.
    closes_to_check: list[tuple[str, str | None]] = [
        (
            envelope.bar_timeframe,
            bar_eval.get(
                "prior_close_utc"
                if envelope.bar_timeframe == _rc.DAILY_TIMEFRAME_SLOT
                else "bar_close_utc"
            ),
        )
    ]
    if mtf_inventory is not None and isinstance(mtf_inventory.get("slots"), Mapping):
        for tf, slot_eval in mtf_inventory["slots"].items():
            if not isinstance(slot_eval, Mapping):
                continue
            close_key = "prior_close_utc" if tf == _rc.DAILY_TIMEFRAME_SLOT else "bar_close_utc"
            raw_close = slot_eval.get(close_key)
            if raw_close is not None:
                closes_to_check.append((str(tf), raw_close))

    for tf_label, raw_close in closes_to_check:
        if raw_close is None:
            continue
        parsed_close = _rc._parse_utc_instant(raw_close)
        if parsed_close is None:
            return fresh, f"RECEIPT_BAR_CLOSE_MALFORMED:{tf_label}"
        slot_close_us = _rc._instant_us(parsed_close)
        slot_age_lower_us = lower_us + (produced_us - slot_close_us)
        if slot_age_lower_us < 0 or (
            fresh.get("same_timebase") is True and slot_close_us > observed_us
        ):
            return fresh, f"RECEIPT_BAR_NOT_CLOSED_AT_RECEIPT:{tf_label}"

    return fresh, None


def _resolve_and_verify_governing_ranking_gate(
    envelope: Decision11IntakeEnvelope,
    *,
    bar_eval: Mapping[str, Any],
    mtf_inventory: Mapping[str, Any] | None,
    shared_ranking_gate: Mapping[str, Any] | None,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    standalone_ranking_doc: Mapping[str, Any] | None,
    expected_code_digest: str | None,
    release_dir: Path | None,
    receiver_clock_evidence: Mapping[str, Any],
    clock_offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None,
    explicit_relative_error_bound_us: int | None,
    bound_provenance: str | None,
    calibration_pin: Mapping[str, Any] | None,
    calibration_raw_bytes: bytes | None,
    calibration_expected_sha256: str | None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None, str | None]:
    """Consume & validate the governing shared ranking gate row for an ENTRY attempt (P1 #2)."""
    computed_gate: dict[str, Any] | None = None
    if ranking_doc is not None:
        computed_gate = evaluate_decision11_governing_gate(
            ranking_doc=ranking_doc,
            movers_doc=movers_doc,
            standalone_ranking_doc=standalone_ranking_doc,
            expected_code_digest=expected_code_digest,
            release_dir=release_dir,
            observed_clock=receiver_clock_evidence,
            explicit_relative_error_bound_us=explicit_relative_error_bound_us,
            bound_provenance=bound_provenance,
            offset_evidence=clock_offset_evidence,
            calibration_pin=calibration_pin,
            calibration_raw_bytes=calibration_raw_bytes,
            calibration_expected_sha256=calibration_expected_sha256,
            calibration_expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
        )

    gate: Mapping[str, Any] | None = (
        computed_gate if computed_gate is not None else shared_ranking_gate
    )
    if gate is None or not isinstance(gate, Mapping):
        return (
            None,
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            "ENTRY_REQUIRES_GOVERNING_SHARED_RANKING_GATE",
        )

    if computed_gate is not None and shared_ranking_gate is not None:
        if not isinstance(shared_ranking_gate, Mapping):
            return (
                None,
                None,
                DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
                "GOVERNING_SHARED_RANKING_GATE_MALFORMED",
            )
        comp_rows = [r for r in computed_gate.get("rows", []) if r.get("symbol") == envelope.symbol]
        sup_rows = [
            r
            for r in (shared_ranking_gate.get("rows") or [])
            if isinstance(r, Mapping) and r.get("symbol") == envelope.symbol
        ]
        if (
            computed_gate.get("source_unavailable_reason")
            != shared_ranking_gate.get("source_unavailable_reason")
            or computed_gate.get("ranking_status") != shared_ranking_gate.get("ranking_status")
            or len(comp_rows) != len(sup_rows)
            or (
                comp_rows
                and (
                    comp_rows[0].get("eligible") != sup_rows[0].get("eligible")
                    or comp_rows[0].get("disarmed") != sup_rows[0].get("disarmed")
                )
            )
        ):
            return (
                dict(computed_gate),
                dict(comp_rows[0]) if len(comp_rows) == 1 else None,
                DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
                "GOVERNING_SHARED_RANKING_GATE_CONFLICT",
            )

    if gate.get("ranking_contract_version") != _rc.RANKING_CONTRACT_VERSION:
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            "GOVERNING_RANKING_CONTRACT_VERSION_MISMATCH",
        )

    scan_pair = gate.get("scan_pair_result")
    if not isinstance(scan_pair, Mapping) or scan_pair.get("matches") is not True:
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            "GOVERNING_SCAN_PAIR_MISMATCH",
        )
    gate_gen_raw = scan_pair.get("generated_at_utc")
    gate_digest = scan_pair.get("scan_code_digest")
    gate_gen_at = _rc._parse_utc_instant(gate_gen_raw)
    env_gen_at = _rc._parse_utc_instant(envelope.generated_at_utc)
    if (
        not isinstance(gate_gen_raw, str)
        or not isinstance(gate_digest, str)
        or gate_gen_at is None
        or env_gen_at is None
        or gate_gen_at != env_gen_at
        or gate_digest != envelope.scan_code_digest
        or _rc.build_scan_id(gate_gen_raw, gate_digest) != envelope.scan_id
    ):
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            "GOVERNING_SCAN_ID_MISMATCH",
        )

    disarmed_union = gate.get("disarmed_symbols_union")
    disarmed_list = gate.get("disarmed_symbols")
    if not isinstance(disarmed_union, (set, frozenset, list, tuple)) or not isinstance(
        disarmed_list, (set, frozenset, list, tuple)
    ):
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            "GOVERNING_DISARM_SET_MALFORMED",
        )
    combined_disarmed = {
        str(sym).strip().upper()
        for sym in (*disarmed_union, *disarmed_list)
        if isinstance(sym, str) and sym.strip()
    }

    rows = gate.get("rows")
    if not isinstance(rows, list):
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            "GOVERNING_ROWS_MALFORMED",
        )
    matched_rows = [
        r for r in rows if isinstance(r, Mapping) and r.get("symbol") == envelope.symbol
    ]
    matched_row: dict[str, Any] | None = dict(matched_rows[0]) if len(matched_rows) == 1 else None

    if envelope.symbol in combined_disarmed or (
        matched_row is not None
        and (matched_row.get("disarmed") is True or bool(matched_row.get("disarm_reasons")))
    ):
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_DISARMED:{envelope.symbol}",
        )

    source_reason = gate.get("source_unavailable_reason")
    ranking_status = gate.get("ranking_status")
    gate_freshness = gate.get("freshness_result")
    if source_reason is not None or ranking_status != _rc.RANKING_STATUS_CURRENT:
        fresh_verdict = (
            gate_freshness.get("verdict") if isinstance(gate_freshness, Mapping) else None
        )
        if source_reason in {
            _rc.UNAVAILABLE_STALE,
            _rc.UNAVAILABLE_CLOCK_UNVERIFIED,
        } or (
            source_reason == _rc.UNAVAILABLE_INVALID and fresh_verdict == _rc.UNAVAILABLE_INVALID
        ):
            return (
                dict(gate),
                matched_row,
                DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
                f"GOVERNING_SCAN_FRESHNESS_FAILED:{source_reason}",
            )
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_SCAN_UNAVAILABLE:{source_reason or ranking_status}",
        )

    if (
        not isinstance(gate_freshness, Mapping)
        or gate_freshness.get("available") is not True
        or gate_freshness.get("verdict") != _rc.FRESHNESS_AVAILABLE
        or gate_freshness.get("reason") is not None
    ):
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
            "GOVERNING_SCAN_FRESHNESS_NOT_AVAILABLE",
        )

    gate_acq = gate.get("acquisition_evidence")
    if (
        not isinstance(gate_acq, Mapping)
        or gate_acq.get("entitled_source_present") is not True
        or not isinstance(gate_acq.get("market_data_feed"), str)
        or gate_acq["market_data_feed"].strip().lower()
        != envelope.acquisition_evidence.market_data_feed.lower()
    ):
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_UNENTITLED_ENTRY,
            "GOVERNING_SCAN_ACQUISITION_NOT_ENTITLED_OR_MISMATCH",
        )

    if len(matched_rows) == 0:
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_MISSING:{envelope.symbol}",
        )
    if len(matched_rows) != 1 or matched_row is None:
        return (
            dict(gate),
            None,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_DUPLICATE:{envelope.symbol}",
        )

    if (
        matched_row.get("eligible") is not True
        or matched_row.get("disarmed") is not False
        or matched_row.get("unavailable_reason") is not None
        or matched_row.get("forced_ineligible") is True
        or bool(matched_row.get("disarm_reasons"))
    ):
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_INELIGIBLE:{envelope.symbol}",
        )

    # The retained canonical governing row must itself attest the target bar CLOSED (as the
    # publisher requires of its minute before any preview) and agree with the incoming bar on
    # close, vote and source. A target slot the row reports FORMING, PENDING, UNAVAILABLE,
    # unattested or not at all fails closed; it is never skipped.
    tf_target = envelope.bar_timeframe
    is_daily_target = tf_target == _rc.DAILY_TIMEFRAME_SLOT
    row_mtf = matched_row.get("mtf_inventory")
    row_slots_raw = row_mtf.get("slots") if isinstance(row_mtf, Mapping) else None
    row_target = row_slots_raw.get(tf_target) if isinstance(row_slots_raw, Mapping) else None
    if not isinstance(row_slots_raw, Mapping) or not isinstance(row_target, Mapping):
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_TARGET_FINALITY_MISSING:{tf_target}",
        )
    if is_daily_target:
        row_target_closed = (
            row_target.get("prior_bar_state") == _rc.BAR_STATE_CLOSED
            and row_target.get("reason") is None
            and row_target.get("vote") is not None
            and isinstance(row_target.get("source_ref"), str)
        )
    else:
        row_target_closed = (
            row_target.get("bar_state") == _rc.BAR_STATE_CLOSED
            and row_target.get("bar_complete") is True
            and row_target.get("finality_attested") is True
            and row_target.get("reason") is None
            and row_target.get("vote") is not None
            and isinstance(row_target.get("source_ref"), str)
        )
    if not row_target_closed:
        row_state = row_target.get("prior_bar_state" if is_daily_target else "bar_state")
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_TARGET_NOT_CLOSED:{tf_target}:{row_state}:{row_target.get('reason')}",
        )
    env_target_close_key = "prior_close_utc" if is_daily_target else "bar_close_utc"
    row_close = _rc._parse_utc_instant(row_target.get(env_target_close_key))
    env_close = _rc._parse_utc_instant(bar_eval.get(env_target_close_key))
    if (
        row_close is None
        or env_close is None
        or row_close != env_close
        or _rc._instant_us(row_close) != int(envelope.bar_close_utc_ms) * 1000
        or row_target.get("vote") != bar_eval.get("vote")
        or row_target.get("source_ref") != bar_eval.get("source_ref")
    ):
        return (
            dict(gate),
            matched_row,
            DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            f"GOVERNING_ROW_BAR_MISMATCH:{tf_target}",
        )

    # Verify governing row's closed bar slots do not contradict envelope mtf_inventory.
    if mtf_inventory is not None and isinstance(mtf_inventory.get("slots"), Mapping):
        for tf in _rc.MTF_TIMEFRAME_SLOTS:
            row_slot = row_slots_raw.get(tf)
            env_slot = mtf_inventory["slots"].get(tf)
            if not isinstance(row_slot, Mapping) or not isinstance(env_slot, Mapping):
                continue
            close_k = "prior_close_utc" if tf == _rc.DAILY_TIMEFRAME_SLOT else "bar_close_utc"
            state_k = "prior_bar_state" if tf == _rc.DAILY_TIMEFRAME_SLOT else "bar_state"
            if (
                row_slot.get(state_k) == _rc.BAR_STATE_CLOSED
                and env_slot.get(state_k) == _rc.BAR_STATE_CLOSED
                and (
                    _rc._parse_utc_instant(row_slot.get(close_k))
                    != _rc._parse_utc_instant(env_slot.get(close_k))
                    or row_slot.get("vote") != env_slot.get("vote")
                    or row_slot.get("source_ref") != env_slot.get("source_ref")
                )
            ):
                return (
                    dict(gate),
                    matched_row,
                    DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
                    f"GOVERNING_ROW_MTF_SLOT_MISMATCH:{tf}",
                )

    return dict(gate), matched_row, None, None


def _evaluate_trigger_predicate_on_source(
    alert_type: str,
    source: Mapping[str, Any],
) -> bool | None:
    """Evaluate a non-mega publisher.py:2255 trigger predicate on one candidate/trigger mapping.

    Returns True/False when the relevant sub-mapping is present, or None when absent.
    """
    if alert_type == "EARLY_EXTREME_VOL_BREAKPOINT":
        if "volume_breakpoint" not in source:
            return None
        vol = source.get("volume_breakpoint")
        return isinstance(vol, Mapping) and vol.get("extreme_early_vol_breakpoint") is True
    if alert_type == "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE":
        if "reversal_convergence" not in source:
            return None
        rev = source.get("reversal_convergence")
        return isinstance(rev, Mapping) and rev.get("reversal_stage") == "AT_DECISIVE_REVERSAL"
    if alert_type == "APPROACHING_REVERSAL_EARLY_WARN":
        if "reversal_convergence" not in source:
            return None
        rev = source.get("reversal_convergence")
        return (
            isinstance(rev, Mapping) and rev.get("reversal_stage") == "APPROACHING_REVERSAL_POINT"
        )
    return False


def _container_rows(container: Any, keys: Sequence[str]) -> list[Mapping[str, Any]]:
    """Rows under ``keys`` of ``container``: each a list, or a mapping of lists."""
    found: list[Mapping[str, Any]] = []
    if not isinstance(container, Mapping):
        return found
    for key in keys:
        val = container.get(key)
        if isinstance(val, list):
            groups: list[Any] = [val]
        elif isinstance(val, Mapping):
            groups = list(val.values())
        else:
            groups = []
        for group in groups:
            if isinstance(group, list):
                found.extend(row for row in group if isinstance(row, Mapping))
    return found


def _symbol_rows(symbol: str, container: Any, keys: Sequence[str]) -> list[Mapping[str, Any]]:
    """Rows for ``symbol`` under ``keys`` of ``container``: a list, or a mapping of lists."""
    return [
        row
        for row in _container_rows(container, keys)
        if _rc.resolve_canonical_symbol_identity(row).canonical_symbol == symbol
    ]


def _ranking_doc_rows(doc: Any) -> list[Mapping[str, Any]]:
    """Every ranked row of one ranking document: its row collections and its tracks."""
    if not isinstance(doc, Mapping):
        return []
    rows = _container_rows(doc, _rc.GRAND_RANKING_ROW_COLLECTION_KEYS)
    tracks = doc.get("tracks")
    if isinstance(tracks, Mapping):
        rows.extend(_container_rows(tracks, tuple(str(k) for k in tracks)))
    return rows


def _ranked_rows_by_symbol(
    *,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    standalone_ranking_doc: Mapping[str, Any] | None,
) -> dict[str, list[Mapping[str, Any]]]:
    """Every canonical ranked candidate row of the held scan, keyed by canonical symbol."""
    embedded = movers_doc.get("grand_market_ranking") if isinstance(movers_doc, Mapping) else None
    by_symbol: dict[str, list[Mapping[str, Any]]] = {}
    for doc in (ranking_doc, embedded, standalone_ranking_doc):
        for row in _ranking_doc_rows(doc):
            sym = _rc.resolve_canonical_symbol_identity(row).canonical_symbol
            if sym is not None:
                by_symbol.setdefault(sym, []).append(row)
    return by_symbol


def _ranked_symbol_rows(
    symbol: str,
    *,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    standalone_ranking_doc: Mapping[str, Any] | None,
) -> list[tuple[str, Mapping[str, Any]]]:
    """The symbol's canonical ranked candidates, read where the publisher reads them.

    ``build_grand_market_ranking`` emits the canonical candidate (its ``side`` and nested
    trigger objects) in the ranking's row collections and tracks; ``publisher.ranked_preview``
    takes its candidate from there. The held ranking, the copy embedded in the movers manifest
    and a standalone ranking are all read.
    """
    embedded = movers_doc.get("grand_market_ranking") if isinstance(movers_doc, Mapping) else None
    rows: list[tuple[str, Mapping[str, Any]]] = []
    for label, doc in (
        ("ranking_doc", ranking_doc),
        ("movers_doc.grand_market_ranking", embedded),
        ("standalone_ranking_doc", standalone_ranking_doc),
    ):
        if not isinstance(doc, Mapping):
            continue
        found = _symbol_rows(symbol, doc, _rc.GRAND_RANKING_ROW_COLLECTION_KEYS)
        tracks = doc.get("tracks")
        if isinstance(tracks, Mapping):
            found.extend(_symbol_rows(symbol, tracks, tuple(str(k) for k in tracks)))
        rows.extend((f"{label}[{idx}]", row) for idx, row in enumerate(found))
    return rows


def _raw_mover_symbol_rows(
    symbol: str, movers_doc: Mapping[str, Any] | None
) -> list[tuple[str, Mapping[str, Any]]]:
    """The symbol's raw scanner input rows in the movers manifest (not ranked candidates)."""
    return [
        (f"movers_doc.raw[{idx}]", row)
        for idx, row in enumerate(_symbol_rows(symbol, movers_doc, _rc.SCAN_ROW_COLLECTION_KEYS))
    ]


def _collect_symbol_candidates_from_scan(
    symbol: str,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
) -> list[Mapping[str, Any]]:
    """Every held row for the symbol, ranked candidates and raw movers alike."""
    return [
        row
        for _, row in (
            *_ranked_symbol_rows(
                symbol,
                ranking_doc=ranking_doc,
                movers_doc=movers_doc,
                standalone_ranking_doc=standalone_ranking_doc,
            ),
            *_raw_mover_symbol_rows(symbol, movers_doc),
        )
    ]


_DECISION11_RAW_SIDE_ALIASES: dict[str, str] = {
    "BUY": "BUY",
    "LONG": "BUY",
    "SELL": "SELL",
    "SHORT": "SELL",
}


def _row_scan_stamp_contradicts(envelope: Decision11IntakeEnvelope, row: Mapping[str, Any]) -> bool:
    if (
        _rc.SCAN_CODE_DIGEST_FIELD in row
        and row[_rc.SCAN_CODE_DIGEST_FIELD] != envelope.scan_code_digest
    ):
        return True
    return "generated_at_utc" in row and _rc._parse_utc_instant(
        row["generated_at_utc"]
    ) != _rc._parse_utc_instant(envelope.generated_at_utc)


def _row_nested_scan_ids(row: Mapping[str, Any]) -> set[Any]:
    """The producer receipt scan IDs a ranked row's raw slot records name."""
    slots = row.get("mtf_bar_slots")
    found: set[Any] = set()
    if isinstance(slots, Mapping):
        for slot in slots.values():
            fin = slot.get("producer_finality") if isinstance(slot, Mapping) else None
            if isinstance(fin, Mapping) and "scan_id" in fin:
                found.add(
                    fin["scan_id"] if isinstance(fin["scan_id"], str) else repr(fin["scan_id"])
                )
    return found


def _resolve_retained_entry_candidates(
    envelope: Decision11IntakeEnvelope,
    *,
    held_ranked_rows: Sequence[tuple[str, Mapping[str, Any]]],
    movers_doc: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
    require_candidate: bool = False,
) -> tuple[list[tuple[str, Mapping[str, Any]]], str | None]:
    """The canonical ranked candidate rows of the current held scan, side- and scan-checked.

    ``held_ranked_rows`` are the symbol's canonical ranked rows of the current governing scan:
    read from the held ranking documents, or, for a cached gate, from the ranked evidence the
    gate's binding snapshotted from that scan. At least one must exist. A receiver-supplied
    ``candidate`` (required on the cached path) must equal one of them exactly, so a ranked
    row retained from another scan generation can never stand in for the current one. Every
    copy must carry the event's scan stamp and only the event's ``scan_id`` in its nested
    producer receipts, and name the event's literal BUY or SELL side. Raw scanner movers need
    no ranked-only fields, but an explicit contradiction on one still fails closed.
    """
    alert_type = envelope.alert_type
    held = list(held_ranked_rows)
    if not held:
        return [], f"ENTRY_RETAINED_CANDIDATE_MISSING:{alert_type}"
    retained: list[tuple[str, Mapping[str, Any]]] = []
    if candidate is not None:
        if not isinstance(candidate, Mapping):
            return [], f"ENTRY_TRIGGER_CANDIDATE_MALFORMED:{alert_type}"
        cand_sym = _rc.resolve_canonical_symbol_identity(candidate).canonical_symbol
        if cand_sym != envelope.symbol:
            return [], f"ENTRY_TRIGGER_CANDIDATE_SYMBOL_MISMATCH:{alert_type}"
        if not any(_rc._json_strict_equal(candidate, row) for _, row in held):
            return [], f"ENTRY_RETAINED_CANDIDATE_NOT_CURRENT_SCAN:{alert_type}"
        retained.append(("candidate", candidate))
    elif require_candidate:
        return [], f"ENTRY_RETAINED_CANDIDATE_MISSING:{alert_type}"
    retained.extend(held)

    for label, row in retained:
        if _row_scan_stamp_contradicts(envelope, row) or (
            _row_nested_scan_ids(row) - {envelope.scan_id}
        ):
            return [], f"ENTRY_RETAINED_CANDIDATE_SCAN_MISMATCH:{alert_type}:{label}"
        row_side = row.get("side")
        if not isinstance(row_side, str) or row_side not in _DECISION11_SIDE_TO_DIRECTION:
            return [], f"ENTRY_RETAINED_CANDIDATE_SIDE_UNATTESTED:{alert_type}:{label}"
        if row_side != envelope.side:
            return (
                [],
                f"ENTRY_RETAINED_CANDIDATE_DIRECTION_MISMATCH:{alert_type}:{label}:"
                f"{row_side}!={envelope.side}",
            )

    for label, row in _raw_mover_symbol_rows(envelope.symbol, movers_doc):
        if _row_scan_stamp_contradicts(envelope, row):
            return [], f"ENTRY_RAW_MOVER_SCAN_MISMATCH:{alert_type}:{label}"
        raw_side = row.get("side")
        declared = (
            _DECISION11_RAW_SIDE_ALIASES.get(raw_side.strip().upper())
            if isinstance(raw_side, str)
            else None
        )
        if declared is not None and declared != envelope.side:
            return (
                [],
                f"ENTRY_RAW_MOVER_DIRECTION_CONTRADICTION:{alert_type}:{label}:"
                f"{raw_side}!={envelope.side}",
            )
    return retained, None


def _resolve_held_ranked_evidence(
    envelope: Decision11IntakeEnvelope,
    *,
    gate: Mapping[str, Any],
    cached_gate_only: bool,
    ranking_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any] | None,
    standalone_ranking_doc: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
) -> tuple[list[tuple[str, Mapping[str, Any]]], str | None, str | None]:
    """The current scan's held ranked rows for the symbol, with their target refs validated.

    Held documents give their own ranked rows. A cached gate gives only the ranked rows its
    binding snapshotted from the scan it evaluated, after the binding's integrity and its
    governing scan ID are verified. On either path every receiver-held ranked row and any
    receiver-supplied candidate has each target's outer and nested producer references
    validated before ``ranking_contract`` projects them to one field.
    """
    rows: list[tuple[str, Mapping[str, Any]]]
    if cached_gate_only:
        binding, integrity_err = _verify_gate_binding_integrity(gate)
        if integrity_err is not None or binding is None:
            return (
                [],
                DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
                f"{integrity_err or 'RECEIPT_FRESHNESS_CACHED_GATE_UNBOUND'}:"
                f"{_rc.UNAVAILABLE_CLOCK_UNVERIFIED}",
            )
        if binding.get("governing_scan_id") != envelope.scan_id:
            return [], DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE, "GOVERNING_SCAN_ID_MISMATCH"
        bound = binding["ranked_candidates_by_symbol"].get(envelope.symbol)
        rows = [
            (f"bound_ranked[{idx}]", row)
            for idx, row in enumerate(bound if isinstance(bound, list) else [])
            if isinstance(row, Mapping)
        ]
    else:
        rows = _ranked_symbol_rows(
            envelope.symbol,
            ranking_doc=ranking_doc,
            movers_doc=movers_doc,
            standalone_ranking_doc=standalone_ranking_doc,
        )
    custody = list(rows)
    if isinstance(candidate, Mapping):
        custody.append(("candidate", candidate))
    ref_err = _held_ranked_rows_ref_error(custody)
    if ref_err is not None:
        return rows, DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE, ref_err
    return rows, None, None


def _evaluate_non_mega_entry_trigger(
    envelope: Decision11IntakeEnvelope,
    *,
    held_ranked_rows: Sequence[tuple[str, Mapping[str, Any]]],
    movers_doc: Mapping[str, Any] | None,
    candidate: Mapping[str, Any] | None,
    require_candidate: bool = False,
) -> tuple[bool, str | None]:
    """Verify non-mega ENTRY trigger predicate matching publisher.py:2255-2264 fail-closed.

    The predicate is decided on the retained canonical candidate the receiver holds, never on
    the incoming envelope alone: every retained copy must carry the trigger sub-object with a
    positive verdict and name the event's side. Incoming trigger evidence can only veto.
    """
    alert_type = envelope.alert_type
    retained, retained_err = _resolve_retained_entry_candidates(
        envelope,
        held_ranked_rows=held_ranked_rows,
        movers_doc=movers_doc,
        candidate=candidate,
        require_candidate=require_candidate,
    )
    if retained_err is not None:
        return False, retained_err

    for label, row in retained:
        pred = _evaluate_trigger_predicate_on_source(alert_type, row)
        if pred is None:
            return False, f"ENTRY_RETAINED_CANDIDATE_TRIGGER_MISSING:{alert_type}:{label}"
        if pred is not True:
            return False, f"ENTRY_TRIGGER_PREDICATE_FALSE:{alert_type}:{label}"
    if envelope.trigger_evidence is not None:
        incoming_pred = _evaluate_trigger_predicate_on_source(alert_type, envelope.trigger_evidence)
        if incoming_pred is False:
            return False, f"ENTRY_TRIGGER_PREDICATE_FALSE:{alert_type}:envelope.trigger_evidence"

    # If a governed publisher wire payload is attached, ensure it does not contradict the trigger.
    if envelope.payload is not None:
        if alert_type == "EARLY_EXTREME_VOL_BREAKPOINT":
            if envelope.payload.get("unusual_volume_buildup") is False:
                return False, "ENTRY_TRIGGER_WIRE_CONTRADICTION:unusual_volume_buildup=False"
        elif alert_type == "DECISIVE_REVERSAL_RECONCILE_AUTO_REVERSE":
            if envelope.payload.get("peak_confirmed") is False:
                return False, "ENTRY_TRIGGER_WIRE_CONTRADICTION:peak_confirmed=False"
            mtr = envelope.payload.get("momentum_trigger_reason")
            if isinstance(mtr, Mapping) and mtr.get("reversal_stage") not in (
                None,
                "AT_DECISIVE_REVERSAL",
            ):
                return False, "ENTRY_TRIGGER_WIRE_CONTRADICTION:reversal_stage"
        elif alert_type == "APPROACHING_REVERSAL_EARLY_WARN":
            mtr = envelope.payload.get("momentum_trigger_reason")
            if isinstance(mtr, Mapping) and mtr.get("reversal_stage") not in (
                None,
                "APPROACHING_REVERSAL_POINT",
            ):
                return False, "ENTRY_TRIGGER_WIRE_CONTRADICTION:reversal_stage"

    return True, None


def build_decision11_intake_envelope_from_publisher_preview(
    preview: Mapping[str, Any],
    *,
    source_kind: _Decision11SourceKind = "LICENSED_LOCAL",
    transfer_mode: _Decision11TransferMode = "UNATTENDED",
    acquisition_evidence: Mapping[str, Any],
    generated_at_utc: str,
    scan_code_digest: str,
    bar_slot: Mapping[str, Any],
    lane_profile: str,
    paper_route: _Decision11PaperRoute | None = None,
    one_minute_bar_slot: Mapping[str, Any] | None = None,
    mtf_bar_slots: Mapping[str, Mapping[str, Any]] | None = None,
    scan_clock_evidence: Mapping[str, Any] | None = None,
    trigger_evidence: Mapping[str, Any] | None = None,
    candidate: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Adapt a governed publisher.py Preview dict into a validated Decision-11 intake envelope.

    Preserves the exact six-part ``event_id`` and nested ``TvAlertV1`` ``payload`` wire so
    sender publication proof joins 1-to-1 to the first durable intake receipt.
    """
    if not isinstance(preview, Mapping):
        raise ValueError("preview must be a mapping from publisher.ranked_preview or manifest")
    wire = preview.get("payload")
    if not isinstance(wire, Mapping):
        raise ValueError("preview must contain nested governed TvAlertV1 payload mapping")
    wire_route = wire.get("venue_profile")
    eff_route = paper_route if paper_route is not None else wire_route
    if not isinstance(eff_route, str) or eff_route not in _PAPER_VENUE_PROFILES:
        raise ValueError(f"Unsupported or missing paper_route on preview wire: {eff_route!r}")
    if paper_route is not None and wire_route is not None and paper_route != wire_route:
        raise ValueError(
            f"paper_route {paper_route!r} disagrees with preview wire venue_profile {wire_route!r}"
        )
    raw_close_utc = preview.get("bar_close_utc")
    raw_close_ms = preview.get("bar_close_utc_ms")
    if isinstance(raw_close_utc, str) and isinstance(raw_close_ms, int):
        parsed_close = _rc._parse_utc_instant(raw_close_utc)
        if parsed_close is None or _rc._instant_us(parsed_close) // 1000 != raw_close_ms:
            raise ValueError("preview bar_close_utc disagrees with bar_close_utc_ms")

    eff_trigger: dict[str, Any] | None = (
        dict(trigger_evidence) if trigger_evidence is not None else None
    )
    if eff_trigger is None and isinstance(candidate, Mapping):
        extracted: dict[str, Any] = {}
        if isinstance(candidate.get("volume_breakpoint"), Mapping):
            extracted["volume_breakpoint"] = dict(candidate["volume_breakpoint"])
        if isinstance(candidate.get("reversal_convergence"), Mapping):
            extracted["reversal_convergence"] = dict(candidate["reversal_convergence"])
        if extracted:
            eff_trigger = extracted

    doc: dict[str, Any] = {
        "schema_version": DECISION11_INTAKE_SCHEMA_VERSION,
        "source_kind": source_kind,
        "transfer_mode": transfer_mode,
        "acquisition_evidence": dict(acquisition_evidence),
        "generated_at_utc": generated_at_utc,
        "scan_code_digest": scan_code_digest,
        "scan_id": _rc.build_scan_id(generated_at_utc, scan_code_digest),
        "symbol": preview.get("symbol"),
        "side": preview.get("side"),
        "event_disposition": preview.get("event_disposition"),
        "alert_type": preview.get("alert_type"),
        "bar_timeframe": preview.get("bar_timeframe"),
        "bar_close_utc_ms": raw_close_ms,
        "bar_slot": dict(bar_slot),
        "payload": dict(wire),
        "event_id": preview.get("event_id"),
        "paper_route": eff_route,
        "lane_profile": lane_profile,
        "paper_only": True,
        "live_execution_enabled": False,
    }
    if one_minute_bar_slot is not None:
        doc["one_minute_bar_slot"] = dict(one_minute_bar_slot)
    if mtf_bar_slots is not None:
        doc["mtf_bar_slots"] = {k: dict(v) for k, v in mtf_bar_slots.items()}
    if scan_clock_evidence is not None:
        doc["scan_clock_evidence"] = dict(scan_clock_evidence)
    if eff_trigger is not None:
        doc["trigger_evidence"] = eff_trigger

    validate_decision11_intake_envelope(doc)
    return doc


def validate_decision11_intake_envelope(
    payload: Mapping[str, Any],
) -> tuple[Decision11IntakeEnvelope, dict[str, Any], dict[str, Any] | None, str]:
    """Validate a Decision-11 intake envelope fail-closed; return (model, bar_eval, mtf, sha256)."""
    if not isinstance(payload, Mapping):
        raise ValueError("Decision-11 intake payload must be a mapping")
    raw_dict = dict(payload)
    _validate_strict_json_value(raw_dict, path="$", _in_decision11_payload=True)
    try:
        canonical_json = json.dumps(
            raw_dict,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
            default=_canonical_json_default,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Decision-11 intake payload must be strict finite JSON: {exc}") from exc
    refuse_live_endpoints(raw_dict)
    try:
        envelope = Decision11IntakeEnvelope.model_validate(raw_dict)
    except ValidationError as exc:
        raise ValueError(f"Invalid Decision-11 intake envelope: {exc}") from exc
    bar_eval, mtf_inventory = _evaluate_decision11_bar_finality(envelope)
    payload_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return envelope, bar_eval, mtf_inventory, payload_sha256


def resolve_decision11_intake_db_path(
    intake_db_path: Path | None = None,
    *,
    data_root: Path | None = None,
) -> Path:
    """Resolve isolated local DuckDB path for Decision-11 intake tables from TIER0_DATA_ROOT."""
    if intake_db_path is not None:
        return Path(intake_db_path)
    if data_root is not None:
        return Path(data_root) / "manifests" / DECISION11_INTAKE_DB_FILENAME
    env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if not env_root:
        raise ValueError(
            "Decision-11 local bridge intake requires explicit intake_db_path, data_root, "
            "or TIER0_DATA_ROOT to stay isolated from production DuckDB files"
        )
    return Path(env_root) / "manifests" / DECISION11_INTAKE_DB_FILENAME


def _format_calibration_status_by_side(calibration: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    sides = calibration["sides"]
    qualified_by_side = calibration["qualified_by_side"]
    abstain_by_side = calibration["abstain_by_side"]
    return {
        side: {
            "status": sides[side]["status"],
            "reason": sides[side]["reason"],
            "evidence_id": sides[side]["evidence_id"],
            "evidence_sha256": sides[side]["evidence_sha256"],
            "data_cutoff_date": sides[side]["data_cutoff_date"],
            "qualified_count": sides[side]["qualified_count"],
            "cohort_count": sides[side]["cohort_count"],
            "qualified": bool(qualified_by_side[side]),
            "abstain": bool(abstain_by_side[side]),
        }
        for side in _rc.CALIBRATION_SIDES
    }


def _receipt_tuple_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "event_id": str(row[0]),
        "payload_sha256": str(row[1]),
        "event_disposition": str(row[2]),
        "source_kind": str(row[3]),
        "transfer_mode": str(row[4]),
        "scan_id": str(row[5]),
        "symbol": str(row[6]),
        "side": str(row[7]),
        "alert_type": str(row[8]),
        "bar_timeframe": str(row[9]),
        "bar_close_utc_ms": int(row[10]),
        "paper_route": str(row[11]),
        "lane_profile": str(row[12]),
        "calibration_status_by_side": json.loads(str(row[13])),
        "actionable_preset_emitted": bool(row[14]),
        "received_at_utc": str(row[15]),
    }


def _attempt_tuple_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "attempt_seq": int(row[0]),
        "event_id": str(row[1]) if row[1] is not None else None,
        "payload_sha256": str(row[2]),
        "outcome": str(row[3]),
        "is_duplicate": bool(row[4]),
        "actionable_preset_emitted": bool(row[5]),
        "reason": str(row[6]) if row[6] is not None else None,
        "attempted_at_utc": str(row[7]),
    }


def load_decision11_intake_receipts(
    intake_db_path: Path | None = None,
    *,
    data_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Read back all durable tv_intake_receipts rows from a fresh read-only DuckDB connection."""
    db_path = resolve_decision11_intake_db_path(intake_db_path, data_root=data_root)
    if db_path.exists() or db_path.is_symlink() or any(anc.is_symlink() for anc in db_path.parents):
        _require_native_bridge_path(db_path)
    if not db_path.is_file():
        return []
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    with open_bounded_duckdb(db_path, read_only=True) as conn:
        tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tv_intake_receipts" not in tables:
            return []
        rows = conn.execute(
            "SELECT event_id, payload_sha256, event_disposition, source_kind, transfer_mode, "
            "scan_id, symbol, side, alert_type, bar_timeframe, bar_close_utc_ms, paper_route, "
            "lane_profile, calibration_status_by_side, actionable_preset_emitted, received_at_utc "
            "FROM tv_intake_receipts ORDER BY received_at_utc, event_id"
        ).fetchall()
    return [_receipt_tuple_to_dict(row) for row in rows]


def load_decision11_intake_attempts(
    intake_db_path: Path | None = None,
    *,
    data_root: Path | None = None,
) -> list[dict[str, Any]]:
    """Read back all durable tv_intake_attempts rows in append order from a fresh connection."""
    db_path = resolve_decision11_intake_db_path(intake_db_path, data_root=data_root)
    if db_path.exists() or db_path.is_symlink() or any(anc.is_symlink() for anc in db_path.parents):
        _require_native_bridge_path(db_path)
    if not db_path.is_file():
        return []
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    with open_bounded_duckdb(db_path, read_only=True) as conn:
        tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tv_intake_attempts" not in tables:
            return []
        rows = conn.execute(
            "SELECT attempt_seq, event_id, payload_sha256, outcome, is_duplicate, "
            "actionable_preset_emitted, reason, attempted_at_utc "
            "FROM tv_intake_attempts ORDER BY attempt_seq"
        ).fetchall()
    return [_attempt_tuple_to_dict(row) for row in rows]


def load_decision11_intake_state(
    intake_db_path: Path | None = None,
    *,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Read back both tv_intake_receipts and tv_intake_attempts from isolated local DuckDB."""
    db_path = resolve_decision11_intake_db_path(intake_db_path, data_root=data_root)
    return {
        "intake_db_path": str(db_path),
        "tv_intake_receipts": load_decision11_intake_receipts(db_path),
        "tv_intake_attempts": load_decision11_intake_attempts(db_path),
    }


def _evaluate_decision11_entry_eligibility(
    envelope: Decision11IntakeEnvelope,
    *,
    bar_eval: Mapping[str, Any],
    mtf_inventory: Mapping[str, Any] | None,
    calibration: Mapping[str, Any],
    cal_side: str,
    cached_gate_only: bool,
    shared_ranking_gate: Mapping[str, Any] | None = None,
    ranking_doc: Mapping[str, Any] | None = None,
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    expected_code_digest: str | None = None,
    release_dir: Path | None = None,
    scan_clock_evidence: Mapping[str, Any] | None = None,
    receiver_clock_evidence: Mapping[str, Any] | None = None,
    clock_offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None = None,
    explicit_relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
    candidate: Mapping[str, Any] | None = None,
    retained_acquisition_evidence: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, bool, str | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Evaluate all Decision-22 ENTRY predicates fail-closed against current receiver evidence."""
    expected_dir = _DECISION11_SIDE_TO_DIRECTION[envelope.side]
    side_cal = calibration["sides"][cal_side]
    governing_row: dict[str, Any] | None = None
    receipt_freshness: dict[str, Any] | None = None
    provenance_err = _verify_entry_bar_provenance(envelope, bar_eval, mtf_inventory)
    if provenance_err is not None:
        return DECISION11_OUTCOME_UNENTITLED_ENTRY, False, provenance_err, None, None
    if envelope.alert_type not in DECISION11_RECOGNIZED_ENTRY_ALERT_TYPES:
        return (
            DECISION11_OUTCOME_UNRECOGNIZED_ENTRY_TYPE,
            False,
            f"UNRECOGNIZED_ENTRY_ALERT_TYPE:{envelope.alert_type}",
            None,
            None,
        )
    effective_receiver_clock = receiver_clock_evidence
    if effective_receiver_clock is None:
        effective_receiver_clock = _rc.capture_observer_clock_evidence(
            observer_id="tv_decision11_intake_receiver"
        )
    (
        resolved_gate,
        governing_row,
        gate_outcome,
        gate_reason,
    ) = _resolve_and_verify_governing_ranking_gate(
        envelope,
        bar_eval=bar_eval,
        mtf_inventory=mtf_inventory,
        shared_ranking_gate=shared_ranking_gate,
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        standalone_ranking_doc=standalone_ranking_doc,
        expected_code_digest=expected_code_digest,
        release_dir=release_dir,
        receiver_clock_evidence=effective_receiver_clock,
        clock_offset_evidence=clock_offset_evidence,
        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
        bound_provenance=bound_provenance,
        calibration_pin=calibration_pin,
        calibration_raw_bytes=calibration_raw_bytes,
        calibration_expected_sha256=calibration_expected_sha256,
        calibration_expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
    )
    if gate_outcome is not None or resolved_gate is None or governing_row is None:
        if isinstance(resolved_gate, Mapping) and isinstance(
            resolved_gate.get("freshness_result"), Mapping
        ):
            receipt_freshness = dict(resolved_gate["freshness_result"])
        return (
            gate_outcome or DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            False,
            gate_reason or "GOVERNING_ROW_INELIGIBLE",
            governing_row,
            receipt_freshness,
        )
    held_evidence = _resolve_held_ranked_evidence(
        envelope,
        gate=resolved_gate,
        cached_gate_only=cached_gate_only,
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        standalone_ranking_doc=standalone_ranking_doc,
        candidate=candidate,
    )
    if held_evidence[1] is not None:
        return (
            held_evidence[1] or DECISION11_OUTCOME_GOVERNING_ROW_INELIGIBLE,
            False,
            held_evidence[2],
            governing_row,
            None,
        )
    binding_err = _verify_entry_retained_producer_binding(
        envelope,
        gate=resolved_gate,
        mtf_inventory=mtf_inventory,
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        candidate=candidate,
        retained_acquisition_evidence=retained_acquisition_evidence,
    )
    if binding_err is not None:
        return DECISION11_OUTCOME_UNENTITLED_ENTRY, False, binding_err, governing_row, None

    held_ranked_rows = held_evidence[0]
    receipt_freshness, fresh_err = _resolve_and_verify_receipt_freshness(
        envelope,
        bar_eval=bar_eval,
        mtf_inventory=mtf_inventory,
        scan_clock_evidence=scan_clock_evidence,
        ranking_doc=ranking_doc,
        movers_doc=movers_doc,
        governing_gate=resolved_gate,
        receiver_clock_evidence=effective_receiver_clock,
        cached_gate_only=cached_gate_only,
        clock_offset_evidence=clock_offset_evidence,
        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
        bound_provenance=bound_provenance,
        now_utc=now_utc,
    )
    gate_cal = resolved_gate.get("calibration")
    gate_cal_side = (
        gate_cal.get("sides", {}).get(cal_side)
        if isinstance(gate_cal, Mapping) and isinstance(gate_cal.get("sides"), Mapping)
        else None
    )
    gate_cal_conflict = isinstance(gate_cal_side, Mapping) and (
        gate_cal_side.get("status") == _rc.CALIBRATION_NOT_QUALIFIED
        or gate_cal_side.get("reason") == _rc.CALIBRATION_EVIDENCE_INVALID
    )
    if fresh_err is not None:
        return (
            DECISION11_OUTCOME_RECEIPT_FRESHNESS_FAILED,
            False,
            fresh_err,
            governing_row,
            receipt_freshness,
        )
    if side_cal["status"] != _rc.CALIBRATION_QUALIFIED or gate_cal_conflict:
        cal_reason = (
            side_cal["reason"]
            or calibration["reason"]
            or (gate_cal_side.get("reason") if isinstance(gate_cal_side, Mapping) else None)
            or "UNQUALIFIED"
        )
        return (
            DECISION11_OUTCOME_CALIBRATION_ABSTAIN,
            False,
            f"CALIBRATION_ABSTAIN:{cal_side}:{cal_reason}",
            governing_row,
            receipt_freshness,
        )
    if envelope.alert_type in DECISION11_MEGA_TREND_ENTRY_ALERT_TYPES:
        row_mtf = governing_row.get("mtf_inventory")
        row_unanimous = (
            governing_row.get("mega_trend_unanimous") is True
            and isinstance(row_mtf, Mapping)
            and row_mtf.get("can_emit_unanimity_entry") is True
            and row_mtf.get("direction") == expected_dir
        )
        gate_side_qualified = (
            isinstance(gate_cal_side, Mapping)
            and gate_cal_side.get("status") == _rc.CALIBRATION_QUALIFIED
        )
        row_entry_auth = governing_row.get("entry_authorized_by_side")
        row_entry_auth_ok = not gate_side_qualified or (
            isinstance(row_entry_auth, Mapping) and row_entry_auth.get(cal_side) is True
        )
        if (
            mtf_inventory is None
            or mtf_inventory["can_emit_unanimity_entry"] is not True
            or mtf_inventory["direction"] != expected_dir
            or not row_unanimous
            or not row_entry_auth_ok
        ):
            if mtf_inventory is None:
                u_reason = "ENTRY_REQUIRES_5OF5_MTF_UNANIMITY_INVENTORY"
            elif mtf_inventory["four_of_five_observed"] is True or (
                isinstance(row_mtf, Mapping) and row_mtf.get("four_of_five_observed") is True
            ):
                u_reason = "FOUR_OF_FIVE_NOT_ACTIONABLE"
            elif not row_unanimous or not row_entry_auth_ok:
                u_reason = (
                    f"GOVERNING_ROW_MTF_UNANIMITY_NOT_SATISFIED:"
                    f"symbol={envelope.symbol},side={cal_side}"
                )
            else:
                u_reason = (
                    "MTF_UNANIMITY_NOT_SATISFIED:"
                    f"aligned={mtf_inventory['aligned_intervals_count']},"
                    f"direction={mtf_inventory['direction']}"
                )
            return (
                DECISION11_OUTCOME_UNANIMITY_NOT_SATISFIED,
                False,
                u_reason,
                governing_row,
                receipt_freshness,
            )
        mega_err = _resolve_retained_entry_candidates(
            envelope,
            held_ranked_rows=held_ranked_rows,
            movers_doc=movers_doc,
            candidate=candidate,
            require_candidate=cached_gate_only,
        )[1]
        if mega_err is not None:
            return (
                DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
                False,
                mega_err,
                governing_row,
                receipt_freshness,
            )
        return DECISION11_OUTCOME_ACCEPTED, True, None, governing_row, receipt_freshness

    trigger_ok, trigger_err = _evaluate_non_mega_entry_trigger(
        envelope,
        held_ranked_rows=held_ranked_rows,
        movers_doc=movers_doc,
        candidate=candidate,
        require_candidate=cached_gate_only,
    )
    if not trigger_ok:
        return (
            DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED,
            False,
            trigger_err or f"ENTRY_TRIGGER_NOT_SATISFIED:{envelope.alert_type}",
            governing_row,
            receipt_freshness,
        )
    return DECISION11_OUTCOME_ACCEPTED, True, None, governing_row, receipt_freshness


def _recheck_decision11_duplicate_recovery_eligibility(
    payload: Mapping[str, Any],
    *,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
    shared_ranking_gate: Mapping[str, Any] | None = None,
    ranking_doc: Mapping[str, Any] | None = None,
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    expected_code_digest: str | None = None,
    release_dir: Path | None = None,
    scan_clock_evidence: Mapping[str, Any] | None = None,
    receiver_clock_evidence: Mapping[str, Any] | None = None,
    clock_offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None = None,
    explicit_relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    candidate: Mapping[str, Any] | None = None,
    retained_acquisition_evidence: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
    historical_replay: bool = False,
) -> tuple[bool, str, str | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Re-evaluate freshness & governing eligibility before staging a recovered duplicate."""
    eff_recv_clock = receiver_clock_evidence
    if eff_recv_clock is None and historical_replay:
        eff_recv_clock = _rc.capture_observer_clock_evidence(
            observer_id="tv_decision11_intake_receiver"
        )
    eff_now_utc = now_utc
    if eff_now_utc is None and historical_replay and isinstance(eff_recv_clock, Mapping):
        eff_now_utc = _rc._parse_utc_instant(eff_recv_clock.get("wall_utc"))
    try:
        envelope, bar_eval, mtf_inventory, _ = validate_decision11_intake_envelope(payload)
    except ValueError as exc:
        return False, DECISION11_OUTCOME_INVALID_ENVELOPE, str(exc), None, None
    if envelope.event_disposition != "ENTRY":
        return False, DECISION11_OUTCOME_INVALID_ENVELOPE, "DUPLICATE_NOT_ENTRY", None, None
    eff_ranking = ranking_doc
    if (
        eff_ranking is None
        and isinstance(movers_doc, Mapping)
        and isinstance(movers_doc.get("grand_market_ranking"), Mapping)
    ):
        eff_ranking = movers_doc["grand_market_ranking"]
    cached_gate_only = eff_ranking is None
    cal_side = _DECISION11_SIDE_TO_CALIBRATION_SIDE[envelope.side]
    calibration = _rc.evaluate_calibration_pin(
        calibration_pin,
        raw_bytes=calibration_raw_bytes,
        expected_sha256=calibration_expected_sha256,
        expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
        as_of_utc=envelope.generated_at_utc,
    )
    outcome, actionable, reason, gov_row, fresh = _evaluate_decision11_entry_eligibility(
        envelope,
        bar_eval=bar_eval,
        mtf_inventory=mtf_inventory,
        calibration=calibration,
        cal_side=cal_side,
        cached_gate_only=cached_gate_only,
        shared_ranking_gate=shared_ranking_gate,
        ranking_doc=eff_ranking,
        movers_doc=movers_doc,
        standalone_ranking_doc=standalone_ranking_doc,
        expected_code_digest=expected_code_digest,
        release_dir=release_dir,
        scan_clock_evidence=scan_clock_evidence,
        receiver_clock_evidence=eff_recv_clock,
        clock_offset_evidence=clock_offset_evidence,
        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
        bound_provenance=bound_provenance,
        calibration_pin=calibration_pin,
        calibration_raw_bytes=calibration_raw_bytes,
        calibration_expected_sha256=calibration_expected_sha256,
        calibration_expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
        candidate=candidate,
        retained_acquisition_evidence=retained_acquisition_evidence,
        now_utc=eff_now_utc,
    )
    return (
        outcome == DECISION11_OUTCOME_ACCEPTED and actionable,
        outcome,
        reason,
        gov_row,
        fresh,
    )


def ingest_decision11_intake_event(
    payload: Mapping[str, Any],
    *,
    intake_db_path: Path | None = None,
    data_root: Path | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_expected_sha256: str | None = None,
    calibration_expected_cohort_ids_by_side: Mapping[str, Sequence[str]] | None = None,
    shared_ranking_gate: Mapping[str, Any] | None = None,
    ranking_doc: Mapping[str, Any] | None = None,
    movers_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    expected_code_digest: str | None = None,
    release_dir: Path | None = None,
    scan_clock_evidence: Mapping[str, Any] | None = None,
    receiver_clock_evidence: Mapping[str, Any] | None = None,
    clock_offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None = None,
    explicit_relative_error_bound_us: int | None = None,
    bound_provenance: str | None = None,
    candidate: Mapping[str, Any] | None = None,
    watchlist_manifest: Mapping[str, Any] | None = None,
    retained_acquisition_evidence: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
    historical_replay: bool = False,
) -> dict[str, Any]:
    """Ingest one typed event through Decision-11 local bridge intake with durable receipts.

    Enforces strict Pydantic v2 permitted-source envelope validation, canonical BUY/SELL
    six-part event_id verification matching publisher.py, ranking_contract closed-bar finality
    and single-slot consistency, entitled ENTRY bar provenance and non-synthetic use-rights
    reference, governing shared ranking gate row consumption (eligible=True, disarmed=False,
    target bar CLOSED on the retained row), receipt-time clock freshness and closed-at-receipt
    verification, directional calibration pin evaluation (defaulting to abstention), scoped
    5-of-5 mega-trend unanimity vs type-specific non-mega trigger predicates, idempotent retry
    handling, fail-closed event_id conflict rejection, and zero actionable presets on
    DIAGNOSTIC or denied ENTRY.

    An ENTRY is decided against evidence the receiver holds independently of the incoming
    envelope: the governing scan (``ranking_doc``/``movers_doc`` or a precomputed
    ``shared_ranking_gate``), the retained producer clock (``scan_clock_evidence`` or the held
    documents' clock), the retained canonical ``candidate`` row (or the held documents' rows)
    and the retained producer use-rights reference (``retained_acquisition_evidence`` or the
    held documents and their bars). The incoming envelope's own clock, trigger and
    acquisition declarations are checked against that evidence and never stand in for it.

    Held documents are always re-evaluated. A precomputed ``shared_ranking_gate`` is used only
    with no held ranking, and only when produced by ``evaluate_decision11_governing_gate`` and
    bound to exactly the retained ``scan_clock_evidence``.
    """
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    db_path = resolve_decision11_intake_db_path(intake_db_path, data_root=data_root)
    _require_native_bridge_path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Held documents are always re-evaluated rather than trusting a cached gate. A held movers
    # manifest embeds the ranking the publisher reads, so it alone is re-evaluated too. Only
    # with no held ranking at all does a cached gate stand in, and then only when bound to its
    # exact producer observation.
    if (
        ranking_doc is None
        and isinstance(movers_doc, Mapping)
        and isinstance(movers_doc.get("grand_market_ranking"), Mapping)
    ):
        ranking_doc = movers_doc["grand_market_ranking"]
    cached_gate_only = ranking_doc is None

    effective_receiver_clock: Mapping[str, Any] | None = receiver_clock_evidence
    if effective_receiver_clock is None and historical_replay:
        effective_receiver_clock = _rc.capture_observer_clock_evidence(
            observer_id="tv_decision11_intake_receiver"
        )
    eff_now_utc = now_utc
    if eff_now_utc is None and historical_replay and isinstance(effective_receiver_clock, Mapping):
        eff_now_utc = _rc._parse_utc_instant(effective_receiver_clock.get("wall_utc"))
    ts_now = (eff_now_utc or datetime.now(UTC)).astimezone(UTC)
    now_iso = ts_now.isoformat()

    envelope: Decision11IntakeEnvelope | None = None
    bar_eval: dict[str, Any] | None = None
    mtf_inventory: dict[str, Any] | None = None
    invalid_reason: str | None = None
    event_id_for_attempt: str | None = None
    payload_sha256: str

    try:
        envelope, bar_eval, mtf_inventory, payload_sha256 = validate_decision11_intake_envelope(
            payload
        )
        event_id_for_attempt = envelope.event_id
    except ValueError as exc:
        invalid_reason = str(exc)
        payload_sha256 = _canonical_json_sha256(
            dict(payload) if isinstance(payload, Mapping) else payload
        )
        if isinstance(payload, Mapping):
            raw_eid = payload.get("event_id")
            if isinstance(raw_eid, str) and _is_valid_sha256_hex(raw_eid):
                event_id_for_attempt = raw_eid

    calibration: dict[str, Any] | None = None
    calibration_status_by_side: dict[str, dict[str, Any]] | None = None
    cal_side: str | None = None
    if envelope is not None:
        cal_side = _DECISION11_SIDE_TO_CALIBRATION_SIDE[envelope.side]
        calibration = _rc.evaluate_calibration_pin(
            calibration_pin,
            raw_bytes=calibration_raw_bytes,
            expected_sha256=calibration_expected_sha256,
            expected_cohort_ids_by_side=calibration_expected_cohort_ids_by_side,
            as_of_utc=envelope.generated_at_utc,
        )
        calibration_status_by_side = _format_calibration_status_by_side(calibration)

    outcome: str
    is_duplicate = False
    actionable_preset_emitted = False
    actionable_presets: list[dict[str, Any]] = []
    reason: str | None = None
    receipt_out: dict[str, Any] | None = None
    receipt_freshness: dict[str, Any] | None = None
    governing_row: dict[str, Any] | None = None

    with _staged_file_lock(db_path), open_bounded_duckdb(db_path) as conn:
        conn.execute(_DUCKDB_INTAKE_RECEIPTS_SCHEMA_SQL)
        conn.execute(_DUCKDB_INTAKE_ATTEMPTS_SCHEMA_SQL)
        conn.execute("BEGIN TRANSACTION")
        try:
            max_row = conn.execute(
                "SELECT COALESCE(MAX(attempt_seq), 0) FROM tv_intake_attempts"
            ).fetchone()
            attempt_seq = int(max_row[0]) + 1 if max_row and max_row[0] is not None else 1

            if (
                envelope is None
                or bar_eval is None
                or calibration is None
                or calibration_status_by_side is None
                or cal_side is None
            ):
                outcome = DECISION11_OUTCOME_INVALID_ENVELOPE
                reason = invalid_reason or "INVALID_ENVELOPE"
            else:
                existing_row = conn.execute(
                    "SELECT event_id, payload_sha256, event_disposition, source_kind, "
                    "transfer_mode, scan_id, symbol, side, alert_type, bar_timeframe, "
                    "bar_close_utc_ms, paper_route, lane_profile, calibration_status_by_side, "
                    "actionable_preset_emitted, received_at_utc "
                    "FROM tv_intake_receipts WHERE event_id = ?",
                    [envelope.event_id],
                ).fetchone()
                if existing_row is not None:
                    existing_receipt = _receipt_tuple_to_dict(existing_row)
                    receipt_out = existing_receipt
                    if existing_receipt["payload_sha256"] == payload_sha256:
                        outcome = DECISION11_OUTCOME_DUPLICATE
                        is_duplicate = True
                        reason = "IDEMPOTENT_RETRY_MATCHES_FIRST_RECEIPT"
                    else:
                        outcome = DECISION11_OUTCOME_ID_CONFLICT
                        reason = "EVENT_ID_CONFLICT_PAYLOAD_SHA256_MISMATCH"
                elif envelope.event_disposition == "DIAGNOSTIC":
                    outcome = DECISION11_OUTCOME_ACCEPTED
                    actionable_preset_emitted = False
                    receipt_tuple = (
                        envelope.event_id,
                        payload_sha256,
                        envelope.event_disposition,
                        envelope.source_kind,
                        envelope.transfer_mode,
                        envelope.scan_id,
                        envelope.symbol,
                        envelope.side,
                        envelope.alert_type,
                        envelope.bar_timeframe,
                        int(envelope.bar_close_utc_ms),
                        envelope.paper_route,
                        envelope.lane_profile,
                        json.dumps(calibration_status_by_side, sort_keys=True),
                        False,
                        now_iso,
                    )
                    conn.execute(_DUCKDB_INTAKE_RECEIPT_INSERT_SQL, list(receipt_tuple))
                    receipt_out = _receipt_tuple_to_dict(receipt_tuple)
                else:
                    (
                        outcome,
                        actionable_preset_emitted,
                        reason,
                        governing_row,
                        receipt_freshness,
                    ) = _evaluate_decision11_entry_eligibility(
                        envelope,
                        bar_eval=bar_eval,
                        mtf_inventory=mtf_inventory,
                        calibration=calibration,
                        cal_side=cal_side,
                        cached_gate_only=cached_gate_only,
                        shared_ranking_gate=shared_ranking_gate,
                        ranking_doc=ranking_doc,
                        movers_doc=movers_doc,
                        standalone_ranking_doc=standalone_ranking_doc,
                        expected_code_digest=expected_code_digest,
                        release_dir=release_dir,
                        scan_clock_evidence=scan_clock_evidence,
                        receiver_clock_evidence=effective_receiver_clock,
                        clock_offset_evidence=clock_offset_evidence,
                        explicit_relative_error_bound_us=explicit_relative_error_bound_us,
                        bound_provenance=bound_provenance,
                        calibration_pin=calibration_pin,
                        calibration_raw_bytes=calibration_raw_bytes,
                        calibration_expected_sha256=calibration_expected_sha256,
                        calibration_expected_cohort_ids_by_side=(
                            calibration_expected_cohort_ids_by_side
                        ),
                        candidate=candidate,
                        retained_acquisition_evidence=retained_acquisition_evidence,
                        now_utc=eff_now_utc,
                    )
                    if actionable_preset_emitted:
                        eff_wl_d11 = (
                            movers_doc
                            if movers_doc is not None
                            else (
                                watchlist_manifest
                                if watchlist_manifest is not None
                                else (
                                    {"entries": [dict(candidate)]}
                                    if isinstance(candidate, Mapping)
                                    else None
                                )
                            )
                        )
                        d11_now_ms = int(ts_now.timestamp() * 1000)
                        if payload.get("payload") is not None:
                            try:
                                _validate_decision11_staged_preset(
                                    dict(payload),
                                    watchlist_manifest=eff_wl_d11,
                                    now_ms=d11_now_ms,
                                )
                            except ValueError as exc_p:
                                actionable_preset_emitted = False
                                outcome = DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED
                                reason = f"DECISION11_PRESET_ELIGIBILITY_FAILED:{exc_p}"
                        elif envelope.event_disposition == "ENTRY" and envelope.side == "SELL":
                            try:
                                d11_venue = (
                                    "IBKR"
                                    if envelope.paper_route == "IBKR_PAPER_4002"
                                    else "ALPACA"
                                )
                                d11_wl_entry = _lookup_watchlist_entry(eff_wl_d11, envelope.symbol)
                                _check_non_live_short_borrow(
                                    envelope.symbol,
                                    venue=d11_venue,
                                    wl_entry=d11_wl_entry,
                                    now_ms=d11_now_ms,
                                    require_affirmative_borrow=True,
                                    watchlist_manifest=eff_wl_d11,
                                )
                            except ValueError as exc_p:
                                actionable_preset_emitted = False
                                outcome = DECISION11_OUTCOME_ENTRY_TRIGGER_NOT_SATISFIED
                                reason = f"DECISION11_PRESET_ELIGIBILITY_FAILED:{exc_p}"
                    if actionable_preset_emitted:
                        preset_record: dict[str, Any] = {
                            "schema_version": DECISION11_INTAKE_SCHEMA_VERSION,
                            "event_id": envelope.event_id,
                            "scan_id": envelope.scan_id,
                            "symbol": envelope.symbol,
                            "side": envelope.side,
                            "qty": 1,
                            "alert_type": envelope.alert_type,
                            "bar_timeframe": envelope.bar_timeframe,
                            "bar_close_utc_ms": int(envelope.bar_close_utc_ms),
                            "paper_route": envelope.paper_route,
                            "lane_profile": envelope.lane_profile,
                            "paper_only": True,
                            "semi_auto_confirmed": False,
                            "live_execution_enabled": False,
                            "received_at_utc": now_iso,
                        }
                        actionable_presets = [preset_record]
                        receipt_tuple = (
                            envelope.event_id,
                            payload_sha256,
                            envelope.event_disposition,
                            envelope.source_kind,
                            envelope.transfer_mode,
                            envelope.scan_id,
                            envelope.symbol,
                            envelope.side,
                            envelope.alert_type,
                            envelope.bar_timeframe,
                            int(envelope.bar_close_utc_ms),
                            envelope.paper_route,
                            envelope.lane_profile,
                            json.dumps(calibration_status_by_side, sort_keys=True),
                            True,
                            now_iso,
                        )
                        conn.execute(_DUCKDB_INTAKE_RECEIPT_INSERT_SQL, list(receipt_tuple))
                        receipt_out = _receipt_tuple_to_dict(receipt_tuple)

            conn.execute(
                _DUCKDB_INTAKE_ATTEMPT_INSERT_SQL,
                [
                    attempt_seq,
                    event_id_for_attempt,
                    payload_sha256,
                    outcome,
                    is_duplicate,
                    actionable_preset_emitted,
                    reason,
                    now_iso,
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            raise

    return {
        "schema_version": DECISION11_INTAKE_SCHEMA_VERSION,
        "ok": outcome in {DECISION11_OUTCOME_ACCEPTED, DECISION11_OUTCOME_DUPLICATE},
        "accepted": outcome == DECISION11_OUTCOME_ACCEPTED,
        "outcome": outcome,
        "is_duplicate": is_duplicate,
        "attempt_seq": attempt_seq,
        "event_id": event_id_for_attempt,
        "payload_sha256": payload_sha256,
        "event_disposition": envelope.event_disposition if envelope is not None else None,
        "source_kind": envelope.source_kind if envelope is not None else None,
        "transfer_mode": envelope.transfer_mode if envelope is not None else None,
        "scan_id": envelope.scan_id if envelope is not None else None,
        "symbol": envelope.symbol if envelope is not None else None,
        "side": envelope.side if envelope is not None else None,
        "calibration_side": cal_side,
        "paper_route": envelope.paper_route if envelope is not None else None,
        "lane_profile": envelope.lane_profile if envelope is not None else None,
        "paper_only": True,
        "live_execution_enabled": False,
        "calibration": calibration,
        "calibration_status_by_side": calibration_status_by_side,
        "abstain_by_side": (
            dict(calibration["abstain_by_side"])
            if calibration is not None
            else dict.fromkeys(_rc.CALIBRATION_SIDES, True)
        ),
        "bar_finality": bar_eval,
        "mtf_inventory": mtf_inventory,
        "receipt_freshness": receipt_freshness,
        "governing_row": governing_row,
        "actionable_preset_emitted": actionable_preset_emitted,
        "actionable_presets": actionable_presets,
        "reason": reason,
        "receipt": receipt_out,
        "intake_db_path": str(db_path),
        "attempted_at_utc": now_iso,
    }


def _resolve_default_lane_profile(paper_route: str) -> str:
    """Resolve the default authorized paper lane profile for a governed paper_route."""
    if paper_route == "IBKR_PAPER_4002":
        return "IBKR_DU_4002"
    if paper_route in {"ALPACA_PAPER_1000", "ALPACA_PAPER_200"}:
        return "ALPACA_PA1"
    raise ValueError(f"Unsupported paper_route for Decision-11 intake: {paper_route!r}")


def _read_regular_bytes_nofollow(path: Path, *, max_bytes: int = _MAX_JSON_PAYLOAD_BYTES) -> bytes:
    """Read a bounded regular file without following symlinks or Windows reparse points."""
    if not hasattr(os, "O_NOFOLLOW"):
        try:
            lst = os.lstat(os.fspath(path))
        except OSError as exc:
            raise ValueError(f"Missing or inaccessible file: {path}") from exc
        if not stat.S_ISREG(lst.st_mode) or (
            getattr(lst, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"Symlink or reparse file refused: {path}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise ValueError(f"Missing or symlinked file: {path}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Non-regular file refused: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds max {max_bytes} bytes: {path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"File exceeds max {max_bytes} bytes: {path}")
            return data
    finally:
        if fd >= 0:
            os.close(fd)


def _read_bounded_stdin_text(*, max_bytes: int = _MAX_JSON_PAYLOAD_BYTES) -> str:
    """Read UTF-8 text from sys.stdin in bounded chunks BEFORE buffering > max_bytes."""
    chunks: list[bytes] = []
    total = 0
    buf = getattr(sys.stdin, "buffer", None)
    if buf is not None:
        while True:
            part = buf.read(min(65536, max_bytes - total + 1))
            if not part:
                break
            total += len(part)
            if total > max_bytes:
                raise ValueError(f"JSON payload exceeds max {max_bytes} bytes")
            chunks.append(part)
        return b"".join(chunks).decode("utf-8")
    text_chunks: list[str] = []
    while True:
        part_s = sys.stdin.read(min(65536, max_bytes - total + 1))
        if not part_s:
            break
        total += len(part_s.encode("utf-8"))
        if total > max_bytes:
            raise ValueError(f"JSON payload exceeds max {max_bytes} bytes")
        text_chunks.append(part_s)
    return "".join(text_chunks)


def _extract_held_acquisition_evidence(
    *,
    source_kind: _Decision11SourceKind,
    movers_doc: Mapping[str, Any] | None,
    ranking_doc: Mapping[str, Any] | None,
    retained_acquisition_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble acquisition_evidence strictly from held producer documents (zero fabrication)."""
    docs = [d for d in (movers_doc, ranking_doc) if isinstance(d, Mapping)]
    market_data_feed: str | None = None
    feed_sources: list[str] | None = None
    universe_scanned: int | None = None
    entitlement_ref: str | None = None
    use_rights_ref: str | None = None
    if isinstance(retained_acquisition_evidence, Mapping):
        if isinstance(retained_acquisition_evidence.get("market_data_feed"), str):
            market_data_feed = retained_acquisition_evidence["market_data_feed"].strip() or None
        if isinstance(retained_acquisition_evidence.get("feed_sources"), list):
            cleaned = [
                str(s).strip()
                for s in retained_acquisition_evidence["feed_sources"]
                if str(s).strip()
            ]
            if cleaned:
                feed_sources = cleaned
        raw_u = retained_acquisition_evidence.get("universe_scanned")
        if type(raw_u) is int and raw_u >= 0:
            universe_scanned = raw_u
        if isinstance(retained_acquisition_evidence.get("entitlement_ref"), str):
            entitlement_ref = retained_acquisition_evidence["entitlement_ref"].strip() or None
        if isinstance(retained_acquisition_evidence.get("use_rights_ref"), str):
            use_rights_ref = retained_acquisition_evidence["use_rights_ref"].strip() or None
    for d in docs:
        if market_data_feed is None and isinstance(d.get("market_data_feed"), str):
            raw_feed = d["market_data_feed"].strip()
            if raw_feed:
                market_data_feed = raw_feed
        if feed_sources is None and isinstance(d.get("feed_sources"), list):
            cleaned = [str(s).strip() for s in d["feed_sources"] if str(s).strip()]
            if cleaned:
                feed_sources = cleaned
        if universe_scanned is None:
            raw_u = d.get("universe_scanned")
            if type(raw_u) is int and raw_u >= 0:
                universe_scanned = raw_u
            elif isinstance(d.get("full_market_sweep_summary"), Mapping):
                u2 = d["full_market_sweep_summary"].get("universe_scanned")
                if type(u2) is int and u2 >= 0:
                    universe_scanned = u2
        if entitlement_ref is None and isinstance(d.get("entitlement_ref"), str):
            entitlement_ref = d["entitlement_ref"].strip() or None
        if use_rights_ref is None and isinstance(d.get("use_rights_ref"), str):
            use_rights_ref = d["use_rights_ref"].strip() or None
        nested_acq = d.get("acquisition_evidence")
        if isinstance(nested_acq, Mapping):
            if market_data_feed is None and isinstance(nested_acq.get("market_data_feed"), str):
                market_data_feed = nested_acq["market_data_feed"].strip() or None
            if feed_sources is None and isinstance(nested_acq.get("feed_sources"), list):
                cleaned = [str(s).strip() for s in nested_acq["feed_sources"] if str(s).strip()]
                if cleaned:
                    feed_sources = cleaned
            if entitlement_ref is None and isinstance(nested_acq.get("entitlement_ref"), str):
                entitlement_ref = nested_acq["entitlement_ref"].strip() or None
            if use_rights_ref is None and isinstance(nested_acq.get("use_rights_ref"), str):
                use_rights_ref = nested_acq["use_rights_ref"].strip() or None
    if not market_data_feed or not feed_sources:
        raise ValueError(
            "Held scan documents must declare non-empty market_data_feed and feed_sources "
            "for Decision-11 intake"
        )
    entitled_present = source_kind == "LICENSED_LOCAL" and (
        entitlement_ref is not None or use_rights_ref is not None
    )
    out: dict[str, Any] = {
        "market_data_feed": market_data_feed,
        "feed_sources": feed_sources,
        "entitled_source_present": entitled_present,
    }
    if entitlement_ref is not None:
        out["entitlement_ref"] = entitlement_ref
    if use_rights_ref is not None:
        out["use_rights_ref"] = use_rights_ref
    if universe_scanned is not None:
        out["universe_scanned"] = universe_scanned
    return out


def _validate_decision11_staged_preset(
    envelope: Mapping[str, Any],
    *,
    watchlist_manifest: Mapping[str, Any] | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Validate a prospective Decision-11 ENTRY wire before committing acceptance or staging."""
    raw_wire = envelope.get("payload")
    if not isinstance(raw_wire, Mapping):
        raise ValueError("Decision-11 ENTRY requires nested governed TvAlertV1 payload")
    paper_route = str(envelope.get("paper_route") or "")
    expected_venue = "IBKR" if paper_route == "IBKR_PAPER_4002" else "ALPACA"
    wire_bound = dict(raw_wire)
    if (
        wire_bound.get("venue_profile") is not None
        and wire_bound.get("venue_profile") != paper_route
    ):
        raise ValueError(
            f"Decision-11 payload venue_profile {wire_bound.get('venue_profile')!r} "
            f"disagrees with paper_route {paper_route!r}"
        )
    if paper_route:
        wire_bound["venue_profile"] = paper_route
    preset = validate_tv_alert_payload(
        wire_bound,
        watchlist_manifest=watchlist_manifest,
        venue=expected_venue,
        live_intake=False,
        require_affirmative_borrow=True,
        now_ms=now_ms,
    )
    if (
        type(preset.get("qty")) is not int
        or preset.get("qty") != 1
        or preset.get("semi_auto_confirmed") is not False
    ):
        raise ValueError(
            "Decision-11 staged preset must enforce qty=1 and semi_auto_confirmed=False"
        )
    if preset.get("live_execution_enabled") is True:
        raise ValueError("Decision-11 staged preset must never enable live execution")
    return preset


def _assert_regular_if_present(path: Path, *, label: str) -> bool:
    """Return True if path exists as a regular non-symlink/non-reparse file, False if absent."""
    try:
        lst = os.lstat(os.fspath(path))
    except FileNotFoundError:
        return False
    file_attrs = getattr(lst, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode) or (file_attrs & reparse_flag):
        raise ValueError(f"Refusing non-regular or symlink {label}: {path}")
    return True


_DUCKDB_PENDING_PUBLICATIONS_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS tv_staged_pending_publications ("
    "alert_id VARCHAR PRIMARY KEY, "
    "started_at_utc VARCHAR NOT NULL"
    ")"
)


def _load_audit_staged_state_full(
    audit_db: Path,
) -> tuple[set[str], set[str], dict[str, str], set[str]]:
    """Read active, archived, pending(with digest), & EXECUTED_ARCHIVED alert_ids from DuckDB."""
    if not _assert_regular_if_present(audit_db, label="TV audit DuckDB"):
        return set(), set(), {}, set()
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    active_ids: set[str] = set()
    archived_ids: set[str] = set()
    pending_digests: dict[str, str] = {}
    executed_archived_ids: set[str] = set()
    with open_bounded_duckdb(audit_db, read_only=True) as conn:
        tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tv_staged_presets" in tables:
            cols = {str(r[0]) for r in conn.execute("DESCRIBE tv_staged_presets").fetchall()}
            if "status" in cols:
                rows = conn.execute(
                    "SELECT alert_id, COALESCE(status, 'ACTIVE_STAGED') FROM tv_staged_presets"
                ).fetchall()
                for row in rows:
                    if not row or not row[0]:
                        continue
                    aid = str(row[0]).strip()
                    st_val = str(row[1])
                    if st_val == "ACTIVE_STAGED":
                        active_ids.add(aid)
                    else:
                        archived_ids.add(aid)
                        if st_val == "EXECUTED_ARCHIVED":
                            executed_archived_ids.add(aid.lower())
            else:
                rows = conn.execute("SELECT alert_id FROM tv_staged_presets").fetchall()
                active_ids = {str(row[0]).strip() for row in rows if row and row[0]}
        if "tv_staged_pending_publications" in tables:
            pcols = {
                str(r[0])
                for r in conn.execute("DESCRIBE tv_staged_pending_publications").fetchall()
            }
            if "content_sha256" in pcols:
                prows = conn.execute(
                    "SELECT alert_id, COALESCE(content_sha256, '') "
                    "FROM tv_staged_pending_publications"
                ).fetchall()
                pending_digests = {
                    str(row[0]).strip(): str(row[1] or "").strip()
                    for row in prows
                    if row and row[0]
                }
            else:
                prows = conn.execute(
                    "SELECT alert_id FROM tv_staged_pending_publications"
                ).fetchall()
                pending_digests = {str(row[0]).strip(): "" for row in prows if row and row[0]}
    return active_ids, archived_ids, pending_digests, executed_archived_ids


def _load_audit_staged_state(audit_db: Path) -> tuple[set[str], set[str], set[str]]:
    """Backward-compatible 3-tuple wrapper returning active, archived, and pending IDs."""
    active_ids, archived_ids, pending_digests, _ = _load_audit_staged_state_full(audit_db)
    return active_ids, archived_ids, set(pending_digests.keys())


def _load_audit_staged_alert_ids(audit_db: Path) -> set[str]:
    """Read completed/archived audited alert_ids from TV DuckDB fail-closed."""
    active_ids, archived_ids, pending_ids = _load_audit_staged_state(audit_db)
    return archived_ids | (active_ids - pending_ids)


def _mark_staged_publications_pending(
    audit_db: Path, alert_ids: Sequence[str] | Mapping[str, str]
) -> None:
    """Persist durable pending-publication markers + digests before DuckDB/JSON replacement."""
    if not alert_ids:
        return
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    if isinstance(alert_ids, Mapping):
        items_p = [(str(k).strip().lower(), str(v or "")) for k, v in alert_ids.items()]
    else:
        items_p = [(str(a).strip().lower(), "") for a in alert_ids]
    audit_db.parent.mkdir(parents=True, exist_ok=True)
    _assert_regular_if_present(audit_db, label="TV audit DuckDB")
    now_iso = datetime.now(UTC).isoformat()
    with _staged_path_rlock_only(audit_db), open_bounded_duckdb(audit_db) as conn:
        conn.execute(_DUCKDB_PENDING_PUBLICATIONS_SCHEMA_SQL)
        conn.execute(
            "ALTER TABLE tv_staged_pending_publications "
            "ADD COLUMN IF NOT EXISTS content_sha256 VARCHAR"
        )
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.executemany(
                "INSERT OR REPLACE INTO tv_staged_pending_publications "
                "(alert_id, started_at_utc, content_sha256) VALUES (?, ?, ?)",
                [(aid, now_iso, dig) for aid, dig in items_p],
            )
            conn.execute("COMMIT")
        except Exception:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            raise


def _clear_staged_publications_pending(audit_db: Path, alert_ids: Sequence[str]) -> None:
    """Clear durable pending-publication markers strictly after audit, Parquet & JSON commit."""
    if not alert_ids or not _assert_regular_if_present(audit_db, label="TV audit DuckDB"):
        return
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    with open_bounded_duckdb(audit_db) as conn:
        tables = {str(r[0]) for r in conn.execute("SHOW TABLES").fetchall()}
        if "tv_staged_pending_publications" not in tables:
            return
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.executemany(
                "DELETE FROM tv_staged_pending_publications WHERE alert_id = ?",
                [(aid,) for aid in alert_ids],
            )
            conn.execute("COMMIT")
        except Exception:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            raise


def _stage_validated_decision11_batch(
    items: Sequence[tuple[dict[str, Any], Mapping[str, Any]]],
    *,
    staged_path: Path,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Atomically commit validated Decision-11 ENTRY presets under one staging lock.

    Existing staged JSON and TV audit DuckDB are always checked inside ``_staged_file_lock``
    fail-closed for every pending item (both newly accepted and duplicate-recovery) so delayed
    concurrent writers or retries can never resurrect or overwrite archived/pruned presets, while
    publications interrupted between DuckDB commit, Parquet export, and staged JSON replacement
    remain recoverable via ``tv_staged_pending_publications``.
    """
    if not items:
        return []
    _require_native_bridge_path(staged_path)
    audit_db = _resolve_tv_audit_duckdb_path(staged_path)
    _require_native_bridge_path(audit_db)
    prepared_items: list[tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]] = []
    eff_manifest_dir = (
        staged_path.parent.parent
        if staged_path.parent.name == "tv_sota_pack"
        else staged_path.parent
    )
    for res, preset in items:
        aid = str(preset.get("alert_id") or "").strip().lower()
        if not aid or not _HEX_ALERT_ID_RE.fullmatch(aid):
            raise ValueError("Staged preset must carry a stable non-empty alert_id")
        p_norm = dict(preset)
        p_norm["alert_id"] = aid
        _validate_strict_json_value(p_norm, path=f"$.preset[{aid}]")
        contract = extract_active_preset_contract(p_norm, input_form="tv_decision11_intake")
        prepared_items.append((res, aid, p_norm, contract))

    staged_results: list[tuple[dict[str, Any], dict[str, Any]]] = []
    with _staged_file_lock(staged_path):
        merged_presets, merged_contracts = _load_and_validate_existing_staged_store(staged_path)

        (
            active_audit_ids,
            archived_audit_ids,
            pending_digests,
            executed_archived_ids,
        ) = _load_audit_staged_state_full(audit_db)
        exec_evidence_ids = _collect_executed_tv_alert_ids(eff_manifest_dir)
        executed_all = executed_archived_ids | exec_evidence_ids
        archived_low = {a.lower() for a in archived_audit_ids}
        active_low = {a.lower() for a in active_audit_ids}
        pend_low = {k.lower(): v for k, v in pending_digests.items()}
        for stale_a in list(merged_presets):
            stale_fam = _preset_alert_id_family(merged_presets[stale_a]) | {stale_a.lower()}
            if stale_fam & executed_all or stale_fam & archived_low:
                merged_presets.pop(stale_a, None)
                merged_contracts.pop(stale_a, None)

        stale_pending: list[str] = []
        matched_pending: set[str] = set()
        for p_aid, p_digest in pend_low.items():
            matched_row = next(
                (
                    row
                    for ek, row in merged_presets.items()
                    if ek.lower() == p_aid or p_aid in _preset_alert_id_family(row)
                ),
                None,
            )
            if p_aid in archived_low or (
                matched_row is not None
                and bool(p_digest)
                and _preset_pending_content_sha256(matched_row) == p_digest
            ):
                stale_pending.append(p_aid)
                matched_pending.add(p_aid)
        if stale_pending:
            _clear_staged_publications_pending(audit_db, sorted(stale_pending))

        pending_pub_ids = set(pend_low.keys()) - matched_pending
        staged_matching_fams: set[str] = set()
        for k_m, r_m in merged_presets.items():
            if k_m.lower() not in pending_pub_ids:
                staged_matching_fams |= _preset_alert_id_family(r_m) | {k_m.lower()}
        ever_staged: set[str] = (
            staged_matching_fams | archived_low | executed_all | (active_low - pending_pub_ids)
        )

        to_stage: list[tuple[dict[str, Any], str, dict[str, Any], dict[str, Any]]] = []
        for res, aid, p_dict, contract in prepared_items:
            aid_fam = _preset_alert_id_family(p_dict) | {aid.lower()}
            if aid in ever_staged:
                continue
            if aid_fam & executed_all:
                raise ValueError(f"Refused reactivation of EXECUTED_ARCHIVED alert_id {aid}")
            if aid_fam & ever_staged:
                continue
            pend_hit = next((pk for pk in aid_fam if pk in pending_pub_ids), None)
            if pend_hit is not None:
                exp_dig = pend_low.get(pend_hit, "")
                if not exp_dig or _preset_pending_content_sha256(p_dict) != exp_dig:
                    raise ValueError(
                        f"Pending Decision-11 recovery digest mismatch for alert_id {aid}"
                    )
                pending_pub_ids.discard(pend_hit)
            to_stage.append((res, aid, p_dict, contract))
            ever_staged.update(aid_fam)

        if not to_stage:
            return []

        for _, aid, p_dict, contract in to_stage:
            merged_presets[aid] = p_dict
            merged_contracts[aid] = contract

        merged_doc = {
            "schema_version": "tier0.staged-tv-presets.v1",
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "paper_only": True,
            "semi_auto_confirmed": False,
            "live_execution_enabled": False,
            "presets": list(merged_presets.values()),
            "preset_contracts_by_alert_id": merged_contracts,
        }
        rendered_json = _render_strict_json_text(merged_doc)

        batch_digests = {
            aid: _preset_pending_content_sha256(p_dict) for _, aid, p_dict, _ in to_stage
        }
        batch_aids = list(batch_digests.keys())
        # Durable two-phase commit: record pending intent + digest, commit DuckDB + Parquet,
        # atomically replace staged JSON, then clear pending intent strictly after all succeed.
        _mark_staged_publications_pending(audit_db, batch_digests)
        persist_tv_presets_duckdb(
            audit_db,
            [p_dict for _, _, p_dict, _ in to_stage],
            source="tv_decision11_intake",
            status="ACTIVE_STAGED",
            input_form="tv_decision11_intake",
        )
        _atomic_write_json(staged_path, merged_doc, pre_rendered_text=rendered_json)
        _clear_staged_publications_pending(audit_db, batch_aids)
        for res, _, p_dict, _ in to_stage:
            res["staged_alert_id"] = p_dict["alert_id"]
            staged_results.append((res, p_dict))
    return staged_results


def _verify_alert_manifest_receipt(
    receipt_path: Path,
    raw_bytes: bytes,
    *,
    expected_companion_published_at_utc: str | None = None,
    expected_publisher_code_digest: str | None = None,
) -> dict[str, Any]:
    """Verify publisher alert manifest bytes via publisher.verify_alert_bytes() fail-closed."""
    from tier0_sota.tv import publisher as tv_publisher

    receipt_bytes = _read_regular_bytes_nofollow(receipt_path)
    tv_publisher.verify_alert_bytes(
        raw_bytes,
        receipt_bytes,
        expected_companion_published_at_utc=expected_companion_published_at_utc,
        expected_publisher_code_digest=expected_publisher_code_digest,
    )
    parsed = _loads_strict_json(
        raw_bytes.decode("utf-8"),
        preserve_decimal_floats=False,
        exact_decision11_payload=True,
    )
    if not isinstance(parsed, dict):
        raise ValueError("Verified alert manifest must be a JSON object")
    return parsed


def ingest_decision11_publisher_manifest(
    alert_manifest_path: Path,
    *,
    receipt_path: Path | None = None,
    expected_companion_published_at_utc: str | None = None,
    expected_publisher_code_digest: str | None = None,
    movers_path: Path | None = None,
    movers_doc: Mapping[str, Any] | None = None,
    movers_sha256: str | None = None,
    ranking_path: Path | None = None,
    ranking_doc: Mapping[str, Any] | None = None,
    standalone_ranking_doc: Mapping[str, Any] | None = None,
    standalone_ranking_sha256: str | None = None,
    calibration_pin_path: Path | None = None,
    calibration_pin: Mapping[str, Any] | None = None,
    calibration_raw_bytes: bytes | None = None,
    calibration_sha256: str | None = None,
    release_dir: Path | None = None,
    intake_db_path: Path | None = None,
    data_root: Path | None = None,
    staged_path: Path | None = None,
    source_kind: _Decision11SourceKind = "LICENSED_LOCAL",
    transfer_mode: _Decision11TransferMode = "UNATTENDED",
    lane_profile: str | None = None,
    retained_acquisition_evidence: Mapping[str, Any] | None = None,
    receiver_clock_evidence: Mapping[str, Any] | None = None,
    clock_offset_evidence: _rc.ClockOffsetEvidence | Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
    historical_replay: bool = False,
) -> dict[str, Any]:
    """Fail-closed intake from a receipted publisher alert manifest into Decision-11 & staged JSON.

    Verifies the publisher alert manifest against its pinned companion receipt, enforces held
    artifact hash parity (movers, standalone ranking, per-side calibration evidence_sha256),
    pre-validates every prospective ENTRY preset before committing DuckDB receipts, reconciles
    never-staged crash-interrupted duplicates without resurrecting archived/executed presets,
    and atomically publishes the staged batch only when zero entries fail.
    """
    if source_kind not in ("LICENSED_LOCAL", "ORIGINAL_SYNTHETIC"):
        raise ValueError(
            f"Decision-11 publisher intake allows only LICENSED_LOCAL or ORIGINAL_SYNTHETIC, "
            f"got {source_kind!r}"
        )
    _require_native_bridge_path(alert_manifest_path)
    raw_bytes = _read_regular_bytes_nofollow(alert_manifest_path)
    eff_receipt_path = receipt_path or alert_manifest_path.with_name(
        alert_manifest_path.name + ".receipt.json"
    )
    _require_native_bridge_path(eff_receipt_path)
    manifest = _verify_alert_manifest_receipt(
        eff_receipt_path,
        raw_bytes,
        expected_companion_published_at_utc=expected_companion_published_at_utc,
        expected_publisher_code_digest=expected_publisher_code_digest,
    )
    source_scan = manifest["source_scan"]
    if source_scan.get("unavailable_reason") is not None:
        raise ValueError(
            f"Refusing Decision-11 intake for unavailable publication: "
            f"{source_scan.get('unavailable_reason')}"
        )

    db_path = resolve_decision11_intake_db_path(intake_db_path, data_root=data_root)
    _require_native_bridge_path(db_path)
    if staged_path is not None:
        _require_native_bridge_path(staged_path)
    eff_movers = movers_doc
    eff_movers_sha = movers_sha256
    if eff_movers is None and movers_path is not None:
        _require_native_bridge_path(movers_path)
        m_bytes = _read_regular_bytes_nofollow(movers_path)
        eff_movers_sha = hashlib.sha256(m_bytes).hexdigest()
        loaded_m = _loads_strict_json(m_bytes.decode("utf-8"), preserve_decimal_floats=False)
        if not isinstance(loaded_m, Mapping):
            raise ValueError("Held movers manifest must be a JSON object")
        eff_movers = loaded_m
    expected_movers_sha = source_scan.get("source_file_sha256")
    if (
        not isinstance(eff_movers, Mapping)
        or not isinstance(expected_movers_sha, str)
        or not expected_movers_sha
        or eff_movers_sha != expected_movers_sha
    ):
        raise ValueError("Held movers artifact and matching source_file_sha256 required")

    # Embedded movers.grand_market_ranking is ALWAYS governing when present so a standalone
    # ranking file cannot shadow embedded disarms or eligibility.
    eff_standalone_ranking = standalone_ranking_doc
    eff_standalone_sha = standalone_ranking_sha256
    if ranking_path is not None:
        _require_native_bridge_path(ranking_path)
        r_bytes = _read_regular_bytes_nofollow(ranking_path)
        eff_standalone_sha = hashlib.sha256(r_bytes).hexdigest()
        loaded_r = _loads_strict_json(r_bytes.decode("utf-8"), preserve_decimal_floats=False)
        if not isinstance(loaded_r, Mapping):
            raise ValueError("Held ranking manifest must be a JSON object")
        eff_standalone_ranking = loaded_r
    expected_ranking_sha = source_scan.get("ranking_file_sha256")
    if expected_ranking_sha is not None and (
        not isinstance(eff_standalone_ranking, Mapping)
        or eff_standalone_sha != expected_ranking_sha
    ):
        raise ValueError(
            "Held standalone ranking artifact and matching SHA-256 required against "
            "ranking_file_sha256"
        )

    embedded_ranking = (
        eff_movers["grand_market_ranking"]
        if isinstance(eff_movers, Mapping)
        and isinstance(eff_movers.get("grand_market_ranking"), Mapping)
        else None
    )
    eff_ranking = embedded_ranking if embedded_ranking is not None else ranking_doc
    if eff_ranking is None:
        eff_ranking = eff_standalone_ranking

    eff_cal_pin = calibration_pin
    eff_cal_bytes = calibration_raw_bytes
    if eff_cal_bytes is None and calibration_pin_path is not None:
        _require_native_bridge_path(calibration_pin_path)
        eff_cal_bytes = _read_regular_bytes_nofollow(calibration_pin_path)
        loaded_cal = _loads_strict_json(
            eff_cal_bytes.decode("utf-8"), preserve_decimal_floats=False
        )
        if not isinstance(loaded_cal, Mapping):
            raise ValueError("Calibration pin artifact must be a JSON object")
        eff_cal_pin = loaded_cal
    pub_cal = manifest.get("calibration")
    pub_cal_shas: set[str] = set()
    if isinstance(pub_cal, Mapping):
        for side_key in ("LONG", "SHORT"):
            side_obj = pub_cal.get(side_key)
            if isinstance(side_obj, Mapping) and isinstance(side_obj.get("evidence_sha256"), str):
                pub_cal_shas.add(side_obj["evidence_sha256"])
    if pub_cal_shas:
        if len(pub_cal_shas) != 1 or eff_cal_bytes is None:
            raise ValueError("Held calibration pin bytes missing or ambiguous against manifest")
        expected_cal_sha = next(iter(pub_cal_shas))
        actual_cal_sha = hashlib.sha256(eff_cal_bytes).hexdigest()
        if actual_cal_sha != expected_cal_sha:
            raise ValueError("Held calibration pin SHA-256 does not match published manifest")
        if calibration_sha256 is not None and calibration_sha256 != expected_cal_sha:
            raise ValueError("Supplied calibration_sha256 does not match published manifest")

    pub_meta = manifest.get("publication")
    if isinstance(pub_meta, Mapping) or not manifest["alerts"]:
        if not isinstance(pub_meta, Mapping):
            raise ValueError("Zero-alert publisher manifest missing publication metadata")
        pub_at_raw = pub_meta.get("published_at_utc")
        max_age = pub_meta.get("max_age_secs")
        if not isinstance(pub_at_raw, str) or type(max_age) is not int or max_age <= 0:
            raise ValueError(
                "Publisher manifest missing publication.published_at_utc or max_age_secs"
            )
        pub_dt = _rc._parse_utc_instant(pub_at_raw)
        if pub_dt is None:
            raise ValueError(
                f"Publisher published_at_utc must be valid UTC ISO-8601: {pub_at_raw!r}"
            )
        scan_clock_z: Mapping[str, Any] | None = None
        for doc in (eff_ranking, eff_movers):
            if isinstance(doc, Mapping) and doc.get("scan_clock_evidence") is not None:
                sc = doc.get("scan_clock_evidence")
                if not isinstance(sc, Mapping):
                    raise ValueError("Held scan_clock_evidence must be a mapping")
                if scan_clock_z is None:
                    scan_clock_z = sc
                elif not _rc._json_strict_equal(scan_clock_z, sc):
                    raise ValueError("Conflicting scan_clock_evidence in held scan documents")
        if scan_clock_z is None or _contains_prohibited_origin_mark(scan_clock_z):
            raise ValueError("Publisher manifest requires valid held scan_clock_evidence")
        gen_at_z = source_scan.get("scan_generated_at_utc")
        scan_digest_z = source_scan.get("scan_code_digest")
        if not isinstance(gen_at_z, str) or not isinstance(scan_digest_z, str):
            raise ValueError(
                "Publisher manifest missing source_scan.scan_generated_at_utc or scan_code_digest"
            )
        scan_gen_dt_z = _rc._parse_utc_instant(gen_at_z)
        clock_gen_dt_z = _rc._parse_utc_instant(scan_clock_z.get("generated_at_utc"))
        if (
            scan_gen_dt_z is None
            or clock_gen_dt_z is None
            or clock_gen_dt_z != scan_gen_dt_z
            or scan_clock_z.get(_rc.SCAN_CODE_DIGEST_FIELD) != scan_digest_z
        ):
            raise ValueError(
                "Held scan_clock_evidence does not match source_scan digest or timestamp"
            )
        eff_recv_clock_z = receiver_clock_evidence
        if eff_recv_clock_z is None:
            eff_recv_clock_z = _rc.capture_observer_clock_evidence(
                observer_id="tv_decision11_intake_receiver"
            )
        elif not isinstance(eff_recv_clock_z, Mapping) or _contains_prohibited_origin_mark(
            eff_recv_clock_z
        ):
            raise ValueError("Invalid or prohibited receiver_clock_evidence on intake")
        recv_wall_dt = _rc._parse_utc_instant(eff_recv_clock_z.get("wall_utc"))
        if recv_wall_dt is None:
            raise ValueError("Receiver_clock_evidence missing valid UTC wall_utc")
        eff_now_z = (
            recv_wall_dt
            if (now_utc is None and historical_replay)
            else (now_utc or datetime.now(UTC)).astimezone(UTC)
        )
        if recv_wall_dt > eff_now_z:
            raise ValueError("Future receiver_clock_evidence rejected on intake")
        if clock_gen_dt_z > pub_dt or pub_dt > recv_wall_dt or recv_wall_dt > eff_now_z:
            raise ValueError(
                "Publication causal clock order violated (require scan <= pub <= recv <= now)"
            )
        if (eff_now_z - recv_wall_dt).total_seconds() > _rc.SOURCE_FRESHNESS_CEILING_SECONDS:
            raise ValueError("Stale receiver clock evidence rejected")
        fresh_z = _rc.evaluate_clock_freshness(
            scan_clock_z,
            eff_recv_clock_z,
            ceiling_seconds=_rc.SOURCE_FRESHNESS_CEILING_SECONDS,
            offset_evidence=clock_offset_evidence,
        )
        lower_z = fresh_z.get("lower_bound_us")
        upper_z = fresh_z.get("upper_bound_us")
        if (
            not fresh_z.get("available")
            or (isinstance(lower_z, int) and lower_z < 0)
            or (isinstance(upper_z, int) and upper_z >= _rc.SOURCE_FRESHNESS_CEILING_US)
        ):
            raise ValueError(
                f"Publication failed shared freshness evaluation: {fresh_z.get('verdict')}"
            )
        age_z = (eff_now_z - pub_dt).total_seconds()
        if age_z < 0.0 or age_z > float(max_age):
            raise ValueError(f"Stale or future publication (age_secs={age_z:.2f}s, max={max_age}s)")

    raw_alerts = manifest["alerts"]
    if not raw_alerts:
        return {
            "schema_version": DECISION11_INTAKE_SCHEMA_VERSION,
            "ok": True,
            "source_kind": source_kind,
            "ingested_count": 0,
            "accepted_count": 0,
            "duplicate_count": 0,
            "rejected_count": 0,
            "staged_count": 0,
            "paper_only": True,
            "semi_auto_confirmed": False,
            "live_execution_enabled": False,
            "qty": 1,
            "intake_db_path": str(db_path),
            "staged_path": str(staged_path) if staged_path is not None else None,
            "results": [],
        }

    gen_at = source_scan.get("scan_generated_at_utc")
    scan_digest = source_scan.get("scan_code_digest")
    if not isinstance(gen_at, str) or not isinstance(scan_digest, str):
        raise ValueError(
            "Publisher alert manifest missing scan_generated_at_utc or scan_code_digest"
        )

    scan_clock: Mapping[str, Any] | None = None
    for doc in (eff_ranking, eff_movers):
        if isinstance(doc, Mapping) and isinstance(doc.get("scan_clock_evidence"), Mapping):
            scan_clock = doc["scan_clock_evidence"]
            break

    acq = _extract_held_acquisition_evidence(
        source_kind=source_kind,
        movers_doc=eff_movers,
        ranking_doc=eff_ranking,
        retained_acquisition_evidence=retained_acquisition_evidence,
    )
    eff_retained_acq: Mapping[str, Any] | None = (
        acq if isinstance(retained_acquisition_evidence, Mapping) else None
    )

    # Phase 1: Validate every preview & prospective ENTRY preset BEFORE committing any receipt.
    prepared: list[tuple[dict[str, Any], Mapping[str, Any], dict[str, Any] | None]] = []
    for preview in raw_alerts:
        if not isinstance(preview, Mapping):
            raise ValueError("Alert manifest entry must be a JSON object")
        sym = str(preview.get("symbol") or "").strip().upper()
        matched = _collect_symbol_candidates_from_scan(sym, eff_ranking, eff_movers)
        cand = next((row for row in matched if isinstance(row.get("mtf_bar_slots"), Mapping)), None)
        if cand is None:
            raise ValueError(f"Held scan documents missing mtf_bar_slots candidate for {sym}")
        mtf_slots = cand["mtf_bar_slots"]
        one_m_slot = mtf_slots.get("1m")
        if not isinstance(one_m_slot, Mapping):
            raise ValueError(f"Held candidate for {sym} missing 1m bar slot")
        wire = preview.get("payload")
        if not isinstance(wire, Mapping):
            raise ValueError(f"Preview for {sym} missing governed payload")
        eff_route = str(wire.get("venue_profile") or "")
        eff_lane = lane_profile or _resolve_default_lane_profile(eff_route)
        envelope = build_decision11_intake_envelope_from_publisher_preview(
            preview,
            source_kind=source_kind,
            transfer_mode=transfer_mode,
            acquisition_evidence=acq,
            generated_at_utc=gen_at,
            scan_code_digest=scan_digest,
            bar_slot=one_m_slot,
            one_minute_bar_slot=one_m_slot,
            mtf_bar_slots=mtf_slots,
            scan_clock_evidence=scan_clock,
            candidate=cand,
            paper_route=cast(_Decision11PaperRoute, eff_route),
            lane_profile=eff_lane,
        )
        validated_preset: dict[str, Any] | None = None
        if envelope.get("event_disposition") == "ENTRY" and staged_path is not None:
            pub_now_dt = (
                eff_now_z
                if eff_recv_clock_z is not None
                else (
                    (now_utc or _rc._parse_utc_instant(gen_at) or datetime.now(UTC)).astimezone(UTC)
                )
            )
            validated_preset = _validate_decision11_staged_preset(
                envelope,
                watchlist_manifest=eff_movers,
                now_ms=int(pub_now_dt.timestamp() * 1000),
            )
        prepared.append((envelope, cand, validated_preset))

    # Phase 2: Evaluate & commit Decision-11 receipts across the batch, deferring preset staging.
    pending_stage: list[tuple[dict[str, Any], dict[str, Any]]] = []
    results: list[dict[str, Any]] = []
    accepted_count = 0
    duplicate_count = 0
    rejected_count = 0
    staged_count = 0

    for envelope, cand, validated_preset in prepared:
        res = ingest_decision11_intake_event(
            envelope,
            intake_db_path=db_path,
            calibration_pin=eff_cal_pin,
            calibration_raw_bytes=eff_cal_bytes,
            calibration_expected_sha256=calibration_sha256,
            ranking_doc=eff_ranking,
            movers_doc=eff_movers,
            standalone_ranking_doc=eff_standalone_ranking,
            release_dir=release_dir,
            scan_clock_evidence=scan_clock,
            receiver_clock_evidence=receiver_clock_evidence,
            clock_offset_evidence=clock_offset_evidence,
            candidate=cand,
            retained_acquisition_evidence=eff_retained_acq,
            now_utc=now_utc,
            historical_replay=historical_replay,
        )
        if res["accepted"]:
            accepted_count += 1
            if res["actionable_preset_emitted"] and validated_preset is not None:
                pending_stage.append((res, validated_preset))
        elif res["is_duplicate"]:
            duplicate_count += 1
            # Crash-recovery reconciliation MUST re-verify current receipt freshness and governing
            # eligibility before staging so an expired signal can never be staged on a late retry;
            # _staged_file_lock also prevents resurrecting already-staged or archived presets.
            rec = res.get("receipt")
            if (
                isinstance(rec, Mapping)
                and rec.get("actionable_preset_emitted") is True
                and validated_preset is not None
            ):
                (
                    rec_ok,
                    rec_outcome,
                    rec_reason,
                    rec_gov,
                    rec_fresh,
                ) = _recheck_decision11_duplicate_recovery_eligibility(
                    envelope,
                    calibration_pin=eff_cal_pin,
                    calibration_raw_bytes=eff_cal_bytes,
                    calibration_expected_sha256=calibration_sha256,
                    ranking_doc=eff_ranking,
                    movers_doc=eff_movers,
                    standalone_ranking_doc=eff_standalone_ranking,
                    release_dir=release_dir,
                    scan_clock_evidence=scan_clock,
                    receiver_clock_evidence=receiver_clock_evidence,
                    clock_offset_evidence=clock_offset_evidence,
                    candidate=cand,
                    retained_acquisition_evidence=eff_retained_acq,
                    now_utc=now_utc,
                    historical_replay=historical_replay,
                )
                res["recovery_eligible"] = rec_ok
                if rec_gov is not None:
                    res["governing_row"] = rec_gov
                if rec_fresh is not None:
                    res["receipt_freshness"] = rec_fresh
                if rec_ok:
                    pending_stage.append((res, validated_preset))
                else:
                    res["recovery_refused_outcome"] = rec_outcome
                    res["recovery_refused_reason"] = rec_reason
        else:
            rejected_count += 1
        results.append(res)

    # Phase 3: Atomically publish the whole staged batch in one lock & write ONLY if zero failed.
    if rejected_count == 0 and staged_path is not None and pending_stage:
        staged_batch = _stage_validated_decision11_batch(
            pending_stage,
            staged_path=staged_path,
        )
        staged_count = len(staged_batch)

    return {
        "schema_version": DECISION11_INTAKE_SCHEMA_VERSION,
        "ok": rejected_count == 0,
        "source_kind": source_kind,
        "ingested_count": len(results),
        "accepted_count": accepted_count,
        "duplicate_count": duplicate_count,
        "rejected_count": rejected_count,
        "staged_count": staged_count,
        "paper_only": True,
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "qty": 1,
        "intake_db_path": str(db_path),
        "staged_path": str(staged_path) if staged_path is not None else None,
        "results": results,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for validating, staging, live-quoting, pruning, and Decision-11 intake."""
    p = argparse.ArgumentParser(description="Tier-0 TradingView semi-auto alert bridge")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ingest-file", type=Path)
    src.add_argument("--ingest-stdin", action="store_true")
    src.add_argument(
        "--validate-display-alert",
        metavar="PATH_OR_DASH",
        help=(
            "Validate read-only tier0.tv-display-alert.v1 JSON from file or '-' (stdin) "
            "without staging or touching DuckDB (order_eligible=False, paper_only=True)."
        ),
    )
    src.add_argument(
        "--ingest-decision11",
        metavar="PATH_OR_DASH",
        help=(
            "Ingest a Decision-11 envelope JSON, list of envelopes, or receipted publisher "
            "live_tv_alert_manifest.json (use '-' for stdin) with fail-closed DuckDB receipts."
        ),
    )
    src.add_argument(
        "--prune-stale",
        action="store_true",
        help="Prune expired/legacy/executed alerts from staged_tv_presets.json into DuckDB audit.",
    )
    src.add_argument(
        "--quote-symbol",
        metavar="SYMBOL",
        help="Fetch read-only live BOATS/SIP quote, Rule-612 stop, and SIP delta without staging.",
    )
    src.add_argument(
        "--stage-symbol",
        metavar="SYMBOL",
        help="Stage a fresh zero-manual-price BOATS/SIP preset (qty=1, semi_auto_confirmed=False).",
    )
    src.add_argument(
        "--resolve-symbol",
        metavar="SYMBOL_OR_ALERT_ID",
        help="Resolve active staged alert_id or stage a fresh BOATS/SIP preset for a symbol.",
    )
    src.add_argument(
        "--stage-first-hint-top",
        nargs="?",
        const=5,
        default=None,
        type=int,
        metavar="N",
        help=(
            "Stage top N First-Hint unusual-volume movers "
            "(paper_only=True, semi_auto_confirmed=False, qty=1)."
        ),
    )
    p.add_argument("--staged-path", type=Path, default=DEFAULT_PACK_STAGED_PATH)
    p.add_argument("--watchlist-path", type=Path, default=DEFAULT_MOVERS_PATH)
    p.add_argument("--manifest-dir", type=Path, default=None)
    p.add_argument("--intake-db-path", type=Path, default=None)
    p.add_argument("--movers-path", type=Path, default=None)
    p.add_argument("--ranking-path", type=Path, default=None)
    p.add_argument("--calibration-pin", type=Path, default=None)
    p.add_argument("--calibration-sha256", default=None)
    p.add_argument("--release-dir", type=Path, default=None)
    p.add_argument(
        "--source-kind",
        default="LICENSED_LOCAL",
        choices=("LICENSED_LOCAL", "ORIGINAL_SYNTHETIC"),
    )
    p.add_argument("--lane-profile", default=None)
    p.add_argument("--entitlement-ref", default=None)
    p.add_argument("--no-stage", action="store_true")
    p.add_argument("--historical-replay", action="store_true")
    p.add_argument("--venue", default="IBKR")
    p.add_argument("--venue-profile", default=None)
    p.add_argument("--side", default="BUY", choices=("BUY", "SELL", "buy", "sell"))
    p.add_argument("--refresh-quote", action="store_true")
    p.add_argument("--print-alert-id", action="store_true")
    p.add_argument("--live-intake", action="store_true")
    a = p.parse_args(argv)
    if getattr(a, "no_stage", False) and a.ingest_decision11 is None:
        raise ValueError("--no-stage is only supported with --ingest-decision11")
    if a.ingest_decision11 is not None:
        eff_staged = None if a.no_stage else a.staged_path
        retained_acq: dict[str, Any] | None = (
            {"entitlement_ref": str(a.entitlement_ref).strip()} if a.entitlement_ref else None
        )
        if a.ingest_decision11 == "-":
            raw_obj = _loads_strict_json(
                _read_bounded_stdin_text(),
                preserve_decimal_floats=False,
                exact_decision11_payload=True,
            )
            is_manifest = False
            input_path = None
        else:
            input_path = Path(a.ingest_decision11)
            _require_native_bridge_path(input_path)
            raw_obj = _loads_strict_json(
                _read_regular_bytes_nofollow(input_path).decode("utf-8"),
                preserve_decimal_floats=False,
                exact_decision11_payload=True,
            )
            is_manifest = (
                isinstance(raw_obj, Mapping)
                and raw_obj.get("schema_version") == "tier0.tv-alert-publication.v1"
            )
        if is_manifest and input_path is not None:
            summary = ingest_decision11_publisher_manifest(
                input_path,
                movers_path=a.movers_path,
                ranking_path=a.ranking_path,
                calibration_pin_path=a.calibration_pin,
                calibration_sha256=a.calibration_sha256,
                release_dir=a.release_dir,
                intake_db_path=a.intake_db_path,
                staged_path=eff_staged,
                source_kind=cast(_Decision11SourceKind, a.source_kind),
                lane_profile=a.lane_profile,
                retained_acquisition_evidence=retained_acq,
                historical_replay=bool(a.historical_replay),
            )
            print(json.dumps(summary, indent=2))
            if not summary["ok"]:
                raise SystemExit(1)
            return

        envelopes = raw_obj if isinstance(raw_obj, list) else [raw_obj]
        if not envelopes:
            raise ValueError("Empty unreceipted Decision-11 envelope batch refused")
        _require_native_bridge_path(resolve_decision11_intake_db_path(a.intake_db_path))
        if eff_staged is not None:
            _require_native_bridge_path(eff_staged)
        if a.release_dir is not None:
            _require_native_bridge_path(a.release_dir)
        if a.movers_path is not None:
            _require_native_bridge_path(a.movers_path)
            eff_movers = _loads_strict_json(
                _read_regular_bytes_nofollow(a.movers_path).decode("utf-8"),
                preserve_decimal_floats=False,
            )
        else:
            eff_movers = None
        if a.ranking_path is not None:
            _require_native_bridge_path(a.ranking_path)
            eff_standalone = _loads_strict_json(
                _read_regular_bytes_nofollow(a.ranking_path).decode("utf-8"),
                preserve_decimal_floats=False,
            )
        else:
            eff_standalone = None
        embedded_r = (
            eff_movers["grand_market_ranking"]
            if isinstance(eff_movers, Mapping)
            and isinstance(eff_movers.get("grand_market_ranking"), Mapping)
            else None
        )
        eff_ranking = embedded_r if embedded_r is not None else eff_standalone
        if a.calibration_pin is not None:
            _require_native_bridge_path(a.calibration_pin)
            eff_cal_bytes = _read_regular_bytes_nofollow(a.calibration_pin)
            eff_cal_pin = _loads_strict_json(
                eff_cal_bytes.decode("utf-8"),
                preserve_decimal_floats=False,
            )
        else:
            eff_cal_bytes = None
            eff_cal_pin = None

        eff_retained_acq: Mapping[str, Any] | None = None
        if retained_acq is not None:
            eff_retained_acq = _extract_held_acquisition_evidence(
                source_kind=cast(_Decision11SourceKind, a.source_kind),
                movers_doc=eff_movers,
                ranking_doc=eff_ranking,
                retained_acquisition_evidence=retained_acq,
            )

        # Two-phase envelope batch: pre-validate ENTRY presets, evaluate all, stage atomically.
        prevalidated: list[tuple[Mapping[str, Any], dict[str, Any] | None]] = []
        for item in envelopes:
            preset_cand: dict[str, Any] | None = None
            if (
                eff_staged is not None
                and isinstance(item, Mapping)
                and item.get("event_disposition") == "ENTRY"
            ):
                preset_cand = _validate_decision11_staged_preset(
                    item, watchlist_manifest=eff_movers
                )
            prevalidated.append((cast(Mapping[str, Any], item), preset_cand))

        pending_stage: list[tuple[dict[str, Any], dict[str, Any]]] = []
        results: list[dict[str, Any]] = []
        accepted_n = 0
        duplicate_n = 0
        rejected_n = 0
        staged_n = 0
        for item, preset_cand in prevalidated:
            res = ingest_decision11_intake_event(
                item,
                intake_db_path=a.intake_db_path,
                calibration_pin=eff_cal_pin,
                calibration_raw_bytes=eff_cal_bytes,
                calibration_expected_sha256=a.calibration_sha256,
                movers_doc=eff_movers,
                ranking_doc=eff_ranking,
                standalone_ranking_doc=eff_standalone,
                release_dir=a.release_dir,
                retained_acquisition_evidence=eff_retained_acq,
                historical_replay=bool(a.historical_replay),
            )
            if res["accepted"]:
                accepted_n += 1
                if res["actionable_preset_emitted"] and preset_cand is not None:
                    pending_stage.append((res, preset_cand))
            elif res["is_duplicate"]:
                duplicate_n += 1
                rec = res.get("receipt")
                if (
                    isinstance(rec, Mapping)
                    and rec.get("actionable_preset_emitted") is True
                    and preset_cand is not None
                ):
                    (
                        rec_ok,
                        rec_outcome,
                        rec_reason,
                        rec_gov,
                        rec_fresh,
                    ) = _recheck_decision11_duplicate_recovery_eligibility(
                        item,
                        calibration_pin=eff_cal_pin,
                        calibration_raw_bytes=eff_cal_bytes,
                        calibration_expected_sha256=a.calibration_sha256,
                        movers_doc=eff_movers,
                        ranking_doc=eff_ranking,
                        standalone_ranking_doc=eff_standalone,
                        release_dir=a.release_dir,
                        retained_acquisition_evidence=eff_retained_acq,
                        historical_replay=bool(a.historical_replay),
                    )
                    res["recovery_eligible"] = rec_ok
                    if rec_gov is not None:
                        res["governing_row"] = rec_gov
                    if rec_fresh is not None:
                        res["receipt_freshness"] = rec_fresh
                    if rec_ok:
                        pending_stage.append((res, preset_cand))
                    else:
                        res["recovery_refused_outcome"] = rec_outcome
                        res["recovery_refused_reason"] = rec_reason
            else:
                rejected_n += 1
            results.append(res)
        if rejected_n == 0 and eff_staged is not None and pending_stage:
            staged_batch = _stage_validated_decision11_batch(
                pending_stage,
                staged_path=eff_staged,
            )
            staged_n = len(staged_batch)
        summary = {
            "schema_version": DECISION11_INTAKE_SCHEMA_VERSION,
            "ok": rejected_n == 0,
            "ingested_count": len(results),
            "accepted_count": accepted_n,
            "duplicate_count": duplicate_n,
            "rejected_count": rejected_n,
            "staged_count": staged_n,
            "paper_only": True,
            "semi_auto_confirmed": False,
            "live_execution_enabled": False,
            "qty": 1,
            "staged_path": str(eff_staged) if eff_staged is not None else None,
            "results": results,
        }
        print(json.dumps(summary, indent=2))
        if not summary["ok"]:
            raise SystemExit(1)
        return
    if a.stage_first_hint_top is not None:
        res = stage_first_hint_top_candidates(
            top_n=a.stage_first_hint_top,
            staged_path=a.staged_path,
            watchlist_path=a.watchlist_path,
            venue=a.venue,
            venue_profile=a.venue_profile,
            live_intake=a.live_intake,
        )
        print(json.dumps(res, indent=2))
        return
    if a.prune_stale:
        res = prune_and_archive_staged_presets(
            staged_path=a.staged_path,
            manifest_dir=a.manifest_dir,
            always_write=True,
        )
        print(json.dumps(res, indent=2))
        return
    if a.quote_symbol is not None:
        res = fetch_live_quote_stage_inputs(
            a.quote_symbol,
            side=cast(Literal["BUY", "SELL"], a.side.upper()),
            venue=a.venue,
            venue_profile=a.venue_profile,
            watchlist_path=a.watchlist_path,
        )
        print(json.dumps(res, indent=2))
        return
    if a.stage_symbol is not None or a.resolve_symbol is not None:
        if a.stage_symbol is not None:
            res = stage_symbol_from_live_quote(
                a.stage_symbol,
                side=cast(Literal["BUY", "SELL"], a.side.upper()),
                staged_path=a.staged_path,
                watchlist_path=a.watchlist_path,
                venue=a.venue,
                venue_profile=a.venue_profile,
            )
        else:
            res = resolve_or_stage_symbol_alert(
                cast(str, a.resolve_symbol),
                side=cast(Literal["BUY", "SELL"], a.side.upper()),
                staged_path=a.staged_path,
                watchlist_path=a.watchlist_path,
                venue=a.venue,
                venue_profile=a.venue_profile,
                refresh_quote=a.refresh_quote,
            )
        if a.print_alert_id:
            if "quote" in res:
                q = res["quote"]
                print(
                    f"[TV-BOATS] staged {res['preset']['symbol']} {res['preset']['side']} "
                    f"alert_id={res['alert_id']} feed={res['feed']} entry={q['entry_ref']} "
                    f"stop={q['stop_price']} sip_ref={q['sip_reference_price']} "
                    f"delta_bps={q['boats_vs_sip_delta_bps']}",
                    file=sys.stderr,
                )
            print(res["alert_id"])
            return
        print(json.dumps(res, indent=2))
        return
    if a.validate_display_alert is not None:
        if a.live_intake:
            raise ValueError(
                "tier0.tv-display-alert.v1 is strictly read-only display telemetry and "
                "cannot enter --live-intake"
            )
        if a.validate_display_alert == "-":
            raw_disp_text = _read_bounded_stdin_text()
        else:
            disp_path = Path(a.validate_display_alert)
            _require_native_bridge_path(disp_path)
            raw_disp_text = _read_regular_bytes_nofollow(disp_path).decode("utf-8")
        raw_disp = _loads_strict_json(raw_disp_text, preserve_decimal_floats=True)
        disp_items = raw_disp if isinstance(raw_disp, list) else [raw_disp]
        print(json.dumps(_build_read_only_display_alert_receipt(disp_items), indent=2))
        return
    if a.ingest_stdin or a.ingest_file is not None:
        if a.ingest_stdin:
            raw_ingest_text = _read_bounded_stdin_text()
        else:
            _require_native_bridge_path(a.ingest_file)
            raw_ingest_text = _read_regular_bytes_nofollow(a.ingest_file).decode("utf-8")
        raw = _loads_strict_json(
            raw_ingest_text, preserve_decimal_floats=False, exact_governed_fields=True
        )
        items = raw if isinstance(raw, list) else [raw]
        if not items:
            raise ValueError("Empty alert batch refused")
        has_display = any(is_tv_display_alert_payload(item) for item in items)
        if has_display:
            if a.live_intake:
                raise ValueError(
                    "tier0.tv-display-alert.v1 is strictly read-only display telemetry and "
                    "cannot enter --live-intake"
                )
            if not all(is_tv_display_alert_payload(item) for item in items):
                raise ValueError(
                    "Cannot mix read-only tier0.tv-display-alert.v1 with stageable "
                    "tier0.tv-alert.v1 payloads in one batch"
                )
            raw_disp_exact = _loads_strict_json(raw_ingest_text, preserve_decimal_floats=True)
            disp_exact_items = (
                raw_disp_exact if isinstance(raw_disp_exact, list) else [raw_disp_exact]
            )
            print(json.dumps(_build_read_only_display_alert_receipt(disp_exact_items), indent=2))
            return
        # Validate and commit the entire immutable batch atomically (zero partial store commits).
        staged = _stage_tv_alert_batch(
            items,
            staged_path=a.staged_path,
            watchlist_path=a.watchlist_path,
            venue=a.venue,
            live_intake=a.live_intake,
        )
        print(json.dumps({"ok": True, "staged_count": len(staged), "presets": staged}, indent=2))
        return
    raise ValueError("No bridge action flag specified")


if __name__ == "__main__":
    main()
