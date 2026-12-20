"""Fail-closed TradingView Pine v6 alert bridge (Pydantic v2, semi_auto_confirmed=False)."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import stat
import sys
import threading
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from enum import Enum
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
    limit_collar_bps: float = Field(ge=0.0, le=100.0)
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
        if isinstance(v, bool):
            raise ValueError("numeric alert field must not be bool")
        return str(v) if isinstance(v, float) else v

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
        if isinstance(value, bool):
            raise ValueError("trigger_price must not be bool")
        if isinstance(value, float):
            if not math.isfinite(value):
                raise ValueError("trigger_price must be finite")
            return str(value)
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError("trigger_price must be finite")
        return value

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


def _decimal_text(value: Decimal) -> str:
    # Decimal.normalize() rounds at the ambient context precision.
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def validate_tv_display_alert_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a read-only tier0.tv-display-alert.v1 payload fail-closed (never stageable)."""
    if not isinstance(payload, Mapping):
        raise ValueError("Display alert payload must be a mapping")
    refuse_live_endpoints(payload)
    try:
        m = TvDisplayAlertV1.model_validate(dict(payload))
    except ValidationError as exc:
        raise ValueError(f"Invalid TV display alert schema: {exc}") from exc

    trig_float = float(m.trigger_price)
    if not math.isfinite(trig_float) or trig_float <= 0.0 or trig_float >= 1e9:
        raise ValueError(
            f"trigger_price {m.trigger_price!r} cannot be represented within (0, 1e9) without "
            "float underflow or upper-bound overflow"
        )
    trig_exact = _decimal_text(m.trigger_price)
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
    raw = json.dumps(dict(payload), default=str).lower()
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
                if k in ("origin", "preset_contracts_by_alert_id"):
                    raise ValueError("Alert cannot supply its staging origin")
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


def _check_live_intake(
    m: TvAlertV1,
    venue: str,
    now_ms: int,
    prof: _eng.SessionProtectionProfile,
    wl_entry: Mapping[str, Any] | None,
    expected_source: _IntakeSource,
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
        expected_src = {"ALPACA": "alpaca_paper_asset", "IBKR": "ibkr_paper_4002"}[venue]
        if (
            not wl_entry
            or wl_entry.get("borrow_source") != expected_src
            or not all(wl_entry.get(k) is True for k in ("shortable", "easy_to_borrow"))
        ):
            raise ValueError(f"No affirmative {venue} watchlist borrow evidence for SELL")
        try:
            obs = datetime.fromisoformat(str(wl_entry.get("borrow_as_of_utc")))
        except ValueError as exc:
            raise ValueError("Missing or invalid watchlist borrow observation time") from exc
        if obs.tzinfo is None or not 0 <= now_ms - obs.timestamp() * 1000 <= MAX_INPUT_AGE_MS:
            raise ValueError("Stale or future watchlist borrow observation")


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_staged_document(path: Path) -> dict[str, Any]:
    def exact_number(text: str) -> float | str:
        # A hand edit below float precision must still change the stored row.
        value = float(text)
        return value if Decimal(str(value)) == Decimal(text) else text

    doc = json.loads(
        _read_regular_bytes_nofollow(path), object_pairs_hook=_unique_keys, parse_float=exact_number
    )
    if not isinstance(doc, dict) or not isinstance(doc.get("presets"), list):
        raise ValueError("Invalid staged document")
    return doc


def _require_native(path: Path) -> None:
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    check = validate_operational_data_root_filesystem(path)
    if not check["ok"]:
        raise ValueError(f"Refused staging filesystem: {check['reason']}")


@contextmanager
def _prepared_json(path: Path, payload: Any) -> Generator[Path]:
    """Prepare a durable, same-filesystem replacement without publishing it."""
    if path.is_dir():
        raise ValueError("Expected a file destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f"{path.name}.tmp.") as td:
        tmp = Path(td) / path.name
        with tmp.open("w", encoding="utf-8") as out:
            json.dump(payload, out, indent=2, allow_nan=False)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        yield tmp


def _resolve_tv_audit_duckdb_path(staged_path: Path) -> Path:
    pack_dir = staged_path.parent / "tv_sota_pack"
    if pack_dir.is_dir():
        return pack_dir / "tv_half_auto_audit.duckdb"
    return staged_path.parent / "tv_half_auto_audit.duckdb"


def _load_watchlist_manifest(watchlist_path: Path) -> Mapping[str, Any] | None:
    """Load watchlist manifest, falling back to whole-market movers for default path only."""
    if watchlist_path.is_file():
        return cast(Mapping[str, Any], json.loads(watchlist_path.read_text(encoding="utf-8")))
    if watchlist_path == DEFAULT_WATCHLIST_PATH and DEFAULT_MOVERS_PATH.is_file():
        return cast(Mapping[str, Any], json.loads(DEFAULT_MOVERS_PATH.read_text(encoding="utf-8")))
    return None


def _lookup_watchlist_entry(
    watchlist_manifest: Mapping[str, Any] | None, symbol: str
) -> Mapping[str, Any] | None:
    """Return the matching entry dict from a watchlist/movers manifest, if present."""
    return next(
        (
            e
            for e in (watchlist_manifest or {}).get("entries", [])
            if isinstance(e, Mapping) and str(e.get("symbol", "")).strip().upper() == symbol
        ),
        None,
    )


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


class PresetOrigin(Enum):
    """Issued by the staging caller, never deserialized from an alert."""

    SCAN = "scan"
    MANUAL_SCAN = "manual_scan"


def staged_contract(preset: Mapping[str, Any], *, origin: PresetOrigin) -> dict[str, Any]:
    if not isinstance(origin, PresetOrigin):
        raise ValueError("Unknown staging origin")
    contract = extract_active_preset_contract(preset)
    # Preserve the funded path's feed restrictions when issuing and matching a contract.
    policy = contract["market_data_source_policy"] or {}
    feed = preset.get("data_source")
    if (
        feed not in ("alpaca_sip", "alpaca_boats", "alpaca_screener")
        or policy.get("declared_data_source", feed) != feed
    ):
        raise ValueError("No matching scan feed for staged origin")
    return {**contract, "origin": origin.value, "scan_feed": feed}


def require_staged_origin(row: Mapping[str, Any], doc: Mapping[str, Any]) -> None:
    contracts = doc.get("preset_contracts_by_alert_id")
    contract = contracts.get(row.get("alert_id")) if isinstance(contracts, Mapping) else None
    if doc.get("semi_auto_confirmed") is True:
        raise ValueError("Staged manifest is already confirmed")
    if not isinstance(contract, Mapping) or "origin" in row:
        raise ValueError("Missing or misplaced staged origin")
    origin = PresetOrigin(contract.get("origin"))
    if contract != staged_contract(row, origin=origin):
        raise ValueError("Staged origin contract mismatch")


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
        "trigger_price": preset.get("trigger_price"),
        "stop_price": preset.get("stop_price"),
        "stop_distance_pct": preset.get("stop_distance_pct"),
        "ts_utc_ms": preset.get("ts_utc_ms"),
        "min_trailing_pct": preset.get("min_trailing_pct"),
        "staged_at_utc": preset.get("staged_at_utc"),
        "limit_collar_bps": _opt_db_float(preset.get("limit_collar_bps")),
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "execution_mechanism": exec_mech,
        "protective_order_mechanism": prot_mech,
        "broker_entry_order": dict(entry_order) if entry_order is not None else None,
        "broker_protective_order": dict(prot_order) if prot_order is not None else None,
        "market_data_source_policy": dict(src_policy) if src_policy is not None else None,
    }


def _ensure_presets_table(conn: Any) -> None:
    conn.execute(_DUCKDB_BASE_SCHEMA_SQL)
    for alter_sql in _DUCKDB_ALTER_STMTS:
        conn.execute(alter_sql)


def persist_tv_presets_duckdb(
    duckdb_path: Path,
    presets: Sequence[Mapping[str, Any]],
    *,
    source: str = "tv_bridge",
    meta_by_alert_id: Mapping[str, Mapping[str, Any]] | None = None,
    status: str | None = None,
    input_form: str | None = None,
    publication: tuple[Path, Mapping[str, Any]] | None = None,
    restore_only: bool = False,
) -> list[str]:
    """Persist the batch and return IDs recovered from validated staged rows."""
    if not presets and not publication:
        return []
    _require_native(duckdb_path)
    if publication:
        _require_native(publication[0])
        if not presets and not publication[1].get("presets") and not duckdb_path.exists():
            with _prepared_json(*publication) as tmp:
                os.replace(tmp, publication[0])
            return []
    document = publication[1] if publication else {}
    contracts = document.get("preset_contracts_by_alert_id", {})
    rows: list[tuple[Any, ...]] = []
    contract_rows: list[tuple[Any, ...]] = []
    now_iso = datetime.now(UTC).isoformat()

    def append_row(preset: Mapping[str, Any], *, restoring: bool = False) -> None:
        refuse_live_endpoints(preset)
        qty_val = preset.get("qty")
        if (
            preset.get("semi_auto_confirmed") is not False
            or type(qty_val) is not int
            or qty_val != 1
        ):
            raise ValueError(
                "Refused TV audit persistence unless qty=1 and semi_auto_confirmed=False"
            )
        aid = str(preset["alert_id"])
        meta = {} if restoring else (meta_by_alert_id or {}).get(aid) or {}
        row_status = (
            _opt_db_str(status or meta.get("status") or preset.get("status")) or "ACTIVE_STAGED"
        )
        if restoring:
            row_status = "ACTIVE_STAGED"
        c_doc = (
            contracts.get(aid)
            or meta.get("archived_contract")
            or extract_active_preset_contract(preset, input_form=input_form)
        )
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
                "restored_from_staged_file" if restoring else meta.get("source", source),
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
            restoring
            or c_doc["broker_entry_order"] is not None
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

    for preset in presets:
        append_row(preset)
    retained = {item["alert_id"]: item for item in document.get("presets", ())}
    for row in rows:
        retained.pop(row[0], None)
    restored: list[str] = []

    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_path = duckdb_path.with_name("tv_staged_presets.parquet")
    with open_bounded_duckdb(duckdb_path) as conn, ExitStack() as files:
        _ensure_presets_table(conn)
        conn.execute(_DUCKDB_CONTRACTS_SCHEMA_SQL)
        conn.execute("BEGIN TRANSACTION")
        try:
            if retained:
                found = conn.execute(
                    "SELECT alert_id FROM tv_staged_presets WHERE alert_id IN (SELECT unnest(?))",
                    [list(retained)],
                ).fetchall()
                for (key,) in found:
                    retained.pop(key)
                for key, item in retained.items():
                    _check_staged_row(item, document)
                    append_row(item, restoring=True)
                    restored.append(key)
            if restore_only and not rows:
                # A healthy refresh with no pruning should not republish the file.
                conn.execute("ROLLBACK")
                return []
            for refused in document.get("refused_records", ()):
                conn.execute(
                    "UPDATE tv_staged_presets SET status='REFUSED' WHERE alert_id=?",
                    [refused["alert_id"]],
                )
            if rows:
                conn.executemany(_DUCKDB_INSERT_SQL, rows)
            if contract_rows:
                conn.executemany(_DUCKDB_CONTRACTS_INSERT_SQL, contract_rows)
            td = files.enter_context(
                TemporaryDirectory(dir=duckdb_path.parent, prefix="tv_staged_presets.tmp.")
            )
            tmp_pq = Path(td) / parquet_path.name
            conn.table("tv_staged_presets").write_parquet(str(tmp_pq))
            with tmp_pq.open("rb") as snapshot:
                os.fsync(snapshot.fileno())
            tmp_json = files.enter_context(_prepared_json(*publication)) if publication else None
            conn.execute("COMMIT")
        except BaseException:
            with suppress(Exception):
                conn.execute("ROLLBACK")
            raise
        # Only the final JSON rename makes a preset actionable. An interrupted
        # publication can leave audit history ahead of the order desk.
        if restored:
            logging.getLogger(__name__).warning(
                "Restored staged audit rows: %s", ", ".join(restored)
            )
        os.replace(tmp_pq, parquet_path)
        if publication and tmp_json is not None:
            os.replace(tmp_json, publication[0])
    return restored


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
def _staged_file_lock(
    staged_path: Path, *, attempts: int = _STAGED_LOCK_ATTEMPTS
) -> Generator[None]:
    """Serialize staged JSON + DuckDB read/merge/write across threads and OS processes."""
    _require_native(staged_path)
    staged_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = staged_path.with_name(f".{staged_path.name}.lock").resolve()
    path_lock = _get_staged_path_rlock(lock_path)
    depths: dict[Path, int] | None = getattr(_STAGED_LOCK_LOCAL, "depths", None)
    if depths is None:
        depths = {}
        _STAGED_LOCK_LOCAL.depths = depths
    with path_lock:
        cur_depth = depths.get(lock_path, 0)
        if cur_depth > 0:
            # Reentrant on this thread: the OS-level lock is already held.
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
        # No fcntl (Windows): the repo's canonical fail-closed OS lock, msvcrt byte-range
        # locking there. It raises once its attempts are spent; it never runs unlocked.
        from tier0_sota.live.merit import exclusive_file_lock

        with exclusive_file_lock(lock_path, attempts=attempts):
            depths[lock_path] = 1
            try:
                yield
            finally:
                depths.pop(lock_path, None)


def _check_staged_row(item: Mapping[str, Any], doc: Mapping[str, Any]) -> None:
    checked = validate_tv_alert_payload(item, venue=str(item.get("venue")))
    if checked["alert_id"] != item.get("alert_id") or item.get("semi_auto_confirmed") is not False:
        raise ValueError("Invalid staged alert ID or confirmation")
    if _parse_iso_utc(item.get("staged_at_utc")) is None:
        raise ValueError("Missing staged timestamp")
    json.dumps(item, allow_nan=False)
    require_staged_origin(item, doc)


def _refusal(item: Mapping[str, Any], reason: str) -> dict[str, str]:
    return {
        "alert_id": str(item.get("alert_id") or ""),
        "symbol": str(item.get("symbol") or ""),
        "status": "REFUSED",
        "reason": reason,
    }


def persist_staged_preset_record(
    staged_path: Path,
    preset: Mapping[str, Any],
    *,
    origin: PresetOrigin,
    restored_alert_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Revalidate retained tickets. Never create an origin for an old row."""
    aid = str(preset["alert_id"])
    contract = staged_contract(preset, origin=origin)
    with _staged_file_lock(staged_path):
        existing = read_staged_document(staged_path) if staged_path.is_file() else {}
        retained: dict[str, Any] = {}
        contracts: dict[str, Any] = {}
        refused = []
        for item in existing.get("presets", []):
            if not isinstance(item, dict):
                refused.append(_refusal({}, "Invalid staged row"))
                continue
            try:
                _check_staged_row(item, existing)
            except (ValueError, TypeError, ArithmeticError) as exc:
                refused.append(_refusal(item, str(exc)))
                continue
            key = item["alert_id"]
            retained[key] = item
            contracts[key] = existing["preset_contracts_by_alert_id"][key]
        retained[aid] = preset
        contracts[aid] = contract
        document = {
            "schema_version": "tier0.staged-tv-presets.v1",
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "paper_only": True,
            "semi_auto_confirmed": False,
            "live_execution_enabled": False,
            "presets": list(retained.values()),
            "preset_contracts_by_alert_id": contracts,
            "refused_records": refused,
        }
        _check_staged_row(preset, document)
        restored = persist_tv_presets_duckdb(
            _resolve_tv_audit_duckdb_path(staged_path),
            [preset],
            publication=(staged_path, document),
        )
        if restored_alert_ids is not None:
            restored_alert_ids.extend(restored)
    return contract


def sync_tv_audit_duckdb_snapshot(duckdb_path: Path) -> bool:
    """Idempotently migrate an existing TV audit DuckDB to 30 cols and export Parquet snapshot."""
    if not duckdb_path.is_file():
        return False
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    parquet_path = duckdb_path.with_name("tv_staged_presets.parquet")
    with open_bounded_duckdb(duckdb_path) as conn:
        _ensure_presets_table(conn)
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
    """Parse a finite non-boolean numeric value into Decimal fail-closed."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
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
    """Enforce Alpaca RTH OTO minimum $0.01 base-to-stop distance and immutable risk cap."""
    if venue.strip().upper() != "ALPACA" or session.strip().upper() != "RTH":
        return
    stops_to_check: list[Decimal] = [stop_price]
    if profile_stop_price is not None and profile_stop_price != stop_price:
        stops_to_check.append(profile_stop_price)
    for base_label, base_px in (
        ("entry_limit_price", entry_limit_price),
        ("trigger_price", ref_price),
    ):
        for s_px in stops_to_check:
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
            if abs(base_px - s_px) / base_px > _risk.MAX_STOP_LOSS_PCT:
                raise ValueError(
                    f"RTH OTO stop {s_px} exceeds immutable risk cap {_risk.MAX_STOP_LOSS_PCT} "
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
            if ref_price is not None:
                if out_side == "BUY" and (raw_stop_d >= ref_price or q_stop >= ref_price):
                    raise ValueError(
                        f"BUY stop {raw_stop_d} (quantized {q_stop}) must be < trigger {ref_price}"
                    )
                if out_side == "SELL" and min(raw_stop_d, q_stop) <= ref_price:
                    raise ValueError(
                        f"SELL stop {raw_stop_d} (quantized {q_stop}) must be > trigger {ref_price}"
                    )
                dist_pct = abs(ref_price - q_stop) / ref_price
                if dist_pct > _risk.MAX_STOP_LOSS_PCT:
                    raise ValueError(f"Stop distance {dist_pct} exceeds {_risk.MAX_STOP_LOSS_PCT}")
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
    if exec_status_path.is_file():
        try:
            doc = json.loads(exec_status_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            doc = None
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
            # Live supervisor/runner may hold a write lock on its primary DuckDB; skip gracefully.
            logging.getLogger(__name__).debug("Skipping locked DuckDB %s: %s", db_path.name, exc)
            continue
    return executed


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip())
        return dt.astimezone(UTC) if dt.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def _expired(
    item: Mapping[str, Any], now: datetime, session: str, max_age_ms: int | None = None
) -> bool:
    staged = _parse_iso_utc(item.get("staged_at_utc"))
    if staged is None or staged > now or item.get("session") != session or session == "CLOSED":
        return True
    bar_ms = _opt_db_int(item.get("ts_utc_ms"))
    if (
        max_age_ms is not None
        and bar_ms is not None
        and int(now.timestamp() * 1000) - bar_ms > max_age_ms
    ):
        return True

    # The evening part of OVERNIGHT belongs to the following XNYS trading day.
    local = now.astimezone(_NY_TZ)
    day = local.date()
    if session == "OVERNIGHT" and local.hour >= 20:
        day += timedelta(days=1)
    bounds = _eng.us_equity_session_bounds_et(day)
    if bounds is None:
        return True
    start_end = {
        "OVERNIGHT": (
            bounds.pre_open.replace(hour=20, minute=0) - timedelta(days=1),
            bounds.pre_open,
        ),
        "PRE_MARKET": (bounds.pre_open, bounds.regular_open),
        "RTH": (bounds.regular_open, bounds.regular_close),
        "AFTER_HOURS": (bounds.regular_close, bounds.post_close),
    }.get(session)
    return start_end is None or not (start_end[0] <= staged <= now < start_end[1])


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
    pruned_counts: dict[str, int] = {
        "EXPIRED_SESSION": 0,
        "EXECUTED_ARCHIVED": 0,
        "LEGACY_PRUNED": 0,
    }
    with _staged_file_lock(staged_path):
        # A writer may have staged a preset while this reader waited for the lock.
        ts_now = (
            now_utc or datetime.fromtimestamp(time.time_ns() / 1_000_000_000, tz=UTC)
        ).astimezone(UTC)
        now_ms = int(ts_now.timestamp() * 1000)
        cur_sess = (
            active_session.strip().upper()
            if isinstance(active_session, str) and active_session.strip()
            else _eng.classify_us_equity_session_et(now_ms * 1_000_000)
        )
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
            raw_doc = read_staged_document(staged_path)
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Unable to read staged presets manifest {staged_path}: {exc}"
            ) from exc
        raw_presets = raw_doc.get("presets", []) if isinstance(raw_doc, Mapping) else []
        raw_contracts = (
            raw_doc.get("preset_contracts_by_alert_id") if isinstance(raw_doc, Mapping) else None
        )
        existing_contracts: dict[str, Any] = (
            {str(k): v for k, v in raw_contracts.items()}
            if isinstance(raw_contracts, Mapping)
            else {}
        )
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

        refused_records: list[dict[str, str]] = []
        for raw_item in raw_presets:
            if not isinstance(raw_item, Mapping):
                refused_records.append(_refusal({}, "Invalid staged row"))
                continue
            item = dict(raw_item)
            aid = str(item.get("alert_id") or "").strip()
            aid_low = aid.lower()
            if aid_low and aid_low in seen_ids:
                continue
            if aid_low:
                seen_ids.add(aid_low)

            vp = str(item.get("venue_profile") or "").strip().upper()
            row_qty = item.get("qty")
            row_confirmed = item.get("semi_auto_confirmed")

            archive_status: str | None = None
            if aid_low and aid_low in exec_ids:
                archive_status = "EXECUTED_ARCHIVED"
            elif (
                not vp
                or vp not in _PAPER_VENUE_PROFILES
                or row_confirmed is not False
                or type(row_qty) is not int
                or row_qty != 1
            ):
                archive_status = "LEGACY_PRUNED"
            elif _expired(item, ts_now, cur_sess, max_age_ms):
                archive_status = "EXPIRED_SESSION"

            if archive_status is not None:
                pruned_counts[archive_status] += 1
                archived_records.append((item, archive_status))
            else:
                try:
                    _check_staged_row(item, raw_doc)
                except (ValueError, TypeError, ArithmeticError) as exc:
                    refused_records.append(_refusal(item, str(exc)))
                    continue
                kept.append(item)

        safe_to_archive: list[dict[str, Any]] = []
        archive_meta: dict[str, dict[str, Any]] = {}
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
            archived_contract = existing_contracts.get(aid)
            try:
                if isinstance(archived_contract, Mapping) and "origin" in archived_contract:
                    _check_staged_row(rec, raw_doc)
                else:
                    # Legacy rows may be archived, never promoted to active presets.
                    archived_contract = None
                    validate_tv_alert_payload(rec, venue=str(rec.get("venue") or "IBKR"))
                    json.dumps(rec, allow_nan=False)
            except (ValueError, TypeError, ArithmeticError) as exc:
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
                "archived_contract": archived_contract,
            }
        restored: list[str] = []
        rewrite = bool(archived_records or refused_records or always_write)
        if rewrite or kept:
            kept_contracts = {row["alert_id"]: existing_contracts[row["alert_id"]] for row in kept}
            document = {
                "refused_records": refused_records,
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
            restored = persist_tv_presets_duckdb(
                eff_duckdb,
                safe_to_archive,
                source="tv_bridge_prune",
                meta_by_alert_id=archive_meta,
                publication=(staged_path, document),
                restore_only=not rewrite,
            )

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
        "restored_alert_ids": restored,
        "kept_alert_ids": [str(p.get("alert_id") or "") for p in kept],
        "paper_only": True,
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
    }


def validate_tv_alert_payload(
    payload: Mapping[str, Any],
    *,
    watchlist_manifest: Mapping[str, Any] | None = None,
    venue: str = "IBKR",
    live_intake: bool = False,
    expected_source: _IntakeSource = "tradingview_pine_v6",
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
) -> dict[str, Any]:
    """Validate a tier0.tv-alert.v1 payload fail-closed and return normalized staged preset."""
    if not isinstance(payload, Mapping):
        raise ValueError("Alert payload must be a mapping")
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
    if m.side == "BUY" and q_stop >= m.trigger_price:
        raise ValueError(
            f"BUY stop {m.stop_price} (quantized {q_stop}) must be < trigger {m.trigger_price}"
        )
    if m.side == "SELL" and min(m.stop_price, q_stop) <= m.trigger_price:
        raise ValueError(
            f"SELL stop {m.stop_price} (quantized {q_stop}) must be > trigger {m.trigger_price}"
        )
    stop_dist_pct = abs(m.trigger_price - q_stop) / m.trigger_price
    if stop_dist_pct > _risk.MAX_STOP_LOSS_PCT:
        raise ValueError(f"Stop distance {stop_dist_pct} exceeds {_risk.MAX_STOP_LOSS_PCT}")

    wl_entry = _lookup_watchlist_entry(watchlist_manifest, m.symbol)
    if m.side == "SELL":
        if m.shortable is False or m.easy_to_borrow is False:
            raise ValueError(f"SELL preset rejected for non-ETB symbol {m.symbol}")
        if wl_entry is not None and (
            not wl_entry.get("shortable", True) or not wl_entry.get("easy_to_borrow", True)
        ):
            raise ValueError(f"SELL preset rejected by watchlist borrow gate for {m.symbol}")
    now_ms = time.time_ns() // 1_000_000
    if live_intake:
        _check_live_intake(m, vu, now_ms, prof, wl_entry, expected_source)

    resolved_vp = m.venue_profile or _resolve_default_paper_venue_profile(vu)
    # Keep the historical spelling for losslessly round-trippable scanner prices.
    trigger = float(m.trigger_price)
    if not 0 < trigger < 1e9:
        raise ValueError("Trigger price outside representable range")
    trig_norm = Decimal(_decimal_text(m.trigger_price))
    if trig_norm == trig_norm.to_integral_value():
        trig_norm = trig_norm.quantize(Decimal("0.0"))
    digest_src = (
        f"{m.symbol}:{m.ts_utc_ms}:{m.side}:{m.session}:{trig_norm}:{q_stop}:{m.trailing_schedule}"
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
        "trigger_price": trigger if Decimal(str(trigger)) == m.trigger_price else str(trig_norm),
        "stop_price": float(q_stop),
        "stop_distance_pct": float(stop_dist_pct),
        "limit_collar_bps": m.limit_collar_bps
        if m.order_type == "STOP_LIMIT"
        else float(prof.limit_collar_pct * 10_000),
        "trailing_schedule": m.trailing_schedule,
        "natr_pct": float(m.natr_pct),
        "auto_reverse": m.auto_reverse,
        "auto_reentry": m.auto_reentry,
        "reentry_cooldown_secs": m.reentry_cooldown_secs,
        "strategy_id": m.strategy_id,
        "semi_auto_confirmed": False,
        "staged_at_utc": datetime.fromtimestamp(now_ms / 1000, tz=UTC).isoformat(),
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


def _check_replay_bar(preset: Mapping[str, Any]) -> None:
    # Preview may replay a historical bar under an overnight profile, but cannot
    # stage a sub-minute, closed-market, or cross-session bell bar.
    if preset["session"] == "OVERNIGHT":
        close_ms = preset["ts_utc_ms"]
        if close_ms % 60_000 != 0:
            raise ValueError("Expected a confirmed whole-minute bar close")
        close_session = _eng.classify_us_equity_session_et(close_ms * 1_000_000)
        if close_session == "CLOSED":
            raise ValueError("Cannot stage an OVERNIGHT bar while XNYS was closed")
        _check_bar_start(close_ms, close_session)


def stage_tv_alert_preset(
    payload: Mapping[str, Any],
    *,
    origin: PresetOrigin,
    scan_snapshot: Mapping[str, Any] | None = None,
    staged_path: Path = DEFAULT_STAGED_PATH,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    venue: str = "IBKR",
    live_intake: bool = False,
    expected_source: _IntakeSource = "tradingview_pine_v6",
    observed_data_source: str | None = None,
    observed_data_ts_utc_ms: int | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Validate, prune stale/executed on live intake, deduplicate, and atomically stage preset."""
    if not isinstance(origin, PresetOrigin):
        raise ValueError("Unknown staging origin")
    wl_data = (
        scan_snapshot if scan_snapshot is not None else _load_watchlist_manifest(watchlist_path)
    )
    preset = validate_tv_alert_payload(
        payload,
        watchlist_manifest=wl_data,
        venue=venue,
        live_intake=live_intake,
        expected_source=expected_source,
        observed_data_source=observed_data_source,
        observed_data_ts_utc_ms=observed_data_ts_utc_ms,
    )
    if now_utc is not None:
        if live_intake or now_utc.utcoffset() is None:
            raise ValueError("Only replay staging accepts a timezone-aware injected clock")
        preset["staged_at_utc"] = now_utc.astimezone(UTC).isoformat()
    if not live_intake:
        _check_replay_bar(preset)
    restored: list[str] = []
    with _staged_file_lock(staged_path):
        if live_intake and staged_path.is_file():
            report = prune_and_archive_staged_presets(
                staged_path=staged_path,
                now_utc=datetime.fromtimestamp(time.time_ns() / 1_000_000_000, tz=UTC),
            )
            restored.extend(report.get("restored_alert_ids", []))
        persist_staged_preset_record(
            staged_path,
            preset,
            origin=origin,
            restored_alert_ids=restored,
        )
    # Recovery is a receipt for this run and never part of the stored alert.
    return {**preset, "restored_alert_ids": restored} if restored else preset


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

    # Watchlist metadata is optional for quoting. Staging independently requires
    # a current validated scan, including when the input is missing or damaged.
    try:
        wl_data = _load_watchlist_manifest(watchlist_path)
    except (OSError, ValueError):
        wl_data = None
    if not isinstance(wl_data, Mapping) or not isinstance(wl_data.get("entries"), list):
        wl_data = None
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


def _current_scan(path: Path, now: datetime) -> dict[str, Any]:
    from tier0_sota.tv.tickets import _validated_scan

    _, inputs = _validated_scan(
        path, path.with_name("live_lane_order_preset_bundle.json"), now_utc=now
    )
    try:
        return json.loads(inputs[0], object_pairs_hook=_unique_keys) if inputs else {}
    except ValueError:
        return {}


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
    scan = _current_scan(watchlist_path, now_utc or datetime.now(UTC))
    sides = {"BUY", "LONG"} if side.strip().upper() == "BUY" else {"SELL", "SHORT", "SELL_SHORT"}
    if not any(
        str(row.get("symbol", "")).strip().upper() == symbol.strip().upper()
        and str(row.get("side", "")).strip().upper() in sides
        for row in scan.get("entries", ())
    ):
        return {
            "ok": False,
            "reused": False,
            "feed": quote_res["feed"],
            "quote": quote_res["quote"],
            "message": "Current scan does not hold this symbol and side. Nothing was staged.",
        }
    preset = stage_tv_alert_preset(
        quote_res["payload"],
        origin=PresetOrigin.MANUAL_SCAN,
        scan_snapshot=scan,
        staged_path=staged_path,
        watchlist_path=watchlist_path,
        venue=venue,
        live_intake=False,
        now_utc=now_utc,
        expected_source=cast(_IntakeSource, quote_res["payload"]["data_source"]),
        observed_data_source=quote_res["observed_data_source"],
        observed_data_ts_utc_ms=quote_res["observed_data_ts_utc_ms"],
    )
    return {
        "ok": True,
        "reused": False,
        "alert_id": preset["alert_id"],
        "restored_alert_ids": preset.pop("restored_alert_ids", []),
        "feed": quote_res["feed"],
        "quote": quote_res["quote"],
        "preset": preset,
    }


def resolve_or_stage_symbol_alert(
    symbol_or_alert_id: str,
    *,
    side: Literal["BUY", "SELL"] = "BUY",
    staged_path: Path = DEFAULT_PACK_STAGED_PATH,
    watchlist_path: Path = DEFAULT_MOVERS_PATH,
    venue: str = "ALPACA",
    venue_profile: str | None = None,
    refresh_quote: bool = False,
    data_client: Any | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Resolve an active staged alert_id or stage a fresh BOATS/SIP preset for a symbol."""
    raw = symbol_or_alert_id.strip()
    if not raw:
        raise ValueError("symbol_or_alert_id must be non-empty")
    by_id = bool(_HEX_ALERT_ID_RE.fullmatch(raw))
    sym = "" if by_id else TvAlertV1._clean_symbol(raw)
    side_u = side.strip().upper()
    vu = venue.strip().upper()
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    cur_sess = _eng.classify_us_equity_session_et(int(now.timestamp() * 1_000_000_000))
    if (by_id or not refresh_quote) and cur_sess != "CLOSED":
        for cand_path in (staged_path, staged_path.parent / "staged_scan_presets.json"):
            if not cand_path.is_file():
                continue
            doc = read_staged_document(cand_path)
            if doc.get("semi_auto_confirmed") is True:
                continue
            for row in doc["presets"]:
                if not isinstance(row, Mapping):
                    continue
                if by_id:
                    if row.get("alert_id") != raw.lower():
                        continue
                elif (
                    row.get("symbol") != sym or row.get("side") != side_u or row.get("venue") != vu
                ):
                    continue
                if _expired(row, now, cur_sess):
                    continue
                try:
                    _check_staged_row(row, doc)
                except (ValueError, TypeError, ArithmeticError):
                    continue
                return {
                    "ok": True,
                    "reused": True,
                    "alert_id": row["alert_id"],
                    "preset": dict(row),
                }
    if by_id:
        return {
            "ok": False,
            "reused": False,
            "message": "No eligible active ID. Nothing was staged.",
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


def _alert_batch(raw: bytes | str) -> list[Any]:
    def invalid_number(value: str) -> None:
        raise ValueError(f"Invalid JSON number {value}")

    decoded = json.loads(
        raw, object_pairs_hook=_unique_keys, parse_float=Decimal, parse_constant=invalid_number
    )
    if decoded == []:
        raise ValueError("Alert batch must not be empty")
    return decoded if isinstance(decoded, list) else [decoded]


def _ingest_alerts(
    raw: bytes | str, *, staged_path: Path, watchlist_path: Path, venue: str
) -> dict[str, Any]:
    """Validate the full batch before storing it outside the order-facing tables."""
    from tier0_sota.live.paper_farm import open_bounded_duckdb

    items = _alert_batch(raw)
    receipt: dict[str, Any]
    if any(is_tv_display_alert_payload(item) for item in items):
        if not all(is_tv_display_alert_payload(item) for item in items):
            raise ValueError("Cannot mix display and TvAlertV1 messages")
        receipt = _build_read_only_display_alert_receipt(items)
    else:
        wl = _load_watchlist_manifest(watchlist_path)
        alerts = [
            {
                **validate_tv_alert_payload(item, watchlist_manifest=wl, venue=venue),
                "order_eligible": False,
                "stageable": False,
            }
            for item in items
        ]
        for alert in alerts:
            _check_replay_bar(alert)
            alert.pop("staged_at_utc")
        receipt = {
            "ok": True,
            "mode": "display_only",
            "display_alerts": alerts,
            "display_alert_count": len(alerts),
            "order_eligible": False,
            "staged_count": 0,
            "presets": [],
        }
    receipt["message"] = "Stored for display only. Nothing was staged."
    # A scan can legitimately share an ID with a pasted wire. Do not upsert by ID.
    rows = [
        (
            item.get("alert_id") or item.get("display_alert_id"),
            json.dumps(item, allow_nan=False, default=str),
        )
        for item in receipt["display_alerts"]
    ]
    db = _resolve_tv_audit_duckdb_path(staged_path)
    _require_native(db)
    db.parent.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(db) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            _ensure_presets_table(conn)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS tv_display_alerts (alert_id VARCHAR, "
                "status VARCHAR, payload JSON, received_at TIMESTAMPTZ)"
            )
            conn.executemany(
                "INSERT INTO tv_display_alerts VALUES (?, 'DISPLAY_ONLY', ?, CURRENT_TIMESTAMP)",
                rows,
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return receipt


def ingest_alerts_file(
    alert_file: Path,
    *,
    staged_path: Path = DEFAULT_STAGED_PATH,
    watchlist_path: Path = DEFAULT_WATCHLIST_PATH,
    venue: str = "IBKR",
) -> list[dict[str, Any]]:
    """Store alerts for display only and return the checked rows."""
    return _ingest_alerts(
        _read_regular_bytes_nofollow(alert_file),
        staged_path=staged_path,
        watchlist_path=watchlist_path,
        venue=venue,
    )["display_alerts"]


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

    movers_doc = _current_scan(watchlist_path, now_utc or datetime.now(UTC))
    if not movers_doc:
        raise ValueError("A current movers scan is required for first-hint staging")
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
                origin=PresetOrigin.SCAN,
                scan_snapshot=movers_doc,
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
        "restored_alert_ids": [aid for row in staged for aid in row.pop("restored_alert_ids", [])],
        "disarmed_false_alarms_count": len(disarmed_records),
        "disarm_reasons": disarmed_records,
        "decisive_min_score": float(min_decisive_score),
        "top_n": top_n,
        "venue": vu,
        "semi_auto_confirmed": False,
        "paper_only": True,
        "presets": staged,
    }


def _read_regular_bytes_nofollow(path: Path) -> bytes:
    """Read a regular file without following symlinks or Windows reparse points."""
    if not hasattr(os, "O_NOFOLLOW"):
        try:
            lst = os.lstat(os.fspath(path))
        except OSError as exc:
            raise ValueError(f"Missing or inaccessible file: {path}") from exc
        if not stat.S_ISREG(lst.st_mode) or (
            getattr(lst, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        ):
            raise ValueError(f"Symlink or reparse file refused: {path}")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise ValueError(f"Missing or symlinked file: {path}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Non-regular file refused: {path}")
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for validating, staging, quoting and pruning."""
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
    p.add_argument("--venue", default="IBKR")
    p.add_argument("--venue-profile", default=None)
    p.add_argument("--side", default="BUY", choices=("BUY", "SELL", "buy", "sell"))
    p.add_argument("--refresh-quote", action="store_true")
    p.add_argument("--print-alert-id", action="store_true")
    a = p.parse_args(argv)
    if a.stage_first_hint_top is not None:
        res = stage_first_hint_top_candidates(
            top_n=a.stage_first_hint_top,
            staged_path=a.staged_path,
            watchlist_path=a.watchlist_path,
            venue=a.venue,
            venue_profile=a.venue_profile,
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
    if a.quote_symbol:
        res = fetch_live_quote_stage_inputs(
            a.quote_symbol,
            side=cast(Literal["BUY", "SELL"], a.side.upper()),
            venue=a.venue,
            venue_profile=a.venue_profile,
            watchlist_path=a.watchlist_path,
        )
        print(json.dumps(res, indent=2))
        return
    if a.stage_symbol or a.resolve_symbol:
        if a.stage_symbol:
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
                a.resolve_symbol,
                side=cast(Literal["BUY", "SELL"], a.side.upper()),
                staged_path=a.staged_path,
                watchlist_path=a.watchlist_path,
                venue=a.venue,
                venue_profile=a.venue_profile,
                refresh_quote=a.refresh_quote,
            )
        if not res["ok"]:
            print(json.dumps(res, indent=2), file=sys.stderr if a.print_alert_id else sys.stdout)
            raise SystemExit(1)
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
        path = a.validate_display_alert
        data = sys.stdin.read() if path == "-" else _read_regular_bytes_nofollow(Path(path))
        result = _build_read_only_display_alert_receipt(_alert_batch(data))
    else:
        data = sys.stdin.read() if a.ingest_stdin else _read_regular_bytes_nofollow(a.ingest_file)
        result = _ingest_alerts(
            data, staged_path=a.staged_path, watchlist_path=a.watchlist_path, venue=a.venue
        )
    print(json.dumps(result, indent=2, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
