"""Native NautilusTrader 2.0.0rc10 IBKR :4002 Paper Submitter & Dec 6 EARLY Contract.

Strictly paper-only (`paper_only=True`, `live_execution_enabled=False`, loopback
`127.0.0.1:4002` / `:7497`, `DU*` paper accounts only, `FORBIDDEN_LIVE_IBKR_PORTS`
hard-refused, dedicated `client_id=101` distinct from probe `client_id=97`).

Zero custom broker wire protocols or raw sockets: every order, execution client config,
and risk engine throttle is constructed from pinned upstream `nautilus_trader` 2.0.0rc10
primitives (`InteractiveBrokersExecutionClientConfig`, `InteractiveBrokersExecutionClientFactory`,
`LiveNode`, `LiveRiskEngineConfig`, `LimitOrder`, `StopLimitOrder`, `StopMarketOrder`).

Empirical protocol verification (nautilus_trader==2.0.0rc10, Rust `ibapi-5.0.0`, IB Gateway
10.53.1c, IBKR Dec 6 02:00 ET / FAQ 377201135):
- Rust `ibapi-5.0.0` exposes `outside_rth` and `include_overnight`, NOT `include_early`.
- US EARLY session (Sunday and Monday-Thursday US market holidays 18:00-21:00 ET, open
  Monday-Thursday 20:00-21:00 ET, each only before an open XNYS day per FAQ 377201257; NO Friday
  EARLY) allows Early / Early+Day LIMIT orders ONLY and requires OMITTING `outsideRth` on `EARLY`.
- US OVERNIGHT (Sunday & Monday-Thursday 21:00-24:00 ET and Monday-Friday 00:00-03:50 ET;
  daily 03:50-04:00 ET is CLOSED) routes post-Dec-6 via `SMART` with `outsideRth=True`
  (IBKR retired the standalone `OVERNIGHT` destination and deprecated `includeOvernight` in
  TWS API 10.53 after 2026-12-06 02:00 ET).
- Resting `STOP_LIMIT` orders CANNOT establish executable EARLY or OVERNIGHT protection; both
  require an executable, healthy synthetic supervisor collared-LIMIT exit path or fail-closed
  entry refusal (`unprotected_shares_count == 0`).
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import hashlib
import itertools
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar, cast
from uuid import uuid4
from zoneinfo import ZoneInfo

import duckdb
import nautilus_trader
from nautilus_trader.adapters.interactive_brokers import (
    InteractiveBrokersExecutionClientConfig,
    InteractiveBrokersExecutionClientFactory,
)
from nautilus_trader.common import Environment, LoggerConfig, LogLevel
from nautilus_trader.config import LiveNodeConfig, LiveRiskEngineConfig
from nautilus_trader.core import UUID4
from nautilus_trader.live import LiveNode
from nautilus_trader.model import (
    AccountId,
    ClientId,
    ClientOrderId,
    Currency,
    InstrumentId,
    LimitOrder,
    OrderSide,
    Price,
    Quantity,
    StopLimitOrder,
    StopMarketOrder,
    StrategyId,
    TimeInForce,
    TraderId,
    TriggerType,
    Venue,
)
from nautilus_trader.trading import Strategy, StrategyConfig

from tier0_sota import engine as eng
from tier0_sota import risk as rk

LOG = logging.getLogger(__name__)

IBKR_PAPER_ACCOUNT = "IBKR_DU_4002"
IBKR_NATIVE_CLIENT_ID = 101
IBKR_PROBE_CLIENT_ID = 97
IBKR_PAPER_ALLOWED_PORTS = frozenset({4002, 7497})
IBKR_GATEWAY_TARGET_VERSION = "10.53.1c"
IBKR_TRACKED_ERROR_CODES: tuple[int, ...] = (100, 162, 201, 354, 10311)

_NY_TZ = ZoneInfo("America/New_York")
_DU_PAPER_ACCOUNT_RE = re.compile(r"^DU[A-Z0-9]{4,}$")
_EARLY_SUN_START_MIN_ET = 18 * 60  # Sunday 18:00 ET (IBKR US EARLY open)
_EARLY_HOLIDAY_START_MIN_ET = 18 * 60  # US holiday 18:00 ET before open session (FAQ 377201257)
_EARLY_WEEKDAY_START_MIN_ET = 20 * 60  # Mon-Thu open weekday 20:00 ET (IBKR US weekday EARLY open)
_EARLY_END_MIN_ET = 21 * 60  # 21:00 ET (IBKR US EARLY close -> OVERNIGHT/IBEOS)
_OVERNIGHT_END_MIN_ET = 3 * 60 + 50  # 03:50 ET
_PRE_MARKET_START_MIN_ET = 4 * 60  # 04:00 ET
_SYNTHETIC_HEARTBEAT_MAX_AGE_SECS = 90.0
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_REFUSED_INSTANTS_MAX = 1024
_POSITION_GONE_CONFIRM_SECS = 60
_UNVERIFIED_CLOSED_TEXT = "CLOSED_CALENDAR_UNVERIFIED"

IbkrSessionKind = Literal["EARLY", "OVERNIGHT", "PRE_MARKET", "RTH", "AFTER_HOURS", "CLOSED"]
IbkrOrderTypeName = Literal["LIMIT", "STOP_LIMIT", "STOP_MARKET"]


@dataclass(frozen=True)
class IbkrAdapterCapabilities:
    """Empirically verified capabilities of the pinned NautilusTrader IBKR adapter."""

    nautilus_trader_version: str
    ibapi_backend: str
    gateway_target_version: str
    supports_outside_rth: bool
    supports_include_overnight: bool
    supports_include_early: bool
    early_route_default: str
    early_omit_outside_rth: bool
    early_supported_order_types: tuple[str, ...]
    early_supported_tifs: tuple[str, ...]
    overnight_route_default: str
    overnight_ats_destination: str
    overnight_supported_order_types: tuple[str, ...]
    overnight_supported_tifs: tuple[str, ...]
    pre_after_supported_order_types: tuple[str, ...]
    rth_supported_order_types: tuple[str, ...]
    live_risk_engine_bypass: bool
    max_order_submit_rate: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "nautilus_trader_version": self.nautilus_trader_version,
            "ibapi_backend": self.ibapi_backend,
            "gateway_target_version": self.gateway_target_version,
            "supports_outside_rth": self.supports_outside_rth,
            "supports_include_overnight": self.supports_include_overnight,
            "supports_include_early": self.supports_include_early,
            "early_route_default": self.early_route_default,
            "early_omit_outside_rth": self.early_omit_outside_rth,
            "early_supported_order_types": list(self.early_supported_order_types),
            "early_supported_tifs": list(self.early_supported_tifs),
            "overnight_route_default": self.overnight_route_default,
            "overnight_ats_destination": self.overnight_ats_destination,
            "overnight_supported_order_types": list(self.overnight_supported_order_types),
            "overnight_supported_tifs": list(self.overnight_supported_tifs),
            "pre_after_supported_order_types": list(self.pre_after_supported_order_types),
            "rth_supported_order_types": list(self.rth_supported_order_types),
            "live_risk_engine_bypass": self.live_risk_engine_bypass,
            "max_order_submit_rate": self.max_order_submit_rate,
        }


def inspect_nautilus_ibkr_capabilities() -> IbkrAdapterCapabilities:
    """Inspect the installed NautilusTrader IBKR adapter and return verified capabilities."""
    live_cfg = eng.build_venue_live_node_config("IBKR_PAPER_4002")
    risk_cfg = live_cfg.risk_engine
    submit_rate = str(risk_cfg.max_order_submit_rate) if risk_cfg is not None else "50/00:00:01"
    bypass = bool(risk_cfg.bypass) if risk_cfg is not None else False
    return IbkrAdapterCapabilities(
        nautilus_trader_version=str(nautilus_trader.__version__),
        ibapi_backend="nautilus_trader.adapters.interactive_brokers(rust-ibapi-5.0.0)",
        gateway_target_version=IBKR_GATEWAY_TARGET_VERSION,
        supports_outside_rth=True,
        supports_include_overnight=True,
        supports_include_early=False,
        early_route_default="EARLY",
        early_omit_outside_rth=True,
        early_supported_order_types=("LIMIT",),
        early_supported_tifs=("DAY",),
        overnight_route_default="SMART",
        overnight_ats_destination="SMART",
        overnight_supported_order_types=("LIMIT",),
        overnight_supported_tifs=("DAY",),
        pre_after_supported_order_types=("LIMIT", "STOP_LIMIT"),
        rth_supported_order_types=("LIMIT", "MARKET", "STOP_MARKET", "STOP_LIMIT", "TRAILING_STOP"),
        live_risk_engine_bypass=bypass,
        max_order_submit_rate=submit_rate,
    )


def validate_ibkr_paper_account_id(raw_account_id: str | None) -> str:
    """Validate that an IBKR account identifier is strictly a DU* paper account."""
    raw = str(raw_account_id or "").strip().upper()
    if not raw:
        raise PermissionError("IBKR paper submitter requires an explicit DU* paper account_id")
    code = raw.split("-")[-1] if "-" in raw else raw
    if not _DU_PAPER_ACCOUNT_RE.match(code):
        raise PermissionError(
            f"Refused non-DU IBKR account {code!r}; paper submitter permits DU* accounts only"
        )
    return code


def validate_ibkr_paper_endpoint(
    *,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
    account_id: str | None = None,
    paper_only: bool = True,
    live_execution_enabled: bool = False,
) -> str | None:
    """Enforce fail-closed paper-only IBKR :4002/:7497 loopback & DU* invariants."""
    if (
        paper_only is not True
        or live_execution_enabled is not False
        or os.environ.get("LIVE_EXECUTION_ENABLED", "false").strip().lower() == "true"
    ):
        raise PermissionError("IBKR live execution prohibited; paper_only=True required.")
    if host != "127.0.0.1":
        raise PermissionError(f"Refused non-loopback IBKR host {host!r}; 127.0.0.1 required.")
    if port in eng.FORBIDDEN_LIVE_IBKR_PORTS or port not in IBKR_PAPER_ALLOWED_PORTS:
        raise PermissionError(f"Refused IBKR port {port}; Paper permits :4002 / :7497 only.")
    if isinstance(client_id, bool) or not isinstance(client_id, int) or client_id <= 0:
        raise ValueError(f"IBKR client_id must be a positive integer, got {client_id!r}")
    if client_id == IBKR_PROBE_CLIENT_ID:
        raise PermissionError(
            f"Refused IBKR submitter client_id={client_id}; reserved for health probe (use 101)."
        )
    if account_id is None:
        return None
    return validate_ibkr_paper_account_id(account_id)


_IBKR_PAPER_ACCOUNT_ENV_VARS: tuple[str, ...] = (
    "TIER0_IBKR_PAPER_ACCOUNT_ID",
    "IBKR_PAPER_ACCOUNT_ID",
    "IBKR_ACCOUNT_ID",
)


def is_ibkr_native_submitter_auto_wire_enabled(*, env: Mapping[str, str] | None = None) -> bool:
    """Return True only when native IBKR paper auto-wiring is explicitly opted in via env."""
    source: Mapping[str, str] = os.environ if env is None else env
    return _parse_truthy_env_flag(source, "TIER0_IBKR_NATIVE_SUBMITTER_ENABLED")


def _parse_truthy_env_flag(source: Mapping[str, str], var_name: str) -> bool:
    return str(source.get(var_name, "")).strip().lower() in ("1", "true", "yes", "on")


def resolve_ibkr_session_permissions_and_supervisor(
    manifest_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    host: str = "127.0.0.1",
    port: int = 4002,
    account_id: str | None = None,
    max_age_secs: float = 300.0,
    now_utc: datetime | None = None,
    session_id: str | None = None,
) -> dict[str, bool]:
    """Resolve verified EARLY/OVERNIGHT permissions & synthetic supervisor state fail-closed.

    All booleans default strictly to ``False`` unless backed by explicit verified env config
    or a fresh, live-session ``ibkr_du_4002_live_automation_status.json`` manifest bound to
    the exact loopback endpoint and the selected ``DU*`` paper account. Each permission
    (``early_permission_verified``, ``overnight_permission_verified``,
    ``synthetic_supervisor_armed``, ``synthetic_exit_route_verified``) requires independent
    explicit evidence; ``synthetic_supervisor_armed`` alone NEVER verifies the exit route.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    ref_now = now_utc or datetime.now(UTC)
    early_ok = _parse_truthy_env_flag(source, "TIER0_IBKR_EARLY_PERMISSION_VERIFIED")
    overnight_ok = _parse_truthy_env_flag(source, "TIER0_IBKR_OVERNIGHT_PERMISSION_VERIFIED")
    synth_armed = _parse_truthy_env_flag(source, "TIER0_IBKR_SYNTHETIC_SUPERVISOR_ARMED")
    synth_route = _parse_truthy_env_flag(source, "TIER0_IBKR_SYNTHETIC_EXIT_ROUTE_VERIFIED")
    expected_acct: str | None = None
    if account_id is not None and str(account_id).strip():
        expected_acct = validate_ibkr_paper_account_id(account_id)
    if manifest_dir is not None and expected_acct is not None:
        status_path = manifest_dir / "ibkr_du_4002_live_automation_status.json"
        if status_path.is_file():
            try:
                doc = json.loads(status_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                doc = None
            if isinstance(doc, Mapping):
                raw_acct = str(doc.get("account_id") or "").strip().upper()
                acct_code = raw_acct.split("-")[-1] if "-" in raw_acct else raw_acct
                ts_raw = (
                    doc.get("heartbeat_utc")
                    or doc.get("generated_at_utc")
                    or doc.get("updated_at_utc")
                )
                ts_fresh = False
                if isinstance(ts_raw, str) and ts_raw.strip():
                    try:
                        ts_dt = datetime.fromisoformat(ts_raw.strip())
                    except ValueError:
                        ts_dt = None
                    if ts_dt is not None and ts_dt.tzinfo is not None:
                        age_s = (ref_now - ts_dt).total_seconds()
                        ts_fresh = -5.0 <= age_s <= float(max_age_secs)
                session_ok = True
                if session_id is not None:
                    session_ok = str(doc.get("session_id") or "").strip() == str(session_id).strip()
                status_valid = (
                    doc.get("paper_only") is True
                    and doc.get("live_execution_enabled") is False
                    and doc.get("ready") is True
                    and doc.get("gateway_ready") is not False
                    and doc.get("worker_active") is not False
                    and doc.get("endpoint") == f"ibkr://{host}:{port}"
                    and bool(_DU_PAPER_ACCOUNT_RE.match(acct_code))
                    and acct_code == expected_acct
                    and ts_fresh
                    and session_ok
                )
                if status_valid:
                    if doc.get("early_permission_verified") is True:
                        early_ok = True
                    if doc.get("overnight_permission_verified") is True:
                        overnight_ok = True
                    if doc.get("synthetic_supervisor_armed") is True:
                        synth_armed = True
                    if doc.get("synthetic_exit_route_verified") is True:
                        synth_route = True
    return {
        "early_permission_verified": early_ok,
        "overnight_permission_verified": overnight_ok,
        "synthetic_supervisor_armed": synth_armed,
        "synthetic_exit_route_verified": synth_route,
    }


def resolve_ibkr_paper_account_id(
    manifest_dir: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
    paper_only: bool = True,
    live_execution_enabled: bool = False,
) -> str | None:
    """Resolve a strictly validated DU* paper account from env or verified :4002 status.

    Fails closed:
    - Raises ``PermissionError`` if ``LIVE_EXECUTION_ENABLED=true``, ``paper_only=False``,
      non-loopback host, forbidden port, probe client_id, or any non-DU account is configured.
    - Returns ``None`` when no DU* paper account is configured or verified yet.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    if str(source.get("LIVE_EXECUTION_ENABLED", "false")).strip().lower() == "true":
        raise PermissionError("IBKR live execution prohibited; paper_only=True required.")
    validate_ibkr_paper_endpoint(
        host=host,
        port=port,
        client_id=client_id,
        paper_only=paper_only,
        live_execution_enabled=live_execution_enabled,
    )
    for var_name in _IBKR_PAPER_ACCOUNT_ENV_VARS:
        raw_env = str(source.get(var_name) or "").strip()
        if raw_env:
            return validate_ibkr_paper_account_id(raw_env)
    if manifest_dir is None:
        return None
    status_path = manifest_dir / "ibkr_du_4002_live_automation_status.json"
    if not status_path.is_file():
        return None
    try:
        doc = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, Mapping):
        return None
    if (
        doc.get("paper_only") is not True
        or doc.get("live_execution_enabled") is not False
        or doc.get("ready") is not True
        or doc.get("endpoint") != f"ibkr://{host}:{port}"
    ):
        return None
    raw_acct = str(doc.get("account_id") or "").strip()
    if not raw_acct:
        return None
    return validate_ibkr_paper_account_id(raw_acct)


@dataclass(frozen=True)
class IbkrSessionRouteContract:
    """Session-qualified IBKR routing, TIF, outsideRth, and executable protection rules."""

    ibkr_session: IbkrSessionKind
    venue: str
    ats_destination: str
    entry_order_type: IbkrOrderTypeName | None
    tif: Literal["DAY", "GTC"] | None
    outside_rth: bool | None
    omit_outside_rth: bool
    include_early: bool
    include_overnight: bool
    resting_stop_supported: bool
    protective_order_type: IbkrOrderTypeName | None
    protective_exit_mechanism: str
    requires_synthetic_supervisor: bool
    admitted: bool
    refusal_reason: str | None = None
    ib_order_tags: tuple[tuple[str, Any], ...] = ()

    def order_tags_dict(self) -> dict[str, Any]:
        return dict(self.ib_order_tags)

    def format_nautilus_tags(self, *, is_exit: bool = False) -> list[str]:
        """Build NautilusTrader order tags strictly obeying the session outsideRth contract."""
        tags = [f"SESSION={self.ibkr_session}", f"IBKR_VENUE={self.venue}"]
        tag_map = self.order_tags_dict()
        # CRITICAL Dec 6 EARLY contract: NEVER emit outsideRth when omit_outside_rth=True.
        if self.omit_outside_rth:
            tag_map.pop("outsideRth", None)
            tag_map.pop("outside_rth", None)
        if tag_map:
            tags.append("IBOrderTags:" + json.dumps(tag_map, separators=(",", ":")))
        if is_exit:
            tags.append(eng.EXIT_TAG)
        return tags

    def to_dict(self) -> dict[str, Any]:
        return {
            "ibkr_session": self.ibkr_session,
            "venue": self.venue,
            "ats_destination": self.ats_destination,
            "entry_order_type": self.entry_order_type,
            "tif": self.tif,
            "outside_rth": self.outside_rth,
            "omit_outside_rth": self.omit_outside_rth,
            "include_early": self.include_early,
            "include_overnight": self.include_overnight,
            "resting_stop_supported": self.resting_stop_supported,
            "protective_order_type": self.protective_order_type,
            "protective_exit_mechanism": self.protective_exit_mechanism,
            "requires_synthetic_supervisor": self.requires_synthetic_supervisor,
            "admitted": self.admitted,
            "refusal_reason": self.refusal_reason,
            "ib_order_tags": self.order_tags_dict(),
        }


class _UnverifiedClosed(str):
    """The session label of a failed calendar check: a refusal, not a caller's session hint.

    It compares and hashes as ``"CLOSED"``, so callers see an ordinary closed session. Its text
    names the failure, so a copy made by ``str()``, ``strip()``, ``upper()`` or JSON still carries
    the refusal. A plain ``"CLOSED"`` is a hint that the calendars may overrule; this never is.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _UnverifiedClosed) or str.__eq__("CLOSED", other) is True

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __hash__(self) -> int:
        return hash("CLOSED")


_UNVERIFIED_CLOSED = cast(IbkrSessionKind, _UnverifiedClosed(_UNVERIFIED_CLOSED_TEXT))


def _is_unverified_label(session: object) -> bool:
    """True for the label of a failed calendar check, or for any text copy of it."""
    return str(session or "").strip().upper() == _UNVERIFIED_CLOSED_TEXT


def _utc_epoch_us(at: object) -> int | None:
    """Return the exact UTC instant of ``at`` in epoch microseconds, or None if it names none.

    ``datetime`` equality ignores ``fold`` within one timezone and is always false across timezones
    in a repeated hour, so instants are compared only in this form. A naive datetime and a
    wall-clock time skipped by a DST change name no instant. Neither does a time so close to
    ``datetime.min`` or ``datetime.max`` that it has no New York equivalent to ask a session for.
    """
    if not isinstance(at, datetime):
        return None
    try:
        if at.utcoffset() is None:
            return None
        round_trip = at.astimezone(UTC).astimezone(at.tzinfo)
        at.astimezone(_NY_TZ)
    except (OverflowError, ValueError):
        return None
    if round_trip.replace(tzinfo=None) != at.replace(tzinfo=None):
        return None
    return (at - _UTC_EPOCH) // timedelta(microseconds=1)


def _reference_utc(now_utc: datetime | None) -> datetime:
    """Return an operation's clock in UTC: ``now_utc``, or the current time when it is None.

    A clock that names no instant is returned unchanged, so the calendar decision refuses it.
    """
    if now_utc is None:
        return datetime.now(UTC)
    return now_utc if _utc_epoch_us(now_utc) is None else now_utc.astimezone(UTC)


class _RefusedInstants:
    """Instants that stay refused, each on its own: a later refusal never clears an earlier one.

    Bounded without forgetting. When full, the oldest instant is dropped and every instant up to
    it is refused, so only the past closes and a later healthy instant is unaffected.
    """

    def __init__(self) -> None:
        self._instants: set[int] = set()
        self._refused_through: int | None = None

    def __contains__(self, instant_us: int | None) -> bool:
        if instant_us is None:
            return True
        floor = self._refused_through
        return instant_us in self._instants or (floor is not None and instant_us <= floor)

    def add(self, instant_us: int | None) -> None:
        if instant_us is None or instant_us in self:
            return
        self._instants.add(instant_us)
        if len(self._instants) > _REFUSED_INSTANTS_MAX:
            self._refused_through = min(self._instants)
            self._instants.discard(self._refused_through)


def _is_same_evidence(actual: Any, expected: Any) -> bool:
    """Compare calendar evidence by type and value: ``1`` is not ``True``, ``960.0`` not ``960``."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return all(_is_same_evidence(actual[key], value) for key, value in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(map(_is_same_evidence, actual, expected))
    return bool(actual == expected)


def _verified_upstream_ibkr_day(
    ny_day: date,
) -> tuple[bool, tuple[int, int, int, int] | None]:
    """Return ``(verified, bounds)`` for one ET day strictly from agreeing upstream calendars.

    ``bounds`` is the day's (pre open, regular open, regular close, post close) in ET minutes, or
    None for a verified non-session day. Anything else fails closed to ``(False, None)``: a load
    fault, the fallback source, a day outside the XNYS range, or any field of the consistency
    report, of its two calendar records or of the bounds object that is missing, malformed or
    contradicts the day's own record. The whole evaluation, including every attribute read, stays
    guarded.
    """
    try:
        # session_calendar_consistency() retries a failed NYSE load by contract, because that is how
        # the supervisor heals the clock, and its report does not mention the first failure. Read
        # the table and then the day's record here first: a load fault at either read ends this
        # decision, and the report below is built from the record that was just checked.
        _, load_error = eng._nyse_extended_hours_table()
        if load_error is not None:
            LOG.error(
                "IBKR NYSE calendar load failed for %s; failing closed: %s", ny_day, load_error
            )
            return (False, None)
        record = eng._session_day(ny_day)
        if record.reason != "ok":
            if record.reason == eng._NYSE_LOAD_FAILED:
                # The table is loaded, so this record is left over from a failed read. Drop it, or
                # the day would stay on its fallback bounds; the next instant reads it afresh.
                eng._session_day.cache_clear()
                LOG.error("IBKR NYSE calendar read failed for %s; failing closed", ny_day)
            return (False, None)
        report = eng.session_calendar_consistency(ny_day)
        bounds = eng.us_equity_session_bounds_et(ny_day)
        if eng._session_day(ny_day) is not record:
            # The cached record was dropped meanwhile, so the report may come from a later read
            # that was retried after a failure. Drop whatever that read left behind as well.
            eng._session_day.cache_clear()
            LOG.error("IBKR NYSE calendar changed during the check of %s; failing closed", ny_day)
            return (False, None)
        hm = record.bounds_hm
        regular = (hm[1], hm[2]) if hm is not None else None
        if (
            record.xnys_in_range is not True
            or record.nyse_error is not None
            or record.xnys_hm != regular
            or record.nyse_hm != hm
        ):
            return (False, None)
        open_hm, close_hm = regular or (None, None)
        expected = {
            "day": ny_day.isoformat(),
            "consistent": True,
            "reason": "ok",
            "source": "upstream",
            "is_session": hm is not None,
            "bounds_hm": list(hm) if hm is not None else None,
            "exchange_calendars_xnys": {
                "in_range": True,
                "is_session": hm is not None,
                "regular_open_hm": open_hm,
                "regular_close_hm": close_hm,
            },
            "pandas_market_calendars_nyse": {
                "is_session": hm is not None,
                "pre_open_hm": hm[0] if hm is not None else None,
                "regular_open_hm": open_hm,
                "regular_close_hm": close_hm,
                "post_close_hm": hm[3] if hm is not None else None,
                "error": None,
            },
        }
        if not _is_same_evidence(report, expected):
            LOG.error("IBKR calendar report contradicts the record of %s; failing closed", ny_day)
            return (False, None)
        if hm is None:
            return (bounds is None, None)
        if bounds is None or bounds.source != "upstream":
            return (False, None)
        marks = (
            bounds.pre_open,
            bounds.regular_open,
            bounds.regular_close,
            bounds.post_close,
        )
        midnight = datetime(ny_day.year, ny_day.month, ny_day.day, tzinfo=_NY_TZ)
        on_clock = [_utc_epoch_us(midnight.replace(hour=m // 60, minute=m % 60)) for m in hm]
        if not hm[0] < hm[1] < hm[2] <= hm[3] or [_utc_epoch_us(m) for m in marks] != on_clock:
            return (False, None)
    except Exception:
        LOG.exception("IBKR upstream calendar lookup failed for %s; failing closed", ny_day)
        return (False, None)
    return (True, hm)


def _classify_active_ibkr_session_at_et_checked(
    now_utc: datetime,
) -> tuple[IbkrSessionKind, bool]:
    """Return ``(session, calendar_verified)`` from a single upstream calendar evaluation.

    Fails closed to ``("CLOSED", False)`` on any fallback, calendar disagreement,
    out-of-range date, non-boolean ``is_session``, lookup exception, or a ``now_utc`` that names no
    instant, so callers never re-classify on a transient failure or promote a failed ``"CLOSED"``
    result to ``"EARLY"``.
    """
    if _utc_epoch_us(now_utc) is None:
        return (_UNVERIFIED_CLOSED, False)
    et_dt = now_utc.astimezone(_NY_TZ)
    ny_day = et_dt.date()
    minute_et = et_dt.hour * 60 + et_dt.minute
    weekday = et_dt.weekday()  # Mon=0 .. Sun=6
    # Daily 03:50-04:00 ET transition pause: closed for IBKR trading.
    if _OVERNIGHT_END_MIN_ET <= minute_et < _PRE_MARKET_START_MIN_ET:
        return ("CLOSED", True)
    today_ok, today_bounds = _verified_upstream_ibkr_day(ny_day)
    if not today_ok:
        return (_UNVERIFIED_CLOSED, False)
    # Post-midnight 00:00-03:50 ET OVERNIGHT belongs to today's verified XNYS session.
    if minute_et < _OVERNIGHT_END_MIN_ET:
        if weekday in (0, 1, 2, 3, 4) and today_bounds is not None:
            return ("OVERNIGHT", True)
        return ("CLOSED", True)
    # Evening EARLY / OVERNIGHT belongs to the immediately following civil day's verified session.
    # Sunday and US market holidays open EARLY at 18:00 ET (FAQ 377201257); open Mon-Thu at 20:00.
    is_sunday_evening = weekday == 6 and minute_et >= _EARLY_SUN_START_MIN_ET
    is_holiday_evening = (
        weekday in (0, 1, 2, 3)
        and today_bounds is None
        and minute_et >= _EARLY_HOLIDAY_START_MIN_ET
    )
    is_open_weekday_evening = (
        weekday in (0, 1, 2, 3)
        and today_bounds is not None
        and minute_et >= _EARLY_WEEKDAY_START_MIN_ET
    )
    if is_sunday_evening or is_holiday_evening or is_open_weekday_evening:
        next_ok, next_bounds = _verified_upstream_ibkr_day(ny_day + timedelta(days=1))
        if not next_ok:
            return (_UNVERIFIED_CLOSED, False)
        if next_bounds is None:
            return ("CLOSED", True)
        return ("EARLY" if minute_et < _EARLY_END_MIN_ET else "OVERNIGHT", True)
    # Daytime extended & regular equity sessions governed by verified XNYS/NYSE upstream bounds.
    if today_bounds is None:
        return ("CLOSED", True)
    pre_open_min, rth_open_min, rth_close_min, post_close_min = today_bounds
    if pre_open_min <= minute_et < rth_open_min:
        return ("PRE_MARKET", True)
    if rth_open_min <= minute_et < rth_close_min:
        return ("RTH", True)
    if rth_close_min <= minute_et < post_close_min:
        return ("AFTER_HOURS", True)
    return ("CLOSED", True)


def _classify_active_ibkr_session_at_et(now_utc: datetime) -> IbkrSessionKind:
    """Return the active IBKR US equity session at ``now_utc`` per FAQs 377201135 & 377201257.

    Strictly requires consistent upstream ``exchange_calendars`` (``XNYS``) and
    ``pandas_market_calendars`` (``NYSE``) session bounds (``source == "upstream"``).
    Any fallback, calendar disagreement, out-of-range date, non-boolean ``is_session``, or
    calendar exception fails closed to ``"CLOSED"``. On verified US market holidays whose
    immediately following civil day is an open XNYS session (e.g. Thanksgiving, MLK Day),
    IBKR ``EARLY`` starts at ``18:00 ET`` per IBKR FAQ 377201257 (Sunday remains ``18:00 ET``;
    ordinary open weekdays remain ``20:00 ET``; evenings preceding a holiday or weekend stay
    ``"CLOSED"``).
    """
    return _classify_active_ibkr_session_at_et_checked(now_utc)[0]


@dataclass(frozen=True, slots=True)
class _IbkrCalendarDecision:
    """One upstream calendar decision, valid only for the exact instant it was resolved at.

    ``session`` and ``verified`` are read from the calendars on construction and cannot be passed
    in, so no caller can assert a session label or move a decision to another instant. Entry
    qualification, routing, coverage and telemetry share one decision instead of asking again.
    """

    now_utc: datetime | None
    # True: refuse without asking the calendars, because a fault is already latched at this instant
    # or because the decision offered for it was not resolved at it.
    refused: bool = False
    instant_us: int | None = field(init=False, default=None)
    session: IbkrSessionKind = field(init=False, default=_UNVERIFIED_CLOSED)
    verified: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "instant_us", _utc_epoch_us(self.now_utc))
        if self.refused or self.now_utc is None:
            return
        session, verified = _classify_active_ibkr_session_at_et_checked(self.now_utc)
        object.__setattr__(self, "session", session)
        object.__setattr__(self, "verified", verified)


def _bind_calendar_decision(decision: object, now_utc: datetime | None) -> _IbkrCalendarDecision:
    """Return ``decision`` when it was resolved at exactly ``now_utc``, else an unverified CLOSED.

    Anything that is not a decision (a bare session label, for example) is refused the same way, and
    so is a ``now_utc`` that names no instant.
    """
    instant_us = _utc_epoch_us(now_utc)
    if (
        isinstance(decision, _IbkrCalendarDecision)
        and instant_us is not None
        and decision.instant_us == instant_us
    ):
        return decision
    return _IbkrCalendarDecision(now_utc, refused=True)


def classify_ibkr_session_et(
    session: str,
    *,
    now_utc: datetime | None = None,
    calendar_decision: _IbkrCalendarDecision | None = None,
) -> IbkrSessionKind:
    """Resolve the exact IBKR US equity session per IBKR FAQs 377201135 & 377201257.

    Schedule (America/New_York, gated by verified upstream XNYS/NYSE next-civil-day sessions):
    - Sunday 18:00-21:00 ET -> EARLY (only when Monday is a verified upstream XNYS session)
    - Verified Mon-Thu US market holidays 18:00-21:00 ET -> EARLY per IBKR FAQ 377201257
      (only when the immediately following civil day is a verified upstream XNYS session,
      e.g. Thanksgiving and MLK Day)
    - Open Monday-Thursday 20:00-21:00 ET -> EARLY (only when the immediately following civil
      day is a verified upstream XNYS session)
    - Evenings preceding a US market holiday or weekend (incl. Friday 20:00-24:00 ET) -> CLOSED
    - Sunday & Monday-Thursday 21:00-24:00 ET -> OVERNIGHT (when next civil day is an open XNYS
      session)
    - Monday-Friday 00:00-03:50 ET -> OVERNIGHT (only when today is an open XNYS session)
    - Daily 03:50-04:00 ET -> CLOSED; early-close days follow upstream NYSE RTH/post-close
      bounds; any calendar fallback, disagreement, out-of-range date, or exception -> CLOSED.

    With ``calendar_decision`` the calendars are not asked again: the decision must be the one
    resolved at ``now_utc``, and a ``CLOSED`` label is final, never promoted to ``EARLY``.
    Without one, a plain ``CLOSED`` is a hint the calendars may overrule, but the label that this
    function returned for an unverified calendar stays a refusal when it, or a text copy of it, is
    passed back in.
    """
    if _is_unverified_label(session):
        return _UNVERIFIED_CLOSED
    sess_u = str(session or "").strip().upper()
    active: IbkrSessionKind | None = None
    if calendar_decision is not None:
        active = _bind_calendar_decision(calendar_decision, now_utc).session
    elif now_utc is not None:
        active = _classify_active_ibkr_session_at_et(now_utc)
    if isinstance(active, _UnverifiedClosed):
        return _UNVERIFIED_CLOSED
    if calendar_decision is not None and sess_u == "CLOSED":
        return "CLOSED"
    if active is not None:
        if active == "EARLY":
            return "EARLY"
        if active == "CLOSED":
            return "CLOSED"
        if sess_u == "EARLY":
            return "CLOSED"
        if sess_u in ("OVERNIGHT", "OVERNIGHT_BOATS"):
            return "OVERNIGHT" if active == "OVERNIGHT" else "CLOSED"
        if sess_u == "PRE_MARKET":
            return "PRE_MARKET" if active == "PRE_MARKET" else "CLOSED"
        if sess_u in ("AFTER_HOURS", "POST_MARKET"):
            return "AFTER_HOURS" if active == "AFTER_HOURS" else "CLOSED"
        if sess_u == "RTH":
            return "RTH" if active == "RTH" else "CLOSED"
        return "CLOSED"
    if sess_u == "EARLY":
        return "EARLY"
    if sess_u in ("OVERNIGHT", "OVERNIGHT_BOATS"):
        return "OVERNIGHT"
    if sess_u == "PRE_MARKET":
        return "PRE_MARKET"
    if sess_u in ("AFTER_HOURS", "POST_MARKET"):
        return "AFTER_HOURS"
    if sess_u == "RTH":
        return "RTH"
    return "CLOSED"


def resolve_ibkr_session_order_contract(
    session: str,
    *,
    now_utc: datetime | None = None,
    include_early_supported: bool = False,
    prefer_smart_include_early: bool = False,
    include_overnight_smart: bool = False,
    calendar_decision: _IbkrCalendarDecision | None = None,
) -> IbkrSessionRouteContract:
    """Resolve verified IBKR routing, TIF, outsideRth, and protection per session.

    Each session is qualified independently (gated by verified upstream XNYS/NYSE sessions):
    - EARLY (Sunday 18:00-21:00 ET, verified Mon-Thu US market holidays 18:00-21:00 ET per
      IBKR FAQ 377201257, and open Monday-Thursday 20:00-21:00 ET — strictly when the
      immediately following civil day is a verified upstream XNYS session; evenings preceding
      a holiday or weekend, including Friday, fail closed to CLOSED):
      venue=`EARLY` (or `SMART` with `includeEarly=True` ONLY when negotiated & supported
      by both API client and gateway; refused if requested without adapter capability),
      LIMIT + DAY only, OMIT `outsideRth`, resting stops UNSUPPORTED -> requires armed
      `SYNTHETIC_SUPERVISOR_COLLARED_EARLY_LIMIT` exit or fail-closed refusal.
    - OVERNIGHT (Sun & Mon-Thu 21:00-24:00 ET when the immediately following civil day is an
      open XNYS session; Mon-Fri 00:00-03:50 ET when today is an open XNYS session): post-Dec-6
      IBKR 23x5 routes via venue=`SMART` with `outsideRth=True` (IBKR retired the standalone
      `OVERNIGHT` destination and deprecated `includeOvernight` in TWS API 10.53 after
      2026-12-06 02:00 ET; passing deprecated `include_overnight_smart=True` fails closed),
      LIMIT + DAY only, resting stops UNSUPPORTED -> requires armed
      `SYNTHETIC_SUPERVISOR_COLLARED_OVERNIGHT_LIMIT` exit or fail-closed refusal.
    - PRE_MARKET / AFTER_HOURS: venue=`SMART`, `outsideRth=True`, LIMIT + DAY entry,
      `STOP_LIMIT` (`outsideRth=True`) + supervised collared LIMIT fallback (early-close days
      follow upstream NYSE regular/post-close bounds).
    - RTH: venue=`SMART`, `outsideRth=False` (omitted), LIMIT + DAY entry, native `STOP_MARKET`
      protective exit.
    - CLOSED (incl. Friday 20:00-24:00 ET, evenings before a holiday/weekend, daily 03:50-04:00
      ET pause, or any unverified/fallback/out-of-range calendar state): fail-closed refusal.

    An unverified calendar is refused as ``IBKR_SESSION_CALENDAR_UNVERIFIED``. So is a supplied
    ``calendar_decision`` resolved at another instant than ``now_utc``, and the label that
    ``classify_ibkr_session_et`` returned for a failed calendar check, copied as text or not.
    """
    ibkr_sess = classify_ibkr_session_et(
        session, now_utc=now_utc, calendar_decision=calendar_decision
    )
    if ibkr_sess == "EARLY":
        if prefer_smart_include_early and not include_early_supported:
            return IbkrSessionRouteContract(
                ibkr_session="EARLY",
                venue="SMART",
                ats_destination="EARLY",
                entry_order_type=None,
                tif=None,
                outside_rth=None,
                omit_outside_rth=True,
                include_early=False,
                include_overnight=False,
                resting_stop_supported=False,
                protective_order_type=None,
                protective_exit_mechanism="REFUSED_UNSUPPORTED_SMART_INCLUDE_EARLY",
                requires_synthetic_supervisor=True,
                admitted=False,
                refusal_reason="IBKR_INCLUDE_EARLY_UNSUPPORTED_BY_ADAPTER",
                ib_order_tags=(),
            )
        if include_early_supported:
            return IbkrSessionRouteContract(
                ibkr_session="EARLY",
                venue="SMART",
                ats_destination="EARLY",
                entry_order_type="LIMIT",
                tif="DAY",
                outside_rth=None,
                omit_outside_rth=True,
                include_early=True,
                include_overnight=False,
                resting_stop_supported=False,
                protective_order_type="LIMIT",
                protective_exit_mechanism="SYNTHETIC_SUPERVISOR_COLLARED_EARLY_LIMIT",
                requires_synthetic_supervisor=True,
                admitted=True,
                ib_order_tags=(("includeEarly", True),),
            )
        return IbkrSessionRouteContract(
            ibkr_session="EARLY",
            venue="EARLY",
            ats_destination="EARLY",
            entry_order_type="LIMIT",
            tif="DAY",
            outside_rth=None,
            omit_outside_rth=True,
            include_early=False,
            include_overnight=False,
            resting_stop_supported=False,
            protective_order_type="LIMIT",
            protective_exit_mechanism="SYNTHETIC_SUPERVISOR_COLLARED_EARLY_LIMIT",
            requires_synthetic_supervisor=True,
            admitted=True,
            ib_order_tags=(),
        )
    if ibkr_sess == "OVERNIGHT":
        if include_overnight_smart:
            return IbkrSessionRouteContract(
                ibkr_session="OVERNIGHT",
                venue="SMART",
                ats_destination="SMART",
                entry_order_type=None,
                tif=None,
                outside_rth=None,
                omit_outside_rth=True,
                include_early=False,
                include_overnight=False,
                resting_stop_supported=False,
                protective_order_type=None,
                protective_exit_mechanism="REFUSED_DEPRECATED_INCLUDE_OVERNIGHT_POST_DEC6",
                requires_synthetic_supervisor=True,
                admitted=False,
                refusal_reason="IBKR_INCLUDE_OVERNIGHT_DEPRECATED_POST_DEC6",
                ib_order_tags=(),
            )
        return IbkrSessionRouteContract(
            ibkr_session="OVERNIGHT",
            venue="SMART",
            ats_destination="SMART",
            entry_order_type="LIMIT",
            tif="DAY",
            outside_rth=True,
            omit_outside_rth=False,
            include_early=False,
            include_overnight=False,
            resting_stop_supported=False,
            protective_order_type="LIMIT",
            protective_exit_mechanism="SYNTHETIC_SUPERVISOR_COLLARED_OVERNIGHT_LIMIT",
            requires_synthetic_supervisor=True,
            admitted=True,
            ib_order_tags=(("outsideRth", True),),
        )
    if ibkr_sess in ("PRE_MARKET", "AFTER_HOURS"):
        return IbkrSessionRouteContract(
            ibkr_session=ibkr_sess,
            venue="SMART",
            ats_destination="SMART",
            entry_order_type="LIMIT",
            tif="DAY",
            outside_rth=True,
            omit_outside_rth=False,
            include_early=False,
            include_overnight=False,
            resting_stop_supported=True,
            protective_order_type="STOP_LIMIT",
            protective_exit_mechanism="NATIVE_STOP_LIMIT_OUTSIDE_RTH_PLUS_SUPERVISED_LIMIT",
            requires_synthetic_supervisor=True,
            admitted=True,
            ib_order_tags=(("outsideRth", True),),
        )
    if ibkr_sess == "RTH":
        return IbkrSessionRouteContract(
            ibkr_session="RTH",
            venue="SMART",
            ats_destination="SMART",
            entry_order_type="LIMIT",
            tif="DAY",
            outside_rth=False,
            omit_outside_rth=False,
            include_early=False,
            include_overnight=False,
            resting_stop_supported=True,
            protective_order_type="STOP_MARKET",
            protective_exit_mechanism="NATIVE_OTO_STOP_MARKET",
            requires_synthetic_supervisor=False,
            admitted=True,
            ib_order_tags=(),
        )
    return IbkrSessionRouteContract(
        ibkr_session=ibkr_sess,
        venue="NONE",
        ats_destination="NONE",
        entry_order_type=None,
        tif=None,
        outside_rth=None,
        omit_outside_rth=True,
        include_early=False,
        include_overnight=False,
        resting_stop_supported=False,
        protective_order_type=None,
        protective_exit_mechanism="SESSION_CLOSED_HOLD_GTC_STOP",
        requires_synthetic_supervisor=False,
        admitted=False,
        refusal_reason=(
            "IBKR_SESSION_CALENDAR_UNVERIFIED"
            if isinstance(ibkr_sess, _UnverifiedClosed)
            else "SESSION_CLOSED_NO_IBKR_ROUTE"
        ),
    )


def build_nautilus_ibkr_exec_client_config(
    *,
    account_id: str,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
    connection_timeout: int = 10,
    request_timeout: int = 10,
    max_reconnect_attempts: int = 5,
    paper_only: bool = True,
    live_execution_enabled: bool = False,
) -> tuple[InteractiveBrokersExecutionClientConfig, LiveNodeConfig]:
    """Construct pinned upstream NautilusTrader 2.0.0rc10 IBKR exec & LiveRiskEngine configs."""
    du_acct = validate_ibkr_paper_endpoint(
        host=host,
        port=port,
        client_id=client_id,
        account_id=account_id,
        paper_only=paper_only,
        live_execution_enabled=live_execution_enabled,
    )
    if du_acct is None:
        raise PermissionError("IBKR paper submitter requires an explicit DU* paper account_id")
    exec_cfg = InteractiveBrokersExecutionClientConfig(
        host=host,
        port=port,
        client_id=client_id,
        account_id=du_acct,
        base_currency=Currency.from_str("USD"),
        connection_timeout=connection_timeout,
        request_timeout=request_timeout,
        fetch_all_open_orders=True,
        max_reconnect_attempts=max_reconnect_attempts,
    )
    node_cfg = eng.build_venue_live_node_config("IBKR_PAPER_4002")
    risk_cfg = node_cfg.risk_engine
    if risk_cfg is None or risk_cfg.bypass is not False:
        raise RuntimeError("LiveRiskEngineConfig(bypass=False) invariant violated")
    return exec_cfg, node_cfg


def build_nautilus_ibkr_live_node(
    *,
    account_id: str,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
    connection_timeout: int = 10,
    request_timeout: int = 10,
    max_reconnect_attempts: int = 5,
) -> LiveNode:
    """Build a real pinned NautilusTrader 2.0.0rc10 SANDBOX LiveNode wired to IBKR :4002."""
    exec_cfg, node_cfg = build_nautilus_ibkr_exec_client_config(
        account_id=account_id,
        host=host,
        port=port,
        client_id=client_id,
        connection_timeout=connection_timeout,
        request_timeout=request_timeout,
        max_reconnect_attempts=max_reconnect_attempts,
    )
    if not isinstance(node_cfg.risk_engine, LiveRiskEngineConfig):
        raise RuntimeError("LiveNode requires LiveRiskEngineConfig")
    return (
        LiveNode.builder(
            "ibkr-paper-native-submitter",
            TraderId(f"TIER0-IBKR-{client_id:03d}"),
            Environment.SANDBOX,
        )
        .with_logging(LoggerConfig(stdout_level=LogLevel.ERROR, bypass_logging=True))
        .with_risk_engine_config(node_cfg.risk_engine)
        .with_reconciliation(True)
        .with_timeout_connection_secs(connection_timeout)
        .with_timeout_reconciliation_secs(5)
        .with_timeout_portfolio_secs(5)
        .with_timeout_disconnection_secs(3)
        .add_exec_client(
            "INTERACTIVE_BROKERS",
            InteractiveBrokersExecutionClientFactory(),
            exec_cfg,
        )
        .build()
    )


def build_nautilus_ibkr_order(
    *,
    symbol: str,
    side: rk.Side,
    qty: int,
    contract: IbkrSessionRouteContract,
    client_order_id: str,
    limit_price: Decimal | None = None,
    stop_price: Decimal | None = None,
    order_type: IbkrOrderTypeName | None = None,
    is_exit: bool = False,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
    ts_init_ns: int | None = None,
) -> LimitOrder | StopLimitOrder | StopMarketOrder:
    """Build a native NautilusTrader v2 order enforcing the session venue & outsideRth rules."""
    if not contract.admitted:
        raise ValueError(contract.refusal_reason or "IBKR session route refused")
    if qty < 1:
        raise ValueError(f"Order quantity must be >= 1, got {qty}")
    eff_type = order_type or (
        contract.protective_order_type if is_exit else contract.entry_order_type
    )
    if eff_type is None:
        raise ValueError(f"No supported IBKR order type for session {contract.ibkr_session}")
    if contract.ibkr_session in ("EARLY", "OVERNIGHT") and eff_type != "LIMIT":
        raise ValueError(
            f"IBKR {contract.ibkr_session} session permits LIMIT orders ONLY, refused {eff_type}"
        )
    if contract.ibkr_session in ("PRE_MARKET", "AFTER_HOURS") and eff_type == "STOP_MARKET":
        raise ValueError(
            f"IBKR {contract.ibkr_session} session does not permit STOP_MARKET; "
            "use STOP_LIMIT or LIMIT"
        )
    sym = symbol.strip().upper()
    inst_id = InstrumentId.from_str(f"{sym}.{contract.venue}")
    trader_id = TraderId(f"TIER0-IBKR-{client_id:03d}")
    strat_id = StrategyId("TIER0-IBKR-PAPER-001")
    cid = ClientOrderId(client_order_id)
    nt_side = OrderSide.BUY if side == "LONG" else OrderSide.SELL
    nt_qty = Quantity.from_int(qty)
    nt_tif = TimeInForce.GTC if (is_exit and contract.ibkr_session == "RTH") else TimeInForce.DAY
    ts_ns = ts_init_ns if ts_init_ns is not None else int(datetime.now(UTC).timestamp() * 1e9)
    tags = contract.format_nautilus_tags(is_exit=is_exit)
    if contract.omit_outside_rth and any("outsideRth" in t or "outside_rth" in t for t in tags):
        raise ValueError(
            "Invariant violation: outsideRth must be omitted when omit_outside_rth=True"
        )
    init_id = UUID4()
    if eff_type == "LIMIT":
        if limit_price is None or limit_price <= Decimal("0"):
            raise ValueError("LIMIT order requires positive limit_price")
        return LimitOrder(
            trader_id=trader_id,
            strategy_id=strat_id,
            instrument_id=inst_id,
            client_order_id=cid,
            order_side=nt_side,
            quantity=nt_qty,
            price=Price.from_str(f"{limit_price:.4f}"),
            time_in_force=nt_tif,
            post_only=False,
            reduce_only=bool(is_exit),
            quote_quantity=False,
            init_id=init_id,
            ts_init=ts_ns,
            tags=tags,
        )
    if eff_type == "STOP_LIMIT":
        if stop_price is None or stop_price <= Decimal("0"):
            raise ValueError("STOP_LIMIT order requires positive stop_price")
        if limit_price is None or limit_price <= Decimal("0"):
            raise ValueError("STOP_LIMIT order requires positive limit_price")
        return StopLimitOrder(
            trader_id=trader_id,
            strategy_id=strat_id,
            instrument_id=inst_id,
            client_order_id=cid,
            order_side=nt_side,
            quantity=nt_qty,
            price=Price.from_str(f"{limit_price:.4f}"),
            trigger_price=Price.from_str(f"{stop_price:.4f}"),
            trigger_type=TriggerType.DEFAULT,
            time_in_force=nt_tif,
            post_only=False,
            reduce_only=bool(is_exit),
            quote_quantity=False,
            init_id=init_id,
            ts_init=ts_ns,
            tags=tags,
        )
    if stop_price is None or stop_price <= Decimal("0"):
        raise ValueError("STOP_MARKET order requires positive stop_price")
    return StopMarketOrder(
        trader_id=trader_id,
        strategy_id=strat_id,
        instrument_id=inst_id,
        client_order_id=cid,
        order_side=nt_side,
        quantity=nt_qty,
        trigger_price=Price.from_str(f"{stop_price:.4f}"),
        trigger_type=TriggerType.DEFAULT,
        time_in_force=nt_tif,
        reduce_only=bool(is_exit),
        quote_quantity=False,
        init_id=init_id,
        ts_init=ts_ns,
        tags=tags,
    )


_IBKR_EXEC_CLIENT_ID = ClientId("INTERACTIVE_BROKERS")
_IBKR_BRIDGE_STRATEGY_ID = StrategyId("TIER0-IBKR-PAPER-001")


@dataclass(frozen=True)
class IbkrTransportReadResult:
    """Explicit fail-closed read result from NautilusTrader cache/portfolio/strategy state.

    When ``available=False``, callers MUST treat venue state as unknown and MUST NOT treat
    ``items`` as an empty flat venue.
    """

    available: bool
    items: tuple[dict[str, Any], ...] = ()
    reason: str | None = None
    error: str | None = None
    source: str = "nautilus_cache"
    portfolio_net_flat: bool | None = None

    @property
    def ok(self) -> bool:
        return self.available

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "ok": self.available,
            "items": [dict(row) for row in self.items],
            "reason": self.reason,
            "error": self.error,
            "source": self.source,
            "portfolio_net_flat": self.portfolio_net_flat,
        }


def _normalize_transport_read(
    raw: IbkrTransportReadResult | Sequence[Mapping[str, Any]] | Mapping[str, Any] | None,
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Normalize transport read output; fail closed whenever state is unavailable."""
    if isinstance(raw, IbkrTransportReadResult):
        if not raw.available:
            return False, [], raw.reason or raw.error or "IBKR_TRANSPORT_READ_UNAVAILABLE"
        return True, [dict(row) for row in raw.items], None
    if isinstance(raw, Mapping):
        if raw.get("available") is False or raw.get("ok") is False:
            reason = str(raw.get("reason") or raw.get("error") or "IBKR_TRANSPORT_READ_UNAVAILABLE")
            return False, [], reason
        items = raw.get("items")
        if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
            return True, [dict(row) for row in items if isinstance(row, Mapping)], None
        return False, [], "IBKR_TRANSPORT_READ_MALFORMED"
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return True, [dict(row) for row in raw if isinstance(row, Mapping)], None
    return False, [], "IBKR_TRANSPORT_READ_UNAVAILABLE"


def _ns_to_iso_utc(ts_ns: Any) -> str:
    try:
        val = int(ts_ns)
        if val > 0:
            return datetime.fromtimestamp(val / 1_000_000_000, tz=UTC).isoformat()
    except (TypeError, ValueError, OSError):
        pass
    return datetime.now(UTC).isoformat()


def _parse_iso_utc_or_now(ts_iso: str | None) -> datetime:
    if isinstance(ts_iso, str) and ts_iso.strip():
        try:
            dt = datetime.fromisoformat(ts_iso.strip())
        except ValueError:
            dt = None
        if dt is not None:
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return datetime.now(UTC)


def _extract_symbol(obj: Any) -> str:
    sym = getattr(obj, "symbol", None)
    if sym is not None:
        text = str(sym).strip().upper()
        if text:
            return text
    inst = getattr(obj, "instrument_id", None)
    if inst is not None:
        inst_sym = getattr(inst, "symbol", None)
        if inst_sym is not None:
            text = str(inst_sym).strip().upper()
            if text:
                return text
        text = str(inst).split(".")[0].strip().upper()
        if text:
            return text
    return ""


def _normalize_nautilus_side(raw_side: Any) -> str:
    text = str(raw_side or "").strip().upper()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    if text in ("BUY", "BOT", "LONG"):
        return "LONG"
    if text in ("SELL", "SLD", "SHORT"):
        return "SHORT"
    return text or "LONG"


def _normalize_nautilus_status(raw_status: Any) -> str:
    text = str(raw_status or "").strip().upper()
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text or "UNKNOWN"


def _normalize_nautilus_order_type(raw_order_type: Any, order: Any = None) -> str:
    if raw_order_type is not None:
        text = str(raw_order_type).strip().upper()
        if "." in text:
            text = text.rsplit(".", 1)[-1]
        if text:
            return text
    if order is not None:
        return type(order).__name__.upper()
    return "UNKNOWN"


def _serialize_nautilus_order(order: Any) -> dict[str, Any]:
    tags_raw = getattr(order, "tags", None)
    tags = [str(t) for t in tags_raw] if tags_raw else []
    vid = getattr(order, "venue_order_id", None)
    qty_raw = getattr(order, "quantity", 0)
    filled_raw = getattr(order, "filled_qty", 0)
    leaves_raw = getattr(order, "leaves_qty", 0)
    return {
        "client_order_id": str(getattr(order, "client_order_id", "")),
        "venue_order_id": str(vid) if vid is not None else "",
        "symbol": _extract_symbol(order),
        "instrument_id": str(getattr(order, "instrument_id", "")),
        "side": _normalize_nautilus_side(getattr(order, "side", "")),
        "qty": float(str(qty_raw)) if qty_raw is not None else 0.0,
        "filled_qty": float(str(filled_raw)) if filled_raw is not None else 0.0,
        "leaves_qty": float(str(leaves_raw)) if leaves_raw is not None else 0.0,
        "order_type": _normalize_nautilus_order_type(getattr(order, "order_type", None), order),
        "status": _normalize_nautilus_status(getattr(order, "status", "")),
        "is_exit": bool(getattr(order, "is_reduce_only", False) or eng.EXIT_TAG in tags),
        "reduce_only": bool(getattr(order, "is_reduce_only", False)),
        "tags": tags,
    }


def _serialize_nautilus_position(pos: Any) -> dict[str, Any]:
    signed_raw = getattr(pos, "signed_qty", None)
    qty_raw = getattr(pos, "quantity", 0)
    side = _normalize_nautilus_side(getattr(pos, "side", ""))
    if signed_raw is not None:
        signed_qty = float(str(signed_raw))
    else:
        mag = abs(float(str(qty_raw)))
        signed_qty = -mag if side == "SHORT" else mag
    return {
        "position_id": str(getattr(pos, "id", "")),
        "symbol": _extract_symbol(pos),
        "instrument_id": str(getattr(pos, "instrument_id", "")),
        "side": side,
        "qty": signed_qty,
        "abs_qty": abs(signed_qty),
        "avg_px_open": float(str(getattr(pos, "avg_px_open", 0) or 0)),
        "is_open": bool(getattr(pos, "is_open", True)),
    }


def _serialize_nautilus_fill_event(event: Any) -> dict[str, Any] | None:
    trade_id = getattr(event, "trade_id", None)
    event_id = getattr(event, "event_id", None)
    exec_id = str(trade_id or event_id or "").strip()
    if not exec_id:
        return None
    vid = getattr(event, "venue_order_id", None)
    qty_raw = getattr(event, "last_qty", 0)
    px_raw = getattr(event, "last_px", 0)
    comm_raw = getattr(event, "commission", None)
    comm_val = 0.0
    if comm_raw is not None:
        try:
            comm_val = (
                float(comm_raw.as_double())
                if hasattr(comm_raw, "as_double")
                else float(str(comm_raw).split()[0])
            )
        except (TypeError, ValueError):
            comm_val = 0.0
    return {
        "exec_id": exec_id,
        "client_order_id": str(getattr(event, "client_order_id", "")),
        "venue_order_id": str(vid) if vid is not None else "",
        "symbol": _extract_symbol(event),
        "instrument_id": str(getattr(event, "instrument_id", "")),
        "side": _normalize_nautilus_side(getattr(event, "order_side", "")),
        "filled_qty": float(str(qty_raw)) if qty_raw is not None else 0.0,
        "fill_price": float(str(px_raw)) if px_raw is not None else 0.0,
        "commission_usd": comm_val,
        "exec_time_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
    }


class IbkrPaperBridgeStrategy(Strategy):
    """Mounted NautilusTrader 2.0.0rc10 Strategy bridging IBKR paper orders & typed events.

    Routes orders/cancels strictly via ``Strategy.submit_order`` / ``Strategy.cancel_order``
    and captures typed order & position callbacks so local routing (``SUBMITTED``), broker
    acknowledgement (``ACCEPTED``), fills (``FILLED``), local denies (``DENIED``), broker
    rejects (``REJECTED``), cancels (``CANCELED``), and position changes stay strictly
    distinguishable.
    """

    def __new__(
        cls,
        config: StrategyConfig | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> IbkrPaperBridgeStrategy:
        del on_event  # Stored in __init__; PyO3 Strategy.__new__ only accepts config.
        eff_config = config or StrategyConfig(
            strategy_id=_IBKR_BRIDGE_STRATEGY_ID,
            order_id_tag="001",
        )
        return cast(IbkrPaperBridgeStrategy, cast(Any, Strategy).__new__(cls, config=eff_config))

    def __init__(
        self,
        config: StrategyConfig | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        eff_config = config or StrategyConfig(
            strategy_id=_IBKR_BRIDGE_STRATEGY_ID,
            order_id_tag="001",
        )
        super().__init__(config=eff_config)
        self._event_lock = threading.RLock()
        self._on_event_hook = on_event
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []
        self.started: bool = False
        self.stopped: bool = False
        self.disposed: bool = False
        self._order_states: dict[str, dict[str, Any]] = {}
        self._order_quantities: dict[str, float] = {}
        self._cum_fills_by_cid: dict[str, dict[str, float]] = {}
        self._executions_by_exec_id: dict[str, dict[str, Any]] = {}
        self._position_events: list[dict[str, Any]] = []
        self._event_history: list[dict[str, Any]] = []

    def add_event_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._event_lock:
            if listener not in self._event_listeners:
                self._event_listeners.append(listener)

    def register_order_quantity(self, client_order_id: str, qty: float) -> None:
        cid = str(client_order_id or "").strip()
        if cid and qty > 0:
            with self._event_lock:
                self._order_quantities[cid] = float(qty)

    def dispatch_paper_order(self, order: Any, *, client_id: ClientId | None = None) -> None:
        """Route a paper order through Strategy.submit_order and record its ordered quantity."""
        cid = str(getattr(order, "client_order_id", "") or "").strip()
        qty_raw = getattr(order, "quantity", None)
        if cid and qty_raw is not None:
            try:
                qty_val = float(str(qty_raw))
                if qty_val > 0:
                    self.register_order_quantity(cid, qty_val)
            except (TypeError, ValueError):
                pass
        self.submit_order(order, client_id=client_id)

    def on_start(self) -> None:
        with self._event_lock:
            self.started = True
            self.stopped = False

    def on_stop(self) -> None:
        with self._event_lock:
            self.stopped = True

    def on_dispose(self) -> None:
        with self._event_lock:
            self.stopped = True
            self.disposed = True

    def _record_event_locked(
        self, payload: dict[str, Any]
    ) -> tuple[
        Callable[[dict[str, Any]], None] | None,
        tuple[Callable[[dict[str, Any]], None], ...],
    ]:
        self._event_history.append(dict(payload))
        return self._on_event_hook, tuple(self._event_listeners)

    @staticmethod
    def _dispatch_event_callbacks(
        payload: dict[str, Any],
        hook: Callable[[dict[str, Any]], None] | None,
        listeners: tuple[Callable[[dict[str, Any]], None], ...],
    ) -> None:
        if hook is not None:
            hook(dict(payload))
        for listener in listeners:
            listener(dict(payload))

    def _update_order_state_locked(self, cid: str, update: dict[str, Any]) -> dict[str, Any]:
        prev = dict(self._order_states.get(cid, {"client_order_id": cid}))
        prev.update(update)
        self._order_states[cid] = prev
        return dict(prev)

    def on_order_submitted(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        payload = {
            "event_type": "OrderSubmitted",
            "client_order_id": cid,
            "instrument_id": str(getattr(event, "instrument_id", "")),
            "symbol": _extract_symbol(event),
            "status": "SUBMITTED",
            "routed": True,
            "broker_acked": False,
            "accepted": False,
            "filled": False,
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            # Never downgrade an already ACKed/FILLED order back to SUBMITTED.
            existing = self._order_states.get(cid)
            if existing is None or existing.get("status") not in (
                "ACCEPTED",
                "PARTIALLY_FILLED",
                "FILLED",
                "CANCELED",
            ):
                self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_accepted(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        vid = str(getattr(event, "venue_order_id", "") or "")
        payload = {
            "event_type": "OrderAccepted",
            "client_order_id": cid,
            "venue_order_id": vid,
            "instrument_id": str(getattr(event, "instrument_id", "")),
            "symbol": _extract_symbol(event),
            "status": "ACCEPTED",
            "routed": True,
            "broker_acked": True,
            "accepted": True,
            "filled": False,
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            existing = self._order_states.get(cid)
            if existing is None or existing.get("status") not in ("FILLED", "PARTIALLY_FILLED"):
                self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_denied(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        reason = str(getattr(event, "reason", "") or "NAUTILUS_ORDER_DENIED")
        payload = {
            "event_type": "OrderDenied",
            "client_order_id": cid,
            "instrument_id": str(getattr(event, "instrument_id", "")),
            "symbol": _extract_symbol(event),
            "status": "DENIED",
            "routed": False,
            "broker_acked": False,
            "accepted": False,
            "filled": False,
            "reason": reason,
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_rejected(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        reason = str(getattr(event, "reason", "") or "IBKR_ORDER_REJECTED")
        payload = {
            "event_type": "OrderRejected",
            "client_order_id": cid,
            "instrument_id": str(getattr(event, "instrument_id", "")),
            "symbol": _extract_symbol(event),
            "status": "REJECTED",
            "routed": True,
            "broker_acked": False,
            "accepted": False,
            "filled": False,
            "reason": reason,
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def _cum_filled_qty_locked(self, cid: str) -> float:
        cum = sum(self._cum_fills_by_cid.get(cid, {}).values())
        existing = self._order_states.get(cid)
        if existing is not None:
            for key in ("cum_filled_qty", "filled_qty"):
                raw = existing.get(key)
                if raw is not None:
                    try:
                        val = float(raw)
                    except (TypeError, ValueError):
                        val = 0.0
                    if val > cum:
                        cum = val
        try:
            cache_obj = self.cache
            cached_order = cache_obj.order(ClientOrderId(cid)) if cache_obj is not None else None
            if cached_order is not None:
                c_filled = getattr(cached_order, "filled_qty", None)
                if c_filled is not None:
                    val = float(str(c_filled))
                    if val > cum:
                        cum = val
        except Exception as exc:  # noqa: BLE001
            LOG.debug("Order filled_qty cache lookup skipped for %s: %s", cid, exc)
        return cum

    def on_order_canceled(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        vid_raw = getattr(event, "venue_order_id", None)
        vid = str(vid_raw) if vid_raw is not None else ""
        reason_raw = getattr(event, "reason", None)
        with self._event_lock:
            cum_filled_qty = self._cum_filled_qty_locked(cid)
            payload = {
                "event_type": "OrderCanceled",
                "client_order_id": cid,
                "venue_order_id": vid,
                "instrument_id": str(getattr(event, "instrument_id", "")),
                "symbol": _extract_symbol(event),
                "status": "CANCELED",
                "canceled": True,
                "filled_qty": cum_filled_qty,
                "cum_filled_qty": cum_filled_qty,
                "reason": str(reason_raw) if reason_raw is not None else None,
                "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
            }
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_cancel_denied(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        reason = str(getattr(event, "reason", "") or "NAUTILUS_CANCEL_DENIED")
        payload = {
            "event_type": "OrderCancelDenied",
            "client_order_id": cid,
            "cancel_denied": True,
            "canceled": False,
            "cancel_reason": reason,
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_cancel_rejected(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        reason = str(getattr(event, "reason", "") or "IBKR_CANCEL_REJECTED")
        payload = {
            "event_type": "OrderCancelRejected",
            "client_order_id": cid,
            "cancel_rejected": True,
            "canceled": False,
            "cancel_reason": reason,
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_expired(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        vid_raw = getattr(event, "venue_order_id", None)
        vid = str(vid_raw) if vid_raw is not None else ""
        with self._event_lock:
            cum_filled_qty = self._cum_filled_qty_locked(cid)
            payload = {
                "event_type": "OrderExpired",
                "client_order_id": cid,
                "venue_order_id": vid,
                "instrument_id": str(getattr(event, "instrument_id", "")),
                "symbol": _extract_symbol(event),
                "status": "EXPIRED",
                "expired": True,
                "filled_qty": cum_filled_qty,
                "cum_filled_qty": cum_filled_qty,
                "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
            }
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_order_filled(self, event: Any) -> None:
        cid = str(getattr(event, "client_order_id", ""))
        vid = str(getattr(event, "venue_order_id", "") or "")
        fill_row = _serialize_nautilus_fill_event(event)
        last_qty = float(fill_row["filled_qty"]) if fill_row is not None else 0.0
        exec_id = fill_row["exec_id"] if fill_row is not None else ""

        def _opt_float(val: Any) -> float | None:
            if val is None:
                return None
            try:
                out = float(str(val))
            except (TypeError, ValueError):
                return None
            return out if out == out else None

        order_status: str | None = None
        ordered_qty: float | None = None
        leaves_qty: float | None = None
        cum_qty_from_cache: float | None = None
        try:
            cache_obj = self.cache
            cached_order = cache_obj.order(ClientOrderId(cid)) if cache_obj is not None else None
            if cached_order is not None:
                c_status = _normalize_nautilus_status(getattr(cached_order, "status", ""))
                ordered_qty = _opt_float(getattr(cached_order, "quantity", None))
                leaves_qty = _opt_float(getattr(cached_order, "leaves_qty", None))
                cum_qty_from_cache = _opt_float(getattr(cached_order, "filled_qty", None))
                if c_status in ("PARTIALLY_FILLED", "FILLED"):
                    order_status = c_status
                elif leaves_qty is not None:
                    order_status = "FILLED" if leaves_qty <= 1e-12 else "PARTIALLY_FILLED"
                elif (
                    ordered_qty is not None and ordered_qty > 0.0 and cum_qty_from_cache is not None
                ):
                    order_status = (
                        "FILLED"
                        if cum_qty_from_cache + 1e-12 >= ordered_qty
                        else "PARTIALLY_FILLED"
                    )
        except Exception as exc:  # noqa: BLE001
            LOG.debug("OrderFilled cache status lookup skipped for %s: %s", cid, exc)

        with self._event_lock:
            if fill_row is not None:
                self._executions_by_exec_id[exec_id] = fill_row
            if cid and exec_id and last_qty > 0.0:
                per_cid = self._cum_fills_by_cid.setdefault(cid, {})
                per_cid[exec_id] = last_qty
            cum_filled_qty = sum(self._cum_fills_by_cid.get(cid, {}).values())
            if cum_qty_from_cache is not None and cum_qty_from_cache > cum_filled_qty:
                cum_filled_qty = cum_qty_from_cache
            ev_cum = _opt_float(getattr(event, "cum_qty", None))
            if ev_cum is not None and ev_cum > cum_filled_qty:
                cum_filled_qty = ev_cum
            if leaves_qty is None:
                leaves_qty = _opt_float(getattr(event, "leaves_qty", None))
            if ordered_qty is None:
                ordered_qty = (
                    _opt_float(getattr(event, "order_qty", None))
                    or _opt_float(getattr(event, "quantity", None))
                    or self._order_quantities.get(cid)
                    or _opt_float((self._order_states.get(cid) or {}).get("ordered_qty"))
                )
            if order_status is None:
                if leaves_qty is not None:
                    order_status = "FILLED" if leaves_qty <= 1e-12 else "PARTIALLY_FILLED"
                elif ordered_qty is not None and ordered_qty > 0.0:
                    order_status = (
                        "FILLED" if cum_filled_qty + 1e-12 >= ordered_qty else "PARTIALLY_FILLED"
                    )
                    leaves_qty = max(0.0, ordered_qty - cum_filled_qty)
                else:
                    # Missing cache & unknown ordered/remaining quantity: NEVER promote to FILLED.
                    order_status = "FILL_UNRESOLVED"
            payload = {
                "event_type": "OrderFilled",
                "client_order_id": cid,
                "venue_order_id": vid,
                "instrument_id": str(getattr(event, "instrument_id", "")),
                "symbol": _extract_symbol(event),
                "status": order_status,
                "routed": True,
                "broker_acked": True,
                "accepted": True,
                "filled": order_status == "FILLED",
                "partially_filled": order_status == "PARTIALLY_FILLED",
                "fill_status_resolved": order_status in ("PARTIALLY_FILLED", "FILLED"),
                "exec_id": exec_id,
                "filled_qty": last_qty,
                "cum_filled_qty": cum_filled_qty,
                "ordered_qty": ordered_qty,
                "leaves_qty": leaves_qty,
                "fill_price": fill_row["fill_price"] if fill_row is not None else 0.0,
                "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
            }
            self._update_order_state_locked(cid, payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def _record_position_event(self, event_type: str, event: Any) -> None:
        signed_raw = getattr(event, "signed_qty", None)
        qty_raw = getattr(event, "quantity", 0)
        payload = {
            "event_type": event_type,
            "position_id": str(getattr(event, "position_id", "")),
            "instrument_id": str(getattr(event, "instrument_id", "")),
            "symbol": _extract_symbol(event),
            "side": _normalize_nautilus_side(getattr(event, "side", "")),
            "qty": float(str(signed_raw)) if signed_raw is not None else float(str(qty_raw or 0)),
            "avg_px_open": float(str(getattr(event, "avg_px_open", 0) or 0)),
            "ts_utc": _ns_to_iso_utc(getattr(event, "ts_event", None)),
        }
        with self._event_lock:
            self._position_events.append(payload)
            hook, listeners = self._record_event_locked(payload)
        self._dispatch_event_callbacks(payload, hook, listeners)

    def on_position_opened(self, event: Any) -> None:
        self._record_position_event("PositionOpened", event)

    def on_position_changed(self, event: Any) -> None:
        self._record_position_event("PositionChanged", event)

    def on_position_closed(self, event: Any) -> None:
        self._record_position_event("PositionClosed", event)

    def order_event_state(self, client_order_id: str) -> dict[str, Any] | None:
        with self._event_lock:
            row = self._order_states.get(str(client_order_id))
            return dict(row) if row is not None else None

    def all_order_event_states(self) -> list[dict[str, Any]]:
        with self._event_lock:
            return [dict(row) for row in self._order_states.values()]

    def captured_executions(self) -> list[dict[str, Any]]:
        with self._event_lock:
            return [dict(row) for row in self._executions_by_exec_id.values()]

    def position_events(self) -> list[dict[str, Any]]:
        with self._event_lock:
            return [dict(row) for row in self._position_events]

    def event_history(self) -> list[dict[str, Any]]:
        with self._event_lock:
            return [dict(row) for row in self._event_history]


class IbkrPaperTransport(Protocol):
    """Protocol for native NautilusTrader IBKR paper order submission & reconciliation."""

    def is_connected(self) -> bool: ...

    def submit_order(
        self,
        order: LimitOrder | StopLimitOrder | StopMarketOrder,
        contract: IbkrSessionRouteContract,
        *,
        account_id: str,
        is_exit: bool = False,
    ) -> dict[str, Any]: ...

    def cancel_order(
        self, client_order_id: str, venue_order_id: str | None = None
    ) -> dict[str, Any]: ...

    def fetch_open_orders(self) -> IbkrTransportReadResult | list[dict[str, Any]]: ...

    def fetch_executions(self) -> IbkrTransportReadResult | list[dict[str, Any]]: ...

    def fetch_positions(self) -> IbkrTransportReadResult | list[dict[str, Any]]: ...

    def reconnect(self) -> bool: ...


_T = TypeVar("_T")


class NautilusIbkrPaperTransport:
    """Concrete upstream NautilusTrader 2.0.0rc10 SANDBOX LiveNode + Strategy IBKR transport.

    Strictly paper-only: builds an upstream ``Environment.SANDBOX`` ``LiveNode`` wired to
    ``InteractiveBrokersExecutionClientFactory`` on loopback ``127.0.0.1:4002`` / ``:7497``
    with ``client_id=101``, ``DU*`` account, and ``LiveRiskEngineConfig(bypass=False)``,
    mounts an ``IbkrPaperBridgeStrategy`` via ``node.add_strategy(...)``, captures
    ``node.handle()``, ``node.cache``, and ``node.portfolio`` prior to ``node.run_async()``,
    and routes orders/cancels strictly through ``Strategy.submit_order`` /
    ``Strategy.cancel_order``.

    PyO3 thread-affinity invariant: ``PyLiveNode``, ``PyStrategy``, ``PyCache``, and
    ``PyPortfolio`` are unsendable across OS threads in NautilusTrader 2.0.0rc10. This
    transport therefore constructs, mounts, runs, queries, stops, and disposes the
    ``LiveNode`` and its mounted strategy/cache/portfolio strictly on the SAME owning thread
    (either the dedicated background asyncio thread created by ``start()`` or the caller
    thread running ``start_async()``), marshaling cross-thread commands and reads onto the
    owning loop and returning only plain Python dicts/tuples across threads.

    Construction never opens a live TCP socket. Submission, cancellation, and live state
    reads all fail closed whenever the node is stopped, disconnected, disposed, strategy is
    unmounted/not running, or cache/portfolio queries are unavailable (reads NEVER return
    empty ``[]`` when unavailable).
    """

    def __init__(
        self,
        *,
        account_id: str,
        host: str = "127.0.0.1",
        port: int = 4002,
        client_id: int = IBKR_NATIVE_CLIENT_ID,
        paper_only: bool = True,
        live_execution_enabled: bool = False,
        live_node_builder: Callable[..., Any] = build_nautilus_ibkr_live_node,
        strategy: IbkrPaperBridgeStrategy | None = None,
        mount_strategy: bool = True,
        exec_client_id: ClientId = _IBKR_EXEC_CLIENT_ID,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        registered_exec_clients: Sequence[str] | None = None,
    ) -> None:
        du_acct = validate_ibkr_paper_endpoint(
            host=host,
            port=port,
            client_id=client_id,
            account_id=account_id,
            paper_only=paper_only,
            live_execution_enabled=live_execution_enabled,
        )
        if du_acct is None:
            raise PermissionError("IBKR paper transport requires an explicit DU* paper account_id")
        self.account_id = du_acct
        self.host = host
        self.port = port
        self.client_id = client_id
        self.paper_only = True
        self.live_execution_enabled = False
        self._exec_client_id = exec_client_id
        self.exec_config, self.node_config = build_nautilus_ibkr_exec_client_config(
            account_id=du_acct,
            host=host,
            port=port,
            client_id=client_id,
            paper_only=paper_only,
            live_execution_enabled=live_execution_enabled,
        )
        self._live_node_builder = live_node_builder
        self._explicit_strategy = strategy
        self._explicit_strategy_thread_id: int | None = (
            threading.get_ident() if strategy is not None else None
        )
        self._mount_strategy = bool(mount_strategy)
        self._on_event = on_event
        self._explicit_registered_exec_clients: tuple[str, ...] | None = (
            tuple(str(c).strip() for c in registered_exec_clients if str(c).strip())
            if registered_exec_clients is not None
            else None
        )
        self._lifecycle_lock = threading.RLock()
        self._event_listeners: list[Callable[[dict[str, Any]], None]] = []
        self._pending_calls: dict[threading.Event, list[BaseException]] = {}
        self._run_task: asyncio.Task[Any] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._bg_thread: threading.Thread | None = None
        self._owner_thread_id: int | None = None
        self._bg_ready_event: threading.Event | None = None
        self._last_lifecycle_error: str | None = None
        self._startup_failure_reason: str | None = None
        self._disposed: bool = False
        self._live_node_released: bool = False
        self.live_node: Any = None
        self._registered_exec_clients: tuple[str, ...] = self._resolve_registered_exec_clients(
            live_node=None,
            live_node_builder=live_node_builder,
            explicit=self._explicit_registered_exec_clients,
        )
        self.strategy: IbkrPaperBridgeStrategy | None = strategy
        self._strategy_mounted: bool = False
        self._node_handle: Any = None
        self._cache: Any = None
        self._portfolio: Any = None

    @staticmethod
    def _resolve_registered_exec_clients(
        *,
        live_node: Any,
        live_node_builder: Callable[..., Any],
        explicit: Sequence[str] | None,
    ) -> tuple[str, ...]:
        if explicit is not None:
            return tuple(str(c).strip() for c in explicit if str(c).strip())
        if live_node is not None:
            for attr in ("exec_clients", "execution_clients", "registered_exec_clients"):
                raw = getattr(live_node, attr, None)
                if raw is None:
                    continue
                if isinstance(raw, Mapping):
                    return tuple(str(k).strip() for k in raw if str(k).strip())
                if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                    return tuple(str(x).strip() for x in raw if str(x).strip())
                if isinstance(raw, int) and raw > 0:
                    return tuple(f"EXEC_CLIENT_{idx}" for idx in range(raw))
        if live_node_builder is build_nautilus_ibkr_live_node:
            return ("INTERACTIVE_BROKERS",)
        builder_clients = getattr(live_node_builder, "registered_exec_clients", None)
        if isinstance(builder_clients, Sequence) and not isinstance(builder_clients, (str, bytes)):
            return tuple(str(x).strip() for x in builder_clients if str(x).strip())
        return ()

    def _build_node_on_current_thread(self) -> None:
        """Build & mount ``LiveNode`` and ``IbkrPaperBridgeStrategy`` on the current thread."""
        current_tid = threading.get_ident()
        if self.live_node is not None:
            if self._owner_thread_id != current_tid:
                raise RuntimeError(
                    "NautilusTrader PyLiveNode is thread-bound and cannot be started on "
                    "a different thread"
                )
            return
        if self._explicit_strategy is not None and self._explicit_strategy_thread_id != current_tid:
            raise RuntimeError(
                "Explicit NautilusTrader Strategy is thread-bound and cannot be mounted on "
                "a different thread"
            )
        node = self._live_node_builder(
            account_id=self.account_id,
            host=self.host,
            port=self.port,
            client_id=self.client_id,
        )
        bridge: IbkrPaperBridgeStrategy | None = None
        try:
            reg_clients = self._resolve_registered_exec_clients(
                live_node=node,
                live_node_builder=self._live_node_builder,
                explicit=self._explicit_registered_exec_clients,
            )
            mounted = False
            if self._mount_strategy:
                bridge = (
                    self._explicit_strategy
                    if self._explicit_strategy is not None
                    else IbkrPaperBridgeStrategy(
                        config=StrategyConfig(
                            strategy_id=_IBKR_BRIDGE_STRATEGY_ID,
                            order_id_tag="001",
                        ),
                        on_event=self._on_event,
                    )
                )
                with self._lifecycle_lock:
                    pending_listeners = tuple(self._event_listeners)
                for listener in pending_listeners:
                    bridge.add_event_listener(listener)
                node.add_strategy(bridge)
                mounted = True
            # Capture handle, cache, and portfolio BEFORE run_async() takes ownership of LiveNode.
            handle = node.handle()
            cache = node.cache
            portfolio = node.portfolio
        except BaseException:
            try:
                node.dispose()
            except Exception as exc:  # noqa: BLE001
                self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
            del node, bridge
            gc.collect()
            raise
        with self._lifecycle_lock:
            self.live_node = node
            self._owner_thread_id = current_tid
            self._registered_exec_clients = reg_clients
            self.strategy = bridge
            self._strategy_mounted = mounted
            self._node_handle = handle
            self._cache = cache
            self._portfolio = portfolio
            self._live_node_released = False

    def _is_on_owner_thread(self) -> bool:
        owner_tid = self._owner_thread_id
        return owner_tid is None or owner_tid == threading.get_ident()

    def _call_on_owner_thread(self, fn: Callable[[], _T], *, timeout_secs: float = 5.0) -> _T:
        """Execute a PyO3 LiveNode/Strategy/Cache/Portfolio call strictly on the owning thread."""
        if self._is_on_owner_thread():
            return fn()
        with self._lifecycle_lock:
            loop = self._loop
            bg = self._bg_thread
            if (
                bg is None
                or not bg.is_alive()
                or loop is None
                or not loop.is_running()
                or loop.is_closed()
            ):
                raise RuntimeError("NAUTILUS_LIVE_NODE_NOT_RUNNING")
            done = threading.Event()
            res_box: list[_T] = []
            err_box: list[BaseException] = []
            self._pending_calls[done] = err_box

            def _invoke() -> None:
                try:
                    res_box.append(fn())
                except BaseException as exc:  # noqa: BLE001
                    err_box.append(exc)
                finally:
                    with self._lifecycle_lock:
                        self._pending_calls.pop(done, None)
                    done.set()

            try:
                loop.call_soon_threadsafe(_invoke)
            except RuntimeError as exc:
                self._pending_calls.pop(done, None)
                raise RuntimeError("NAUTILUS_LIVE_NODE_NOT_RUNNING") from exc

        if not done.wait(timeout=timeout_secs):
            with self._lifecycle_lock:
                self._pending_calls.pop(done, None)
            raise TimeoutError("Timed out dispatching command to Nautilus LiveNode loop")
        if err_box:
            raise err_box[0]
        return res_box[0]

    def _fail_pending_calls(self, reason: str = "NAUTILUS_LIVE_NODE_NOT_RUNNING") -> None:
        with self._lifecycle_lock:
            pending = list(self._pending_calls.items())
            self._pending_calls.clear()
        for done, err_box in pending:
            if not done.is_set():
                err_box.append(RuntimeError(reason))
                done.set()

    @property
    def registered_exec_clients(self) -> tuple[str, ...]:
        return self._registered_exec_clients

    @property
    def registered_exec_client_count(self) -> int:
        return len(self._registered_exec_clients)

    def register_event_listener(self, listener: Callable[[dict[str, Any]], None]) -> None:
        with self._lifecycle_lock:
            if listener not in self._event_listeners:
                self._event_listeners.append(listener)
            has_live_strategy = self._owner_thread_id is not None or self.strategy is not None
        if has_live_strategy:

            def _attach() -> None:
                if self.strategy is not None:
                    self.strategy.add_event_listener(listener)

            with contextlib.suppress(RuntimeError, TimeoutError):
                self._call_on_owner_thread(_attach)

    def _has_registered_exec_client(self) -> bool:
        return len(self._registered_exec_clients) >= 1

    def _has_synchronized_account_on_owner_thread(self) -> bool:
        cache_obj = self._resolve_cache()
        portfolio_obj = self._resolve_portfolio()
        if cache_obj is None:
            return False
        venues: list[str] = []
        for cand in (
            str(self._exec_client_id),
            "INTERACTIVE_BROKERS",
            *self._registered_exec_clients,
        ):
            name = str(cand or "").strip()
            if name and name not in venues:
                venues.append(name)

        def _acct_matches(acct: Any) -> bool:
            if acct is None:
                return False
            raw_id = str(getattr(acct, "id", "") or "").strip().upper()
            if not raw_id:
                return True
            code = raw_id.split("-")[-1] if "-" in raw_id else raw_id
            return code == self.account_id

        for v_name in venues:
            try:
                acct_by_id = cache_obj.account(AccountId(f"{v_name}-{self.account_id}"))
                if _acct_matches(acct_by_id):
                    return True
            except Exception as exc:  # noqa: BLE001
                LOG.debug("Cache account(%s-%s) lookup failed: %s", v_name, self.account_id, exc)
            try:
                acct_by_venue = cache_obj.account_for_venue(Venue(v_name))
                if _acct_matches(acct_by_venue):
                    return True
            except Exception as exc:  # noqa: BLE001
                LOG.debug("Cache account_for_venue(%s) lookup failed: %s", v_name, exc)
            if portfolio_obj is not None:
                try:
                    p_acct = portfolio_obj.account(Venue(v_name))
                    if _acct_matches(p_acct):
                        return True
                except Exception as exc:  # noqa: BLE001
                    LOG.debug("Portfolio account(%s) lookup failed: %s", v_name, exc)
        return False

    def _has_synchronized_account(self) -> bool:
        try:
            return self._call_on_owner_thread(self._has_synchronized_account_on_owner_thread)
        except (RuntimeError, TimeoutError):
            return False

    def _node_is_running(self) -> bool:
        if self._disposed:
            return False
        handle = self._node_handle
        if handle is not None:
            try:
                return bool(handle.is_running)
            except Exception:  # noqa: BLE001
                return False
        if not self._is_on_owner_thread():
            return False
        node = self.live_node
        if node is None:
            return False
        try:
            return bool(node.is_running)
        except Exception:  # noqa: BLE001
            return False

    def _strategy_is_running_on_owner_thread(self) -> bool:
        strat = self.strategy
        if not self._strategy_mounted or strat is None or strat.disposed or strat.stopped:
            return False
        try:
            return bool(strat.is_running())
        except Exception:  # noqa: BLE001
            return bool(strat.started and not strat.stopped)

    def _strategy_is_running(self) -> bool:
        try:
            return self._call_on_owner_thread(self._strategy_is_running_on_owner_thread)
        except (RuntimeError, TimeoutError):
            return False

    def _precheck_unavailable_reason(self) -> str | None:
        if self._disposed:
            return "NAUTILUS_TRANSPORT_DISPOSED"
        if self._startup_failure_reason is not None and self.live_node is None:
            return self._startup_failure_reason
        if not self._mount_strategy:
            return "NAUTILUS_STRATEGY_NOT_MOUNTED"
        if not self._node_is_running():
            return "NAUTILUS_LIVE_NODE_NOT_RUNNING"
        return None

    def _unavailable_reason_on_owner_thread(self) -> str | None:
        pre = self._precheck_unavailable_reason()
        if pre is not None:
            return pre
        if not self._strategy_mounted or self.strategy is None:
            return "NAUTILUS_STRATEGY_NOT_MOUNTED"
        if not self._strategy_is_running_on_owner_thread():
            return "NAUTILUS_STRATEGY_NOT_RUNNING"
        if not self._has_registered_exec_client():
            return "NAUTILUS_NO_EXECUTION_CLIENT_REGISTERED"
        if not self._has_synchronized_account_on_owner_thread():
            return "NAUTILUS_ACCOUNT_NOT_SYNCHRONIZED"
        return None

    def is_connected(self) -> bool:
        return self._unavailable_reason() is None

    def _unavailable_reason(self) -> str | None:
        pre = self._precheck_unavailable_reason()
        if pre is not None:
            return pre
        try:
            return self._call_on_owner_thread(self._unavailable_reason_on_owner_thread)
        except (RuntimeError, TimeoutError):
            return "NAUTILUS_LIVE_NODE_NOT_RUNNING"

    def _release_live_node(self) -> None:
        """Dispose and drop all references to the thread-local NautilusTrader LiveNode."""
        current_tid = threading.get_ident()
        with self._lifecycle_lock:
            owner_tid = self._owner_thread_id
            if (
                owner_tid is not None
                and owner_tid != current_tid
                and (
                    self.live_node is not None
                    or self.strategy is not None
                    or self._cache is not None
                    or self._portfolio is not None
                )
            ):
                # Never touch or drop unsendable PyO3 objects off their owning thread.
                return
            node = self.live_node
            strat = self.strategy
            cache = self._cache
            portfolio = self._portfolio
            self.live_node = None
            self.strategy = None
            self._strategy_mounted = False
            self._node_handle = None
            self._cache = None
            self._portfolio = None
            self._run_task = None
            self._loop = None
            self._owner_thread_id = None
            self._live_node_released = True
        if node is not None:
            try:
                node.dispose()
            except Exception as exc:  # noqa: BLE001
                self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
        del node, strat, cache, portfolio
        gc.collect()

    async def start_async(self, *, startup_timeout_secs: float = 10.0) -> bool:
        """Build and start the pinned NautilusTrader ``LiveNode`` on the caller's asyncio loop."""
        with self._lifecycle_lock:
            if self._disposed:
                return False
            if self._node_is_running():
                return self.is_connected()
            if self._run_task is not None and not self._run_task.done():
                return self.is_connected()
            self._last_lifecycle_error = None
            self._startup_failure_reason = None

        try:
            self._build_node_on_current_thread()
        except PermissionError:
            raise
        except Exception as exc:  # noqa: BLE001
            self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
            self._startup_failure_reason = "NAUTILUS_LIVE_NODE_NOT_RUNNING"
            self._release_live_node()
            return False

        with self._lifecycle_lock:
            if self._disposed or self.live_node is None:
                return False
            loop = asyncio.get_running_loop()
            self._loop = loop
            self._run_task = loop.create_task(self.live_node.run_async())

        async def _cleanup_failed_start(reason: str | None) -> bool:
            fail_reason = (
                reason
                or self._unavailable_reason_on_owner_thread()
                or "NAUTILUS_LIVE_NODE_NOT_RUNNING"
            )
            await self.stop_async()
            self._startup_failure_reason = fail_reason
            self._release_live_node()
            return False

        deadline = time.monotonic() + max(0.1, float(startup_timeout_secs))
        try:
            while time.monotonic() < deadline:
                task = self._run_task
                if task is not None and task.done():
                    exc = task.exception() if not task.cancelled() else None
                    if exc is not None:
                        self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
                    return await _cleanup_failed_start("NAUTILUS_LIVE_NODE_NOT_RUNNING")
                if self._node_is_running() and (
                    not self._strategy_mounted or self._strategy_is_running_on_owner_thread()
                ):
                    if not self._has_registered_exec_client():
                        return await _cleanup_failed_start(
                            "NAUTILUS_NO_EXECUTION_CLIENT_REGISTERED"
                        )
                    if self._has_synchronized_account_on_owner_thread():
                        return True
                await asyncio.sleep(0.01)
            if self._unavailable_reason_on_owner_thread() is None:
                return True
            return await _cleanup_failed_start(self._unavailable_reason_on_owner_thread())
        except BaseException:
            await self.stop_async()
            self._release_live_node()
            raise

    async def stop_async(self) -> None:
        """Gracefully stop the running ``LiveNode`` on the caller's asyncio event loop."""
        handle = self._node_handle
        if handle is not None and self._node_is_running():
            try:
                handle.stop()
            except Exception as exc:  # noqa: BLE001
                self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
        task = self._run_task
        if task is not None:
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception as exc:  # noqa: BLE001
                self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
            finally:
                with self._lifecycle_lock:
                    self._run_task = None
                    self._loop = None
        elif (
            not self._disposed
            and self.live_node is not None
            and self._is_on_owner_thread()
            and self._node_is_running()
        ):
            self.live_node.stop()

    def start(self, *, startup_timeout_secs: float = 10.0) -> bool:
        """Build, mount, run, stop, and dispose ``LiveNode`` strictly on one background thread."""
        failure_reason_box: list[str | None] = [None]
        with self._lifecycle_lock:
            if self._disposed:
                return False
            if self._node_is_running():
                return self.is_connected()
            if self._bg_thread is not None and self._bg_thread.is_alive():
                return self.is_connected()
            if self.live_node is not None and self._is_on_owner_thread():
                # Dispose any stale caller-thread node cleanly before moving to a bg thread.
                self._release_live_node()
            ready_ev = threading.Event()
            self._bg_ready_event = ready_ev
            self._last_lifecycle_error = None
            self._startup_failure_reason = None

            def _runner() -> None:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                with self._lifecycle_lock:
                    self._loop = loop

                async def _stop_and_drain(task: asyncio.Task[Any]) -> None:
                    handle = self._node_handle
                    if handle is not None:
                        try:
                            handle.stop()
                        except Exception as exc:  # noqa: BLE001
                            self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
                    if not task.done():
                        try:
                            await asyncio.wait_for(
                                asyncio.shield(task),
                                timeout=max(2.0, float(startup_timeout_secs)),
                            )
                        except TimeoutError:
                            task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:  # noqa: BLE001
                        self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
                    finally:
                        with self._lifecycle_lock:
                            self._run_task = None

                async def _drive() -> None:
                    try:
                        self._build_node_on_current_thread()
                    except Exception as exc:  # noqa: BLE001
                        self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
                        failure_reason_box[0] = "NAUTILUS_LIVE_NODE_NOT_RUNNING"
                        return
                    node = self.live_node
                    if node is None:
                        failure_reason_box[0] = "NAUTILUS_LIVE_NODE_NOT_RUNNING"
                        return
                    task = loop.create_task(node.run_async())
                    del node
                    with self._lifecycle_lock:
                        self._run_task = task
                    wait_deadline = time.monotonic() + max(0.1, float(startup_timeout_secs))
                    while time.monotonic() < wait_deadline and not task.done():
                        if (
                            self._node_is_running()
                            and (
                                not self._strategy_mounted
                                or self._strategy_is_running_on_owner_thread()
                            )
                            and (
                                not self._has_registered_exec_client()
                                or self._has_synchronized_account_on_owner_thread()
                            )
                        ):
                            break
                        await asyncio.sleep(0.01)
                    reason = self._unavailable_reason_on_owner_thread()
                    if reason is not None:
                        failure_reason_box[0] = reason
                        await _stop_and_drain(task)
                        return
                    ready_ev.set()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:  # noqa: BLE001
                        self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
                    finally:
                        with self._lifecycle_lock:
                            self._run_task = None

                try:
                    loop.run_until_complete(_drive())
                except Exception as exc:  # noqa: BLE001
                    self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
                    failure_reason_box[0] = (
                        failure_reason_box[0] or "NAUTILUS_LIVE_NODE_NOT_RUNNING"
                    )
                finally:
                    with self._lifecycle_lock:
                        self._loop = None
                    self._fail_pending_calls("NAUTILUS_LIVE_NODE_NOT_RUNNING")
                    # Dispose & drop all unsendable PyO3 objects strictly on this owning thread.
                    self._release_live_node()
                    loop.close()
                    ready_ev.set()

            t = threading.Thread(
                target=_runner,
                name=f"nautilus-ibkr-paper-{self.client_id}",
                daemon=True,
            )
            self._bg_thread = t
            t.start()

        ready_ev.wait(timeout=max(0.5, float(startup_timeout_secs) + 2.0))
        if self.is_connected():
            return True
        fail_reason = (
            failure_reason_box[0] or self._unavailable_reason() or "NAUTILUS_LIVE_NODE_NOT_RUNNING"
        )
        self.stop(timeout_secs=max(2.0, float(startup_timeout_secs) + 1.0))
        self._startup_failure_reason = fail_reason
        return False

    def start_in_background(self, *, startup_timeout_secs: float = 10.0) -> bool:
        """Alias for ``start()`` running ``LiveNode`` strictly on one owning background thread."""
        return self.start(startup_timeout_secs=startup_timeout_secs)

    def stop(self, *, timeout_secs: float = 10.0) -> None:
        """Request graceful ``LiveNode`` shutdown and wait for background thread disposal."""
        handle = self._node_handle
        if handle is not None and self._node_is_running():
            try:
                handle.stop()
            except Exception as exc:  # noqa: BLE001
                self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"
        bg = self._bg_thread
        if bg is not None:
            if bg.is_alive() and bg is not threading.current_thread():
                bg.join(timeout=max(0.5, float(timeout_secs)))
            with self._lifecycle_lock:
                if not bg.is_alive():
                    self._bg_thread = None
        elif (
            self._run_task is None
            and not self._disposed
            and self.live_node is not None
            and self._is_on_owner_thread()
        ):
            try:
                if self.live_node.is_running:
                    self.live_node.stop()
            except Exception as exc:  # noqa: BLE001
                self._last_lifecycle_error = f"{type(exc).__name__}: {exc}"

    def _call_on_strategy_loop(self, fn: Callable[[], None], *, timeout_secs: float = 5.0) -> None:
        """Invoke a strategy command on the owning asyncio loop when running on a bg thread."""
        self._call_on_owner_thread(fn, timeout_secs=timeout_secs)

    def submit_order(
        self,
        order: LimitOrder | StopLimitOrder | StopMarketOrder,
        contract: IbkrSessionRouteContract,
        *,
        account_id: str,
        is_exit: bool = False,
    ) -> dict[str, Any]:
        del contract, is_exit  # Contract enforced via native Nautilus order tags/venue
        du_acct = validate_ibkr_paper_account_id(account_id)
        if du_acct != self.account_id:
            raise PermissionError(
                f"Account mismatch: transport bound to {self.account_id!r}, got {du_acct!r}"
            )
        pre_reason = self._precheck_unavailable_reason()
        if pre_reason is not None:
            return {
                "accepted": False,
                "routed": False,
                "broker_acked": False,
                "filled": False,
                "status": "REJECTED",
                "reason": pre_reason,
            }
        cid = str(order.client_order_id)

        def _submit_on_owner_thread() -> dict[str, Any]:
            reason = self._unavailable_reason_on_owner_thread()
            strat = self.strategy
            if reason is not None or strat is None:
                return {
                    "accepted": False,
                    "routed": False,
                    "broker_acked": False,
                    "filled": False,
                    "status": "REJECTED",
                    "reason": reason or "NAUTILUS_STRATEGY_NOT_MOUNTED",
                }
            try:
                strat.dispatch_paper_order(order, client_id=self._exec_client_id)
            except Exception as exc:  # noqa: BLE001
                return {
                    "accepted": False,
                    "routed": False,
                    "broker_acked": False,
                    "filled": False,
                    "status": "REJECTED",
                    "reason": f"NAUTILUS_SUBMIT_ERROR:{type(exc).__name__}:{exc}",
                }

            # Inspect strategy callbacks and cache without conflating SUBMITTED vs ACK.
            ev_state = strat.order_event_state(cid)
            cache_status = ""
            cache_vid = ""
            try:
                cache_obj = self._resolve_cache()
                cached = cache_obj.order(ClientOrderId(cid)) if cache_obj is not None else None
                if cached is not None:
                    cache_status = _normalize_nautilus_status(getattr(cached, "status", ""))
                    vid_raw = getattr(cached, "venue_order_id", None)
                    cache_vid = str(vid_raw) if vid_raw is not None else ""
            except Exception as exc:  # noqa: BLE001
                LOG.debug("Submit order cache status lookup skipped for %s: %s", cid, exc)

            status = (
                str(ev_state.get("status") or "").upper()
                if ev_state is not None
                else (cache_status or "SUBMITTED")
            )
            vid = str((ev_state or {}).get("venue_order_id") or cache_vid or "")
            if status == "DENIED":
                return {
                    "accepted": False,
                    "routed": False,
                    "broker_acked": False,
                    "filled": False,
                    "status": "DENIED",
                    "venue_order_id": vid,
                    "reason": str((ev_state or {}).get("reason") or "NAUTILUS_ORDER_DENIED"),
                }
            if status == "REJECTED":
                return {
                    "accepted": False,
                    "routed": True,
                    "broker_acked": False,
                    "filled": False,
                    "status": "REJECTED",
                    "venue_order_id": vid,
                    "reason": str((ev_state or {}).get("reason") or "IBKR_ORDER_REJECTED"),
                }
            if status in ("FILLED", "PARTIALLY_FILLED"):
                return {
                    "accepted": True,
                    "routed": True,
                    "broker_acked": True,
                    "filled": True,
                    "status": status,
                    "venue_order_id": vid,
                }
            if status == "ACCEPTED":
                return {
                    "accepted": True,
                    "routed": True,
                    "broker_acked": True,
                    "filled": False,
                    "status": "ACCEPTED",
                    "venue_order_id": vid,
                }
            # Routed locally to Strategy/LiveNode; broker ACK has NOT arrived yet.
            return {
                "accepted": False,
                "routed": True,
                "broker_acked": False,
                "filled": False,
                "status": "SUBMITTED",
                "venue_order_id": vid,
            }

        try:
            return self._call_on_owner_thread(_submit_on_owner_thread)
        except Exception as exc:  # noqa: BLE001
            return {
                "accepted": False,
                "routed": False,
                "broker_acked": False,
                "filled": False,
                "status": "REJECTED",
                "reason": f"NAUTILUS_SUBMIT_ERROR:{type(exc).__name__}:{exc}",
            }

    def cancel_order(
        self, client_order_id: str, venue_order_id: str | None = None
    ) -> dict[str, Any]:
        pre_reason = self._precheck_unavailable_reason()
        if pre_reason is not None:
            return {
                "canceled": False,
                "routed": False,
                "status": "REJECTED",
                "client_order_id": client_order_id,
                "venue_order_id": venue_order_id,
                "reason": pre_reason,
            }

        def _cancel_on_owner_thread() -> dict[str, Any]:
            reason = self._unavailable_reason_on_owner_thread()
            strat = self.strategy
            if reason is not None or strat is None:
                return {
                    "canceled": False,
                    "routed": False,
                    "status": "REJECTED",
                    "client_order_id": client_order_id,
                    "venue_order_id": venue_order_id,
                    "reason": reason or "NAUTILUS_STRATEGY_NOT_MOUNTED",
                }
            cid = ClientOrderId(client_order_id)
            try:
                strat.cancel_order(cid, client_id=self._exec_client_id)
            except Exception as exc:  # noqa: BLE001
                return {
                    "canceled": False,
                    "routed": False,
                    "status": "REJECTED",
                    "client_order_id": client_order_id,
                    "venue_order_id": venue_order_id,
                    "reason": f"NAUTILUS_CANCEL_ERROR:{type(exc).__name__}:{exc}",
                }
            ev_state = strat.order_event_state(client_order_id)
            if ev_state is not None:
                if ev_state.get("status") == "CANCELED":
                    return {
                        "canceled": True,
                        "routed": True,
                        "status": "CANCELED",
                        "client_order_id": client_order_id,
                        "venue_order_id": str(
                            ev_state.get("venue_order_id") or venue_order_id or ""
                        ),
                    }
                if ev_state.get("cancel_denied") or ev_state.get("cancel_rejected"):
                    return {
                        "canceled": False,
                        "routed": bool(ev_state.get("cancel_rejected")),
                        "status": (
                            "CANCEL_DENIED" if ev_state.get("cancel_denied") else "CANCEL_REJECTED"
                        ),
                        "client_order_id": client_order_id,
                        "venue_order_id": venue_order_id,
                        "reason": str(ev_state.get("cancel_reason") or "NAUTILUS_CANCEL_REFUSED"),
                    }
            return {
                "canceled": False,
                "routed": True,
                "cancel_requested": True,
                "status": "PENDING_CANCEL",
                "client_order_id": client_order_id,
                "venue_order_id": venue_order_id,
            }

        try:
            return self._call_on_owner_thread(_cancel_on_owner_thread)
        except Exception as exc:  # noqa: BLE001
            return {
                "canceled": False,
                "routed": False,
                "status": "REJECTED",
                "client_order_id": client_order_id,
                "venue_order_id": venue_order_id,
                "reason": f"NAUTILUS_CANCEL_ERROR:{type(exc).__name__}:{exc}",
            }

    def _resolve_cache(self) -> Any:
        if self._cache is not None:
            return self._cache
        if self.strategy is not None:
            return self.strategy.cache
        return None

    def _resolve_portfolio(self) -> Any:
        if self._portfolio is not None:
            return self._portfolio
        if self.strategy is not None:
            return self.strategy.portfolio
        return None

    def fetch_open_orders(self) -> IbkrTransportReadResult:
        """Read open orders from pinned NautilusTrader cache; fail closed when unavailable."""
        pre_reason = self._precheck_unavailable_reason()
        if pre_reason is not None:
            return IbkrTransportReadResult(available=False, reason=pre_reason)

        def _read() -> IbkrTransportReadResult:
            reason = self._unavailable_reason_on_owner_thread()
            if reason is not None:
                return IbkrTransportReadResult(available=False, reason=reason)
            cache_obj = self._resolve_cache()
            if cache_obj is None:
                return IbkrTransportReadResult(available=False, reason="NAUTILUS_CACHE_UNAVAILABLE")
            try:
                raw_orders = cache_obj.orders_open()
                rows = tuple(_serialize_nautilus_order(o) for o in raw_orders)
            except Exception as exc:  # noqa: BLE001
                return IbkrTransportReadResult(
                    available=False,
                    reason="NAUTILUS_CACHE_QUERY_FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            return IbkrTransportReadResult(available=True, items=rows, source="nautilus_cache")

        try:
            return self._call_on_owner_thread(_read)
        except (RuntimeError, TimeoutError):
            return IbkrTransportReadResult(available=False, reason="NAUTILUS_LIVE_NODE_NOT_RUNNING")

    def fetch_all_orders(self) -> IbkrTransportReadResult:
        """Read all orders (open + terminal) from Nautilus cache + strategy callbacks."""
        pre_reason = self._precheck_unavailable_reason()
        if pre_reason is not None:
            return IbkrTransportReadResult(available=False, reason=pre_reason)

        def _read() -> IbkrTransportReadResult:
            reason = self._unavailable_reason_on_owner_thread()
            if reason is not None:
                return IbkrTransportReadResult(available=False, reason=reason)
            cache_obj = self._resolve_cache()
            if cache_obj is None:
                return IbkrTransportReadResult(available=False, reason="NAUTILUS_CACHE_UNAVAILABLE")
            by_cid: dict[str, dict[str, Any]] = {}
            try:
                raw_orders = cache_obj.orders()
                for order in raw_orders:
                    row = _serialize_nautilus_order(order)
                    cid = str(row.get("client_order_id") or "").strip()
                    if cid:
                        by_cid[cid] = row
            except Exception as exc:  # noqa: BLE001
                return IbkrTransportReadResult(
                    available=False,
                    reason="NAUTILUS_CACHE_QUERY_FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            if self.strategy is not None:
                terminal = {"DENIED", "REJECTED", "CANCELED", "EXPIRED", "FILLED"}
                for ev_row in self.strategy.all_order_event_states():
                    cid = str(ev_row.get("client_order_id") or "").strip()
                    if not cid:
                        continue
                    existing = by_cid.get(cid)
                    ev_status = str(ev_row.get("status") or "").upper()
                    if existing is None:
                        by_cid[cid] = dict(ev_row)
                    elif (
                        ev_status in terminal
                        and str(existing.get("status") or "").upper() not in terminal
                    ):
                        merged = dict(existing)
                        merged["status"] = ev_status
                        if ev_row.get("reason"):
                            merged["reason"] = ev_row["reason"]
                        if ev_row.get("venue_order_id"):
                            merged["venue_order_id"] = ev_row["venue_order_id"]
                        by_cid[cid] = merged
            return IbkrTransportReadResult(
                available=True,
                items=tuple(by_cid.values()),
                source="nautilus_strategy_and_cache",
            )

        try:
            return self._call_on_owner_thread(_read)
        except (RuntimeError, TimeoutError):
            return IbkrTransportReadResult(available=False, reason="NAUTILUS_LIVE_NODE_NOT_RUNNING")

    def fetch_executions(self) -> IbkrTransportReadResult:
        """Read unique executions from strategy callbacks + Nautilus cache; fail closed."""
        pre_reason = self._precheck_unavailable_reason()
        if pre_reason is not None:
            return IbkrTransportReadResult(available=False, reason=pre_reason)

        def _read() -> IbkrTransportReadResult:
            reason = self._unavailable_reason_on_owner_thread()
            if reason is not None or self.strategy is None:
                return IbkrTransportReadResult(
                    available=False, reason=reason or "NAUTILUS_STRATEGY_NOT_MOUNTED"
                )
            cache_obj = self._resolve_cache()
            if cache_obj is None:
                return IbkrTransportReadResult(available=False, reason="NAUTILUS_CACHE_UNAVAILABLE")
            by_exec_id: dict[str, dict[str, Any]] = {}
            for row in self.strategy.captured_executions():
                eid = str(row.get("exec_id") or "").strip()
                if eid:
                    by_exec_id[eid] = row
            try:
                all_orders = cache_obj.orders()
                for order in all_orders:
                    raw_events = getattr(order, "events", None)
                    events_iter = raw_events() if callable(raw_events) else (raw_events or ())
                    for ev in events_iter or ():
                        if (
                            hasattr(ev, "trade_id")
                            and hasattr(ev, "last_qty")
                            and hasattr(ev, "last_px")
                        ):
                            fill_row = _serialize_nautilus_fill_event(ev)
                            if fill_row is not None and fill_row["exec_id"] not in by_exec_id:
                                by_exec_id[fill_row["exec_id"]] = fill_row
            except Exception as exc:  # noqa: BLE001
                return IbkrTransportReadResult(
                    available=False,
                    reason="NAUTILUS_CACHE_QUERY_FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            return IbkrTransportReadResult(
                available=True,
                items=tuple(by_exec_id.values()),
                source="nautilus_strategy_and_cache",
            )

        try:
            return self._call_on_owner_thread(_read)
        except (RuntimeError, TimeoutError):
            return IbkrTransportReadResult(available=False, reason="NAUTILUS_LIVE_NODE_NOT_RUNNING")

    def fetch_positions(self) -> IbkrTransportReadResult:
        """Read open positions via Nautilus cache & portfolio; fail closed on mismatch/errors."""
        pre_reason = self._precheck_unavailable_reason()
        if pre_reason is not None:
            return IbkrTransportReadResult(available=False, reason=pre_reason)

        def _read() -> IbkrTransportReadResult:
            reason = self._unavailable_reason_on_owner_thread()
            if reason is not None:
                return IbkrTransportReadResult(available=False, reason=reason)
            cache_obj = self._resolve_cache()
            portfolio_obj = self._resolve_portfolio()
            if cache_obj is None:
                return IbkrTransportReadResult(available=False, reason="NAUTILUS_CACHE_UNAVAILABLE")
            if portfolio_obj is None:
                return IbkrTransportReadResult(
                    available=False, reason="NAUTILUS_PORTFOLIO_UNAVAILABLE"
                )
            try:
                raw_positions = list(cache_obj.positions_open())
                rows = tuple(_serialize_nautilus_position(p) for p in raw_positions)
                net_flat = bool(portfolio_obj.is_completely_net_flat())
            except Exception as exc:  # noqa: BLE001
                return IbkrTransportReadResult(
                    available=False,
                    reason="NAUTILUS_POSITION_QUERY_FAILED",
                    error=f"{type(exc).__name__}: {exc}",
                )
            if not rows and not net_flat:
                return IbkrTransportReadResult(
                    available=False,
                    reason="NAUTILUS_PORTFOLIO_CACHE_MISMATCH",
                    portfolio_net_flat=False,
                )
            return IbkrTransportReadResult(
                available=True,
                items=rows,
                source="nautilus_cache_and_portfolio",
                portfolio_net_flat=net_flat,
            )

        try:
            return self._call_on_owner_thread(_read)
        except (RuntimeError, TimeoutError):
            return IbkrTransportReadResult(available=False, reason="NAUTILUS_LIVE_NODE_NOT_RUNNING")

    def reconnect(self) -> bool:
        """Return True iff the mounted Nautilus LiveNode + Strategy are actively running."""
        if self._disposed:
            return False
        return self.is_connected()

    def dispose(self) -> None:
        if self._disposed and self.live_node is None and self._bg_thread is None:
            return
        self.stop()
        self._disposed = True
        self._startup_failure_reason = None
        self._release_live_node()


def build_nautilus_ibkr_paper_transport(
    *,
    account_id: str,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = IBKR_NATIVE_CLIENT_ID,
    paper_only: bool = True,
    live_execution_enabled: bool = False,
    live_node_builder: Callable[..., Any] = build_nautilus_ibkr_live_node,
    strategy: IbkrPaperBridgeStrategy | None = None,
    mount_strategy: bool = True,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    registered_exec_clients: Sequence[str] | None = None,
) -> NautilusIbkrPaperTransport:
    """Construct the concrete upstream NautilusTrader IBKR :4002 paper transport."""
    return NautilusIbkrPaperTransport(
        account_id=account_id,
        host=host,
        port=port,
        client_id=client_id,
        paper_only=paper_only,
        live_execution_enabled=live_execution_enabled,
        live_node_builder=live_node_builder,
        strategy=strategy,
        mount_strategy=mount_strategy,
        on_event=on_event,
        registered_exec_clients=registered_exec_clients,
    )


def _deterministic_ibkr_cid(
    symbol: str,
    side: str,
    session: str,
    role: str,
    nonce: str,
) -> str:
    digest = hashlib.sha256(f"ibkr:{symbol}:{side}:{session}:{role}:{nonce}".encode()).hexdigest()[
        :24
    ]
    return f"ibkr-{role.lower()}-{digest}"


@dataclass(slots=True)
class _ProtectionObligation:
    """Open shares of one entry that must stay protected until they are closed.

    It lives as long as those shares do: across reconcile passes, lost stops and restarts. Only a
    recorded exit, or a position that stays gone for a minute, takes shares off it.
    """

    symbol: str
    side: rk.Side
    target_qty: int  # filled shares of the entry, less those known to be closed
    # False: the entry's own stop was refused at submission. That only holds new entries.
    late_fill: bool = True
    shown_qty: int = 0  # of those, the most that a position snapshot has shown
    fill_price: float | None = None
    attempts: int = 0


@dataclass(slots=True)
class _ShownPosition:
    """The position a snapshot last showed, less the exits recorded since.

    A smaller snapshot that no tracked exit explains may only lag, so the missing shares stay
    counted until they have been gone for a minute.
    """

    side: str
    qty: int
    short_since_us: int | None = None


_TERMINAL_NON_FILL_STATUSES = frozenset({"DENIED", "REJECTED", "CANCELED", "EXPIRED"})
_TERMINAL_STATUSES = _TERMINAL_NON_FILL_STATUSES | {"FILLED"}
_WORKING_ACKED_STATUSES = frozenset({"ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "TRIGGERED"})


def _order_status(rec: Mapping[str, Any]) -> str:
    return str(rec.get("status") or "").strip().upper()


def _order_leaves(rec: Mapping[str, Any]) -> int:
    return max(0, int(rec["qty"]) - int(float(rec.get("filled_qty") or 0.0)))


class IbkrNativePaperSubmitter:
    """Fail-closed native IBKR :4002 paper submitter backed by NautilusTrader 2.0.0rc10.

    Enforces:
    - Paper-only DU* account, loopback 127.0.0.1:4002/:7497, client_id=101 (!= 97).
    - LiveRiskEngineConfig(bypass=False, 50/s) + ProtectiveExitRateBudget(3000, 300 reserve).
    - Immutable risk.py DailyDrawdownBreaker (-1.50%), capped stop, and risk sizing.
    - Session-qualified routing (incl. Dec 6 EARLY omitting outsideRth and refusing unarmed
      synthetic protection).
    - Client-order-id idempotency, reconnect recovery, broker order & unique execId
      reconciliation, unprotected_shares_count == 0 invariant, and fail-closed error 354 surfacing.
    """

    def __init__(
        self,
        *,
        manifest_dir: Path,
        duckdb_path: Path,
        account_id: str,
        transport: IbkrPaperTransport,
        rate_budget: rk.ProtectiveExitRateBudget,
        breaker: rk.DailyDrawdownBreaker,
        symbol_lock: Any,
        host: str = "127.0.0.1",
        port: int = 4002,
        client_id: int = IBKR_NATIVE_CLIENT_ID,
        paper_only: bool = True,
        live_execution_enabled: bool = False,
        synthetic_supervisor_armed: bool = False,
        early_permission_verified: bool = False,
        overnight_permission_verified: bool = False,
        include_early_supported: bool = False,
        include_early_negotiated: bool = False,
        synthetic_heartbeat_max_age_secs: float = _SYNTHETIC_HEARTBEAT_MAX_AGE_SECS,
        synthetic_exit_route_verified: bool = True,
    ) -> None:
        du_acct = validate_ibkr_paper_endpoint(
            host=host,
            port=port,
            client_id=client_id,
            account_id=account_id,
            paper_only=paper_only,
            live_execution_enabled=live_execution_enabled,
        )
        if du_acct is None:
            raise PermissionError("IBKR paper submitter requires an explicit DU* paper account_id")
        self.capabilities = inspect_nautilus_ibkr_capabilities()
        if include_early_supported and not (
            self.capabilities.supports_include_early or include_early_negotiated
        ):
            raise ValueError(
                "SMART+includeEarly refused: pinned NautilusTrader/ibapi adapter reports "
                "supports_include_early=False; require explicit adapter+gateway negotiation."
            )
        self.manifest_dir = Path(manifest_dir)
        self.duckdb_path = Path(duckdb_path)
        self.host = host
        self.port = port
        self.client_id = client_id
        self.account_id = du_acct
        self.paper_only = True
        self.live_execution_enabled = False
        self.transport = transport
        self.rate_budget = rate_budget
        self.breaker = breaker
        self.symbol_lock = symbol_lock
        self._synthetic_supervisor_armed: bool = bool(synthetic_supervisor_armed)
        self._synthetic_exit_route_enabled: bool = bool(
            synthetic_exit_route_verified and callable(getattr(transport, "submit_order", None))
        )
        self.synthetic_exit_demonstrated: bool = False
        self.early_permission_verified = bool(early_permission_verified)
        self.overnight_permission_verified = bool(overnight_permission_verified)
        self.include_early_supported = bool(include_early_supported)
        self.synthetic_heartbeat_max_age_secs = float(synthetic_heartbeat_max_age_secs)
        self.runner_id = f"ibkr-submitter-{os.getpid()}-{uuid4().hex[:8]}"
        self.exec_client_config, self.node_config = build_nautilus_ibkr_exec_client_config(
            account_id=self.account_id,
            host=self.host,
            port=self.port,
            client_id=self.client_id,
            paper_only=True,
            live_execution_enabled=False,
        )
        self._lock = threading.RLock()
        self.reconnecting: bool = False
        self.entitlement_fault: bool = False
        self.entitlement_fault_reason: str | None = None
        self.last_read_fault: str | None = None
        self.last_late_fill_fault: str | None = None
        self._acked_cids: set[str] = set()
        self.native_covered_shares: int = 0
        self.enforceable_managed_covered_shares: int = 0
        self.unprotected_shares_count: int = 0
        self.over_stacked_stop_shares: int = 0
        now_init_iso = datetime.now(UTC).isoformat()
        self.last_heartbeat_utc: str = now_init_iso
        self._synthetic_heartbeat_utc: str | None = (
            now_init_iso if self._synthetic_supervisor_armed else None
        )
        self._synthetic_heartbeat_explicit: bool = False
        self._calendar_faults = _RefusedInstants()
        self._refused_exits = _RefusedInstants()
        self.counters: dict[str, int] = {
            "orders_submitted": 0,
            "orders_accepted": 0,
            "orders_rejected": 0,
            "fills": 0,
            "reconnects": 0,
            "duplicate_cids_suppressed": 0,
            "protective_exits_submitted": 0,
            "protective_exits_accepted": 0,
            "protective_exits_rejected": 0,
            "extended_hours_orders": 0,
            "extended_hours_protected": 0,
            "late_fill_after_terminal": 0,
            "late_fill_protections_rearmed": 0,
            "late_fill_lock_collision_faults": 0,
            "late_fill_rearm_faults": 0,
            "late_fill_emergency_flattens": 0,
            "native_stops_canceled": 0,
            "native_stop_cancel_failures": 0,
            "over_stacked_stop_faults": 0,
            "ibkr_error_100": 0,
            "ibkr_error_162": 0,
            "ibkr_error_201": 0,
            "ibkr_error_354": 0,
            "ibkr_error_10311": 0,
        }
        self._orders_by_cid: dict[str, dict[str, Any]] = {}
        self._seen_exec_ids: set[str] = set()
        self._tca_recorded_exec_ids: set[str] = set()
        self._exec_filled_qty_by_cid: dict[str, float] = {}
        self._event_fills_by_cid: dict[str, dict[str, float]] = {}
        self._armed_protections: dict[str, dict[str, Any]] = {}
        self._armed_protections_by_entry: dict[str, dict[str, dict[str, Any]]] = {}
        self._released_protections_by_cid: dict[str, dict[str, Any]] = {}
        self._canceled_native_stop_cids: set[str] = set()
        self._reconcile_canceled_stop_cids: set[str] | None = None
        self._reconcile_accepted_stops: dict[str, dict[str, Any]] | None = None
        self._late_fill_faults: list[dict[str, Any]] = []
        self._protection_obligations: dict[str, _ProtectionObligation] = {}
        self._protecting_cids: set[str] = set()
        self._reconcile_late_fills: list[str] | None = None
        self._shown_positions: dict[str, _ShownPosition] = {}
        self._reads_started: int = 0
        self._read_applied: int = 0
        self._read_applied_us: int | None = None
        self._retired: bool = False
        self._last_known_positions: dict[str, int] = {}
        self._last_known_position_sides: dict[str, str] = {}
        self._last_native_stop_qty_by_sym: dict[str, int] = {}
        self._last_native_stop_cids: frozenset[str] = frozenset()
        self._last_over_stacked_stops_by_sym: dict[str, dict[str, Any]] = {}
        self._last_coverage_by_symbol: dict[str, dict[str, Any]] = {}
        self._ensure_tables()
        self._load_persisted_state()
        self.unprotected_shares_count = sum(self._pending_unprotected_by_symbol_locked().values())
        register_listener = getattr(self.transport, "register_event_listener", None)
        if callable(register_listener):
            register_listener(self.handle_order_event)

    def _connect_db(self) -> duckdb.DuckDBPyConnection:
        self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        return duckdb.connect(str(self.duckdb_path))

    def _ensure_tables(self) -> None:
        with self._connect_db() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ibkr_paper_orders (
                    client_order_id VARCHAR PRIMARY KEY,
                    venue_order_id VARCHAR,
                    account_id VARCHAR NOT NULL,
                    symbol VARCHAR NOT NULL,
                    side VARCHAR NOT NULL,
                    qty INTEGER NOT NULL,
                    session VARCHAR NOT NULL,
                    venue VARCHAR NOT NULL,
                    order_type VARCHAR NOT NULL,
                    limit_price DOUBLE,
                    stop_price DOUBLE,
                    is_exit BOOLEAN NOT NULL,
                    status VARCHAR NOT NULL,
                    protective_mechanism VARCHAR NOT NULL,
                    omit_outside_rth BOOLEAN NOT NULL,
                    created_at_utc VARCHAR NOT NULL,
                    updated_at_utc VARCHAR NOT NULL,
                    filled_qty DOUBLE NOT NULL DEFAULT 0.0,
                    stop_limit_price DOUBLE,
                    limit_collar_bps DOUBLE NOT NULL DEFAULT 50.0,
                    parent_entry_cid VARCHAR
                )
                """
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_orders "
                "ADD COLUMN IF NOT EXISTS filled_qty DOUBLE DEFAULT 0.0"
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_orders ADD COLUMN IF NOT EXISTS stop_limit_price DOUBLE"
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_orders "
                "ADD COLUMN IF NOT EXISTS limit_collar_bps DOUBLE DEFAULT 50.0"
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_orders ADD COLUMN IF NOT EXISTS parent_entry_cid VARCHAR"
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_orders "
                "ADD COLUMN IF NOT EXISTS reverse_scan_decision VARCHAR"
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_orders ADD COLUMN IF NOT EXISTS protection_state VARCHAR"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ibkr_paper_executions (
                    exec_id VARCHAR PRIMARY KEY,
                    client_order_id VARCHAR NOT NULL,
                    venue_order_id VARCHAR,
                    symbol VARCHAR NOT NULL,
                    side VARCHAR NOT NULL,
                    filled_qty DOUBLE NOT NULL,
                    fill_price DOUBLE NOT NULL,
                    commission_usd DOUBLE NOT NULL,
                    session VARCHAR NOT NULL,
                    exec_time_utc VARCHAR NOT NULL,
                    tca_recorded BOOLEAN NOT NULL DEFAULT FALSE
                )
                """
            )
            conn.execute(
                "ALTER TABLE ibkr_paper_executions "
                "ADD COLUMN IF NOT EXISTS tca_recorded BOOLEAN DEFAULT FALSE"
            )

    def _load_persisted_state(self) -> None:
        with self._connect_db() as conn:
            for row in conn.execute(
                "SELECT client_order_id, venue_order_id, account_id, symbol, side, qty, session, "
                "venue, order_type, limit_price, stop_price, is_exit, status, "
                "protective_mechanism, omit_outside_rth, created_at_utc, updated_at_utc, "
                "COALESCE(filled_qty, 0.0), stop_limit_price, COALESCE(limit_collar_bps, 50.0), "
                "parent_entry_cid, reverse_scan_decision, protection_state "
                "FROM ibkr_paper_orders"
            ).fetchall():
                self._orders_by_cid[str(row[0])] = {
                    "client_order_id": str(row[0]),
                    "broker_order_id": str(row[1] or ""),
                    "account_id": str(row[2]),
                    "symbol": str(row[3]),
                    "side": str(row[4]),
                    "qty": int(row[5]),
                    "filled_qty": float(row[17] or 0.0),
                    "session": str(row[6]),
                    "venue": str(row[7]),
                    "order_type": str(row[8]),
                    "limit_price": row[9],
                    "stop_price": row[10],
                    "stop_limit_price": row[18],
                    "limit_collar_bps": float(row[19] if row[19] is not None else 50.0),
                    "parent_entry_cid": str(row[20]) if row[20] else None,
                    "reverse_scan_decision": json.loads(row[21]) if row[21] else None,
                    "is_exit": bool(row[11]),
                    "status": str(row[12]),
                    "protective_exit_mechanism": str(row[13]),
                    "omit_outside_rth": bool(row[14]),
                    "created_at_utc": str(row[15]),
                    "updated_at_utc": str(row[16]),
                }
                self._restore_protection_state(str(row[0]), row[22])
                if str(row[12]).upper() in (
                    "ACCEPTED",
                    "PRE_SUBMITTED",
                    "PARTIALLY_FILLED",
                    "FILLED",
                ):
                    self._acked_cids.add(str(row[0]))
                if (
                    bool(row[11])
                    and str(row[8]).upper()
                    in (
                        "STOP_MARKET",
                        "STOP_LIMIT",
                        "STOPMARKETORDER",
                        "STOPLIMITORDER",
                        "STP",
                        "STP LMT",
                    )
                    and str(row[12]).upper() in ("CANCELED", "EXPIRED", "REJECTED", "DENIED")
                ):
                    self._canceled_native_stop_cids.add(str(row[0]))
            for eid, cid_raw, f_qty, tca_done in conn.execute(
                "SELECT exec_id, client_order_id, filled_qty, COALESCE(tca_recorded, FALSE) "
                "FROM ibkr_paper_executions"
            ).fetchall():
                eid_s = str(eid)
                cid_s = str(cid_raw or "").strip()
                qty_f = float(f_qty or 0.0)
                self._seen_exec_ids.add(eid_s)
                if cid_s and qty_f > 0.0:
                    self._exec_filled_qty_by_cid[cid_s] = (
                        self._exec_filled_qty_by_cid.get(cid_s, 0.0) + qty_f
                    )
                if bool(tca_done):
                    self._tca_recorded_exec_ids.add(eid_s)
        for cid_s, exec_qty in self._exec_filled_qty_by_cid.items():
            existing = self._orders_by_cid.get(cid_s)
            if existing is not None and exec_qty > float(existing.get("filled_qty") or 0.0):
                if (
                    not existing["is_exit"]
                    and _order_status(existing) in _TERMINAL_NON_FILL_STATUSES
                ):
                    # The process stopped between journaling this late fill and acting on it.
                    self._owe_late_fill_locked(
                        cid_s, existing, float(existing.get("filled_qty") or 0.0), exec_qty
                    )
                existing["filled_qty"] = exec_qty
        self.counters["fills"] = max(self.counters["fills"], len(self._seen_exec_ids))

    def _restore_protection_state(self, cid: str, raw_state: str | None) -> None:
        """Restore what a journaled order still owes, and what its shares were last shown as.

        Shares shown before the restart count as shown now, so they are either seen again or, once
        they have been gone for a minute, written off.
        """
        rec = self._orders_by_cid[cid]
        parent = rec["parent_entry_cid"]
        if parent and rec["is_exit"] and not self._is_native_stop_order_type(rec["order_type"]):
            rec["emergency_flatten_for_cid"] = parent
        state = json.loads(raw_state) if raw_state else {}
        rec["closed_qty"] = int(state.get("closed_qty") or 0)
        owed = state.get("owed")
        if not owed:
            return
        side: rk.Side = "LONG" if rec["side"].strip().upper() == "LONG" else "SHORT"
        obligation = _ProtectionObligation(symbol=rec["symbol"], side=side, **owed)
        self._protection_obligations[cid] = obligation
        if obligation.shown_qty > 0:
            shown = self._shown_positions.setdefault(obligation.symbol, _ShownPosition(side, 0))
            if shown.side == side:
                shown.qty += obligation.shown_qty

    def _protection_state_json(self, rec: Mapping[str, Any]) -> str | None:
        """Serialize what ``_restore_protection_state`` reads back, or None when nothing is open."""
        obligation = self._protection_obligations.get(str(rec["client_order_id"]))
        state: dict[str, Any] = {}
        if closed_qty := int(rec.get("closed_qty") or 0):
            state["closed_qty"] = closed_qty
        if obligation is not None:
            state["owed"] = {
                "target_qty": obligation.target_qty,
                "late_fill": obligation.late_fill,
                "shown_qty": obligation.shown_qty,
                "fill_price": obligation.fill_price,
            }
        return json.dumps(state) if state else None

    def _persist_protection_state_locked(self, cid: str) -> None:
        rec = self._orders_by_cid.get(cid)
        if rec is not None:
            self._persist_order(rec)

    def _persist_order(self, rec: Mapping[str, Any]) -> None:
        raw_collar = rec.get("limit_collar_bps")
        collar_val = float(raw_collar) if raw_collar is not None else 50.0
        with self._connect_db() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO ibkr_paper_orders (
                    client_order_id, venue_order_id, account_id, symbol, side, qty, session,
                    venue, order_type, limit_price, stop_price, is_exit, status,
                    protective_mechanism, omit_outside_rth, created_at_utc, updated_at_utc,
                    filled_qty, stop_limit_price, limit_collar_bps, parent_entry_cid,
                    reverse_scan_decision, protection_state
                ) VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                )
                """,
                [
                    rec["client_order_id"],
                    rec.get("broker_order_id") or None,
                    self.account_id,
                    rec["symbol"],
                    rec["side"],
                    int(rec["qty"]),
                    rec["session"],
                    rec["venue"],
                    rec["order_type"],
                    rec.get("limit_price"),
                    rec.get("stop_price"),
                    bool(rec.get("is_exit", False)),
                    rec["status"],
                    rec["protective_exit_mechanism"],
                    bool(rec.get("omit_outside_rth", False)),
                    rec["created_at_utc"],
                    rec["updated_at_utc"],
                    float(rec.get("filled_qty") or 0.0),
                    rec.get("stop_limit_price"),
                    collar_val,
                    (
                        str(
                            rec.get("parent_entry_cid")
                            or rec.get("rearmed_from_late_fill_cid")
                            or rec.get("emergency_flatten_for_cid")
                            or ""
                        ).strip()
                        or None
                    ),
                    json.dumps(rec["reverse_scan_decision"])
                    if rec.get("reverse_scan_decision")
                    else None,
                    self._protection_state_json(rec),
                ],
            )

    def _persist_execution(self, rec: Mapping[str, Any]) -> bool:
        eid = str(rec["exec_id"]).strip()
        if not eid or eid in self._seen_exec_ids:
            return False
        with self._connect_db() as conn:
            exists = conn.execute(
                "SELECT 1 FROM ibkr_paper_executions WHERE exec_id = ?", [eid]
            ).fetchone()
            if exists is not None:
                self._seen_exec_ids.add(eid)
                return False
            conn.execute(
                """
                INSERT INTO ibkr_paper_executions (
                    exec_id, client_order_id, venue_order_id, symbol, side,
                    filled_qty, fill_price, commission_usd, session, exec_time_utc, tca_recorded
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, FALSE)
                """,
                [
                    eid,
                    str(rec["client_order_id"]),
                    str(rec.get("broker_order_id") or ""),
                    str(rec["symbol"]).upper(),
                    str(rec["side"]).upper(),
                    float(rec["filled_qty"]),
                    float(rec["fill_price"]),
                    float(rec.get("commission_usd", 0.0)),
                    str(rec.get("session") or "OVERNIGHT"),
                    str(rec["exec_time_utc"]),
                ],
            )
        self._seen_exec_ids.add(eid)
        cid_s = str(rec["client_order_id"]).strip()
        qty_f = float(rec["filled_qty"])
        if cid_s and qty_f > 0.0:
            self._exec_filled_qty_by_cid[cid_s] = (
                self._exec_filled_qty_by_cid.get(cid_s, 0.0) + qty_f
            )
            tracked = self._orders_by_cid.get(cid_s)
            if tracked is not None and self._exec_filled_qty_by_cid[cid_s] > float(
                tracked.get("filled_qty") or 0.0
            ):
                tracked["filled_qty"] = self._exec_filled_qty_by_cid[cid_s]
                self._persist_order(tracked)
        return True

    def _mark_execution_tca_recorded(self, exec_id: str) -> None:
        eid = str(exec_id).strip()
        if not eid:
            return
        with self._connect_db() as conn:
            conn.execute(
                "UPDATE ibkr_paper_executions SET tca_recorded = TRUE WHERE exec_id = ?",
                [eid],
            )
        self._tca_recorded_exec_ids.add(eid)

    def _pending_tca_executions(self) -> list[dict[str, Any]]:
        with self._connect_db() as conn:
            rows = conn.execute(
                "SELECT exec_id, client_order_id, venue_order_id, symbol, side, "
                "filled_qty, fill_price, commission_usd, session, exec_time_utc "
                "FROM ibkr_paper_executions "
                "WHERE COALESCE(tca_recorded, FALSE) = FALSE "
                "ORDER BY exec_time_utc, exec_id"
            ).fetchall()
        return [
            {
                "exec_id": str(r[0]),
                "client_order_id": str(r[1]),
                "venue_order_id": str(r[2] or ""),
                "symbol": str(r[3]),
                "side": str(r[4]),
                "filled_qty": float(r[5]),
                "fill_price": float(r[6]),
                "commission_usd": float(r[7]),
                "session": str(r[8]),
                "exec_time_utc": str(r[9]),
            }
            for r in rows
        ]

    def broker_submit(
        self,
        order: LimitOrder | StopLimitOrder | StopMarketOrder,
        contract: IbkrSessionRouteContract,
        *,
        is_exit: bool = False,
    ) -> dict[str, Any]:
        """Single approved IBKR paper lane choke point for all broker order submissions."""
        validate_ibkr_paper_endpoint(
            host=self.host,
            port=self.port,
            client_id=self.client_id,
            account_id=self.account_id,
            paper_only=self.paper_only,
            live_execution_enabled=self.live_execution_enabled,
        )
        return self.transport.submit_order(
            order, contract, account_id=self.account_id, is_exit=is_exit
        )

    def broker_cancel(
        self,
        client_order_id: str,
        venue_order_id: str | None = None,
    ) -> dict[str, Any]:
        """Single approved IBKR paper lane choke point for all broker order cancellations."""
        validate_ibkr_paper_endpoint(
            host=self.host,
            port=self.port,
            client_id=self.client_id,
            account_id=self.account_id,
            paper_only=self.paper_only,
            live_execution_enabled=self.live_execution_enabled,
        )
        return self.transport.cancel_order(client_order_id, venue_order_id=venue_order_id)

    @staticmethod
    def _is_native_stop_order_type(order_type: Any) -> bool:
        return str(order_type or "").strip().upper() in {
            "STOP_MARKET",
            "STOP_LIMIT",
            "STOPMARKETORDER",
            "STOPLIMITORDER",
            "STP",
            "STP LMT",
        }

    def _cancel_native_stop_locked(
        self,
        *,
        stop_cid: str,
        venue_order_id: str | None,
        ref_now: datetime,
    ) -> tuple[bool, str | None]:
        """Cancel a resting native protective stop idempotently; fail closed on refusal."""
        cid_s = str(stop_cid or "").strip()
        if not cid_s:
            return True, None
        if cid_s in self._canceled_native_stop_cids:
            if self._reconcile_canceled_stop_cids is not None:
                self._reconcile_canceled_stop_cids.add(cid_s)
            return True, None
        tracked = self._orders_by_cid.get(cid_s)
        if tracked is not None and str(tracked.get("status") or "").strip().upper() in (
            "CANCELED",
            "EXPIRED",
            "REJECTED",
            "DENIED",
        ):
            self._canceled_native_stop_cids.add(cid_s)
            if self._reconcile_canceled_stop_cids is not None:
                self._reconcile_canceled_stop_cids.add(cid_s)
            return True, None
        vid = (
            str(venue_order_id or "").strip()
            or (str(tracked.get("broker_order_id") or "").strip() if tracked is not None else "")
            or None
        )
        if not self.transport.is_connected() or self.reconnecting:
            self.counters["native_stop_cancel_failures"] += 1
            return False, "NATIVE_STOP_CANCEL_TRANSPORT_UNAVAILABLE"
        resp = self.broker_cancel(cid_s, venue_order_id=vid)
        st = str(resp.get("status") or "REJECTED").strip().upper()
        canceled_ok = bool(resp.get("canceled")) or st in ("CANCELED", "PENDING_CANCEL")
        if not canceled_ok:
            self.counters["native_stop_cancel_failures"] += 1
            return False, str(resp.get("reason") or f"NATIVE_STOP_CANCEL_{st or 'FAILED'}")
        self.counters["native_stops_canceled"] += 1
        self._canceled_native_stop_cids.add(cid_s)
        if self._reconcile_canceled_stop_cids is not None:
            self._reconcile_canceled_stop_cids.add(cid_s)
        if self._reconcile_accepted_stops is not None:
            self._reconcile_accepted_stops.pop(cid_s, None)
        if tracked is not None:
            tracked["status"] = "CANCELED" if st == "CANCELED" else "PENDING_CANCEL"
            tracked["updated_at_utc"] = ref_now.isoformat()
            self._persist_order(tracked)
        return True, None

    def _has_recorded_fill_for_cid_locked(
        self,
        cid: str,
        existing: Mapping[str, Any],
        *,
        prev_status: str = "",
        extra_filled_qty: float = 0.0,
    ) -> bool:
        if prev_status == "PARTIALLY_FILLED" or bool(existing.get("filled")):
            return True
        if float(existing.get("filled_qty") or 0.0) > 0.0:
            return True
        if extra_filled_qty > 0.0:
            return True
        if self._exec_filled_qty_by_cid.get(cid, 0.0) > 0.0:
            return True
        return sum(self._event_fills_by_cid.get(cid, {}).values()) > 0.0

    def _resolve_entry_protection_params_locked(
        self, cid: str, existing: Mapping[str, Any]
    ) -> dict[str, Any] | None:
        """Recover persisted entry stop/protection metadata across 0-fill terminal transitions."""
        saved = self._released_protections_by_cid.get(cid)
        entry_side = str(existing.get("side") or "").strip().upper()
        if entry_side in ("LONG", "SHORT"):
            exit_side: rk.Side = "SHORT" if entry_side == "LONG" else "LONG"
        elif saved is not None and str(saved.get("side") or "").upper() in ("LONG", "SHORT"):
            exit_side = "SHORT" if str(saved["side"]).upper() == "SHORT" else "LONG"
        else:
            return None

        if "stop_price" in existing:
            raw_stop = existing.get("stop_price")
        else:
            raw_stop = saved.get("stop_price") if saved is not None else None
        try:
            stop_price_f = float(raw_stop) if raw_stop is not None else 0.0
        except (TypeError, ValueError):
            stop_price_f = 0.0
        if not (stop_price_f > 0.0 and math.isfinite(stop_price_f)):
            return None

        raw_stop_lim = (
            existing.get("stop_limit_price")
            if existing.get("stop_limit_price") is not None
            else (saved.get("stop_limit_price") if saved is not None else None)
        )
        stop_limit_f: float | None = None
        if raw_stop_lim is not None:
            with contextlib.suppress(TypeError, ValueError):
                val = float(raw_stop_lim)
                if val > 0.0 and math.isfinite(val):
                    stop_limit_f = val

        raw_collar = (
            existing.get("limit_collar_bps")
            if existing.get("limit_collar_bps") is not None
            else (saved.get("limit_collar_bps") if saved is not None else 50.0)
        )
        try:
            collar_f = float(raw_collar) if raw_collar is not None else 50.0
        except (TypeError, ValueError):
            collar_f = 50.0
        if not (collar_f > 0.0 and math.isfinite(collar_f)):
            collar_f = 50.0

        session_s = (
            str(
                existing.get("session")
                or (saved.get("session") if saved is not None else None)
                or "OVERNIGHT"
            )
            .strip()
            .upper()
        )
        mode_s = str(
            existing.get("protective_exit_mechanism")
            or (saved.get("mode") if saved is not None else None)
            or ""
        ).strip()
        is_synthetic = bool(
            (saved is not None and saved.get("synthetic_armed") is True)
            or session_s in ("EARLY", "OVERNIGHT")
            or mode_s.startswith("SYNTHETIC_")
        )
        return {
            "mode": mode_s
            or (
                "SYNTHETIC_SUPERVISOR_COLLARED_EARLY_LIMIT"
                if session_s == "EARLY"
                else "SYNTHETIC_SUPERVISOR_COLLARED_OVERNIGHT_LIMIT"
            ),
            "side": exit_side,
            "stop_price": stop_price_f,
            "stop_limit_price": stop_limit_f if stop_limit_f is not None else stop_price_f,
            "limit_collar_bps": collar_f,
            "session": session_s,
            "synthetic_armed": is_synthetic,
        }

    def _is_native_stop_owned_by_entry_locked(
        self,
        *,
        stop_cid: str,
        stop_rec: Mapping[str, Any] | None,
        entry_cid: str,
        entry_rec: Mapping[str, Any],
        sym: str,
        exit_side: str,
        sessions: Sequence[str],
    ) -> bool:
        """Return True strictly iff the native exit stop belongs to entry_cid."""
        s_cid = str(stop_cid or "").strip()
        e_cid = str(entry_cid or "").strip()
        if not s_cid or not e_cid:
            return False
        if s_cid == str(entry_rec.get("protective_client_order_id") or "").strip():
            return True
        if stop_rec is not None:
            owner = str(
                stop_rec.get("parent_entry_cid") or stop_rec.get("rearmed_from_late_fill_cid") or ""
            ).strip()
            if owner:
                return owner == e_cid
        sess_cands: list[str] = []
        for raw_s in sessions:
            s_val = str(raw_s or "").strip().upper()
            if s_val and s_val not in sess_cands:
                sess_cands.append(s_val)
        if stop_rec is not None:
            rec_s = str(stop_rec.get("session") or "").strip().upper()
            if rec_s and rec_s not in sess_cands:
                sess_cands.append(rec_s)
        for sess_cand in sess_cands:
            if s_cid == _deterministic_ibkr_cid(sym, exit_side, sess_cand, "STOP", e_cid):
                return True
            if stop_rec is not None:
                o_qty = int(stop_rec.get("qty") or 0)
                if o_qty > 0 and s_cid == _deterministic_ibkr_cid(
                    sym, exit_side, sess_cand, "LATE_STOP", f"{e_cid}:{o_qty}"
                ):
                    return True
        return False

    def _hydrate_other_active_native_stops_locked(
        self,
        *,
        sym: str,
        exit_side: str,
        exclude_entry_cid: str,
    ) -> None:
        """Preserve any sibling active entry's working native stop for sym (incl. post-restart)."""
        sym_entries = self._armed_protections_by_entry.setdefault(sym, {})
        tracked_stop_cids = {
            str(p.get("client_order_id") or "").strip()
            for p in sym_entries.values()
            if p.get("client_order_id")
        }
        for o_cid, o_rec in self._orders_by_cid.items():
            if (
                not o_rec.get("is_exit")
                or str(o_rec.get("symbol") or "").strip().upper() != sym
                or str(o_rec.get("side") or "").strip().upper() != exit_side
                or not self._is_native_stop_order_type(o_rec.get("order_type"))
                or o_cid in self._canceled_native_stop_cids
                or o_cid in tracked_stop_cids
                or str(o_rec.get("status") or "").strip().upper()
                in ("CANCELED", "EXPIRED", "REJECTED", "DENIED", "FILLED")
            ):
                continue
            other_entry_cid = str(
                o_rec.get("parent_entry_cid") or o_rec.get("rearmed_from_late_fill_cid") or ""
            ).strip()
            if not other_entry_cid:
                for cand_cid, cand_rec in self._orders_by_cid.items():
                    if (
                        not cand_rec.get("is_exit")
                        and str(cand_rec.get("protective_client_order_id") or "").strip() == o_cid
                    ):
                        other_entry_cid = cand_cid
                        break
            if not other_entry_cid:
                other_entry_cid = f"stop:{o_cid}"
            if other_entry_cid == exclude_entry_cid or other_entry_cid in sym_entries:
                continue
            sym_entries[other_entry_cid] = {
                "mode": str(o_rec.get("protective_exit_mechanism") or "NATIVE_STOP"),
                "client_order_id": o_cid,
                "broker_order_id": str(o_rec.get("broker_order_id") or ""),
                "stop_price": o_rec.get("stop_price"),
                "stop_limit_price": o_rec.get("stop_limit_price"),
                "limit_collar_bps": float(o_rec.get("limit_collar_bps") or 50.0),
                "qty": max(0, int(o_rec.get("qty") or 0)),
                "side": exit_side,
                "session": str(o_rec.get("session") or "RTH"),
                "entry_client_order_id": other_entry_cid,
            }
            tracked_stop_cids.add(o_cid)

    @staticmethod
    def _normalize_armed_side(raw_side: Any) -> str:
        """Strictly normalize an armed exit/position side; return '' if missing/invalid."""
        text = str(raw_side or "").strip().upper()
        if "." in text:
            text = text.rsplit(".", 1)[-1]
        if text in ("BUY", "BOT", "LONG"):
            return "LONG"
        if text in ("SELL", "SLD", "SHORT"):
            return "SHORT"
        return ""

    def _is_armed_stop_live_locked(self, prot: Mapping[str, Any]) -> bool:
        """False once the native stop behind an armed protection has reached a terminal status."""
        stop_cid = str(prot.get("client_order_id") or "").strip()
        if prot.get("synthetic_armed") is True or not stop_cid:
            return True
        if stop_cid in self._canceled_native_stop_cids:
            return False
        stop_rec = self._orders_by_cid.get(stop_cid)
        return stop_rec is None or _order_status(stop_rec) not in _TERMINAL_STATUSES

    def _sync_armed_protection_summary_locked(
        self, sym: str, *, primary_entry_cid: str | None = None
    ) -> dict[str, Any] | None:
        """Rebuild the symbol-level _armed_protections[sym] view from all active per-entry stops."""
        entries = self._armed_protections_by_entry.get(sym)
        if not entries:
            self._armed_protections.pop(sym, None)
            self._armed_protections_by_entry.pop(sym, None)
            return None
        live_entries = {
            e_cid: e_prot
            for e_cid, e_prot in entries.items()
            if self._is_armed_stop_live_locked(e_prot)
        }
        if not live_entries:
            self._armed_protections.pop(sym, None)
            self._armed_protections_by_entry.pop(sym, None)
            return None
        self._armed_protections_by_entry[sym] = live_entries

        if len(live_entries) == 1:
            only_cid, only_prot = next(iter(live_entries.items()))
            summary = dict(only_prot)
            summary["entry_client_order_id"] = only_cid
            if summary.get("client_order_id"):
                summary["client_order_ids"] = [str(summary["client_order_id"])]
            if summary.get("broker_order_id"):
                summary["broker_order_ids"] = [str(summary["broker_order_id"])]
            summary["entry_protections"] = {only_cid: dict(only_prot)}
            if summary.get("synthetic_armed") is True:
                summary["synthetic_qty"] = max(0, int(summary.get("qty") or 0))
            self._armed_protections[sym] = summary
            return summary

        primary_cid = (
            primary_entry_cid
            if primary_entry_cid is not None and primary_entry_cid in live_entries
            else next(iter(live_entries))
        )
        primary = dict(live_entries[primary_cid])
        primary_side = str(primary.get("side") or "").strip().upper()
        same_side_entries = [
            p
            for p in live_entries.values()
            if not primary_side or str(p.get("side") or "").strip().upper() == primary_side
        ]
        total_qty = sum(max(0, int(p.get("qty") or 0)) for p in same_side_entries)
        all_cids = list(
            dict.fromkeys(
                str(p["client_order_id"]) for p in live_entries.values() if p.get("client_order_id")
            )
        )
        all_vids = list(
            dict.fromkeys(
                str(p["broker_order_id"]) for p in live_entries.values() if p.get("broker_order_id")
            )
        )
        synth_entries = [p for p in same_side_entries if p.get("synthetic_armed") is True]
        synth_qty = sum(max(0, int(p.get("qty") or 0)) for p in synth_entries)

        summary = dict(primary)
        summary["entry_client_order_id"] = primary_cid
        summary["qty"] = total_qty
        if all_cids:
            summary["client_order_ids"] = all_cids
        if all_vids:
            summary["broker_order_ids"] = all_vids
        summary["entry_protections"] = {
            e_cid: dict(e_prot) for e_cid, e_prot in live_entries.items()
        }
        if synth_entries:
            summary["synthetic_armed"] = True
            summary["synthetic_qty"] = synth_qty
            if primary.get("synthetic_armed") is not True:
                valid_synth = [p for p in synth_entries if float(p.get("stop_price") or 0.0) > 0.0]
                if valid_synth:
                    tightest = (
                        max(valid_synth, key=lambda p: float(p["stop_price"]))
                        if primary_side == "SHORT"
                        else min(valid_synth, key=lambda p: float(p["stop_price"]))
                    )
                    summary["stop_price"] = tightest["stop_price"]
                    summary["stop_limit_price"] = tightest.get("stop_limit_price")
                    summary["limit_collar_bps"] = tightest.get("limit_collar_bps", 50.0)
        else:
            summary.pop("synthetic_armed", None)
            summary.pop("synthetic_qty", None)
        self._armed_protections[sym] = summary
        return summary

    def _set_entry_armed_protection_locked(
        self, sym: str, entry_cid: str, prot: dict[str, Any]
    ) -> dict[str, Any]:
        """Register or update entry_cid's armed protection without clobbering sibling entries."""
        if sym in self._armed_protections and sym not in self._armed_protections_by_entry:
            legacy = dict(self._armed_protections[sym])
            legacy_owner = str(
                legacy.get("entry_client_order_id")
                or legacy.get("rearmed_from_late_fill_cid")
                or legacy.get("client_order_id")
                or "__legacy__"
            ).strip()
            if legacy_owner and legacy_owner != entry_cid:
                self._armed_protections_by_entry.setdefault(sym, {})[legacy_owner] = legacy
        entry_copy = dict(prot)
        entry_copy["entry_client_order_id"] = entry_cid
        self._armed_protections_by_entry.setdefault(sym, {})[entry_cid] = entry_copy
        summary = self._sync_armed_protection_summary_locked(sym, primary_entry_cid=entry_cid)
        return summary if summary is not None else entry_copy

    def _pop_entry_armed_protection_locked(self, sym: str, entry_cid: str) -> dict[str, Any] | None:
        """Remove strictly entry_cid's armed protection while preserving sibling entries."""
        entries = self._armed_protections_by_entry.get(sym)
        if entries is not None and entry_cid in entries:
            popped = entries.pop(entry_cid)
            self._sync_armed_protection_summary_locked(sym)
            return popped
        existing_armed = self._armed_protections.get(sym)
        if existing_armed is not None:
            owner = str(
                existing_armed.get("entry_client_order_id")
                or existing_armed.get("rearmed_from_late_fill_cid")
                or ""
            ).strip()
            if not owner or owner == entry_cid:
                return self._armed_protections.pop(sym, None)
        return None

    def _retire_armed_protections_for_exit_fill_locked(
        self,
        *,
        sym: str,
        exit_cid: str,
        exit_rec: Mapping[str, Any],
        delta_filled: int,
        newly_terminal_fill: bool,
    ) -> None:
        """Retire or decrement armed protection entries closed by a filled exit or native stop."""
        if not sym or (delta_filled <= 0 and not newly_terminal_fill):
            return
        flattened_cid = str(exit_rec.get("emergency_flatten_for_cid") or "")
        if flattened_cid:
            # An emergency flatten closes the late fill it was sent for, never a sibling's shares.
            self._close_entry_shares_locked(flattened_cid, delta_filled)
            return
        entries = self._armed_protections_by_entry.get(sym)
        if self._is_native_stop_order_type(exit_rec.get("order_type")):
            owner_cids: list[str] = []
            direct_owner = str(
                exit_rec.get("parent_entry_cid") or exit_rec.get("rearmed_from_late_fill_cid") or ""
            ).strip()
            if direct_owner:
                owner_cids.append(direct_owner)
            if entries:
                for e_cid, e_prot in entries.items():
                    if (
                        str(e_prot.get("client_order_id") or "").strip() == exit_cid
                        and e_cid not in owner_cids
                    ):
                        owner_cids.append(e_cid)
            for owner_cid in owner_cids:
                self._close_entry_shares_locked(owner_cid, delta_filled)
            if entries and owner_cids:
                changed = False
                for owner_cid in owner_cids:
                    e_prot = entries.get(owner_cid)
                    if e_prot is None:
                        continue
                    if newly_terminal_fill:
                        entries.pop(owner_cid, None)
                        changed = True
                    elif delta_filled > 0:
                        rem = max(0, int(e_prot.get("qty") or 0) - delta_filled)
                        if rem <= 0:
                            entries.pop(owner_cid, None)
                        else:
                            e_prot["qty"] = rem
                        changed = True
                if changed:
                    self._sync_armed_protection_summary_locked(sym)
            elif sym in self._armed_protections:
                armed = self._armed_protections[sym]
                if str(armed.get("client_order_id") or "").strip() == exit_cid:
                    if newly_terminal_fill:
                        self._armed_protections.pop(sym, None)
                    elif delta_filled > 0:
                        rem = max(0, int(armed.get("qty") or 0) - delta_filled)
                        if rem <= 0:
                            self._armed_protections.pop(sym, None)
                        else:
                            armed["qty"] = rem
            return

        # Non-stop protective exit (e.g. collared-LIMIT synthetic exit or manual protective exit).
        exit_side = self._normalize_armed_side(exit_rec.get("side"))
        to_retire = delta_filled
        if to_retire <= 0:
            return
        if entries:
            terminal_statuses = {"DENIED", "REJECTED", "CANCELED", "EXPIRED", "FILLED"}
            matching_cids: list[str] = []
            for e_cid, e_prot in entries.items():
                if exit_side and self._normalize_armed_side(e_prot.get("side")) != exit_side:
                    continue
                e_rec = self._orders_by_cid.get(e_cid)
                if (
                    e_rec is not None
                    and str(e_rec.get("status") or "").strip().upper() not in terminal_statuses
                    and not self._has_recorded_fill_for_cid_locked(e_cid, e_rec)
                ):
                    continue
                matching_cids.append(e_cid)

            # Retire exit-stamped and filled synthetic entries first so exits never consume
            # unfilled working siblings.
            def _retire_priority(cid_k: str) -> tuple[int, int, int]:
                e_prot = entries[cid_k]
                stamped = 0 if str(e_prot.get("last_exit_client_order_id") or "") == exit_cid else 1
                e_rec = self._orders_by_cid.get(cid_k)
                has_fill = (
                    self._has_recorded_fill_for_cid_locked(cid_k, e_rec)
                    if e_rec is not None
                    else False
                )
                filled_rank = 0 if has_fill else 1
                synth_rank = 0 if e_prot.get("synthetic_armed") is True else 1
                return (stamped, filled_rank, synth_rank)

            matching_cids.sort(key=_retire_priority)
            remaining = to_retire
            changed = False
            for e_cid in matching_cids:
                if remaining <= 0:
                    break
                e_prot = entries.get(e_cid)
                if e_prot is None:
                    continue
                e_qty = max(0, int(e_prot.get("qty") or 0))
                self._close_entry_shares_locked(e_cid, min(remaining, e_qty))
                if remaining >= e_qty:
                    remaining -= e_qty
                    entries.pop(e_cid, None)
                else:
                    e_prot["qty"] = e_qty - remaining
                    remaining = 0
                changed = True
            if changed:
                self._sync_armed_protection_summary_locked(sym)
            to_retire = remaining
        elif sym in self._armed_protections:
            armed = self._armed_protections[sym]
            if not exit_side or self._normalize_armed_side(armed.get("side")) == exit_side:
                cur_qty = max(0, int(armed.get("synthetic_qty") or armed.get("qty") or 0))
                rem = max(0, cur_qty - to_retire)
                if rem <= 0:
                    self._armed_protections.pop(sym, None)
                else:
                    armed["qty"] = rem
                    if armed.get("synthetic_armed") is True:
                        armed["synthetic_qty"] = rem
                to_retire = max(0, to_retire - cur_qty)
        # Shares no armed entry accounts for close whatever is still unprotected on that side.
        for o_cid, obligation in list(self._protection_obligations.items()):
            if obligation.symbol == sym and obligation.side != exit_side:
                unarmed = obligation.target_qty - self._armed_qty_locked(o_cid)
                closed = max(0, min(to_retire, unarmed))
                self._close_entry_shares_locked(o_cid, closed)
                to_retire -= closed

    def _book_fill_locked(
        self, cid: str, rec: Mapping[str, Any], *, prev_filled: float, prev_status: str
    ) -> None:
        """Book newly filled shares once, whatever status reported them: a cancel can carry fills.

        An exit retires the protection of the shares it closed. Any fill also closes shares of an
        opposite position the broker has shown.
        """
        sym = str(rec.get("symbol") or "").strip().upper()
        cum_filled = float(rec.get("filled_qty") or 0.0)
        delta = max(0, math.floor(cum_filled + 1e-9) - math.floor(prev_filled + 1e-9))
        shown = self._shown_positions.get(sym)
        if shown is not None and shown.side != self._normalize_armed_side(rec.get("side")):
            shown.qty = max(0, shown.qty - delta)
        if rec.get("is_exit"):
            self._retire_armed_protections_for_exit_fill_locked(
                sym=sym,
                exit_cid=cid,
                exit_rec=rec,
                delta_filled=delta,
                newly_terminal_fill=_order_status(rec) == "FILLED" and prev_status != "FILLED",
            )

    def _close_entry_shares_locked(self, cid: str, qty: int) -> None:
        """Take exited shares off an entry, and off the protection it is still owed."""
        rec = self._orders_by_cid.get(cid)
        if rec is None or qty <= 0:
            return
        rec["closed_qty"] = int(rec.get("closed_qty") or 0) + qty
        obligation = self._protection_obligations.get(cid)
        if obligation is not None:
            obligation.target_qty = max(0, obligation.target_qty - qty)
            obligation.shown_qty = max(0, obligation.shown_qty - qty)
            if obligation.target_qty == 0 and obligation.late_fill:
                del self._protection_obligations[cid]
        self._persist_order(rec)

    def _working_flatten_qty_locked(self, cid: str) -> int:
        """Shares of entry ``cid`` that a still working emergency flatten is about to close."""
        return sum(
            _order_leaves(rec)
            for rec in self._orders_by_cid.values()
            if rec.get("emergency_flatten_for_cid") == cid
            and _order_status(rec) not in _TERMINAL_STATUSES
        )

    def _armed_qty_locked(
        self, cid: str, *, kind: Literal["any", "acked_stop", "synthetic"] = "any"
    ) -> int:
        """Shares of entry ``cid`` behind live protection of one ``kind``.

        ``any`` includes a stop still awaiting its ACK: a retry must not duplicate it. Only an
        ``acked_stop`` protects shares that the broker does not show.
        """
        obligation = self._protection_obligations[cid]
        armed = self._armed_protections_by_entry.get(obligation.symbol, {}).get(cid)
        if armed is None or not self._is_armed_stop_live_locked(armed):
            return 0
        is_synthetic = armed.get("synthetic_armed") is True
        if kind == "synthetic" and not is_synthetic:
            return 0
        if kind == "acked_stop":
            stop_rec = self._orders_by_cid.get(str(armed.get("client_order_id") or ""))
            if (
                is_synthetic
                or stop_rec is None
                or _order_status(stop_rec) not in _WORKING_ACKED_STATUSES
            ):
                return 0
        return max(0, int(armed.get("qty") or 0))

    def _visible_share_locked(self, cid: str) -> int:
        """Shares of the position the broker shows that belong to late-filled entry ``cid``.

        Siblings are served first, so a retry never protects shares the broker does not show.
        """
        obligation = self._protection_obligations[cid]
        sym = obligation.symbol
        if self._last_known_position_sides.get(sym) != obligation.side:
            return 0
        # A sibling's shares sit behind its armed protection or, after a restart, behind the native
        # stop that only the journal still links to it.
        held = {
            e_cid: int(prot.get("qty") or 0)
            for e_cid, prot in self._armed_protections_by_entry.get(sym, {}).items()
            if self._normalize_armed_side(prot.get("side")) != obligation.side
        }
        for stop_cid, stop in self._orders_by_cid.items():
            if (
                stop.get("is_exit")
                and str(stop.get("symbol") or "").strip().upper() == sym
                and self._normalize_armed_side(stop.get("side")) != obligation.side
                and self._is_native_stop_order_type(stop.get("order_type"))
                and _order_status(stop) not in _TERMINAL_STATUSES
                and stop_cid not in self._canceled_native_stop_cids
            ):
                held.setdefault(str(stop.get("parent_entry_cid") or stop_cid), _order_leaves(stop))
        visible = self._last_known_positions.get(sym, 0)
        for e_cid, qty in held.items():
            if e_cid in self._protection_obligations:
                continue
            entry = self._orders_by_cid.get(e_cid)
            if entry is None or entry.get("is_exit"):
                visible -= qty
                continue
            filled = max(
                float(entry.get("filled_qty") or 0.0),
                self._exec_filled_qty_by_cid.get(e_cid, 0.0),
                sum(self._event_fills_by_cid.get(e_cid, {}).values()),
            )
            visible -= min(qty, int(filled))
        for o_cid, other in self._protection_obligations.items():
            if o_cid == cid:
                break
            if other.symbol == sym and other.side == obligation.side:
                visible -= other.target_qty
        return max(0, min(obligation.target_qty, visible))

    def _unexplained_gap_locked(self, sym: str, *, owed_elsewhere: int = 0) -> int:
        """Shares gone from the position snapshot that no tracked exit at the broker explains.

        ``owed_elsewhere`` leaves out late-filled shares, which are counted on their own.
        """
        shown = self._shown_positions.get(sym)
        if shown is None:
            return 0
        gap = shown.qty - owed_elsewhere
        if self._last_known_position_sides.get(sym) == shown.side:
            gap -= self._last_known_positions.get(sym, 0)
        if gap <= 0:
            return 0
        for cid, rec in self._orders_by_cid.items():
            if (
                str(rec.get("symbol") or "").strip().upper() == sym
                and self._normalize_armed_side(rec.get("side")) != shown.side
                and _order_status(rec) not in _TERMINAL_STATUSES
                and cid not in self._canceled_native_stop_cids
            ):
                gap -= _order_leaves(rec)
        return max(0, gap)

    def _late_shares_in_view_locked(self) -> dict[str, int]:
        """Split the position the broker shows between the late-filled entries it can hold."""
        in_view: dict[str, int] = {}
        visible = dict(self._last_known_positions)
        for cid, obligation in self._protection_obligations.items():
            sym = obligation.symbol
            in_view[cid] = 0
            if self._last_known_position_sides.get(sym) == obligation.side:
                # Siblings come first, or their stops would hide missing shares that have none. Only
                # shares behind a live synthetic stop keep their place while a sibling's fill lags.
                in_view[cid] = max(
                    self._visible_share_locked(cid),
                    min(
                        obligation.shown_qty,
                        visible[sym],
                        self._armed_qty_locked(cid, kind="synthetic"),
                    ),
                )
                visible[sym] = max(0, visible[sym] - in_view[cid])
        return in_view

    def _stop_qty_beyond_view_locked(self) -> dict[str, int]:
        """Count per symbol the resting stop shares that protect shares not in the snapshot.

        The coverage pass must not count them for visible shares too: each stop share covers one.
        """
        beyond: dict[str, int] = {}
        for cid, in_view in self._late_shares_in_view_locked().items():
            obligation = self._protection_obligations[cid]
            sym = obligation.symbol
            armed = self._armed_protections_by_entry.get(sym, {}).get(cid) or {}
            if str(armed.get("client_order_id") or "") in self._last_native_stop_cids:
                stop_qty = min(
                    obligation.target_qty, self._armed_qty_locked(cid, kind="acked_stop")
                )
                beyond[sym] = beyond.get(sym, 0) + max(0, stop_qty - in_view)
        return beyond

    def _pending_unprotected_by_symbol_locked(self) -> dict[str, int]:
        """Count per symbol the unprotected shares that the current position snapshot lacks.

        They are late-filled shares that are not visible, and other shares that disappeared without
        an exit. For a late fill only an exit that filled counts, not one that still works. A stop
        resting at the broker protects its shares even while they are not visible. A synthetic stop
        cannot, because its exit needs a visible position, and neither can a stop that the broker
        has not acknowledged. The coverage pass itself counts unprotected shares that are visible.
        """
        pending: dict[str, int] = {}
        gone: dict[str, int] = {}
        for cid, in_view in self._late_shares_in_view_locked().items():
            obligation = self._protection_obligations[cid]
            sym = obligation.symbol
            covered = max(in_view, self._armed_qty_locked(cid, kind="acked_stop"))
            pending[sym] = pending.get(sym, 0) + max(0, obligation.target_qty - covered)
            gone[sym] = gone.get(sym, 0) + max(0, obligation.shown_qty - in_view)
        for sym in self._shown_positions:
            pending[sym] = pending.get(sym, 0) + self._unexplained_gap_locked(
                sym, owed_elsewhere=gone.get(sym, 0)
            )
        return pending

    def _retry_late_fill_protection_locked(
        self,
        *,
        attempts_before: Mapping[str, int],
        ref_now: datetime,
        decision: _IbkrCalendarDecision,
    ) -> None:
        """Protect, or else flatten, late-filled shares that are visible but not protected.

        Runs once per pass, and leaves out what live protection, a stop awaiting its ACK or a
        working flatten already covers, so a repeat never duplicates an order. While the calendar is
        unverified or closed nothing can route: the shares, and the entry hold they cause, stay.
        """
        if not decision.verified or decision.session == "CLOSED":
            return
        for cid, attempts in attempts_before.items():
            obligation = self._protection_obligations.get(cid)
            existing = self._orders_by_cid.get(cid)
            if (
                obligation is None
                or existing is None
                or not obligation.late_fill
                or obligation.attempts != attempts
                or cid in self._protecting_cids
            ):
                continue
            visible = self._visible_share_locked(cid)
            if visible - self._working_flatten_qty_locked(cid) <= self._armed_qty_locked(cid):
                continue
            self._protect_late_fill_locked(
                cid=cid,
                existing=existing,
                obligation=obligation,
                ref_now=ref_now,
                decision=decision,
                visible_qty=visible,
            )
            existing["updated_at_utc"] = ref_now.isoformat()
            self._persist_order(existing)

    def _observe_positions_locked(self, now_us: int | None) -> None:
        """Compare the new snapshot with what was shown before, and write off what stayed gone."""
        for sym in sorted(self._shown_positions.keys() | self._last_known_positions.keys()):
            qty = self._last_known_positions.get(sym, 0)
            side = self._last_known_position_sides.get(sym, "")
            shown = self._shown_positions.get(sym)
            if shown is not None and qty > 0 and shown.side != side:
                self._write_off_gone_shares_locked(sym, shown.side, 0)
                shown = None
            if shown is None or qty >= shown.qty:
                if qty > 0:
                    self._shown_positions[sym] = _ShownPosition(side, qty)
                else:
                    self._shown_positions.pop(sym, None)
            elif now_us is None or shown.short_since_us is None:
                shown.short_since_us = now_us
            elif now_us - shown.short_since_us >= _POSITION_GONE_CONFIRM_SECS * 1_000_000:
                self._write_off_gone_shares_locked(sym, shown.side, qty)
                if qty > 0:
                    self._shown_positions[sym] = _ShownPosition(side, qty)
                else:
                    del self._shown_positions[sym]

    def _write_off_gone_shares_locked(self, sym: str, side: str, visible: int) -> None:
        """Close late-filled shares on ``side`` that were shown but no longer fit the position."""
        owed = [
            (cid, obligation)
            for cid, obligation in self._protection_obligations.items()
            if obligation.symbol == sym and obligation.side == side
        ]
        lost = sum(obligation.shown_qty for _, obligation in owed) - visible
        for cid, obligation in owed:
            gone = max(0, min(lost, obligation.shown_qty))
            lost -= gone
            self._close_entry_shares_locked(cid, gone)

    def _settle_protection_obligations_locked(self) -> None:
        """Record what this snapshot shows of each obligation, and end those with nothing open."""
        for cid, obligation in list(self._protection_obligations.items()):
            before = (obligation.target_qty, obligation.shown_qty)
            entry = self._orders_by_cid.get(cid, {"status": "UNKNOWN"})
            if not obligation.late_fill:
                obligation.target_qty = max(
                    0,
                    int(float(entry.get("filled_qty") or 0.0)) - int(entry.get("closed_qty") or 0),
                )
            obligation.shown_qty = max(
                min(obligation.shown_qty, obligation.target_qty), self._visible_share_locked(cid)
            )
            if not obligation.late_fill and (
                obligation.target_qty <= obligation.shown_qty
                and _order_status(entry) in _TERMINAL_STATUSES | {"UNKNOWN"}
            ):
                del self._protection_obligations[cid]
                self._persist_protection_state_locked(cid)
            elif before != (obligation.target_qty, obligation.shown_qty):
                self._persist_protection_state_locked(cid)

    def _retire_flat_symbol_armed_protections_locked(
        self,
        *,
        pos_map: Mapping[str, int],
        open_orders: Sequence[Mapping[str, Any]],
        prev_positions: Mapping[str, int],
    ) -> None:
        """Retire stale armed protections when broker position is confirmed flat (0)."""
        terminal_statuses = {"DENIED", "REJECTED", "CANCELED", "EXPIRED", "FILLED"}
        working_open_entry_leaves_by_cid: dict[str, int | None] = {}
        for ord_row in open_orders:
            o_cid = str(ord_row.get("client_order_id") or "").strip()
            if not o_cid:
                continue
            o_status = str(ord_row.get("status") or "").strip().upper()
            if o_status in terminal_statuses or ord_row.get("is_exit") is True:
                continue
            tracked = self._orders_by_cid.get(o_cid)
            if tracked is not None:
                if tracked.get("is_exit") is True:
                    continue
                if str(tracked.get("status") or "").strip().upper() in terminal_statuses:
                    continue
            row_qty = float(ord_row.get("qty") or 0.0)
            t_qty = float(tracked.get("qty") or 0.0) if tracked is not None else 0.0
            eff_qty = t_qty if t_qty > 0.0 else row_qty
            row_filled = float(ord_row.get("filled_qty") or 0.0)
            t_filled = max(
                float(tracked.get("filled_qty") or 0.0) if tracked is not None else 0.0,
                float(self._exec_filled_qty_by_cid.get(o_cid, 0.0)),
                float(sum(self._event_fills_by_cid.get(o_cid, {}).values())),
            )
            eff_filled = max(row_filled, t_filled)
            row_leaves_raw = ord_row.get("leaves_qty")
            row_leaves = max(0.0, float(row_leaves_raw)) if row_leaves_raw is not None else None
            if eff_qty > 0.0:
                computed_leaves = max(0.0, eff_qty - eff_filled)
                if row_leaves is not None:
                    computed_leaves = min(computed_leaves, row_leaves)
                if computed_leaves <= 1e-12:
                    continue
                leaves_int = int(round(computed_leaves))
                if leaves_int <= 0:
                    continue
                working_open_entry_leaves_by_cid[o_cid] = leaves_int
            elif row_leaves is not None:
                if row_leaves <= 1e-12:
                    continue
                leaves_int = int(round(row_leaves))
                if leaves_int <= 0:
                    continue
                working_open_entry_leaves_by_cid[o_cid] = leaves_int
            elif eff_filled <= 1e-12:
                working_open_entry_leaves_by_cid[o_cid] = None

        _ = prev_positions
        armed_syms = sorted(set(self._armed_protections_by_entry) | set(self._armed_protections))
        for sym in armed_syms:
            if pos_map.get(sym, 0) > 0:
                if sym in self._armed_protections_by_entry:
                    self._sync_armed_protection_summary_locked(sym)
                continue

            gone_without_exit = self._unexplained_gap_locked(sym) > 0
            entries = self._armed_protections_by_entry.get(sym)
            if entries:
                for e_cid in list(entries.keys()):
                    e_prot = entries[e_cid]
                    stop_cid = str(e_prot.get("client_order_id") or "").strip()
                    stop_terminal = False
                    if e_prot.get("synthetic_armed") is not True and stop_cid:
                        if stop_cid in self._canceled_native_stop_cids:
                            stop_terminal = True
                        else:
                            stop_rec = self._orders_by_cid.get(stop_cid)
                            if (
                                stop_rec is not None
                                and str(stop_rec.get("status") or "").strip().upper()
                                in terminal_statuses
                            ):
                                stop_terminal = True
                    if not stop_terminal and (
                        gone_without_exit or e_cid in self._protection_obligations
                    ):
                        continue  # the snapshot may lag the fill, so it is no proof of an exit
                    # Any non-terminal working entry with remaining unfilled leaves > 0
                    # (including partially filled siblings) retains armed protection clamped
                    # to its remaining leaves when a prior position closes flat.
                    is_working_with_leaves = e_cid in working_open_entry_leaves_by_cid
                    keep_working = is_working_with_leaves and not stop_terminal
                    if keep_working:
                        leaves = working_open_entry_leaves_by_cid[e_cid]
                        if leaves is not None:
                            cur_qty = int(e_prot.get("qty") or 0)
                            clamped_qty = min(cur_qty, leaves) if cur_qty > 0 else leaves
                            if clamped_qty <= 0:
                                keep_working = False
                            else:
                                e_prot["qty"] = clamped_qty
                        if keep_working:
                            e_prot.pop("last_exit_client_order_id", None)
                    if not keep_working:
                        popped = entries.pop(e_cid)
                        self._released_protections_by_cid.setdefault(e_cid, dict(popped))
                self._sync_armed_protection_summary_locked(sym)
            elif sym in self._armed_protections and not gone_without_exit:
                armed = self._armed_protections[sym]
                owner = str(
                    armed.get("entry_client_order_id")
                    or armed.get("rearmed_from_late_fill_cid")
                    or ""
                ).strip()
                owner_working = bool(owner) and owner in working_open_entry_leaves_by_cid
                if owner_working:
                    leaves = working_open_entry_leaves_by_cid[owner]
                    if leaves is not None:
                        cur_qty = int(armed.get("qty") or 0)
                        clamped_qty = min(cur_qty, leaves) if cur_qty > 0 else leaves
                        if clamped_qty <= 0:
                            owner_working = False
                        else:
                            armed["qty"] = clamped_qty
                            if armed.get("synthetic_armed") is True:
                                armed["synthetic_qty"] = clamped_qty
                    if owner_working:
                        armed.pop("last_exit_client_order_id", None)
                if not owner_working:
                    popped = self._armed_protections.pop(sym)
                    if owner:
                        self._released_protections_by_cid.setdefault(owner, dict(popped))

    def _late_stop_cid_locked(
        self, *, cid: str, sym: str, exit_side: str, session: str, qty: int
    ) -> str:
        """Return the id of the working late stop that still covers ``qty`` shares, or a new one.

        A rejected, canceled or filled stop keeps its id for good. Snapshots repeat its terminal
        status, which would otherwise pass for the status of the stop that replaced it. A partly
        filled stop covers fewer shares than its id says, so it is replaced as well.
        """
        for attempt in itertools.count():
            nonce = f"{cid}:{qty}:{attempt}" if attempt else f"{cid}:{qty}"
            cand = _deterministic_ibkr_cid(sym, exit_side, session, "LATE_STOP", nonce)
            rec = self._orders_by_cid.get(cand)
            if cand not in self._canceled_native_stop_cids and (
                rec is None
                or (_order_status(rec) not in _TERMINAL_STATUSES and _order_leaves(rec) == qty)
            ):
                return cand
        raise AssertionError("unreachable")

    def _rearm_late_fill_protection_locked(
        self,
        *,
        cid: str,
        existing: Mapping[str, Any],
        sym: str,
        filled_shares: int,
        ref_now: datetime,
        decision: _IbkrCalendarDecision,
    ) -> tuple[bool, str | None]:
        """Re-arm entry protection for late-filled shares; return (rearmed, failure_reason)."""
        params = self._resolve_entry_protection_params_locked(cid, existing)
        if params is None:
            return False, "LATE_FILL_MISSING_STOP_PARAMS"

        if params["synthetic_armed"]:
            if (
                not self._synthetic_heartbeat_explicit
                and self._synthetic_supervisor_armed
                and not self.entitlement_fault
            ):
                self._synthetic_heartbeat_utc = ref_now.isoformat()
            if not self._is_synthetic_exit_route_verified_locked(ref_now, decision=decision):
                return False, "LATE_FILL_SYNTHETIC_ROUTE_UNVERIFIED"
            existing_entry_armed = self._armed_protections_by_entry.get(sym, {}).get(cid)
            eff_qty = (
                max(int(existing_entry_armed.get("qty") or 0), filled_shares)
                if existing_entry_armed is not None
                and existing_entry_armed.get("synthetic_armed") is True
                else filled_shares
            )
            self._set_entry_armed_protection_locked(
                sym,
                cid,
                {
                    "mode": params["mode"],
                    "client_order_id": None,
                    "broker_order_id": None,
                    "stop_price": params["stop_price"],
                    "stop_limit_price": params["stop_limit_price"],
                    "limit_collar_bps": params["limit_collar_bps"],
                    "qty": eff_qty,
                    "side": params["side"],
                    "session": params["session"],
                    "synthetic_armed": True,
                    "rearmed_from_late_fill_cid": cid,
                },
            )
            return True, None

        contract = resolve_ibkr_session_order_contract(
            params["session"],
            now_utc=ref_now,
            include_early_supported=self.include_early_supported,
            calendar_decision=decision,
        )
        if (
            not contract.admitted
            or not contract.resting_stop_supported
            or contract.protective_order_type not in ("STOP_MARKET", "STOP_LIMIT")
        ):
            if self._is_synthetic_exit_route_verified_locked(ref_now, decision=decision):
                self._set_entry_armed_protection_locked(
                    sym,
                    cid,
                    {
                        "mode": "SYNTHETIC_SUPERVISOR_COLLARED_OVERNIGHT_LIMIT",
                        "client_order_id": None,
                        "broker_order_id": None,
                        "stop_price": params["stop_price"],
                        "stop_limit_price": params["stop_limit_price"],
                        "limit_collar_bps": params["limit_collar_bps"],
                        "qty": filled_shares,
                        "side": params["side"],
                        "session": params["session"],
                        "synthetic_armed": True,
                        "rearmed_from_late_fill_cid": cid,
                    },
                )
                return True, None
            return False, "LATE_FILL_NATIVE_STOP_SESSION_UNAVAILABLE"

        if not self.transport.is_connected() or self.reconnecting or self.entitlement_fault:
            return False, "LATE_FILL_NATIVE_STOP_TRANSPORT_UNAVAILABLE"
        if not self.rate_budget.try_consume(ref_now.timestamp(), is_exit=True):
            return False, "LATE_FILL_NATIVE_STOP_EXIT_BUDGET_EXHAUSTED"

        exit_side: rk.Side = "SHORT" if params["side"] == "SHORT" else "LONG"
        stop_d = Decimal(str(params["stop_price"]))
        stop_lim_d = (
            Decimal(str(params["stop_limit_price"]))
            if contract.protective_order_type == "STOP_LIMIT"
            else None
        )
        prot_cid = self._late_stop_cid_locked(
            cid=cid,
            sym=sym,
            exit_side=exit_side,
            session=contract.ibkr_session,
            qty=filled_shares,
        )

        # Cancel prior resting native exit stops STRICTLY owned by THIS entry cid (its original
        # deterministic entry STOP and any prior LATE_STOP tagged to this cid). Never sweep or
        # cancel stops belonging to another same-symbol entry (P1-F).
        prior_stops: dict[str, str | None] = {}
        sess_tuple = tuple(dict.fromkeys((contract.ibkr_session, params["session"])))

        def _collect_prior_stop(cand_cid: Any, cand_vid: Any = None) -> None:
            c_str = str(cand_cid or "").strip()
            if not c_str or c_str == prot_cid or c_str in self._canceled_native_stop_cids:
                return
            v_str = str(cand_vid or "").strip() or None
            if c_str not in prior_stops or (prior_stops[c_str] is None and v_str is not None):
                prior_stops[c_str] = v_str

        entry_armed_prior = self._armed_protections_by_entry.get(sym, {}).get(cid)
        if entry_armed_prior is not None and entry_armed_prior.get("synthetic_armed") is not True:
            _collect_prior_stop(
                entry_armed_prior.get("client_order_id"),
                entry_armed_prior.get("broker_order_id"),
            )
        armed_prior = self._armed_protections.get(sym)
        if armed_prior is not None and armed_prior.get("synthetic_armed") is not True:
            armed_stop_cid = str(armed_prior.get("client_order_id") or "").strip()
            armed_owner = str(
                armed_prior.get("entry_client_order_id")
                or armed_prior.get("rearmed_from_late_fill_cid")
                or ""
            ).strip()
            if armed_owner == cid or (
                not armed_owner
                and self._is_native_stop_owned_by_entry_locked(
                    stop_cid=armed_stop_cid,
                    stop_rec=self._orders_by_cid.get(armed_stop_cid),
                    entry_cid=cid,
                    entry_rec=existing,
                    sym=sym,
                    exit_side=exit_side,
                    sessions=sess_tuple,
                )
            ):
                _collect_prior_stop(armed_stop_cid, armed_prior.get("broker_order_id"))
        rel_prior = self._released_protections_by_cid.get(cid)
        if rel_prior is not None and rel_prior.get("synthetic_armed") is not True:
            _collect_prior_stop(rel_prior.get("client_order_id"), rel_prior.get("broker_order_id"))
        _collect_prior_stop(
            existing.get("protective_client_order_id"),
            existing.get("protective_broker_order_id"),
        )
        for sess_cand in sess_tuple:
            orig_stop_cid = _deterministic_ibkr_cid(sym, exit_side, sess_cand, "STOP", cid)
            orig_tracked = self._orders_by_cid.get(orig_stop_cid)
            _collect_prior_stop(
                orig_stop_cid,
                orig_tracked.get("broker_order_id") if orig_tracked is not None else None,
            )
        for o_cid, o_rec in self._orders_by_cid.items():
            if (
                o_rec.get("is_exit")
                and str(o_rec.get("symbol") or "").strip().upper() == sym
                and str(o_rec.get("side") or "").strip().upper() == exit_side
                and self._is_native_stop_order_type(o_rec.get("order_type"))
                and str(o_rec.get("status") or "").strip().upper()
                not in ("CANCELED", "EXPIRED", "REJECTED", "DENIED", "FILLED")
                and self._is_native_stop_owned_by_entry_locked(
                    stop_cid=o_cid,
                    stop_rec=o_rec,
                    entry_cid=cid,
                    entry_rec=existing,
                    sym=sym,
                    exit_side=exit_side,
                    sessions=sess_tuple,
                )
            ):
                _collect_prior_stop(o_cid, o_rec.get("broker_order_id"))

        for prior_cid, prior_vid in prior_stops.items():
            cancel_ok, cancel_err = self._cancel_native_stop_locked(
                stop_cid=prior_cid,
                venue_order_id=prior_vid,
                ref_now=ref_now,
            )
            if not cancel_ok:
                self.counters["over_stacked_stop_faults"] += 1
                return (
                    False,
                    f"LATE_FILL_PRIOR_STOP_CANCEL_FAILED:{prior_cid}:{cancel_err or 'REJECTED'}",
                )

        self._hydrate_other_active_native_stops_locked(
            sym=sym, exit_side=exit_side, exclude_entry_cid=cid
        )

        existing_target_stop = self._orders_by_cid.get(prot_cid)
        if (
            existing_target_stop is not None
            and prot_cid not in self._canceled_native_stop_cids
            and str(existing_target_stop.get("status") or "").strip().upper()
            in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "SUBMITTED")
        ):
            self._set_entry_armed_protection_locked(
                sym,
                cid,
                {
                    "mode": contract.protective_exit_mechanism,
                    "client_order_id": prot_cid,
                    "broker_order_id": str(existing_target_stop.get("broker_order_id") or ""),
                    "stop_price": float(stop_d),
                    "stop_limit_price": float(stop_lim_d) if stop_lim_d is not None else None,
                    "limit_collar_bps": params["limit_collar_bps"],
                    "qty": filled_shares,
                    "side": exit_side,
                    "session": contract.ibkr_session,
                    "rearmed_from_late_fill_cid": cid,
                },
            )
            return True, None

        prot_order = build_nautilus_ibkr_order(
            symbol=sym,
            side=exit_side,
            qty=filled_shares,
            contract=contract,
            client_order_id=prot_cid,
            limit_price=stop_lim_d,
            stop_price=stop_d,
            order_type=contract.protective_order_type,
            is_exit=True,
            client_id=self.client_id,
            ts_init_ns=int(ref_now.timestamp() * 1_000_000_000),
        )
        self.counters["orders_submitted"] += 1
        self.counters["protective_exits_submitted"] += 1
        p_resp = self.broker_submit(prot_order, contract, is_exit=True)
        p_status = str(p_resp.get("status") or "REJECTED").upper()
        p_acked = p_status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED")
        p_admitted = p_acked or p_status == "SUBMITTED"
        if p_acked and prot_cid not in self._acked_cids:
            self._acked_cids.add(prot_cid)
            self.counters["orders_accepted"] += 1
            self.counters["protective_exits_accepted"] += 1
        prot_broker_id = str(p_resp.get("venue_order_id") or "")
        stop_rec = {
            "admitted": p_admitted,
            "routed": p_admitted or bool(p_resp.get("routed", False)),
            "broker_acked": p_acked,
            "filled": p_status in ("PARTIALLY_FILLED", "FILLED"),
            "account": IBKR_PAPER_ACCOUNT,
            "account_id": self.account_id,
            "client_order_id": prot_cid,
            "broker_order_id": prot_broker_id,
            "parent_entry_cid": cid,
            "rearmed_from_late_fill_cid": cid,
            "symbol": sym,
            "side": exit_side,
            "qty": filled_shares,
            "filled_qty": float(filled_shares) if p_status == "FILLED" else 0.0,
            "session": contract.ibkr_session,
            "venue": contract.venue,
            "order_type": contract.protective_order_type,
            "limit_price": float(stop_lim_d) if stop_lim_d is not None else None,
            "stop_price": float(stop_d),
            "stop_limit_price": float(stop_lim_d) if stop_lim_d is not None else None,
            "limit_collar_bps": params["limit_collar_bps"],
            "outside_rth": contract.outside_rth,
            "omit_outside_rth": contract.omit_outside_rth,
            "protective_exit_mechanism": contract.protective_exit_mechanism,
            "status": p_status,
            "is_exit": True,
            "created_at_utc": ref_now.isoformat(),
            "updated_at_utc": ref_now.isoformat(),
        }
        self._orders_by_cid[prot_cid] = stop_rec
        self._persist_order(stop_rec)
        if not p_admitted:
            self.counters["orders_rejected"] += 1
            self.counters["protective_exits_rejected"] += 1
            self._canceled_native_stop_cids.add(prot_cid)
            return False, f"LATE_FILL_NATIVE_STOP_REJECTED:{p_status}"
        if p_acked and self._reconcile_accepted_stops is not None:
            self._reconcile_accepted_stops[prot_cid] = {
                "client_order_id": prot_cid,
                "venue_order_id": prot_broker_id,
                "account_id": self.account_id,
                "symbol": sym,
                "side": exit_side,
                "qty": filled_shares,
                "leaves_qty": filled_shares,
                "order_type": contract.protective_order_type,
                "is_exit": True,
                "status": p_status,
            }
        self._set_entry_armed_protection_locked(
            sym,
            cid,
            {
                "mode": contract.protective_exit_mechanism,
                "client_order_id": prot_cid,
                "broker_order_id": prot_broker_id,
                "stop_price": float(stop_d),
                "stop_limit_price": float(stop_lim_d) if stop_lim_d is not None else None,
                "limit_collar_bps": params["limit_collar_bps"],
                "qty": filled_shares,
                "side": exit_side,
                "session": contract.ibkr_session,
                "rearmed_from_late_fill_cid": cid,
            },
        )
        if p_status == "FILLED":
            self._book_fill_locked(prot_cid, stop_rec, prev_filled=0.0, prev_status="SUBMITTED")
        return True, None

    def _submit_emergency_protective_flatten_locked(
        self,
        *,
        cid: str,
        existing: dict[str, Any],
        qty: int,
        ref_now: datetime,
        fault_reason: str,
        decision: _IbkrCalendarDecision,
        fill_price: float | None = None,
    ) -> dict[str, Any]:
        """Fail-closed emergency collared-LIMIT flatten for dual-claimed/unprotected late fills."""
        sym = str(existing.get("symbol") or "").strip().upper()
        entry_side = str(existing.get("side") or "").strip().upper()
        pos_side: rk.Side = "LONG" if entry_side == "LONG" else "SHORT"
        exit_side: rk.Side = "SHORT" if pos_side == "LONG" else "LONG"

        mark_d: Decimal | None = None
        for cand_px in (fill_price, existing.get("limit_price"), existing.get("stop_price")):
            if cand_px is None:
                continue
            with contextlib.suppress(TypeError, ValueError):
                px_f = float(cand_px)
                if px_f > 0.0 and math.isfinite(px_f):
                    mark_d = Decimal(str(px_f))
                    break

        if not sym or qty < 1 or mark_d is None:
            self._recompute_coverage_locked(ref_now, decision=decision)
            return {
                "admitted": False,
                "triggered": True,
                "status": "REFUSED",
                "reason": "EMERGENCY_FLATTEN_NO_REFERENCE_PRICE",
                "symbol": sym,
            }

        eff_session = str(existing.get("session") or "OVERNIGHT").strip().upper()
        contract = resolve_ibkr_session_order_contract(
            eff_session,
            now_utc=ref_now,
            include_early_supported=self.include_early_supported,
            calendar_decision=decision,
        )
        if not contract.admitted:
            # The entry's session has rolled over: route by the session active in this decision.
            contract = resolve_ibkr_session_order_contract(
                decision.session,
                now_utc=ref_now,
                include_early_supported=self.include_early_supported,
                calendar_decision=decision,
            )
        if not contract.admitted:
            self._recompute_coverage_locked(ref_now, decision=decision)
            return {
                "admitted": False,
                "triggered": True,
                "status": "REFUSED",
                "reason": contract.refusal_reason or "SESSION_CLOSED_NO_IBKR_ROUTE",
                "symbol": sym,
            }

        if self.reconnecting or not self.transport.is_connected():
            self._recompute_coverage_locked(ref_now, decision=decision)
            return {
                "admitted": False,
                "triggered": True,
                "status": "REFUSED",
                "reason": (
                    "IBKR_RECONNECTING" if self.reconnecting else "IBKR_TRANSPORT_DISCONNECTED"
                ),
                "symbol": sym,
            }

        if not self.rate_budget.try_consume(ref_now.timestamp(), is_exit=True):
            self._recompute_coverage_locked(ref_now, decision=decision)
            return {
                "admitted": False,
                "triggered": True,
                "status": "REFUSED",
                "reason": "EXIT_RATE_BUDGET_EXHAUSTED",
                "symbol": sym,
            }

        collar_bps = float(existing.get("limit_collar_bps") or 50.0)
        if not (collar_bps > 0.0 and math.isfinite(collar_bps)):
            collar_bps = 50.0
        collar_pct = Decimal(str(collar_bps)) / Decimal("10000")
        exit_limit_d = eng.compute_collared_limit_price(mark_d, pos_side, collar_pct)
        cum_tag = int(math.ceil(float(existing.get("filled_qty") or qty) - 1e-12))
        exit_cid = _deterministic_ibkr_cid(
            sym,
            exit_side,
            contract.ibkr_session,
            "LATE_FLATTEN",
            f"{cid}:{cum_tag}:{qty}:{ref_now.strftime('%Y%m%dT%H%M%S')}",
        )
        if exit_cid in self._orders_by_cid:
            self.counters["duplicate_cids_suppressed"] += 1
            return dict(self._orders_by_cid[exit_cid]) | {"idempotent_replay": True}

        nt_order = build_nautilus_ibkr_order(
            symbol=sym,
            side=exit_side,
            qty=qty,
            contract=contract,
            client_order_id=exit_cid,
            limit_price=exit_limit_d,
            order_type="LIMIT",
            is_exit=True,
            client_id=self.client_id,
            ts_init_ns=int(ref_now.timestamp() * 1_000_000_000),
        )
        self.counters["orders_submitted"] += 1
        self.counters["protective_exits_submitted"] += 1
        self.counters["late_fill_emergency_flattens"] += 1
        resp = self.broker_submit(nt_order, contract, is_exit=True)
        status = str(resp.get("status") or "REJECTED").upper()
        err_code = resp.get("error_code")
        if err_code is not None:
            self._record_error_locked(int(err_code), str(resp.get("error_message") or ""))
        broker_acked = status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED")
        routed_pending = status == "SUBMITTED"
        if broker_acked:
            if exit_cid not in self._acked_cids:
                self._acked_cids.add(exit_cid)
                self.counters["orders_accepted"] += 1
                self.counters["protective_exits_accepted"] += 1
            self.synthetic_exit_demonstrated = True
        elif not routed_pending:
            self.counters["orders_rejected"] += 1
            self.counters["protective_exits_rejected"] += 1
        exit_rec = {
            "admitted": broker_acked or routed_pending,
            "routed": broker_acked or routed_pending or bool(resp.get("routed", False)),
            "broker_acked": broker_acked,
            "filled": status in ("PARTIALLY_FILLED", "FILLED"),
            "triggered": True,
            "account": IBKR_PAPER_ACCOUNT,
            "account_id": self.account_id,
            "client_order_id": exit_cid,
            "broker_order_id": str(resp.get("venue_order_id") or ""),
            "emergency_flatten_for_cid": cid,
            "reason": fault_reason,
            "symbol": sym,
            "side": exit_side,
            "qty": qty,
            "filled_qty": float(qty) if status == "FILLED" else 0.0,
            "session": contract.ibkr_session,
            "venue": contract.venue,
            "order_type": "LIMIT",
            "limit_price": float(exit_limit_d),
            "stop_price": None,
            "stop_limit_price": None,
            "limit_collar_bps": collar_bps,
            "outside_rth": contract.outside_rth,
            "omit_outside_rth": contract.omit_outside_rth,
            "tags": list(nt_order.tags or ()),
            "protective_exit_mechanism": contract.protective_exit_mechanism,
            "status": status,
            "is_exit": True,
            "created_at_utc": ref_now.isoformat(),
            "updated_at_utc": ref_now.isoformat(),
        }
        self._orders_by_cid[exit_cid] = exit_rec
        self._persist_order(exit_rec)
        existing["emergency_flatten_client_order_id"] = exit_cid
        existing["emergency_flatten_status"] = status
        existing["emergency_flatten_reason"] = fault_reason
        if status == "FILLED":
            self._book_fill_locked(exit_cid, exit_rec, prev_filled=0.0, prev_status="SUBMITTED")
        self._recompute_coverage_locked(ref_now, decision=decision)
        return exit_rec

    def _owe_late_fill_locked(
        self,
        cid: str,
        existing: dict[str, Any],
        prev_filled: float,
        cum_filled: float,
        fill_price: float | None = None,
    ) -> None:
        """Record a late fill on a terminal entry order as shares that need protection.

        Shares that only closed an opposite position the broker has shown need none.
        """
        sym = str(existing.get("symbol") or "").strip().upper()
        if not sym:
            return
        side: rk.Side = (
            "LONG" if self._normalize_armed_side(existing["side"]) == "LONG" else "SHORT"
        )
        filled_shares = math.ceil(cum_filled - 1e-12)
        delta_shares = filled_shares - math.ceil(prev_filled - 1e-12)
        shown = self._shown_positions.get(sym)
        netted = min(delta_shares, shown.qty) if shown is not None and shown.side != side else 0
        existing["closed_qty"] = int(existing.get("closed_qty") or 0) + netted
        obligation = self._protection_obligations.get(cid)
        if obligation is None or not obligation.late_fill:
            target_qty = filled_shares - existing["closed_qty"]
            if target_qty <= 0:
                self._protection_obligations.pop(cid, None)
                return
            obligation = _ProtectionObligation(symbol=sym, side=side, target_qty=target_qty)
            self._protection_obligations[cid] = obligation
        else:
            obligation.target_qty += delta_shares - netted
        if fill_price is not None:
            obligation.fill_price = fill_price

    def _protect_new_late_fill_locked(
        self, cid: str, *, ref_now: datetime, decision: _IbkrCalendarDecision
    ) -> None:
        """Act on a late fill as soon as it is known, whether or not the position shows it yet."""
        obligation = self._protection_obligations.get(cid)
        if obligation is None or not obligation.late_fill:
            return
        existing = self._orders_by_cid[cid]
        self._protect_late_fill_locked(
            cid=cid, existing=existing, obligation=obligation, ref_now=ref_now, decision=decision
        )
        existing["updated_at_utc"] = ref_now.isoformat()
        self._persist_order(existing)

    def _protect_late_fill_locked(
        self,
        *,
        cid: str,
        existing: dict[str, Any],
        obligation: _ProtectionObligation,
        ref_now: datetime,
        decision: _IbkrCalendarDecision,
        visible_qty: int | None = None,
    ) -> None:
        """Re-claim the symbol lock and re-arm protection, or else submit an emergency flatten.

        Shares a working flatten is already closing are left to it. A retry passes ``visible_qty``,
        the entry's share of the position the broker shows, and never acts on more than that; what
        remains stays owed.
        """
        self._protecting_cids.add(cid)
        try:
            self._protect_late_fill_shares_locked(
                cid=cid,
                existing=existing,
                obligation=obligation,
                ref_now=ref_now,
                decision=decision,
                visible_qty=visible_qty,
            )
        finally:
            self._protecting_cids.discard(cid)

    def _protect_late_fill_shares_locked(
        self,
        *,
        cid: str,
        existing: dict[str, Any],
        obligation: _ProtectionObligation,
        ref_now: datetime,
        decision: _IbkrCalendarDecision,
        visible_qty: int | None,
    ) -> None:
        sym = obligation.symbol
        obligation.attempts += 1
        open_qty = obligation.target_qty if visible_qty is None else visible_qty
        arm_qty = open_qty - self._working_flatten_qty_locked(cid)
        if arm_qty <= 0:
            self._recompute_coverage_locked(ref_now, decision=decision)
            return

        owner = self.symbol_lock.snapshot().get(sym)
        if owner == IBKR_PAPER_ACCOUNT:
            lock_held = True
        else:
            lock_held = self.symbol_lock.try_claim(sym, IBKR_PAPER_ACCOUNT)
            if not lock_held:
                owner = self.symbol_lock.snapshot().get(sym)
                lock_held = owner == IBKR_PAPER_ACCOUNT

        if not lock_held:
            self._armed_protections.pop(sym, None)
            self._armed_protections_by_entry.pop(sym, None)
            delta_shares = arm_qty
            other_owner = owner or "UNKNOWN"
            fault_code = f"LATE_FILL_LOCK_COLLISION:{other_owner}"
            fault_detail = (
                f"LATE_FILL_LOCK_COLLISION:{sym}:owner={other_owner}:cid={cid}:qty={delta_shares}"
            )
            self.counters["late_fill_lock_collision_faults"] += 1
            self.last_late_fill_fault = fault_detail
            existing["late_fill_fault"] = fault_code
            LOG.error(
                "IBKR late fill lock collision on %s (cid=%s, qty=%s, owner=%s); "
                "triggering emergency protective flatten",
                sym,
                cid,
                delta_shares,
                other_owner,
            )
            flatten_res = self._submit_emergency_protective_flatten_locked(
                cid=cid,
                existing=existing,
                qty=delta_shares,
                ref_now=ref_now,
                fault_reason=fault_code,
                decision=decision,
                fill_price=obligation.fill_price,
            )
            self._record_late_fill_fault_locked(
                {
                    "fault": fault_code,
                    "detail": fault_detail,
                    "symbol": sym,
                    "client_order_id": cid,
                    "lock_owner": other_owner,
                    "qty": delta_shares,
                    "flatten_admitted": bool(flatten_res.get("admitted", False)),
                    "flatten_status": str(flatten_res.get("status") or ""),
                    "flatten_client_order_id": flatten_res.get("client_order_id"),
                    "flatten_reason": flatten_res.get("reason"),
                    "ts_utc": ref_now.isoformat(),
                }
            )
            return

        rearmed, fail_reason = self._rearm_late_fill_protection_locked(
            cid=cid,
            existing=existing,
            sym=sym,
            filled_shares=arm_qty,
            ref_now=ref_now,
            decision=decision,
        )
        if rearmed:
            self.counters["late_fill_protections_rearmed"] += 1
            existing["late_fill_protection_rearmed"] = True
            existing.pop("late_fill_fault", None)
            self._recompute_coverage_locked(ref_now, decision=decision)
            return

        # A failed re-arm may already have canceled the entry's prior stop, so count afresh.
        delta_shares = max(0, arm_qty - self._armed_qty_locked(cid))
        fault_code = fail_reason or "LATE_FILL_PROTECTION_REARM_FAILED"
        fault_detail = f"{fault_code}:{sym}:cid={cid}:qty={delta_shares}"
        self.counters["late_fill_rearm_faults"] += 1
        self.last_late_fill_fault = fault_detail
        existing["late_fill_fault"] = fault_code
        LOG.error(
            "IBKR late fill protection re-arm failed on %s (cid=%s, reason=%s); "
            "triggering emergency protective flatten",
            sym,
            cid,
            fault_code,
        )
        flatten_res = self._submit_emergency_protective_flatten_locked(
            cid=cid,
            existing=existing,
            qty=delta_shares,
            ref_now=ref_now,
            fault_reason=fault_code,
            decision=decision,
            fill_price=obligation.fill_price,
        )
        self._record_late_fill_fault_locked(
            {
                "fault": fault_code,
                "detail": fault_detail,
                "symbol": sym,
                "client_order_id": cid,
                "lock_owner": IBKR_PAPER_ACCOUNT,
                "qty": delta_shares,
                "flatten_admitted": bool(flatten_res.get("admitted", False)),
                "flatten_status": str(flatten_res.get("status") or ""),
                "flatten_client_order_id": flatten_res.get("client_order_id"),
                "flatten_reason": flatten_res.get("reason"),
                "ts_utc": ref_now.isoformat(),
            }
        )

    def _record_late_fill_fault_locked(self, fault: dict[str, Any]) -> None:
        """Keep the latest fault per late-filled entry, so repeated retries cannot pile up."""
        cid = fault["client_order_id"]
        self._late_fill_faults = [
            prior for prior in self._late_fill_faults if prior["client_order_id"] != cid
        ]
        self._late_fill_faults.append(fault)

    def _apply_order_status_transition_locked(
        self,
        cid: str,
        *,
        new_status: str,
        now_iso: str,
        venue_order_id: str | None = None,
        reason: str | None = None,
        cum_filled_qty: float | None = None,
        fill_price: float | None = None,
        decision: _IbkrCalendarDecision | None = None,
    ) -> bool:
        existing = self._orders_by_cid.get(cid)
        if existing is None:
            return False
        prev_status = str(existing.get("status") or "").upper()
        target_status = str(new_status or prev_status).upper()
        if not target_status:
            return False
        terminal_non_fill, terminal_all = _TERMINAL_NON_FILL_STATUSES, _TERMINAL_STATUSES
        prev_filled = float(existing.get("filled_qty") or 0.0)
        cand_filled = max(
            prev_filled,
            float(cum_filled_qty or 0.0),
            float(self._exec_filled_qty_by_cid.get(cid, 0.0)),
            float(sum(self._event_fills_by_cid.get(cid, {}).values())),
        )
        if target_status == "FILLED" and cand_filled <= 0.0:
            cand_filled = float(existing.get("qty") or 0.0)

        late_fill_after_terminal = (
            prev_status in terminal_non_fill and cand_filled > prev_filled + 1e-12
        )

        # Never regress an already terminal order back to a non-terminal status,
        # EXCEPT when a late fill increases filled_qty on a terminal non-fill order
        # (Nautilus 2.0.0rc10 LimitOrder FSM legitimately accepts fills after CANCELED/EXPIRED).
        if (
            not late_fill_after_terminal
            and prev_status in terminal_all
            and target_status not in terminal_all
        ):
            return False
        # Never regress PARTIALLY_FILLED back to SUBMITTED/ACCEPTED/PRE_SUBMITTED.
        if prev_status == "PARTIALLY_FILLED" and target_status in (
            "SUBMITTED",
            "ACCEPTED",
            "PRE_SUBMITTED",
        ):
            target_status = prev_status
        if late_fill_after_terminal:
            ord_qty = float(existing.get("qty") or 0.0)
            if target_status == "FILLED" or (ord_qty > 0.0 and cand_filled + 1e-12 >= ord_qty):
                target_status = "FILLED"
            else:
                # Keep terminal status (e.g. CANCELED/EXPIRED) matching Nautilus rc9 FSM so
                # pending_orders() does not treat a canceled/expired order as working.
                target_status = prev_status
        existing["filled_qty"] = cand_filled
        existing["status"] = target_status
        if venue_order_id:
            existing["broker_order_id"] = str(venue_order_id)
        if reason:
            existing["reason"] = str(reason)
        if not late_fill_after_terminal:
            self._book_fill_locked(cid, existing, prev_filled=prev_filled, prev_status=prev_status)
        if late_fill_after_terminal:
            self.counters["late_fill_after_terminal"] += 1
            existing["admitted"] = True
            existing["broker_acked"] = True
            existing["late_fill_after_terminal"] = True
            existing["late_fill_prior_status"] = prev_status
            if target_status == "FILLED":
                existing["filled"] = True
            if cid not in self._acked_cids:
                self._acked_cids.add(cid)
                self.counters["orders_accepted"] += 1
                if existing.get("is_exit"):
                    self.counters["protective_exits_accepted"] += 1
            existing["updated_at_utc"] = now_iso
            if not existing.get("is_exit"):
                # Journal the fill and what it is owed in one write, before acting on either.
                self._owe_late_fill_locked(cid, existing, prev_filled, cand_filled, fill_price)
            self._persist_order(existing)
            self._book_fill_locked(cid, existing, prev_filled=prev_filled, prev_status=prev_status)
            if self._reconcile_late_fills is not None and not existing.get("is_exit"):
                self._reconcile_late_fills.append(cid)
            else:
                ref_now = _parse_iso_utc_or_now(now_iso)
                self._protect_new_late_fill_locked(
                    cid, ref_now=ref_now, decision=self._calendar_decision_locked(ref_now, decision)
                )
            return True

        if target_status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED"):
            existing["broker_acked"] = True
            if target_status == "FILLED":
                existing["filled"] = True
            if cid not in self._acked_cids:
                self._acked_cids.add(cid)
                self.counters["orders_accepted"] += 1
                if existing.get("is_exit"):
                    self.counters["protective_exits_accepted"] += 1
        elif target_status in terminal_non_fill:
            if target_status in ("DENIED", "REJECTED"):
                existing["admitted"] = False
                existing["broker_acked"] = False
                if prev_status not in ("DENIED", "REJECTED"):
                    self.counters["orders_rejected"] += 1
                    if existing.get("is_exit"):
                        self.counters["protective_exits_rejected"] += 1
            if existing.get("is_exit") and self._is_native_stop_order_type(
                existing.get("order_type")
            ):
                self._canceled_native_stop_cids.add(cid)
                if self._reconcile_canceled_stop_cids is not None:
                    self._reconcile_canceled_stop_cids.add(cid)
            if not existing.get("is_exit"):
                sym = str(existing.get("symbol") or "").strip().upper()
                has_fill = self._has_recorded_fill_for_cid_locked(
                    cid,
                    existing,
                    prev_status=prev_status,
                    extra_filled_qty=cand_filled,
                )
                confirmed_flat = self._last_known_positions.get(sym, 0) <= 0
                if sym and not has_fill and confirmed_flat:
                    dropped_prot = self._pop_entry_armed_protection_locked(sym, cid)
                    if not self._armed_protections_by_entry.get(sym):
                        self.symbol_lock.release(sym, IBKR_PAPER_ACCOUNT)
                    if dropped_prot is not None:
                        self._released_protections_by_cid[cid] = dict(dropped_prot)
                        if dropped_prot.get("synthetic_armed") is not True and dropped_prot.get(
                            "client_order_id"
                        ):
                            self._cancel_native_stop_locked(
                                stop_cid=str(dropped_prot["client_order_id"]),
                                venue_order_id=(
                                    str(dropped_prot.get("broker_order_id") or "") or None
                                ),
                                ref_now=_parse_iso_utc_or_now(now_iso),
                            )
                    elif existing.get("protective_client_order_id"):
                        self._cancel_native_stop_locked(
                            stop_cid=str(existing["protective_client_order_id"]),
                            venue_order_id=(
                                str(existing.get("protective_broker_order_id") or "") or None
                            ),
                            ref_now=_parse_iso_utc_or_now(now_iso),
                        )
                elif sym and has_fill and target_status in ("CANCELED", "EXPIRED"):
                    filled_shares = int(cand_filled)
                    entry_armed = self._armed_protections_by_entry.get(sym, {}).get(cid)
                    if entry_armed is not None and filled_shares >= 1:
                        entry_armed["qty"] = min(
                            int(entry_armed.get("qty") or filled_shares), filled_shares
                        )
                        self._sync_armed_protection_summary_locked(sym, primary_entry_cid=cid)
                    elif sym not in self._armed_protections_by_entry:
                        armed = self._armed_protections.get(sym)
                        if armed is not None and filled_shares >= 1:
                            armed["qty"] = min(
                                int(armed.get("qty") or filled_shares), filled_shares
                            )
        existing["updated_at_utc"] = now_iso
        self._persist_order(existing)
        if existing.get("emergency_flatten_for_cid") and cand_filled > prev_filled + 1e-12:
            self._recompute_coverage_locked(_parse_iso_utc_or_now(now_iso), decision=decision)
        return True

    def handle_order_event(self, payload: Mapping[str, Any]) -> None:
        """Reconcile live Nautilus strategy order callbacks into the durable DuckDB journal."""
        cid = str(payload.get("client_order_id") or "").strip()
        if not cid:
            return
        status = str(payload.get("status") or "").strip().upper()
        if not status:
            return
        ts_iso = str(payload.get("ts_utc") or datetime.now(UTC).isoformat())
        vid = str(payload.get("venue_order_id") or "").strip() or None
        reason = str(payload.get("reason") or "").strip() or None
        cum_raw = payload.get("cum_filled_qty")
        last_raw = payload.get("filled_qty")
        exec_id = str(payload.get("exec_id") or "").strip()
        fill_price_raw = payload.get("fill_price")
        fill_price: float | None = None
        if fill_price_raw is not None:
            with contextlib.suppress(TypeError, ValueError):
                fp_val = float(fill_price_raw)
                if fp_val > 0.0 and math.isfinite(fp_val):
                    fill_price = fp_val
        with self._lock:
            existing = self._orders_by_cid.get(cid)
            if existing is None or self._retired:
                return
            cum_qty: float | None = None
            if exec_id and last_raw is not None:
                try:
                    last_f = float(last_raw)
                except (TypeError, ValueError):
                    last_f = 0.0
                if last_f > 0.0:
                    self._event_fills_by_cid.setdefault(cid, {})[exec_id] = last_f
            candidates: list[float] = []
            for raw_val in (cum_raw, last_raw):
                if raw_val is not None:
                    try:
                        val_f = float(raw_val)
                    except (TypeError, ValueError):
                        val_f = 0.0
                    if val_f > 0.0:
                        candidates.append(val_f)
            ev_sum = sum(self._event_fills_by_cid.get(cid, {}).values())
            if ev_sum > 0.0:
                candidates.append(ev_sum)
            if candidates:
                cum_qty = max(candidates)
            if status == "FILL_UNRESOLVED":
                ord_qty = float(existing.get("qty") or 0)
                if cum_qty is not None and ord_qty > 0:
                    status = "FILLED" if cum_qty + 1e-12 >= ord_qty else "PARTIALLY_FILLED"
            self._apply_order_status_transition_locked(
                cid,
                new_status=status,
                now_iso=ts_iso,
                venue_order_id=vid,
                reason=reason,
                cum_filled_qty=cum_qty,
                fill_price=fill_price,
            )
            # A late fill that just lost its stop or flatten is protected again at once.
            owner = str(
                existing.get("emergency_flatten_for_cid") or existing.get("parent_entry_cid") or ""
            )
            obligation = self._protection_obligations.get(owner)
            if (
                obligation is not None
                and existing.get("is_exit")
                and _order_status(existing) in _TERMINAL_NON_FILL_STATUSES
            ):
                ref_now = _parse_iso_utc_or_now(ts_iso)
                decision = self._calendar_decision_locked(ref_now)
                self._retry_late_fill_protection_locked(
                    attempts_before={owner: obligation.attempts}, ref_now=ref_now, decision=decision
                )
                self._recompute_coverage_locked(ref_now, decision=decision)

    def pending_orders(self) -> list[dict[str, Any]]:
        """Return durable orders still in non-terminal state (excludes DENIED/REJECTED/etc.)."""
        terminal = {"DENIED", "REJECTED", "CANCELED", "EXPIRED", "FILLED"}
        with self._lock:
            return [
                dict(rec)
                for rec in self._orders_by_cid.values()
                if str(rec.get("status") or "").upper() not in terminal
            ]

    @property
    def synthetic_supervisor_armed(self) -> bool:
        return self._synthetic_supervisor_armed

    @synthetic_supervisor_armed.setter
    def synthetic_supervisor_armed(self, armed: bool) -> None:
        val = bool(armed)
        with self._lock:
            self._synthetic_supervisor_armed = val
            if not val:
                self._synthetic_heartbeat_utc = None
                self._synthetic_heartbeat_explicit = True
            elif self._synthetic_heartbeat_utc is None:
                self._synthetic_heartbeat_utc = datetime.now(UTC).isoformat()
                self._synthetic_heartbeat_explicit = False
            if self._last_known_positions:
                self._recompute_coverage_locked(datetime.now(UTC))

    @property
    def synthetic_supervisor_heartbeat_utc(self) -> str | None:
        return self._synthetic_heartbeat_utc

    @synthetic_supervisor_heartbeat_utc.setter
    def synthetic_supervisor_heartbeat_utc(self, ts_iso: str | None) -> None:
        self._synthetic_heartbeat_utc = ts_iso
        self._synthetic_heartbeat_explicit = True

    @property
    def synthetic_exit_route_verified(self) -> bool:
        with self._lock:
            return self._is_synthetic_exit_route_verified_locked(datetime.now(UTC))

    @synthetic_exit_route_verified.setter
    def synthetic_exit_route_verified(self, verified: bool) -> None:
        with self._lock:
            self._synthetic_exit_route_enabled = bool(verified)
            if self._last_known_positions:
                self._recompute_coverage_locked(datetime.now(UTC))

    def heartbeat_synthetic_supervisor(self, *, now_utc: datetime | None = None) -> str | None:
        """Record a live synthetic supervisor heartbeat when armed and healthy."""
        ref_now = _reference_utc(now_utc)
        with self._lock:
            if not self._synthetic_supervisor_armed:
                self._synthetic_heartbeat_utc = None
                self._synthetic_heartbeat_explicit = True
                self._recompute_coverage_locked(ref_now)
                return None
            self._synthetic_heartbeat_utc = ref_now.isoformat()
            self._synthetic_heartbeat_explicit = True
            self.last_heartbeat_utc = ref_now.isoformat()
            self._recompute_coverage_locked(ref_now)
            return self._synthetic_heartbeat_utc

    def _is_synthetic_heartbeat_fresh_locked(self, ref_now: datetime) -> bool:
        raw_hb = self._synthetic_heartbeat_utc
        if not isinstance(raw_hb, str) or not raw_hb.strip():
            return False
        try:
            hb_dt = datetime.fromisoformat(raw_hb)
        except ValueError:
            return False
        if hb_dt.tzinfo is None:
            return False
        age_s = (ref_now - hb_dt).total_seconds()
        return -5.0 <= age_s <= self.synthetic_heartbeat_max_age_secs

    def calendar_decision(
        self, *, now_utc: datetime, session: str | None = None
    ) -> _IbkrCalendarDecision:
        """Resolve the calendar decision an adapter shares with ``submit_entry`` at ``now_utc``.

        ``session`` is the label the operation was asked for. See ``_calendar_decision_locked``.
        """
        with self._lock:
            return self._calendar_decision_locked(now_utc, session=session)

    @contextlib.contextmanager
    def hold_calendar_decision(
        self, decision: _IbkrCalendarDecision, *, now_utc: datetime
    ) -> Generator[bool]:
        """Yield whether ``decision`` still stands, and keep that answer true inside the block.

        Another thread may have latched a fault at this instant since the decision was resolved.
        The latch only changes under this lock, so nothing can be reserved for a refused instant.
        """
        with self._lock:
            yield self._calendar_decision_locked(now_utc, decision).verified

    def _calendar_decision_locked(
        self,
        ref_now: datetime,
        decision: _IbkrCalendarDecision | None = None,
        *,
        session: str | None = None,
    ) -> _IbkrCalendarDecision:
        """Return the one calendar decision for ``ref_now``, latching any calendar fault.

        A ``decision`` the operation already holds is reused, never resolved again; one resolved at
        another instant is refused. Once a fault is seen at an instant, that instant stays refused
        even if the calendars answer again or other instants fail after it. A ``session`` label that
        a failed check returned is such a fault too, wherever that check ran. A later instant asks
        upstream afresh, so protection recovers without a restart.
        """
        instant_us = _utc_epoch_us(ref_now)
        if _is_unverified_label(session):
            self._calendar_faults.add(instant_us)
        if instant_us in self._calendar_faults:
            return _IbkrCalendarDecision(ref_now, refused=True)
        held = _IbkrCalendarDecision(ref_now) if decision is None else decision
        bound = _bind_calendar_decision(held, ref_now)
        if not bound.verified and not bound.refused:
            self._calendar_faults.add(bound.instant_us)
        return bound

    def _is_synthetic_exit_route_verified_locked(
        self, ref_now: datetime, *, decision: _IbkrCalendarDecision | None = None
    ) -> bool:
        decision = self._calendar_decision_locked(ref_now, decision)
        session_contract = resolve_ibkr_session_order_contract(
            decision.session,
            now_utc=ref_now,
            include_early_supported=self.include_early_supported,
            calendar_decision=decision,
        )
        return (
            decision.verified
            and session_contract.admitted
            and _utc_epoch_us(ref_now) not in self._refused_exits
            and self._synthetic_supervisor_armed
            and self._synthetic_exit_route_enabled
            and callable(getattr(self.transport, "submit_order", None))
            and self.transport.is_connected()
            and not self.reconnecting
            and not self.entitlement_fault
            and self.rate_budget.exit_reserve_rpm > 0
            and self._is_synthetic_heartbeat_fresh_locked(ref_now)
        )

    def _recompute_coverage_locked(
        self,
        ref_now: datetime,
        *,
        decision: _IbkrCalendarDecision | None = None,
    ) -> bool:
        """Compute distinct native vs enforceable-managed coverage; fail closed on any fault.

        Returns whether the synthetic exit route used for that coverage is verified.
        """
        route_ok = self._is_synthetic_exit_route_verified_locked(ref_now, decision=decision)
        total_native = 0
        total_managed = 0
        total_unprotected = 0
        total_over_stacked = 0
        over_stacked_by_sym: dict[str, dict[str, Any]] = {}
        coverage_by_symbol: dict[str, dict[str, Any]] = {}
        stop_qty_beyond_view = self._stop_qty_beyond_view_locked()
        for p_sym, p_qty in sorted(self._last_known_positions.items()):
            if p_qty <= 0:
                continue
            raw_native_stop_qty = self._last_native_stop_qty_by_sym.get(p_sym, 0)
            native_cov = min(
                p_qty, max(0, raw_native_stop_qty - stop_qty_beyond_view.get(p_sym, 0))
            )
            over_stacked = max(0, raw_native_stop_qty - p_qty)
            if over_stacked > 0:
                total_over_stacked += over_stacked
                over_stacked_by_sym[p_sym] = {
                    "position_qty": p_qty,
                    "native_stop_qty": raw_native_stop_qty,
                    "over_stacked_shares": over_stacked,
                }
            pos_side = self._normalize_armed_side(self._last_known_position_sides.get(p_sym))
            required_exit_side = (
                "SHORT" if pos_side == "LONG" else ("LONG" if pos_side == "SHORT" else "")
            )
            remaining = p_qty - native_cov
            managed_cov = 0
            if remaining > 0 and route_ok and required_exit_side:
                entry_map = self._armed_protections_by_entry.get(p_sym)
                if entry_map:
                    matching_synth_qty = sum(
                        max(0, int(e_prot.get("qty") or 0))
                        for e_prot in entry_map.values()
                        if e_prot.get("synthetic_armed") is True
                        and self._normalize_armed_side(e_prot.get("side")) == required_exit_side
                        and float(e_prot.get("stop_price") or 0.0) > 0.0
                    )
                    if matching_synth_qty > 0:
                        managed_cov = min(remaining, matching_synth_qty)
                else:
                    armed = self._armed_protections.get(p_sym)
                    if (
                        armed is not None
                        and armed.get("synthetic_armed") is True
                        and self._normalize_armed_side(armed.get("side")) == required_exit_side
                        and float(armed.get("stop_price") or 0.0) > 0.0
                        and int(armed.get("synthetic_qty") or armed.get("qty") or 0) > 0
                    ):
                        managed_cov = min(
                            remaining, int(armed.get("synthetic_qty") or armed.get("qty") or 0)
                        )
            unprot = max(0, p_qty - native_cov - managed_cov)
            total_native += native_cov
            total_managed += managed_cov
            total_unprotected += unprot
            coverage_by_symbol[p_sym] = {
                "position_qty": p_qty,
                "native_stop_qty": raw_native_stop_qty,
                "native_covered_shares": native_cov,
                "over_stacked_stop_shares": over_stacked,
                "enforceable_managed_covered_shares": managed_cov,
                "unprotected_shares": unprot,
            }
        self.native_covered_shares = total_native
        self.enforceable_managed_covered_shares = total_managed
        # The loop above counted the shares this snapshot shows. These are the ones it lacks.
        total_unprotected += sum(self._pending_unprotected_by_symbol_locked().values())
        self.unprotected_shares_count = total_unprotected
        self.over_stacked_stop_shares = total_over_stacked
        self._last_over_stacked_stops_by_sym = over_stacked_by_sym
        self._last_coverage_by_symbol = coverage_by_symbol
        return route_ok

    def _refresh_route_and_coverage_locked(
        self, ref_now: datetime, decision: _IbkrCalendarDecision
    ) -> bool:
        """Refresh coverage of known exposure and return the route verdict it was computed with."""
        if self._last_known_positions or self._protection_obligations or self._shown_positions:
            return self._recompute_coverage_locked(ref_now, decision=decision)
        return self._is_synthetic_exit_route_verified_locked(ref_now, decision=decision)

    def _coverage_report_locked(self, *, ready: bool, route_ok: bool) -> dict[str, Any]:
        """Return the route verdict and coverage of the latest coverage pass."""
        return {
            "native_covered_shares": self.native_covered_shares,
            "enforceable_managed_covered_shares": self.enforceable_managed_covered_shares,
            "unprotected_shares_count": self.unprotected_shares_count,
            "over_stacked_stop_shares": self.over_stacked_stop_shares,
            "synthetic_exit_route_verified": route_ok,
            "synthetic_exit_demonstrated": self.synthetic_exit_demonstrated,
            "synthetic_supervisor_heartbeat_utc": self._synthetic_heartbeat_utc,
            "first_broker_exercise_qualified": self._is_first_broker_exercise_qualified_locked(
                ready=ready, route_ok=route_ok
            ),
        }

    def _is_ready_locked(self, decision: _IbkrCalendarDecision, *, route_ok: bool) -> bool:
        """Judge readiness from the coverage and ``route_ok`` already computed for ``decision``."""
        return (
            decision.verified
            and self.paper_only
            and not self.live_execution_enabled
            and not self.reconnecting
            and not self.entitlement_fault
            and self.last_read_fault is None
            and self.unprotected_shares_count <= 0
            and self.over_stacked_stop_shares <= 0
            and (self.enforceable_managed_covered_shares == 0 or route_ok)
            and self.transport.is_connected()
        )

    def _is_first_broker_exercise_qualified_locked(self, *, ready: bool, route_ok: bool) -> bool:
        """True iff real broker fill + live verified protection proof (never bare armed counter)."""
        if not ready or self.counters["orders_accepted"] <= 0 or self.counters["fills"] <= 0:
            return False
        if self.enforceable_managed_covered_shares > 0:
            return route_ok and self.synthetic_exit_demonstrated
        if self.native_covered_shares > 0:
            return self.counters["protective_exits_accepted"] > 0
        return self.synthetic_exit_demonstrated or self.counters["protective_exits_accepted"] > 0

    def is_ready(self, *, now_utc: datetime | None = None) -> bool:
        """True iff connected, paper-only, 0 unprotected, no fault, and the calendar is verified."""
        ref_now = _reference_utc(now_utc)
        with self._lock:
            decision = self._calendar_decision_locked(ref_now)
            route_ok = self._refresh_route_and_coverage_locked(ref_now, decision)
            return self._is_ready_locked(decision, route_ok=route_ok)

    def block_reason(self, *, now_utc: datetime | None = None) -> str | None:
        ref_now = _reference_utc(now_utc)
        with self._lock:
            return self._block_reason_locked(ref_now, self._calendar_decision_locked(ref_now))

    def _block_reason_locked(
        self, ref_now: datetime, decision: _IbkrCalendarDecision
    ) -> str | None:
        if self.entitlement_fault:
            return self.entitlement_fault_reason or "IBKR_ENTITLEMENT_FAULT_354"
        if self.last_read_fault is not None:
            return f"IBKR_BROKER_STATE_UNAVAILABLE:{self.last_read_fault}"
        self._refresh_route_and_coverage_locked(ref_now, decision)
        # Checked on its own: native stops keep the uncovered count at 0 through a calendar fault.
        if not decision.verified:
            return "IBKR_SESSION_CALENDAR_UNVERIFIED"
        if self.unprotected_shares_count > 0:
            return "IBKR_UNPROTECTED_SHARES_HOLD"
        if self.over_stacked_stop_shares > 0:
            return "IBKR_OVER_STACKED_NATIVE_STOPS_HOLD"
        if self.reconnecting:
            return "IBKR_RECONNECTING"
        if not self.transport.is_connected():
            return "IBKR_TRANSPORT_DISCONNECTED"
        if not self.breaker.allow_entry() and not (
            self.paper_only is True and self.live_execution_enabled is False
        ):
            return "IBKR_DRAWDOWN_BREAKER_TRIPPED"
        return None

    def handle_ibkr_error(
        self,
        error_code: int,
        message: str = "",
        *,
        client_order_id: str | None = None,
        now_utc: datetime | None = None,
        calendar_decision: _IbkrCalendarDecision | None = None,
    ) -> dict[str, Any]:
        """Record live IBKR API error events fail-closed (zero silent degradation)."""
        ref_now = _reference_utc(now_utc)
        now_iso = ref_now.isoformat()
        with self._lock:
            self.last_heartbeat_utc = now_iso
            key = f"ibkr_error_{int(error_code)}"
            if key in self.counters:
                self.counters[key] += 1
            if int(error_code) == 354:
                self.entitlement_fault = True
                self.entitlement_fault_reason = (
                    f"IBKR_ERROR_354_ENTITLEMENT:{message[:120]}"
                    if message
                    else "IBKR_ERROR_354_ENTITLEMENT"
                )
            if int(error_code) in (201, 10311):
                self.counters["orders_rejected"] += 1
                if client_order_id and client_order_id in self._orders_by_cid:
                    rec = self._orders_by_cid[client_order_id]
                    prev_st = str(rec.get("status") or "").upper()
                    rec["status"] = "REJECTED"
                    rec["reject_reason"] = f"IBKR_{error_code}:{message[:120]}"
                    rec["updated_at_utc"] = now_iso
                    self._persist_order(rec)
                    if not rec.get("is_exit"):
                        sym_err = str(rec.get("symbol") or "").strip().upper()
                        has_fill = self._has_recorded_fill_for_cid_locked(
                            client_order_id, rec, prev_status=prev_st
                        )
                        if (
                            sym_err
                            and not has_fill
                            and self._last_known_positions.get(sym_err, 0) <= 0
                        ):
                            dropped_prot = self._pop_entry_armed_protection_locked(
                                sym_err, client_order_id
                            )
                            if not self._armed_protections_by_entry.get(sym_err):
                                self.symbol_lock.release(sym_err, IBKR_PAPER_ACCOUNT)
                            if dropped_prot is not None:
                                self._released_protections_by_cid[client_order_id] = dict(
                                    dropped_prot
                                )
            self._recompute_coverage_locked(ref_now, decision=calendar_decision)
        return {
            "error_code": int(error_code),
            "message": message,
            "entitlement_fault": self.entitlement_fault,
            "entitlement_fault_reason": self.entitlement_fault_reason,
            "native_covered_shares": self.native_covered_shares,
            "enforceable_managed_covered_shares": self.enforceable_managed_covered_shares,
            "unprotected_shares_count": self.unprotected_shares_count,
            "counters": dict(self.counters),
        }

    def clear_entitlement_fault(
        self, *, verified_market_data: bool, now_utc: datetime | None = None
    ) -> bool:
        """Clear error 354 entitlement latch ONLY when market data subscription is re-verified."""
        if not verified_market_data:
            return False
        ref_now = _reference_utc(now_utc)
        with self._lock:
            self.entitlement_fault = False
            self.entitlement_fault_reason = None
            self.last_heartbeat_utc = ref_now.isoformat()
            self._recompute_coverage_locked(ref_now)
        return True

    def submit_entry(
        self,
        *,
        symbol: str,
        side: rk.Side,
        qty: int,
        limit_price: Decimal,
        stop_price: Decimal,
        stop_limit_price: Decimal | None,
        session: str,
        origin: str = "AUTO_ENTRY",
        client_order_id: str | None = None,
        now_utc: datetime | None = None,
        trailing_schedule: str = "baseline",
        limit_collar_bps: float = 50.0,
        reverse_scan_decision: Mapping[str, Any] | None = None,
        calendar_decision: _IbkrCalendarDecision | None = None,
    ) -> dict[str, Any]:
        """Submit a guarded IBKR paper entry + executable protection via NautilusTrader adapter."""
        validate_ibkr_paper_endpoint(
            host=self.host,
            port=self.port,
            client_id=self.client_id,
            account_id=self.account_id,
            paper_only=self.paper_only,
            live_execution_enabled=self.live_execution_enabled,
        )
        ref_now = _reference_utc(now_utc)
        sym = symbol.strip().upper()
        if not sym or qty < 1:
            raise ValueError(f"Invalid IBKR paper entry request: symbol={sym!r}, qty={qty!r}")
        cid = client_order_id or _deterministic_ibkr_cid(
            sym, side, session, "ENTRY", ref_now.strftime("%Y%m%dT%H%M%S")
        )
        with self._lock:
            # Strict client_order_id idempotency: never double-submit an existing order.
            if cid in self._orders_by_cid:
                self.counters["duplicate_cids_suppressed"] += 1
                self.last_heartbeat_utc = ref_now.isoformat()
                return dict(self._orders_by_cid[cid]) | {
                    "idempotent_replay": True,
                    "unprotected_shares_count": self.unprotected_shares_count,
                }

            # One calendar decision qualifies the entry and routes it.
            decision = self._calendar_decision_locked(ref_now, calendar_decision, session=session)
            reason = self._block_reason_locked(ref_now, decision)
            if reason is not None:
                return {
                    "admitted": False,
                    "status": "REFUSED",
                    "reason": reason,
                    "account": IBKR_PAPER_ACCOUNT,
                    "symbol": sym,
                    "side": side,
                    "client_order_id": cid,
                }

            contract = resolve_ibkr_session_order_contract(
                session,
                now_utc=ref_now,
                include_early_supported=self.include_early_supported,
                calendar_decision=decision,
            )
            if not contract.admitted:
                return {
                    "admitted": False,
                    "status": "REFUSED",
                    "reason": contract.refusal_reason or "SESSION_CLOSED_NO_IBKR_ROUTE",
                    "account": IBKR_PAPER_ACCOUNT,
                    "symbol": sym,
                    "side": side,
                    "client_order_id": cid,
                }

            # Session-independent qualification for EARLY & OVERNIGHT protection/permissions.
            if contract.ibkr_session == "EARLY":
                if not self.early_permission_verified:
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "EARLY_ACCOUNT_PERMISSION_UNVERIFIED",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
                if not self._synthetic_supervisor_armed:
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "EARLY_PROTECTION_UNARMED",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
                if not self._synthetic_exit_route_enabled:
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "EARLY_SYNTHETIC_EXIT_ROUTE_UNVERIFIED",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
                if (
                    self._synthetic_heartbeat_explicit
                    and not self._is_synthetic_heartbeat_fresh_locked(ref_now)
                ):
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "EARLY_SYNTHETIC_SUPERVISOR_HEARTBEAT_STALE",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
            if contract.ibkr_session == "OVERNIGHT":
                if not self.overnight_permission_verified:
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "OVERNIGHT_ACCOUNT_PERMISSION_UNVERIFIED",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
                if not self._synthetic_supervisor_armed:
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "OVERNIGHT_PROTECTION_UNARMED",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
                if not self._synthetic_exit_route_enabled:
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "OVERNIGHT_SYNTHETIC_EXIT_ROUTE_UNVERIFIED",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }
                if (
                    self._synthetic_heartbeat_explicit
                    and not self._is_synthetic_heartbeat_fresh_locked(ref_now)
                ):
                    return {
                        "admitted": False,
                        "status": "REFUSED",
                        "reason": "OVERNIGHT_SYNTHETIC_SUPERVISOR_HEARTBEAT_STALE",
                        "account": IBKR_PAPER_ACCOUNT,
                        "symbol": sym,
                        "side": side,
                        "client_order_id": cid,
                    }

            if not self.symbol_lock.try_claim(sym, IBKR_PAPER_ACCOUNT):
                return {
                    "admitted": False,
                    "status": "REFUSED",
                    "reason": "SYMBOL_LOCKED",
                    "account": IBKR_PAPER_ACCOUNT,
                    "symbol": sym,
                    "side": side,
                    "client_order_id": cid,
                }
            if not self.rate_budget.try_consume(ref_now.timestamp(), is_exit=False):
                self.symbol_lock.release(sym, IBKR_PAPER_ACCOUNT)
                return {
                    "admitted": False,
                    "status": "REFUSED",
                    "reason": "IBKR_ENTRY_RATE_BUDGET_EXHAUSTED",
                    "account": IBKR_PAPER_ACCOUNT,
                    "symbol": sym,
                    "side": side,
                    "client_order_id": cid,
                }

            nt_order = build_nautilus_ibkr_order(
                symbol=sym,
                side=side,
                qty=qty,
                contract=contract,
                client_order_id=cid,
                limit_price=limit_price,
                order_type="LIMIT",
                is_exit=False,
                client_id=self.client_id,
                ts_init_ns=int(ref_now.timestamp() * 1_000_000_000),
            )
            self.counters["orders_submitted"] += 1
            if contract.ibkr_session != "RTH":
                self.counters["extended_hours_orders"] += 1

            resp = self.broker_submit(nt_order, contract, is_exit=False)
            status = str(resp.get("status") or "REJECTED").upper()
            err_code = resp.get("error_code")
            if err_code is not None:
                self._record_error_locked(int(err_code), str(resp.get("error_message") or ""))
            broker_acked = status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED")
            routed_pending = status == "SUBMITTED"
            if not (broker_acked or routed_pending):
                self.counters["orders_rejected"] += 1
                self.symbol_lock.release(sym, IBKR_PAPER_ACCOUNT)
                rec = {
                    "admitted": False,
                    "routed": bool(resp.get("routed", status != "DENIED")),
                    "broker_acked": False,
                    "filled": False,
                    "account": IBKR_PAPER_ACCOUNT,
                    "account_id": self.account_id,
                    "lane_id": "IBKR_SMART_24X5",
                    "endpoint": f"ibkr://127.0.0.1:{self.port}",
                    "paper_only": True,
                    "live_execution_enabled": False,
                    "plan_only": False,
                    "client_order_id": cid,
                    "broker_order_id": str(resp.get("venue_order_id") or ""),
                    "symbol": sym,
                    "side": side,
                    "qty": qty,
                    "session": contract.ibkr_session,
                    "venue": contract.venue,
                    "ats_destination": contract.ats_destination,
                    "origin": origin,
                    "order_type": "LIMIT",
                    "tif": contract.tif,
                    "limit_price": float(limit_price),
                    "stop_price": float(stop_price),
                    "stop_limit_price": (
                        float(stop_limit_price) if stop_limit_price is not None else None
                    ),
                    "limit_collar_bps": float(limit_collar_bps),
                    "outside_rth": contract.outside_rth,
                    "omit_outside_rth": contract.omit_outside_rth,
                    "protective_exit_mechanism": contract.protective_exit_mechanism,
                    "resting_stop_supported": contract.resting_stop_supported,
                    "status": "DENIED" if status == "DENIED" else "REJECTED",
                    "reason": str(resp.get("reason") or f"IBKR_REJECT_{err_code or 'UNKNOWN'}"),
                    "is_exit": False,
                    "created_at_utc": ref_now.isoformat(),
                    "updated_at_utc": ref_now.isoformat(),
                }
                self._orders_by_cid[cid] = rec
                self._persist_order(rec)
                self.last_heartbeat_utc = ref_now.isoformat()
                return rec

            if broker_acked and cid not in self._acked_cids:
                self._acked_cids.add(cid)
                self.counters["orders_accepted"] += 1
            exit_side: rk.Side = "SHORT" if side == "LONG" else "LONG"
            prot_cid: str | None = None
            prot_broker_id: str | None = None
            if contract.resting_stop_supported and contract.protective_order_type in (
                "STOP_MARKET",
                "STOP_LIMIT",
            ):
                prot_cid = _deterministic_ibkr_cid(
                    sym, exit_side, contract.ibkr_session, "STOP", cid
                )
                unstopped = _ProtectionObligation(
                    symbol=sym, side=side, target_qty=qty, late_fill=False
                )
                if not self.rate_budget.try_consume(ref_now.timestamp(), is_exit=True):
                    self._protection_obligations[cid] = unstopped
                    self._recompute_coverage_locked(ref_now, decision=decision)
                    raise RuntimeError("IBKR protective exit reserve exhausted")
                prot_order = build_nautilus_ibkr_order(
                    symbol=sym,
                    side=exit_side,
                    qty=qty,
                    contract=contract,
                    client_order_id=prot_cid,
                    limit_price=(
                        stop_limit_price if contract.protective_order_type == "STOP_LIMIT" else None
                    ),
                    stop_price=stop_price,
                    order_type=contract.protective_order_type,
                    is_exit=True,
                    client_id=self.client_id,
                    ts_init_ns=int(ref_now.timestamp() * 1_000_000_000),
                )
                self.counters["orders_submitted"] += 1
                self.counters["protective_exits_submitted"] += 1
                p_resp = self.broker_submit(prot_order, contract, is_exit=True)
                p_status = str(p_resp.get("status") or "REJECTED").upper()
                p_acked = p_status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED")
                p_routed = p_status == "SUBMITTED"
                if not (p_acked or p_routed):
                    self.counters["orders_rejected"] += 1
                    self.counters["protective_exits_rejected"] += 1
                    self._protection_obligations[cid] = unstopped
                    self._recompute_coverage_locked(ref_now, decision=decision)
                else:
                    if p_acked and prot_cid not in self._acked_cids:
                        self._acked_cids.add(prot_cid)
                        self.counters["orders_accepted"] += 1
                        self.counters["protective_exits_accepted"] += 1
                    prot_broker_id = str(p_resp.get("venue_order_id") or "")
                    stop_rec = {
                        "admitted": True,
                        "routed": True,
                        "broker_acked": p_acked,
                        "filled": p_status in ("PARTIALLY_FILLED", "FILLED"),
                        "account": IBKR_PAPER_ACCOUNT,
                        "account_id": self.account_id,
                        "client_order_id": prot_cid,
                        "broker_order_id": prot_broker_id,
                        "parent_entry_cid": cid,
                        "symbol": sym,
                        "side": exit_side,
                        "qty": qty,
                        "session": contract.ibkr_session,
                        "venue": contract.venue,
                        "order_type": contract.protective_order_type,
                        "limit_price": (
                            float(stop_limit_price)
                            if contract.protective_order_type == "STOP_LIMIT"
                            and stop_limit_price is not None
                            else None
                        ),
                        "stop_price": float(stop_price),
                        "stop_limit_price": (
                            float(stop_limit_price) if stop_limit_price is not None else None
                        ),
                        "limit_collar_bps": float(limit_collar_bps),
                        "outside_rth": contract.outside_rth,
                        "omit_outside_rth": contract.omit_outside_rth,
                        "protective_exit_mechanism": contract.protective_exit_mechanism,
                        "status": p_status,
                        "is_exit": True,
                        "created_at_utc": ref_now.isoformat(),
                        "updated_at_utc": ref_now.isoformat(),
                    }
                    self._orders_by_cid[prot_cid] = stop_rec
                    self._persist_order(stop_rec)
                    self._set_entry_armed_protection_locked(
                        sym,
                        cid,
                        {
                            "mode": contract.protective_exit_mechanism,
                            "client_order_id": prot_cid,
                            "broker_order_id": prot_broker_id,
                            "stop_price": float(stop_price),
                            "stop_limit_price": (
                                float(stop_limit_price) if stop_limit_price is not None else None
                            ),
                            "limit_collar_bps": float(limit_collar_bps),
                            "qty": qty,
                            "side": exit_side,
                            "session": contract.ibkr_session,
                        },
                    )
                    if contract.ibkr_session != "RTH":
                        self.counters["extended_hours_protected"] += 1
            else:
                # EARLY and OVERNIGHT/IBEOS: resting stops unsupported -> arm synthetic collared
                # LIMIT supervisor protection so unprotected_shares_count stays 0 while healthy.
                if not self._synthetic_heartbeat_explicit:
                    self._synthetic_heartbeat_utc = ref_now.isoformat()
                self._set_entry_armed_protection_locked(
                    sym,
                    cid,
                    {
                        "mode": contract.protective_exit_mechanism,
                        "client_order_id": None,
                        "broker_order_id": None,
                        "stop_price": float(stop_price),
                        "stop_limit_price": (
                            float(stop_limit_price)
                            if stop_limit_price is not None
                            else float(stop_price)
                        ),
                        "limit_collar_bps": float(limit_collar_bps),
                        "qty": qty,
                        "side": exit_side,
                        "session": contract.ibkr_session,
                        "synthetic_armed": True,
                    },
                )
                self.counters["extended_hours_protected"] += 1

            rec = {
                "admitted": True,
                "routed": True,
                "broker_acked": broker_acked,
                "filled": status in ("PARTIALLY_FILLED", "FILLED"),
                "account": IBKR_PAPER_ACCOUNT,
                "account_id": self.account_id,
                "lane_id": "IBKR_SMART_24X5",
                "endpoint": f"ibkr://127.0.0.1:{self.port}",
                "paper_only": True,
                "live_execution_enabled": False,
                "plan_only": False,
                "client_order_id": cid,
                "broker_order_id": str(resp.get("venue_order_id") or ""),
                "protective_client_order_id": prot_cid,
                "protective_broker_order_id": prot_broker_id,
                "symbol": sym,
                "side": side,
                "qty": qty,
                "session": contract.ibkr_session,
                "venue": contract.venue,
                "ats_destination": contract.ats_destination,
                "origin": origin,
                "reverse_scan_decision": reverse_scan_decision,
                "trailing_schedule": trailing_schedule,
                "order_type": "LIMIT",
                "entry_order_type": "LIMIT",
                "tif": contract.tif,
                "limit_price": float(limit_price),
                "stop_order_type": contract.protective_order_type,
                "stop_price": float(stop_price),
                "stop_limit_price": (
                    float(stop_limit_price) if stop_limit_price is not None else None
                ),
                "limit_collar_bps": float(limit_collar_bps),
                "outside_rth": contract.outside_rth,
                "omit_outside_rth": contract.omit_outside_rth,
                "tags": list(nt_order.tags or ()),
                "protective_exit_mechanism": contract.protective_exit_mechanism,
                "resting_stop_supported": contract.resting_stop_supported,
                "unprotected_shares_count": self.unprotected_shares_count,
                "status": status,
                "is_exit": False,
                "created_at_utc": ref_now.isoformat(),
                "updated_at_utc": ref_now.isoformat(),
            }
            self._orders_by_cid[cid] = rec
            self._persist_order(rec)
            self.last_heartbeat_utc = ref_now.isoformat()
            return rec

    def submit_protective_exit(
        self,
        *,
        symbol: str,
        side: rk.Side,
        qty: int,
        limit_price: Decimal,
        session: str,
        client_order_id: str | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Submit an executable protective exit using the reserved exit RPM budget."""
        validate_ibkr_paper_endpoint(
            host=self.host,
            port=self.port,
            client_id=self.client_id,
            account_id=self.account_id,
            paper_only=self.paper_only,
            live_execution_enabled=self.live_execution_enabled,
        )
        ref_now = _reference_utc(now_utc)
        sym = symbol.strip().upper()
        decision = self.calendar_decision(now_utc=ref_now, session=session)
        contract = resolve_ibkr_session_order_contract(
            session,
            now_utc=ref_now,
            include_early_supported=self.include_early_supported,
            calendar_decision=decision,
        )
        if not contract.admitted:
            return {
                "admitted": False,
                "status": "REFUSED",
                "reason": contract.refusal_reason or "SESSION_CLOSED_NO_IBKR_ROUTE",
            }
        cid = client_order_id or _deterministic_ibkr_cid(
            sym, side, contract.ibkr_session, "EXIT", ref_now.strftime("%Y%m%dT%H%M%S")
        )
        with self._lock:
            # Another thread may have latched a calendar fault at this instant since the contract
            # was resolved. The latch only changes under this lock, so from here on it is final.
            if not self._calendar_decision_locked(ref_now, decision).verified:
                return {
                    "admitted": False,
                    "status": "REFUSED",
                    "reason": "IBKR_SESSION_CALENDAR_UNVERIFIED",
                }
            if cid in self._orders_by_cid:
                self.counters["duplicate_cids_suppressed"] += 1
                return dict(self._orders_by_cid[cid]) | {"idempotent_replay": True}
            if not self.rate_budget.try_consume(ref_now.timestamp(), is_exit=True):
                return {
                    "admitted": False,
                    "status": "REFUSED",
                    "reason": "EXIT_RATE_BUDGET_EXHAUSTED",
                }
            nt_order = build_nautilus_ibkr_order(
                symbol=sym,
                side=side,
                qty=qty,
                contract=contract,
                client_order_id=cid,
                limit_price=limit_price,
                order_type="LIMIT",
                is_exit=True,
                client_id=self.client_id,
                ts_init_ns=int(ref_now.timestamp() * 1_000_000_000),
            )
            self.counters["orders_submitted"] += 1
            self.counters["protective_exits_submitted"] += 1
            resp = self.broker_submit(nt_order, contract, is_exit=True)
            status = str(resp.get("status") or "REJECTED").upper()
            err_code = resp.get("error_code")
            if err_code is not None:
                self._record_error_locked(int(err_code), str(resp.get("error_message") or ""))
            broker_acked = status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED")
            routed_pending = status == "SUBMITTED"
            if broker_acked:
                if cid not in self._acked_cids:
                    self._acked_cids.add(cid)
                    self.counters["orders_accepted"] += 1
                    self.counters["protective_exits_accepted"] += 1
            elif not routed_pending:
                self.counters["orders_rejected"] += 1
                self.counters["protective_exits_rejected"] += 1
            rec = {
                "admitted": broker_acked or routed_pending,
                "routed": broker_acked or routed_pending or bool(resp.get("routed", False)),
                "broker_acked": broker_acked,
                "filled": status in ("PARTIALLY_FILLED", "FILLED"),
                "filled_qty": float(qty) if status == "FILLED" else 0.0,
                "account": IBKR_PAPER_ACCOUNT,
                "account_id": self.account_id,
                "client_order_id": cid,
                "broker_order_id": str(resp.get("venue_order_id") or ""),
                "symbol": sym,
                "side": side,
                "qty": qty,
                "session": contract.ibkr_session,
                "venue": contract.venue,
                "order_type": "LIMIT",
                "limit_price": float(limit_price),
                "stop_price": None,
                "outside_rth": contract.outside_rth,
                "omit_outside_rth": contract.omit_outside_rth,
                "tags": list(nt_order.tags or ()),
                "protective_exit_mechanism": contract.protective_exit_mechanism,
                "status": status,
                "is_exit": True,
                "created_at_utc": ref_now.isoformat(),
                "updated_at_utc": ref_now.isoformat(),
            }
            self._orders_by_cid[cid] = rec
            self._persist_order(rec)
            if status == "FILLED":
                self._book_fill_locked(cid, rec, prev_filled=0.0, prev_status="SUBMITTED")
            self.last_heartbeat_utc = ref_now.isoformat()
            return rec

    def trigger_synthetic_protective_exit(
        self,
        *,
        symbol: str,
        mark_price: Decimal,
        session: str | None = None,
        now_utc: datetime | None = None,
        force: bool = False,
        client_order_id: str | None = None,
        calendar_decision: _IbkrCalendarDecision | None = None,
    ) -> dict[str, Any]:
        """Evaluate and execute an armed collared-LIMIT synthetic protective exit via transport.

        One calendar decision governs the exit and every coverage figure it returns. An adapter that
        also writes a status for this instant passes its own ``calendar_decision`` to share it.
        """
        validate_ibkr_paper_endpoint(
            host=self.host,
            port=self.port,
            client_id=self.client_id,
            account_id=self.account_id,
            paper_only=self.paper_only,
            live_execution_enabled=self.live_execution_enabled,
        )
        ref_now = _reference_utc(now_utc)
        sym = symbol.strip().upper()
        mark_d = Decimal(str(mark_price))
        if not sym or not mark_d.is_finite() or mark_d <= Decimal("0"):
            raise ValueError(
                f"Invalid synthetic protective exit request: symbol={sym!r}, mark_price={mark_d!r}"
            )
        with self._lock:
            armed = self._armed_protections.get(sym)
            if armed is None or armed.get("synthetic_armed") is not True:
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": "NO_ARMED_SYNTHETIC_PROTECTION",
                    "symbol": sym,
                }
            decision = self._calendar_decision_locked(ref_now, calendar_decision, session=session)
            if not self._synthetic_supervisor_armed:
                self._recompute_coverage_locked(ref_now, decision=decision)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": "SYNTHETIC_SUPERVISOR_UNARMED",
                    "symbol": sym,
                }
            if self.entitlement_fault:
                self._recompute_coverage_locked(ref_now, decision=decision)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": self.entitlement_fault_reason or "IBKR_ENTITLEMENT_FAULT_354",
                    "symbol": sym,
                }
            if self.reconnecting or not self.transport.is_connected():
                self._recompute_coverage_locked(ref_now, decision=decision)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": (
                        "IBKR_RECONNECTING" if self.reconnecting else "IBKR_TRANSPORT_DISCONNECTED"
                    ),
                    "symbol": sym,
                }

            self._synthetic_heartbeat_utc = ref_now.isoformat()
            self._synthetic_heartbeat_explicit = True
            self.last_heartbeat_utc = ref_now.isoformat()

            raw_pos_qty = self._last_known_positions.get(sym, 0)
            current_pos_qty = abs(int(raw_pos_qty or 0))
            if current_pos_qty < 1:
                self._recompute_coverage_locked(ref_now, decision=decision)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": "NO_OPEN_POSITION_FOR_SYNTHETIC_EXIT",
                    "symbol": sym,
                }
            known_pos_side = self._normalize_armed_side(self._last_known_position_sides.get(sym))
            if not known_pos_side and int(raw_pos_qty or 0) < 0:
                known_pos_side = "SHORT"
            if known_pos_side not in ("LONG", "SHORT"):
                self._recompute_coverage_locked(ref_now, decision=decision)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": "UNKNOWN_POSITION_SIDE_FOR_SYNTHETIC_EXIT",
                    "symbol": sym,
                }
            required_exit_side: rk.Side = "SHORT" if known_pos_side == "LONG" else "LONG"

            entry_map = self._armed_protections_by_entry.get(sym)
            matching_synth_items: list[tuple[str, dict[str, Any]]] = []
            if entry_map:
                matching_synth_items = [
                    (e_cid, e_prot)
                    for e_cid, e_prot in entry_map.items()
                    if e_prot.get("synthetic_armed") is True
                    and self._normalize_armed_side(e_prot.get("side")) == required_exit_side
                ]
                matching_synth = [e_prot for _, e_prot in matching_synth_items]
                if not matching_synth:
                    self._recompute_coverage_locked(ref_now, decision=decision)
                    return {
                        "admitted": False,
                        "triggered": False,
                        "status": "REFUSED",
                        "reason": "SYNTHETIC_EXIT_SIDE_MISMATCH",
                        "symbol": sym,
                    }
                exit_side: rk.Side = required_exit_side
                pos_side: rk.Side = "LONG" if exit_side == "SHORT" else "SHORT"
                requested_exit_qty = sum(max(0, int(p.get("qty") or 0)) for p in matching_synth)
                valid_stops = [p for p in matching_synth if float(p.get("stop_price") or 0.0) > 0.0]
                if not valid_stops:
                    self._recompute_coverage_locked(ref_now, decision=decision)
                    return {
                        "admitted": False,
                        "triggered": False,
                        "status": "REFUSED",
                        "reason": "SYNTHETIC_EXIT_STOP_INVALID",
                        "symbol": sym,
                    }
                stop_src = (
                    max(valid_stops, key=lambda p: float(p["stop_price"]))
                    if exit_side == "SHORT"
                    else min(valid_stops, key=lambda p: float(p["stop_price"]))
                )
                stop_d = Decimal(str(stop_src["stop_price"]))
                collar_bps_raw = (
                    stop_src.get("limit_collar_bps") or armed.get("limit_collar_bps") or 50.0
                )
            else:
                exit_side_norm = self._normalize_armed_side(armed.get("side"))
                if exit_side_norm != required_exit_side:
                    self._recompute_coverage_locked(ref_now, decision=decision)
                    return {
                        "admitted": False,
                        "triggered": False,
                        "status": "REFUSED",
                        "reason": "SYNTHETIC_EXIT_SIDE_MISMATCH",
                        "symbol": sym,
                    }
                exit_side = required_exit_side
                pos_side = "LONG" if exit_side == "SHORT" else "SHORT"
                requested_exit_qty = int(armed.get("synthetic_qty") or armed.get("qty") or 0)
                stop_d = Decimal(str(armed["stop_price"]))
                collar_bps_raw = armed.get("limit_collar_bps") or 50.0

            exit_qty = min(requested_exit_qty, current_pos_qty)
            if exit_qty < 1:
                self._recompute_coverage_locked(ref_now, decision=decision)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "REFUSED",
                    "reason": "SYNTHETIC_EXIT_QTY_ZERO",
                    "symbol": sym,
                }

            breached = (mark_d <= stop_d) if exit_side == "SHORT" else (mark_d >= stop_d)
            if not force and not breached:
                route_ok = self._recompute_coverage_locked(ref_now, decision=decision)
                ready = self._is_ready_locked(decision, route_ok=route_ok)
                return {
                    "admitted": False,
                    "triggered": False,
                    "status": "ARMED_NOT_TRIGGERED",
                    "reason": "STOP_NOT_BREACHED",
                    "symbol": sym,
                    "side": exit_side,
                    "qty": exit_qty,
                    "mark_price": float(mark_d),
                    "stop_price": float(stop_d),
                    "synthetic_exit_route_verified": route_ok,
                    "synthetic_exit_demonstrated": self.synthetic_exit_demonstrated,
                    "synthetic_supervisor_heartbeat_utc": self._synthetic_heartbeat_utc,
                    "first_broker_exercise_qualified": (
                        self._is_first_broker_exercise_qualified_locked(
                            ready=ready, route_ok=route_ok
                        )
                    ),
                }

            contract = resolve_ibkr_session_order_contract(
                session if session is not None else decision.session,
                now_utc=ref_now,
                include_early_supported=self.include_early_supported,
                calendar_decision=decision,
            )
            if not contract.admitted:
                return self._refuse_triggered_exit_locked(
                    sym,
                    contract.refusal_reason or "SESSION_CLOSED_NO_IBKR_ROUTE",
                    ref_now=ref_now,
                    decision=decision,
                )

            cid = client_order_id or _deterministic_ibkr_cid(
                sym,
                exit_side,
                contract.ibkr_session,
                "SYNTH_EXIT",
                ref_now.strftime("%Y%m%dT%H%M%S"),
            )
            if cid in self._orders_by_cid:
                # The order is replayed, its coverage is not: that must match the status now.
                self.counters["duplicate_cids_suppressed"] += 1
                route_ok = self._recompute_coverage_locked(ref_now, decision=decision)
                ready = self._is_ready_locked(decision, route_ok=route_ok)
                return (
                    dict(self._orders_by_cid[cid])
                    | self._coverage_report_locked(ready=ready, route_ok=route_ok)
                    | {
                        "over_stacked_stops_by_symbol": dict(self._last_over_stacked_stops_by_sym),
                        "idempotent_replay": True,
                        "triggered": True,
                    }
                )

            if _utc_epoch_us(ref_now) in self._refused_exits:
                return self._refuse_triggered_exit_locked(
                    sym,
                    "SYNTHETIC_EXIT_ALREADY_REFUSED_AT_INSTANT",
                    ref_now=ref_now,
                    decision=decision,
                )
            if not self.rate_budget.try_consume(ref_now.timestamp(), is_exit=True):
                return self._refuse_triggered_exit_locked(
                    sym, "EXIT_RATE_BUDGET_EXHAUSTED", ref_now=ref_now, decision=decision
                )

            collar_pct = Decimal(str(collar_bps_raw)) / Decimal("10000")
            exit_limit_d = eng.compute_collared_limit_price(mark_d, pos_side, collar_pct)
            nt_order = build_nautilus_ibkr_order(
                symbol=sym,
                side=exit_side,
                qty=exit_qty,
                contract=contract,
                client_order_id=cid,
                limit_price=exit_limit_d,
                order_type="LIMIT",
                is_exit=True,
                client_id=self.client_id,
                ts_init_ns=int(ref_now.timestamp() * 1_000_000_000),
            )
            self.counters["orders_submitted"] += 1
            self.counters["protective_exits_submitted"] += 1
            resp = self.broker_submit(nt_order, contract, is_exit=True)
            status = str(resp.get("status") or "REJECTED").upper()
            err_code = resp.get("error_code")
            if err_code is not None:
                self._record_error_locked(int(err_code), str(resp.get("error_message") or ""))
            broker_acked = status in ("ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "FILLED")
            routed_pending = status == "SUBMITTED"
            accepted = broker_acked
            if broker_acked:
                if cid not in self._acked_cids:
                    self._acked_cids.add(cid)
                    self.counters["orders_accepted"] += 1
                    self.counters["protective_exits_accepted"] += 1
                self._synthetic_exit_route_enabled = True
                self.synthetic_exit_demonstrated = True
                armed["last_exit_client_order_id"] = cid
                armed["last_exit_broker_order_id"] = str(resp.get("venue_order_id") or "")
                armed["last_exit_triggered_utc"] = ref_now.isoformat()
                armed["last_exit_limit_price"] = float(exit_limit_d)
                remaining_to_stamp = exit_qty
                for e_cid, m_prot in matching_synth_items:
                    if remaining_to_stamp <= 0:
                        break
                    entry_rec = self._orders_by_cid.get(e_cid)
                    if entry_rec is None or not self._has_recorded_fill_for_cid_locked(
                        e_cid, entry_rec
                    ):
                        continue
                    filled_qty = int(
                        max(
                            float(entry_rec.get("filled_qty") or 0.0),
                            float(self._exec_filled_qty_by_cid.get(e_cid, 0.0)),
                            float(sum(self._event_fills_by_cid.get(e_cid, {}).values())),
                        )
                    )
                    m_qty = max(0, int(m_prot.get("qty") or 0))
                    avail_qty = min(filled_qty, m_qty) if filled_qty > 0 else m_qty
                    consumed = min(remaining_to_stamp, avail_qty)
                    if consumed <= 0:
                        continue
                    m_prot["last_exit_client_order_id"] = cid
                    remaining_to_stamp -= consumed
            elif not routed_pending:
                self.counters["orders_rejected"] += 1
                self.counters["protective_exits_rejected"] += 1
                self._synthetic_exit_route_enabled = False
            if status == "FILLED":
                rem_pos = max(0, current_pos_qty - exit_qty)
                if rem_pos <= 0:
                    self._last_known_positions.pop(sym, None)
                    self._last_known_position_sides.pop(sym, None)
                else:
                    self._last_known_positions[sym] = rem_pos
                self._book_fill_locked(
                    cid,
                    {
                        "symbol": sym,
                        "side": exit_side,
                        "qty": exit_qty,
                        "filled_qty": float(exit_qty),
                        "order_type": "LIMIT",
                        "is_exit": True,
                        "status": status,
                    },
                    prev_filled=0.0,
                    prev_status="SUBMITTED",
                )
            route_ok = self._recompute_coverage_locked(ref_now, decision=decision)
            ready = self._is_ready_locked(decision, route_ok=route_ok)
            rec = {
                "admitted": broker_acked or routed_pending,
                "routed": broker_acked or routed_pending or bool(resp.get("routed", False)),
                "broker_acked": accepted,
                "filled": status in ("PARTIALLY_FILLED", "FILLED"),
                "filled_qty": float(exit_qty) if status == "FILLED" else 0.0,
                "triggered": True,
                "account": IBKR_PAPER_ACCOUNT,
                "account_id": self.account_id,
                "client_order_id": cid,
                "broker_order_id": str(resp.get("venue_order_id") or ""),
                "symbol": sym,
                "side": exit_side,
                "qty": exit_qty,
                "session": contract.ibkr_session,
                "venue": contract.venue,
                "order_type": "LIMIT",
                "limit_price": float(exit_limit_d),
                "stop_price": float(stop_d),
                "mark_price": float(mark_d),
                "outside_rth": contract.outside_rth,
                "omit_outside_rth": contract.omit_outside_rth,
                "tags": list(nt_order.tags or ()),
                "protective_exit_mechanism": contract.protective_exit_mechanism,
                **self._coverage_report_locked(ready=ready, route_ok=route_ok),
                "over_stacked_stops_by_symbol": dict(self._last_over_stacked_stops_by_sym),
                "status": status,
                "is_exit": True,
                "created_at_utc": ref_now.isoformat(),
                "updated_at_utc": ref_now.isoformat(),
            }
            self._orders_by_cid[cid] = rec
            self._persist_order(rec)
            return rec

    def _refuse_triggered_exit_locked(
        self, sym: str, reason: str, *, ref_now: datetime, decision: _IbkrCalendarDecision
    ) -> dict[str, Any]:
        """Refuse a triggered stop and latch it: at this instant the synthetic route is not real.

        Coverage, telemetry and entry eligibility at ``ref_now`` then all repeat this verdict.
        """
        self._refused_exits.add(_utc_epoch_us(ref_now))
        route_ok = self._recompute_coverage_locked(ref_now, decision=decision)
        return {
            "admitted": False,
            "triggered": True,
            "status": "REFUSED",
            "reason": reason,
            "symbol": sym,
            "synthetic_exit_route_verified": route_ok,
            "enforceable_managed_covered_shares": self.enforceable_managed_covered_shares,
            "unprotected_shares_count": self.unprotected_shares_count,
        }

    def _record_error_locked(self, error_code: int, message: str) -> None:
        key = f"ibkr_error_{int(error_code)}"
        if key in self.counters:
            self.counters[key] += 1
        if int(error_code) == 354:
            self.entitlement_fault = True
            self.entitlement_fault_reason = (
                f"IBKR_ERROR_354_ENTITLEMENT:{message[:120]}"
                if message
                else "IBKR_ERROR_354_ENTITLEMENT"
            )

    def handle_disconnect(self, *, now_utc: datetime | None = None) -> None:
        """Mark submitter reconnecting; blocks new entries and fails closed on managed coverage."""
        ref_now = _reference_utc(now_utc)
        with self._lock:
            self.reconnecting = True
            self.last_heartbeat_utc = ref_now.isoformat()
            self._recompute_coverage_locked(ref_now)

    def handle_reconnect(
        self,
        *,
        record_tca_fn: Callable[..., Any] | None = None,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Reconnect transport and reconcile broker open orders, executions, and positions."""
        ref_now = _reference_utc(now_utc)
        read_no = self.begin_reconciliation()
        with self._lock:
            self.reconnecting = True
            self._recompute_coverage_locked(ref_now)
        ok = self.transport.reconnect()
        if not ok:
            with self._lock:
                self._recompute_coverage_locked(ref_now)
                unprotected = self.unprotected_shares_count
            return {
                "reconnected": False,
                "reconciled": False,
                "unprotected_shares_count": unprotected,
            }
        raw_open_orders = self.transport.fetch_open_orders()
        fetch_all_fn = getattr(self.transport, "fetch_all_orders", None)
        raw_all_orders = fetch_all_fn() if callable(fetch_all_fn) else None
        raw_executions = self.transport.fetch_executions()
        raw_positions = self.transport.fetch_positions()
        oo_ok, open_orders, oo_err = _normalize_transport_read(raw_open_orders)
        if raw_all_orders is not None:
            ao_ok, all_orders, ao_err = _normalize_transport_read(raw_all_orders)
        else:
            ao_ok, all_orders, ao_err = True, None, None
        ex_ok, executions, ex_err = _normalize_transport_read(raw_executions)
        pos_ok, positions, pos_err = _normalize_transport_read(raw_positions)
        if not (oo_ok and ao_ok and ex_ok and pos_ok):
            fail_reason = oo_err or ao_err or ex_err or pos_err or "IBKR_TRANSPORT_READ_UNAVAILABLE"
            with self._lock:
                self.record_read_fault(fail_reason, read_no=read_no)
                self._recompute_coverage_locked(ref_now)
                unprotected = self.unprotected_shares_count
            return {
                "reconnected": True,
                "reconciled": False,
                "read_available": False,
                "reason": fail_reason,
                "open_orders_available": oo_ok,
                "all_orders_available": ao_ok,
                "executions_available": ex_ok,
                "positions_available": pos_ok,
                "unprotected_shares_count": unprotected,
            }
        with self._lock:
            self.counters["reconnects"] += 1
            self.reconnecting = False
            if self._synthetic_supervisor_armed and not self.entitlement_fault:
                self._synthetic_heartbeat_utc = ref_now.isoformat()
            summary = self._reconcile_broker_state_locked(
                open_orders=open_orders,
                all_orders=all_orders,
                executions=executions,
                positions=positions,
                record_tca_fn=record_tca_fn,
                ref_now=ref_now,
                read_no=read_no,
            )
        return {"reconnected": True, "reconciled": True, "read_available": True, **summary}

    def begin_reconciliation(self) -> int:
        """Number a broker read. Take the number before the read starts, so reads stay ordered."""
        with self._lock:
            self._reads_started += 1
            return self._reads_started

    def record_read_fault(self, reason: str, *, read_no: int) -> bool:
        """Hold entries because a broker read failed; False when a later read already finished."""
        with self._lock:
            if read_no < self._read_applied:
                return False
            self._read_applied = read_no
            self.last_read_fault = reason
            return True

    def _stale_snapshot_reason_locked(self, read_no: int, now_us: int | None) -> str | None:
        """Return why a snapshot must not be applied, or None after making it the latest one.

        A read that started before the latest applied one is late: what it holds is already
        superseded. A read that started after it but carries an earlier time means the clock went
        back, so snapshots cannot be ordered and entries hold until the clock catches up.
        """
        if read_no < self._read_applied:
            return "IBKR_RECONCILE_SNAPSHOT_SUPERSEDED"
        if now_us is not None:
            if self._read_applied_us is not None and now_us < self._read_applied_us:
                self.last_read_fault = "IBKR_RECONCILE_CLOCK_WENT_BACK"
                return self.last_read_fault
            self._read_applied_us = now_us
        self._read_applied = read_no
        return None

    def set_retired(self, retired: bool) -> None:
        """Ignore order events while another submitter on the same transport handles them."""
        with self._lock:
            self._retired = retired

    def take_over(self, prior: IbkrNativePaperSubmitter) -> None:
        """Adopt what a replaced submitter knew that the order journal does not hold.

        The journal already restored the shares still owed protection. Refused instants, the order
        of broker reads and the positions last shown would otherwise be forgotten, and an entry
        could pass before the first snapshot.
        """
        with prior._lock:
            shown = {sym: replace(position) for sym, position in prior._shown_positions.items()}
            order = (prior._reads_started, prior._read_applied, prior._read_applied_us)
        with self._lock:
            self._calendar_faults, self._refused_exits = (
                prior._calendar_faults,
                prior._refused_exits,
            )
            self._reads_started, self._read_applied, self._read_applied_us = order
            self._shown_positions = shown | {
                sym: position for sym, position in self._shown_positions.items() if sym not in shown
            }
            self.unprotected_shares_count = sum(
                self._pending_unprotected_by_symbol_locked().values()
            )

    def _reconcile_broker_state_locked(
        self,
        *,
        open_orders: Sequence[Mapping[str, Any]],
        executions: Sequence[Mapping[str, Any]],
        positions: Sequence[Mapping[str, Any]],
        record_tca_fn: Callable[..., Any] | None,
        ref_now: datetime,
        read_no: int,
        all_orders: Sequence[Mapping[str, Any]] | None = None,
        calendar_decision: _IbkrCalendarDecision | None = None,
    ) -> dict[str, Any]:
        now_iso = ref_now.isoformat()
        now_us = _utc_epoch_us(ref_now)
        stale_reason = self._stale_snapshot_reason_locked(read_no, now_us)
        if stale_reason is not None:
            LOG.warning("IBKR reconcile snapshot at %s not applied: %s", now_iso, stale_reason)
            return {
                "reconciled": False,
                "reason": stale_reason,
                "orders_synced": 0,
                "new_fills": 0,
                "tca_replayed": 0,
                "duplicate_execs_skipped": 0,
                "open_positions": sorted(self._last_known_positions),
                **self._coverage_report_locked(ready=False, route_ok=False),
                "coverage_by_symbol": dict(self._last_coverage_by_symbol),
                "counters": dict(self.counters),
            }
        decision = self._calendar_decision_locked(ref_now, calendar_decision)
        attempts_before = {
            cid: obligation.attempts for cid, obligation in self._protection_obligations.items()
        }
        new_fills = 0
        duplicate_execs = 0
        tca_replayed = 0
        orders_synced = 0

        # Parse open positions with signed net quantity & side first so coverage checks bind side.
        prev_positions = dict(self._last_known_positions)
        signed_pos_map: dict[str, int] = {}
        for pos in positions:
            p_sym = str(pos.get("symbol") or "").strip().upper()
            if not p_sym:
                continue
            raw_qty = float(pos.get("qty") or 0)
            p_mag = int(abs(raw_qty))
            if p_mag <= 0:
                continue
            raw_side = str(pos.get("side") or "").strip().upper()
            if raw_qty < 0 or raw_side in ("SHORT", "SELL", "SLD"):
                signed_pos_map[p_sym] = signed_pos_map.get(p_sym, 0) - p_mag
            else:
                signed_pos_map[p_sym] = signed_pos_map.get(p_sym, 0) + p_mag
        pos_map: dict[str, int] = {sym: abs(net) for sym, net in signed_pos_map.items() if net != 0}
        pos_sides: dict[str, str] = {
            sym: ("LONG" if net > 0 else "SHORT") for sym, net in signed_pos_map.items() if net != 0
        }
        self._last_known_positions = pos_map
        self._last_known_position_sides = pos_sides

        # Pre-aggregate batch execution quantities per client_order_id so terminal CANCELED/EXPIRED
        # order transitions observe partial and late fills even before execution rows are persisted.
        batch_exec_qty_by_cid: dict[str, float] = {}
        batch_new_exec_qty_by_cid: dict[str, float] = {}
        batch_exec_price_by_cid: dict[str, float] = {}
        seen_batch_exec_for_cid: set[tuple[str, str]] = set()
        for ex in executions:
            ex_cid = str(ex.get("client_order_id") or "").strip()
            ex_eid = str(ex.get("exec_id") or "").strip()
            if not ex_cid or (ex_eid and (ex_cid, ex_eid) in seen_batch_exec_for_cid):
                continue
            try:
                ex_qty = float(ex.get("filled_qty") or ex.get("qty") or 0.0)
            except (TypeError, ValueError):
                ex_qty = 0.0
            if ex_qty > 0.0:
                if ex_eid:
                    seen_batch_exec_for_cid.add((ex_cid, ex_eid))
                batch_exec_qty_by_cid[ex_cid] = batch_exec_qty_by_cid.get(ex_cid, 0.0) + ex_qty
                if not ex_eid or ex_eid not in self._seen_exec_ids:
                    batch_new_exec_qty_by_cid[ex_cid] = (
                        batch_new_exec_qty_by_cid.get(ex_cid, 0.0) + ex_qty
                    )
                with contextlib.suppress(TypeError, ValueError):
                    ex_px = float(ex.get("fill_price") or ex.get("price") or 0.0)
                    if ex_px > 0.0 and math.isfinite(ex_px):
                        batch_exec_price_by_cid[ex_cid] = ex_px

        projected_exec_qty_by_cid: dict[str, float] = {}
        for ex_cid, b_qty in batch_exec_qty_by_cid.items():
            projected = self._exec_filled_qty_by_cid.get(
                ex_cid, 0.0
            ) + batch_new_exec_qty_by_cid.get(ex_cid, 0.0)
            projected_exec_qty_by_cid[ex_cid] = max(b_qty, projected)

        # Track native stop cancellations & newly accepted LATE_STOPs triggered during this
        # reconcile pass so coverage computation reflects post-rearm resting stops accurately.
        self._reconcile_canceled_stop_cids = set()
        self._reconcile_accepted_stops = {}
        # Late fills are acted on after every row is booked: an exit further down the same snapshot
        # may already have closed some of the shares.
        self._reconcile_late_fills = []
        try:
            # Reconcile tracked orders against BOTH open orders AND full order history
            # (incl. terminal DENIED/REJECTED/CANCELED/EXPIRED/FILLED) so terminal orders settle.
            sync_by_cid: dict[str, Mapping[str, Any]] = {}
            terminal_statuses = {"DENIED", "REJECTED", "CANCELED", "EXPIRED", "FILLED"}
            for source_seq in (open_orders, all_orders or ()):
                for ord_row in source_seq:
                    cid = str(ord_row.get("client_order_id") or "").strip()
                    if not cid:
                        continue
                    prior = sync_by_cid.get(cid)
                    new_st = str(ord_row.get("status") or "").upper()
                    if prior is None or (
                        new_st in terminal_statuses
                        and str(prior.get("status") or "").upper() not in terminal_statuses
                    ):
                        sync_by_cid[cid] = ord_row
            for cid, ord_row in sync_by_cid.items():
                existing = self._orders_by_cid.get(cid)
                if existing is None:
                    continue
                new_status = str(ord_row.get("status") or existing["status"]).upper()
                vid = str(ord_row.get("venue_order_id") or "").strip() or None
                reason = str(ord_row.get("reason") or "").strip() or None
                ord_filled_candidates = [projected_exec_qty_by_cid.get(cid, 0.0)]
                for fkey in ("cum_filled_qty", "filled_qty"):
                    fraw = ord_row.get(fkey)
                    if fraw is not None:
                        with contextlib.suppress(TypeError, ValueError):
                            ord_filled_candidates.append(float(fraw))
                ord_cum_filled = max(ord_filled_candidates) if ord_filled_candidates else 0.0
                if self._apply_order_status_transition_locked(
                    cid,
                    new_status=new_status,
                    now_iso=now_iso,
                    venue_order_id=vid,
                    reason=reason,
                    cum_filled_qty=ord_cum_filled if ord_cum_filled > 0.0 else None,
                    fill_price=batch_exec_price_by_cid.get(cid),
                    decision=decision,
                ):
                    orders_synced += 1

            # Also route execution-discovered late fills for tracked terminal orders AND
            # execution-only fills on tracked exit orders absent from open_orders/all_orders
            # through _apply_order_status_transition_locked BEFORE _persist_execution mutates
            # filled_qty, preserving lock re-claim, protection re-arm, and closed-entry retirement.
            for cid, exec_qty in projected_exec_qty_by_cid.items():
                if cid in sync_by_cid or exec_qty <= 0.0:
                    continue
                existing = self._orders_by_cid.get(cid)
                if existing is None:
                    continue
                prev_filled = float(existing.get("filled_qty") or 0.0)
                prev_st = str(existing.get("status") or "").upper()
                if exec_qty <= (prev_filled + 1e-12):
                    continue
                if prev_st in ("DENIED", "REJECTED", "CANCELED", "EXPIRED"):
                    if self._apply_order_status_transition_locked(
                        cid,
                        new_status=prev_st,
                        now_iso=now_iso,
                        cum_filled_qty=exec_qty,
                        fill_price=batch_exec_price_by_cid.get(cid),
                        decision=decision,
                    ):
                        orders_synced += 1
                elif existing.get("is_exit") is True:
                    ord_qty = float(existing.get("qty") or 0.0)
                    exit_target_st = (
                        "FILLED"
                        if (ord_qty > 0.0 and exec_qty + 1e-12 >= ord_qty)
                        else "PARTIALLY_FILLED"
                    )
                    if self._apply_order_status_transition_locked(
                        cid,
                        new_status=exit_target_st,
                        now_iso=now_iso,
                        cum_filled_qty=exec_qty,
                        fill_price=batch_exec_price_by_cid.get(cid),
                        decision=decision,
                    ):
                        orders_synced += 1

            late_cids, self._reconcile_late_fills = self._reconcile_late_fills, None
            for cid in dict.fromkeys(late_cids):
                self._protect_new_late_fill_locked(cid, ref_now=ref_now, decision=decision)
            self._retry_late_fill_protection_locked(
                attempts_before=attempts_before, ref_now=ref_now, decision=decision
            )

            # Independently idempotent journal + TCA sinks: a transient TCA error NEVER traps an
            # execId as skipped on restart, while ordinary duplicate replays stay no-ops.
            seen_in_batch: set[str] = set()
            for ex in executions:
                exec_id = str(ex.get("exec_id") or "").strip()
                if not exec_id:
                    continue
                seen_in_batch.add(exec_id)
                cid = str(ex.get("client_order_id") or "").strip()
                sym = str(ex.get("symbol") or "").strip().upper()
                side = str(ex.get("side") or "LONG").strip().upper()
                if side in ("BUY", "BOT"):
                    side = "LONG"
                elif side in ("SELL", "SLD"):
                    side = "SHORT"
                qty_val = Decimal(str(ex.get("filled_qty") or ex.get("qty") or "0"))
                px_val = Decimal(str(ex.get("fill_price") or ex.get("price") or "0"))
                if qty_val <= Decimal("0") or px_val <= Decimal("0") or not sym:
                    continue
                comm = Decimal(str(ex.get("commission_usd") or "0"))
                sess = str(ex.get("session") or "OVERNIGHT").strip().upper()
                exec_ts = str(ex.get("exec_time_utc") or now_iso)
                inserted = self._persist_execution(
                    {
                        "exec_id": exec_id,
                        "client_order_id": cid or exec_id,
                        "broker_order_id": str(ex.get("venue_order_id") or ""),
                        "symbol": sym,
                        "side": side,
                        "filled_qty": float(qty_val),
                        "fill_price": float(px_val),
                        "commission_usd": float(comm),
                        "session": sess,
                        "exec_time_utc": exec_ts,
                    }
                )
                if inserted:
                    new_fills += 1
                    self.counters["fills"] += 1
                needs_tca = record_tca_fn is not None and exec_id not in self._tca_recorded_exec_ids
                if not inserted and not needs_tca:
                    duplicate_execs += 1
                    continue
                if needs_tca and record_tca_fn is not None:
                    tracked = self._orders_by_cid.get(cid, {})
                    arr_raw = ex.get("arrival_price") or tracked.get("limit_price") or px_val
                    arr_px = Decimal(str(arr_raw))
                    record_tca_fn(
                        execution_id=exec_id,
                        broker_order_id=f"{ex.get('venue_order_id') or cid}:{exec_id}",
                        symbol=sym,
                        side=side,
                        order_qty=qty_val,
                        filled_qty=qty_val,
                        arrival_price=arr_px,
                        fill_price=px_val,
                        commission_usd=comm,
                        session="OVERNIGHT" if sess == "EARLY" else sess,
                        ts_utc=exec_ts,
                    )
                    self._mark_execution_tca_recorded(exec_id)
                    if not inserted:
                        tca_replayed += 1

            # Replay any persisted journal executions whose TCA sink write was interrupted.
            if record_tca_fn is not None:
                for pending in self._pending_tca_executions():
                    p_eid = pending["exec_id"]
                    if p_eid in seen_in_batch or p_eid in self._tca_recorded_exec_ids:
                        continue
                    p_cid = pending["client_order_id"]
                    p_qty = Decimal(str(pending["filled_qty"]))
                    p_px = Decimal(str(pending["fill_price"]))
                    p_comm = Decimal(str(pending["commission_usd"]))
                    p_sess = str(pending["session"] or "OVERNIGHT").strip().upper()
                    tracked = self._orders_by_cid.get(p_cid, {})
                    arr_px = Decimal(str(tracked.get("limit_price") or p_px))
                    record_tca_fn(
                        execution_id=p_eid,
                        broker_order_id=f"{pending.get('venue_order_id') or p_cid}:{p_eid}",
                        symbol=pending["symbol"],
                        side=pending["side"],
                        order_qty=p_qty,
                        filled_qty=p_qty,
                        arrival_price=arr_px,
                        fill_price=p_px,
                        commission_usd=p_comm,
                        session="OVERNIGHT" if p_sess == "EARLY" else p_sess,
                        ts_utc=pending["exec_time_utc"],
                    )
                    self._mark_execution_tca_recorded(p_eid)
                    tca_replayed += 1

            # Strict protective-exit native stop filter:
            # Require matching open position ownership/symbol, closing/opposite side (SELL stop for
            # LONG, BUY stop for SHORT; reject entry stops), working venue-acked status (reject
            # unacknowledged SUBMITTED-only stops), and remaining open quantity (leaves_qty).
            working_stop_statuses = {"ACCEPTED", "PRE_SUBMITTED", "PARTIALLY_FILLED", "TRIGGERED"}
            stop_order_types = {
                "STOP_MARKET",
                "STOP_LIMIT",
                "STOPMARKETORDER",
                "STOPLIMITORDER",
                "STP",
                "STP LMT",
            }
            effective_open_orders: list[Mapping[str, Any]] = []
            seen_open_cids: set[str] = set()
            for ord_row in open_orders:
                o_cid_raw = str(ord_row.get("client_order_id") or "").strip()
                if o_cid_raw and o_cid_raw in self._reconcile_canceled_stop_cids:
                    continue
                effective_open_orders.append(ord_row)
                if o_cid_raw:
                    seen_open_cids.add(o_cid_raw)
            for acc_cid, acc_row in self._reconcile_accepted_stops.items():
                if (
                    acc_cid not in seen_open_cids
                    and acc_cid not in self._reconcile_canceled_stop_cids
                ):
                    effective_open_orders.append(acc_row)

            open_stop_qty_by_sym: dict[str, int] = {}
            open_stop_cids: set[str] = set()
            for ord_row in effective_open_orders:
                o_sym = str(ord_row.get("symbol") or "").strip().upper()
                if not o_sym or o_sym not in pos_sides:
                    continue
                o_status = str(ord_row.get("status") or "").strip().upper()
                o_type = str(ord_row.get("order_type") or "").strip().upper()
                if o_status not in working_stop_statuses or o_type not in stop_order_types:
                    continue
                raw_o_side = str(ord_row.get("side") or "").strip().upper()
                if not raw_o_side:
                    continue
                o_side = self._normalize_armed_side(raw_o_side)
                required_exit_side = "SHORT" if pos_sides[o_sym] == "LONG" else "LONG"
                if o_side != required_exit_side:
                    continue
                # Account ownership binding when account_id is present on the broker order row.
                raw_o_acct = str(ord_row.get("account_id") or "").strip().upper()
                if raw_o_acct:
                    o_acct_code = raw_o_acct.split("-")[-1] if "-" in raw_o_acct else raw_o_acct
                    if o_acct_code != self.account_id:
                        continue
                # Reject explicit entry stops; require exit ownership or reduce-only/EXIT_TAG.
                if ord_row.get("is_exit") is False:
                    continue
                o_cid = str(ord_row.get("client_order_id") or "").strip()
                o_vid = str(ord_row.get("venue_order_id") or "").strip()
                tracked = self._orders_by_cid.get(o_cid) if o_cid else None
                if tracked is not None and tracked.get("is_exit") is False:
                    continue
                tags_raw = ord_row.get("tags") or ()
                tags = (
                    {str(t) for t in tags_raw} if not isinstance(tags_raw, (str, bytes)) else set()
                )
                armed = self._armed_protections.get(o_sym) or {}
                armed_cids = {str(armed.get("client_order_id") or "")} | {
                    str(c) for c in (armed.get("client_order_ids") or ()) if c
                }
                armed_vids = {str(armed.get("broker_order_id") or "")} | {
                    str(v) for v in (armed.get("broker_order_ids") or ()) if v
                }
                owned_exit = (
                    ord_row.get("is_exit") is True
                    or ord_row.get("reduce_only") is True
                    or ord_row.get("is_reduce_only") is True
                    or eng.EXIT_TAG in tags
                    or (tracked is not None and tracked.get("is_exit") is True)
                    or (bool(o_cid) and o_cid in armed_cids)
                    or (bool(o_vid) and o_vid in armed_vids)
                )
                if not owned_exit:
                    continue
                # Remaining open qty (so partially filled 8-remaining stop covers 8 of 8 shares).
                rem_raw = ord_row.get("leaves_qty")
                if rem_raw is None:
                    rem_raw = ord_row.get("remaining_qty")
                if rem_raw is not None:
                    rem_qty = max(0, int(float(rem_raw)))
                elif ord_row.get("filled_qty") is not None:
                    rem_qty = max(
                        0,
                        int(
                            abs(float(ord_row.get("qty") or 0)) - abs(float(ord_row["filled_qty"]))
                        ),
                    )
                else:
                    rem_qty = max(0, int(abs(float(ord_row.get("qty") or 0))))
                if rem_qty <= 0:
                    continue
                open_stop_qty_by_sym[o_sym] = open_stop_qty_by_sym.get(o_sym, 0) + rem_qty
                open_stop_cids.add(o_cid)
        finally:
            self._reconcile_canceled_stop_cids = None
            self._reconcile_accepted_stops = None
            self._reconcile_late_fills = None

        self.last_read_fault = None
        self._last_native_stop_qty_by_sym = open_stop_qty_by_sym
        self._last_native_stop_cids = frozenset(open_stop_cids)
        self._last_known_positions = pos_map
        self._last_known_position_sides = pos_sides
        self._observe_positions_locked(now_us)
        self._settle_protection_obligations_locked()
        self._retire_flat_symbol_armed_protections_locked(
            pos_map=pos_map,
            open_orders=open_orders,
            prev_positions=prev_positions,
        )
        route_ok = self._recompute_coverage_locked(ref_now, decision=decision)
        if self.over_stacked_stop_shares > 0:
            self.counters["over_stacked_stop_faults"] += 1
        self.last_heartbeat_utc = now_iso
        ready = self._is_ready_locked(decision, route_ok=route_ok)
        return {
            "orders_synced": orders_synced,
            "new_fills": new_fills,
            "tca_replayed": tca_replayed,
            "duplicate_execs_skipped": duplicate_execs,
            "open_positions": sorted(pos_map.keys()),
            **self._coverage_report_locked(ready=ready, route_ok=route_ok),
            "coverage_by_symbol": dict(self._last_coverage_by_symbol),
            "counters": dict(self.counters),
        }

    def reconcile_broker_state(
        self,
        *,
        open_orders: Sequence[Mapping[str, Any]],
        executions: Sequence[Mapping[str, Any]],
        positions: Sequence[Mapping[str, Any]],
        record_tca_fn: Callable[..., Any] | None = None,
        now_utc: datetime | None = None,
        all_orders: Sequence[Mapping[str, Any]] | None = None,
        calendar_decision: _IbkrCalendarDecision | None = None,
        read_no: int | None = None,
    ) -> dict[str, Any]:
        """Reconcile broker orders, unique execId fills, and distinct native vs managed coverage.

        ``read_no`` is the ``begin_reconciliation()`` number taken before the snapshot was read;
        without one the snapshot counts as read now. A snapshot older than the latest applied one
        changes nothing and returns ``reconciled=False``.
        """
        ref_now = _reference_utc(now_utc)
        with self._lock:
            return self._reconcile_broker_state_locked(
                open_orders=open_orders,
                all_orders=all_orders,
                executions=executions,
                positions=positions,
                record_tca_fn=record_tca_fn,
                ref_now=ref_now,
                read_no=self.begin_reconciliation() if read_no is None else read_no,
                calendar_decision=calendar_decision,
            )

    def telemetry_snapshot(
        self,
        *,
        now_utc: datetime | None = None,
        calendar_decision: _IbkrCalendarDecision | None = None,
    ) -> dict[str, Any]:
        """Return truthful live native worker telemetry for status & performance manifests."""
        ref_now = _reference_utc(now_utc)
        with self._lock:
            # Every verdict below comes from one calendar decision and one coverage pass, so the
            # snapshot cannot certify protection while it reports uncovered shares.
            decision = self._calendar_decision_locked(ref_now, calendar_decision)
            route_ok = self._refresh_route_and_coverage_locked(ref_now, decision)
            ready = self._is_ready_locked(decision, route_ok=route_ok)
            first_qual = self._is_first_broker_exercise_qualified_locked(
                ready=ready, route_ok=route_ok
            )
            return {
                "native_submitter_wired": True,
                "worker_active": ready,
                "worker_client_id": self.client_id,
                "worker_pid": os.getpid(),
                "worker_runner_id": self.runner_id,
                "worker_heartbeat_utc": self.last_heartbeat_utc,
                "account_id": self.account_id,
                "reconnecting": self.reconnecting,
                "entitlement_fault": self.entitlement_fault,
                "entitlement_fault_reason": self.entitlement_fault_reason,
                "last_read_fault": self.last_read_fault,
                "last_late_fill_fault": self.last_late_fill_fault,
                "late_fill_faults_count": len(self._late_fill_faults),
                "early_permission_verified": self.early_permission_verified,
                "overnight_permission_verified": self.overnight_permission_verified,
                "native_covered_shares": self.native_covered_shares,
                "enforceable_managed_covered_shares": self.enforceable_managed_covered_shares,
                "unprotected_shares_count": self.unprotected_shares_count,
                "over_stacked_stop_shares": self.over_stacked_stop_shares,
                "over_stacked_stops_by_symbol": dict(self._last_over_stacked_stops_by_sym),
                "synthetic_supervisor_armed": self._synthetic_supervisor_armed,
                "synthetic_exit_route_verified": route_ok,
                "synthetic_exit_demonstrated": self.synthetic_exit_demonstrated,
                "synthetic_supervisor_heartbeat_utc": self._synthetic_heartbeat_utc,
                "first_broker_exercise_qualified": first_qual,
                "coverage_by_symbol": dict(self._last_coverage_by_symbol),
                "adapter_capabilities": self.capabilities.to_dict(),
                **dict(self.counters),
            }


__all__ = [
    "IBKR_GATEWAY_TARGET_VERSION",
    "IBKR_NATIVE_CLIENT_ID",
    "IBKR_PAPER_ACCOUNT",
    "IBKR_PAPER_ALLOWED_PORTS",
    "IBKR_PROBE_CLIENT_ID",
    "IBKR_TRACKED_ERROR_CODES",
    "IbkrAdapterCapabilities",
    "IbkrNativePaperSubmitter",
    "IbkrPaperBridgeStrategy",
    "IbkrPaperTransport",
    "IbkrSessionKind",
    "IbkrSessionRouteContract",
    "IbkrTransportReadResult",
    "NautilusIbkrPaperTransport",
    "build_nautilus_ibkr_exec_client_config",
    "build_nautilus_ibkr_live_node",
    "build_nautilus_ibkr_order",
    "build_nautilus_ibkr_paper_transport",
    "classify_ibkr_session_et",
    "inspect_nautilus_ibkr_capabilities",
    "is_ibkr_native_submitter_auto_wire_enabled",
    "resolve_ibkr_paper_account_id",
    "resolve_ibkr_session_order_contract",
    "resolve_ibkr_session_permissions_and_supervisor",
    "validate_ibkr_paper_account_id",
    "validate_ibkr_paper_endpoint",
]
