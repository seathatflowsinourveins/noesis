"""One authenticated Paper Farm observation and reconciliation cycle for a native scheduler.

The same entry point starts the live lane's supervisor (``--supervise-live``) and its read-only
self-check (``--live-self-check``); the paper modes are unchanged by them.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import gc
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
import weakref
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from decimal import ROUND_FLOOR, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, NamedTuple, overload
from zoneinfo import ZoneInfo

import duckdb
from alpaca.common.enums import BaseURL, Sort
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.requests import StockQuotesRequest, StockTradesRequest
from alpaca.trading.requests import GetOrderByIdRequest, GetOrdersRequest

from tier0_sota import conviction, engine, risk
from tier0_sota.live.compounding_feedback import feedback_policy_fields
from tier0_sota.live.paper_farm import (
    _ENTRY_REJECT_CAUSE_PREFIX,
    ADOPTED_EXTERNAL_RESIDUAL_STATUS,
    ALPACA_LANE_PROFILES,
    IBKR_PAPER_ACCOUNT,
    INTEGRITY_ERROR_PARK_REASON,
    MISSING_CAUSAL_QUOTE_AFTER_GRACE,
    PAPER_ALPACA_ENDPOINT,
    TEST_ORDER_CLIENT_ID_PREFIXES,
    TEST_ORDER_FILL_RESOLUTION_REASONS,
    UNATTRIBUTED_LEGACY_EXIT_QUOTE_STATUS,
    UNATTRIBUTED_LEGACY_EXIT_STATUS,
    UNRECOGNIZED_FILL_PARK_REASON,
    AlpacaPaperLane,
    IbkrPaperAdapter,
    PaperFarmCoordinator,
    _atomic_write_json,
    _order_group_key,
    _scan_forbidden_live_ports,
    build_live_venue_coordinator,
    compute_symbol_min_trailing_pct,
    default_manifest_dir,
    ensure_parked_fills_table,
    ensure_tca_table,
    ensure_wire_table,
    open_bounded_duckdb,
    resolve_alpaca_live_env_creds,
    resolve_alpaca_paper_venue_profile,
    round_lot_up,
    select_situation_lane,
)
from tier0_sota.live.performance import (
    PAPER_ANCHORED_FILL_EXCLUSIONS,
    PAPER_LANE_FLAT_ANCHORS_UTC,
    _read_lane_anchor_ledger,
    aggregate_paper_farm_performance,
    compute_anchored_lane_accounting,
    compute_inventory_parity,
    normalize_live_positions,
    resolve_flat_anchor_utc,
    verify_lane_inventory_parity,
)
from tier0_sota.live.scanner import (
    DEFAULT_PIN_SYMBOLS,
    FEED_BOUNDARY_FIRST_MINUTE_NO_BARS,
    ExtremeMoverScanner,
    ObserverCycle,
    ObserverRequestException,
    _has_non_transient_cause,
    _http_exc_status_code,
    _is_genuine_transient_node,
    _is_non_transient_node,
    _is_pure_timeout_chain,
    _iter_exception_chain,
    build_live_lane_preset_bundle,
)
from tier0_sota.tv.tickets import refresh_tickets_from_paths

LOG = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
_LEGACY_TWO_PIN_SET = frozenset({"SOXL", "SOXS"})
_DIRECT_SHORT_ETB_ORIGINS = frozenset(
    {"DIRECT_SHORT_ETB", "DIRECT_SHORT_ETB_REENTRY", "DIRECT_SHORT_ETB_AUTO_REVERSE"}
)
_IBKR_DU_ACCOUNT_RE = re.compile(r"^DU[0-9A-Z]{4,14}$")
_IBKR_CONTAINER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_IBC_DIALOG_ACCT_RE = re.compile(
    r"detected dialog entitled:\s*([A-Z][A-Z0-9]{4,14})\s+"
    r"Trader Workstation Configuration(?:\s*\(([^)]+)\))?"
)
_IBKR_HEALTH_CLIENT_ID = 97
_IBKR_HEALTH_TIMEOUT_SECS = 4.0
_IBKR_HEALTH_TTL_SECS_DEFAULT = 600.0
_IBKR_ERROR_BACKOFF_SECS_DEFAULT = 300.0
_IBKR_TRANSIENT_BACKOFF_PREFIXES = ("balance_timeout", "node_exited:")
_UUID_RE_STR = r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
_SYNTHETIC_EXIT_PARENT_UUID_RE = re.compile(rf"^exit-({_UUID_RE_STR})(?:-\d+)?$")
_HARNESS_STOP_PARENT_UUID_RE = re.compile(
    rf"^(?:stop|regt-stop|regt-trail|exit-regt-trim|exit-pyr|exit-frac)-({_UUID_RE_STR})-[0-9a-fA-F]{{8}}$"
)
_HARNESS_STOP_ADOPTED_CID_RE = re.compile(
    r"^(?:stop|regt-stop|regt-trail|exit-regt-trim|exit-pyr|exit-frac)-(adopted-[A-Za-z0-9._-]+)-[0-9a-fA-F]{8}$"
)
_HARNESS_STOP_DECISION_CID_RE = re.compile(
    r"^(?:stop|regt-stop|regt-trail|exit-regt-trim|exit-pyr|exit-frac)-(noesis-[A-Za-z0-9._-]+)-[0-9a-fA-F]{8}$"
)
_HARNESS_PYRAMID_ADD_UUID_RE = re.compile(rf"^noesis-pyr-({_UUID_RE_STR})-[0-9a-fA-F]{{8}}$")
_HARNESS_PYRAMID_ADD_CID_RE = re.compile(r"^noesis-pyr-([A-Za-z0-9._-]+)-[0-9a-fA-F]{8}$")
_LEGACY_EXIT_PYR_CID_RE = re.compile(r"^exit-pyr-[0-9a-fA-F]{32}$")
_LEGACY_EXIT_FRAC_CID_RE = re.compile(r"^exit-frac-[A-Za-z0-9._-]+-\d{10,16}$")


def _extract_synthetic_parent_id(client_order_id: str | None) -> str | None:
    """Extract the parent broker UUID from a synthetic ``exit-<uuid>`` client order id."""
    raw = str(client_order_id or "").strip()
    match = _SYNTHETIC_EXIT_PARENT_UUID_RE.fullmatch(raw)
    return match.group(1) if match is not None else None


def _parse_harness_stop_parent_ref(
    client_order_id: str | None,
) -> tuple[Literal["broker_id", "decision_cid"], str] | None:
    """Extract parent broker UUID or decision CID from a harness stop/exit CID.

    Matches harness-emitted protective stop, RegT exit, pyramid exit, and fractional exit CIDs:
    - ``stop-<uuid>-<8hex>``, ``regt-stop-<uuid>-<8hex>``, ``regt-trail-<uuid>-<8hex>``,
      ``exit-regt-trim-<uuid>-<8hex>``, ``exit-pyr-<uuid>-<8hex>``, ``exit-frac-<uuid>-<8hex>``
      -> ``("broker_id", <uuid>)``
    - ``<prefix>-<adopted_cid>-<8hex>`` or ``<prefix>-<decision_cid>-<8hex>``
      -> ``("decision_cid", <cid>)``
    """
    raw = str(client_order_id or "").strip()
    if not raw:
        return None
    if match := _HARNESS_STOP_PARENT_UUID_RE.fullmatch(raw):
        return ("broker_id", match.group(1))
    if match := _HARNESS_STOP_ADOPTED_CID_RE.fullmatch(raw):
        return ("decision_cid", match.group(1))
    if match := _HARNESS_STOP_DECISION_CID_RE.fullmatch(raw):
        return ("decision_cid", match.group(1))
    return None


def _parse_pyramid_add_parent_ref(
    client_order_id: str | None,
) -> tuple[Literal["broker_id", "decision_cid"], str] | None:
    """Extract parent broker UUID or decision CID from a ``noesis-pyr-<stem>-<8hex>`` CID."""
    raw = str(client_order_id or "").strip()
    if not raw:
        return None
    if match := _HARNESS_PYRAMID_ADD_UUID_RE.fullmatch(raw):
        return ("broker_id", match.group(1))
    if match := _HARNESS_PYRAMID_ADD_CID_RE.fullmatch(raw):
        return ("decision_cid", match.group(1))
    return None


def _is_legacy_unattributed_exit_cid(client_order_id: str | None) -> bool:
    """Return True for old-format ``exit-pyr-<32hex>`` or ``exit-frac-<sym>-<ms>`` CIDs."""
    raw = str(client_order_id or "").strip()
    if not raw:
        return False
    return bool(_LEGACY_EXIT_PYR_CID_RE.fullmatch(raw) or _LEGACY_EXIT_FRAC_CID_RE.fullmatch(raw))


_KNOWN_CLIENT_ID_PREFIXES: tuple[str, ...] = (
    "noesis-pyr-",
    "noesis-e2e-",
    "noesis-tv-",
    "exit-regt-trim-",
    "exit-pyr-",
    "exit-frac-",
    "regt-stop-",
    "regt-trail-",
    "adr0040-",
    "adopted-",
    "noesis-",
    "exit-",
    "stop-",
)


def _client_id_prefix(client_order_id: str | None) -> str:
    """Extract a stable client order id prefix for open-fault parking and backfill receipts."""
    raw = str(client_order_id or "").strip()
    if not raw:
        return "<none>"
    lower = raw.lower()
    for pref in _KNOWN_CLIENT_ID_PREFIXES:
        if lower.startswith(pref):
            return pref
    if "-" in raw:
        head = raw.split("-", 1)[0].strip()
        if head:
            return f"{head[:24]}-"
    return raw[:24]


def _is_transient_ibkr_probe_error(err_raw: str) -> bool:
    """Return True strictly for transient gateway handshake failures eligible for backoff."""
    if not err_raw or "permissionerror" in err_raw.lower():
        return False
    return err_raw == "node_exited" or err_raw.startswith(_IBKR_TRANSIENT_BACKOFF_PREFIXES)


def _parse_nonneg_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = float(raw)
    except ValueError:
        return default
    return val if val >= 0.0 else default


# Environment separation of the paper and the live process: names are matched, values never read
# into a message. The live process states its venue in TIER0_VENUE_PROFILE.
_LIVE_VENUE_ENV_NAME = "TIER0_VENUE_PROFILE"
_LIVE_KEY_NAME_PREFIX = "ALPACA_LIVE_"
_PAPER_ACCOUNT_KEY_NAME_PREFIX = "ALPACA_PA"
_PAPER_MODE_FLAG_NAME = "ALPACA_PAPER"
_PAPER_DATA_KEY_NAMES = frozenset({"APCA_API_KEY_ID", "APCA_API_SECRET_KEY"})
# Account conditions that gate entries only (R9). Protective supervision starts from positions
# and orders alone and never waits on any of them.
ENTRY_GATE_ACCOUNT_RESTRICTED = "ACCOUNT_RESTRICTED"
ENTRY_GATE_OPEN_ORDER_BOOK_FULL = "OPEN_ORDER_BOOK_FULL"
ENTRY_GATE_EQUITY_UNVERIFIED = "EQUITY_UNVERIFIED"
OPEN_ORDER_READ_LIMIT = 500
LIVE_SELF_CHECK_SCHEMA = "tier0.live-self-check.v1"
# Gates found by the latest ``refresh_accounts`` of each coordinator (account -> reasons).
_ENTRY_GATES: weakref.WeakKeyDictionary[PaperFarmCoordinator, dict[str, tuple[str, ...]]] = (
    weakref.WeakKeyDictionary()
)


def _validate_paper_du_account(raw: str) -> str:
    """Enforce paper-only DU* IBKR account prefix; fail-closed on any live account."""
    code = raw.strip().upper()
    if "-" in code:
        code = code.rsplit("-", 1)[-1]
    if not _IBKR_DU_ACCOUNT_RE.fullmatch(code):
        raise PermissionError("Refused non-DU IBKR account; paper DU* account required")
    return code


def _resolve_ibkr_paper_account_id() -> str | None:
    """Resolve authenticated paper DU* account code from env or local IBC paper logs."""
    for env_key in ("IBKR_ACCOUNT_ID", "TWS_ACCOUNT"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return _validate_paper_du_account(raw)

    docker_bin = shutil.which("docker")
    container = os.environ.get("IBKR_GATEWAY_CONTAINER", "ibkr-paper").strip()
    if not docker_bin or not _IBKR_CONTAINER_RE.fullmatch(container):
        return None
    try:
        proc = subprocess.run(  # noqa: S603
            [docker_bin, "logs", container],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    matches = _IBC_DIALOG_ACCT_RE.findall(f"{proc.stdout}\n{proc.stderr}")
    if not matches:
        return None
    acct_code, mode_tag = matches[-1]
    if mode_tag.strip().lower() != "simulated trading":
        raise PermissionError("Refused IBKR gateway session not in Simulated Trading mode")
    return _validate_paper_du_account(acct_code)


async def _probe_ibkr_paper_session_async(
    *,
    host: str,
    port: int,
    client_id: int,
    timeout_secs: float,
    account_id: str,
) -> dict[str, Any]:
    """Read-only NautilusTrader v2 LiveNode IBKR account balance handshake (ZERO orders)."""
    from nautilus_trader.adapters.interactive_brokers import (
        InteractiveBrokersExecutionClientConfig,
        InteractiveBrokersExecutionClientFactory,
    )
    from nautilus_trader.common import Environment, LoggerConfig, LogLevel
    from nautilus_trader.live import LiveNode
    from nautilus_trader.model import Currency, TraderId, Venue

    timeout_i = max(1, min(4, int(round(timeout_secs))))
    usd = Currency.from_str("USD")
    cfg = InteractiveBrokersExecutionClientConfig(
        host=host,
        port=port,
        client_id=client_id,
        account_id=account_id,
        base_currency=usd,
        connection_timeout=timeout_i,
        request_timeout=timeout_i,
        fetch_all_open_orders=False,
        max_reconnect_attempts=0,
    )
    node = (
        LiveNode.builder(
            "ibkr-health-probe", TraderId(f"TIER0-{client_id:03d}"), Environment.SANDBOX
        )
        .with_logging(LoggerConfig(stdout_level=LogLevel.ERROR, bypass_logging=True))
        .with_reconciliation(False)
        .with_timeout_connection_secs(timeout_i)
        .with_timeout_reconciliation_secs(1)
        .with_timeout_portfolio_secs(1)
        .with_timeout_disconnection_secs(1)
        .with_delay_post_stop_secs(0)
        .add_exec_client("INTERACTIVE_BROKERS", InteractiveBrokersExecutionClientFactory(), cfg)
        .build()
    )
    cache = node.cache
    handle = node.handle()
    task = asyncio.create_task(node.run_async())
    venue = Venue("INTERACTIVE_BROKERS")
    steps = max(1, int(timeout_secs / 0.05))
    live_acct: Any = None
    balances: Any = None
    bal: Any = None
    try:
        for _ in range(steps):
            if task.done():
                exc = task.exception() if not task.cancelled() else None
                reason = f"node_exited:{exc}" if exc is not None else "node_exited"
                exc = None
                return {
                    "authenticated": False,
                    "all_du_paper_accounts": True,
                    "account_id": None,
                    "equity": None,
                    "tcp_reachable": False,
                    "reason": reason,
                }
            await asyncio.sleep(0.05)
            live_acct = cache.account_for_venue(venue)
            if live_acct is None:
                continue
            balances = live_acct.balances()
            if not balances:
                continue
            du_code = _validate_paper_du_account(str(live_acct.id))
            usd_balance = balances.get(usd)
            bal = usd_balance or next(iter(balances.values()))
            checked_at = datetime.now(UTC).isoformat()
            equity = round(float(bal.total), 2)
            if equity > 0:
                return {
                    "authenticated": True,
                    "all_du_paper_accounts": True,
                    "account_id": du_code,
                    "equity": equity,
                    "probe_checked_at_utc": checked_at,
                    "equity_is_usd": usd_balance is not None,
                    "tcp_reachable": True,
                    "redacted_account": "DU***",
                }
        return {
            "authenticated": False,
            "all_du_paper_accounts": True,
            "account_id": None,
            "equity": None,
            "reason": "balance_timeout",
        }
    finally:
        if not task.done():
            handle.stop()
            try:
                await asyncio.wait_for(task, timeout=3.0)
            except (TimeoutError, asyncio.CancelledError, RuntimeError):
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(TimeoutError, asyncio.CancelledError, RuntimeError):
                        await asyncio.wait_for(task, timeout=1.0)
        # Drop all !Send PyO3 references before coroutine exit so gc.collect() on the
        # creating thread reclaims PyNodeRun/PyLiveNode/PyCache cycles deterministically.
        del cache, handle, node, task, cfg, venue, usd, live_acct, balances, bal


def _probe_ibkr_paper_session(
    *,
    host: str = "127.0.0.1",
    port: int = 4002,
    client_id: int = _IBKR_HEALTH_CLIENT_ID,
    timeout_secs: float = _IBKR_HEALTH_TIMEOUT_SECS,
    account_id: str | None = None,
) -> dict[str, Any]:
    """Bounded read-only paper-only IBKR handshake via native NautilusTrader v2."""
    if host != "127.0.0.1" or port != 4002:
        raise PermissionError("IBKR health probe requires loopback 127.0.0.1:4002 only")
    du_acct = (
        _validate_paper_du_account(account_id)
        if account_id is not None
        else _resolve_ibkr_paper_account_id()
    )
    if du_acct is None:
        return {
            "authenticated": False,
            "all_du_paper_accounts": False,
            "equity": None,
            "reason": "du_account_unresolved",
        }

    def _run_probe() -> dict[str, Any]:
        try:
            return asyncio.run(
                _probe_ibkr_paper_session_async(
                    host=host,
                    port=port,
                    client_id=client_id,
                    timeout_secs=timeout_secs,
                    account_id=du_acct,
                )
            )
        finally:
            # NautilusTrader PyLiveNode/PyNodeRun/PyCache are !Send PyO3 objects;
            # collect cyclic references on the same creating thread before returning.
            gc.collect()

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return _run_probe()
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_run_probe).result(timeout=timeout_secs + 4.0)


def _resolve_pin_symbols(raw: str) -> tuple[str, ...]:
    """Upgrade empty or legacy 2-pin CLI overrides to 4-symbol DEFAULT_PIN_SYMBOLS."""
    parsed = tuple(dict.fromkeys(tok.strip().upper() for tok in raw.split(",") if tok.strip()))
    if not parsed or set(parsed) == _LEGACY_TWO_PIN_SET:
        return DEFAULT_PIN_SYMBOLS
    return parsed


def _assert_risk_kernel_digest(worker: str) -> None:
    with Path(risk.__file__).open("rb") as kernel:
        if hashlib.file_digest(kernel, "sha256").hexdigest() != (
            "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
        ):
            raise PermissionError(f"{worker} worker risk kernel digest mismatch")


def _live_key_names(env: Mapping[str, str]) -> list[str]:
    """Names (never values) of live-credential variables: any ``ALPACA_LIVE_*`` name."""
    return sorted(name for name in env if name.upper().startswith(_LIVE_KEY_NAME_PREFIX))


def _paper_key_names(env: Mapping[str, str]) -> list[str]:
    """Names (never values) of paper-credential variables in ``env``.

    The paper market-data pair and every ``ALPACA_PA*`` name. ``ALPACA_PAPER`` is the paper-mode
    flag, not a key: its value is judged separately.
    """
    return sorted(
        name
        for name in env
        if name.upper() in _PAPER_DATA_KEY_NAMES
        or (
            name.upper().startswith(_PAPER_ACCOUNT_KEY_NAME_PREFIX)
            and name.upper() != _PAPER_MODE_FLAG_NAME
        )
    )


def verify_paper_environment() -> None:
    _assert_risk_kernel_digest("Paper")
    if (
        os.environ.get("ALPACA_PAPER", "").lower() != "true"
        or os.environ.get("LIVE_EXECUTION_ENABLED", "false").lower() != "false"
        or os.environ.get("IBKR_HOST") != "127.0.0.1"
        or os.environ.get("IBKR_PORT") != "4002"
        or os.environ.get("APCA_API_BASE_URL", PAPER_ALPACA_ENDPOINT).rstrip("/")
        != PAPER_ALPACA_ENDPOINT
    ):
        raise PermissionError("Paper profile or loopback broker isolation check failed")
    # A paper process never holds the live credential, dormant or not: only names are reported.
    if live_names := _live_key_names(os.environ):
        raise PermissionError(
            "Paper profile check failed: live key name(s) present: " + ", ".join(live_names)
        )
    for acct in ALPACA_LANE_PROFILES:
        if not os.environ.get(f"{acct}_API_KEY", "").startswith("PK") or not (
            os.environ.get(f"{acct}_SECRET") or os.environ.get(f"{acct}_SECRET_KEY")
        ):
            raise PermissionError(f"Missing account-specific paper credentials for {acct}")


def verify_live_environment(env: Mapping[str, str] | None = None) -> bool:
    """Fail closed unless this process is the live lane's; return the owner's tier-3 opt-in.

    Sibling of ``verify_paper_environment``. Every environment value is read from ``env``
    (default: the process environment); the risk digest and the port scan are host facts.
    Checked, in this order: the pinned ``risk.py`` digest; ``TIER0_VENUE_PROFILE`` names the
    tiered live venue and the engine grants it the protective tier; the live credential
    (``AK`` key id and its secret) is set; no paper key name is present (the paper market-data
    pair, any ``ALPACA_PA*`` name) and ``ALPACA_PAPER`` is unset or false; ``APCA_API_BASE_URL``
    is unset or alpaca-py's own live trading endpoint; ``IBKR_PORT`` names no IBKR live port and
    none is open on this host. A refusal names variables, never a value.

    The return value is ``LIVE_EXECUTION_ENABLED`` read strictly: ``true`` is the owner's
    standing opt-in to scanner-originated (tier-3) entries, unset or ``false`` is off, and
    anything else refuses. Tiers 1 and 2 do not depend on it.
    """
    source: Mapping[str, str] = os.environ if env is None else env
    _assert_risk_kernel_digest("Live")
    venue = str(source.get(_LIVE_VENUE_ENV_NAME) or "").strip().upper()
    if venue != engine.LIVE_TIERED_VENUE_ID:
        raise PermissionError(
            f"Live profile check failed: {_LIVE_VENUE_ENV_NAME} must be "
            f"{engine.LIVE_TIERED_VENUE_ID}"
        )
    profile = engine.validate_venue_order_capability(venue, intent="PROTECTIVE")
    if profile.broker != "ALPACA" or profile.environment != "LIVE":
        raise PermissionError("Live profile check failed: the tiered venue is not Alpaca live")
    resolve_alpaca_live_env_creds(source)
    if paper_names := _paper_key_names(source):
        raise PermissionError(
            "Live profile check failed: paper key name(s) present: " + ", ".join(paper_names)
        )
    if str(source.get(_PAPER_MODE_FLAG_NAME) or "").strip().lower() not in ("", "false"):
        raise PermissionError(
            f"Live profile check failed: {_PAPER_MODE_FLAG_NAME} must be unset or false"
        )
    base_url = str(source.get("APCA_API_BASE_URL") or "").strip().rstrip("/").lower()
    if base_url and base_url != str(BaseURL.TRADING_LIVE.value).rstrip("/").lower():
        raise PermissionError(
            "Live profile check failed: APCA_API_BASE_URL must be unset or alpaca-py's own "
            "live trading endpoint"
        )
    ibkr_port = str(source.get("IBKR_PORT") or "").strip()
    if ibkr_port.isdecimal() and int(ibkr_port) in engine.FORBIDDEN_LIVE_IBKR_PORTS:
        raise PermissionError("Live profile check failed: IBKR_PORT names an IBKR live port")
    if open_ports := _scan_forbidden_live_ports():
        raise PermissionError(
            "Live profile check failed: IBKR live port(s) open on this host: "
            + ", ".join(str(port) for port in open_ports)
        )
    opt_in = str(source.get("LIVE_EXECUTION_ENABLED") or "").strip().lower()
    if opt_in not in ("", "false", "true"):
        raise PermissionError(
            "Live profile check failed: LIVE_EXECUTION_ENABLED must be true or false"
        )
    return opt_in == "true"


def _persist_ibkr_health_status(
    adapter: IbkrPaperAdapter,
    *,
    gateway_ready: bool,
    tcp_reachable: bool,
    equity: float | None,
    account_id: str | None = None,
    probe_error: str | None = None,
    probe_checked_at_utc: str | None = None,
    heartbeat_utc: str | None = None,
    equity_is_usd: bool = True,
) -> dict[str, Any]:
    # Commit the value and its probe clock together under the adapter's status lock.
    stamp = datetime.now(UTC).isoformat()
    return adapter.write_status(
        gateway_ready=gateway_ready,
        tcp_reachable=tcp_reachable,
        equity=equity if gateway_ready else None,
        probe={
            "account_id": account_id if gateway_ready else None,
            "probe_client_id": _IBKR_HEALTH_CLIENT_ID,
            "equity_is_usd": equity_is_usd,
            "probe_error": None if gateway_ready else probe_error,
            "probe_checked_at_utc": probe_checked_at_utc or stamp,
            "heartbeat_utc": heartbeat_utc or stamp,
        },
    )


def _try_reuse_ibkr_health_status(adapter: IbkrPaperAdapter, *, now: datetime) -> bool | None:
    """Reuse fresh verified IBKR ready status or honor transient failure backoff without probing."""
    prev = _read_json_dict(adapter.status_path)
    if (
        prev.get("schema_version") != "tier0.ibkr-paper-lane.v1"
        or prev.get("account_alias") != IBKR_PAPER_ACCOUNT
        or prev.get("lane_id") != "IBKR_SMART_24X5"
        or prev.get("venue_profile") != "IBKR_PAPER_4002"
        or prev.get("paper_only") is not True
        or prev.get("live_execution_enabled") is not False
        or prev.get("endpoint") != f"ibkr://127.0.0.1:{adapter.port}"
    ):
        return None
    checked_raw = prev.get("probe_checked_at_utc")
    if not isinstance(checked_raw, str) or not checked_raw.strip():
        return None
    try:
        checked_dt = datetime.fromisoformat(checked_raw)
        if checked_dt.tzinfo is None:
            return None
    except ValueError:
        return None
    age_secs = (now - checked_dt).total_seconds()
    if age_secs < 0.0:
        return None

    if prev.get("ready") is True:
        ttl_secs = _parse_nonneg_float_env(
            "TIER0_IBKR_HEALTH_TTL_SECS", _IBKR_HEALTH_TTL_SECS_DEFAULT
        )
        if ttl_secs <= 0.0 or age_secs >= ttl_secs:
            return None
        raw_acct = prev.get("account_id")
        raw_eq = prev.get("equity")
        if raw_acct in (None, "") or not (
            isinstance(raw_eq, (int, float)) and not isinstance(raw_eq, bool) and float(raw_eq) > 0
        ):
            return None
        try:
            acct_code = _validate_paper_du_account(str(raw_acct))
        except PermissionError:
            return None
        _persist_ibkr_health_status(
            adapter,
            gateway_ready=True,
            tcp_reachable=True,
            equity=round(float(raw_eq), 2),
            account_id=acct_code,
            probe_error=None,
            probe_checked_at_utc=checked_dt.isoformat(),
            equity_is_usd=prev.get("equity_is_usd") is True,
            heartbeat_utc=now.isoformat(),
        )
        return True

    err_raw = str(prev.get("probe_error") or "")
    if prev.get("ready") is False and _is_transient_ibkr_probe_error(err_raw):
        backoff_secs = _parse_nonneg_float_env(
            "TIER0_IBKR_ERROR_BACKOFF_SECS", _IBKR_ERROR_BACKOFF_SECS_DEFAULT
        )
        if backoff_secs > 0.0 and age_secs < backoff_secs:
            LOG.info(
                "IBKR :4002 transient probe backoff active (%s, %.0fs/%.0fs); "
                "skipping Client %d probe",
                err_raw,
                age_secs,
                backoff_secs,
                _IBKR_HEALTH_CLIENT_ID,
            )
            return True
    return None


def ibkr_health(
    adapter: IbkrPaperAdapter,
    *,
    probe_fn: Callable[..., dict[str, Any]] | None = None,
) -> bool:
    """Verify pinned IBKR :4002 paper socket + read-only DU* account handshake (fail-closed)."""
    if adapter.port != 4002 or not adapter.paper_only or adapter.live_execution_enabled:
        raise PermissionError("IBKR health requires the paper gateway on loopback port 4002")
    env_tcp = os.environ.get("IBKR_PAPER_TCP_REACHABLE")
    if env_tcp == "0":
        _persist_ibkr_health_status(
            adapter,
            gateway_ready=False,
            tcp_reachable=False,
            equity=None,
            probe_error="tcp_unreachable",
        )
        return False
    tcp_hint = env_tcp == "1"
    if probe_fn is None and tcp_hint:
        cached = _try_reuse_ibkr_health_status(adapter, now=datetime.now(UTC))
        if cached is not None:
            return cached

    probe = probe_fn or _probe_ibkr_paper_session
    try:
        res = probe(
            host="127.0.0.1",
            port=adapter.port,
            client_id=_IBKR_HEALTH_CLIENT_ID,
            timeout_secs=_IBKR_HEALTH_TIMEOUT_SECS,
        )
    except PermissionError as exc:
        LOG.error("IBKR :4002 paper isolation refusal: %s", exc)
        _persist_ibkr_health_status(
            adapter,
            gateway_ready=False,
            tcp_reachable=tcp_hint,
            equity=None,
            probe_error=f"{type(exc).__name__}: {exc}",
        )
        raise
    except Exception as exc:  # noqa: BLE001
        LOG.warning("IBKR :4002 read-only paper handshake failed: %s", exc)
        _persist_ibkr_health_status(
            adapter,
            gateway_ready=False,
            tcp_reachable=tcp_hint,
            equity=None,
            probe_error=f"{type(exc).__name__}: {exc}",
        )
        return tcp_hint

    if not isinstance(res, dict):
        LOG.warning("IBKR :4002 paper handshake returned invalid payload type: %r", type(res))
        _persist_ibkr_health_status(
            adapter,
            gateway_ready=False,
            tcp_reachable=tcp_hint,
            equity=None,
            probe_error="invalid_probe_payload",
        )
        return tcp_hint

    raw_acct = res.get("account_id")
    verified_acct: str | None = None
    if raw_acct not in (None, ""):
        try:
            verified_acct = _validate_paper_du_account(str(raw_acct))
        except PermissionError as exc:
            LOG.error("IBKR :4002 refused non-DU account_id: %s", exc)
            _persist_ibkr_health_status(
                adapter,
                gateway_ready=False,
                tcp_reachable=bool(tcp_hint or res.get("tcp_reachable") is True),
                equity=None,
                probe_error=f"{type(exc).__name__}: {exc}",
            )
            raise

    if res.get("live_account_detected") is True or (
        res.get("authenticated") is True and res.get("all_du_paper_accounts") is not True
    ):
        _persist_ibkr_health_status(
            adapter,
            gateway_ready=False,
            tcp_reachable=bool(tcp_hint or res.get("tcp_reachable") is True),
            equity=None,
            probe_error="non_du_account_refused",
        )
        raise PermissionError("Refused non-DU IBKR account; paper DU* account required")

    raw_eq = res.get("equity")
    eq_val = (
        round(float(raw_eq), 2)
        if isinstance(raw_eq, (int, float)) and not isinstance(raw_eq, bool) and float(raw_eq) > 0
        else None
    )
    gateway_ready = (
        res.get("authenticated") is True
        and res.get("all_du_paper_accounts") is True
        and eq_val is not None
    )
    tcp_ok = bool(gateway_ready or tcp_hint or res.get("tcp_reachable") is True)
    probe_reason = str(res.get("reason") or "handshake_unverified") if not gateway_ready else None
    if not gateway_ready:
        LOG.warning("IBKR :4002 paper handshake unverified: %s", probe_reason)
    _persist_ibkr_health_status(
        adapter,
        gateway_ready=gateway_ready,
        tcp_reachable=tcp_ok,
        equity=eq_val if gateway_ready else None,
        account_id=verified_acct if gateway_ready else None,
        probe_error=probe_reason,
        probe_checked_at_utc=res.get("probe_checked_at_utc"),
        equity_is_usd=res.get("equity_is_usd", True) is True,
    )
    return tcp_ok


def midpoint_asof(
    data: Any,
    symbol: str,
    at: datetime,
    *,
    allow_rth_trade_fallback: bool = False,
    rth_quote_lookback_secs: int = 5,
) -> Decimal | None:
    """Return a strictly causal midpoint (or causal trade price fallback) at or before ``at``."""
    session = engine.classify_us_equity_session_et(int(at.timestamp() * 1e9))
    feed = DataFeed.BOATS if session == "OVERNIGHT" else DataFeed.SIP
    quote_lookback = rth_quote_lookback_secs if session == "RTH" else 60
    quotes = data.get_stock_quotes(
        StockQuotesRequest(
            symbol_or_symbols=symbol,
            start=at - timedelta(seconds=quote_lookback),
            end=at,
            limit=1,
            sort=Sort.DESC,
            feed=feed,
        )
    ).data.get(symbol, [])
    if quotes:
        quote = quotes[0]
        if (
            0 < quote.bid_price <= quote.ask_price
            and 0 <= (at - quote.timestamp).total_seconds() <= quote_lookback
        ):
            return (Decimal(str(quote.bid_price)) + Decimal(str(quote.ask_price))) / 2
    if (session != "RTH" or allow_rth_trade_fallback) and hasattr(data, "get_stock_trades"):
        trades = data.get_stock_trades(
            StockTradesRequest(
                symbol_or_symbols=symbol,
                start=at - timedelta(seconds=300),
                end=at,
                limit=1,
                sort=Sort.DESC,
                feed=feed,
            )
        ).data.get(symbol, [])
        if trades:
            trade = trades[0]
            if trade.price > 0 and 0 <= (at - trade.timestamp).total_seconds() <= 300:
                return Decimal(str(trade.price))
    return None


_DEFAULT_MARKOUT_MAX_FILLS_PER_LANE = 16
_MARKOUT_RETRY_COOLDOWN_SECS = 900


def _ensure_markout_attempts_table(conn: Any) -> None:
    """Track per-fill markout quote attempts so unquotable fills rotate out of the slice."""
    conn.execute(
        "CREATE TABLE IF NOT EXISTS paper_markout_attempts ("
        "account VARCHAR NOT NULL, execution_id VARCHAR NOT NULL, "
        "last_attempt_utc VARCHAR NOT NULL, attempts INTEGER NOT NULL, "
        "PRIMARY KEY (account, execution_id))"
    )


def refresh_markouts(
    lane: AlpacaPaperLane,
    data: Any,
    *,
    max_fills: int | None = _DEFAULT_MARKOUT_MAX_FILLS_PER_LANE,
    retry_cooldown_secs: int = _MARKOUT_RETRY_COOLDOWN_SECS,
) -> None:
    """Fill 60s markouts in a bounded, rotating slice of at most ``max_fills`` quote lookups.

    Never-attempted fills go first, newest-first; a fill whose quote lookup returned nothing is
    stamped in ``paper_markout_attempts`` and skipped for ``retry_cooldown_secs``, then retried
    oldest-attempt-first. Unquotable fills therefore cannot pin the slice and starve older
    pending fills, and a large NULL-markout backlog drains within the observer's lane deadline.
    """
    limit_sql = ""
    params: list[Any] = [lane.account, max(0, int(retry_cooldown_secs))]
    if max_fills is not None:
        limit_sql = " LIMIT ?"
        params.append(max(0, int(max_fills)))
    with open_bounded_duckdb(lane.duckdb_path) as conn:
        _ensure_markout_attempts_table(conn)
        pending = conn.execute(
            "SELECT f.execution_id,f.symbol,f.side,f.fill_price,CAST(f.ts_utc AS TIMESTAMPTZ) "
            "FROM paper_tca_fills f LEFT JOIN paper_markout_attempts a "
            "ON a.account = f.account AND a.execution_id = f.execution_id "
            "WHERE f.execution_id IS NOT NULL AND f.markout_60s_bps IS NULL "
            "AND f.account = ? "
            "AND CAST(f.ts_utc AS TIMESTAMPTZ) <= now()-INTERVAL '60 seconds' "
            "AND (a.last_attempt_utc IS NULL OR CAST(a.last_attempt_utc AS TIMESTAMPTZ) "
            "<= now() - to_seconds(CAST(? AS BIGINT))) "
            "ORDER BY (a.last_attempt_utc IS NOT NULL), "
            "CAST(a.last_attempt_utc AS TIMESTAMPTZ) ASC NULLS FIRST, "
            "CAST(f.ts_utc AS TIMESTAMPTZ) DESC" + limit_sql,
            params,
        ).fetchall()
    updates: list[tuple[Decimal, str, str]] = []
    attempted: list[tuple[str, str, str]] = []
    cycles = _mounted_observer_cycles(data)
    try:
        for eid, symbol, side, price, filled in pending:
            # The observer adapter divides the shrinking lane slice between connect and read.
            # Leave a short tail unused instead of starting a quote with almost no read time.
            # Unattempted fills remain eligible on the next rotation, without a cooldown.
            if any(c.remaining() < _RECONCILE_NEXT_FILL_MIN_HEADROOM_SECS for c in cycles):
                lane.counters["markout_refresh_deferrals"] = (
                    lane.counters.get("markout_refresh_deferrals", 0) + 1
                )
                LOG.info("Lane %s markout refresh deferred (insufficient headroom)", lane.account)
                break
            mid = midpoint_asof(data, symbol, filled + timedelta(seconds=60))
            attempted.append((lane.account, str(eid), datetime.now(UTC).isoformat()))
            if mid is not None:
                sign = 1 if side == "BUY" else -1
                updates.append((sign * (mid - price) / price * 10000, lane.account, eid))
    finally:
        if updates or attempted:
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                if updates:
                    conn.executemany(
                        "UPDATE paper_tca_fills SET markout_60s_bps=? "
                        "WHERE account=? AND execution_id=?",
                        updates,
                    )
                if attempted:
                    _ensure_markout_attempts_table(conn)
                    conn.executemany(
                        "INSERT INTO paper_markout_attempts "
                        "(account, execution_id, last_attempt_utc, attempts) VALUES (?, ?, ?, 1) "
                        "ON CONFLICT (account, execution_id) DO UPDATE SET "
                        "last_attempt_utc = EXCLUDED.last_attempt_utc, "
                        "attempts = paper_markout_attempts.attempts + 1",
                        attempted,
                    )


def _is_deferrable_markout_error(exc: BaseException) -> bool:
    """Only transient faults defer markouts: timeouts/transport, HTTP 429 and 5xx.

    Permanent 4xx (400/404/422) and auth (401/403) are never swallowed.
    """
    return _is_transient_reconcile_chain(exc)


def _refresh_markouts_best_effort(
    lane: AlpacaPaperLane,
    data: Any,
    lane_deadline: float | None,
) -> None:
    """Refresh markouts under the lane deadline; a transient markout fault never fails reconcile.

    Markouts are TCA enrichment, not fill attribution: a transient fault (timeout/transport,
    HTTP 429 or 5xx) is counted in ``markout_refresh_deferrals`` and the bounded partial progress
    already written is kept. Observer failure latches are snapshotted here, right before the
    refresh, so only a latch this refresh introduced is cleared. Any other error raises.
    """
    prior_observer_failures = _snapshot_observer_failures(lane.trading_client, data)
    try:
        with _clamp_observer_deadlines(lane_deadline, lane.trading_client, data):
            refresh_markouts(lane, data)
    except Exception as exc:
        if not _is_deferrable_markout_error(exc):
            raise
        _clear_handled_observer_failure(
            lane.trading_client,
            data,
            prior_failures=prior_observer_failures,
            exc=exc,
        )
        lane.counters["markout_refresh_deferrals"] = (
            lane.counters.get("markout_refresh_deferrals", 0) + 1
        )
        LOG.warning(
            "Lane %s markout refresh deferred (%s); reconcile outcome unchanged",
            lane.account,
            exc,
        )


def _is_synthetic_exit_cid(order_cid: str | None, base_id: str) -> bool:
    """Return True iff ``order_cid`` matches ``base_id`` or ``<base_id>-<int>``."""
    cid_str = str(order_cid or "")
    return cid_str == base_id or (
        cid_str.startswith(base_id + "-") and cid_str.removeprefix(base_id + "-").isdecimal()
    )


# Client order ids of orders test scripts place on a paper account outside the engine's ledger
# (``adr0040-flat-``/``adr0040-entry-``: the ADR-0040 E2E; ``noesis-e2e-``: the bracket harness)
# and of every order the engine sends. A test name is never an engine name.
_TEST_ORDER_CID_PREFIXES: tuple[str, ...] = TEST_ORDER_CLIENT_ID_PREFIXES
_ENGINE_CID_PREFIXES: tuple[str, ...] = ("noesis-", "exit-", "stop-", "regt-", "adopted-")
_TEST_ORDER_FILL_REASON = TEST_ORDER_FILL_RESOLUTION_REASONS[0]


def _is_test_order_cid(cid: Any) -> bool:
    return str(cid or "").startswith(_TEST_ORDER_CID_PREFIXES)


def _is_engine_named_cid(cid: Any) -> bool:
    return str(cid or "").startswith(_ENGINE_CID_PREFIXES) and not _is_test_order_cid(cid)


class _DecisionIdentity(NamedTuple):
    """Every decision row, any status: cids, order group ids, (decided, closed) per symbol."""

    cids: frozenset[str]
    groups: frozenset[str]
    spans: Mapping[str, tuple[tuple[datetime | None, datetime | None], ...]]


_NO_DECISION_IDENTITY = _DecisionIdentity(frozenset(), frozenset(), {})


def _load_decision_identity(conn: Any) -> _DecisionIdentity:
    """Read-only and DDL-free like ``_load_decision_group_owners``; a missing column reads NULL."""
    tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
    if "paper_entry_decisions" not in tables:
        return _NO_DECISION_IDENTITY
    cursor = conn.execute("SELECT * FROM paper_entry_decisions")
    names = [str(col[0]).lower() for col in cursor.description]
    rows = [dict(zip(names, raw, strict=True)) for raw in cursor.fetchall()]
    spans: dict[str, list[tuple[datetime | None, datetime | None]]] = {}
    for row in rows:
        spans.setdefault(str(row.get("symbol") or ""), []).append(
            (_normalize_utc_dt(row.get("decided_at")), _normalize_utc_dt(row.get("closed_at")))
        )
    return _DecisionIdentity(
        frozenset(str(r["client_order_id"]) for r in rows if r.get("client_order_id") is not None),
        frozenset(g for r in rows if (g := str(r.get("oto_group_id") or "").strip().lower())),
        {sym: tuple(v) for sym, v in spans.items()},
    )


def _load_test_order_groups(conn: Any, lane_account: str) -> set[str]:
    """The order group ids the lane's ``test_order_fill`` rows registered (DDL-free)."""
    tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
    if "paper_parked_fills" not in tables or "order_group_id" not in {
        str(c).lower() for c in conn.table("paper_parked_fills").columns
    }:
        return set()
    rows = conn.execute(
        "SELECT DISTINCT order_group_id FROM paper_parked_fills WHERE lane = ? "
        "AND resolution_reason = ? AND order_group_id IS NOT NULL",
        [lane_account, _TEST_ORDER_FILL_REASON],
    ).fetchall()
    return {key for (raw,) in rows if (key := str(raw or "").strip().lower())}


def _unowned_verdict(
    identity: _DecisionIdentity,
    test_groups: Collection[str],
    order: Any,
    *,
    fill_time: datetime | None,
    chain: _ExitContextReplacedChainUnproven | None = None,
) -> Literal["engine", "test", "foreign"]:
    """Whose order a fill no decision owns is: of ``order`` alone, or of the ``chain`` read.

    The engine's when a chain cid is a decision (any status) or engine-named, the group is a
    decision's ``oto_group_id``, or a link after the root is unnamed or unread while a decision
    on the symbol (any status, ``adopted-`` too) overlapped the chain: decided no later than the
    fill, not closed before the root was submitted (an unknown time overlaps), each within
    ``_EXIT_CONTEXT_CAUSAL_SKEW_SECS``: decision times come from the host clock, order and fill
    times from the broker's, as in the candidate walk. An adopted or
    pooled guard ratchets any resting exit-side stop, and the replacement gets a broker id, so
    such a link may be the engine's own. Else a test when a chain cid is test-named or the group
    was registered by a ``test_order_fill`` row (``''`` matches nothing). Else foreign.
    """
    chain_cids = (
        chain.chain_client_order_ids if chain else (getattr(order, "client_order_id", None),)
    )
    root_submitted_at = (
        chain.root_submitted_at
        if chain
        else _normalize_utc_dt(getattr(order, "submitted_at", None))
    )
    group_key = _order_group_key(order)
    named = [cid for cid in chain_cids if cid]
    skew = timedelta(seconds=_EXIT_CONTEXT_CAUSAL_SKEW_SECS)
    if any(cid in identity.cids or _is_engine_named_cid(cid) for cid in named) or (
        group_key and group_key in identity.groups
    ):
        return "engine"
    if any(not _is_test_order_cid(cid) for cid in chain_cids[1:]) and any(
        (decided is None or fill_time is None or decided <= fill_time + skew)
        and (closed is None or root_submitted_at is None or closed >= root_submitted_at - skew)
        for decided, closed in identity.spans.get(str(getattr(order, "symbol", "") or ""), ())
    ):
        return "engine"
    if any(_is_test_order_cid(cid) for cid in named) or (group_key and group_key in test_groups):
        return "test"
    return "foreign"


def _build_exit_context_tuple(
    *,
    lane: AlpacaPaperLane,
    order: Any,
    cid: str,
    data: Any,
    synthetic: bool,
    lock_attempts: int | None = None,
) -> tuple:
    """Resolve decision benchmark and causal arrival midpoint for an owned exit order."""
    if synthetic:
        with open_bounded_duckdb(
            lane.duckdb_path, read_only=True, lock_attempts=lock_attempts
        ) as db:
            ed_cols = {str(c).lower() for c in db.table("paper_entry_decisions").columns}
            if "initial_stop" in ed_cols:
                row = db.execute(
                    "SELECT coalesce(active_stop, initial_stop) "
                    "FROM paper_entry_decisions WHERE client_order_id=?",
                    [cid],
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT active_stop FROM paper_entry_decisions WHERE client_order_id=?",
                    [cid],
                ).fetchone()
        decision = row[0] if row else None
        ref_ts = order.submitted_at
    else:
        decision = order.stop_price
        filled_ts = getattr(order, "filled_at", None)
        ref_ts = filled_ts if isinstance(filled_ts, datetime) else order.submitted_at
    if decision is None or ref_ts is None or data is None:
        raise ValueError("Owned exit lacks a decision or arrival benchmark")
    session = engine.classify_us_equity_session_et(int(ref_ts.timestamp() * 1e9))
    mid = midpoint_asof(
        data,
        order.symbol,
        ref_ts,
        allow_rth_trade_fallback=True,
        rth_quote_lookback_secs=60,
    )
    side = "LONG" if order.side.value == "buy" else "SHORT"
    if mid is None:
        oid = str(getattr(order, "id", "") or "")
        ref_iso = ref_ts.isoformat() if isinstance(ref_ts, datetime) else str(ref_ts)
        LOG.warning(
            "Owned exit causal-quote deferral: order_id=%s symbol=%s ref_ts=%s "
            "synthetic=%s session=%s",
            oid,
            order.symbol,
            ref_iso,
            synthetic,
            session,
        )
        raise _OwnedExitAwaitsCausalQuote(
            "Owned exit awaits a causal quote at broker submission "
            f"(order_id={oid}, symbol={order.symbol}, ref_ts={ref_iso}, synthetic={synthetic})",
            ref_ts=ref_ts,
            context_without_arrival=_OwnedExitContext(
                (
                    order.symbol,
                    side,
                    Decimal(str(decision)),
                    None,
                    session,
                    "PROTECTIVE_EXIT",
                    Decimal(0),
                    None,
                    ref_ts,
                ),
                owner_cid=cid,
            ),
        )
    return _OwnedExitContext(
        (
            order.symbol,
            side,
            Decimal(str(decision)),
            mid,
            session,
            "PROTECTIVE_EXIT",
            Decimal(0),
            None,
            ref_ts,
        ),
        owner_cid=cid,
    )


class _OwnedExitAwaitsCausalQuote(ValueError):
    """An owned exit whose causal arrival quote the broker does not (yet) hold.

    A ``ValueError`` whose text is the one this deferral always had, so every caller that waits
    on it (``_is_deferrable_reconcile_error``) still does. It also carries the reference time
    the quote was asked at and the exit's context with the arrival left ``None``, for the one
    caller that may stop waiting: ``_missing_causal_quote_context``.
    """

    def __init__(
        self, message: str, *, ref_ts: Any, context_without_arrival: tuple[Any, ...]
    ) -> None:
        super().__init__(message)
        self.ref_ts = ref_ts
        self.context_without_arrival = context_without_arrival


class _OwnedExitContext(tuple):
    """An owned exit context that retains its owning decision's ``owner_cid``."""

    owner_cid: str
    is_repeg: bool = False

    def __new__(cls, ctx: Sequence[Any], *, owner_cid: str) -> _OwnedExitContext:
        inst = super().__new__(cls, ctx)
        inst.owner_cid = owner_cid
        return inst


class _OwnedExitMissingCausalQuoteContext(tuple):
    """An owned exit's context whose arrival price is ``None``: no causal quote after the grace.

    ``record_broker_fill`` writes such a fill with a NULL arrival price and NULL IS figures and
    ``causal_quote_status`` as its provenance. Shares, fill price and fees are exact.
    """

    causal_quote_status: str = MISSING_CAUSAL_QUOTE_AFTER_GRACE
    owner_cid: str | None = None
    is_repeg: bool = False

    def __new__(
        cls, ctx: Sequence[Any], *, owner_cid: str | None = None
    ) -> _OwnedExitMissingCausalQuoteContext:
        inst = super().__new__(cls, ctx)
        inst.owner_cid = owner_cid if owner_cid is not None else getattr(ctx, "owner_cid", None)
        return inst


# How long an owned exit may wait for its causal arrival quote before it is recorded without
# one. The causal trade fallback of ``midpoint_asof`` looks back this far, and it stays under the
# aggregator's 600 s cursor-stall threshold, so a symbol the broker never quoted (a quiet name at
# a session boundary) cannot stall a lane's cursor into a deployment blocker.
_OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS = 300.0


def _aggregator_inventory_inputs(
    inventory_checks: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The aggregator's ``(live_positions, live_positions_checked_at_utc)`` from one cycle.

    ``inventory_checks`` is what ``refresh_accounts`` filled (``{"positions",
    "checked_at_utc"}`` per checked lane). A lane without a read time is left out of the time map.
    """
    positions = {acct: check["positions"] for acct, check in inventory_checks.items()}
    checked_at = {
        acct: check["checked_at_utc"]
        for acct, check in inventory_checks.items()
        if check["checked_at_utc"] is not None
    }
    return positions, checked_at


def _aware_utc_or_none(value: Any) -> datetime | None:
    """``value`` (a datetime or ISO-8601 text) as aware UTC; ``None`` when it states no offset.

    Unlike ``_normalize_utc_dt`` a naive value is never assumed to be UTC (``tzinfo is None``
    and a ``tzinfo`` whose ``utcoffset`` is ``None`` are both naive).
    """
    parsed: datetime | None = None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    if parsed is None or parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.astimezone(UTC)


def _missing_causal_quote_context(
    exc: _OwnedExitAwaitsCausalQuote,
    *,
    now_utc: datetime | None,
    grace_secs: float,
) -> _OwnedExitMissingCausalQuoteContext | None:
    """The exit's context without an arrival once ``grace_secs`` have passed; ``None`` before.

    Inside the window the caller keeps waiting (it re-raises): the quote may only be late. Past
    it the fill is recorded with an honest NULL arrival. A quote from after the reference time
    is never used in its place, and the fill is never dropped: its shares belong in the ledger.
    A reference time that cannot be read, or that states no UTC offset, never ends the wait: a
    naive time read on the host's local clock could shift the window by hours. A naive
    ``now_utc`` is a caller error and raises.
    """
    ref_ts = _aware_utc_or_none(exc.ref_ts)
    if ref_ts is None:
        return None
    if now_utc is None:
        now = datetime.now(UTC)
    else:
        aware_now = _aware_utc_or_none(now_utc) if isinstance(now_utc, datetime) else None
        if aware_now is None:
            raise ValueError(f"now_utc must be a timezone-aware datetime, got {now_utc!r}")
        now = aware_now
    if (now - ref_ts).total_seconds() <= max(0.0, float(grace_secs)):
        return None
    return _OwnedExitMissingCausalQuoteContext(exc.context_without_arrival)


_DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS = 16
_DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER = 6
_DEFERRED_OWNER_CHAIN_LIMIT = 8
_EXIT_CONTEXT_CAUSAL_SKEW_SECS = 60.0
_DEFAULT_RECONCILE_MAX_LOOKUPS_PER_LANE = 32
_ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS = 12.0
_ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS = 3.5
_OBSERVER_RECONCILE_HEADROOM_SECS = 2.0
_LANE_RECONCILE_REQUEST_TIMEOUT_FRACTION = 1.0
_RECONCILE_NEXT_FILL_MIN_HEADROOM_SECS = 0.25
_RECONCILE_CATCHUP_MIN_HEADROOM_SECS = 0.75
_RECONCILE_LANE_ROTATION_FILENAME = ".reconcile_lane_rotation.json"


class _ExitContextDeferred:
    """Sentinel returned when exit_context hits bounds without proving non-ownership."""


class _ExitContextCapped:
    """Sentinel returned when candidate-parent fan-out hits the per-order lookup cap."""


class _ExitContextReplacesChainLimited:
    """Sentinel returned when a replaces-chain hits _DEFERRED_OWNER_CHAIN_LIMIT or cycles."""

    def __init__(self, *, hops: int, cyclic: bool = False) -> None:
        self.hops = hops
        self.cyclic = cyclic


class _ExitContextReplacesAncestorNotFound:
    """Sentinel returned when walking ``replaces`` hits a broker 404 on an ancestor order.

    Distinct from ``None`` (proven: no candidate parent matched): ownership was never tested
    because the replacement ancestry is gone at the broker.
    """

    def __init__(self, *, missing_order_id: str) -> None:
        self.missing_order_id = missing_order_id


class _ExitContextParentOrderNotFound:
    """Sentinel returned (opt-in) when a parent or candidate-parent lookup hit a broker 404.

    Only ``exit_context(..., return_parent_404_sentinel=True)`` returns it, and only where it
    would otherwise return ``None``: ownership could not be disproven because a parent the
    exit names, or a same-symbol candidate parent, is gone at the broker.
    """

    def __init__(self, *, missing_order_ids: Sequence[str]) -> None:
        self.missing_order_ids = tuple(missing_order_ids)


class _ExitContextReplacedChainUnproven:
    """Sentinel returned (with ``return_deferred_sentinel``) instead of a "not ours" ``None``.

    Every candidate was checked to the end and none owns the fill, yet the fill's OWN order is
    one hop of a replacement chain: it has ``replaces`` ancestry, or it was itself replaced (its
    own ``replaced_by``: a fill that came before the re-price). Such a fill is never silently
    written off. A re-priced candidate parent does not make a fill unproven: a candidate whose
    check finished without owning the fill is a "no" like any other, and a check that could
    not finish has its own sentinel (cap, deadline, budget, hop limit, cycle, 404). On a PAPER
    lane the adjudicator also gets it for an order outside any chain when a candidate's
    ``replaced_by`` successor lists the fill but is not a member of that candidate's chain.

    On a PAPER lane it also carries what ``_unowned_verdict`` reads: the chain's client order
    ids (root first, ``None`` for a link not read) and the root's submission time. ``complete``
    is True only when the chain was read to its root and its head and every candidate check
    finished (no cap, no inconclusive successor); only then may the adjudicator write it off.
    """

    def __init__(
        self,
        *,
        replaces_order_ids: Sequence[str],
        replaced_by_order_id: str | None = None,
        chain_client_order_ids: Sequence[str | None] = (),
        root_submitted_at: datetime | None = None,
        complete: bool = False,
    ) -> None:
        self.replaces_order_ids = tuple(replaces_order_ids)
        self.replaced_by_order_id = replaced_by_order_id
        self.chain_client_order_ids = tuple(chain_client_order_ids)
        self.root_submitted_at = root_submitted_at
        self.complete = complete

    @property
    def root_cid(self) -> str | None:
        return self.chain_client_order_ids[0] if self.chain_client_order_ids else None

    def detail(self) -> str:
        return (
            f"replaces={','.join(self.replaces_order_ids)};"
            f"replaced_by={self.replaced_by_order_id or ''}"
        )


class _ExitContextTestOrder(_ExitContextReplacedChainUnproven):
    """Sentinel (``return_deferred_sentinel``, PAPER): a client order id of the fill's chain is a
    test script's (``_TEST_ORDER_CID_PREFIXES``). No candidate parent was tried. The caller's
    ``_unowned_verdict`` makes it a counted test-order row; any other verdict keeps it an
    unproven chain (this class is one), so it never reads as "not ours".
    """


class _OwnedEntryRepegContext(tuple):
    """An entry decision context proven through a ``replaces`` chain or pyramid add.

    ``replace_order_by_id`` gives the replacement a broker-assigned UUID ``client_order_id``,
    so the fill's own order cid is not the decision key. ``owner_cid`` names the decision the
    chain leads back to, so the breaker-override tag is read from the owning decision.
    """

    owner_cid: str
    is_repeg: bool

    def __new__(
        cls, ctx: Sequence[Any], *, owner_cid: str, is_repeg: bool = True
    ) -> _OwnedEntryRepegContext:
        inst = super().__new__(cls, ctx)
        inst.owner_cid = owner_cid
        inst.is_repeg = is_repeg
        return inst


_EXIT_CONTEXT_DEFERRED = _ExitContextDeferred()
_EXIT_CONTEXT_CAPPED = _ExitContextCapped()
_HARNESS_STOP_UNMATCHED = object()
_REPLACES_LOOKUP_DEFERRED = object()
_LAST_RECONCILE_OUTCOME: dict[int, tuple[weakref.ref[AlpacaPaperLane], dict[str, Any]]] = {}
_TRANSIENT_OBSERVER_TRANSPORT_ERROR_NAMES = frozenset(
    {
        "Timeout",
        "ConnectTimeout",
        "ReadTimeout",
        "ConnectionError",
        "ProxyError",
        "RetryError",
    }
)


def _set_last_reconcile_outcome(lane: AlpacaPaperLane, outcome: dict[str, Any]) -> None:
    """Record the latest reconcile outcome for ``lane`` without requiring hashability."""
    lane_id = id(lane)

    def _cleanup(ref: weakref.ref[AlpacaPaperLane], key: int = lane_id) -> None:
        entry = _LAST_RECONCILE_OUTCOME.get(key)
        if entry is not None and entry[0] is ref:
            _LAST_RECONCILE_OUTCOME.pop(key, None)

    _LAST_RECONCILE_OUTCOME[lane_id] = (weakref.ref(lane, _cleanup), outcome)


def _clear_last_reconcile_outcome(lane: AlpacaPaperLane) -> None:
    """Clear any recorded reconcile outcome for ``lane``."""
    lane_id = id(lane)
    entry = _LAST_RECONCILE_OUTCOME.get(lane_id)
    if entry is not None and entry[0]() is lane:
        _LAST_RECONCILE_OUTCOME.pop(lane_id, None)


def last_reconcile_outcome(lane: AlpacaPaperLane) -> dict[str, Any] | None:
    """Return the latest ``reconcile_fills`` completion/deferral status for ``lane``."""
    entry = _LAST_RECONCILE_OUTCOME.get(id(lane))
    if entry is None or entry[0]() is not lane:
        return None
    return dict(entry[1])


def _reconcile_blocks_markout_refresh(lane: AlpacaPaperLane) -> bool:
    """Return True only when the latest reconcile deferred or left backlog this cycle.

    Unresolved historical parked fills keep ``reconcile_status=FAILING`` but must never starve
    markout refresh of fresh, already-attributed fills (Item 665 Bug 9).
    """
    outcome = last_reconcile_outcome(lane)
    if outcome is None:
        return False
    return bool(
        outcome.get("deferred")
        or outcome.get("zero_progress_deferral")
        or outcome.get("backlog_remaining")
    )


def _http_status_code(exc: BaseException) -> int | None:
    """Return the HTTP status code attached to an alpaca-py or observer request error."""
    if isinstance(exc, APIError):
        code = getattr(exc, "status_code", None)
        return int(code) if isinstance(code, int) else None
    if isinstance(exc, ObserverRequestException):
        code = getattr(getattr(exc, "response", None), "status_code", None)
        return int(code) if isinstance(code, int) else None
    return None


def _is_http_404_error(exc: BaseException) -> bool:
    """Return True when ``exc`` is an HTTP 404 with zero conflicting/permanent inner causes."""
    if _http_status_code(exc) != 404:
        return False
    for node in _iter_exception_chain(exc):
        if node is exc:
            continue
        node_code = _http_exc_status_code(node)
        if node_code is not None and node_code != 404:
            return False
        if node_code is None and _is_non_transient_node(node):
            return False
    return True


def _is_fail_closed_auth_error(exc: BaseException) -> bool:
    """Return True for HTTP 401/403 anywhere in ``exc``'s explicit cause chain."""
    return any(_http_exc_status_code(node) in {401, 403} for node in _iter_exception_chain(exc))


def _has_permanent_reconcile_cause(exc: BaseException) -> bool:
    """Return True if ``exc`` or its explicit cause/arg/reason chain holds a permanent failure."""
    return _has_non_transient_cause(exc)


def _is_reconcile_timeout_error(exc: BaseException) -> bool:
    """Return True only for pure observer/requests/urllib3 timeouts (no HTTP status/cause)."""
    return _is_pure_timeout_chain(exc)


def _is_transient_reconcile_chain(exc: BaseException) -> bool:
    """Return True iff ``exc`` has a transient transport/API chain and 0 permanent causes."""
    if _has_permanent_reconcile_cause(exc):
        return False
    return any(_is_genuine_transient_node(node) for node in _iter_exception_chain(exc))


def _is_transient_reconcile_observer_error(exc: ObserverRequestException) -> bool:
    """Return True for transient observer transport failures (Timeout/Connection/429/5xx).

    Auth failures (401/403), 4xx client errors, excluded transport errors (SSLError,
    ChunkedEncodingError, ContentDecodingError, ProtocolError, NewConnectionError,
    NameResolutionError), and non-transport request errors (JSONDecodeError, InvalidURL, etc.)
    stay strictly fail-closed.
    """
    return _is_transient_reconcile_chain(exc)


def _is_deferrable_reconcile_error(exc: BaseException) -> bool:
    """Return True when a best-effort reconcile fault may defer without aborting observe."""
    if _is_fail_closed_auth_error(exc):
        return False
    if type(exc) in (ValueError, _OwnedExitAwaitsCausalQuote):
        return (
            isinstance(exc, _OwnedExitAwaitsCausalQuote)
            or "Owned exit awaits a causal quote" in str(exc)
        ) and not any(node is not exc for node in _iter_exception_chain(exc))
    return _is_transient_reconcile_chain(exc)


def _mounted_observer_cycles(*clients: Any) -> list[Any]:
    """Return distinct mounted ``ObserverCycle`` instances attached to ``clients``."""
    cycles: list[Any] = []
    seen: set[int] = set()
    for client in clients:
        session = getattr(client, "_session", None)
        adapters = getattr(session, "adapters", None)
        if not isinstance(adapters, dict):
            continue
        for adapter in adapters.values():
            cycle = getattr(adapter, "cycle", None)
            if cycle is not None and id(cycle) not in seen:
                seen.add(id(cycle))
                cycles.append(cycle)
    return cycles


def _bounded_reconcile_deadline(
    reconcile_timeout_secs: float | None,
    *clients: Any,
    headroom_secs: float = _OBSERVER_RECONCILE_HEADROOM_SECS,
) -> float | None:
    """Compute a monotonic reconcile deadline with headroom before any ObserverCycle cutoff."""
    if reconcile_timeout_secs is None:
        return None
    mono_now = time.monotonic()
    deadline = mono_now + max(0.2, float(reconcile_timeout_secs))
    cycle_deadlines = [
        float(cycle_deadline)
        for cycle in _mounted_observer_cycles(*clients)
        if isinstance((cycle_deadline := getattr(cycle, "deadline", None)), (int, float))
    ]
    if cycle_deadlines:
        deadline = min(deadline, max(mono_now, min(cycle_deadlines) - headroom_secs))
    return deadline


def _lane_reconcile_deadline(
    overall_deadline_mono: float | None,
    *,
    remaining_lanes: int,
    now_mono: float | None = None,
) -> float | None:
    """Allocate a fair per-lane deadline slice so early lanes cannot starve later lanes."""
    if overall_deadline_mono is None:
        return None
    now = time.monotonic() if now_mono is None else now_mono
    remaining_budget = max(0.0, overall_deadline_mono - now)
    if remaining_lanes <= 1:
        return overall_deadline_mono
    return now + (remaining_budget / remaining_lanes)


def _consume_reconcile_rotation_index(
    manifest_dir: Path,
    lane_count: int,
    *,
    explicit_index: int | None = None,
) -> int:
    """Return the deterministic round-robin starting lane index and persist the next offset."""
    if lane_count <= 1:
        return 0
    if explicit_index is not None:
        return int(explicit_index) % lane_count
    state_path = manifest_dir / _RECONCILE_LANE_ROTATION_FILENAME
    current = 0
    if state_path.is_file():
        prev = _read_json_dict(state_path)
        raw_idx = prev.get("next_start_index")
        if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) and raw_idx >= 0:
            current = raw_idx % lane_count
    next_idx = (current + 1) % lane_count
    with contextlib.suppress(OSError):
        manifest_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(
            state_path,
            {
                "schema_version": "tier0.reconcile-lane-rotation.v1",
                "last_start_index": current,
                "next_start_index": next_idx,
                "lane_count": lane_count,
                "updated_at_utc": datetime.now(UTC).isoformat(),
            },
        )
    return current


def _snapshot_observer_failures(*clients: Any) -> dict[int, tuple[Any, Any]]:
    """Capture ``(cycle, prior_failure)`` for every mounted ObserverCycle on ``clients``."""
    return {
        id(cycle): (cycle, getattr(cycle, "failure", None))
        for cycle in _mounted_observer_cycles(*clients)
    }


@contextlib.contextmanager
def _clamp_observer_deadlines(
    deadline_mono: float | None,
    *clients: Any,
) -> Generator[None]:
    """Temporarily clamp ObserverCycle deadlines & per-request caps to ``<= deadline_mono``."""
    if deadline_mono is None:
        yield
        return
    mono_now = time.monotonic()
    slice_secs = max(0.0, deadline_mono - mono_now)
    if slice_secs > 0.0:
        req_cap = min(
            2.0,
            max(0.02, slice_secs * _LANE_RECONCILE_REQUEST_TIMEOUT_FRACTION),
        )
    else:
        req_cap = 0.02
    saved: list[tuple[Any, float, float | None]] = []
    for cycle in _mounted_observer_cycles(*clients):
        prior_deadline = getattr(cycle, "deadline", None)
        prior_cap = getattr(cycle, "request_timeout_cap", None)
        if isinstance(prior_deadline, (int, float)):
            saved.append(
                (
                    cycle,
                    float(prior_deadline),
                    float(prior_cap)
                    if isinstance(prior_cap, (int, float)) and not isinstance(prior_cap, bool)
                    else None,
                )
            )
            cycle.deadline = min(float(prior_deadline), deadline_mono)
            eff_cap = (
                min(float(prior_cap), req_cap)
                if isinstance(prior_cap, (int, float))
                and not isinstance(prior_cap, bool)
                and prior_cap > 0
                else req_cap
            )
            cycle.request_timeout_cap = eff_cap
    try:
        yield
    finally:
        for cycle, prior_deadline, prior_cap in saved:
            cycle.deadline = prior_deadline
            cycle.request_timeout_cap = prior_cap


def _clear_handled_observer_failure(
    *clients: Any,
    prior_failures: dict[int, tuple[Any, Any]] | None = None,
    exc: BaseException | None = None,
) -> None:
    """Clear mounted ObserverCycle failure latches introduced inside a handled reconcile block.

    When ``prior_failures`` is supplied, only cycles whose ``failure`` was ``None`` before the
    best-effort block are cleared (and never if the latched error is a fail-closed 401/403);
    any pre-existing failure latch stays intact. Without ``prior_failures``, falls back to
    exact identity matching against ``exc``.
    """
    if prior_failures is not None:
        for cycle, prior_failure in prior_failures.values():
            latched = getattr(cycle, "failure", None)
            if (
                prior_failure is None
                and latched is not None
                and not _is_fail_closed_auth_error(latched)
            ):
                cycle.failure = None
        return
    if exc is None:
        return
    for cycle in _mounted_observer_cycles(*clients):
        if getattr(cycle, "failure", None) is exc:
            cycle.failure = None


def _normalize_utc_dt(value: Any) -> datetime | None:
    """Return a timezone-aware UTC datetime from a datetime or ISO-8601 string."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        raw = value.strip()
        if raw:
            try:
                dt = datetime.fromisoformat(raw)
                return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
            except ValueError:
                return None
    return None


def _resolve_order_ref_ts(
    order: Any,
    *,
    ancestor: Any | None = None,
    fallback_ts: datetime | None = None,
) -> datetime | None:
    """Return the causal reference timestamp for an exit order."""
    candidates: tuple[Any, ...] = (
        getattr(ancestor, "submitted_at", None) if ancestor is not None else None,
        getattr(ancestor, "created_at", None) if ancestor is not None else None,
        getattr(order, "submitted_at", None),
        getattr(order, "created_at", None),
        getattr(order, "filled_at", None),
        fallback_ts,
    )
    for raw in candidates:
        dt = _normalize_utc_dt(raw)
        if dt is not None:
            return dt
    return None


def _order_ref_value(raw: Any) -> str | None:
    """Return a broker order id reference (``replaces`` / ``replaced_by``) or ``None``."""
    if isinstance(raw, (str, uuid.UUID)) and str(raw).strip():
        return str(raw).strip()
    return None


def _replaced_chain_unproven_net(order: Any) -> _ExitContextReplacedChainUnproven | None:
    """The unproven sentinel for an order that is one hop of a replacement chain, else ``None``.

    The safety net under every "not ours" verdict: an order that replaces another (``replaces``)
    or was itself replaced (``replaced_by``, e.g. it filled partly and was then re-priced) is
    never written off while its ownership is unproven.
    """
    replaces = _order_ref_value(getattr(order, "replaces", None))
    replaced_by = _order_ref_value(getattr(order, "replaced_by", None))
    if replaces is None and replaced_by is None:
        return None
    return _ExitContextReplacedChainUnproven(
        replaces_order_ids=[replaces] if replaces is not None else [],
        replaced_by_order_id=replaced_by,
    )


@overload
def exit_context(
    lane: AlpacaPaperLane,
    order: Any,
    decisions: dict,
    data: Any,
    *,
    parent_cache: dict[str, Any] | None = None,
    max_lookups: int | None = _DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS,
    max_candidate_lookups: int | None = None,
    max_replaces_hops: int | None = _DEFERRED_OWNER_CHAIN_LIMIT,
    order_ref_ts: datetime | None = None,
    deadline_mono: float | None = None,
    lookup_budget: list[int] | None = None,
    causal_dropped_out: list[int] | None = None,
    mutate_counters: bool = True,
    group_owners: Mapping[str, str] | None = None,
    duckdb_lock_attempts: int | None = None,
    return_deferred_sentinel: Literal[False] = False,
    return_parent_404_sentinel: Literal[False] = False,
) -> tuple | None: ...


@overload
def exit_context(
    lane: AlpacaPaperLane,
    order: Any,
    decisions: dict,
    data: Any,
    *,
    parent_cache: dict[str, Any] | None = None,
    max_lookups: int | None = _DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS,
    max_candidate_lookups: int | None = None,
    max_replaces_hops: int | None = _DEFERRED_OWNER_CHAIN_LIMIT,
    order_ref_ts: datetime | None = None,
    deadline_mono: float | None = None,
    lookup_budget: list[int] | None = None,
    causal_dropped_out: list[int] | None = None,
    mutate_counters: bool = True,
    group_owners: Mapping[str, str] | None = None,
    duckdb_lock_attempts: int | None = None,
    return_deferred_sentinel: Literal[True],
    return_parent_404_sentinel: bool = False,
) -> (
    tuple
    | _ExitContextDeferred
    | _ExitContextCapped
    | _ExitContextReplacesChainLimited
    | _ExitContextReplacesAncestorNotFound
    | _ExitContextParentOrderNotFound
    | _ExitContextReplacedChainUnproven
    | None
): ...


def exit_context(
    lane: AlpacaPaperLane,
    order: Any,
    decisions: dict,
    data: Any,
    *,
    parent_cache: dict[str, Any] | None = None,
    max_lookups: int | None = _DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS,
    max_candidate_lookups: int | None = None,
    max_replaces_hops: int | None = _DEFERRED_OWNER_CHAIN_LIMIT,
    order_ref_ts: datetime | None = None,
    deadline_mono: float | None = None,
    lookup_budget: list[int] | None = None,
    causal_dropped_out: list[int] | None = None,
    mutate_counters: bool = True,
    group_owners: Mapping[str, str] | None = None,
    duckdb_lock_attempts: int | None = None,
    return_deferred_sentinel: bool = False,
    return_parent_404_sentinel: bool = False,
) -> (
    tuple
    | _ExitContextDeferred
    | _ExitContextCapped
    | _ExitContextReplacesChainLimited
    | _ExitContextReplacesAncestorNotFound
    | _ExitContextParentOrderNotFound
    | _ExitContextReplacedChainUnproven
    | None
):
    """Prove exit ownership by its parent or replacement ancestry before attributing a fill.

    With ``return_deferred_sentinel=True`` and ``return_parent_404_sentinel=True`` (the parked-fill
    adjudicator and ``reconcile_fills``), a broker 404 on a parent the exit names, on a candidate
    parent (a fresh 404 or a memoized ``None`` in ``parent_cache``) or on a candidate's
    ``replaced_by`` successor is remembered; the remaining candidates are still tried, and only
    the final "no parent matched" ``None`` becomes ``_ExitContextParentOrderNotFound``. With
    ``return_deferred_sentinel=True`` that final ``None`` instead becomes
    ``_ExitContextReplacedChainUnproven`` when the fill's OWN order is one hop of a replacement
    chain (``replaces`` ancestry, or its own ``replaced_by``), also when the symbol has no
    decision at all. A re-priced candidate whose check finished without owning the fill is a
    plain "no"; a check that could not finish returns its own sentinel.

    ``mutate_counters=False`` (the adjudicator's dry run) leaves ``lane.counters`` untouched; the
    owned-exit benchmark read always opens DuckDB read-only.

    ``group_owners`` (``_load_decision_group_owners``: broker order group id -> decision client
    order id) attributes a native stop leg at no broker lookup: the entry of an OTO order, every
    replacement of it and every stop leg (resized or renamed ones too) carry one ``group_id``. A
    fill is owned through it only when its order's group is in the map, the decision is on the
    order's symbol, the sides oppose (a LONG decision with a sell, a SHORT decision with a buy),
    the order's ``group_role`` is ``stop_loss`` and the decision was not made later than the
    order's own reference time plus the causal skew the candidate walk allows. Anything else
    falls through to the walk below unchanged: a miss in the map never means "not ours".

    Both the group shortcut and the drop of same-side candidates before any lookup (a decision
    whose entry side equals the fill order's side can never be the entry that fill exits) apply
    on a PAPER lane only; on a LIVE lane every candidate is looked up as before.

    Alpaca gives a replaced order a random UUID ``client_order_id``, so ownership is also proven
    through ``replaces`` ancestry: a fill whose chain reaches an entry decision with the same
    symbol and entry side is that entry's repeg (returned as ``_OwnedEntryRepegContext``), and an
    ``exit-<id>`` / ``stop-<id>-<hex>`` exit whose named parent is a repegged entry walks the
    parent's chain to the owning decision. The exit's own ``replaces`` ancestors' client order
    ids are honored too, so a re-priced ``exit-<parent>`` / ``stop-<parent>-<hex>`` exit still
    names its parent, and the order that replaced the fill's own order (``replaced_by``) counts
    as the same leg at no lookup. A candidate parent only qualifies when its side is the entry
    side of its decision (LONG buys, SHORT sells) and the opposite of the fill's side.

    A candidate parent that was replaced (an OTO entry re-price) and does not own the fill on its
    root is followed forward through ``replaced_by`` only when ``max_candidate_lookups`` is
    ``None`` (the adjudicator); every successor must be a member of the parent's chain. Under the
    per-order candidate cap (``reconcile_fills``) the root alone is judged, at the two lookups
    any candidate costs: the broker lists an OTO stop leg on the replaced root as well as on its
    replacement. Every walk shares one hop counter (``max_replaces_hops`` bounds the sum) and
    the cycle, budget, deadline and 404 guards. Fetched ``replaces`` ancestors are memoized in
    ``parent_cache`` (``order:<id>``, 404 as ``None``) and nested parents/successors as
    ``id:<id>``, so one run never re-fetches the same order.

    In sentinel mode on a PAPER lane the fill's own chain feeds the caller's ``_unowned_verdict``:
    it is read to its root even with no decision on the symbol, and uncapped also to its head
    (in place of the free hop; a 404 is a missing parent, a non-member leaves it incomplete). A
    test-named chain returns ``_ExitContextTestOrder`` before any candidate is tried.
    ``duckdb_lock_attempts`` bounds the benchmark read of a synthetic exit.
    """
    broker = lane.trading_client
    # Fail closed: the group shortcut and the pre-lookup side filter need a lane that positively
    # says PAPER; a LIVE lane (real money) keeps the behaviour it had.
    paper_lane = getattr(lane, "environment", None) == "PAPER"
    order_replaced_by = _order_ref_value(getattr(order, "replaced_by", None))
    parents = [cid for cid, ctx in decisions.items() if ctx[0] == order.symbol]
    chain_verdict = return_deferred_sentinel and paper_lane
    if not parents and not (chain_verdict and _replaced_chain_unproven_net(order) is not None):
        # No same-symbol decision to test against. That is "not ours" only for an order outside
        # any replacement chain: a re-priced order (``replaces``) or one that was itself
        # replaced (``replaced_by``) stays unproven; with ``chain_verdict`` it is read below.
        return _replaced_chain_unproven_net(order) if return_deferred_sentinel else None
    strict_parent_404 = return_deferred_sentinel and return_parent_404_sentinel
    missing_parent_ids: list[str] = []
    # P2-11: a candidate's non-member successor lists the fill; the own chain's head was not read.
    membership_inconclusive = own_chain_incomplete = False

    def _note_missing_parent(ref: str) -> None:
        if strict_parent_404 and ref not in missing_parent_ids:
            missing_parent_ids.append(ref)

    lookups_used = 0
    # One hop counter shared by every ``replaces`` / ``replaced_by`` walk of this call (the
    # fill's own chain, a named parent's chain and every candidate parent's successors).
    hops_used = 0
    deferred: _ExitContextDeferred | None = (
        _EXIT_CONTEXT_DEFERRED if return_deferred_sentinel else None
    )

    def _can_lookup() -> bool:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return False
        if max_lookups is not None and lookups_used >= max_lookups:
            return False
        return not (lookup_budget is not None and lookup_budget[0] <= 0)

    def _consume_lookup() -> None:
        nonlocal lookups_used
        lookups_used += 1
        if lookup_budget is not None:
            lookup_budget[0] -= 1

    def _side_value(obj: Any) -> str:
        raw = getattr(obj, "side", None)
        return str(getattr(raw, "value", raw) or "").strip().lower()

    def _decision_entry_side(cid: Any) -> str | None:
        """The broker order side an entry of decision ``cid`` has: LONG buys, SHORT sells.

        ``None`` when the decision carries no side element or a side that is neither.
        """
        ctx = decisions[cid]
        dec_side = str(ctx[1] or "").strip().upper() if len(ctx) > 1 else ""
        return {"LONG": "buy", "SHORT": "sell"}.get(dec_side)

    def _hop_limited(*, cyclic: bool) -> Any:
        """The sentinel (or non-sentinel stop) for a cyclic or hop-capped chain walk."""
        if return_deferred_sentinel:
            return _ExitContextReplacesChainLimited(hops=hops_used, cyclic=cyclic)
        if cyclic:
            raise ValueError("Cyclic paper order replacement chain")
        return None

    order_side = _side_value(order)

    def _causal_cutoff(ref_ts: datetime | None) -> datetime | None:
        """The latest decision time an order with reference time ``ref_ts`` can exit."""
        if ref_ts is None:
            return None
        return ref_ts + timedelta(seconds=_EXIT_CONTEXT_CAUSAL_SKEW_SECS)

    def _decided_after(cid: Any, cutoff: datetime | None) -> bool:
        """The causal clock guard: whether decision ``cid`` was decided later than ``cutoff``.

        ``False`` without a cutoff or for a decision tuple that carries no decision time.
        """
        ctx = decisions[cid]
        if cutoff is None or len(ctx) < 9:
            return False
        decided_dt = _normalize_utc_dt(ctx[-1])
        return decided_dt is not None and decided_dt > cutoff

    def _fetch_replaced_ancestor(ref: str) -> Any:
        """Return the ``replaces`` ancestor, ``None`` on a (memoized) 404, or the deferred mark."""
        cache_key = f"order:{ref}"
        if parent_cache is not None and cache_key in parent_cache:
            return parent_cache[cache_key]
        if not _can_lookup():
            return _REPLACES_LOOKUP_DEFERRED
        _consume_lookup()
        try:
            fetched = broker.get_order_by_id(ref)
        except (APIError, ObserverRequestException) as exc:
            if not _is_http_404_error(exc):
                raise
            fetched = None
        if parent_cache is not None:
            parent_cache[cache_key] = fetched
        return fetched

    def _walk_replaces(
        start: Any, match: Callable[[Any], Any], visited: list[Any] | None = None
    ) -> tuple[Literal["match", "root", "stop"], Any]:
        """Walk ``start.replaces`` under the shared hop counter and the shared guards.

        Returns ``("match", hit)`` once ``match(ancestor)`` is not ``None``, ``("root", root)``
        when the chain ends unmatched, or ``("stop", sentinel_or_none)`` on a cycle, hop cap,
        exhausted budget/deadline or ancestor 404. Every fetched ancestor is appended to
        ``visited`` (nearest first) when given.
        """
        nonlocal hops_used
        seen: set[str] = set()
        node = start
        while (ref := _order_ref_value(getattr(node, "replaces", None))) is not None:
            if str(node.id) in seen:
                return "stop", _hop_limited(cyclic=True)
            if max_replaces_hops is not None and hops_used >= max_replaces_hops:
                return "stop", _hop_limited(cyclic=False)
            seen.add(str(node.id))
            hops_used += 1
            fetched = _fetch_replaced_ancestor(ref)
            if fetched is _REPLACES_LOOKUP_DEFERRED:
                return "stop", deferred
            if fetched is None:
                if return_deferred_sentinel:
                    return "stop", _ExitContextReplacesAncestorNotFound(missing_order_id=ref)
                return "stop", None
            node = fetched
            if visited is not None:
                visited.append(node)
            hit = match(node)
            if hit is not None:
                return "match", hit
        return "root", node

    def _replaced_entry_context(node: Any) -> _OwnedEntryRepegContext | None:
        """Match an entry decision reached through ``order``'s own ``replaces`` chain."""
        cid = str(getattr(node, "client_order_id", "") or "")
        ctx = decisions.get(cid)
        if ctx is None or ctx[0] != order.symbol:
            return None
        expected = _decision_entry_side(cid)
        if expected is None or order_side != expected or _side_value(node) != expected:
            return None
        return _OwnedEntryRepegContext(ctx, owner_cid=cid)

    parent_owner_memo: dict[str, Any] = {}

    def _exit_parent_owner_cid(parent_ord: Any) -> Any:
        """Return the decision cid owning ``parent_ord`` (directly or via its ``replaces``).

        ``None`` when nothing matched (or a non-sentinel walk stopped); otherwise the cid, or the
        walk's sentinel (cycle/hop cap/deferred/ancestor 404) for the caller to return. The
        parent side must be a real entry side that agrees with the owning decision's side
        (``LONG`` <-> ``buy``, ``SHORT`` <-> ``sell``) and oppose the exit's side. One parent is
        walked at most once per call.
        """
        memo_key = str(getattr(parent_ord, "id", "") or "")
        if memo_key and memo_key in parent_owner_memo:
            return parent_owner_memo[memo_key]
        parent_side = _side_value(parent_ord)
        if parent_side not in {"buy", "sell"} or parent_side == order_side:
            return None

        def _owner(node: Any) -> str | None:
            cid = getattr(node, "client_order_id", None)
            if cid not in decisions or decisions[cid][0] != order.symbol:
                return None
            if _decision_entry_side(cid) == parent_side and _side_value(node) == parent_side:
                return str(cid)
            return None

        result: Any = _owner(parent_ord)
        if result is None:
            kind, walked = _walk_replaces(parent_ord, _owner)
            if kind == "match" or (kind == "stop" and walked is not None):
                result = walked
        if memo_key:
            parent_owner_memo[memo_key] = result
        return result

    def _fetch_nested_parent(ref: str) -> Any:
        """Return the nested parent order, ``None`` on a (memoized) 404, or the deferred mark."""
        cache_key = f"id:{ref}"
        if parent_cache is not None and cache_key in parent_cache:
            return parent_cache[cache_key]
        if not _can_lookup():
            return _REPLACES_LOOKUP_DEFERRED
        _consume_lookup()
        try:
            fetched = broker.get_order_by_id(ref, GetOrderByIdRequest(nested=True))
        except (APIError, ObserverRequestException) as exc:
            if not _is_http_404_error(exc):
                raise
            fetched = None
        if parent_cache is not None:
            parent_cache[cache_key] = fetched
        return fetched

    def _same_side_parent_owner_cid(parent_ord: Any) -> Any:
        """Return the decision cid owning ``parent_ord`` for a same-side pyramid add."""
        parent_side = _side_value(parent_ord)
        if parent_side not in {"buy", "sell"} or parent_side != order_side:
            return None

        def _owner(node: Any) -> str | None:
            cid = getattr(node, "client_order_id", None)
            if cid not in decisions or decisions[cid][0] != order.symbol:
                return None
            if _decision_entry_side(cid) == parent_side and _side_value(node) == parent_side:
                return str(cid)
            return None

        result: Any = _owner(parent_ord)
        if result is None:
            kind, walked = _walk_replaces(parent_ord, _owner)
            if kind == "match" or (kind == "stop" and walked is not None):
                result = walked
        return result

    def _resolve_pyramid_add_cid(cid_to_parse: str | None) -> Any:
        """Resolve a house-money pyramid add ``noesis-pyr-<parent_stem>-<8hex>`` to its entry."""
        parsed = _parse_pyramid_add_parent_ref(cid_to_parse)
        if parsed is None:
            return _HARNESS_STOP_UNMATCHED
        ref_kind, ref_val = parsed
        if ref_kind == "decision_cid":
            if ref_val not in decisions or decisions[ref_val][0] != order.symbol:
                return _HARNESS_STOP_UNMATCHED
            if _decision_entry_side(ref_val) != order_side:
                return _HARNESS_STOP_UNMATCHED
            return _OwnedEntryRepegContext(decisions[ref_val], owner_cid=ref_val, is_repeg=False)
        parent_ord = _fetch_nested_parent(str(ref_val))
        if parent_ord is _REPLACES_LOOKUP_DEFERRED:
            return deferred
        if parent_ord is None:
            _note_missing_parent(str(ref_val))
            return _HARNESS_STOP_UNMATCHED
        owner = _same_side_parent_owner_cid(parent_ord)
        if isinstance(owner, str):
            return _OwnedEntryRepegContext(decisions[owner], owner_cid=owner, is_repeg=False)
        if owner is not None:
            return owner
        return _HARNESS_STOP_UNMATCHED

    def _resolve_harness_stop_cid(cid_to_parse: str | None) -> Any:
        parsed = _parse_harness_stop_parent_ref(cid_to_parse)
        if parsed is None:
            return _HARNESS_STOP_UNMATCHED
        ref_kind, ref_val = parsed
        use_synthetic = getattr(order, "stop_price", None) is None
        if ref_kind == "decision_cid":
            if ref_val not in decisions or decisions[ref_val][0] != order.symbol:
                return _HARNESS_STOP_UNMATCHED
            dec_side = str(decisions[ref_val][1] or "").strip().upper()
            if not (
                (dec_side == "LONG" and order_side == "sell")
                or (dec_side == "SHORT" and order_side == "buy")
            ):
                return _HARNESS_STOP_UNMATCHED
            return _build_exit_context_tuple(
                lane=lane,
                order=order,
                cid=ref_val,
                data=data,
                synthetic=use_synthetic,
                lock_attempts=duckdb_lock_attempts,
            )
        parent_ord = _fetch_nested_parent(str(ref_val))
        if parent_ord is _REPLACES_LOOKUP_DEFERRED:
            return deferred
        if parent_ord is None:
            _note_missing_parent(str(ref_val))
            return _HARNESS_STOP_UNMATCHED
        owner = _exit_parent_owner_cid(parent_ord)
        if isinstance(owner, str):
            return _build_exit_context_tuple(
                lane=lane,
                order=order,
                cid=owner,
                data=data,
                synthetic=use_synthetic,
                lock_attempts=duckdb_lock_attempts,
            )
        if owner is not None:
            return owner
        return _HARNESS_STOP_UNMATCHED

    if paper_lane and group_owners:
        # Before the harness-name branch: a resized leg can be named ``stop-<uuid>-<8hex>``, and
        # that branch may answer with a purged ancestor of the named parent first. No broker
        # call and no write happen here.
        group_cid = group_owners.get(_order_group_key(order))
        group_role = getattr(order, "group_role", None)
        if (
            group_cid is not None
            and group_cid in decisions
            and decisions[group_cid][0] == order.symbol
            and (_decision_entry_side(group_cid), order_side) in {("buy", "sell"), ("sell", "buy")}
            and getattr(group_role, "value", group_role) == "stop_loss"
            # The candidate walk's causal clock guard, with the same skew: a decision made
            # later than this order's own reference time cannot be the entry it exits. No
            # lookup is spent here, so the time is the one the fill's own order states (the
            # walk reads a replaced order's root for it; for an order that replaces none the
            # two cutoffs are identical).
            and not _decided_after(
                group_cid, _causal_cutoff(_resolve_order_ref_ts(order, fallback_ts=order_ref_ts))
            )
        ):
            # A native stop leg, benchmarked as the candidate walk benchmarks a listed leg: on
            # its own ``stop_price`` at its fill time (never the synthetic ``active_stop``).
            return _build_exit_context_tuple(
                lane=lane,
                order=order,
                cid=group_cid,
                data=data,
                synthetic=False,
                lock_attempts=duckdb_lock_attempts,
            )

    order_cid = getattr(order, "client_order_id", None)
    harness_direct: Any = (
        _resolve_harness_stop_cid(order_cid) if parents else _HARNESS_STOP_UNMATCHED
    )
    if harness_direct is not _HARNESS_STOP_UNMATCHED:
        return harness_direct
    pyramid_direct: Any = (
        _resolve_pyramid_add_cid(order_cid) if parents else _HARNESS_STOP_UNMATCHED
    )
    if pyramid_direct is not _HARNESS_STOP_UNMATCHED:
        return pyramid_direct

    # The fill's own ``replaces`` chain (nearest ancestor first): an entry repeg is owned here;
    # every ancestor's client order id is kept, so a re-priced harness ``stop-<parent>-<hex>`` or
    # ``exit-<parent>`` exit is still resolved through its original (root) client order id.
    order_chain: list[Any] = []
    walk_kind, walked = _walk_replaces(order, _replaced_entry_context, order_chain)
    if walk_kind != "root":
        if not parents and walked is not deferred:
            # No decision on the symbol and no root: unproven, as before.
            return _replaced_chain_unproven_net(order)
        return walked
    ancestor = walked
    chain_cids: list[str | None] = [
        order_cid,
        *(getattr(node, "client_order_id", None) for node in order_chain),
    ]
    chain_ids = {str(order.id), *(str(node.id) for node in order_chain)}
    successor_cids: list[str | None] = []  # after the fill's own order; ``None``: not read
    if order_replaced_by is not None and chain_verdict and max_candidate_lookups is None:
        # Uncapped: a parent that lists a later re-price of the fill's leg owned the leg.
        own_node = order
        seen_own = {str(order.id)}
        while (succ_ref := _order_ref_value(getattr(own_node, "replaced_by", None))) is not None:
            if succ_ref in seen_own:
                return _hop_limited(cyclic=True)
            if max_replaces_hops is not None and hops_used >= max_replaces_hops:
                return _hop_limited(cyclic=False)
            seen_own.add(succ_ref)
            hops_used += 1
            succ = _fetch_nested_parent(succ_ref)
            if succ is _REPLACES_LOOKUP_DEFERRED:
                return deferred
            succ_back = _order_ref_value(getattr(succ, "replaces", None))
            if (
                succ is None
                or _side_value(succ) != order_side
                or getattr(succ, "symbol", None) != order.symbol
                or (succ_back is not None and succ_back != str(own_node.id))
                or getattr(succ, "client_order_id", None) in decisions
            ):
                if succ is None:
                    _note_missing_parent(succ_ref)
                own_chain_incomplete = True
                successor_cids.append(None)
                break
            chain_ids.add(str(succ.id))
            successor_cids.append(getattr(succ, "client_order_id", None))
            own_node = succ
    elif order_replaced_by is not None:
        # One hop forward at no lookup: the order that replaced the fill's own order took its
        # place, so a parent that lists only that successor as its leg owned the replaced leg.
        chain_ids.add(order_replaced_by)
        successor_cids.append(None)

    if parents:
        for node in order_chain:
            node_cid = getattr(node, "client_order_id", None)
            ancestor_match = _resolve_harness_stop_cid(node_cid)
            if ancestor_match is not _HARNESS_STOP_UNMATCHED:
                return ancestor_match
            pyr_ancestor = _resolve_pyramid_add_cid(node_cid)
            if pyr_ancestor is not _HARNESS_STOP_UNMATCHED:
                return pyr_ancestor

    root_order = order_chain[-1] if order_chain else order
    chain_root_first: list[str | None] = [*reversed(chain_cids), *successor_cids]
    root_submitted_at = _normalize_utc_dt(
        getattr(root_order, "submitted_at", None)
    ) or _normalize_utc_dt(getattr(root_order, "created_at", None))

    def _chain_sentinel(cls: type[_ExitContextReplacedChainUnproven]) -> Any:
        return cls(
            replaces_order_ids=[str(node.id) for node in order_chain],
            replaced_by_order_id=order_replaced_by,
            chain_client_order_ids=chain_root_first,
            root_submitted_at=root_submitted_at,
            complete=max_candidate_lookups is None
            and not (membership_inconclusive or own_chain_incomplete),
        )

    def _not_owned() -> Any:
        """The answer once no decision owns the fill: a 404, an unproven chain or "not ours"."""
        if missing_parent_ids:
            return _ExitContextParentOrderNotFound(missing_order_ids=missing_parent_ids)
        if return_deferred_sentinel and (
            order_chain or order_replaced_by is not None or membership_inconclusive
        ):
            # The fill's own order is a hop of a replacement chain, or a successor's check was
            # inconclusive: never "not ours". A re-priced candidate alone does not get here.
            return _chain_sentinel(_ExitContextReplacedChainUnproven)
        return None

    if chain_verdict and any(_is_test_order_cid(cid) for cid in chain_root_first):
        # A test script's order or a re-price of one: no candidate is tried.
        return _chain_sentinel(_ExitContextTestOrder)
    if not parents:
        return _not_owned()

    def _named_exit_of(parent_id: str) -> bool:
        """Whether the fill or any ``replaces`` ancestor carries ``exit-<parent_id>``."""
        return any(_is_synthetic_exit_cid(cid, f"exit-{parent_id}") for cid in chain_cids)

    tried_synthetic_parents: set[str] = set()
    for chain_cid in chain_cids:
        parent_id = _extract_synthetic_parent_id(chain_cid)
        if parent_id is None or parent_id in tried_synthetic_parents:
            continue
        tried_synthetic_parents.add(parent_id)
        parent = _fetch_nested_parent(parent_id)
        if parent is _REPLACES_LOOKUP_DEFERRED:
            return deferred
        if parent is None:
            _note_missing_parent(str(parent_id))
            continue
        if not _is_synthetic_exit_cid(chain_cid, f"exit-{parent.id}"):
            continue
        owner = _exit_parent_owner_cid(parent)
        if isinstance(owner, str):
            return _build_exit_context_tuple(
                lane=lane,
                order=order,
                cid=owner,
                data=data,
                synthetic=True,
                lock_attempts=duckdb_lock_attempts,
            )
        if owner is not None:
            return owner

    def _decided_desc_key(cid: str) -> tuple[int, float]:
        ctx = decisions[cid]
        if len(ctx) >= 9 and isinstance(ctx[-1], datetime):
            dt = ctx[-1]
            ts = (dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)).timestamp()
            return (0, -ts)
        return (1, 0.0)

    ordered_parents = sorted(parents, key=_decided_desc_key)
    for cid in ordered_parents:
        if str(cid).startswith("adopted-"):
            if not _named_exit_of(cid):
                continue
            return _build_exit_context_tuple(
                lane=lane,
                order=order,
                cid=cid,
                data=data,
                synthetic=True,
                lock_attempts=duckdb_lock_attempts,
            )

    ref_ts = _resolve_order_ref_ts(order, ancestor=ancestor, fallback_ts=order_ref_ts)
    causal_cutoff = _causal_cutoff(ref_ts)
    candidate_parents: list[str] = []
    causal_dropped = 0
    for cid in ordered_parents:
        if str(cid).startswith("adopted-"):
            continue
        if _decided_after(cid, causal_cutoff):
            causal_dropped += 1
            continue
        if paper_lane and len(decisions[cid]) > 1 and _decision_entry_side(cid) == order_side:
            # The entry of this decision trades the fill's own side (LONG buys, SHORT sells), so
            # its order can never be the parent this fill exits: no lookup is spent on it. A
            # decision tuple without a side element stays a candidate.
            continue
        candidate_parents.append(cid)
    if causal_dropped > 0:
        if mutate_counters:
            lane.counters["reconcile_causal_filter_dropped"] = (
                lane.counters.get("reconcile_causal_filter_dropped", 0) + causal_dropped
            )
        if causal_dropped_out is not None:
            causal_dropped_out[0] += causal_dropped
        LOG.info(
            "Lane %s exit_context causal clock guard filtered %d candidate parent(s) "
            "for order_id=%s symbol=%s (cutoff=%s)",
            lane.account,
            causal_dropped,
            getattr(order, "id", ""),
            getattr(order, "symbol", ""),
            causal_cutoff.isoformat() if causal_cutoff is not None else "",
        )

    candidate_lookups_used = 0
    capped: _ExitContextCapped | None = _EXIT_CONTEXT_CAPPED if return_deferred_sentinel else None

    def _check_candidate_lookup(
        *, required_candidate_lookups: int = 1
    ) -> Literal["ok", "deferred", "capped"]:
        if deadline_mono is not None and time.monotonic() >= deadline_mono:
            return "deferred"
        if max_lookups is not None and lookups_used >= max_lookups:
            return "deferred"
        if lookup_budget is not None and lookup_budget[0] <= 0:
            return "deferred"
        if (
            max_candidate_lookups is not None
            and candidate_lookups_used + required_candidate_lookups > max_candidate_lookups
        ):
            return "capped"
        return "ok"

    def _consume_candidate_lookup() -> None:
        nonlocal candidate_lookups_used
        candidate_lookups_used += 1
        _consume_lookup()

    def _fill_link(parent_ord: Any) -> Literal["synthetic", "leg"] | None:
        """How ``parent_ord`` owns the fill: named ``exit-<id>`` exit, listed leg, or not at all."""
        if _named_exit_of(str(parent_ord.id)):
            return "synthetic"
        if any(str(getattr(leg, "id", "")) in chain_ids for leg in parent_ord.legs or []):
            return "leg"
        return None

    def _successor_owns_fill(parent_ord: Any, parent_cid: str) -> Any:
        """Follow ``replaced_by`` forward from a replaced candidate parent (OTO re-price).

        Alpaca mirrors an OTO stop leg on the replaced parent and its replacement, but a
        replacement that alone lists the leg must still prove ownership. Shares the hop
        counter, cycle, budget, deadline, candidate cap and 404 guards; nested successors are
        memoized in ``parent_cache`` (``id:<id>``). A successor only counts as this parent's
        re-price when it is a member of its chain: same symbol and side, a ``replaces`` back-link
        that (when the broker states one) names the order it was reached from, and no other
        entry decision's client order id. Returns how the matching successor owns the fill
        (``"synthetic"`` for a named ``exit-<successor id>``, ``"leg"`` for a listed leg),
        ``False`` when no successor does, or a sentinel.
        """
        nonlocal hops_used, membership_inconclusive
        seen_fwd = {str(parent_ord.id)}
        node = parent_ord
        while (succ_ref := _order_ref_value(getattr(node, "replaced_by", None))) is not None:
            if succ_ref in seen_fwd:
                return _hop_limited(cyclic=True) if return_deferred_sentinel else False
            if max_replaces_hops is not None and hops_used >= max_replaces_hops:
                return _hop_limited(cyclic=False) if return_deferred_sentinel else False
            seen_fwd.add(succ_ref)
            hops_used += 1
            cache_key = f"id:{succ_ref}"
            if parent_cache is not None and cache_key in parent_cache:
                succ = parent_cache[cache_key]
            else:
                status = _check_candidate_lookup(required_candidate_lookups=1)
                if status == "capped":
                    return capped
                if status == "deferred":
                    return deferred
                _consume_candidate_lookup()
                try:
                    succ = broker.get_order_by_id(succ_ref, GetOrderByIdRequest(nested=True))
                except (APIError, ObserverRequestException) as exc:
                    if not _is_http_404_error(exc):
                        raise
                    succ = None
                if parent_cache is not None:
                    parent_cache[cache_key] = succ
            if succ is None:
                _note_missing_parent(succ_ref)
                return False
            succ_replaces = _order_ref_value(getattr(succ, "replaces", None))
            succ_cid = getattr(succ, "client_order_id", None)
            if (
                _side_value(succ) != _side_value(parent_ord)
                or getattr(succ, "symbol", None) != order.symbol
                or (succ_replaces is not None and succ_replaces != str(node.id))
                or (succ_cid in decisions and succ_cid != parent_cid)
            ):
                # Not a member of this parent's replacement chain: it proves nothing. If it lists
                # the fill all the same, the "no" is not a finished one (P2-11).
                if chain_verdict and _fill_link(succ) is not None:
                    membership_inconclusive = True
                return False
            succ_link = _fill_link(succ)
            if succ_link is not None:
                return succ_link
            node = succ
        return False

    for cid in candidate_parents:
        if parent_cache is not None and cid in parent_cache:
            parent = parent_cache[cid]
            if parent is None:
                _note_missing_parent(str(cid))
        else:
            candidate_status = _check_candidate_lookup(required_candidate_lookups=2)
            if candidate_status == "capped":
                return capped
            if candidate_status == "deferred":
                return deferred
            _consume_candidate_lookup()
            try:
                parent = broker.get_order_by_client_id(cid)
                nested_status = _check_candidate_lookup(required_candidate_lookups=1)
                if nested_status == "capped":
                    return capped
                if nested_status == "deferred":
                    return deferred
                _consume_candidate_lookup()
                parent = broker.get_order_by_id(parent.id, GetOrderByIdRequest(nested=True))
            except (APIError, ObserverRequestException) as exc:
                if _is_http_404_error(exc):
                    if parent_cache is not None:
                        parent_cache[cid] = None
                    _note_missing_parent(str(cid))
                    continue
                raise
            if parent_cache is not None:
                parent_cache[cid] = parent
        if parent is None:
            continue
        parent_side = _side_value(parent)
        if parent_side == order_side or (
            len(decisions[cid]) > 1 and _decision_entry_side(cid) != parent_side
        ):
            # Not an entry this fill can exit: the parent's side must be the opposite of the
            # fill's side and the entry side of its decision (LONG buys, SHORT sells). Only a
            # decision tuple without a side element (symbol only) cannot be held to the latter.
            continue
        link = _fill_link(parent)
        if link is None:
            if (
                max_candidate_lookups is not None
                or _order_ref_value(getattr(parent, "replaced_by", None)) is None
            ):
                # A finished "no". Under the per-order candidate cap (the observe path) a
                # re-priced candidate is judged on its root alone and costs what any other
                # candidate costs: the broker lists an OTO stop leg on the replaced root as well
                # as on its replacement, so the forward walk could only spend lookups there.
                continue
            forward = _successor_owns_fill(parent, str(cid))
            if forward is False:
                continue
            if forward == "synthetic":
                link = "synthetic"
            elif forward == "leg":
                link = "leg"
            else:
                return forward
        # A named ``exit-<id>`` exit (of the parent or of its re-priced successor) is benchmarked
        # on the decision's ``active_stop``; a listed leg on its own ``stop_price``.
        return _build_exit_context_tuple(
            lane=lane,
            order=order,
            cid=cid,
            data=data,
            synthetic=link == "synthetic",
            lock_attempts=duckdb_lock_attempts,
        )
    return _not_owned()


def _park_reconcile_fill(
    conn: Any,
    *,
    lane_account: str,
    fill: Mapping[str, Any],
    order: Any | None,
    reason: str,
    details: Mapping[str, Any] | None = None,
    resolution_reason: str | None = None,
    reopen_resolved: bool = False,
) -> bool:
    """Persist a reconcile fill durably into ``paper_parked_fills`` (idempotent).

    Without ``resolution_reason`` the row is unresolved (an open fault). With it the row is
    terminal from birth: ``resolved_at_utc`` is set at insert, for a fill no code can ever
    attribute (a purged broker order). Returns True when a row was inserted, False when
    ``(lane, execution_id)`` already had one (which is left untouched).

    With ``reopen_resolved`` (an open fault only) an existing terminal row of the execution is
    re-opened under ``reason``, its earlier disposition kept in ``details_json``
    (``reopened_from``), and True is returned: a fill the ledger refused always leaves an open
    fault, even when an earlier run had resolved that execution.
    """
    ensure_parked_fills_table(conn)
    execution_id = str(fill.get("id") or "").strip()
    order_id = str(fill.get("order_id") or getattr(order, "id", "") or "").strip()
    symbol = str(fill.get("symbol") or getattr(order, "symbol", "") or "").strip() or None
    side = str(fill.get("side") or "").strip() or None
    qty_d = _finite_decimal(fill.get("qty"))
    price_d = _finite_decimal(fill.get("price"))
    qty = float(qty_d) if qty_d is not None else None
    price = float(price_d) if price_d is not None else None
    tx_time = str(fill.get("transaction_time") or "").strip() or None
    parked_at_utc = datetime.now(UTC).isoformat()
    details_json = (
        json.dumps(dict(details), sort_keys=True, default=str) if details is not None else None
    )
    # NULL, never ``''``, so an order without a group never matches a test row's group.
    order_group_id = _order_group_key(order) or None
    inserted = conn.execute(
        "INSERT INTO paper_parked_fills ("
        "lane, execution_id, order_id, symbol, side, qty, price, tx_time, "
        "reason, parked_at_utc, resolved_at_utc, details_json, resolution_reason, order_group_id"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (lane, execution_id) DO NOTHING RETURNING execution_id",
        [
            lane_account,
            execution_id,
            order_id,
            symbol,
            side,
            qty,
            price,
            tx_time,
            reason,
            parked_at_utc,
            parked_at_utc if resolution_reason is not None else None,
            details_json,
            resolution_reason,
            order_group_id,
        ],
    ).fetchall()
    if inserted or not reopen_resolved or resolution_reason is not None:
        return bool(inserted)
    prior = conn.execute(
        "SELECT reason, resolved_at_utc, resolution_reason, details_json FROM paper_parked_fills "
        "WHERE lane = ? AND execution_id = ? AND resolved_at_utc IS NOT NULL",
        [lane_account, execution_id],
    ).fetchone()
    if prior is None:
        return False  # already an open fault: left untouched
    reopened_details = {
        **(dict(details) if details is not None else {}),
        "reopened_from": {
            "reason": prior[0],
            "resolved_at_utc": None if prior[1] is None else str(prior[1]),
            "resolution_reason": prior[2],
            "details_json": prior[3],
        },
    }
    reopened = conn.execute(
        "UPDATE paper_parked_fills SET reason = ?, parked_at_utc = ?, resolved_at_utc = NULL, "
        "resolution_reason = NULL, details_json = ? "
        "WHERE lane = ? AND execution_id = ? AND resolved_at_utc IS NOT NULL "
        "RETURNING execution_id",
        [
            reason,
            parked_at_utc,
            json.dumps(reopened_details, sort_keys=True, default=str),
            lane_account,
            execution_id,
        ],
    ).fetchall()
    return bool(reopened)


def _integrity_fault_ledger_state(lane: AlpacaPaperLane, execution_id: str) -> tuple[bool, bool]:
    """``(already in paper_tca_fills, already an open paper_parked_fills fault)`` for one id.

    Read after a TCA insert raised an integrity error: an execution that is already recorded is
    a duplicate replay (not a fault), and one that is already an open fault is not counted
    twice. A terminal (resolved) row is no open fault: the park re-opens it and counts it.
    """
    with open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
        recorded = "paper_tca_fills" in tables and bool(
            conn.execute(
                "SELECT 1 FROM paper_tca_fills WHERE account = ? AND execution_id = ? LIMIT 1",
                [lane.account, execution_id],
            ).fetchall()
        )
        parked = "paper_parked_fills" in tables and bool(
            conn.execute(
                "SELECT 1 FROM paper_parked_fills WHERE lane = ? AND execution_id = ? "
                "AND resolved_at_utc IS NULL LIMIT 1",
                [lane.account, execution_id],
            ).fetchall()
        )
    return recorded, parked


def _count_unresolved_parked_fills(conn: Any, lane_account: str) -> int:
    """Return the cumulative unresolved parked-fill count for ``lane_account``."""
    tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
    if "paper_parked_fills" not in tables:
        return 0
    rows = conn.execute(
        "SELECT COUNT(*) FROM paper_parked_fills WHERE lane = ? AND resolved_at_utc IS NULL",
        [lane_account],
    ).fetchall()
    return int(rows[0][0]) if rows else 0


_PARKED_ADJUDICATION_OUTCOMES: tuple[str, ...] = (
    "owned_recorded",
    "owned_already_recorded",
    "adjudicated_unowned",
    _TEST_ORDER_FILL_REASON,
    "replaces_ancestor_404",
    "left_parked_order_404",
    "left_parked_parent_404",
    "left_parked_replaced_unproven",
    "left_parked_engine_order",
    "left_parked_broker_4xx",
    "left_parked_value_error",
    "left_parked_integrity_error",
    "left_parked_deferred",
    "left_parked_budget_or_deadline",
    "left_parked_transient",
)
# Outcomes that stamp ``resolved_at_utc``; every other outcome leaves the row parked. A 404 on the
# order itself, on a (candidate) parent or on a ``replaces`` ancestor never resolves: it does not
# disprove ownership, so ``replaces_ancestor_404`` is a distinct label that stays parked. So do
# ``left_parked_replaced_unproven`` (the fill's own chain not read to root and head, or a
# successor's check inconclusive; it outranks a parent 404) and ``left_parked_engine_order``.
_PARKED_RESOLVING_OUTCOMES = frozenset(
    {"owned_recorded", "owned_already_recorded", "adjudicated_unowned", _TEST_ORDER_FILL_REASON}
)
_DEFAULT_ADJUDICATE_MAX_ROWS = 50
# An entry repeg recorded through ``replaces`` ancestry reports its owning decision this way.
_OWNER_CID_DETAIL_PREFIX = "owner_cid="
_PARKED_SELECT_WHERE = (
    "SELECT execution_id, order_id, tx_time FROM paper_parked_fills "
    "WHERE lane = ? AND resolved_at_utc IS NULL "
    "AND (CAST(? AS VARCHAR[]) IS NULL OR list_contains(CAST(? AS VARCHAR[]), execution_id)) "
)
# Least-recently-attempted first, so rows that stayed parked rotate behind never-tried ones.
_PARKED_SELECT_ROTATING = (
    _PARKED_SELECT_WHERE
    + "ORDER BY COALESCE(last_adjudication_attempt_utc, TIMESTAMP '1970-01-01 00:00:00') ASC, "
    "TRY_CAST(tx_time AS TIMESTAMPTZ) ASC NULLS LAST, execution_id ASC LIMIT ? OFFSET ?"
)
# Pre-migration ledger (read-only dry run only): no attempt columns, plain oldest-first order.
_PARKED_SELECT_LEGACY = (
    _PARKED_SELECT_WHERE
    + "ORDER BY TRY_CAST(tx_time AS TIMESTAMPTZ) ASC NULLS LAST, execution_id ASC LIMIT ? OFFSET ?"
)
_DEFAULT_ADJUDICATE_MAX_LOOKUPS = 400
_DEFAULT_ADJUDICATE_DEADLINE_SECS = 120.0
_MAX_ADJUDICATE_DEADLINE_SECS = 120.0
_ADJUDICATE_HTTP_TIMEOUT_CAP_SECS = 10.0
_ADJUDICATE_LOOKUPS_PER_ROW_MIN = 2
_PARKED_FILL_ACTIVITY_WINDOW_SECS = 2
_PARKED_FILL_ACTIVITY_MAX_PAGES = 5
_FILL_ACTIVITY_PAGE_SIZE = 100
_BACKFILL_MAX_WINDOW = timedelta(hours=24)
_DEFAULT_BACKFILL_MAX_PAGES = 20
_BACKFILL_PARK_REASON = "pr306_skipped_backfill"


def _parse_aware_utc(raw: datetime | str, *, name: str) -> datetime:
    """Parse an ISO-8601 instant into aware UTC; naive or empty input fails closed."""
    if isinstance(raw, datetime):
        parsed = raw
    else:
        text = str(raw).strip()
        if not text:
            raise ValueError(f"{name} must be a non-empty ISO-8601 timestamp with an offset")
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware")
    return parsed.astimezone(UTC)


def _validate_paper_adjudication_lane(lane: AlpacaPaperLane, audit_ref: str) -> str:
    """Refuse anything but a validated Alpaca PAPER lane and an explicit audit reference."""
    lane_s = str(getattr(lane, "account", "") or "").strip().upper()
    if lane_s not in ALPACA_LANE_PROFILES or getattr(lane, "environment", "PAPER") != "PAPER":
        allowed = ", ".join(sorted(ALPACA_LANE_PROFILES))
        raise PermissionError(
            f"Refused non-paper or unknown lane {lane_s!r}; allowed paper lanes: {allowed}"
        )
    audit_s = str(audit_ref or "").strip()
    if not audit_s:
        raise ValueError("Parked-fill adjudication requires a non-empty audit_ref")
    return audit_s


def _verify_paper_lane_broker_identity(
    lane: AlpacaPaperLane, *, lock_attempts: int | None = None
) -> str:
    """Fail closed unless the broker account id matches the lane's persisted ledger identity.

    The ledger identity is the one the observe cycle enforces in
    ``AlpacaPaperLane._record_daily_fuse``: the newest ``paper_daily_fuse.account_id``. An empty
    broker id, a missing ledger row or a mismatch raises ``PermissionError`` before any order or
    activity lookup. The ledger is only read, so DuckDB is always opened read-only.
    """
    acct = lane.trading_client.get_account()
    live_id = str(getattr(acct, "id", "") or "").strip().lower()
    if not live_id:
        raise PermissionError(f"{lane.account} broker account identity is unverified")
    db = Path(lane.duckdb_path)
    row: tuple[Any, ...] | None = None
    if db.exists():
        with open_bounded_duckdb(db, read_only=True, lock_attempts=lock_attempts) as conn:
            tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
            if "paper_daily_fuse" in tables:
                row = conn.execute(
                    "SELECT account_id FROM paper_daily_fuse ORDER BY day DESC LIMIT 1"
                ).fetchone()
    ledger_id = str(row[0]).strip().lower() if row and row[0] is not None else ""
    if not ledger_id:
        raise PermissionError(
            f"{lane.account} has no persisted ledger account identity (paper_daily_fuse)"
        )
    if ledger_id != live_id:
        raise PermissionError(f"{lane.account} broker identity changed")
    return live_id


def _load_adjudication_decisions(
    conn: Any,
) -> tuple[dict[str, tuple[Any, ...]], dict[str, bool]]:
    """Load the entry decisions; a missing or empty ``paper_entry_decisions`` fails closed.

    Without decisions ``exit_context`` can match no parent, so every exit would read as unowned:
    the adjudicator refuses to run rather than stamp ``adjudicated_unowned``.
    """
    tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
    if "paper_entry_decisions" not in tables:
        raise RuntimeError(
            "Parked-fill adjudication refused: paper_entry_decisions is missing, so ownership "
            "cannot be proven or disproven"
        )
    decisions, override_by_cid = _load_reconcile_decisions(conn)
    if not decisions:
        raise RuntimeError(
            "Parked-fill adjudication refused: paper_entry_decisions holds no decision, so "
            "ownership cannot be proven or disproven"
        )
    return decisions, override_by_cid


def _load_recorded_tca_keys(conn: Any, account: str) -> tuple[set[str], set[str]]:
    """Return ``(recorded execution ids, legacy NULL-execution_id order ids)`` for ``account``.

    Mirrors the live path's ``legacy_null_exec_order_ids``: an order with a legacy order-level
    ``paper_tca_fills`` row (``execution_id IS NULL``) is already recorded and must never get a
    second, per-execution TCA row.
    """
    tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
    if "paper_tca_fills" not in tables:
        return set(), set()
    cols = {str(c).lower() for c in conn.table("paper_tca_fills").columns}
    if "execution_id" not in cols or "broker_order_id" not in cols:
        raise RuntimeError(
            "paper_tca_fills lacks execution_id/broker_order_id; refusing to adjudicate "
            "without TCA de-duplication"
        )
    recorded = {
        str(r[0])
        for r in conn.execute(
            "SELECT execution_id FROM paper_tca_fills "
            "WHERE account = ? AND execution_id IS NOT NULL",
            [account],
        ).fetchall()
    }
    legacy = {
        str(r[0])
        for r in conn.execute(
            "SELECT DISTINCT broker_order_id FROM paper_tca_fills "
            "WHERE account = ? AND execution_id IS NULL AND broker_order_id IS NOT NULL",
            [account],
        ).fetchall()
        if r and r[0]
    }
    return recorded, legacy


def _is_transient_broker_error(exc: BaseException) -> bool:
    """Return True for retryable broker faults: timeouts/transport, HTTP 429 and 5xx."""
    return not _is_fail_closed_auth_error(exc) and _is_transient_reconcile_chain(exc)


def _budget_or_deadline_spent(lookup_budget: list[int], deadline_mono: float) -> bool:
    return lookup_budget[0] <= 0 or time.monotonic() >= deadline_mono


def _fetch_fill_activity_pages(
    broker: Any,
    *,
    after: datetime,
    until: datetime,
    lookup_budget: list[int],
    deadline_mono: float,
    max_pages: int,
    stop_at_execution_id: str | None = None,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Page broker ``FILL`` activities in ``[after, until]`` by ``page_token``.

    Every page spends one ``lookup_budget`` unit. Returns ``(activities, pages, truncated)``;
    ``truncated`` is True when ``max_pages``, the budget or the deadline stopped paging before
    the window was exhausted. With ``stop_at_execution_id`` paging stops once that id is seen.
    """
    params: dict[str, str] = {
        "after": after.isoformat(),
        "until": until.isoformat(),
        "direction": "asc",
        "page_size": str(_FILL_ACTIVITY_PAGE_SIZE),
    }
    out: list[dict[str, Any]] = []
    pages = 0
    while True:
        if pages >= max(0, int(max_pages)) or _budget_or_deadline_spent(
            lookup_budget, deadline_mono
        ):
            return out, pages, True
        lookup_budget[0] -= 1
        activities = list(broker.get("/account/activities/FILL", dict(params)) or [])
        pages += 1
        out.extend(dict(a) for a in activities)
        if stop_at_execution_id is not None and any(
            str(a.get("id") or "") == stop_at_execution_id for a in activities
        ):
            return out, pages, False
        if len(activities) < _FILL_ACTIVITY_PAGE_SIZE:
            return out, pages, False
        next_token = str(activities[-1].get("id") or "")
        if not next_token or params.get("page_token") == next_token:
            raise RuntimeError("Alpaca returned a repeated or unpageable activity page")
        params["page_token"] = next_token


def _fetch_parked_fill_activity(
    broker: Any,
    *,
    execution_id: str,
    order_id: str,
    tx_time: Any,
    lookup_budget: list[int],
    deadline_mono: float,
    max_pages: int = _PARKED_FILL_ACTIVITY_MAX_PAGES,
) -> dict[str, Any] | None:
    """Re-fetch one broker FILL activity by id in a tight, paginated window around ``tx_time``."""
    tx = _normalize_utc_dt(tx_time)
    if tx is None:
        return None
    pad = timedelta(seconds=_PARKED_FILL_ACTIVITY_WINDOW_SECS)
    activities, _pages, _truncated = _fetch_fill_activity_pages(
        broker,
        after=tx - pad,
        until=tx + pad,
        lookup_budget=lookup_budget,
        deadline_mono=deadline_mono,
        max_pages=max_pages,
        stop_at_execution_id=execution_id,
    )
    for act in activities:
        if str(act.get("id") or "") == execution_id:
            if str(act.get("order_id") or "") != order_id:
                raise ValueError(
                    f"Broker FILL {execution_id} belongs to order {act.get('order_id')}, "
                    f"not parked order {order_id}"
                )
            return act
    return None


def _adjudicate_one_parked_fill(
    lane: AlpacaPaperLane,
    data: Any,
    *,
    execution_id: str,
    order_id: str,
    tx_time: Any,
    decisions: dict[str, tuple[Any, ...]],
    override_by_cid: Mapping[str, bool],
    lookup_budget: list[int],
    deadline_mono: float,
    parent_cache: dict[str, Any],
    dry_run: bool,
    group_owners: Mapping[str, str] | None = None,
    identity: _DecisionIdentity = _NO_DECISION_IDENTITY,
    test_groups: Collection[str] = (),
    duckdb_lock_attempts: int | None = None,
    now_utc: datetime | None = None,
) -> tuple[str, str | None]:
    """Adjudicate one parked fill against the broker; returns ``(outcome, detail)``.

    Re-fetches the FILL activity first, then the order. ``parent_cache`` is shared by every row
    of one run: the order (``order:<id>``, a 404 memoized as ``None``), its ``replaces``
    ancestors and parents are fetched at most once per run, so partial fills of one order do
    not repeat broker lookups. Never stamps anything itself; with
    ``dry_run`` it runs the owned-path sanity checks but never calls ``record_broker_fill``.
    Auth (401/403) raises; a permanent non-auth 4xx leaves only this row parked.

    A fill no decision owns goes through ``_unowned_verdict``: ``test_order_fill`` (no lookup for
    an order outside any chain), ``left_parked_engine_order``, or ``adjudicated_unowned`` for a
    foreign order outside any chain or a complete foreign chain (``root_cid=<root cid>``).

    As in ``reconcile_fills``: an owned exit still without a causal quote after
    ``_OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS`` (clock: ``now_utc``) is recorded with a NULL arrival,
    and a TCA insert the ledger refuses (a DuckDB integrity or data error) leaves only this row
    parked (``left_parked_integrity_error``) instead of ending the run.
    """
    broker = lane.trading_client
    try:
        fill = _fetch_parked_fill_activity(
            broker,
            execution_id=execution_id,
            order_id=order_id,
            tx_time=tx_time,
            lookup_budget=lookup_budget,
            deadline_mono=deadline_mono,
        )
        if fill is None:
            if _budget_or_deadline_spent(lookup_budget, deadline_mono):
                return "left_parked_budget_or_deadline", "FILL re-fetch hit max_lookups/deadline"
            return "left_parked_deferred", "broker FILL activity not found near tx_time"
        order_key = f"order:{order_id}"
        if order_key in parent_cache:
            order = parent_cache[order_key]
        else:
            if _budget_or_deadline_spent(lookup_budget, deadline_mono):
                return "left_parked_budget_or_deadline", "order lookup hit max_lookups/deadline"
            lookup_budget[0] -= 1
            try:
                order = broker.get_order_by_id(order_id)
            except (APIError, ObserverRequestException) as exc:
                if not _is_http_404_error(exc):
                    raise
                order = None
            parent_cache[order_key] = order
        if order is None:
            return "left_parked_order_404", order_id
        own_cid = str(getattr(order, "client_order_id", "") or "")
        context = decisions.get(own_cid)
        if context is None:
            fill_time = _normalize_utc_dt(fill.get("transaction_time"))
            if (
                _replaced_chain_unproven_net(order) is None
                and _unowned_verdict(identity, test_groups, order, fill_time=fill_time) == "test"
            ):
                # A test script's order outside any chain needs no lookup.
                return _TEST_ORDER_FILL_REASON, f"root_cid={own_cid}"[:240]
            try:
                ctx = exit_context(
                    lane,
                    order,
                    decisions,
                    data,
                    parent_cache=parent_cache,
                    max_lookups=None,
                    max_candidate_lookups=None,
                    max_replaces_hops=None,
                    order_ref_ts=_normalize_utc_dt(fill.get("transaction_time")),
                    deadline_mono=deadline_mono,
                    lookup_budget=lookup_budget,
                    mutate_counters=not dry_run,
                    group_owners=group_owners,
                    duckdb_lock_attempts=duckdb_lock_attempts,
                    return_deferred_sentinel=True,
                    return_parent_404_sentinel=True,
                )
            except _OwnedExitAwaitsCausalQuote as quote_exc:
                ctx = _missing_causal_quote_context(
                    quote_exc, now_utc=now_utc, grace_secs=_OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS
                )
                if ctx is None:
                    raise  # inside the grace window: a ``left_parked_value_error`` as before
            if isinstance(ctx, _ExitContextDeferred):
                return "left_parked_budget_or_deadline", "exit_context lookup budget or deadline"
            if isinstance(ctx, _ExitContextCapped):
                return "left_parked_deferred", "exit_context candidate fan-out capped"
            if isinstance(ctx, _ExitContextReplacesChainLimited):
                return "left_parked_deferred", f"replaces chain cyclic={ctx.cyclic}"
            if isinstance(ctx, _ExitContextReplacesAncestorNotFound):
                return "replaces_ancestor_404", ctx.missing_order_id
            if isinstance(ctx, _ExitContextParentOrderNotFound):
                unproven = _replaced_chain_unproven_net(order)
                if unproven is not None:
                    # P2-2: the fill's own order is one hop of a replacement chain; a purged
                    # (candidate) parent does not settle that, so it reads as the unproven chain
                    # it is, not as a purge.
                    return "left_parked_replaced_unproven", unproven.detail()[:240]
                return "left_parked_parent_404", ",".join(ctx.missing_order_ids)[:240]
            if ctx is None and (unproven := _replaced_chain_unproven_net(order)) is not None:
                # An order in a replacement chain (it replaces another, or was itself
                # replaced after a fill) is never written off as "not ours" unproven.
                return "left_parked_replaced_unproven", unproven.detail()[:240]
            if isinstance(ctx, _ExitContextReplacedChainUnproven) and not (
                ctx.complete or isinstance(ctx, _ExitContextTestOrder)
            ):
                return "left_parked_replaced_unproven", ctx.detail()[:240]
            if ctx is None or isinstance(ctx, _ExitContextReplacedChainUnproven):
                verdict = _unowned_verdict(
                    identity, test_groups, order, fill_time=fill_time, chain=ctx
                )
                root = f"root_cid={ctx.root_cid if ctx is not None else own_cid}"[:240]
                if verdict == "test":
                    return _TEST_ORDER_FILL_REASON, root
                if verdict == "engine":
                    return "left_parked_engine_order", root
                if ctx is not None and not ctx.complete:
                    return "left_parked_replaced_unproven", ctx.detail()[:240]
                return "adjudicated_unowned", root if ctx is not None else None
            context = ctx
        record_kwargs = _owned_broker_fill_record_kwargs(fill, order, context, override_by_cid)
        if duckdb_lock_attempts is not None:
            record_kwargs["lock_attempts"] = duckdb_lock_attempts
        if not dry_run:
            lane.record_broker_fill(**record_kwargs)
        owner_cid = getattr(context, "owner_cid", None)
        if getattr(context, "is_repeg", False) and owner_cid is not None:
            return "owned_recorded", f"{_OWNER_CID_DETAIL_PREFIX}{owner_cid}"
    except ValueError as exc:
        if (
            type(exc) not in (ValueError, _OwnedExitAwaitsCausalQuote)
            or _is_fail_closed_auth_error(exc)
            or any(node is not exc for node in _iter_exception_chain(exc))
        ):
            raise
        return "left_parked_value_error", str(exc)[:240]
    except (duckdb.IntegrityError, duckdb.DataError) as exc:
        return "left_parked_integrity_error", f"{type(exc).__name__}: {exc}"[:240]
    except Exception as exc:
        if _is_transient_broker_error(exc):
            return "left_parked_transient", str(exc)[:240]
        if _is_fail_closed_auth_error(exc) or any(
            _is_non_transient_node(node) and _http_exc_status_code(node) is None
            for node in _iter_exception_chain(exc)
        ):
            raise
        status = _http_status_code(exc)
        if (
            status is not None
            and 400 <= status <= 499
            and all(
                _http_exc_status_code(node) in (None, status)
                and not _is_genuine_transient_node(node)
                for node in _iter_exception_chain(exc)
            )
        ):
            return "left_parked_broker_4xx", f"HTTP {status}: {str(exc)[:220]}"
        raise
    return "owned_recorded", None


def _adjudicate_parked_fills_locked(
    lane: AlpacaPaperLane,
    data: Any,
    *,
    audit_ref: str,
    max_rows: int,
    max_lookups: int,
    deadline_mono: float,
    execution_ids: Sequence[str] | None,
    now_utc: datetime | None,
    dry_run: bool,
    pending_rows: Sequence[tuple[str, str, Any]] | None = None,
    offset: int = 0,
    duckdb_lock_attempts: int | None = None,
    writes_end_at_deadline: bool = False,
) -> dict[str, Any]:
    """Body of ``adjudicate_parked_fills``; the caller holds the observe-cycle lock.

    ``duckdb_lock_attempts`` bounds every ledger open of the run. A resolved row keeps the order's
    group id (``order_group_id``). With ``writes_end_at_deadline`` (the observe step) no ledger
    work starts after ``deadline_mono`` but finishing the row in flight: a row already in
    ``paper_tca_fills`` waits for the next run, and the closing count opens read-only.

    ``pending_rows`` (dry-run backfill only) adjudicates fills that were never parked, minus any
    execution id already resolved in ``paper_parked_fills``. With ``dry_run`` every DuckDB
    connection is read-only and nothing is written (no DDL, no attempt stamp, no counter).

    Unresolved rows are taken least-recently-attempted first (``last_adjudication_attempt_utc``
    NULLs first, then ``tx_time``, ``execution_id``), skipping ``offset`` rows; a pre-migration
    ledger without that column (read-only dry run) falls back to ``tx_time`` order. A row that
    was attempted and stays parked gets ``last_adjudication_attempt_utc``/``adjudication_attempts``
    stamped, so the next run reaches rows past ``max_rows`` instead of retrying the same head.
    """
    off = int(offset)
    if off < 0:
        raise ValueError(f"offset must be >= 0, got {offset!r}")
    summary: dict[str, Any] = dict.fromkeys(_PARKED_ADJUDICATION_OUTCOMES, 0)
    ids: list[str] | None = None
    if execution_ids is not None:
        ids = sorted({str(e).strip() for e in execution_ids if str(e).strip()})
    row_cap = max(0, int(max_rows))
    has_attempt_cols = False
    with open_bounded_duckdb(
        lane.duckdb_path, read_only=dry_run, lock_attempts=duckdb_lock_attempts
    ) as conn:
        if not dry_run:
            ensure_parked_fills_table(conn)
        decisions, override_by_cid = _load_adjudication_decisions(conn)
        group_owners = _load_decision_group_owners(conn, decisions)
        identity = _load_decision_identity(conn)
        test_groups = _load_test_order_groups(conn, lane.account)
        recorded_exec, legacy_orders = _load_recorded_tca_keys(conn, lane.account)
        tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
        has_parked = "paper_parked_fills" in tables
        rows: list[tuple[Any, ...]]
        if pending_rows is not None:
            resolved_ids: set[str] = set()
            if has_parked:
                resolved_ids = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT execution_id FROM paper_parked_fills "
                        "WHERE lane = ? AND resolved_at_utc IS NOT NULL",
                        [lane.account],
                    ).fetchall()
                }
            unresolved = [r for r in pending_rows if str(r[0]) not in resolved_ids]
            rows = unresolved[off : off + row_cap]
        elif not has_parked or (execution_ids is not None and not ids):
            rows = []
        else:
            parked_cols = {str(c).lower() for c in conn.table("paper_parked_fills").columns}
            has_attempt_cols = {
                "last_adjudication_attempt_utc",
                "adjudication_attempts",
            } <= parked_cols
            rows = conn.execute(
                _PARKED_SELECT_ROTATING if has_attempt_cols else _PARKED_SELECT_LEGACY,
                [lane.account, ids, ids, row_cap, off],
            ).fetchall()
    lookup_budget = [max(0, int(max_lookups))]
    parent_cache: dict[str, Any] = {}
    outcomes: list[dict[str, Any]] = []
    for idx, (eid_raw, oid_raw, tx_raw) in enumerate(rows):
        eid, oid = str(eid_raw), str(oid_raw or "")
        outcome: str
        detail: str | None
        attempted = False
        if writes_end_at_deadline and time.monotonic() >= deadline_mono:
            outcome = "left_parked_budget_or_deadline"
            detail = "adjudicator max_lookups or deadline reached before this row"
        elif eid in recorded_exec:
            outcome, detail = "owned_already_recorded", "execution_id already in paper_tca_fills"
        elif oid and oid in legacy_orders:
            outcome = "owned_already_recorded"
            detail = "order has a legacy NULL-execution_id paper_tca_fills row"
        elif (
            time.monotonic() >= deadline_mono or lookup_budget[0] < _ADJUDICATE_LOOKUPS_PER_ROW_MIN
        ):
            outcome = "left_parked_budget_or_deadline"
            detail = "adjudicator max_lookups or deadline reached before this row"
        else:
            attempted = True
            resolved_row = False
            try:
                outcome, detail = _adjudicate_one_parked_fill(
                    lane,
                    data,
                    execution_id=eid,
                    order_id=oid,
                    tx_time=tx_raw,
                    decisions=decisions,
                    override_by_cid=override_by_cid,
                    lookup_budget=lookup_budget,
                    deadline_mono=deadline_mono,
                    parent_cache=parent_cache,
                    dry_run=dry_run,
                    group_owners=group_owners,
                    identity=identity,
                    test_groups=test_groups,
                    duckdb_lock_attempts=duckdb_lock_attempts,
                    now_utc=now_utc,
                )
                if outcome == "owned_recorded":
                    recorded_exec.add(eid)
                if outcome == _TEST_ORDER_FILL_REASON and (
                    test_group := _order_group_key(parent_cache.get(f"order:{oid}"))
                ):
                    # A later leg of this test bracket in the same run is a test too.
                    test_groups.add(test_group)
                resolved_row = outcome in _PARKED_RESOLVING_OUTCOMES
            finally:
                # Any attempted row that did not resolve (including one that raised) is stamped,
                # so an unexpected error can never wedge the head of the queue. Rows never tried
                # (budget/deadline hit before them) keep their place in the queue. A stamp failure
                # while a primary exception (e.g. HTTP 401/403) unwinds never masks it.
                if not resolved_row and has_attempt_cols and not dry_run:
                    primary_exc = sys.exc_info()[1]
                    attempt_at = (now_utc or datetime.now(UTC)).astimezone(UTC).replace(tzinfo=None)
                    try:
                        with open_bounded_duckdb(
                            lane.duckdb_path, lock_attempts=duckdb_lock_attempts
                        ) as conn:
                            conn.execute(
                                "UPDATE paper_parked_fills SET last_adjudication_attempt_utc = ?, "
                                "adjudication_attempts = COALESCE(adjudication_attempts, 0) + 1 "
                                "WHERE lane = ? AND execution_id = ? AND resolved_at_utc IS NULL",
                                [attempt_at, lane.account, eid],
                            )
                    except Exception:
                        if primary_exc is None:
                            raise
                        LOG.warning(
                            "Lane %s failed to stamp the adjudication attempt of execution_id=%s "
                            "while unwinding primary exception %r; preserving primary exception",
                            lane.account,
                            eid,
                            primary_exc,
                            exc_info=True,
                        )
        would_resolve = outcome in _PARKED_RESOLVING_OUTCOMES
        if would_resolve and not dry_run:
            stamp = (now_utc or datetime.now(UTC)).astimezone(UTC).isoformat()
            # NULL, never ``''``, for an order without a group (or one not read in this run).
            row_group = _order_group_key(parent_cache.get(f"order:{oid}")) or None
            with open_bounded_duckdb(lane.duckdb_path, lock_attempts=duckdb_lock_attempts) as conn:
                conn.execute(
                    "UPDATE paper_parked_fills SET resolved_at_utc = ?, resolution_reason = ?, "
                    "resolution_audit_ref = ?, order_group_id = COALESCE(order_group_id, ?) "
                    "WHERE lane = ? AND execution_id = ? AND resolved_at_utc IS NULL",
                    [stamp, outcome, audit_ref, row_group, lane.account, eid],
                )
        summary[outcome] += 1
        record = {
            "event": "parked_fill_adjudication",
            "lane": lane.account,
            "execution_id": eid,
            "order_id": oid,
            "outcome": outcome,
            "resolved": would_resolve and not dry_run,
            "would_resolve": would_resolve,
            "dry_run": dry_run,
            "detail": detail,
            "owner_cid": (
                detail.removeprefix(_OWNER_CID_DETAIL_PREFIX)
                if outcome == "owned_recorded"
                and detail is not None
                and detail.startswith(_OWNER_CID_DETAIL_PREFIX)
                else None
            ),
            "audit_ref": audit_ref,
            "row_index": idx,
            "attempt_stamped": attempted and has_attempt_cols and not dry_run and not would_resolve,
        }
        outcomes.append(record)
        LOG.warning("%s", json.dumps(record, sort_keys=True))
    remaining = 0
    if Path(lane.duckdb_path).exists():
        with open_bounded_duckdb(
            lane.duckdb_path,
            read_only=dry_run or writes_end_at_deadline,
            lock_attempts=duckdb_lock_attempts,
        ) as conn:
            remaining = _count_unresolved_parked_fills(conn, lane.account)
    summary.update(
        {
            "lane": lane.account,
            "audit_ref": audit_ref,
            "dry_run": dry_run,
            "rows_loaded": len(rows),
            "offset": off,
            "rows_would_resolve": sum(1 for o in outcomes if o["would_resolve"]),
            "lookups_used": max(0, int(max_lookups)) - lookup_budget[0],
            "unresolved_parked_fills_remaining": remaining,
            "outcomes": outcomes,
        }
    )
    LOG.warning(
        "%s",
        json.dumps(
            {"event": "parked_fill_adjudication_summary"}
            | {k: v for k, v in summary.items() if k != "outcomes"},
            sort_keys=True,
            default=str,
        ),
    )
    return summary


# The observe cycle's parked-fill step: rows and lookups per cycle, the deadline bounds, the least
# time it starts with, and the attempts of every ledger open. Measured from each cycle's observer
# block in the observe job's journal (1,145 cycles, 2026-12-09 04:00 to 19:16 EST):
# previous_source_age_s p05 41.1, p50 45.5, p95 48.9, so io_budget (ObserverCycle) is 15.0 s at
# p50, 16.9 s at p95, 20.2 s at most; account_refresh p50 2.50, p95 3.67, max 3.87 s (regular
# hours p50 3.54); the I/O stages after it (discover, sweep, sip, vix, borrow, opra,
# news_and_corporate_actions, sec) summed p50 7.04, p95 8.41, p99 9.52, max 11.76 s (regular
# hours p95 9.13, p99 10.47); I/O budget left after all of them min 2.17, p05 3.54, p50 6.14 s.
# With a 10 s reserve the step can start on every one of those cycles (with 16 s, on 1); ranking
# and writes run after the I/O cutoff and are not part of it. The step also ends the observer
# reconcile headroom (2 s) before the account_refresh stage's deadline, for the last lane's
# status write and UI export that follow it inside the stage.
_OBSERVE_STEP_MAX_ROWS = 3
_OBSERVE_STEP_MAX_LOOKUPS = 16
_OBSERVE_STEP_MAX_SECS = 3.0
_OBSERVE_STEP_MIN_SECS = 0.75
_OBSERVE_STEP_SCAN_RESERVE_SECS = 10.0
_OBSERVE_STEP_DUCKDB_LOCK_ATTEMPTS = 2


def _observe_adjudicate_parked_fills(
    lane: AlpacaPaperLane, data: Any, *, now: float
) -> tuple[int | None, str | None]:
    """Try up to three open parked fills of a PAPER lane under the observe cycle's own lock.

    ``D = min(now + 3.0, io_deadline - R, stage deadline - 2.0)`` over the mounted observer cycles
    (``deadline``: the account_refresh stage's own); under 0.75 s nothing is read.
    Rows are picked read-only in the adjudicator's rotating order; none means no broker call.
    No ledger work starts after D but finishing the row in flight and a read-only closing count.
    ``adjudicate_parked_fills`` would wait on the lock the cycle holds, so the locked body runs
    directly. Any exception but 401/403 is a counted fault, returned as text. Returns
    ``(unresolved parked fills remaining, fault)``; ``(None, None)`` when nothing was tried.
    """
    deadline = now + _OBSERVE_STEP_MAX_SECS
    for cycle in _mounted_observer_cycles(lane.trading_client, data):
        for attr, margin in (
            ("io_deadline", _OBSERVE_STEP_SCAN_RESERVE_SECS),
            ("deadline", _OBSERVER_RECONCILE_HEADROOM_SECS),
        ):
            bound = getattr(cycle, attr, None)
            if isinstance(bound, (int, float)) and not isinstance(bound, bool):
                deadline = min(deadline, float(bound) - margin)
    available = deadline - now
    if available < _OBSERVE_STEP_MIN_SECS:
        LOG.warning("Lane %s parked-fill step skipped: available_s=%.3f", lane.account, available)
        return None, None
    attempts = _OBSERVE_STEP_DUCKDB_LOCK_ATTEMPTS
    prior_failures = _snapshot_observer_failures(lane.trading_client, data)
    remaining: int | None = None
    fault: str | None = None
    try:
        with open_bounded_duckdb(lane.duckdb_path, read_only=True, lock_attempts=attempts) as conn:
            tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
            ids = (
                [
                    str(r[0])
                    for r in conn.execute(
                        _PARKED_SELECT_ROTATING,
                        [lane.account, None, None, _OBSERVE_STEP_MAX_ROWS, 0],
                    ).fetchall()
                ]
                if "paper_parked_fills" in tables
                else []
            )
        if ids and time.monotonic() < deadline:
            with _clamp_observer_deadlines(deadline, lane.trading_client, data):
                audit_ref = _validate_paper_adjudication_lane(
                    lane, f"observe-auto:{datetime.now(UTC).isoformat()}"
                )
                _verify_paper_lane_broker_identity(lane, lock_attempts=attempts)
                if time.monotonic() < deadline:  # the identity check may have reached D
                    summary = _adjudicate_parked_fills_locked(
                        lane,
                        data,
                        audit_ref=audit_ref,
                        max_rows=_OBSERVE_STEP_MAX_ROWS,
                        max_lookups=_OBSERVE_STEP_MAX_LOOKUPS,
                        deadline_mono=deadline,
                        execution_ids=ids,
                        now_utc=None,
                        dry_run=False,
                        duckdb_lock_attempts=attempts,
                        writes_end_at_deadline=True,
                    )
                    remaining = int(summary["unresolved_parked_fills_remaining"])
    except Exception as exc:
        if _is_fail_closed_auth_error(exc):
            raise
        lane.counters["parked_adjudication_step_faults"] = (
            lane.counters.get("parked_adjudication_step_faults", 0) + 1
        )
        fault = f"parked_fill_step {type(exc).__name__}: {exc}"[:240]
        LOG.warning("Lane %s parked-fill step fault: %s", lane.account, fault, exc_info=True)
    finally:
        _clear_handled_observer_failure(lane.trading_client, data, prior_failures=prior_failures)
        LOG.warning(
            "Lane %s parked-fill step: available_s=%.3f elapsed_s=%.3f remaining=%s",
            lane.account,
            available,
            time.monotonic() - now,
            remaining,
        )
    return remaining, fault


def _observe_parked_step_outcome(
    lane: AlpacaPaperLane,
    data: Any,
    state: tuple[bool | None, str | None, int | None],
    *,
    run: bool,
) -> tuple[bool | None, str | None, int | None]:
    """The lane's ``state`` (clean, error, parked count) after the parked-fill step.

    The step runs (``run``: the last rotated lane, no handled reconcile fault) on a PAPER lane
    with parked fills after a reconcile that neither deferred nor left backlog; the lane's own
    reconcile deadline plays no part. The remaining count replaces the parked count; a step
    fault fails the lane with its text.
    """
    parked_count = state[2]
    outcome = last_reconcile_outcome(lane)
    if (
        not run
        or getattr(lane, "environment", None) != "PAPER"
        or (parked_count or 0) <= 0
        or outcome is None
        or outcome.get("zero_progress_deferral")
        or outcome.get("backlog_remaining")
    ):
        return state
    remaining, fault = _observe_adjudicate_parked_fills(lane, data, now=time.monotonic())
    if fault is not None:
        lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
        return False, fault, parked_count
    if remaining is None:
        return state
    lane.counters["reconcile_parked_fills_count"] = remaining
    return (
        (True, None, 0)
        if remaining == 0
        else (False, f"unresolved_parked_fills={remaining}", remaining)
    )


def adjudicate_parked_fills(
    lane: AlpacaPaperLane,
    data: Any,
    *,
    manifest_dir: Path,
    audit_ref: str,
    max_rows: int = _DEFAULT_ADJUDICATE_MAX_ROWS,
    max_lookups: int = _DEFAULT_ADJUDICATE_MAX_LOOKUPS,
    deadline_mono: float | None = None,
    execution_ids: Sequence[str] | None = None,
    now_utc: datetime | None = None,
    dry_run: bool = False,
    lock_attempts: int = 30,
    lock_retry_base_sec: float = 0.1,
    offset: int = 0,
) -> dict[str, Any]:
    """Broker-backed, locked, bounded adjudication of one PAPER lane's unresolved parked fills.

    Holds ``.paper_farm_observe_cycle.lock`` so it never races ``--observe``. Before the first
    lookup it verifies the broker account id against the lane's ledger identity and refuses a
    missing or empty ``paper_entry_decisions``. For each row with ``resolved_at_utc IS NULL``
    (least-recently-attempted, then oldest first; ``offset`` rows skipped, at most ``max_rows``)
    it routes strictly:

    * already in ``paper_tca_fills`` (same ``execution_id``, or a legacy NULL-``execution_id``
      row for the order): ``owned_already_recorded``, no second TCA insert;
    * else the FILL activity is re-fetched first (paginated), then the order:
    * owned (direct entry decision or ``exit_context`` proof): the live-path sanity checks run,
      ``record_broker_fill`` writes TCA (idempotent on ``(account, execution_id)``), then the row
      is stamped ``owned_recorded``;
    * ``exit_context`` returned ``None`` (no candidate parent matched, none 404ed):
      ``adjudicated_unowned``;
    * a ``replaces`` ancestor 404 (``replaces_ancestor_404``, a distinct label that never
      resolves), the order itself 404 (``left_parked_order_404``), a (candidate) parent 404
      (``left_parked_parent_404``), a permanent non-auth 4xx (``left_parked_broker_4xx``),
      ``ValueError``, a deferred, capped or cyclic ``exit_context``, a missing FILL activity, a
      transient broker fault, or the ``max_lookups``/``deadline_mono`` bound: the row stays
      parked; an attempted row that stays parked is stamped with its attempt time and count so
      later runs rotate past it.

    Auth (401/403) and other permanent broker errors raise. With ``dry_run`` the full routing
    runs but nothing is written to DuckDB (every connection read-only, no DDL) and
    ``lane.counters`` is untouched. Returns a structured summary with per-row outcomes.
    """
    audit_s = _validate_paper_adjudication_lane(lane, audit_ref)
    if int(offset) < 0:
        raise ValueError(f"offset must be >= 0, got {offset!r}")
    eff_deadline = (
        deadline_mono
        if deadline_mono is not None
        else time.monotonic() + _DEFAULT_ADJUDICATE_DEADLINE_SECS
    )
    with _observe_cycle_lock(
        Path(manifest_dir) / ".paper_farm_observe_cycle.lock",
        attempts=lock_attempts,
        retry_base_sec=lock_retry_base_sec,
    ):
        _verify_paper_lane_broker_identity(lane)
        return _adjudicate_parked_fills_locked(
            lane,
            data,
            audit_ref=audit_s,
            max_rows=max_rows,
            max_lookups=max_lookups,
            deadline_mono=eff_deadline,
            execution_ids=execution_ids,
            now_utc=now_utc,
            dry_run=dry_run,
            offset=offset,
        )


def _order_activity_window(order: Any) -> tuple[datetime, datetime] | None:
    """Return a FILL-activity window for one order, or None without a fill timestamp.

    It ends just after ``filled_at`` (else ``updated_at``) and starts just before
    ``submitted_at``, clamped to the trailing 24h before the end. Partial fills of a long-lived
    (e.g. GTC) order older than that 24h fall outside the window; they are not recovered, and
    ``_backfill_qty_outcome`` reports the shortfall as ``qty_mismatch``.
    """
    end = _normalize_utc_dt(getattr(order, "filled_at", None)) or _normalize_utc_dt(
        getattr(order, "updated_at", None)
    )
    if end is None:
        return None
    submitted = _normalize_utc_dt(getattr(order, "submitted_at", None))
    start = (
        max(submitted, end - _BACKFILL_MAX_WINDOW)
        if submitted is not None and submitted <= end
        else end
    )
    pad = timedelta(seconds=_PARKED_FILL_ACTIVITY_WINDOW_SECS)
    return start - pad, end + pad


def _backfill_qty_outcome(
    order_id: str,
    fills: Sequence[Mapping[str, Any]],
    order_filled_qty: Decimal | None,
    *,
    truncated: bool,
) -> dict[str, Any]:
    """Sum one order's recovered FILL quantities and compare them with the order's ``filled_qty``.

    ``qty_mismatch`` is None when the order's ``filled_qty`` is unknown (window mode, or a
    non-numeric broker value), else True whenever the recovered executions do not add up to it,
    so a partial fill outside the paged window is reported instead of silently missed.
    """
    by_exec: dict[str, Decimal] = {}
    for fill in fills:
        eid = str(fill.get("id") or "").strip()
        by_exec[eid] = _finite_decimal(fill.get("qty")) or Decimal(0)
    recovered = sum(by_exec.values(), Decimal(0))
    return {
        "order_id": order_id,
        "status": "fetched",
        "fills": len(by_exec),
        "recovered_qty": str(recovered),
        "order_filled_qty": str(order_filled_qty) if order_filled_qty is not None else None,
        "qty_mismatch": None if order_filled_qty is None else recovered != order_filled_qty,
        "truncated": truncated,
    }


def backfill_skipped_fills(
    lane: AlpacaPaperLane,
    data: Any,
    *,
    manifest_dir: Path,
    audit_ref: str,
    order_ids: Sequence[str] | None,
    window_start: datetime | str | None = None,
    window_end: datetime | str | None = None,
    max_pages: int = _DEFAULT_BACKFILL_MAX_PAGES,
    max_rows: int = _DEFAULT_ADJUDICATE_MAX_ROWS,
    max_lookups: int = _DEFAULT_ADJUDICATE_MAX_LOOKUPS,
    deadline_mono: float | None = None,
    now_utc: datetime | None = None,
    dry_run: bool = False,
    lock_attempts: int = 30,
    lock_retry_base_sec: float = 0.1,
) -> dict[str, Any]:
    """Recover broker fills of explicit orders a past reconcile skipped, never moving the cursor.

    ``order_ids`` is required and non-empty (``ValueError`` before any broker call), so a
    backfill can never park every unrecorded fill of a window; the ids are lowercased here (the
    broker's form), so no caller can miss on case. Under the observe-cycle lock,
    after the ledger identity check and the ``paper_entry_decisions`` fail-closed check:

    * without a window, each order is fetched by id (bounded by ``max_lookups`` and
      ``deadline_mono``) and its FILL activities are paged from ``submitted_at`` (clamped to the
      24h before the fill) to ``filled_at``/``updated_at``; an order with a legacy
      NULL-``execution_id`` TCA row is skipped before any lookup; the recovered quantities are
      summed per order against ``filled_qty`` (``backfill_qty_mismatches``); a non-auth broker
      or transport error on one order is recorded in ``backfill_order_errors`` and the remaining
      orders still run, while 401/403 raises;
    * with ``window_start``/``window_end`` (both, ``start < end``, at most 24h) the window's
      FILL activities are paged and filtered to ``order_ids``.

    Fills already in ``paper_tca_fills`` are skipped; the rest are parked with reason
    ``pr306_skipped_backfill`` (idempotent on ``(lane, execution_id)``) and routed through the
    same adjudicator. ``paper_activity_cursor`` is never read or written. With ``dry_run``
    nothing is parked or written; the would-be outcomes are reported.
    """
    audit_s = _validate_paper_adjudication_lane(lane, audit_ref)
    # Broker order ids are lowercase; every comparison below (the legacy skip, the FILL filter)
    # uses that form, whatever case the caller passed.
    id_list = list(
        dict.fromkeys(str(o).strip().lower() for o in (order_ids or ()) if str(o).strip())
    )
    if not id_list:
        raise ValueError(
            "Backfill requires a non-empty order_ids list; it never parks every unrecorded "
            "fill of a window"
        )
    if (window_start is None) != (window_end is None):
        raise ValueError("Backfill window needs both window_start and window_end, or neither")
    window: tuple[datetime, datetime] | None = None
    if window_start is not None and window_end is not None:
        start = _parse_aware_utc(window_start, name="window_start")
        end = _parse_aware_utc(window_end, name="window_end")
        if not start < end or end - start > _BACKFILL_MAX_WINDOW:
            raise ValueError("Backfill window must satisfy start < end and span at most 24h")
        window = (start, end)
    eff_deadline = (
        deadline_mono
        if deadline_mono is not None
        else time.monotonic() + _DEFAULT_ADJUDICATE_DEADLINE_SECS
    )
    broker = lane.trading_client
    id_filter = set(id_list)
    with _observe_cycle_lock(
        Path(manifest_dir) / ".paper_farm_observe_cycle.lock",
        attempts=lock_attempts,
        retry_base_sec=lock_retry_base_sec,
    ):
        _verify_paper_lane_broker_identity(lane)
        with open_bounded_duckdb(lane.duckdb_path, read_only=dry_run) as conn:
            _load_adjudication_decisions(conn)
            recorded_exec, legacy_orders = _load_recorded_tca_keys(conn, lane.account)
        budget = [max(0, int(max_lookups))]
        fetched: list[dict[str, Any]] = []
        pages = 0
        truncated = False
        orders_legacy_skipped: list[str] = []
        orders_not_found: list[str] = []
        orders_without_fill_time: list[str] = []
        orders_not_reached: list[str] = []
        order_errors: list[dict[str, Any]] = []
        order_outcomes: dict[str, dict[str, Any]] = {}
        if window is not None:
            window_fills, pages, truncated = _fetch_fill_activity_pages(
                broker,
                after=window[0],
                until=window[1],
                lookup_budget=budget,
                deadline_mono=eff_deadline,
                max_pages=max_pages,
            )
            fetched = [f for f in window_fills if str(f.get("order_id") or "") in id_filter]
            for oid in id_list:
                order_outcomes[oid] = _backfill_qty_outcome(
                    oid,
                    [f for f in fetched if str(f.get("order_id") or "") == oid],
                    None,
                    truncated=truncated,
                )
        else:
            for oid in id_list:
                if oid in legacy_orders:
                    orders_legacy_skipped.append(oid)
                    order_outcomes[oid] = {"order_id": oid, "status": "legacy_skipped"}
                    continue
                if budget[0] < _ADJUDICATE_LOOKUPS_PER_ROW_MIN or time.monotonic() >= eff_deadline:
                    truncated = True
                    orders_not_reached.append(oid)
                    order_outcomes[oid] = {"order_id": oid, "status": "not_reached"}
                    continue
                budget[0] -= 1
                try:
                    order = broker.get_order_by_id(oid)
                    bounds = _order_activity_window(order)
                    if bounds is None:
                        orders_without_fill_time.append(oid)
                        order_outcomes[oid] = {"order_id": oid, "status": "no_fill_time"}
                        continue
                    order_fills, order_pages, order_truncated = _fetch_fill_activity_pages(
                        broker,
                        after=bounds[0],
                        until=bounds[1],
                        lookup_budget=budget,
                        deadline_mono=eff_deadline,
                        max_pages=max_pages,
                    )
                except (APIError, ObserverRequestException, TimeoutError, ConnectionError) as exc:
                    # Auth fails closed for the whole backfill; any other broker/transport fault
                    # on one order is recorded and the remaining requested orders still run.
                    if _is_fail_closed_auth_error(exc):
                        raise
                    status = _http_status_code(exc)
                    if status == 404:
                        orders_not_found.append(oid)
                    err = {
                        "order_id": oid,
                        "http_status": status,
                        "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                    }
                    order_errors.append(err)
                    order_outcomes[oid] = {
                        "order_id": oid,
                        "status": "not_found_404" if status == 404 else "error",
                        "error": err["error"],
                    }
                    continue
                pages += order_pages
                truncated = truncated or order_truncated
                own_fills = [f for f in order_fills if str(f.get("order_id") or "") == oid]
                fetched.extend(own_fills)
                order_outcomes[oid] = _backfill_qty_outcome(
                    oid,
                    own_fills,
                    _finite_decimal(getattr(order, "filled_qty", None)),
                    truncated=order_truncated,
                )
        seen_order_ids = {str(f.get("order_id") or "") for f in fetched}
        pending: dict[str, dict[str, Any]] = {}
        already_recorded = 0
        for fill in fetched:
            eid = str(fill.get("id") or "").strip()
            if not eid:
                raise ValueError("Broker FILL activity without an id")
            if eid in recorded_exec or str(fill.get("order_id") or "") in legacy_orders:
                already_recorded += 1
                continue
            pending.setdefault(eid, fill)
        if pending and not dry_run:
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                ensure_parked_fills_table(conn)
                conn.begin()
                try:
                    for fill in pending.values():
                        _park_reconcile_fill(
                            conn,
                            lane_account=lane.account,
                            fill=fill,
                            order=None,
                            reason=_BACKFILL_PARK_REASON,
                            details={
                                "audit_ref": audit_s,
                                "backfill_mode": "window" if window is not None else "order_ids",
                                "window_start": window[0].isoformat() if window else None,
                                "window_end": window[1].isoformat() if window else None,
                            },
                        )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
        pending_rows = [
            (eid, str(f.get("order_id") or ""), f.get("transaction_time"))
            for eid, f in pending.items()
        ]
        summary = _adjudicate_parked_fills_locked(
            lane,
            data,
            audit_ref=audit_s,
            max_rows=max_rows,
            max_lookups=budget[0],
            deadline_mono=eff_deadline,
            execution_ids=list(pending),
            now_utc=now_utc,
            dry_run=dry_run,
            pending_rows=pending_rows if dry_run else None,
        )
    summary.update(
        {
            "backfill_mode": "window" if window is not None else "order_ids",
            "backfill_window_start": window[0].isoformat() if window else None,
            "backfill_window_end": window[1].isoformat() if window else None,
            "backfill_pages": pages,
            "backfill_window_truncated": truncated,
            "backfill_fills_seen": len(fetched),
            "backfill_already_recorded": already_recorded,
            "backfill_parked_or_pending": len(pending),
            "backfill_orders_legacy_skipped": orders_legacy_skipped,
            "backfill_orders_not_found_404": orders_not_found,
            "backfill_orders_without_fill_time": orders_without_fill_time,
            "backfill_orders_not_reached": orders_not_reached,
            "backfill_order_ids_not_seen": sorted(
                id_filter - seen_order_ids - set(orders_legacy_skipped)
            ),
            "backfill_order_errors": order_errors,
            "backfill_order_outcomes": [order_outcomes[o] for o in id_list if o in order_outcomes],
            "backfill_qty_mismatches": sorted(
                o for o, rec in order_outcomes.items() if rec.get("qty_mismatch") is True
            ),
        }
    )
    LOG.warning(
        "%s",
        json.dumps(
            {k: v for k, v in summary.items() if k != "outcomes"}, sort_keys=True, default=str
        ),
    )
    return summary


def _stamp_activity_cursor_caught_up(
    conn: Any,
    account: str,
    existing_token: str | None,
    now_iso: str,
) -> None:
    """Stamp ``last_caught_up_utc`` when a pass reached broker head, even with parked faults.

    Liveness only: it never claims a clean reconcile (``last_reconcile_ok_utc`` stays gated on
    zero unresolved parked fills), so a quiet caught-up lane stops reading as a stalled cursor.
    """
    if existing_token is not None:
        conn.execute(
            "UPDATE paper_activity_cursor SET last_caught_up_utc=? WHERE account=?",
            [now_iso, account],
        )
    else:
        conn.execute(
            "INSERT INTO paper_activity_cursor "
            "(account, page_token, updated_at_utc, last_tx_utc, last_reconcile_ok_utc, "
            "last_caught_up_utc) VALUES (?, '', NULL, NULL, NULL, ?) "
            "ON CONFLICT(account) DO UPDATE SET "
            "last_caught_up_utc = EXCLUDED.last_caught_up_utc",
            [account, now_iso],
        )


def _commit_reconcile_checkpoint(
    duckdb_path: Path,
    *,
    lane_account: str,
    cursor_fill: Mapping[str, Any],
    parked_fills: Sequence[tuple[Mapping[str, Any], Any | None, str, Mapping[str, Any]]] = (),
    unattributable_fills: Sequence[
        tuple[Mapping[str, Any], Any | None, str, Mapping[str, Any]]
    ] = (),
    mark_clean_ok: bool = False,
) -> int:
    """Atomically persist any pending parked fills and advance ``paper_activity_cursor``.

    ``unattributable_fills`` (``(fill, order, resolution_reason, details)``) are fills of purged
    broker orders or of test scripts' orders (``test_order_fill``): each is inserted in the same
    transaction as a terminal row
    (``resolved_at_utc`` set, idempotent on ``(lane, execution_id)``), so it is never counted
    as unresolved and never withholds ``last_reconcile_ok_utc``. One WARNING is logged per row
    actually inserted, after the commit.
    """
    token = str(cursor_fill["id"])
    last_tx_utc = str(cursor_fill.get("transaction_time") or "")
    now_iso = datetime.now(UTC).isoformat()
    recorded_unattributable: list[tuple[str, str, str]] = []
    with open_bounded_duckdb(duckdb_path) as conn:
        conn.begin()
        try:
            for p_fill, p_order, p_reason, p_details in parked_fills:
                _park_reconcile_fill(
                    conn,
                    lane_account=lane_account,
                    fill=p_fill,
                    order=p_order,
                    reason=p_reason,
                    details=p_details,
                    # A refused owned fill always leaves an open fault (Audit 799).
                    reopen_resolved=p_reason == INTEGRITY_ERROR_PARK_REASON,
                )
            for u_fill, u_order, u_reason, u_details in unattributable_fills:
                if _park_reconcile_fill(
                    conn,
                    lane_account=lane_account,
                    fill=u_fill,
                    order=u_order,
                    reason=u_reason,
                    details=u_details,
                    resolution_reason=u_reason,
                ):
                    recorded_unattributable.append(
                        (str(u_fill.get("id") or ""), str(u_fill.get("order_id") or ""), u_reason)
                    )
            unresolved_parked = _count_unresolved_parked_fills(conn, lane_account)
            if mark_clean_ok and unresolved_parked == 0 and not parked_fills:
                conn.execute(
                    "INSERT OR REPLACE INTO paper_activity_cursor "
                    "(account, page_token, updated_at_utc, last_tx_utc, last_reconcile_ok_utc) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [lane_account, token, now_iso, last_tx_utc or None, now_iso],
                )
            else:
                conn.execute(
                    "INSERT INTO paper_activity_cursor "
                    "(account, page_token, updated_at_utc, last_tx_utc, last_reconcile_ok_utc) "
                    "VALUES (?, ?, ?, ?, NULL) "
                    "ON CONFLICT(account) DO UPDATE SET "
                    "page_token = EXCLUDED.page_token, "
                    "updated_at_utc = EXCLUDED.updated_at_utc, "
                    "last_tx_utc = EXCLUDED.last_tx_utc",
                    [lane_account, token, now_iso, last_tx_utc or None],
                )
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    for u_eid, u_oid, u_reason in recorded_unattributable:
        if u_reason == _TEST_ORDER_FILL_REASON:
            LOG.warning(
                "Lane %s recorded test-order fill execution_id=%s order_id=%s: an order a test "
                "script placed outside the engine's ledger, so the fill is a terminal "
                "paper_parked_fills row (%s), counted and not a reconcile fault",
                lane_account,
                u_eid,
                u_oid,
                u_reason,
            )
            continue
        LOG.warning(
            "Lane %s recorded unattributable fill execution_id=%s order_id=%s reason=%s: the "
            "broker order is gone (HTTP 404), so the fill is a terminal paper_parked_fills row "
            "and not a reconcile fault",
            lane_account,
            u_eid,
            u_oid,
            u_reason,
        )
    return unresolved_parked


def _touch_activity_cursor_ok(
    conn: Any,
    account: str,
    existing_token: str | None,
    now_iso: str,
) -> None:
    """Stamp ``last_reconcile_ok_utc`` on clean reconcile passes without erasing cursor fields."""
    if existing_token is not None:
        conn.execute(
            "UPDATE paper_activity_cursor SET last_reconcile_ok_utc=? WHERE account=?",
            [now_iso, account],
        )
    else:
        conn.execute(
            "INSERT INTO paper_activity_cursor "
            "(account, page_token, updated_at_utc, last_tx_utc, last_reconcile_ok_utc) "
            "VALUES (?, '', NULL, NULL, ?) "
            "ON CONFLICT(account) DO UPDATE SET "
            "last_reconcile_ok_utc = EXCLUDED.last_reconcile_ok_utc",
            [account, now_iso],
        )


def _load_reconcile_decisions(
    conn: Any,
) -> tuple[dict[str, tuple[Any, ...]], dict[str, bool]]:
    """Load admitted entry decisions (keyed by client_order_id) and their breaker-override flags.

    Shared by ``reconcile_fills`` and the parked-fill adjudicator so both attribute against the
    exact same decision set. Requires ``paper_entry_decisions`` to exist.
    """
    ed_cols = {str(c).lower() for c in conn.table("paper_entry_decisions").columns}
    has_close_cause = "close_cause" in ed_cols
    has_status = "status" in ed_cols
    if has_close_cause and has_status:
        decision_rows = conn.execute(
            "SELECT client_order_id,symbol,side,decision_price,arrival_price,session,"
            "origin,annual_rate,prior_close,decided_at FROM paper_entry_decisions "
            "WHERE (close_cause IS NULL OR NOT starts_with(close_cause, ?)) "
            "AND (status IS NULL OR lower(status) NOT IN ('rejected', 'entry_rejected'))",
            [_ENTRY_REJECT_CAUSE_PREFIX],
        ).fetchall()
    elif has_close_cause:
        decision_rows = conn.execute(
            "SELECT client_order_id,symbol,side,decision_price,arrival_price,session,"
            "origin,annual_rate,prior_close,decided_at FROM paper_entry_decisions "
            "WHERE (close_cause IS NULL OR NOT starts_with(close_cause, ?))",
            [_ENTRY_REJECT_CAUSE_PREFIX],
        ).fetchall()
    elif has_status:
        decision_rows = conn.execute(
            "SELECT client_order_id,symbol,side,decision_price,arrival_price,session,"
            "origin,annual_rate,prior_close,decided_at FROM paper_entry_decisions "
            "WHERE (status IS NULL OR lower(status) NOT IN ('rejected', 'entry_rejected'))"
        ).fetchall()
    else:
        decision_rows = conn.execute(
            "SELECT client_order_id,symbol,side,decision_price,arrival_price,session,"
            "origin,annual_rate,prior_close,decided_at FROM paper_entry_decisions"
        ).fetchall()
    decisions: dict[str, tuple[Any, ...]] = {row[0]: tuple(row[1:]) for row in decision_rows}
    override_by_cid: dict[str, bool] = {}
    if "taken_under_paper_breaker_override" in ed_cols:
        override_by_cid = {
            str(r[0]): bool(r[1])
            for r in conn.execute(
                "SELECT client_order_id, COALESCE(taken_under_paper_breaker_override, FALSE) "
                "FROM paper_entry_decisions"
            ).fetchall()
            if r and r[0] is not None
        }
    return decisions, override_by_cid


def _load_decision_group_owners(
    conn: Any, decisions: Mapping[str, tuple[Any, ...]]
) -> dict[str, str]:
    """Map each entry decision's broker order group id to its client order id.

    Read-only and DDL-free. A ledger without a ``paper_entry_decisions`` table (a fresh or
    empty file) and one without the ``oto_group_id`` column (created before it existed) both
    yield ``{}`` without raising, and behave as before. A group id is kept only when exactly one
    decision row carries it and that decision is in ``decisions`` (so not a rejected entry) and
    is not an ``adopted-`` one. Everything left out is a miss, and a miss only means the normal
    walk attributes the fill.
    """
    tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
    if "paper_entry_decisions" not in tables:
        return {}
    cols = {str(c).lower() for c in conn.table("paper_entry_decisions").columns}
    if "oto_group_id" not in cols:
        return {}
    cids_by_group: dict[str, list[str]] = {}
    for raw_group, cid in conn.execute(
        "SELECT oto_group_id, client_order_id FROM paper_entry_decisions "
        "WHERE oto_group_id IS NOT NULL"
    ).fetchall():
        key = str(raw_group or "").strip().lower()
        if key:
            cids_by_group.setdefault(key, []).append(str(cid))
    return {
        key: cids[0]
        for key, cids in cids_by_group.items()
        if len(cids) == 1 and cids[0] in decisions and not cids[0].startswith("adopted-")
    }


def _owned_broker_fill_record_kwargs(
    fill: Mapping[str, Any],
    order: Any,
    context: tuple[Any, ...],
    override_by_cid: Mapping[str, bool],
) -> dict[str, Any]:
    """Run the live-path sanity checks for one owned execution; return its ``record_broker_fill``
    keyword arguments. Pure: no broker call, no DuckDB access. Any disagreement raises
    ``ValueError``.
    """
    sym, side, decision, arrival, session, origin, rate, prior_close, _ = context
    expected = "buy" if side == "LONG" else "sell"
    if (
        fill["symbol"] != sym
        or order.side.value != expected
        or fill["side"].removesuffix("_short") != expected
        or not fill["id"]
    ):
        raise ValueError("Broker execution disagrees with stored entry decision")
    qty = Decimal(fill["qty"])
    cumulative = Decimal(fill["cum_qty"])
    if not 0 < qty <= cumulative:
        raise ValueError("Invalid broker execution quantity")
    if side == "SHORT" and origin not in _DIRECT_SHORT_ETB_ORIGINS and origin != "PROTECTIVE_EXIT":
        raise ValueError("Short borrow evidence missing")
    # ETB Trading API shares have zero borrow fee. Never infer an HTB rate.
    # Use executed shares for each fill slice; each activity has its own price.
    owner_cid = getattr(context, "owner_cid", None) or getattr(order, "client_order_id", "")
    owner_cid_str = str(owner_cid or "").strip() or None
    taken_override = (
        False if origin == "PROTECTIVE_EXIT" else override_by_cid.get(str(owner_cid or ""), False)
    )
    quote_status = getattr(context, "causal_quote_status", None)
    attr_status = (
        ADOPTED_EXTERNAL_RESIDUAL_STATUS
        if owner_cid_str is not None and owner_cid_str.startswith("adopted-")
        else None
    )
    return dict(
        # Stated only for a fill recorded without an arrival quote (``arrival`` is None then).
        **({"causal_quote_status": quote_status} if quote_status is not None else {}),
        **({"attribution_status": attr_status} if attr_status is not None else {}),
        **({"owner_client_order_id": owner_cid_str} if owner_cid_str is not None else {}),
        execution_id=fill["id"],
        broker_order_id=fill["order_id"],
        symbol=sym,
        side=side,
        order_qty=qty,
        filled_qty=qty,
        decision_price=decision,
        arrival_price=arrival,
        fill_price=Decimal(fill["price"]),
        borrow_tier=(
            "ETB"
            if origin in _DIRECT_SHORT_ETB_ORIGINS
            else "INVERSE_ETF"
            if origin.startswith("INVERSE_HEDGE_")
            else "NONE"
        ),
        annual_borrow_rate=rate,
        prior_close=prior_close,
        borrow_qty=round_lot_up(cumulative) - round_lot_up(cumulative - qty),
        session=session,
        ts_utc=fill["transaction_time"],
        protective_stop_mode=(
            "NATIVE_OTO_STOP" if session == "RTH" else "COLLARED_STOP_LIMIT_SUPERVISED"
        ),
        trade_date=datetime.fromisoformat(fill["transaction_time"]).astimezone(NY).date(),
        taken_under_paper_breaker_override=taken_override,
    )


def _record_owned_broker_fill(
    lane: AlpacaPaperLane,
    fill: Mapping[str, Any],
    order: Any,
    context: tuple[Any, ...],
    override_by_cid: Mapping[str, bool],
) -> None:
    """Sanity-check one owned broker execution against its decision and record it as TCA.

    The single live-path check set (symbol/side/id agreement, ``0 < qty <= cum_qty``, short
    borrow evidence) used by ``reconcile_fills`` and the parked-fill adjudicator alike; any
    disagreement raises ``ValueError``. ``record_broker_fill`` is idempotent on
    ``(account, execution_id)`` via the ``paper_fill_execution`` unique index.
    """
    lane.record_broker_fill(
        **_owned_broker_fill_record_kwargs(fill, order, context, override_by_cid)
    )


def _record_legacy_unattributed_exit_fill(
    lane: AlpacaPaperLane,
    fill: Mapping[str, Any],
    order: Any,
) -> None:
    """Record an old-format ``exit-pyr-<32hex>`` or ``exit-frac-<sym>-<ms>`` fill unattributed.

    Written from the broker execution alone with ``attribution_status='unattributed'`` and
    ``owner_client_order_id=None`` so it is counted in lane totals and broker-vs-ledger share
    parity while kept out of every per-arm and per-entry figure.
    """
    sym = str(fill.get("symbol") or getattr(order, "symbol", "") or "").strip().upper()
    raw_side = str(fill.get("side") or "").strip().lower().removesuffix("_short")
    if raw_side not in {"buy", "sell"} or not sym or not fill.get("id"):
        raise ValueError("Invalid legacy unattributed exit execution")
    qty = Decimal(str(fill["qty"]))
    cumulative = Decimal(str(fill.get("cum_qty") or fill["qty"]))
    if not 0 < qty <= cumulative:
        raise ValueError("Invalid broker execution quantity")
    fill_px = Decimal(str(fill["price"]))
    tx_raw = str(fill["transaction_time"])
    tx_dt = datetime.fromisoformat(tx_raw.replace("Z", "+00:00"))
    if tx_dt.tzinfo is None:
        tx_dt = tx_dt.replace(tzinfo=UTC)
    session = engine.classify_us_equity_session_et(int(tx_dt.timestamp() * 1e9))
    lane.record_broker_fill(
        execution_id=str(fill["id"]),
        broker_order_id=str(fill["order_id"]),
        symbol=sym,
        side="BUY" if raw_side == "buy" else "SELL",
        order_qty=qty,
        filled_qty=qty,
        decision_price=fill_px,
        arrival_price=None,
        fill_price=fill_px,
        causal_quote_status=UNATTRIBUTED_LEGACY_EXIT_QUOTE_STATUS,
        attribution_status=UNATTRIBUTED_LEGACY_EXIT_STATUS,
        owner_client_order_id=None,
        borrow_tier="NONE",
        annual_borrow_rate=Decimal("0"),
        prior_close=None,
        borrow_qty=0,
        session=session,
        ts_utc=tx_raw,
        protective_stop_mode=(
            "NATIVE_OTO_STOP" if session == "RTH" else "COLLARED_STOP_LIMIT_SUPERVISED"
        ),
        trade_date=tx_dt.astimezone(NY).date(),
        taken_under_paper_breaker_override=False,
    )


def _reconcile_unattributable_404(
    ctx: _ExitContextReplacesAncestorNotFound | _ExitContextParentOrderNotFound,
) -> tuple[str, dict[str, Any]]:
    """Return the terminal ``resolution_reason`` and details for a purged-order (404) sentinel.

    The labels are ``UNATTRIBUTABLE_FILL_RESOLUTION_REASONS`` (``paper_farm``); the fill's own
    order 404 is ``unattributable_order_404``.
    """
    if isinstance(ctx, _ExitContextReplacesAncestorNotFound):
        return "unattributable_ancestor_404", {"missing_order_id": ctx.missing_order_id}
    return "unattributable_parent_404", {"missing_order_ids": list(ctx.missing_order_ids)}


def _replacement_ref_details(order: Any) -> dict[str, Any]:
    """The order's own ``replaces`` / ``replaced_by`` references (only those set), for audit."""
    refs = {
        "replaces": _order_ref_value(getattr(order, "replaces", None)),
        "replaced_by": _order_ref_value(getattr(order, "replaced_by", None)),
    }
    return {key: ref for key, ref in refs.items() if ref is not None}


def reconcile_fills(
    lane: AlpacaPaperLane,
    data: Any = None,
    *,
    max_pages: int | None = None,
    deadline_mono: float | None = None,
    max_lookups: int | None = _DEFAULT_RECONCILE_MAX_LOOKUPS_PER_LANE,
    max_exit_context_lookups_per_order: int | None = (_DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER),
    max_replaces_hops: int | None = _DEFERRED_OWNER_CHAIN_LIMIT,
    now_utc: datetime | None = None,
    causal_quote_grace_secs: float = _OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS,
) -> int:
    """Replay broker executions against recorded entry decisions, including partial fills.

    Deduplicates against legacy ``execution_id IS NULL`` rows written by prior two-writer syncs
    so FIFO round-trip attribution is never double-counted, durably parks fills that hit
    candidate-parent fan-out or replaces-chain bounds, or whose order is one hop of a
    replacement chain (``replaces`` / ``replaced_by``) with ownership unproven, into
    ``paper_parked_fills`` as open faults before advancing the cursor (never skipping them as
    "not ours"), and honors optional ``max_pages`` / ``deadline_mono`` / ``max_lookups`` bounds
    so large backlogs drain incrementally.

    A fill whose own order, ``replaces`` ancestor or (candidate) parent is gone at the broker
    (HTTP 404) can never be attributed by any later pass. It is neither skipped silently nor
    held as an open fault: it is written as a terminal ``paper_parked_fills`` row
    (``resolved_at_utc`` set at insert, ``resolution_reason`` ``unattributable_order_404`` /
    ``unattributable_ancestor_404`` / ``unattributable_parent_404``) in the checkpoint
    transaction that moves the cursor past it, counted in the lane status
    (``unattributable_fills_count``) and logged, and the pass stays clean.

    One owned fill never holds up the fills behind it (Audit 799):

    * An owned exit whose causal arrival quote the broker does not hold keeps raising the
      deferral for ``causal_quote_grace_secs`` after its reference time (the quote may be late).
      After that it is recorded with a NULL arrival price, NULL IS figures and
      ``causal_quote_status`` as provenance: never with a later quote, and never dropped.
      ``now_utc`` is the clock of that window (the wall clock when omitted).
    * An owned fill whose ``paper_tca_fills`` insert raises a DuckDB integrity or data error
      (``duckdb.IntegrityError`` / ``duckdb.DataError``: a constraint conflict, a value the
      column cannot hold) is parked as an open ``integrity_error_parked`` fault with its full
      order and execution identity, in the checkpoint that moves the cursor past it, and
      counted (``reconcile_integrity_error_parked``). An ``execution_id`` that is already
      recorded is a duplicate replay, not a fault. Lock, transaction and I/O errors are not
      integrity errors and still raise.
    """
    with open_bounded_duckdb(lane.duckdb_path) as conn:
        tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
        ensure_parked_fills_table(conn)
        unresolved_parked_initial = _count_unresolved_parked_fills(conn, lane.account)
        if "paper_entry_decisions" not in tables:
            lane.counters["reconcile_parked_fills_count"] = unresolved_parked_initial
            if unresolved_parked_initial > 0:
                lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
            _set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": unresolved_parked_initial == 0,
                    "backlog_remaining": False,
                    "zero_progress_deferral": False,
                    "reconcile_deferred_by_deadline": False,
                    "reconcile_parked_fills_count": unresolved_parked_initial,
                    "reconcile_exit_context_capped": 0,
                    "reconcile_replaces_chain_limited": 0,
                    "reconcile_causal_filter_dropped": 0,
                    "reconcile_caught_up": False,
                    "remaining_lookups": (
                        max(0, int(max_lookups)) if max_lookups is not None else None
                    ),
                    "error": (
                        f"unresolved_parked_fills={unresolved_parked_initial}"
                        if unresolved_parked_initial > 0
                        else None
                    ),
                },
            )
            return 0
        decisions, override_by_cid = _load_reconcile_decisions(conn)
        group_owners = _load_decision_group_owners(conn, decisions)
        # PAPER: what ``_unowned_verdict`` reads, so a test script's fill becomes a counted row.
        paper_lane = getattr(lane, "environment", None) == "PAPER"
        identity = _load_decision_identity(conn) if paper_lane else _NO_DECISION_IDENTITY
        test_groups = _load_test_order_groups(conn, lane.account) if paper_lane else set()
        conn.execute(
            "CREATE TABLE IF NOT EXISTS paper_activity_cursor "
            "(account VARCHAR PRIMARY KEY, page_token VARCHAR NOT NULL, "
            "updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR)"
        )
        conn.execute(
            "ALTER TABLE paper_activity_cursor ADD COLUMN IF NOT EXISTS updated_at_utc VARCHAR"
        )
        conn.execute(
            "ALTER TABLE paper_activity_cursor ADD COLUMN IF NOT EXISTS last_tx_utc VARCHAR"
        )
        conn.execute(
            "ALTER TABLE paper_activity_cursor "
            "ADD COLUMN IF NOT EXISTS last_reconcile_ok_utc VARCHAR"
        )
        conn.execute(
            "ALTER TABLE paper_activity_cursor ADD COLUMN IF NOT EXISTS last_caught_up_utc VARCHAR"
        )
        cursor_rows = conn.execute(
            "SELECT page_token FROM paper_activity_cursor WHERE account=?", [lane.account]
        ).fetchall()
        existing_token: str | None = str(cursor_rows[0][0]) if cursor_rows else None
        if not decisions:
            # No broker poll happens on this short-circuit, so ``last_caught_up_utc`` is not
            # stamped: only a real ``/account/activities/FILL`` response proves broker head.
            now_nd = datetime.now(UTC).isoformat()
            if unresolved_parked_initial == 0:
                _touch_activity_cursor_ok(conn, lane.account, existing_token, now_nd)
            else:
                lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
            lane.counters["reconcile_parked_fills_count"] = unresolved_parked_initial
            _set_last_reconcile_outcome(
                lane,
                {
                    "reconcile_clean": unresolved_parked_initial == 0,
                    "backlog_remaining": False,
                    "zero_progress_deferral": False,
                    "reconcile_deferred_by_deadline": False,
                    "reconcile_parked_fills_count": unresolved_parked_initial,
                    "reconcile_exit_context_capped": 0,
                    "reconcile_replaces_chain_limited": 0,
                    "reconcile_causal_filter_dropped": 0,
                    "reconcile_caught_up": False,
                    "remaining_lookups": (
                        max(0, int(max_lookups)) if max_lookups is not None else None
                    ),
                    "error": (
                        f"unresolved_parked_fills={unresolved_parked_initial}"
                        if unresolved_parked_initial > 0
                        else None
                    ),
                },
            )
            return 0
        legacy_null_exec_order_ids: set[str] = set()
        if "paper_tca_fills" in tables:
            tca_cols = {str(c).lower() for c in conn.table("paper_tca_fills").columns}
            if "execution_id" in tca_cols and "broker_order_id" in tca_cols:
                legacy_null_exec_order_ids = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT DISTINCT broker_order_id FROM paper_tca_fills "
                        "WHERE account=? AND execution_id IS NULL AND broker_order_id IS NOT NULL",
                        [lane.account],
                    ).fetchall()
                    if r and r[0]
                }
        preseeded_parked_outcomes: dict[
            str, _ExitContextCapped | _ExitContextReplacesChainLimited
        ] = {}
        parked_order_rows = conn.execute(
            "SELECT order_id, reason, details_json FROM paper_parked_fills "
            "WHERE lane=? AND resolved_at_utc IS NULL "
            "AND order_id IS NOT NULL AND order_id <> ''",
            [lane.account],
        ).fetchall()
        for p_oid_raw, p_reason_raw, p_details_raw in parked_order_rows:
            p_oid = str(p_oid_raw).strip()
            p_reason = str(p_reason_raw or "").strip()
            if not p_oid or p_oid in preseeded_parked_outcomes:
                continue
            p_details: dict[str, Any] = {}
            if isinstance(p_details_raw, str) and p_details_raw.strip():
                with contextlib.suppress(ValueError, TypeError):
                    parsed_d = json.loads(p_details_raw)
                    if isinstance(parsed_d, dict):
                        p_details = parsed_d
            if p_reason == "candidate_parent_fanout_capped":
                rec_cap = p_details.get("max_candidate_lookups")
                if (
                    max_exit_context_lookups_per_order is not None
                    and isinstance(rec_cap, int)
                    and not isinstance(rec_cap, bool)
                    and rec_cap >= max(0, int(max_exit_context_lookups_per_order))
                ):
                    preseeded_parked_outcomes[p_oid] = _EXIT_CONTEXT_CAPPED
            elif p_reason == "replaces_chain_limit":
                rec_lim = p_details.get("chain_limit")
                if (
                    max_replaces_hops is not None
                    and isinstance(rec_lim, int)
                    and not isinstance(rec_lim, bool)
                    and rec_lim >= max(0, int(max_replaces_hops))
                ):
                    rec_hops = int(p_details.get("hops") or rec_lim)
                    rec_cyclic = bool(p_details.get("cyclic") is True)
                    preseeded_parked_outcomes[p_oid] = _ExitContextReplacesChainLimited(
                        hops=rec_hops, cyclic=rec_cyclic
                    )
    broker = lane.trading_client
    params = {
        "after": min(d[-1] for d in decisions.values()).isoformat(),
        "direction": "asc",
        "page_size": "100",
    }
    if existing_token:
        params["page_token"] = existing_token
    initial = lane.counters["fills"]
    lane_cache_id = str((getattr(lane, "profile", None) or {}).get("lane_id") or lane.account)
    order_cache: dict[tuple[str, str], Any] = {}
    exit_ctx_cache: dict[
        tuple[str, str],
        tuple
        | _ExitContextCapped
        | _ExitContextReplacesChainLimited
        | _ExitContextReplacesAncestorNotFound
        | _ExitContextParentOrderNotFound
        | _ExitContextReplacedChainUnproven
        | None,
    ] = {(lane_cache_id, p_oid): sentinel for p_oid, sentinel in preseeded_parked_outcomes.items()}
    exit_ctx_cache_hits = 0
    parent_cache: dict[str, Any] = {}
    lookup_budget: list[int] | None = (
        [max(0, int(max_lookups))] if max_lookups is not None else None
    )
    per_order_candidate_cap: int | None = (
        max(0, int(max_exit_context_lookups_per_order))
        if max_exit_context_lookups_per_order is not None
        else None
    )
    pages_processed = 0
    backlog_remaining = False
    zero_progress_deferral = False
    deferred_by_deadline = False
    caught_up = False
    deferral_reason: str | None = None
    cycle_capped = 0
    cycle_replaces_limited = 0
    cycle_integrity_parked = 0
    cycle_causal_dropped = [0]
    unresolved_parked = unresolved_parked_initial
    prior_observer_failures = _snapshot_observer_failures(lane.trading_client, data)
    # Fills of purged broker orders (404) seen since the last checkpoint. Every checkpoint writes
    # them as terminal rows in the transaction that moves the cursor past them; a pass that
    # raises before its next checkpoint leaves the cursor behind them, so they are seen again.
    pending_unattributable: list[tuple[Mapping[str, Any], Any | None, str, Mapping[str, Any]]] = []

    def _test_order_fill(fill: Mapping[str, Any], order: Any, root_cid: Any) -> None:
        """Queue a terminal ``test_order_fill`` row and remember its bracket's group."""
        cid = getattr(order, "client_order_id", None)
        details = {"root_cid": root_cid, **_replacement_ref_details(order), "client_order_id": cid}
        pending_unattributable.append((fill, order, _TEST_ORDER_FILL_REASON, details))
        if group := _order_group_key(order):
            test_groups.add(group)

    def _checkpoint(
        cursor_fill: Mapping[str, Any],
        *,
        parked_fills: Sequence[tuple[Mapping[str, Any], Any | None, str, Mapping[str, Any]]] = (),
        mark_clean_ok: bool = False,
    ) -> int:
        unresolved = _commit_reconcile_checkpoint(
            lane.duckdb_path,
            lane_account=lane.account,
            cursor_fill=cursor_fill,
            parked_fills=parked_fills,
            unattributable_fills=tuple(pending_unattributable),
            mark_clean_ok=mark_clean_ok,
        )
        pending_unattributable.clear()
        return unresolved

    def _persist_budget_on_abort() -> None:
        if lookup_budget is None:
            return
        cur_out = last_reconcile_outcome(lane)
        if cur_out is not None:
            cur_out["remaining_lookups"] = max(0, int(lookup_budget[0]))
            _set_last_reconcile_outcome(lane, cur_out)

    while True:
        if max_pages is not None and pages_processed >= max_pages:
            backlog_remaining = True
            break
        if deadline_mono is not None:
            remaining_dl = deadline_mono - time.monotonic()
            if remaining_dl <= 0.0 or (
                pages_processed > 0 and remaining_dl < _RECONCILE_NEXT_FILL_MIN_HEADROOM_SECS
            ):
                backlog_remaining = True
                if pages_processed == 0:
                    zero_progress_deferral = True
                    deferral_reason = "reconcile deadline exhausted before fetching activity page"
                else:
                    deferred_by_deadline = True
                break
        if lookup_budget is not None and lookup_budget[0] <= 0:
            backlog_remaining = True
            if pages_processed == 0:
                zero_progress_deferral = True
                deferral_reason = "reconcile lookup budget exhausted before fetching activity page"
            break
        try:
            activities = broker.get("/account/activities/FILL", params)
        except Exception as exc:
            if _is_reconcile_timeout_error(exc) and pages_processed > 0:
                _clear_handled_observer_failure(
                    lane.trading_client,
                    data,
                    prior_failures=prior_observer_failures,
                    exc=exc,
                )
                backlog_remaining = True
                deferred_by_deadline = True
                deferral_reason = (
                    f"reconcile observer timeout fetching next page after durable progress ({exc})"
                )
                LOG.warning(
                    "Lane %s fill reconciliation paused between pages after durable progress (%s); "
                    "cursor checkpointed at %s",
                    lane.account,
                    exc,
                    existing_token,
                )
                break
            _persist_budget_on_abort()
            raise
        if not activities:
            caught_up = True
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                unresolved_parked = _count_unresolved_parked_fills(conn, lane.account)
                now_empty = datetime.now(UTC).isoformat()
                _stamp_activity_cursor_caught_up(conn, lane.account, existing_token, now_empty)
                if unresolved_parked == 0 and cycle_capped == 0 and cycle_replaces_limited == 0:
                    _touch_activity_cursor_ok(conn, lane.account, existing_token, now_empty)
            break
        page_start_token: str | None = params.get("page_token")
        committed_token: str | None = existing_token
        stopped_early = False
        stop_reason: str | None = None
        last_completed_fill: dict[str, Any] | None = None
        page_had_parked = False
        page_aborted = False
        try:
            for fill in activities:
                if deadline_mono is not None:
                    remaining_dl = deadline_mono - time.monotonic()
                    if remaining_dl <= 0.0 or (
                        last_completed_fill is not None
                        and remaining_dl < _RECONCILE_NEXT_FILL_MIN_HEADROOM_SECS
                    ):
                        stopped_early = True
                        if last_completed_fill is not None:
                            deferred_by_deadline = True
                        stop_reason = (
                            f"reconcile deadline exhausted before order_id={fill.get('order_id')}"
                        )
                        break
                oid = str(fill["order_id"])
                oid_cache_key = (lane_cache_id, oid)
                if oid in legacy_null_exec_order_ids:
                    lane.counters["legacy_null_exec_dedup_skips"] = (
                        lane.counters.get("legacy_null_exec_dedup_skips", 0) + 1
                    )
                    last_completed_fill = fill
                    continue
                if oid_cache_key in order_cache:
                    order = order_cache[oid_cache_key]
                else:
                    if lookup_budget is not None and lookup_budget[0] <= 0:
                        stopped_early = True
                        stop_reason = f"reconcile lookup budget exhausted before order_id={oid}"
                        break
                    if lookup_budget is not None:
                        lookup_budget[0] -= 1
                    try:
                        order = broker.get_order_by_id(oid)
                    except (APIError, ObserverRequestException) as exc:
                        if not _is_http_404_error(exc):
                            raise
                        order = None
                    order_cache[oid_cache_key] = order
                if order is None:
                    # The fill's own order is gone at the broker for good, so ownership can
                    # never be tested: a terminal, counted row (not a silent skip, not a fault).
                    pending_unattributable.append(
                        (fill, None, "unattributable_order_404", {"missing_order_id": oid})
                    )
                    last_completed_fill = fill
                    continue
                context = decisions.get(order.client_order_id)
                fill_time = _normalize_utc_dt(fill.get("transaction_time"))
                if (
                    context is None
                    and paper_lane
                    and _replaced_chain_unproven_net(order) is None
                    and _unowned_verdict(identity, test_groups, order, fill_time=fill_time)
                    == "test"
                ):
                    # A test script's order outside any chain: a terminal row at no lookup.
                    _test_order_fill(fill, order, order.client_order_id)
                    last_completed_fill = fill
                    continue
                if context is None:
                    exit_ctx_cache_hit = oid_cache_key in exit_ctx_cache
                    if exit_ctx_cache_hit:
                        cached_ctx = exit_ctx_cache[oid_cache_key]
                        exit_ctx_cache_hits += 1
                    else:
                        try:
                            exit_ctx = exit_context(
                                lane,
                                order,
                                decisions,
                                data,
                                parent_cache=parent_cache,
                                max_lookups=None,
                                max_candidate_lookups=per_order_candidate_cap,
                                max_replaces_hops=max_replaces_hops,
                                order_ref_ts=_normalize_utc_dt(fill.get("transaction_time")),
                                deadline_mono=deadline_mono,
                                lookup_budget=lookup_budget,
                                causal_dropped_out=cycle_causal_dropped,
                                group_owners=group_owners,
                                return_deferred_sentinel=True,
                                return_parent_404_sentinel=True,
                            )
                        except _OwnedExitAwaitsCausalQuote as quote_exc:
                            if not paper_lane:
                                raise  # a non-PAPER lane keeps its fail-stop: no NULL arrival
                            exit_ctx = _missing_causal_quote_context(
                                quote_exc, now_utc=now_utc, grace_secs=causal_quote_grace_secs
                            )
                            if exit_ctx is None:
                                raise  # inside the grace window: keep waiting for the quote
                            LOG.warning(
                                "Lane %s owned exit order_id=%s execution_id=%s symbol=%s has no "
                                "causal quote %.0f s after its reference time %s; recording the "
                                "fill with a NULL arrival (%s)",
                                lane.account,
                                oid,
                                fill.get("id"),
                                getattr(order, "symbol", ""),
                                causal_quote_grace_secs,
                                quote_exc.ref_ts,
                                MISSING_CAUSAL_QUOTE_AFTER_GRACE,
                            )
                        if isinstance(exit_ctx, _ExitContextDeferred):
                            stopped_early = True
                            if deadline_mono is not None and time.monotonic() >= deadline_mono:
                                if last_completed_fill is not None:
                                    deferred_by_deadline = True
                                stop_reason = (
                                    "reconcile deadline exhausted during exit_context "
                                    f"for order_id={oid}"
                                )
                            else:
                                stop_reason = (
                                    "reconcile lookup budget exhausted during exit_context "
                                    f"for order_id={oid}"
                                )
                            break
                        cached_ctx = exit_ctx
                        exit_ctx_cache[oid_cache_key] = cached_ctx
                    if isinstance(cached_ctx, _ExitContextCapped):
                        fill_token = str(fill["id"])
                        if page_start_token is not None and fill_token == page_start_token:
                            raise RuntimeError("Alpaca returned a repeated activity page")
                        cycle_capped += 1
                        lane.counters["reconcile_exit_context_capped"] = (
                            lane.counters.get("reconcile_exit_context_capped", 0) + 1
                        )
                        unresolved_parked = _checkpoint(
                            fill,
                            parked_fills=[
                                (
                                    fill,
                                    order,
                                    "candidate_parent_fanout_capped",
                                    {
                                        "max_candidate_lookups": per_order_candidate_cap,
                                        "client_order_id": getattr(order, "client_order_id", None),
                                    },
                                )
                            ],
                            mark_clean_ok=False,
                        )
                        lane.counters["reconcile_parked_fills_count"] = unresolved_parked
                        committed_token = fill_token
                        existing_token = fill_token
                        page_had_parked = True
                        LOG.warning(
                            "Lane %s exit_context candidate-parent fan-out capped at %s lookups "
                            "for order_id=%s execution_id=%s symbol=%s (memoized=%s); durably "
                            "parked fill and advanced cursor",
                            lane.account,
                            per_order_candidate_cap,
                            oid,
                            fill.get("id"),
                            getattr(order, "symbol", ""),
                            exit_ctx_cache_hit,
                        )
                        last_completed_fill = fill
                        continue
                    if isinstance(cached_ctx, _ExitContextReplacesChainLimited):
                        fill_token = str(fill["id"])
                        if page_start_token is not None and fill_token == page_start_token:
                            raise RuntimeError("Alpaca returned a repeated activity page")
                        cycle_replaces_limited += 1
                        lane.counters["reconcile_replaces_chain_limited"] = (
                            lane.counters.get("reconcile_replaces_chain_limited", 0) + 1
                        )
                        unresolved_parked = _checkpoint(
                            fill,
                            parked_fills=[
                                (
                                    fill,
                                    order,
                                    "replaces_chain_limit",
                                    {
                                        "chain_limit": max_replaces_hops,
                                        "hops": cached_ctx.hops,
                                        "cyclic": cached_ctx.cyclic,
                                        "client_order_id": getattr(order, "client_order_id", None),
                                    },
                                )
                            ],
                            mark_clean_ok=False,
                        )
                        lane.counters["reconcile_parked_fills_count"] = unresolved_parked
                        committed_token = fill_token
                        existing_token = fill_token
                        page_had_parked = True
                        LOG.warning(
                            "Lane %s exit_context replaces-chain bounded (hops=%d, cyclic=%s, "
                            "limit=%s, memoized=%s) for order_id=%s execution_id=%s symbol=%s; "
                            "durably parked fill and advanced cursor",
                            lane.account,
                            cached_ctx.hops,
                            cached_ctx.cyclic,
                            max_replaces_hops,
                            exit_ctx_cache_hit,
                            oid,
                            fill.get("id"),
                            getattr(order, "symbol", ""),
                        )
                        last_completed_fill = fill
                        continue
                    if (
                        isinstance(cached_ctx, _ExitContextTestOrder)
                        and _unowned_verdict(
                            identity, test_groups, order, fill_time=fill_time, chain=cached_ctx
                        )
                        == "test"
                    ):
                        # Any other verdict keeps it an open unproven chain (below).
                        _test_order_fill(fill, order, cached_ctx.root_cid)
                        last_completed_fill = fill
                        continue
                    purged_parent_ids: list[str] = []
                    if isinstance(cached_ctx, _ExitContextParentOrderNotFound):
                        own_chain = _replaced_chain_unproven_net(order)
                        if own_chain is not None:
                            # The fill's own order is one hop of a replacement chain. A purged
                            # (candidate) parent does not settle that: the unproven re-price
                            # outranks the 404 and stays an open fault (parked below).
                            purged_parent_ids = list(cached_ctx.missing_order_ids)
                            cached_ctx = own_chain
                    if isinstance(
                        cached_ctx,
                        (_ExitContextReplacesAncestorNotFound, _ExitContextParentOrderNotFound),
                    ):
                        # A ``replaces`` ancestor or a (candidate) parent is gone at the broker
                        # for good: ownership can never be tested by any later pass, so this is
                        # a terminal, counted row (written by the next checkpoint together with
                        # the cursor move), not an open fault and not a silent skip.
                        gone_reason, gone_details = _reconcile_unattributable_404(cached_ctx)
                        pending_unattributable.append(
                            (
                                fill,
                                order,
                                gone_reason,
                                {
                                    **gone_details,
                                    **_replacement_ref_details(order),
                                    "client_order_id": getattr(order, "client_order_id", None),
                                },
                            )
                        )
                        last_completed_fill = fill
                        continue
                    if cached_ctx is None:
                        # "Not ours" stands only for an order outside any replacement chain: an
                        # order that replaces another or was itself replaced (``replaced_by``)
                        # is parked below, whatever ``exit_context`` concluded.
                        cached_ctx = _replaced_chain_unproven_net(order)
                    if isinstance(cached_ctx, _ExitContextReplacedChainUnproven):
                        # Every order was readable, yet a re-price left ownership unproven. That
                        # may be our own attribution gap, so it stays visible as an open fault:
                        # park durably, never skip.
                        fill_token = str(fill["id"])
                        if page_start_token is not None and fill_token == page_start_token:
                            raise RuntimeError("Alpaca returned a repeated activity page")
                        unresolved_parked = _checkpoint(
                            fill,
                            parked_fills=[
                                (
                                    fill,
                                    order,
                                    "replaced_chain_unproven",
                                    {
                                        "replaces_order_ids": list(cached_ctx.replaces_order_ids),
                                        "replaced_by_order_id": cached_ctx.replaced_by_order_id,
                                        **(
                                            {"missing_order_ids": purged_parent_ids}
                                            if purged_parent_ids
                                            else {}
                                        ),
                                        "client_order_id": getattr(order, "client_order_id", None),
                                    },
                                )
                            ],
                            mark_clean_ok=False,
                        )
                        lane.counters["reconcile_parked_fills_count"] = unresolved_parked
                        committed_token = fill_token
                        existing_token = fill_token
                        page_had_parked = True
                        LOG.warning(
                            "Lane %s exit_context left ownership unproven "
                            "(replaced_chain_unproven, memoized=%s) for order_id=%s "
                            "execution_id=%s symbol=%s; durably parked fill and advanced cursor",
                            lane.account,
                            exit_ctx_cache_hit,
                            oid,
                            fill.get("id"),
                            getattr(order, "symbol", ""),
                        )
                        last_completed_fill = fill
                        continue
                    if cached_ctx is None:
                        order_cid_raw = str(getattr(order, "client_order_id", "") or "").strip()
                        if paper_lane and _is_legacy_unattributed_exit_cid(order_cid_raw):
                            try:
                                _record_legacy_unattributed_exit_fill(lane, fill, order)
                            except (duckdb.IntegrityError, duckdb.DataError) as integrity_exc:
                                fill_token = str(fill["id"])
                                recorded, already_parked = _integrity_fault_ledger_state(
                                    lane, fill_token
                                )
                                if recorded:
                                    lane.counters["reconcile_duplicate_execution_replays"] = (
                                        lane.counters.get(
                                            "reconcile_duplicate_execution_replays", 0
                                        )
                                        + 1
                                    )
                                    last_completed_fill = fill
                                    continue
                                if page_start_token is not None and fill_token == page_start_token:
                                    raise RuntimeError(
                                        "Alpaca returned a repeated activity page"
                                    ) from integrity_exc
                                unresolved_parked = _checkpoint(
                                    fill,
                                    parked_fills=[
                                        (
                                            fill,
                                            order,
                                            INTEGRITY_ERROR_PARK_REASON,
                                            {
                                                "error_type": type(integrity_exc).__name__,
                                                "error": str(integrity_exc)[:480],
                                                "client_order_id": order_cid_raw or None,
                                                "client_id_prefix": _client_id_prefix(
                                                    order_cid_raw
                                                ),
                                            },
                                        )
                                    ],
                                    mark_clean_ok=False,
                                )
                                lane.counters["reconcile_parked_fills_count"] = unresolved_parked
                                committed_token = fill_token
                                existing_token = fill_token
                                page_had_parked = True
                                if not already_parked:
                                    cycle_integrity_parked += 1
                                    lane.counters["reconcile_integrity_error_parked"] = (
                                        lane.counters.get("reconcile_integrity_error_parked", 0) + 1
                                    )
                            last_completed_fill = fill
                            continue
                        # Preserve the unclaimed_fill observation line, then park as an open fault
                        # atomically with the cursor move: never write as a trade, never invent
                        # fields, and never move the cursor past an unparked unrecognized fill.
                        if paper_lane:
                            LOG.warning(
                                "Lane %s unclaimed_fill outside strategy ledger", lane.account
                            )
                            fill_token = str(fill["id"])
                            if page_start_token is not None and fill_token == page_start_token:
                                raise RuntimeError("Alpaca returned a repeated activity page")
                            unresolved_parked = _checkpoint(
                                fill,
                                parked_fills=[
                                    (
                                        fill,
                                        order,
                                        UNRECOGNIZED_FILL_PARK_REASON,
                                        {
                                            "lane": lane.account,
                                            "execution_id": fill_token,
                                            "client_order_id": order_cid_raw or None,
                                            "client_id_prefix": _client_id_prefix(order_cid_raw),
                                            "tx_time": fill.get("transaction_time"),
                                        },
                                    )
                                ],
                                mark_clean_ok=False,
                            )
                            lane.counters["reconcile_parked_fills_count"] = unresolved_parked
                            committed_token = fill_token
                            existing_token = fill_token
                            page_had_parked = True
                        last_completed_fill = fill
                        continue
                    context = cached_ctx
                try:
                    _record_owned_broker_fill(lane, fill, order, context, override_by_cid)
                except (duckdb.IntegrityError, duckdb.DataError) as integrity_exc:
                    # One fill the ledger refuses. Park it and go on: the fills behind it are
                    # recorded and the cursor moves, instead of every cycle failing here.
                    if not paper_lane:
                        raise  # a non-PAPER lane keeps its fail-stop: nothing is parked
                    fill_token = str(fill["id"])
                    recorded, already_parked = _integrity_fault_ledger_state(lane, fill_token)
                    if recorded:
                        # The execution is in the ledger: a replay, deduplicated, not a fault.
                        lane.counters["reconcile_duplicate_execution_replays"] = (
                            lane.counters.get("reconcile_duplicate_execution_replays", 0) + 1
                        )
                        last_completed_fill = fill
                        continue
                    if page_start_token is not None and fill_token == page_start_token:
                        raise RuntimeError(
                            "Alpaca returned a repeated activity page"
                        ) from integrity_exc
                    unresolved_parked = _checkpoint(
                        fill,
                        parked_fills=[
                            (
                                fill,
                                order,
                                INTEGRITY_ERROR_PARK_REASON,
                                {
                                    "error_type": type(integrity_exc).__name__,
                                    "error": str(integrity_exc)[:480],
                                    "client_order_id": getattr(order, "client_order_id", None),
                                    "owner_cid": getattr(context, "owner_cid", None),
                                    "decision_symbol": context[0],
                                    "decision_side": context[1],
                                    "cum_qty": fill.get("cum_qty"),
                                    **_replacement_ref_details(order),
                                },
                            )
                        ],
                        mark_clean_ok=False,
                    )
                    lane.counters["reconcile_parked_fills_count"] = unresolved_parked
                    committed_token = fill_token
                    existing_token = fill_token
                    page_had_parked = True
                    if not already_parked:
                        cycle_integrity_parked += 1
                        lane.counters["reconcile_integrity_error_parked"] = (
                            lane.counters.get("reconcile_integrity_error_parked", 0) + 1
                        )
                    LOG.warning(
                        "Lane %s could not record owned fill execution_id=%s order_id=%s "
                        "symbol=%s (%s: %s); durably parked as %s and advanced cursor",
                        lane.account,
                        fill_token,
                        oid,
                        fill.get("symbol"),
                        type(integrity_exc).__name__,
                        str(integrity_exc)[:240],
                        INTEGRITY_ERROR_PARK_REASON,
                    )
                    last_completed_fill = fill
                    continue
                if getattr(context, "causal_quote_status", None) is not None:
                    lane.counters["reconcile_missing_causal_quote_fills"] = (
                        lane.counters.get("reconcile_missing_causal_quote_fills", 0) + 1
                    )
                fill_owner_cid = getattr(context, "owner_cid", None)
                if (
                    getattr(context, "is_repeg", False)
                    and fill_owner_cid is not None
                    and fill_owner_cid != order.client_order_id
                ):
                    LOG.info(
                        "Lane %s recorded fill execution_id=%s order_id=%s for owner_cid=%s: the "
                        "order's own client_order_id=%s is a re-price owned through its replaces "
                        "chain",
                        lane.account,
                        fill.get("id"),
                        oid,
                        fill_owner_cid,
                        order.client_order_id,
                    )
                last_completed_fill = fill
        except Exception as exc:
            has_page_progress = last_completed_fill is not None and (
                page_start_token is None or str(last_completed_fill["id"]) != page_start_token
            )
            if _is_reconcile_timeout_error(exc) and (has_page_progress or pages_processed > 0):
                _clear_handled_observer_failure(
                    lane.trading_client,
                    data,
                    prior_failures=prior_observer_failures,
                    exc=exc,
                )
                stopped_early = True
                deferred_by_deadline = True
                stop_reason = f"reconcile observer timeout after durable progress ({exc})"
                LOG.warning(
                    "Lane %s fill reconciliation paused mid-page after durable progress (%s); "
                    "cursor checkpointed at %s",
                    lane.account,
                    exc,
                    str(last_completed_fill["id"])
                    if last_completed_fill is not None
                    else existing_token,
                )
            else:
                page_aborted = True
                _persist_budget_on_abort()
                raise
        finally:
            if page_aborted and last_completed_fill is not None:
                lc_token = str(last_completed_fill["id"])
                if lc_token != committed_token and (
                    page_start_token is None or lc_token != page_start_token
                ):
                    unwinding_exc = sys.exc_info()[1]
                    try:
                        unresolved_parked = _checkpoint(last_completed_fill, mark_clean_ok=False)
                    except Exception:
                        if unwinding_exc is not None:
                            LOG.exception(
                                "Lane %s failed to commit reconcile checkpoint at %s while "
                                "unwinding primary exception %r; preserving primary exception",
                                lane.account,
                                lc_token,
                                unwinding_exc,
                            )
                        else:
                            raise
                    else:
                        committed_token = lc_token
                        existing_token = lc_token
                        lane.counters["reconcile_parked_fills_count"] = unresolved_parked
        cursor_fill = last_completed_fill if stopped_early else activities[-1]
        if cursor_fill is None:
            backlog_remaining = True
            if pages_processed == 0:
                zero_progress_deferral = True
                deferral_reason = stop_reason or "reconcile deferred with zero completed fills"
            break
        token = str(cursor_fill["id"])
        if page_start_token == token:
            raise RuntimeError("Alpaca returned a repeated activity page")
        params["page_token"] = token
        existing_token = token
        pages_processed += 1
        if token != committed_token:
            unresolved_parked = _checkpoint(cursor_fill, mark_clean_ok=not page_had_parked)
            committed_token = token
            lane.counters["reconcile_parked_fills_count"] = unresolved_parked
        if stopped_early:
            backlog_remaining = True
            break
        if len(activities) < 100:
            caught_up = True
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                _stamp_activity_cursor_caught_up(
                    conn, lane.account, existing_token, datetime.now(UTC).isoformat()
                )
            break
    with open_bounded_duckdb(lane.duckdb_path) as conn:
        unresolved_parked = _count_unresolved_parked_fills(conn, lane.account)
    lane.counters["reconcile_parked_fills_count"] = unresolved_parked
    if deferred_by_deadline:
        lane.counters["reconcile_deferred_by_deadline"] = (
            lane.counters.get("reconcile_deferred_by_deadline", 0) + 1
        )
    has_parked_fault = unresolved_parked > 0 or cycle_capped > 0 or cycle_replaces_limited > 0
    if zero_progress_deferral:
        lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
        lane.counters["reconcile_over_budget_deferrals"] = (
            lane.counters.get("reconcile_over_budget_deferrals", 0) + 1
        )
        LOG.warning(
            "Lane %s fill reconciliation deferred with zero progress (%s); "
            "cursor held to prevent silent fill drop",
            lane.account,
            deferral_reason,
        )
        _set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": False,
                "backlog_remaining": True,
                "zero_progress_deferral": True,
                "reconcile_deferred_by_deadline": deferred_by_deadline,
                "reconcile_parked_fills_count": unresolved_parked,
                "reconcile_exit_context_capped": cycle_capped,
                "reconcile_exit_context_cache_hits": exit_ctx_cache_hits,
                "reconcile_replaces_chain_limited": cycle_replaces_limited,
                "reconcile_causal_filter_dropped": cycle_causal_dropped[0],
                "reconcile_caught_up": caught_up,
                "remaining_lookups": (
                    max(0, int(lookup_budget[0])) if lookup_budget is not None else None
                ),
                "error": deferral_reason,
            },
        )
    elif has_parked_fault:
        lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
        parked_err = (
            f"unresolved_parked_fills={unresolved_parked} "
            f"(capped={cycle_capped}, replaces_limited={cycle_replaces_limited}, "
            f"{INTEGRITY_ERROR_PARK_REASON}={cycle_integrity_parked})"
        )
        _set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": False,
                "backlog_remaining": backlog_remaining,
                "zero_progress_deferral": False,
                "reconcile_deferred_by_deadline": deferred_by_deadline,
                "reconcile_parked_fills_count": unresolved_parked,
                "reconcile_exit_context_capped": cycle_capped,
                "reconcile_exit_context_cache_hits": exit_ctx_cache_hits,
                "reconcile_replaces_chain_limited": cycle_replaces_limited,
                "reconcile_causal_filter_dropped": cycle_causal_dropped[0],
                "reconcile_caught_up": caught_up,
                "remaining_lookups": (
                    max(0, int(lookup_budget[0])) if lookup_budget is not None else None
                ),
                "error": parked_err,
            },
        )
    elif backlog_remaining:
        _set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": False,
                "backlog_remaining": True,
                "zero_progress_deferral": False,
                "reconcile_deferred_by_deadline": deferred_by_deadline,
                "reconcile_parked_fills_count": unresolved_parked,
                "reconcile_exit_context_capped": cycle_capped,
                "reconcile_exit_context_cache_hits": exit_ctx_cache_hits,
                "reconcile_replaces_chain_limited": cycle_replaces_limited,
                "reconcile_causal_filter_dropped": cycle_causal_dropped[0],
                "reconcile_caught_up": caught_up,
                "remaining_lookups": (
                    max(0, int(lookup_budget[0])) if lookup_budget is not None else None
                ),
                "error": None,
            },
        )
    else:
        _set_last_reconcile_outcome(
            lane,
            {
                "reconcile_clean": True,
                "backlog_remaining": False,
                "zero_progress_deferral": False,
                "reconcile_deferred_by_deadline": False,
                "reconcile_parked_fills_count": 0,
                "reconcile_exit_context_capped": 0,
                "reconcile_exit_context_cache_hits": exit_ctx_cache_hits,
                "reconcile_replaces_chain_limited": 0,
                "reconcile_causal_filter_dropped": cycle_causal_dropped[0],
                "reconcile_caught_up": caught_up,
                "remaining_lookups": (
                    max(0, int(lookup_budget[0])) if lookup_budget is not None else None
                ),
                "error": None,
            },
        )
    recorded = lane.counters["fills"] - initial
    # A fill amount is not a balance. After the durable checkpoint use at most one
    # remaining lookup, retaining the previous reading and its clock on deferral.
    if (
        recorded > 0
        and paper_lane
        and callable(getattr(broker, "get_account", None))
        and (lookup_budget is None or lookup_budget[0] > 0)
        and (
            deadline_mono is None
            or deadline_mono - time.monotonic() >= _RECONCILE_NEXT_FILL_MIN_HEADROOM_SECS
        )
    ):
        try:
            account = broker.get_account()
        except Exception as exc:
            if not _is_deferrable_markout_error(exc):
                raise
            _clear_handled_observer_failure(broker, prior_failures=prior_observer_failures, exc=exc)
            LOG.warning("Post-fill equity unavailable on %s (%s)", lane.account, type(exc).__name__)
        else:
            observed_at = datetime.now(UTC)
            equity = _positive_decimal(getattr(account, "equity", None))
            if equity is not None:
                lane.observe_paper_equity(
                    equity, observed_at, broker_id=str(getattr(account, "id", "") or "")
                )
        finally:
            if lookup_budget is not None:
                lookup_budget[0] = max(0, lookup_budget[0] - 1)
                cur_outcome = last_reconcile_outcome(lane)
                if cur_outcome is not None:
                    cur_outcome["remaining_lookups"] = lookup_budget[0]
                    _set_last_reconcile_outcome(lane, cur_outcome)
    return recorded


def _fetch_lane_broker_snapshot(
    lane: AlpacaPaperLane,
) -> tuple[Any, list[Any], list[Any], datetime]:
    broker = lane.trading_client
    account = broker.get_account()
    observed_at = datetime.now(UTC)
    positions = broker.get_all_positions()
    orders = broker.get_orders(GetOrdersRequest(limit=OPEN_ORDER_READ_LIMIT))
    return account, positions, orders, observed_at


def _finite_decimal(raw: Any) -> Decimal | None:
    """``raw`` as a finite Decimal; ``None`` when it states no number."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    return value if value.is_finite() else None


def _positive_decimal(raw: Any) -> Decimal | None:
    """``raw`` as a finite Decimal above zero; ``None`` for anything else."""
    value = _finite_decimal(raw)
    return value if value is not None and value > 0 else None


def _account_entry_gates(account: Any, open_orders: list[Any]) -> tuple[str, ...]:
    """Why this account must take no new entry right now (R9); empty when it may.

    A restricted account (not ACTIVE, blocked or suspended), an open-order read that came back
    full (the inventory cannot be attested complete) and an equity or prior-day equity that is
    not a positive number each gate entries. None of them says anything against protecting the
    positions the account already holds.
    """
    gates: list[str] = []
    status = getattr(account, "status", None)
    if (
        str(getattr(status, "value", status) or "").strip().upper() != "ACTIVE"
        or getattr(account, "trading_blocked", None) is not False
        or getattr(account, "account_blocked", None) is not False
        or getattr(account, "trade_suspended_by_user", None) is True
    ):
        gates.append(ENTRY_GATE_ACCOUNT_RESTRICTED)
    if len(open_orders) >= OPEN_ORDER_READ_LIMIT:
        gates.append(ENTRY_GATE_OPEN_ORDER_BOOK_FULL)
    if (
        _positive_decimal(getattr(account, "equity", None)) is None
        or _positive_decimal(getattr(account, "last_equity", None)) is None
    ):
        gates.append(ENTRY_GATE_EQUITY_UNVERIFIED)
    return tuple(gates)


def account_entry_gates(farm: PaperFarmCoordinator) -> dict[str, tuple[str, ...]]:
    """Entry gates found by the latest ``refresh_accounts`` of ``farm``: account -> reasons.

    Empty when every required account was healthy, or when ``farm`` was never refreshed.
    """
    return dict(_ENTRY_GATES.get(farm) or {})


# Audit 799 broker-vs-ledger inventory check: one bounded, read-only broker position read per
# anchored PAPER lane and observe cycle. It never ends the account_refresh stage: it leaves this
# much of the stage deadline unused, is skipped when less than the minimum is left, and a failed
# read is a counted "positions unreadable" (parity False), not a cycle failure.
_INVENTORY_PARITY_READ_MAX_SECS = 1.5
_INVENTORY_PARITY_READ_MIN_SECS = 0.25
_INVENTORY_PARITY_READ_HEADROOM_SECS = 0.75


def _lane_has_flat_anchor(lane: AlpacaPaperLane) -> bool:
    """True for a PAPER lane with a flat accounting anchor (the lanes the check covers)."""
    return (
        getattr(lane, "environment", None) == "PAPER"
        and resolve_flat_anchor_utc(lane.account) is not None
    )


def _normalize_broker_positions_strict(raw_positions: Any) -> dict[str, Decimal] | None:
    """Normalize broker positions fail-closed; ``None`` or invalid payloads stay ``None``."""
    if raw_positions is None or isinstance(raw_positions, (str, bytes)):
        return None
    norm_input = (
        raw_positions if isinstance(raw_positions, (Mapping, Sequence)) else list(raw_positions)
    )
    return normalize_live_positions(norm_input)


def _read_live_positions_for_parity(lane: AlpacaPaperLane, data: Any) -> dict[str, Decimal] | None:
    """The lane's broker positions as ``{symbol: signed shares}``; ``None`` when not readable.

    Any failure but an authentication one (401/403, which raises as everywhere) is counted in
    ``inventory_parity_read_faults`` and returned as ``None``; an observer failure latch this
    read set is cleared, so a verification read can never fail the cycle it runs in.
    """
    started = time.monotonic()
    deadline = started + _INVENTORY_PARITY_READ_MAX_SECS
    for cycle in _mounted_observer_cycles(lane.trading_client, data):
        bound = getattr(cycle, "deadline", None)
        if isinstance(bound, (int, float)) and not isinstance(bound, bool):
            deadline = min(deadline, float(bound) - _INVENTORY_PARITY_READ_HEADROOM_SECS)
    positions: dict[str, Decimal] | None = None
    fault: str | None = None
    if deadline - started < _INVENTORY_PARITY_READ_MIN_SECS:
        fault = f"skipped: available_s={deadline - started:.3f}"
    else:
        prior_failures = _snapshot_observer_failures(lane.trading_client, data)
        try:
            with _clamp_observer_deadlines(deadline, lane.trading_client, data):
                raw_positions = lane.trading_client.get_all_positions()
            if raw_positions is None:
                fault = "broker returned None positions"
            else:
                positions = _normalize_broker_positions_strict(raw_positions)
                if positions is None:
                    fault = "broker returned a position without a symbol or a readable quantity"
        except Exception as exc:
            if _is_fail_closed_auth_error(exc):
                raise
            fault = f"{type(exc).__name__}: {exc}"[:240]
        finally:
            _clear_handled_observer_failure(
                lane.trading_client, data, prior_failures=prior_failures
            )
    if fault is not None:
        lane.counters["inventory_parity_read_faults"] = (
            lane.counters.get("inventory_parity_read_faults", 0) + 1
        )
        LOG.warning(
            "Lane %s broker positions unreadable for the inventory check (%s); parity is False",
            lane.account,
            fault,
        )
    return positions


def _observe_lane_inventory_parity(
    lane: AlpacaPaperLane,
    live_positions: Any,
    *,
    checked_at: datetime,
    inventory_checks: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Compare an anchored PAPER lane's ledger with its broker positions for the lane status.

    Returns the parity telemetry (``None`` for a lane the check does not cover) and records the
    positions and their read time in ``inventory_checks`` for the performance aggregator, which
    repeats the comparison against the same positions. A divergence is logged, never raised.
    """
    if not _lane_has_flat_anchor(lane):
        return None
    positions = normalize_live_positions(live_positions)
    parity = verify_lane_inventory_parity(
        lane.duckdb_path, lane.account, positions, checked_at_utc=checked_at
    )
    if inventory_checks is not None:
        inventory_checks[lane.account] = {
            "positions": positions,
            "checked_at_utc": parity["inventory_checked_at_utc"],
        }
    if parity["inventory_parity_ok"] is not True:
        LOG.warning(
            "Lane %s broker-vs-ledger inventory parity FAILED (%s): mismatches=%s",
            lane.account,
            parity["inventory_parity_reason"],
            json.dumps(parity["inventory_mismatch_symbols"], sort_keys=True),
        )
    return parity


def _reconcile_lane_observation(
    lane: AlpacaPaperLane,
    shared_data: Any,
    *,
    lane_deadline: float | None,
    run_parked_step: bool,
    refresh_tca_on_fills: bool = False,
    catchup_after_progress: bool = False,
) -> tuple[bool | None, str | None, int | None, bool, dict[str, Any] | None]:
    """Run one bounded reconcile/markout observation slice for ``lane``."""
    prior_outcome = last_reconcile_outcome(lane) if catchup_after_progress else None
    prior_faults = int(lane.counters.get("reconcile_faults", 0)) if catchup_after_progress else 0
    prior_over_budget = (
        int(lane.counters.get("reconcile_over_budget_deferrals", 0))
        if catchup_after_progress
        else 0
    )
    prior_remaining_lookups: int | None = None
    if catchup_after_progress and isinstance(prior_outcome, dict):
        raw_remaining = prior_outcome.get("remaining_lookups")
        if isinstance(raw_remaining, int) and not isinstance(raw_remaining, bool):
            prior_remaining_lookups = max(0, raw_remaining)
    if (
        catchup_after_progress
        and prior_outcome is not None
        and prior_remaining_lookups is not None
        and prior_remaining_lookups <= 0
    ):
        # Pass 1 already spent the per-lane lookup cap; preserve Pass 1 backlog state cleanly.
        return (
            None,
            None,
            int(prior_outcome.get("reconcile_parked_fills_count") or 0)
            if "reconcile_parked_fills_count" in prior_outcome
            else None,
            False,
            prior_outcome,
        )
    lane_reconcile_clean: bool | None = True
    lane_reconcile_err: str | None = None
    lane_parked_count: int | None = None
    reconcile_handled_fault = False
    if not catchup_after_progress:
        _clear_last_reconcile_outcome(lane)
    prior_observer_failures = _snapshot_observer_failures(lane.trading_client, shared_data)
    run_markouts = False
    try:
        with _clamp_observer_deadlines(lane_deadline, lane.trading_client, shared_data):
            reconcile_kw: dict[str, Any] = {}
            if prior_remaining_lookups is not None:
                reconcile_kw["max_lookups"] = prior_remaining_lookups
            if lane_deadline is not None:
                new_fills = reconcile_fills(
                    lane, shared_data, max_pages=2, deadline_mono=lane_deadline, **reconcile_kw
                )
            else:
                new_fills = reconcile_fills(lane, shared_data, **reconcile_kw)
        reconcile_outcome = last_reconcile_outcome(lane)
        if reconcile_outcome is not None:
            if "reconcile_parked_fills_count" in reconcile_outcome:
                lane_parked_count = int(reconcile_outcome.get("reconcile_parked_fills_count") or 0)
            parked_n = lane_parked_count or 0
            capped_n = int(reconcile_outcome.get("reconcile_exit_context_capped") or 0)
            replaces_n = int(reconcile_outcome.get("reconcile_replaces_chain_limited") or 0)
            if reconcile_outcome.get("zero_progress_deferral"):
                if catchup_after_progress and prior_outcome is not None:
                    # Pass 1 committed durable fills; keep backlog state instead of faulting.
                    pass2_err = str(reconcile_outcome.get("error") or "").lower()
                    pass2_deferred_by_deadline = bool(
                        reconcile_outcome.get("reconcile_deferred_by_deadline")
                    ) or ("deadline" in pass2_err and "lookup budget" not in pass2_err)
                    lane.counters["reconcile_faults"] = prior_faults
                    if pass2_deferred_by_deadline:
                        lane.counters["reconcile_over_budget_deferrals"] = prior_over_budget
                    restored = dict(prior_outcome)
                    restored["backlog_remaining"] = True
                    restored["reconcile_deferred_by_deadline"] = pass2_deferred_by_deadline
                    restored["zero_progress_deferral"] = not pass2_deferred_by_deadline
                    if "remaining_lookups" in reconcile_outcome:
                        restored["remaining_lookups"] = reconcile_outcome["remaining_lookups"]
                    _set_last_reconcile_outcome(lane, restored)
                    return None, None, lane_parked_count, False, restored
                lane_reconcile_clean = False
                lane_reconcile_err = str(
                    reconcile_outcome.get("error") or "reconcile_over_budget_deferral"
                )[:240]
            elif parked_n > 0 or capped_n > 0 or replaces_n > 0:
                lane_reconcile_clean = False
                lane_reconcile_err = str(
                    reconcile_outcome.get("error") or f"unresolved_parked_fills={parked_n}"
                )[:240]
            elif reconcile_outcome.get("backlog_remaining"):
                lane_reconcile_clean = None
        if refresh_tca_on_fills and new_fills > 0 and lane.environment == "PAPER":
            from tier0_sota.live.execution import refresh_paper_tca_calibration_manifest

            refresh_paper_tca_calibration_manifest(lane.manifest_dir)
        run_markouts = not _reconcile_blocks_markout_refresh(lane)
    except Exception as exc:
        if not _is_deferrable_reconcile_error(exc):
            raise
        _clear_handled_observer_failure(
            lane.trading_client,
            shared_data,
            prior_failures=prior_observer_failures,
            exc=exc,
        )
        if (
            catchup_after_progress
            and prior_outcome is not None
            and _is_reconcile_timeout_error(exc)
        ):
            latest_outcome = last_reconcile_outcome(lane)
            actual_parked = 0
            if lane.duckdb_path.is_file():
                with open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn_p2:
                    p2_tables = {
                        str(row[0]).lower() for row in conn_p2.execute("SHOW TABLES").fetchall()
                    }
                    if "paper_parked_fills" in p2_tables:
                        actual_parked = _count_unresolved_parked_fills(conn_p2, lane.account)
            prior_parked = int(prior_outcome.get("reconcile_parked_fills_count") or 0)
            if actual_parked > prior_parked:
                lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
                lane.counters["reconcile_parked_fills_count"] = actual_parked
                fault_err = f"unresolved_parked_fills={actual_parked}"
                fault_out = dict(prior_outcome)
                fault_out["reconcile_clean"] = False
                fault_out["backlog_remaining"] = True
                fault_out["reconcile_deferred_by_deadline"] = True
                fault_out["reconcile_parked_fills_count"] = actual_parked
                fault_out["error"] = fault_err
                if isinstance(latest_outcome, dict) and "remaining_lookups" in latest_outcome:
                    fault_out["remaining_lookups"] = latest_outcome["remaining_lookups"]
                _set_last_reconcile_outcome(lane, fault_out)
                return False, fault_err, actual_parked, True, fault_out
            restored = dict(prior_outcome)
            restored["backlog_remaining"] = True
            restored["reconcile_deferred_by_deadline"] = True
            if isinstance(latest_outcome, dict) and "remaining_lookups" in latest_outcome:
                restored["remaining_lookups"] = latest_outcome["remaining_lookups"]
            _set_last_reconcile_outcome(lane, restored)
            return (
                None,
                None,
                int(restored.get("reconcile_parked_fills_count") or 0),
                False,
                restored,
            )
        _clear_last_reconcile_outcome(lane)
        lane_reconcile_clean = False
        lane_reconcile_err = str(exc)[:240]
        reconcile_handled_fault = True
        lane.counters["reconcile_faults"] = lane.counters.get("reconcile_faults", 0) + 1
        LOG.warning(
            "Lane %s fill/markout reconciliation deferred (%s); "
            "continuing cycle so scanner stays fresh",
            lane.account,
            exc,
        )
    # Outside the reconcile handler: only transient markout faults defer (inside the
    # helper); a permanent 4xx must surface rather than be re-labelled a reconcile fault.
    if run_markouts and (lane_deadline is None or time.monotonic() < lane_deadline):
        _refresh_markouts_best_effort(lane, shared_data, lane_deadline)
    lane_reconcile_clean, lane_reconcile_err, lane_parked_count = _observe_parked_step_outcome(
        lane,
        shared_data,
        (lane_reconcile_clean, lane_reconcile_err, lane_parked_count),
        run=run_parked_step and not reconcile_handled_fault,
    )
    return (
        lane_reconcile_clean,
        lane_reconcile_err,
        lane_parked_count,
        reconcile_handled_fault,
        last_reconcile_outcome(lane),
    )


def _drain_backlogged_lanes_under_deadline(
    backlogged_lanes: Sequence[tuple[str, AlpacaPaperLane]],
    pending_status_kwargs: dict[str, dict[str, Any]],
    *,
    shared_data: Any,
    reconcile_deadline: float | None,
    refresh_tca_on_fills: bool = False,
) -> tuple[set[str], Exception | None]:
    """Use leftover cycle reconcile budget to drain lanes that still had backlog after Pass 1."""
    faulted_accts: set[str] = set()
    first_perm_error: Exception | None = None
    if reconcile_deadline is None or not backlogged_lanes:
        return faulted_accts, first_perm_error
    if reconcile_deadline - time.monotonic() < _RECONCILE_CATCHUP_MIN_HEADROOM_SECS:
        return faulted_accts, first_perm_error
    total_backlogged = len(backlogged_lanes)
    for idx, (acct, lane) in enumerate(backlogged_lanes):
        remaining = reconcile_deadline - time.monotonic()
        if remaining < _RECONCILE_CATCHUP_MIN_HEADROOM_SECS:
            break
        extra_deadline = _lane_reconcile_deadline(
            reconcile_deadline,
            remaining_lanes=total_backlogged - idx,
        )
        try:
            (
                lane_reconcile_clean,
                lane_reconcile_err,
                lane_parked_count,
                handled_fault,
                outcome,
            ) = _reconcile_lane_observation(
                lane,
                shared_data,
                lane_deadline=extra_deadline,
                run_parked_step=False,
                refresh_tca_on_fills=refresh_tca_on_fills,
                catchup_after_progress=True,
            )
        except Exception as exc:
            faulted_accts.add(acct)
            if first_perm_error is None:
                first_perm_error = exc
            kwargs = pending_status_kwargs.get(acct)
            if kwargs is not None:
                kwargs["reconcile_clean"] = False
                kwargs["last_reconcile_error"] = str(exc)[:240]
                kwargs["reconcile_cycle"] = None
            continue
        if handled_fault or lane_reconcile_clean is False:
            faulted_accts.add(acct)
        kwargs = pending_status_kwargs.get(acct)
        if kwargs is not None:
            kwargs["reconcile_clean"] = lane_reconcile_clean
            kwargs["last_reconcile_error"] = lane_reconcile_err
            kwargs["reconcile_parked_fills_count"] = lane_parked_count
            kwargs["reconcile_cycle"] = outcome
    return faulted_accts, first_perm_error


def _publish_lane_statuses_with_parity(
    lane_entries: Sequence[tuple[str, AlpacaPaperLane, bool]],
    pending_status: Mapping[str, dict[str, Any]],
    *,
    pass2_faulted: Collection[str],
    shared_data: Any,
    inventory_checks: dict[str, dict[str, Any]] | None,
    deferred_status_writes: dict[str, dict[str, Any]] | None,
) -> Exception | None:
    """Stamp post-reconcile inventory parity (never stale pre-reconcile) and publish status."""
    first_perm_error: Exception | None = None
    for acct, lane, faulted_pass1 in lane_entries:
        status_kwargs = dict(pending_status[acct])
        if _lane_has_flat_anchor(lane) and not faulted_pass1 and acct not in pass2_faulted:
            try:
                post_positions = _read_live_positions_for_parity(lane, shared_data)
                status_kwargs["inventory_parity"] = _observe_lane_inventory_parity(
                    lane,
                    post_positions,
                    checked_at=datetime.now(UTC),
                    inventory_checks=inventory_checks,
                )
            except Exception as exc:
                if first_perm_error is None:
                    first_perm_error = exc
                status_kwargs["reconcile_clean"] = False
                status_kwargs["last_reconcile_error"] = str(exc)[:240]
                status_kwargs["reconcile_cycle"] = None
                status_kwargs.pop("inventory_parity", None)
        if deferred_status_writes is not None:
            deferred_status_writes[acct] = status_kwargs
        else:
            lane.write_status(**status_kwargs)
            export_ui_snapshot(lane)
    return first_perm_error


def _try_refresh_accounts_from_execution_manifests(
    farm: PaperFarmCoordinator,
    now: datetime,
    session: str,
    *,
    publish: bool,
    data_client: Any,
    reconcile_deadline: float | None,
    inventory_checks: dict[str, dict[str, Any]] | None = None,
    publication_generation_id: str | None = None,
    deferred_status_writes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]] | None:
    """Hydrate lane observation state from fresh supervisor broker snapshots only.

    Fail-closed against self-referential observer loops (Sentinel P1-3): NEVER reads
    observer-written ``{acct}_live_automation_status.json`` files, requires both fresh
    execution-supervisor ``equity`` and ``last_equity`` per lane (<= 90s TTL), and falls
    back to broker ``get_account()`` whenever absent or stale so K2 drawdown is exact.
    """
    exec_doc = _read_json_dict(farm.manifest_dir / "paper_farm_execution_status.json")
    if exec_doc.get("status") not in {"SUPERVISING", "ORDER_ACKNOWLEDGED"}:
        return None
    raw_gen = exec_doc.get("generated_at_utc")
    if not isinstance(raw_gen, str) or not raw_gen.strip():
        return None
    try:
        gen_dt = datetime.fromisoformat(raw_gen.replace("Z", "+00:00"))
    except ValueError:
        return None
    if gen_dt.tzinfo is None:
        gen_dt = gen_dt.replace(tzinfo=UTC)
    age_s = (now - gen_dt).total_seconds()
    if not (-5.0 <= age_s < 90.0):
        return None

    raw_snaps = exec_doc.get("account_equity_snapshots")
    if not isinstance(raw_snaps, dict):
        return None
    lane_snaps: dict[str, tuple[Decimal, Decimal, datetime]] = {}
    for acct in farm.lanes:
        snap = raw_snaps.get(acct)
        if not isinstance(snap, dict):
            return None
        if snap.get("source") != "execution_supervisor_broker_refresh":
            return None
        raw_synced = snap.get("synced_at_utc")
        if not isinstance(raw_synced, str) or not raw_synced.strip():
            return None
        try:
            synced_dt = datetime.fromisoformat(raw_synced.replace("Z", "+00:00"))
        except ValueError:
            return None
        if synced_dt.tzinfo is None:
            synced_dt = synced_dt.replace(tzinfo=UTC)
        synced_age_s = (now - synced_dt).total_seconds()
        if not (-5.0 <= synced_age_s < 90.0):
            return None
        equity = _positive_decimal(snap.get("equity"))
        last_equity = _positive_decimal(snap.get("last_equity"))
        if equity is None or last_equity is None:
            return None
        lane_snaps[acct] = (equity, last_equity, synced_dt)

    active_by_acct: dict[str, dict[str, Any]] = {acct: {} for acct in farm.lanes}
    owners: dict[str, str] = {}
    raw_active = exec_doc.get("active_positions")
    if isinstance(raw_active, list):
        for pos in raw_active:
            if not isinstance(pos, dict):
                continue
            acct = str(pos.get("account") or "").strip().upper()
            sym = str(pos.get("symbol") or "").strip().upper()
            if acct in active_by_acct and sym:
                active_by_acct[acct][sym] = pos
                owners.setdefault(sym, acct)

    now_et = now.astimezone(NY)
    shared_data = data_client
    lane_items = list(farm.lanes.items())
    pending_status_kwargs: dict[str, dict[str, Any]] = {}
    backlogged_lanes: list[tuple[str, AlpacaPaperLane]] = []
    exec_handled_faults: set[str] = set()
    exec_perm_faults: set[str] = set()
    exec_perm_error: Exception | None = None
    if publish and len(lane_items) > 1:
        rot_idx = _consume_reconcile_rotation_index(farm.manifest_dir, len(lane_items))
        lane_items = lane_items[rot_idx:] + lane_items[:rot_idx]
    total_lanes = len(lane_items)
    for lane_pos, (acct, lane) in enumerate(lane_items):
        equity, last_equity, synced_dt = lane_snaps[acct]
        if lane.environment == "PAPER":
            lane.observe_paper_equity(equity, synced_dt.astimezone(UTC))
        else:
            lane.start_equity = equity
            lane.broker_equity_synced_at_utc = synced_dt.astimezone(UTC).isoformat()
        lane.broker_last_equity = last_equity
        lane._refresh_readonly_daily_fuse(now_et, equity, last_equity)
        lane.equity_verified_at = synced_dt.timestamp()
        if publish:
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                ensure_tca_table(conn)
                ensure_wire_table(conn)
                ensure_parked_fills_table(conn)
            if shared_data is None:
                shared_data = ExtremeMoverScanner.from_env(lane.account).data_client
            lane_deadline = _lane_reconcile_deadline(
                reconcile_deadline,
                remaining_lanes=total_lanes - lane_pos,
            )
            try:
                (
                    lane_reconcile_clean,
                    lane_reconcile_err,
                    lane_parked_count,
                    reconcile_handled_fault,
                    reconcile_outcome,
                ) = _reconcile_lane_observation(
                    lane,
                    shared_data,
                    lane_deadline=lane_deadline,
                    run_parked_step=(lane_pos == total_lanes - 1),
                )
            except Exception as exc:
                exec_perm_faults.add(acct)
                if exec_perm_error is None:
                    exec_perm_error = exc
                pending_status_kwargs[acct] = {
                    "equity": float(equity),
                    "session": session,
                    "open_positions_count": len(active_by_acct[acct]),
                    "observation": True,
                    "reconcile_clean": False,
                    "last_reconcile_error": str(exc)[:240],
                    "reconcile_parked_fills_count": None,
                    "reconcile_cycle": None,
                    "publication_generation_id": publication_generation_id,
                }
                continue
            if reconcile_handled_fault:
                exec_handled_faults.add(acct)
            elif (
                lane_reconcile_clean is None
                and isinstance(reconcile_outcome, dict)
                and reconcile_outcome.get("backlog_remaining")
                and not reconcile_outcome.get("zero_progress_deferral")
            ):
                backlogged_lanes.append((acct, lane))
            pending_status_kwargs[acct] = {
                "equity": float(equity),
                "session": session,
                "open_positions_count": len(active_by_acct[acct]),
                "observation": True,
                "reconcile_clean": lane_reconcile_clean,
                "last_reconcile_error": lane_reconcile_err,
                "reconcile_parked_fills_count": lane_parked_count,
                "reconcile_cycle": reconcile_outcome,
                "publication_generation_id": publication_generation_id,
            }
    if publish:
        pass2_faulted, pass2_perm_error = _drain_backlogged_lanes_under_deadline(
            backlogged_lanes,
            pending_status_kwargs,
            shared_data=shared_data,
            reconcile_deadline=reconcile_deadline,
        )
        any_perm_error = exec_perm_error or pass2_perm_error
        # Read broker positions after every lane's reconcile so a slow position read never takes
        # from a lane's reconcile budget, and write each lane's status once with its parity
        # result (never exposing an intermediate ``not_checked`` status on disk). On permanent
        # faults, flush healthy lanes + explicit FAILING status to disk before re-raising.
        parity_perm_error = _publish_lane_statuses_with_parity(
            [
                (acct, lane, acct in exec_handled_faults or acct in exec_perm_faults)
                for acct, lane in lane_items
            ],
            pending_status_kwargs,
            pass2_faulted=pass2_faulted | exec_perm_faults,
            shared_data=None if any_perm_error is not None else shared_data,
            inventory_checks=inventory_checks,
            deferred_status_writes=None if any_perm_error is not None else deferred_status_writes,
        )
        if any_perm_error is not None:
            raise any_perm_error
        if parity_perm_error is not None:
            raise parity_perm_error
    farm.symbol_lock.reconcile(owners)
    return active_by_acct


def refresh_accounts(
    farm: PaperFarmCoordinator,
    now: datetime,
    session: str,
    *,
    publish: bool = True,
    data_client: Any = None,
    record_fuse: bool = True,
    raw_snapshots: dict[str, tuple[list[Any], list[Any]]] | None = None,
    prefer_execution_status: bool = False,
    reconcile_timeout_secs: float | None = None,
    inventory_checks: dict[str, dict[str, Any]] | None = None,
    publication_generation_id: str | None = None,
    deferred_status_writes: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read every required account and return its positions (account -> symbol -> position).

    Raises when the coordinator's own shape is wrong: a lane set that differs from
    ``farm.required_accounts``, an account without an id or the same account behind two lanes,
    one symbol held on two lanes, or a ledger that belongs to another broker account.

    An account that is restricted, whose open-order read came back full, or whose equity or
    prior-day equity is not a positive number gates **entries only** (R9): this function
    returns the positions all the same, so protective supervision starts from positions and
    orders alone. While any required account is gated, no lane of the coordinator admits an
    entry: every lane's breaker reads tripped in memory (the gate every entry path already
    asks, ``breaker.allow_entry()``) and ``equity_verified_at`` is ``None`` (the hold a live
    lane's choke point asks). Neither is written to ``paper_daily_fuse``, so the gate lifts on
    the first refresh that finds every account healthy. ``account_entry_gates`` states why.

    When requested, publish the raw positions and open orders of this refresh only after it
    completes. A full page of orders cannot attest a complete book.

    With ``publish`` every anchored PAPER lane's post-anchor ledger share position is compared
    with its broker positions (Audit 799) and the result is written to the lane status;
    ``inventory_checks`` (cleared first) receives ``{"positions", "checked_at_utc"}`` per checked
    lane for the performance aggregator. ``positions`` is ``None`` when they could not be read.
    """
    if inventory_checks is not None:
        inventory_checks.clear()
    if raw_snapshots is not None:
        raw_snapshots.clear()
    if set(farm.lanes) != set(farm.required_accounts):
        if tuple(farm.required_accounts) == tuple(ALPACA_LANE_PROFILES):
            raise PermissionError("All three Alpaca paper accounts are required")
        raise PermissionError(
            "Coordinator lanes do not match its required accounts: "
            + ", ".join(sorted(farm.required_accounts))
        )
    reconcile_deadline = _bounded_reconcile_deadline(
        reconcile_timeout_secs,
        *(lane.trading_client for lane in farm.lanes.values()),
        data_client,
    )
    if prefer_execution_status and raw_snapshots is None:
        manifest_inv = _try_refresh_accounts_from_execution_manifests(
            farm,
            now,
            session,
            publish=publish,
            data_client=data_client,
            reconcile_deadline=reconcile_deadline,
            inventory_checks=inventory_checks,
            publication_generation_id=publication_generation_id,
            deferred_status_writes=deferred_status_writes,
        )
        if manifest_inv is not None:
            return manifest_inv
    lanes_list = list(farm.lanes.values())
    distinct_clients = len({id(lane.trading_client) for lane in lanes_list}) == len(lanes_list)
    if distinct_clients and len(lanes_list) > 1:
        with ThreadPoolExecutor(max_workers=len(lanes_list)) as pool:
            snapshots = list(pool.map(_fetch_lane_broker_snapshot, lanes_list))
    else:
        snapshots = [_fetch_lane_broker_snapshot(lane) for lane in lanes_list]

    ids = set()
    inventory = {}
    owners: dict[str, str] = {}
    gates: dict[str, tuple[str, ...]] = {}
    for lane, (account, positions, orders, _) in zip(lanes_list, snapshots, strict=True):
        if not account.id or account.id in ids:
            raise PermissionError(f"{lane.account} is unavailable, blocked or duplicated")
        ids.add(account.id)
        for sym in {o.symbol for o in [*positions, *orders]}:
            if owners.setdefault(sym, lane.account) != lane.account:
                raise PermissionError(f"Overlapping paper exposure for {sym}")
        if reasons := _account_entry_gates(account, orders):
            gates[lane.account] = reasons
    entries_gated = bool(gates)
    if gates != (_ENTRY_GATES.get(farm) or {}):
        if gates:
            LOG.warning("Entries gated by account state, protective supervision goes on: %s", gates)
        else:
            LOG.warning("Entry gate lifted: every required account is healthy")
    _ENTRY_GATES[farm] = gates

    shared_data = data_client
    now_et = now.astimezone(NY)
    lane_snap_pairs = list(zip(lanes_list, snapshots, strict=True))
    if publish and len(lane_snap_pairs) > 1:
        rot_idx = _consume_reconcile_rotation_index(farm.manifest_dir, len(lane_snap_pairs))
        lane_snap_pairs = lane_snap_pairs[rot_idx:] + lane_snap_pairs[:rot_idx]
    total_lanes = len(lane_snap_pairs)
    direct_pending_status: dict[str, dict[str, Any]] = {}
    direct_parity_inputs: dict[str, tuple[AlpacaPaperLane, list[Any], bool]] = {}
    direct_backlogged: list[tuple[str, AlpacaPaperLane]] = []
    direct_perm_faults: set[str] = set()
    direct_perm_error: Exception | None = None
    for lane_pos, (lane, (account, positions, _orders, observed_at)) in enumerate(lane_snap_pairs):
        inventory[lane.account] = {p.symbol: p for p in positions}
        lane.margin_snapshot = conviction.extract_broker_margin_snapshot(account)
        lane.margin_snapshot_at = datetime.now(UTC)
        equity = _positive_decimal(account.equity)
        yesterday = _positive_decimal(account.last_equity)
        if equity is not None:
            if lane.environment == "PAPER":
                lane.observe_paper_equity(equity, observed_at, broker_id=str(account.id))
            else:
                lane.start_equity = equity
        if yesterday is not None:
            lane.broker_last_equity = yesterday
        if lane.environment != "PAPER" and equity is not None and yesterday is not None:
            lane.broker_equity_synced_at_utc = now.astimezone(UTC).isoformat()
        if record_fuse:
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                ensure_tca_table(conn)
                ensure_wire_table(conn)
                ensure_parked_fills_table(conn)
                lane._record_daily_fuse(conn, now_et, equity, yesterday, str(account.id))
        else:
            lane._refresh_readonly_daily_fuse(now_et, equity, yesterday)
        # The entries-only gate, after the fuse row is written and never through it: the fuse
        # latches for the day, an account restriction must not.
        lane._account_entries_gated = entries_gated
        if entries_gated:
            lane.breaker.tripped = True
        lane.equity_verified_at = None if entries_gated else now.timestamp()
        if publish:
            if shared_data is None:
                shared_data = ExtremeMoverScanner.from_env(lane.account).data_client
            lane_deadline = _lane_reconcile_deadline(
                reconcile_deadline,
                remaining_lanes=total_lanes - lane_pos,
            )
            stated_equity = _finite_decimal(account.equity)
            try:
                (
                    lane_reconcile_clean,
                    lane_reconcile_err,
                    lane_parked_count,
                    reconcile_handled_fault,
                    reconcile_outcome,
                ) = _reconcile_lane_observation(
                    lane,
                    shared_data,
                    lane_deadline=lane_deadline,
                    run_parked_step=(lane_pos == total_lanes - 1),
                    refresh_tca_on_fills=True,
                )
            except Exception as exc:
                direct_perm_faults.add(lane.account)
                if direct_perm_error is None:
                    direct_perm_error = exc
                direct_parity_inputs[lane.account] = (lane, positions, True)
                direct_pending_status[lane.account] = {
                    "equity": None if stated_equity is None else float(stated_equity),
                    "session": session,
                    "open_positions_count": len(positions),
                    "observation": True,
                    "reconcile_clean": False,
                    "last_reconcile_error": str(exc)[:240],
                    "reconcile_parked_fills_count": None,
                    "reconcile_cycle": None,
                    "publication_generation_id": publication_generation_id,
                }
                continue
            if (
                not reconcile_handled_fault
                and lane_reconcile_clean is None
                and isinstance(reconcile_outcome, dict)
                and reconcile_outcome.get("backlog_remaining")
                and not reconcile_outcome.get("zero_progress_deferral")
            ):
                direct_backlogged.append((lane.account, lane))
            direct_parity_inputs[lane.account] = (lane, positions, reconcile_handled_fault)
            direct_pending_status[lane.account] = {
                "equity": None if stated_equity is None else float(stated_equity),
                "session": session,
                "open_positions_count": len(positions),
                "observation": True,
                "reconcile_clean": lane_reconcile_clean,
                "last_reconcile_error": lane_reconcile_err,
                "reconcile_parked_fills_count": lane_parked_count,
                "reconcile_cycle": reconcile_outcome,
                "publication_generation_id": publication_generation_id,
            }
    if publish:
        pass2_faulted, pass2_perm_error = _drain_backlogged_lanes_under_deadline(
            direct_backlogged,
            direct_pending_status,
            shared_data=shared_data,
            reconcile_deadline=reconcile_deadline,
            refresh_tca_on_fills=True,
        )
        any_perm_error = direct_perm_error or pass2_perm_error
        parity_perm_error = _publish_lane_statuses_with_parity(
            [
                (acct, lane, reconcile_handled_fault or acct in direct_perm_faults)
                for acct, (
                    lane,
                    _positions,
                    reconcile_handled_fault,
                ) in direct_parity_inputs.items()
            ],
            direct_pending_status,
            pass2_faulted=pass2_faulted | direct_perm_faults,
            shared_data=None if any_perm_error is not None else shared_data,
            inventory_checks=inventory_checks,
            deferred_status_writes=None if any_perm_error is not None else deferred_status_writes,
        )
        if any_perm_error is not None:
            raise any_perm_error
        if parity_perm_error is not None:
            raise parity_perm_error
    farm.symbol_lock.reconcile(owners)
    if raw_snapshots is not None:
        raw_snapshots.update(
            (lane.account, (positions, orders))
            for lane, (_, positions, orders, _) in zip(lanes_list, snapshots, strict=True)
            if isinstance(positions, list)
            and isinstance(orders, list)
            and len(orders) < OPEN_ORDER_READ_LIMIT
        )
    return inventory


def export_ui_snapshot(lane: AlpacaPaperLane) -> None:
    """Publish committed data for DuckDB UI without keeping the writer database attached."""
    out = lane.manifest_dir / "paper_farm_ui"
    out.mkdir(exist_ok=True)
    with open_bounded_duckdb(lane.duckdb_path, read_only=True) as conn:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        for name in ("paper_wire_orders", "paper_tca_fills"):
            if name in tables:
                path = out / f"{lane.account.lower()}_{name}.parquet"
                tmp = path.with_suffix(".parquet.tmp")
                conn.table(name).write_parquet(str(tmp))
                tmp.replace(path)


_INVERSE_HEDGE_SYMBOLS = frozenset({"SOXS", "SQQQ", "SPXS", "SDOW"})


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def reconcile_staged_tv_presets_for_engine(
    manifest_dir: Path,
    farm: PaperFarmCoordinator,
    session: str,
    *,
    movers_doc: dict[str, Any] | None = None,
    tca_allows_entry: bool | None = None,
    active_positions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fail-closed coordination of staged TV presets vs Paper Farm, breakers & Nautilus SANDBOX.

    Never auto-submits any order: always emits `semi_auto_confirmed=False`, `paper_only=True`,
    `live_execution_enabled=False`, and `auto_submit_enabled=False`.
    """
    from tier0_sota.tv.bridge import refuse_live_endpoints

    pack_dir = manifest_dir / "tv_sota_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)
    staged_path = pack_dir / "staged_tv_presets.json"
    if not staged_path.is_file():
        fallback = manifest_dir / "staged_tv_presets.json"
        if fallback.is_file():
            staged_path = fallback

    exec_doc = _read_json_dict(manifest_dir / "paper_farm_execution_status.json")
    ibkr_doc = _read_json_dict(manifest_dir / "ibkr_du_4002_live_automation_status.json")
    owners = dict(farm.symbol_lock.snapshot())

    if active_positions is not None:
        positions_out = [dict(p) for p in active_positions if isinstance(p, dict)]
    else:
        raw_pos = exec_doc.get("active_positions")
        positions_out = (
            [dict(p) for p in raw_pos if isinstance(p, dict)] if isinstance(raw_pos, list) else []
        )
    known_pos_syms = {str(p.get("symbol") or "").strip().upper() for p in positions_out}
    default_exec_mech = (
        "NATIVE_BROKER_STOP_MARKET_RATCHET"
        if session == "RTH"
        else "SYNTHETIC_BOATS_COLLARED_LIMIT"
        if session == "OVERNIGHT"
        else "SYNTHETIC_TICK_SUPERVISED_COLLARED_LIMIT"
        if session in ("PRE_MARKET", "AFTER_HOURS")
        else "SESSION_CLOSED_HOLD_GTC_STOP"
    )
    for sym, acct in sorted(owners.items()):
        if sym and sym not in known_pos_syms:
            positions_out.append(
                {
                    "symbol": sym,
                    "account": acct,
                    "lane_id": (
                        ALPACA_LANE_PROFILES[acct]["lane_id"]
                        if acct in ALPACA_LANE_PROFILES
                        else "IBKR_SMART_24X5"
                    ),
                    "venue_profile": (
                        farm.lanes[acct].venue_profile if acct in farm.lanes else "IBKR_PAPER_4002"
                    ),
                    "active_session": session,
                    "execution_mechanism": default_exec_mech,
                    "adopted_external": False,
                    "auto_adopted_by_engine": True,
                    "source": "symbol_lock",
                }
            )

    venue_handles = farm.venue_order_handles(session=session)
    breakers_tripped = sorted(
        [acct for acct, lane in farm.lanes.items() if not lane.breaker.allow_entry()]
        + ([IBKR_PAPER_ACCOUNT] if not farm.ibkr.breaker.allow_entry() else [])
    )
    tca_ok = True if tca_allows_entry is None else bool(tca_allows_entry)
    ibkr_tcp_ok = ibkr_doc.get("tcp_reachable") is True
    ibkr_ready = ibkr_doc.get("ready") is True

    movers_by_sym: dict[str, dict[str, Any]] = {}
    if isinstance(movers_doc, dict) and isinstance(movers_doc.get("entries"), list):
        for entry in movers_doc["entries"]:
            if isinstance(entry, dict) and entry.get("symbol"):
                movers_by_sym[str(entry["symbol"]).strip().upper()] = entry

    staged_doc = _read_json_dict(staged_path)
    manifest_confirmed_violation = staged_doc.get("semi_auto_confirmed") is True
    raw_presets_val = staged_doc.get("presets")
    raw_presets: list[Any] = raw_presets_val if isinstance(raw_presets_val, list) else []

    decisions: list[dict[str, Any]] = []
    for raw in raw_presets:
        if not isinstance(raw, dict):
            continue
        reasons: list[str] = []
        if manifest_confirmed_violation:
            reasons.append("MANIFEST_SEMI_AUTO_CONFIRMED_TRUE_REFUSED")
        try:
            refuse_live_endpoints(raw)
        except (ValueError, PermissionError):
            reasons.append("LIVE_ENDPOINT_REFUSED")

        qty_raw = raw.get("qty", 1)
        if isinstance(qty_raw, bool) or not isinstance(qty_raw, int) or qty_raw != 1:
            reasons.append("QTY_MUST_BE_1")
        if raw.get("semi_auto_confirmed") is not False:
            reasons.append("SEMI_AUTO_CONFIRMED_MUST_BE_FALSE")

        sym = str(raw.get("symbol") or "").strip().upper()
        if not sym:
            reasons.append("MISSING_SYMBOL")
        raw_side = str(raw.get("side") or "BUY").strip().upper()
        route_side: risk.Side = "SHORT" if raw_side in ("SELL", "SHORT") else "LONG"
        if raw_side not in ("BUY", "SELL", "LONG", "SHORT"):
            reasons.append("INVALID_SIDE")
        if session == "CLOSED":
            reasons.append("SESSION_CLOSED")
        if not tca_ok:
            reasons.append("TCA_RECALIBRATION_REQUIRED")

        mover = movers_by_sym.get(sym, {})
        natr_raw = raw.get("natr_pct") or mover.get("natr_pct") or "0.015"
        try:
            natr_d = Decimal(str(natr_raw))
            if not natr_d.is_finite() or natr_d <= 0:
                natr_d = Decimal("0.015")
        except Exception:  # noqa: BLE001
            natr_d = Decimal("0.015")
        sched_name, sp_map = engine.select_pooled_trailing_schedule(natr_d)
        prof = engine.get_session_protection_profile(session, sp_map)
        rvol_val = (
            raw.get("rvol")
            if raw.get("rvol") is not None
            else (
                mover.get("rvol_normalized")
                if mover.get("rvol_normalized") is not None
                else mover.get("rvol")
            )
        )

        req_vp = str(raw.get("venue_profile") or "").strip().upper()
        req_venue = str(raw.get("venue") or "").strip().upper()
        resolved_vp: str | None = None
        if req_vp:
            if req_vp not in engine.EXECUTION_VENUE_PROFILES:
                reasons.append("UNKNOWN_VENUE_PROFILE")
            else:
                resolved_vp = req_vp
                try:
                    engine.validate_venue_order_capability(req_vp)
                except PermissionError:
                    reasons.append("HOLD_LIVE_PROFILE_REFUSED")
                except ValueError:
                    reasons.append("VENUE_CAPABILITY_REFUSED")
        elif req_venue == "IBKR":
            resolved_vp = "IBKR_PAPER_4002"
        else:
            resolved_vp = str(venue_handles["alpaca_venue_profile"])

        if (
            resolved_vp
            and resolved_vp.startswith("ALPACA")
            and route_side == "SHORT"
            and session == "OVERNIGHT"
        ):
            reasons.append("ALPACA_OVERNIGHT_SHORT_UNSUPPORTED_ROUTE_IBKR_OR_INVERSE")

        if sym and sym in owners:
            reasons.append(f"SYMBOL_LOCKED_BY_{owners[sym]}")

        is_inverse = sym in _INVERSE_HEDGE_SYMBOLS
        if is_inverse and route_side == "LONG":
            origin = f"INVERSE_HEDGE_{sym}"
        elif route_side == "SHORT":
            origin = "DIRECT_SHORT_ETB"
        else:
            origin = "TV_HALF_AUTO_STAGED"

        target_account: str | None = None
        target_lane_id: str | None = None
        if resolved_vp == "IBKR_PAPER_4002":
            target_account = IBKR_PAPER_ACCOUNT
            target_lane_id = "IBKR_SMART_24X5"
            if not farm.ibkr.daily_breaker_allows_entry():
                reasons.append("IBKR_DAILY_DRAWDOWN_BREAKER_TRIPPED")
            if not ibkr_ready and not ibkr_tcp_ok:
                reasons.append("IBKR_PAPER_4002_SOCKET_UNAVAILABLE")
        elif resolved_vp and resolved_vp.startswith("ALPACA_PAPER"):
            lane = select_situation_lane(
                farm.lanes,
                origin=origin,
                natr_pct=natr_d,
                rvol_normalized=rvol_val,
            )
            if lane is None:
                reasons.append("ALL_ALPACA_LANES_BREAKER_TRIPPED_OR_UNAVAILABLE")
            else:
                target_account = lane.account
                target_lane_id = lane.profile["lane_id"]

        handle_spec: dict[str, Any] | None = None
        non_noise_trail: dict[str, Any] | None = None
        sandbox_parity: dict[str, Any] = {
            "environment": "SANDBOX",
            "parity_ok": False,
            "session_order_mode": prof.order_mode,
            "limit_collar_bps": float(prof.limit_collar_bps),
            "outside_rth": bool(prof.outside_rth),
            "trailing_schedule": sched_name,
        }
        if resolved_vp is not None:
            handle_spec = engine.build_venue_order_handle_spec(
                resolved_vp, session=session, trailing_schedule=sched_name
            )
            re_cfg = engine.build_venue_risk_engine_config(resolved_vp)
            ref_raw = raw.get("trigger_price") or mover.get("last_price")
            rule612_stop: float | None = None
            stop_within_cap = True
            if ref_raw is not None and not isinstance(ref_raw, bool):
                try:
                    ref_d = Decimal(str(ref_raw))
                    if ref_d.is_finite() and ref_d > 0:
                        stop_d = risk.compute_capped_stop_price(
                            ref_d, route_side, max_loss_pct=prof.initial_max_loss_pct
                        )
                        loss_pct = abs(ref_d - stop_d) / ref_d
                        stop_within_cap = Decimal("0") < loss_pct <= risk.MAX_STOP_LOSS_PCT
                        rule612_stop = float(stop_d)
                        arch_name = str(
                            raw.get("archetype")
                            or raw.get("setup_archetype")
                            or mover.get("potential_category")
                            or "EARLY_EP_MOMENTUM_BURST"
                        )
                        mover_spread = mover.get("spread_bps")
                        spread_d = Decimal("5")
                        if mover_spread not in (None, "") and not isinstance(mover_spread, bool):
                            cand_sp = Decimal(str(mover_spread))
                            if cand_sp.is_finite() and cand_sp >= Decimal("0"):
                                spread_d = cand_sp
                        nn_raw = engine.compute_non_noise_min_trail_spec(
                            symbol=sym or "SPY",
                            entry_price=ref_d,
                            side=route_side,
                            session=session,
                            natr_pct=natr_d,
                            spread_bps=spread_d,
                            archetype=arch_name,
                            venue_profile=resolved_vp,
                        )
                        cal_trail_raw = (
                            raw.get("min_trailing_pct")
                            if raw.get("min_trailing_pct") is not None
                            else mover.get("min_trailing_pct")
                        )
                        eff_nn_trail = compute_symbol_min_trailing_pct(
                            price=ref_d,
                            natr_pct=natr_d,
                            session=session,
                            spread_bps=spread_d,
                            calibrated_min_trailing_pct=cal_trail_raw,
                            symbol=sym or "SPY",
                            side=route_side,
                            archetype=arch_name,
                            venue_profile=resolved_vp,
                        )
                        non_noise_trail = {
                            "non_noise_min_trail_pct": float(eff_nn_trail),
                            "fast_sell_non_noise_reversal_pct": float(eff_nn_trail),
                            "peak_climax_reverse_trigger_pct": float(
                                nn_raw["peak_climax_reverse_trigger_pct"]
                            ),
                            "auto_reverse_policy": str(nn_raw["auto_reverse_policy"]),
                            "execution_mechanism": str(nn_raw["execution_mechanism"]),
                            "broker_exit_order": str(nn_raw["broker_exit_order"]),
                            "collar_bps": float(nn_raw["collar_bps"]),
                            "extended_hours": bool(nn_raw["extended_hours"]),
                            "rapid_reentry_policy": nn_raw["rapid_reentry_policy"],
                        }
                except Exception:  # noqa: BLE001
                    stop_within_cap = False
            if not stop_within_cap:
                reasons.append("RULE_612_STOP_CAP_VIOLATION")
            sandbox_parity = {
                "environment": "SANDBOX",
                "parity_ok": (
                    not bool(re_cfg.bypass)
                    and stop_within_cap
                    and bool(handle_spec["executable_now"])
                ),
                "risk_engine_bypass": bool(re_cfg.bypass),
                "max_order_submit_rate": str(re_cfg.max_order_submit_rate),
                "max_order_modify_rate": str(re_cfg.max_order_modify_rate),
                "session_order_mode": prof.order_mode,
                "limit_collar_bps": float(prof.limit_collar_bps),
                "outside_rth": bool(prof.outside_rth),
                "trailing_schedule": sched_name,
                "rule_612_stop_price": rule612_stop,
                "stop_loss_pct_within_cap": stop_within_cap,
                "execution_mechanism": (
                    non_noise_trail["execution_mechanism"]
                    if non_noise_trail is not None
                    else default_exec_mech
                ),
                "non_noise_min_trail_pct": (
                    non_noise_trail["non_noise_min_trail_pct"]
                    if non_noise_trail is not None
                    else None
                ),
            }

        ready_confirm = len(reasons) == 0
        alert_id = str(raw.get("alert_id") or "").strip()
        decisions.append(
            {
                "alert_id": alert_id or None,
                "symbol": sym,
                "side": route_side,
                "qty": 1,
                "session": session,
                "origin": origin,
                "venue_profile": resolved_vp,
                "target_account": target_account,
                "target_lane_id": target_lane_id,
                "semi_auto_confirmed": False,
                "auto_submitted": False,
                "auto_adopted_by_engine": True,
                "ready_for_operator_confirm": ready_confirm,
                "discipline_gate": ("READY_FOR_OPERATOR_CONFIRM" if ready_confirm else reasons[0]),
                "blocking_reasons": reasons,
                "order_handle_spec": handle_spec,
                "non_noise_trail_spec": non_noise_trail,
                "nautilus_sandbox_parity": sandbox_parity,
            }
        )

    ready_count = sum(1 for d in decisions if d["ready_for_operator_confirm"])
    adopted_external_n = max(
        int(exec_doc.get("adopted_external_positions_count") or 0),
        sum(1 for p in positions_out if p.get("adopted_external") is True),
    )
    synthetic_offhours_n = max(
        int(exec_doc.get("synthetic_offhours_trailed_count") or 0),
        sum(
            1
            for p in positions_out
            if str(p.get("execution_mechanism") or "").startswith("SYNTHETIC_")
        ),
    )
    peak_reverse_n = max(
        int(exec_doc.get("peak_reverse_armed_count") or 0),
        sum(1 for p in positions_out if p.get("peak_reverse_armed") is True),
    )
    rapid_reentry_n = max(
        int(exec_doc.get("rapid_reentry_ready_count") or 0),
        sum(1 for p in positions_out if p.get("rapid_reentry_ready") is True),
    )
    out_path = pack_dir / "tv_engine_coordination_manifest.json"
    coord_doc: dict[str, Any] = {
        "schema_version": "tier0.tv-engine-coordination.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "active_session": session,
        "paper_only": True,
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "auto_submit_enabled": False,
        "staged_source_path": str(staged_path),
        "tca_calibration_ok": tca_ok,
        "ibkr_tcp_reachable": ibkr_tcp_ok,
        "ibkr_gateway_ready": ibkr_ready,
        "breakers_tripped_accounts": breakers_tripped,
        "any_breaker_tripped": bool(breakers_tripped),
        "symbol_lock_snapshot": owners,
        "active_positions": positions_out,
        "active_positions_count": len(positions_out),
        "adopted_external_positions_count": adopted_external_n,
        "synthetic_offhours_trailed_count": synthetic_offhours_n,
        "peak_reverse_armed_count": peak_reverse_n,
        "rapid_reentry_ready_count": rapid_reentry_n,
        "venue_order_handles": venue_handles,
        "staged_alerts_evaluated": len(decisions),
        "ready_for_operator_confirm_count": ready_count,
        "blocked_count": len(decisions) - ready_count,
        "coordination_decisions": decisions,
        "confirm_command_template": (
            "uv run --no-sync python -m tier0_sota.live.runner "
            "--confirm-tv-alert <ALERT_ID> --qty 1 --dry-run"
        ),
    }
    _atomic_write_json(out_path, coord_doc)
    return coord_doc


@contextlib.contextmanager
def _exclusive_file_lock(
    lock_path: Path,
    *,
    attempts: int = 30,
    retry_base_sec: float = 0.1,
) -> Generator[None]:
    """Delegate to the canonical fail-closed OS exclusive file lock in ``tier0_sota.live.merit``."""
    from tier0_sota.live import merit

    with merit.exclusive_file_lock(lock_path, attempts=attempts, retry_base_sec=retry_base_sec):
        yield


@contextlib.contextmanager
def _observe_cycle_lock(
    lock_path: Path,
    *,
    attempts: int = 30,
    retry_base_sec: float = 0.1,
) -> Generator[None]:
    """Serialize overlapping --observe cycles without holding paper_farm_runner.duckdb."""
    with _exclusive_file_lock(lock_path, attempts=attempts, retry_base_sec=retry_base_sec):
        yield


def publish_matched_observer_manifests(
    manifest_dir: Path,
    *,
    farm: PaperFarmCoordinator,
    deferred_status_writes: Mapping[str, Mapping[str, Any]],
    inventory_checks: Mapping[str, Mapping[str, Any]],
    publication_generation_id: str,
    prom_output_path: Path | None = None,
    otlp_endpoint: str | None = None,
    genai_expected_content_sha256: str | None = None,
) -> dict[str, Any]:
    """Publish lane status files and the performance manifest back-to-back under one generation id.

    Holds a dedicated publication lock so readers never observe a multi-second scan gap between
    lane statuses and ``paper_farm_live_performance_manifest.json``.
    """
    gen_id = str(publication_generation_id or "").strip()
    if not gen_id:
        raise ValueError("publication_generation_id must be a non-empty string")
    live_positions, live_positions_checked_at = _aggregator_inventory_inputs(inventory_checks)
    with _exclusive_file_lock(Path(manifest_dir) / ".paper_farm_publication.lock"):
        for acct, lane in farm.lanes.items():
            kwargs = dict(deferred_status_writes.get(acct) or {})
            if kwargs:
                kwargs["publication_generation_id"] = gen_id
                lane.write_status(**kwargs)
                export_ui_snapshot(lane)
        return aggregate_paper_farm_performance(
            manifest_dir,
            prom_output_path=prom_output_path,
            otlp_endpoint=otlp_endpoint,
            genai_expected_content_sha256=genai_expected_content_sha256,
            live_positions=live_positions,
            live_positions_checked_at_utc=live_positions_checked_at,
            publication_generation_id=gen_id,
        )


def run_cycle(manifest_dir: Path, *, top_k: int, pins: tuple[str, ...]) -> dict[str, Any]:
    activated = datetime.now(UTC)
    started = time.monotonic()
    publication_generation_id = (
        f"pub-{activated.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:12]}"
    )
    verify_paper_environment()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    # Serialize concurrent --observe cycles via a dedicated POSIX flock while holding
    # paper_farm_runner.duckdb ONLY around refresh_accounts() so execution reconciliation
    # is never starved during whole-market scanning or performance aggregation.
    with _observe_cycle_lock(manifest_dir / ".paper_farm_observe_cycle.lock"):
        movers_path = manifest_dir / "live_whole_market_movers_manifest.json"
        ranking_path = manifest_dir / "grand_market_ranking_manifest.json"
        observer = ObserverCycle(
            activated,
            started,
            [_read_json_dict(path).get("generated_at_utc") for path in (movers_path, ranking_path)],
        )
        farm = PaperFarmCoordinator(manifest_dir)
        now = datetime.now(UTC)
        session = engine.classify_us_equity_session_et(int(now.timestamp() * 1e9))
        # Audit 799: the broker positions each anchored PAPER lane was checked against in this
        # cycle, handed to the aggregator. A lane that is not in it was not read.
        inventory_checks: dict[str, dict[str, Any]] = {}
        deferred_status_writes: dict[str, dict[str, Any]] = {}
        # Decouple synchronous IBKR :4002 probe (up to 5s on balance_timeout) from scanner.scan()
        # and Alpaca account refresh while preserving fail-closed PermissionError propagation.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ibkr-health") as ibkr_pool:
            ibkr_future = ibkr_pool.submit(ibkr_health, farm.ibkr)
            paper_status: dict[str, Any] = {}
            scanner = ExtremeMoverScanner.from_env(
                pin_symbols=pins,
                observer=observer,
                paper_feedback_reporting=True,
                paper_feedback_status=paper_status,
            )
            # These lanes and their sessions are owned by this one read-only invocation.
            for lane in farm.lanes.values():
                observer.mount(lane.trading_client)
            try:
                with open_bounded_duckdb(
                    manifest_dir / "paper_farm_runner.duckdb",
                    lock_attempts=30,
                    lock_retry_base_sec=0.1,
                ):
                    observer.call(
                        "account_refresh",
                        _ACCOUNT_REFRESH_STAGE_TIMEOUT_SECS,
                        lambda: refresh_accounts(
                            farm,
                            now,
                            session,
                            data_client=scanner.data_client,
                            prefer_execution_status=True,
                            reconcile_timeout_secs=_ACCOUNT_REFRESH_RECONCILE_TIMEOUT_SECS,
                            inventory_checks=inventory_checks,
                            publication_generation_id=publication_generation_id,
                            deferred_status_writes=deferred_status_writes,
                        ),
                    )
                scan = scanner.scan(top_k=top_k, output_path=movers_path)
            except Exception as exc:
                # Retain each failed interval across subsequent successful replacements.
                failure = {
                    **observer.evidence(),
                    "status": "UNAVAILABLE",
                    "error": type(exc).__name__,
                    "failed_at_utc": datetime.now(UTC).isoformat(),
                }
                with (manifest_dir / "observer_failed_intervals.jsonl").open(
                    "a", encoding="utf-8"
                ) as log:
                    log.write(json.dumps(failure) + "\n")
                raise
            reachable = ibkr_future.result()
        if scan.get("reason") == FEED_BOUNDARY_FIRST_MINUTE_NO_BARS:
            # Record this interval in --observe output without regenerating
            # presets or tickets from a previous scan still on disk.
            return {
                "session": scan["session"],
                "paper_only": True,
                "live_execution_enabled": False,
                "observer": observer.evidence(),
                "status": "UNAVAILABLE",
                "reason": scan["reason"],
                "feed": scan["feed"],
                "scan_rows": None,
                "ibkr_tcp_reachable": reachable,
            }
        from tier0_sota.live.execution import cost_calibration_allows_entry

        tca_ok = cost_calibration_allows_entry(manifest_dir)
        bundle_path = manifest_dir / "live_lane_order_preset_bundle.json"
        build_live_lane_preset_bundle(
            scan,
            lanes=farm.lanes,
            output_path=bundle_path,
            tca_allows_entry=tca_ok,
        )
        coord = reconcile_staged_tv_presets_for_engine(
            manifest_dir,
            farm,
            session,
            movers_doc=scan,
            tca_allows_entry=tca_ok,
        )
        tickets = refresh_tickets_from_paths(
            movers_path=movers_path,
            bundle_path=bundle_path,
            out_dir=manifest_dir / "tv_sota_pack",
            venue="ALPACA",
        )
        otlp_url = (
            os.environ.get("TIER0_OTLP_METRICS_URL", "http://127.0.0.1:4318/v1/metrics").strip()
            or None
        )
        expected_genai_sha = (
            os.environ.get("TIER0_GENAI_EXPECTED_CONTENT_SHA256", "").strip().lower() or None
        )
        prom_path = manifest_dir / "paper_farm_metrics.prom"
        perf = publish_matched_observer_manifests(
            manifest_dir,
            farm=farm,
            deferred_status_writes=deferred_status_writes,
            inventory_checks=inventory_checks,
            publication_generation_id=publication_generation_id,
            prom_output_path=prom_path,
            otlp_endpoint=otlp_url,
            genai_expected_content_sha256=expected_genai_sha,
        )
        tv_meta = perf.get("tv_half_auto") or {}
        venue_handles = coord.get("venue_order_handles") or {}
        ibkr_status = _read_json_dict(farm.ibkr.status_path)
        ibkr_ready = ibkr_status.get("ready") is True
        result = {
            "session": session,
            "paper_only": True,
            "live_execution_enabled": False,
            "observer": {**observer.evidence(), "generated_at_utc": scan.get("generated_at_utc")},
            "accounts_authenticated": len(farm.lanes) + (1 if ibkr_ready else 0),
            "ibkr_tcp_reachable": reachable,
            "ibkr_gateway_ready": ibkr_ready,
            "scan_rows": scan["ranked_count"],
            "tickets": tickets["staged_count"],
            "standby_presets": len(tickets.get("standby_presets") or ()),
            "unusual_vol_count": int(tv_meta.get("unusual_vol_count") or 0),
            "darkpool_hits_count": int(tv_meta.get("darkpool_hits_count") or 0),
            "tv_coordination_evaluated": int(coord.get("staged_alerts_evaluated") or 0),
            "tv_coordination_ready": int(coord.get("ready_for_operator_confirm_count") or 0),
            "active_positions_count": int(coord.get("active_positions_count") or 0),
            "adopted_external_positions_count": int(
                coord.get("adopted_external_positions_count") or 0
            ),
            "synthetic_offhours_trailed_count": int(
                coord.get("synthetic_offhours_trailed_count") or 0
            ),
            "peak_reverse_armed_count": int(coord.get("peak_reverse_armed_count") or 0),
            "rapid_reentry_ready_count": int(coord.get("rapid_reentry_ready_count") or 0),
            "combined_max_rpm": int(venue_handles.get("combined_max_rpm") or 0),
            "tca_fills": perf["summary"]["tca_fills_count"],
            "paper_live_deployed": perf["paper_live_deployed"],
            "prom_metrics_written": prom_path.is_file(),
        }
        _atomic_write_json(
            manifest_dir / "paper_farm_live_auto_entry_status.json",
            {
                **result,
                **feedback_policy_fields(paper_status),
                "generated_at_utc": perf["generated_at_utc"],
                "macro_regime": scan.get("macro_regime") or {},
                "tv_half_auto": tv_meta,
                "tv_engine_coordination": {
                    "schema_version": coord["schema_version"],
                    "staged_alerts_evaluated": coord["staged_alerts_evaluated"],
                    "ready_for_operator_confirm_count": coord["ready_for_operator_confirm_count"],
                    "blocked_count": coord["blocked_count"],
                    "active_positions_count": coord["active_positions_count"],
                    "adopted_external_positions_count": coord["adopted_external_positions_count"],
                    "synthetic_offhours_trailed_count": coord["synthetic_offhours_trailed_count"],
                    "peak_reverse_armed_count": coord["peak_reverse_armed_count"],
                    "rapid_reentry_ready_count": coord["rapid_reentry_ready_count"],
                    "any_breaker_tripped": coord["any_breaker_tripped"],
                    "semi_auto_confirmed": False,
                    "auto_submit_enabled": False,
                },
                "venue_order_handles": venue_handles,
                "accounts": {
                    acct: {
                        "venue": "ALPACA" if acct in farm.lanes else "IBKR",
                        "venue_profile": metrics["lane_id"],
                        "execution_venue_profile": (
                            farm.lanes[acct].venue_profile
                            if acct in farm.lanes
                            else "IBKR_PAPER_4002"
                        ),
                        "rate_limit_rpm": (
                            farm.lanes[acct].rate_budget.max_rpm
                            if acct in farm.lanes
                            else farm.ibkr.rate_budget_max_rpm
                        ),
                        "exit_reserve_rpm": (
                            farm.lanes[acct].rate_budget.exit_reserve_rpm
                            if acct in farm.lanes
                            else farm.ibkr.rate_budget.exit_reserve_rpm
                        ),
                        "ready": (metrics["worker_verified"] if acct in farm.lanes else ibkr_ready)
                        and session != "CLOSED",
                        "status": (
                            "Paper account authenticated · " + session
                            if acct in farm.lanes
                            else "Paper DU authenticated · " + session
                            if ibkr_ready
                            else "DU login unverified"
                            if reachable
                            else "Paper socket unavailable"
                        ),
                    }
                    for acct, metrics in perf["per_lane"].items()
                },
            },
        )
        return result


def live_manifest_dir_for(shared_dir: Path) -> Path:
    """Manifest directory of the live venue beside a paper one: ``<data root>/live/manifests``.

    The data root is the parent of the paper (shared) manifest directory, so a run pointed at a
    sandbox root keeps its live files inside that sandbox. For the default paper directory this
    is ``paper_farm.default_live_manifest_dir()``.
    """
    return shared_dir.parent / "live" / "manifests"


def _first_adoption_stop(
    lane: AlpacaPaperLane,
    *,
    symbol: str,
    side: risk.Side,
    entry_px: Decimal,
    curr_px: Decimal,
    session: str,
) -> dict[str, Any]:
    """The stop a first adoption of this position starts with. Pure: no broker, no ledger.

    Mirror of the stop arithmetic in ``execution.adopt_unmanaged_broker_positions`` as the
    supervisor runs it at start (no scanner width: the default NATR, spread and archetype). A
    position first seen under water is anchored at the price at which it is seen; one in profit
    past the break-even trigger starts at the ratcheted stop, never at or through the price.
    ``tests/test_live_runner_modes.py`` holds this equal to what the supervisor attaches.
    """
    is_long = side == "LONG"
    better = max if is_long else min
    behind = (lambda a, b: a < b) if is_long else (lambda a, b: a > b)
    natr = Decimal("0.015")
    spread = Decimal("5") if session == "RTH" else Decimal("8")
    archetype = "PREMARKET_EARLY_IGNITION" if session == "PRE_MARKET" else "EARLY_EP_MOMENTUM_BURST"
    under_water = behind(curr_px, entry_px)
    ref_px = curr_px if under_water else entry_px
    spec = engine.compute_non_noise_min_trail_spec(
        symbol=symbol,
        entry_price=ref_px,
        side=side,
        session=session,
        natr_pct=natr,
        spread_bps=spread,
        archetype=archetype,
        venue_profile=lane.venue_profile,
    )
    initial_stop: Decimal = spec["initial_stop_price"]
    nn_pct: Decimal = spec["non_noise_min_trail_pct"]
    peak_px = better(ref_px, curr_px)
    stop = initial_stop
    _, schedule = engine.select_pooled_trailing_schedule(natr)
    profile = engine.get_session_protection_profile(session, schedule)
    fav_gain = (peak_px - ref_px) if is_long else (ref_px - peak_px)
    if fav_gain / ref_px >= profile.breakeven_trigger_pct:
        prog_stop, _tier, _ = engine.compute_progressive_trailing_stop(
            entry_price=ref_px,
            side=side,
            favorable_extreme=peak_px,
            current_stop=initial_stop,
            initial_stop=initial_stop,
            natr_pct=natr,
            profile=profile,
        )
        nn_raw = max(
            risk.TICK_SUB_DOLLAR,
            peak_px * (Decimal("1") - nn_pct if is_long else Decimal("1") + nn_pct),
        )
        nn_stop = risk.quantize_rule_612(nn_raw, side=side, is_stop=True)
        cand_stop = better(prog_stop, nn_stop) if behind(nn_stop, peak_px) else prog_stop
        if behind(cand_stop, curr_px):
            stop = better(initial_stop, cand_stop)
    return {
        "under_water": under_water,
        "reference_price": ref_px,
        "adoption_anchor_price": curr_px if under_water else None,
        "initial_stop_price": initial_stop,
        "stop_price": stop,
        "natr_pct": natr,
        "non_noise_min_trail_pct": nn_pct,
    }


def _at_or_through(price: Decimal, stop: Decimal, *, long: bool) -> bool:
    """True when ``price`` has reached ``stop`` from the side the position profits on."""
    return price <= stop if long else price >= stop


def _persisted_open_lifecycles(lane: AlpacaPaperLane) -> tuple[dict[str, dict[str, Any]], bool]:
    """Open lifecycles in the lane's ledger, read-only: symbol -> side, stop, exit_triggered.

    The second value is False when a ledger file exists and could not be read. A missing
    ledger is an empty, readable one; nothing is created.
    """
    if not lane.duckdb_path.is_file():
        return {}, True
    try:
        with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                return {}, True
            rows = db.execute(
                "SELECT symbol, side, coalesce(active_stop, initial_stop), exit_triggered "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            ).fetchall()
    except duckdb.Error as exc:
        LOG.warning("Live self-check: ledger of %s unreadable: %s", lane.account, exc)
        return {}, False
    return {
        str(sym or "").strip().upper(): {
            "side": str(side or "").strip().upper(),
            "stop_price": _positive_decimal(stop),
            "exit_triggered": triggered is True,
        }
        for sym, side, stop, triggered in rows
    }, True


def run_live_self_check(manifest_dir: Path, *, shared_dir: Path) -> dict[str, Any]:
    """What the live lane would find and do on a start now, from reads alone. Places nothing.

    Through the live coordinator it reads the account, the positions, the open orders, the
    broker clock and each held asset; from the lane's ledger, when one exists, the open
    lifecycles (read-only). It sends no order, cancel or replace and writes no file. For every
    position it states the resting cover the broker already holds, the stop the lane would use
    (the persisted one of an open lifecycle, else the first-adoption stop) and the order the
    stop-coverage reconciler would attach for the uncovered whole shares, and it marks a
    position that would exit at once (``would_exit_immediately``, ``exit_reasons``):

    * ``PERSISTED_EXIT_TRIGGERED`` / ``PERSISTED_STOP_AT_OR_THROUGH_PRICE``: the lane's open
      lifecycle for the symbol is already triggered, or its stop is at or through the price;
    * ``ADOPTION_STOP_AT_OR_THROUGH_PRICE``: the first-adoption stop is (checked, not assumed);
    * ``RESTING_STOP_AT_OR_THROUGH_PRICE``: a working exit-side stop already rests at or through
      the position's current price. The broker triggers it when the regular session trades,
      whether the lane runs or not.

    The first three are what the lane's own start would do (``would_exit_on_start``) and are
    ``start_blockers``, as is a read that is incomplete (a full order read, an unreadable
    ledger, a position stated without a price). A resting broker stop through the price is
    marked and listed in ``notes``, which is informational. ``coverage`` is the lossless
    coverage record of the same reads with no guard running: what the broker protects natively
    today; every other share reads ``UNPROTECTED:NO_GUARD``. The account's id, number and
    money amounts are not part of the report.
    """
    from tier0_sota.live import execution

    opt_in = verify_live_environment()
    execution._live_evidence_dir(manifest_dir, shared_dir)
    farm = build_live_venue_coordinator(manifest_dir, autonomous_opt_in=opt_in)
    farm.assert_single_environment()
    if farm.environment != "LIVE" or len(farm.lanes) != 1:
        raise PermissionError("Refused live self-check: not the live venue's coordinator")
    (lane,) = farm.lanes.values()
    lane.assert_integrity()
    broker = lane.trading_client
    account = broker.get_account()
    positions = list(broker.get_all_positions() or ())
    open_orders = execution._read_open_orders(broker)
    if open_orders is None:
        raise RuntimeError("Live self-check could not read the open orders")
    # Sessions follow the broker clock when the host clock is off, as in the supervisor (R2).
    skew = execution._measure_broker_clock_skew(broker)
    skewed = skew is not None and abs(skew) > execution.CLOCK_SKEW_MAX_SECS
    now = datetime.now(UTC)
    session = engine.classify_us_equity_session_et(
        time.time_ns() + (int(skew * 1_000_000_000) if skew is not None and skewed else 0)
    )
    persisted, ledger_readable = _persisted_open_lifecycles(lane)
    coverage = execution.build_lossless_coverage_record(
        farm,
        {},
        {lane.account: {str(getattr(pos, "symbol", "") or ""): pos for pos in positions}},
        session=session,
        now_utc=now,
        last_feed_trade={},
        open_orders={lane.account: open_orders},
    )
    native_by_symbol = {
        row["symbol"]: int(row["natively_protected_shares"])
        for row in coverage["share_protection_table"]
    }

    rows: list[dict[str, Any]] = []
    blockers: list[str] = []
    notes: list[str] = []
    for pos in positions:
        raw_symbol = str(getattr(pos, "symbol", "") or "").strip().upper()
        parsed = execution._parse_position_for_adoption(pos)
        if parsed is None:
            # The supervisor cannot put such a position under a guard either.
            rows.append({"symbol": raw_symbol, "eligible": False, "action": "NONE_UNPARSEABLE"})
            blockers.append(f"UNPARSEABLE_POSITION:{raw_symbol}")
            continue
        sym, side, abs_qty, entry_px, curr_px = parsed
        is_long = side == "LONG"
        whole = abs_qty.to_integral_value(rounding=ROUND_FLOOR)
        exit_side, entry_side = ("sell", "buy") if is_long else ("buy", "sell")
        ineligible = execution._adoption_ineligible_reason(pos, broker, abs_qty)
        working = execution._exit_side_orders(open_orders, sym, exit_side)
        # Cover as the stop-coverage reconciler counts it: resting GTC stops on the exit side,
        # the harness's own fixed stops apart from everything else (a native trailing stop, an
        # activated stop leg, a stop the owner placed).
        own_stops = 0
        own_qty = Decimal("0")
        other_qty = Decimal("0")
        for order in working:
            if not execution._is_resting_cover_stop(order):
                continue
            remaining = execution._order_remaining_qty(order)
            if execution._is_harness_stop(order):
                own_stops += 1
                own_qty += remaining if remaining is not None else Decimal("0")
            else:
                # A stop that states no quantity is taken to cover the whole position.
                other_qty += remaining if remaining is not None else whole
        target_own = max(Decimal("0"), whole - other_qty)
        qty_available = execution._available_qty(pos, long=is_long)
        available = (
            qty_available.to_integral_value(rounding=ROUND_FLOOR)
            if qty_available is not None
            else whole
        )
        lifecycle = persisted.get(sym)
        if lifecycle is not None and (lifecycle["side"] != side or lifecycle["stop_price"] is None):
            # The other side, or no stop on record: the lane ends that lifecycle and adopts.
            notes.append(f"PERSISTED_LIFECYCLE_NOT_REUSED:{sym}")
            lifecycle = None
        adoption = _first_adoption_stop(
            lane, symbol=sym, side=side, entry_px=entry_px, curr_px=curr_px, session=session
        )
        stop_px: Decimal = adoption["stop_price"] if lifecycle is None else lifecycle["stop_price"]

        # Why the position would exit at once. A resting broker stop that is already through the
        # price fires at the broker whether the lane runs or not: it is marked and noted. The
        # other reasons are what the lane's own start would do, and those block a start.
        exit_reasons: list[str] = []
        resting_levels = [
            _positive_decimal(getattr(order, "stop_price", None)) for order in working
        ]
        if any(
            level is not None and _at_or_through(curr_px, level, long=is_long)
            for level in resting_levels
        ):
            exit_reasons.append("RESTING_STOP_AT_OR_THROUGH_PRICE")
            notes.append(f"BROKER_STOP_AT_OR_THROUGH_PRICE:{sym}")
        exit_on_start: str | None = None
        if lifecycle is not None and lifecycle["exit_triggered"]:
            exit_on_start = "PERSISTED_EXIT_TRIGGERED"
        elif _at_or_through(curr_px, stop_px, long=is_long):
            exit_on_start = (
                "ADOPTION_STOP_AT_OR_THROUGH_PRICE"
                if lifecycle is None
                else "PERSISTED_STOP_AT_OR_THROUGH_PRICE"
            )
        if exit_on_start is not None:
            exit_reasons.append(exit_on_start)
            blockers.append(f"WOULD_EXIT_ON_START:{sym}")

        would_attach: dict[str, Any] | None = None
        if ineligible is not None:
            action = "NONE_INELIGIBLE"
            notes.append(f"INELIGIBLE:{sym}:{ineligible}")
        elif lifecycle is not None and lifecycle["exit_triggered"]:
            # The restored guard is already exiting: its exit state machine owns the shares.
            action = "NONE_EXIT_TRIGGERED"
        elif any(
            str(getattr(order, "client_order_id", "") or "").startswith(
                execution._HARNESS_EXIT_PREFIX
            )
            for order in working
        ):
            action = "NONE_EXIT_IN_FLIGHT"
        elif own_stops:
            # A stop of this harness from an earlier run: the reconciler sizes it to the target.
            action = "LANE_STOP_PRESENT"
        elif target_own == 0:
            action = "NONE_COVERED"
        elif min(target_own, available) < 1:
            action = "NONE_NO_QTY_AVAILABLE"
            notes.append(f"UNCOVERED_NO_QTY_AVAILABLE:{sym}")
        else:
            action = "ATTACH_STOP"
            would_attach = {
                "order_type": "stop",
                "side": exit_side,
                "time_in_force": "gtc",
                "qty": int(min(target_own, available)),
                "stop_price": str(stop_px),
            }
        rows.append(
            {
                "symbol": sym,
                "side": side,
                "position_qty": str(abs_qty),
                "whole_shares": int(whole),
                "fractional_remainder": str(abs_qty - whole),
                "avg_entry_price": str(entry_px),
                "current_price": str(curr_px),
                "eligible": ineligible is None,
                "ineligible_reason": ineligible,
                "natively_protected_shares": native_by_symbol.get(sym, 0),
                "lane_stop_shares": int(own_qty),
                "lane_stop_target_shares": int(target_own),
                "qty_available": None if qty_available is None else str(qty_available),
                "opposite_side_working_orders": len(
                    execution._exit_side_orders(open_orders, sym, entry_side)
                ),
                "stop_basis": "FIRST_ADOPTION" if lifecycle is None else "PERSISTED_LIFECYCLE",
                "stop_price": str(stop_px),
                "first_adoption": {
                    key: value if isinstance(value, bool) or value is None else str(value)
                    for key, value in adoption.items()
                },
                "action": action,
                "would_attach": would_attach,
                "would_exit_immediately": bool(exit_reasons),
                "would_exit_on_start": exit_on_start is not None,
                "exit_reasons": exit_reasons,
            }
        )
    rows.sort(key=lambda row: str(row["symbol"]))

    held = {str(row["symbol"]) for row in rows}
    orphan_stops = sorted(
        str(getattr(order, "symbol", "") or "").strip().upper()
        for order in open_orders
        if execution._is_harness_stop(order)
        and str(getattr(order, "symbol", "") or "").strip().upper() not in held
        and execution._enum_text(getattr(order, "status", "")) in execution._WORKING_ORDER_STATUSES
    )
    gates = _account_entry_gates(account, open_orders)
    if len(open_orders) >= OPEN_ORDER_READ_LIMIT:
        blockers.append("OPEN_ORDER_READ_INCOMPLETE")
    if not ledger_readable:
        blockers.append("LEDGER_UNREADABLE")
    if skewed:
        notes.append("HOST_CLOCK_SKEWED_ENTRIES_BLOCKED")
    notes.extend(f"ENTRY_GATE:{gate}" for gate in gates)
    notes.extend(f"ORPHAN_LANE_STOP_WOULD_BE_RELEASED:{sym}" for sym in orphan_stops)
    status = getattr(account, "status", None)
    return {
        "schema_version": LIVE_SELF_CHECK_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "mode": "READ_ONLY",
        "environment": farm.environment,
        "account_alias": lane.account,
        "venue_profile": lane.venue_profile,
        "paper_only": farm.environment == "PAPER",
        "live_execution_enabled": farm.autonomous_opt_in is True,
        "session": session,
        "clock_skew": {
            "status": "UNVERIFIED" if skew is None else "SKEWED" if skewed else "OK",
            "skew_secs": None if skew is None else str(skew),
            "max_skew_secs": str(execution.CLOCK_SKEW_MAX_SECS),
            "session_clock": "BROKER" if skewed else "HOST",
        },
        "account": {
            "status": str(getattr(status, "value", status) or ""),
            "trading_blocked": getattr(account, "trading_blocked", None),
            "account_blocked": getattr(account, "account_blocked", None),
            "trade_suspended_by_user": getattr(account, "trade_suspended_by_user", None),
            "entry_gates": list(gates),
        },
        "positions_count": len(rows),
        "open_orders_count": len(open_orders),
        "ledger_readable": ledger_readable,
        "persisted_open_lifecycles": sorted(persisted),
        "positions": rows,
        "stops_to_attach": [
            {"symbol": row["symbol"], **row["would_attach"]}
            for row in rows
            if row.get("would_attach")
        ],
        "would_exit_immediately": [
            row["symbol"] for row in rows if row.get("would_exit_immediately")
        ],
        "orphan_lane_stops": orphan_stops,
        "start_blockers": sorted(blockers),
        "notes": sorted(notes),
        "coverage": coverage,
    }


LIVE_TIER3_STATUS_SCHEMA = "tier0.live-tier3-status.v1"
LIVE_PROMOTION_STATE_LOCK_FILENAME = ".live_promotion_state.lock"
_LIVE_EVIDENCE_OBSERVATION_TS_KEYS: tuple[str, ...] = (
    "as_of_utc",
    "observed_at_utc",
    "evidence_as_of_utc",
    "observed_at",
)
_LIVE_EVIDENCE_METADATA_TS_KEYS: tuple[str, ...] = (
    "generated_at_utc",
    "updated_at",
)
_LIVE_EVIDENCE_TS_KEYS: tuple[str, ...] = (
    *_LIVE_EVIDENCE_OBSERVATION_TS_KEYS,
    *_LIVE_EVIDENCE_METADATA_TS_KEYS,
)


def _validate_live_evidence_freshness(
    live_ev: Mapping[str, Any] | None,
    *,
    now_utc: datetime,
    max_age_hours: int,
    future_skew_tolerance: timedelta,
) -> tuple[bool, str | None]:
    """Delegate live-evidence freshness validation to canonical ``tier0_sota.live.merit`` helper."""
    from tier0_sota.live import merit

    return merit.validate_live_evidence_freshness(
        live_ev,
        now_utc=now_utc,
        max_age_hours=max_age_hours,
        future_skew_tolerance=future_skew_tolerance,
    )


def _evaluate_tier3_state_with_freshness(
    shared_dir: Path,
    live_dir: Path,
    *,
    prior_state: dict[str, Any] | None,
    now_utc: datetime,
    limits: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate Tier-3 state via canonical ``merit.evaluate_promotion_state_with_freshness``."""
    from tier0_sota.live import execution, merit

    live_ev = execution._read_optional_json_object(
        live_dir / execution.LIVE_PROMOTION_EVIDENCE_FILENAME
    )
    return merit.evaluate_promotion_state_with_freshness(
        shared_dir,
        prior_state=prior_state,
        live_evidence=live_ev,
        now_utc=now_utc,
        thresholds=limits,
    )


def _preserve_maintenance_demotion_latches(
    prior_state: Mapping[str, Any],
    next_state: dict[str, Any],
    *,
    now_utc: datetime,
) -> dict[str, Any]:
    """Ensure maintenance refresh NEVER releases a DEMOTED status or latched=True leg."""
    from tier0_sota.live import merit

    prior_legs = prior_state.get("legs")
    next_legs = next_state.get("legs")
    if not isinstance(prior_legs, Mapping) or not isinstance(next_legs, dict):
        return next_state
    for leg in merit.LEGS:
        raw_prior = prior_legs.get(leg)
        if not isinstance(raw_prior, Mapping):
            continue
        prior_status = str(raw_prior.get("status") or "").strip().upper()
        prior_latched = raw_prior.get("latched") is True
        if prior_status != "DEMOTED" and not prior_latched:
            continue
        cand = next_legs.get(leg)
        if (
            isinstance(cand, Mapping)
            and cand.get("status") == "DEMOTED"
            and cand.get("latched") is True
            and cand.get("live_entry_eligible") is False
        ):
            continue
        raw_demoted_at = merit._parse_utc(raw_prior.get("demoted_at"))
        if raw_demoted_at is None or raw_demoted_at - now_utc > merit._FUTURE_SKEW_TOLERANCE:
            demoted_at_iso = now_utc.astimezone(UTC).isoformat()
        else:
            demoted_at_iso = raw_demoted_at.astimezone(UTC).isoformat()
        raw_promoted_at = merit._parse_utc(raw_prior.get("promoted_at"))
        promoted_at_iso = (
            raw_promoted_at.astimezone(UTC).isoformat()
            if raw_promoted_at is not None
            and raw_promoted_at - now_utc <= merit._FUTURE_SKEW_TOLERANCE
            else None
        )
        raw_reasons = raw_prior.get("demotion_reasons")
        if (
            isinstance(raw_reasons, list)
            and raw_reasons
            and all(isinstance(r, str) for r in raw_reasons)
        ):
            demotion_reasons = list(dict.fromkeys(raw_reasons))
        else:
            demotion_reasons = [
                "PRIOR_STATE_LATCHED_CONFLICT" if prior_status != "DEMOTED" else "DEMOTION_LATCHED"
            ]
        prior_holds = (
            [str(h) for h in cand.get("hold_reasons", [])]
            if isinstance(cand, Mapping) and isinstance(cand.get("hold_reasons"), list)
            else []
        )
        next_legs[leg] = {
            "status": "DEMOTED",
            "transition": "NONE" if prior_status == "DEMOTED" else "DEMOTED",
            "latched": True,
            "live_entry_eligible": False,
            "promoted_at": promoted_at_iso,
            "demoted_at": demoted_at_iso,
            "demotion_reasons": demotion_reasons,
            "hold_reasons": list(
                dict.fromkeys(
                    ["DEMOTION_LATCHED", "MAINTENANCE_REFRESH_LATCH_PRESERVED", *prior_holds]
                )
            ),
            "capital_step": merit.CAPITAL_LADDER[0].model_dump(mode="json"),
            "capital_step_entered_at": None,
            "clean_round_trips_at_step": 0,
            "cooloff": cand.get("cooloff") if isinstance(cand, Mapping) else None,
        }
    return next_state


def run_live_tier3_status(
    live_dir: Path,
    *,
    shared_dir: Path,
    init_state: bool = False,
    refresh_state: bool = False,
    now_utc: datetime | None = None,
    thresholds: Any = None,
) -> dict[str, Any]:
    """Read-only Tier 3 (Stage 5) Key A merit & Key B opt-in audit for ALPACA_LIVE_PRO_LINE_1000.

    Evaluates ``tier0_sota.live.merit`` against ``shared_dir`` + ``live_dir`` without placing any
    orders or contacting any broker. When ``init_state=True`` and ``live_promotion_state.json``
    does not yet exist, initializes an empty ``PAPER`` state via ``merit.initial_promotion_state``
    (never overwrites an existing state or demotion latch). When ``refresh_state=True`` and a
    valid prior state exists, advances and atomically persists ``live_promotion_state.json`` under
    an exclusive lockfile + compare-and-swap re-read so concurrent execution ``DEMOTED`` writes
    are never clobbered, stale/unattributed live evidence never authorizes upward promotion, and
    existing ``DEMOTED`` / ``latched=True`` states are strictly preserved.
    """
    from tier0_sota.live import execution, merit

    execution._live_evidence_dir(live_dir, shared_dir)
    now = now_utc or datetime.now(UTC)
    limits = merit._configured(thresholds)
    if limits is None:
        raise TypeError("thresholds must be a LivePromotionThresholds or None")
    opt_in_raw = str(os.environ.get("LIVE_EXECUTION_ENABLED") or "").strip().lower()
    if opt_in_raw not in ("", "false", "true"):
        raise PermissionError("LIVE_EXECUTION_ENABLED must be unset, false, or true")
    key_b_opt_in = opt_in_raw == "true"

    state_path = live_dir / execution.LIVE_PROMOTION_STATE_FILENAME
    lock_path = live_dir / LIVE_PROMOTION_STATE_LOCK_FILENAME
    initialized = False
    refreshed = False
    persisted_state: dict[str, Any] | None = None
    persisted_record: dict[str, Any] | None = None

    if init_state or refresh_state:
        with _exclusive_file_lock(lock_path):
            if init_state and not state_path.exists():
                live_dir.mkdir(parents=True, exist_ok=True)
                _atomic_write_json(state_path, merit.initial_promotion_state(now_utc=now))
                initialized = True

            if refresh_state and state_path.is_file():
                # Compare-and-swap under the shared lockfile: if a concurrent execution writer
                # persists a DEMOTED latch while compute_live_promotion_merit runs, re-read the
                # live on-disk state and re-evaluate instead of clobbering it.
                for _cas_attempt in range(3):
                    try:
                        initial_bytes = state_path.read_bytes()
                    except OSError:
                        break
                    initial_sha = hashlib.sha256(initial_bytes).hexdigest()
                    try:
                        parsed_prior = json.loads(initial_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        break
                    if not isinstance(parsed_prior, dict):
                        break

                    next_state, fresh_record = _evaluate_tier3_state_with_freshness(
                        shared_dir,
                        live_dir,
                        prior_state=parsed_prior,
                        now_utc=now,
                        limits=limits,
                    )
                    next_state = _preserve_maintenance_demotion_latches(
                        parsed_prior, next_state, now_utc=now
                    )

                    try:
                        current_bytes = state_path.read_bytes()
                    except OSError:
                        break
                    if hashlib.sha256(current_bytes).hexdigest() != initial_sha:
                        # Concurrent writer modified state_path during evaluation; retry against
                        # the live on-disk state rather than clobbering it.
                        continue

                    _atomic_write_json(state_path, next_state)
                    persisted_state = next_state
                    persisted_record = fresh_record
                    refreshed = True
                    break

    legs_summary: dict[str, Any] = {}
    last_state: dict[str, Any] | None = persisted_state
    last_record: dict[str, Any] | None = persisted_record
    if not (refreshed and last_state is not None and last_record is not None):
        prior_ro = execution._read_optional_json_object(state_path)
        last_state, last_record = _evaluate_tier3_state_with_freshness(
            shared_dir,
            live_dir,
            prior_state=prior_ro,
            now_utc=now,
            limits=limits,
        )
        if prior_ro is not None:
            last_state = _preserve_maintenance_demotion_latches(prior_ro, last_state, now_utc=now)

    for leg in merit.LEGS:
        has_merit = merit.live_entry_leg_merit(
            last_state, last_record, leg, now_utc=now, thresholds=limits
        )
        leg_state = last_state["legs"][leg]
        leg_rec = last_record["legs"][leg]
        legs_summary[leg] = {
            "key_a_merit": has_merit,
            "key_b_opt_in": key_b_opt_in,
            "effective_tier3_granted": bool(has_merit and key_b_opt_in),
            "status": leg_state["status"],
            "live_entry_eligible": leg_state["live_entry_eligible"],
            "latched": leg_state["latched"],
            "capital_step": leg_state["capital_step"],
            "hold_reasons": leg_state["hold_reasons"],
            "demotion_reasons": leg_state["demotion_reasons"],
            "record_merit": leg_rec["merit"],
            "record_reasons": leg_rec["reasons"],
        }
    return {
        "schema_version": LIVE_TIER3_STATUS_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "mode": "MERIT_REFRESH" if refreshed else "READ_ONLY",
        "venue_profile": engine.LIVE_TIERED_VENUE_ID,
        "live_execution_enabled": key_b_opt_in,
        "state_path": str(state_path),
        "state_exists": state_path.is_file(),
        "state_initialized_now": initialized,
        "state_refreshed_now": refreshed,
        "record_inputs_hash": None if last_record is None else last_record.get("inputs_hash"),
        "record_sha256": None if last_record is None else last_record.get("record_sha256"),
        "legs": legs_summary,
    }


def _parse_backfill_order_ids(raw: str | None) -> list[str] | None:
    """Parse ``--backfill-order-ids``: comma-separated ids or ``@PATH`` (one id per line)."""
    if raw is None:
        return None
    text = str(raw).strip()
    if text.startswith("@"):
        text = Path(text[1:]).read_text("utf-8").replace("\n", ",")
    ids = [part.strip() for part in text.split(",") if part.strip()]
    if not ids:
        raise ValueError("--backfill-order-ids holds no non-empty order id")
    canonical_ids: list[str] = []
    for oid in ids:
        try:
            canonical = str(uuid.UUID(oid))
        except ValueError:
            canonical = ""
        if canonical != oid.lower():
            raise ValueError(
                f"--backfill-order-ids holds a non-UUID broker order id: {oid!r} "
                "(expected the canonical hyphenated form)"
            )
        canonical_ids.append(canonical)
    # Broker order ids are lowercase; legacy_orders, window and order-id matching are
    # case-sensitive, so an uppercase id is normalized (and deduplicated) here.
    return list(dict.fromkeys(canonical_ids))


def _bind_request_deadline(client: Any, deadline_mono: float, *, name: str) -> None:
    """Clamp every HTTP request of an alpaca-py REST client to the resolver deadline.

    The pinned alpaca-py ``RESTClient`` sends through ``self._session.request`` with no timeout;
    each request now gets ``timeout = min(10s, remaining)`` and is refused (``TimeoutError``)
    once ``deadline_mono`` has passed, so a hung call cannot hold the observe-cycle lock past
    the deadline. A client without a requests session fails closed.
    """
    session = getattr(client, "_session", None)
    send = getattr(session, "request", None)
    if session is None or not callable(send):
        raise RuntimeError(f"{name} exposes no HTTP session; cannot bound it to the deadline")

    def _request_within_deadline(method: str, url: str, **kwargs: Any) -> Any:
        remaining = deadline_mono - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{name} request refused: resolver deadline reached")
        kwargs["timeout"] = min(_ADJUDICATE_HTTP_TIMEOUT_CAP_SECS, remaining)
        return send(method, url, **kwargs)

    setattr(session, "request", _request_within_deadline)  # noqa: B010


def _build_paper_adjudication_lane(
    manifest_dir: Path, lane_account: str, *, deadline_mono: float
) -> tuple[Any, Any]:
    """Build one validated Alpaca PAPER lane and its market-data client for adjudication.

    Both clients are bound to ``deadline_mono``. The broker account identity is verified only
    under the observe-cycle lock, by ``adjudicate_parked_fills`` / ``backfill_skipped_fills``.
    """
    verify_paper_environment()
    farm = PaperFarmCoordinator(manifest_dir)
    lane = farm.lanes.get(lane_account)
    if lane is None:
        raise PermissionError(f"Paper lane {lane_account!r} is not configured in {manifest_dir}")
    data = ExtremeMoverScanner.from_env(lane.account).data_client
    _bind_request_deadline(lane.trading_client, deadline_mono, name="trading client")
    if data is not None:
        _bind_request_deadline(data, deadline_mono, name="market-data client")
    return lane, data


def _run_resolve_parked_fills_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Dispatch ``--resolve-parked-fills LANE`` to the adjudicator or the backfill + adjudicator.

    Every argument check runs before any broker call: an empty LANE, a missing audit ref, a
    ``--deadline-secs`` outside ``(0, 120]``, a negative ``--offset`` (or one combined with
    backfill), a half window, a window without ``--backfill-order-ids`` or an empty order-id list
    all fail closed.
    """
    raw_lane = str(args.resolve_parked_fills or "").strip()
    if not raw_lane:
        raise ValueError("--resolve-parked-fills requires a non-empty paper LANE")
    lane_acct = raw_lane.upper()
    if lane_acct not in ALPACA_LANE_PROFILES:
        allowed = ", ".join(sorted(ALPACA_LANE_PROFILES))
        raise PermissionError(
            f"Refused non-paper or unknown lane {args.resolve_parked_fills!r}; "
            f"allowed paper lanes: {allowed}"
        )
    if not str(args.audit_ref or "").strip():
        raise ValueError("--resolve-parked-fills requires --audit-ref")
    deadline_secs = float(args.deadline_secs)
    if not 0.0 < deadline_secs <= _MAX_ADJUDICATE_DEADLINE_SECS:
        raise ValueError(
            f"--deadline-secs must be in (0, {_MAX_ADJUDICATE_DEADLINE_SECS:g}], "
            f"got {args.deadline_secs!r}"
        )
    window = args.backfill_window_start is not None or args.backfill_window_end is not None
    if window and (args.backfill_window_start is None or args.backfill_window_end is None):
        raise ValueError("Backfill requires both --backfill-window-start and --backfill-window-end")
    backfill = args.backfill_order_ids is not None
    if window and not backfill:
        raise ValueError("A backfill window requires --backfill-order-ids")
    if backfill and args.activity_id:
        raise ValueError("--activity-id selects parked rows; it cannot be combined with backfill")
    offset = int(args.offset)
    if offset < 0:
        raise ValueError(f"--offset must be >= 0, got {args.offset!r}")
    if backfill and offset:
        raise ValueError("--offset pages parked rows; it cannot be combined with backfill")
    order_ids = _parse_backfill_order_ids(args.backfill_order_ids) if backfill else None
    dry_run = bool(args.dry_run)
    deadline = time.monotonic() + deadline_secs
    lane, data = _build_paper_adjudication_lane(
        args.manifest_dir, lane_acct, deadline_mono=deadline
    )
    if backfill:
        return backfill_skipped_fills(
            lane,
            data,
            manifest_dir=args.manifest_dir,
            audit_ref=args.audit_ref,
            order_ids=order_ids,
            window_start=args.backfill_window_start,
            window_end=args.backfill_window_end,
            max_rows=args.max_rows,
            max_lookups=args.max_lookups,
            deadline_mono=deadline,
            dry_run=dry_run,
        )
    return adjudicate_parked_fills(
        lane,
        data,
        manifest_dir=args.manifest_dir,
        audit_ref=args.audit_ref,
        max_rows=args.max_rows,
        max_lookups=args.max_lookups,
        deadline_mono=deadline,
        execution_ids=args.activity_id,
        dry_run=dry_run,
        offset=offset,
    )


BACKFILL_ANCHOR_RECEIPT_SCHEMA = "tier0.paper-fill-backfill-receipt.v1"


def backfill_lane_fills_since_anchor(
    lane: AlpacaPaperLane,
    data: Any,
    *,
    manifest_dir: Path,
    audit_ref: str,
    anchor_utc: datetime | str | None = None,
    dry_run: bool = True,
    receipt_path: Path | None = None,
    max_pages: int = _DEFAULT_BACKFILL_MAX_PAGES,
    max_lookups: int = _DEFAULT_ADJUDICATE_MAX_LOOKUPS,
    deadline_mono: float | None = None,
    now_utc: datetime | None = None,
    lock_attempts: int = 30,
    lock_retry_base_sec: float = 0.1,
) -> dict[str, Any]:
    """Re-read a lane's broker fill activity since ``anchor_utc`` through the fixed classifier.

    Defaults to ``dry_run=True``, writes a JSON receipt listing per row ``lane``,
    ``execution_id``, ``client_id_prefix``, and ``write_time_utc``, keeps the original
    ``unclaimed_fill`` warning lines, parks unrecognized fills when ``dry_run=False``, and
    reports per-lane reconciliation by execution id (every broker execution is in ``ledger``,
    ``parked``, or ``named_residual``) and net share agreement apart from named residuals.
    Never moves ``paper_activity_cursor``.
    """
    audit_s = _validate_paper_adjudication_lane(lane, audit_ref)
    resolved_anchor = resolve_flat_anchor_utc(
        lane.account,
        {lane.account: anchor_utc} if anchor_utc is not None else PAPER_LANE_FLAT_ANCHORS_UTC,
    )
    if resolved_anchor is None:
        raise ValueError(f"Lane {lane.account} has no flat anchor; pass anchor_utc explicitly")
    eff_deadline = (
        deadline_mono
        if deadline_mono is not None
        else time.monotonic() + _DEFAULT_ADJUDICATE_DEADLINE_SECS
    )
    ref_now = (
        _parse_aware_utc(now_utc, name="now_utc") if now_utc is not None else datetime.now(UTC)
    )
    broker = lane.trading_client
    with _observe_cycle_lock(
        Path(manifest_dir) / ".paper_farm_observe_cycle.lock",
        attempts=lock_attempts,
        retry_base_sec=lock_retry_base_sec,
    ):
        _verify_paper_lane_broker_identity(lane)
        with open_bounded_duckdb(lane.duckdb_path, read_only=dry_run) as conn:
            decisions, override_by_cid = _load_adjudication_decisions(conn)
            group_owners = _load_decision_group_owners(conn, decisions)
            identity = _load_decision_identity(conn)
            test_groups = _load_test_order_groups(conn, lane.account)
            recorded_exec, legacy_orders = _load_recorded_tca_keys(conn, lane.account)
            open_adopted_qty: dict[str, Decimal] = {}
            ed_cols = {str(c).lower() for c in conn.table("paper_entry_decisions").columns}
            if {"symbol", "side", "closed_at", "entry_qty"} <= ed_cols:
                for a_sym, a_side, a_qty in conn.execute(
                    "SELECT symbol, side, entry_qty FROM paper_entry_decisions "
                    "WHERE closed_at IS NULL AND starts_with(client_order_id, 'adopted-') "
                    "AND entry_qty IS NOT NULL"
                ).fetchall():
                    sym_u = str(a_sym or "").strip().upper()
                    qty_d = _finite_decimal(a_qty)
                    if sym_u and qty_d is not None and qty_d > Decimal("0"):
                        signed = qty_d if str(a_side or "").upper() == "LONG" else -qty_d
                        open_adopted_qty[sym_u] = open_adopted_qty.get(sym_u, Decimal("0")) + signed

        budget = [max(0, int(max_lookups))]
        params: dict[str, str] = {
            "after": resolved_anchor.isoformat(),
            "direction": "asc",
            "page_size": str(_FILL_ACTIVITY_PAGE_SIZE),
        }
        activities: list[dict[str, Any]] = []
        pages = 0
        truncated = False
        seen_ids: set[str] = set()
        while True:
            if pages >= max(0, int(max_pages)) or _budget_or_deadline_spent(budget, eff_deadline):
                truncated = True
                break
            budget[0] -= 1
            page = broker.get("/account/activities/FILL", params)
            pages += 1
            if not page:
                break
            for item in page:
                eid = str(item.get("id") or "").strip()
                if eid and eid not in seen_ids:
                    seen_ids.add(eid)
                    activities.append(item)
            if len(page) < _FILL_ACTIVITY_PAGE_SIZE:
                break
            params["page_token"] = str(page[-1]["id"])

        order_cache: dict[str, Any] = {}
        parent_cache: dict[str, Any] = {}
        receipt_rows: list[dict[str, Any]] = []
        simulated_ledger_rows: list[dict[str, Any]] = []
        in_ledger_ids: list[str] = []
        parked_ids: list[str] = []
        named_residual_ids: list[str] = []
        excluded_exec_ids = {
            ex.execution_id.strip()
            for ex in PAPER_ANCHORED_FILL_EXCLUSIONS
            if ex.account.strip().upper() == lane.account
        }

        def _park_row(
            p_fill: Mapping[str, Any],
            p_order: Any | None,
            p_reason: str,
            p_details: Mapping[str, Any],
            *,
            resolution_reason: str | None = None,
        ) -> str | None:
            if dry_run:
                return None
            with open_bounded_duckdb(lane.duckdb_path) as conn:
                ensure_parked_fills_table(conn)
                conn.begin()
                try:
                    _park_reconcile_fill(
                        conn,
                        lane_account=lane.account,
                        fill=p_fill,
                        order=p_order,
                        reason=p_reason,
                        details=p_details,
                        resolution_reason=resolution_reason,
                    )
                    conn.commit()
                except Exception:
                    conn.rollback()
                    raise
            return datetime.now(UTC).isoformat()

        for fill in activities:
            eid = str(fill.get("id") or "").strip()
            oid = str(fill.get("order_id") or "").strip()
            sym = str(fill.get("symbol") or "").strip().upper()
            if oid in order_cache:
                order = order_cache[oid]
            else:
                try:
                    order = broker.get_order_by_id(oid)
                except (APIError, ObserverRequestException) as exc:
                    if not _is_http_404_error(exc):
                        raise
                    order = None
                order_cache[oid] = order
            cid_raw = str(getattr(order, "client_order_id", "") or "").strip() if order else ""
            cid_prefix = _client_id_prefix(cid_raw)

            if eid in recorded_exec or oid in legacy_orders:
                bucket = "named_residual" if eid in excluded_exec_ids else "ledger"
                if bucket == "named_residual":
                    named_residual_ids.append(eid)
                else:
                    in_ledger_ids.append(eid)
                receipt_rows.append(
                    {
                        "lane": lane.account,
                        "execution_id": eid,
                        "order_id": oid,
                        "symbol": sym,
                        "client_id_prefix": cid_prefix,
                        "disposition": "already_in_ledger",
                        "reconciliation_bucket": bucket,
                        "write_time_utc": None,
                    }
                )
                continue

            if order is None:
                wt = _park_row(
                    fill,
                    None,
                    "unattributable_order_404",
                    {"missing_order_id": oid, "audit_ref": audit_s},
                    resolution_reason="unattributable_order_404",
                )
                parked_ids.append(eid)
                receipt_rows.append(
                    {
                        "lane": lane.account,
                        "execution_id": eid,
                        "order_id": oid,
                        "symbol": sym,
                        "client_id_prefix": cid_prefix,
                        "disposition": "unattributable_404",
                        "reconciliation_bucket": "parked",
                        "write_time_utc": wt,
                    }
                )
                continue

            context: Any = decisions.get(order.client_order_id)
            fill_time = _normalize_utc_dt(fill.get("transaction_time"))
            if (
                context is None
                and _replaced_chain_unproven_net(order) is None
                and _unowned_verdict(identity, test_groups, order, fill_time=fill_time) == "test"
            ):
                wt = _park_row(
                    fill,
                    order,
                    _TEST_ORDER_FILL_REASON,
                    {"client_order_id": cid_raw or None, "audit_ref": audit_s},
                    resolution_reason=_TEST_ORDER_FILL_REASON,
                )
                parked_ids.append(eid)
                receipt_rows.append(
                    {
                        "lane": lane.account,
                        "execution_id": eid,
                        "order_id": oid,
                        "symbol": sym,
                        "client_id_prefix": cid_prefix,
                        "disposition": "test_order_fill",
                        "reconciliation_bucket": "parked",
                        "write_time_utc": wt,
                    }
                )
                continue

            if context is None:
                try:
                    ctx_out = exit_context(
                        lane,
                        order,
                        decisions,
                        data,
                        parent_cache=parent_cache,
                        max_lookups=None,
                        max_candidate_lookups=_DEFAULT_EXIT_CONTEXT_MAX_LOOKUPS_PER_ORDER,
                        max_replaces_hops=_DEFERRED_OWNER_CHAIN_LIMIT,
                        order_ref_ts=fill_time,
                        deadline_mono=eff_deadline,
                        lookup_budget=budget,
                        group_owners=group_owners,
                        return_deferred_sentinel=True,
                        return_parent_404_sentinel=True,
                    )
                except _OwnedExitAwaitsCausalQuote as quote_exc:
                    ctx_out = _missing_causal_quote_context(
                        quote_exc,
                        now_utc=ref_now,
                        grace_secs=_OWNED_EXIT_CAUSAL_QUOTE_GRACE_SECS,
                    )
                if isinstance(
                    ctx_out,
                    (
                        _ExitContextDeferred,
                        _ExitContextCapped,
                        _ExitContextReplacesChainLimited,
                        _ExitContextReplacedChainUnproven,
                    ),
                ):
                    wt = _park_row(
                        fill,
                        order,
                        "backfill_unproven_or_capped",
                        {
                            "lane": lane.account,
                            "execution_id": eid,
                            "client_order_id": cid_raw or None,
                            "client_id_prefix": cid_prefix,
                            "tx_time": fill.get("transaction_time"),
                            "audit_ref": audit_s,
                        },
                    )
                    parked_ids.append(eid)
                    receipt_rows.append(
                        {
                            "lane": lane.account,
                            "execution_id": eid,
                            "order_id": oid,
                            "symbol": sym,
                            "client_id_prefix": cid_prefix,
                            "disposition": "parked_open_fault",
                            "reconciliation_bucket": "parked",
                            "write_time_utc": wt,
                        }
                    )
                    continue
                if isinstance(
                    ctx_out, (_ExitContextReplacesAncestorNotFound, _ExitContextParentOrderNotFound)
                ):
                    gone_reason, gone_details = _reconcile_unattributable_404(ctx_out)
                    wt = _park_row(
                        fill,
                        order,
                        gone_reason,
                        {**gone_details, "client_order_id": cid_raw or None, "audit_ref": audit_s},
                        resolution_reason=gone_reason,
                    )
                    parked_ids.append(eid)
                    receipt_rows.append(
                        {
                            "lane": lane.account,
                            "execution_id": eid,
                            "order_id": oid,
                            "symbol": sym,
                            "client_id_prefix": cid_prefix,
                            "disposition": "unattributable_404",
                            "reconciliation_bucket": "parked",
                            "write_time_utc": wt,
                        }
                    )
                    continue
                if ctx_out is None:
                    if _is_legacy_unattributed_exit_cid(cid_raw):
                        wt = None
                        if not dry_run:
                            _record_legacy_unattributed_exit_fill(lane, fill, order)
                            wt = datetime.now(UTC).isoformat()
                        else:
                            raw_s = str(fill.get("side") or "").lower().removesuffix("_short")
                            simulated_ledger_rows.append(
                                {
                                    "ts_utc": fill["transaction_time"],
                                    "account": lane.account,
                                    "broker_order_id": oid,
                                    "execution_id": eid,
                                    "symbol": sym,
                                    "side": "BUY" if raw_s == "buy" else "SELL",
                                    "filled_qty": Decimal(str(fill["qty"])),
                                    "fill_price": Decimal(str(fill["price"])),
                                    "commission_usd": Decimal("0"),
                                    "borrow_fee_usd": Decimal("0"),
                                    "attribution_status": UNATTRIBUTED_LEGACY_EXIT_STATUS,
                                    "owner_client_order_id": None,
                                }
                            )
                        in_ledger_ids.append(eid)
                        receipt_rows.append(
                            {
                                "lane": lane.account,
                                "execution_id": eid,
                                "order_id": oid,
                                "symbol": sym,
                                "client_id_prefix": cid_prefix,
                                "disposition": (
                                    "unattributed_legacy_dry_run"
                                    if dry_run
                                    else "unattributed_legacy_written"
                                ),
                                "reconciliation_bucket": "ledger",
                                "write_time_utc": wt,
                            }
                        )
                        continue
                    LOG.warning("Lane %s unclaimed_fill outside strategy ledger", lane.account)
                    wt = _park_row(
                        fill,
                        order,
                        UNRECOGNIZED_FILL_PARK_REASON,
                        {
                            "lane": lane.account,
                            "execution_id": eid,
                            "client_order_id": cid_raw or None,
                            "client_id_prefix": cid_prefix,
                            "tx_time": fill.get("transaction_time"),
                            "audit_ref": audit_s,
                        },
                    )
                    parked_ids.append(eid)
                    receipt_rows.append(
                        {
                            "lane": lane.account,
                            "execution_id": eid,
                            "order_id": oid,
                            "symbol": sym,
                            "client_id_prefix": cid_prefix,
                            "disposition": "parked_unrecognized",
                            "reconciliation_bucket": "parked",
                            "write_time_utc": wt,
                        }
                    )
                    continue
                context = ctx_out

            kwargs = _owned_broker_fill_record_kwargs(fill, order, context, override_by_cid)
            is_adopted = kwargs.get("attribution_status") == ADOPTED_EXTERNAL_RESIDUAL_STATUS
            wt = None
            if not dry_run:
                lane.record_broker_fill(**kwargs)
                wt = datetime.now(UTC).isoformat()
            else:
                simulated_ledger_rows.append(
                    {
                        "ts_utc": kwargs["ts_utc"],
                        "account": lane.account,
                        "broker_order_id": kwargs["broker_order_id"],
                        "execution_id": kwargs["execution_id"],
                        "symbol": kwargs["symbol"],
                        "side": "BUY" if kwargs["side"] == "LONG" else "SELL",
                        "filled_qty": kwargs["filled_qty"],
                        "fill_price": kwargs["fill_price"],
                        "commission_usd": Decimal("0"),
                        "borrow_fee_usd": Decimal("0"),
                        "attribution_status": kwargs.get("attribution_status"),
                        "owner_client_order_id": kwargs.get("owner_client_order_id"),
                    }
                )
            if is_adopted:
                named_residual_ids.append(eid)
                disp = "adopted_external_residual"
                bucket = "named_residual"
            else:
                in_ledger_ids.append(eid)
                disp = "attributed_dry_run" if dry_run else "attributed_written"
                bucket = "ledger"
            receipt_rows.append(
                {
                    "lane": lane.account,
                    "execution_id": eid,
                    "order_id": oid,
                    "symbol": sym,
                    "client_id_prefix": cid_prefix,
                    "disposition": disp,
                    "reconciliation_bucket": bucket,
                    "write_time_utc": wt,
                }
            )

        ledger_snap = _read_lane_anchor_ledger(lane.duckdb_path)
        all_rows = list(ledger_snap["anchor_ledger_rows"]) + (
            simulated_ledger_rows if dry_run else []
        )
        lane_test_exec, lane_test_orders = ledger_snap["test_fill_keys"].get(
            lane.account, (set(), set())
        )
        anchored = compute_anchored_lane_accounting(
            all_rows,
            account=lane.account,
            flat_anchor_utc=resolved_anchor,
            test_execution_ids=lane_test_exec,
            test_order_ids=lane_test_orders,
        )
        broker_net = _normalize_broker_positions_strict(broker.get_all_positions())
        broker_excl_residuals: dict[str, Decimal] | None
        if broker_net is None:
            broker_excl_residuals = None
        else:
            broker_excl_residuals = dict(broker_net)
            for r_sym, r_qty in open_adopted_qty.items():
                adj = broker_excl_residuals.get(r_sym, Decimal("0")) - r_qty
                if adj == Decimal("0"):
                    broker_excl_residuals.pop(r_sym, None)
                else:
                    broker_excl_residuals[r_sym] = adj
        parity = compute_inventory_parity(
            anchored["_ledger_net_qty"],
            broker_excl_residuals,
            checked_at_utc=ref_now,
        )
        all_broker_ids = sorted(seen_ids)
        accounted_set = set(in_ledger_ids) | set(parked_ids) | set(named_residual_ids)
        unaccounted = sorted(set(all_broker_ids) - accounted_set)
        receipt: dict[str, Any] = {
            "schema_version": BACKFILL_ANCHOR_RECEIPT_SCHEMA,
            "lane": lane.account,
            "audit_ref": audit_s,
            "anchor_utc": resolved_anchor.isoformat(),
            "dry_run": bool(dry_run),
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "pages": pages,
            "truncated": truncated,
            "rows": receipt_rows,
            "reconciliation": {
                "total_broker_executions": len(all_broker_ids),
                "in_ledger_execution_ids": sorted(set(in_ledger_ids)),
                "parked_execution_ids": sorted(set(parked_ids)),
                "named_residual_execution_ids": sorted(set(named_residual_ids)),
                "unaccounted_execution_ids": unaccounted,
                "all_executions_accounted": len(unaccounted) == 0,
                "net_share_agreement_apart_from_residuals": {
                    "agrees": bool(parity["inventory_parity_ok"] is True),
                    "reason": parity["inventory_parity_reason"],
                    "broker_net_qty_by_symbol": (
                        {k: float(v) for k, v in sorted(broker_net.items())}
                        if broker_net is not None
                        else None
                    ),
                    "ledger_net_qty_by_symbol": dict(anchored["anchored_ledger_net_qty_by_symbol"]),
                    "named_residual_qty_by_symbol": {
                        k: float(v) for k, v in sorted(open_adopted_qty.items())
                    },
                    "mismatches": list(parity["inventory_mismatch_symbols"]),
                },
            },
        }
        target_receipt = (
            Path(receipt_path)
            if receipt_path is not None
            else Path(manifest_dir) / f"{lane.account.lower()}_backfill_receipt.json"
        )
        _atomic_write_json(target_receipt, receipt)
        return receipt


def _run_backfill_since_anchor_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Run ``--backfill-since-anchor LANE`` (defaults to dry-run unless ``--apply`` is set)."""
    lane_acct = str(args.backfill_since_anchor or "").strip().upper()
    if lane_acct not in ALPACA_LANE_PROFILES:
        allowed = ", ".join(sorted(ALPACA_LANE_PROFILES))
        raise PermissionError(
            f"Refused non-paper or unknown lane {args.backfill_since_anchor!r}; "
            f"allowed paper lanes: {allowed}"
        )
    if not str(args.audit_ref or "").strip():
        raise ValueError("--backfill-since-anchor requires a non-empty --audit-ref")
    dry_run = bool(args.dry_run) or not bool(args.apply)
    verify_paper_environment()
    farm = PaperFarmCoordinator(args.manifest_dir)
    lane = farm.lanes[lane_acct]
    data = ExtremeMoverScanner.from_env(lane.account).data_client
    return backfill_lane_fills_since_anchor(
        lane,
        data,
        manifest_dir=args.manifest_dir,
        audit_ref=str(args.audit_ref),
        anchor_utc=args.anchor_utc,
        dry_run=dry_run,
        receipt_path=args.receipt_path,
        max_lookups=args.max_lookups,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-dir", type=Path, default=default_manifest_dir())
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--pin-symbols", default=",".join(DEFAULT_PIN_SYMBOLS))
    p.add_argument("--tv-qty", "--qty", dest="tv_qty", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--init-merit-state",
        action="store_true",
        help="With --live-tier3-status, initialize live_promotion_state.json if missing",
    )
    p.add_argument(
        "--refresh-merit-state",
        action="store_true",
        help=(
            "With --live-tier3-status, persist fail-closed merit evaluation "
            "to live_promotion_state.json"
        ),
    )
    p.add_argument(
        "--alpaca-rpm",
        default=None,
        help="Optional Alpaca Paper RPM cap (200|1000|ALPACA_PAPER_200|ALPACA_PAPER_1000)",
    )
    p.add_argument(
        "--account",
        default=None,
        help=(
            "Optional Alpaca paper lane account target for --confirm-tv-alert "
            f"({', '.join(sorted(ALPACA_LANE_PROFILES))})"
        ),
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--observe", action="store_true")
    mode.add_argument("--confirm-paper", action="store_true")
    mode.add_argument("--confirm-tv-alert", metavar="ALERT_ID")
    mode.add_argument(
        "--confirm-tv-alert-live",
        metavar="ALERT_ID",
        help=(
            f"Tier-2 operator-confirmed TradingView alert handoff to {engine.LIVE_TIERED_VENUE_ID}"
        ),
    )
    mode.add_argument("--ibkr-health", action="store_true")
    mode.add_argument(
        "--supervise-live",
        action="store_true",
        help=(
            f"Supervise the one live lane ({engine.LIVE_TIERED_VENUE_ID}); --manifest-dir is "
            "the paper directory it reads, its own files go to <data root>/live/manifests"
        ),
    )
    mode.add_argument(
        "--live-self-check",
        action="store_true",
        help="Read the live account and print what a start would do; places nothing",
    )
    mode.add_argument(
        "--live-tier3-status",
        action="store_true",
        help="Audit Tier-3 (Stage 5) Key A per-leg merit and Key B opt-in status; places nothing",
    )
    mode.add_argument(
        "--resolve-parked-fills",
        metavar="LANE",
        help=(
            "Item 665 Bug 9: broker-backed, observe-locked, bounded adjudication of one paper "
            "LANE's unresolved paper_parked_fills (requires --audit-ref; owned fills are "
            "recorded through record_broker_fill, unowned fills get exact disposition labels, "
            "order/parent 404s stay parked); with --backfill-order-ids it first parks the "
            "broker fills of those orders a past reconcile skipped (optionally inside "
            "--backfill-window-start/--backfill-window-end), never moving the activity cursor; "
            "--dry-run writes nothing; --deadline-secs is bounded to (0, 120]; places nothing"
        ),
    )
    mode.add_argument(
        "--backfill-since-anchor",
        metavar="LANE",
        help=(
            "Item 1027: re-read a paper LANE's broker FILL activity since --anchor-utc through "
            "the fixed classifier, writing a receipt and execution-id reconciliation; defaults to "
            "dry-run unless --apply is passed; never moves paper_activity_cursor; places nothing"
        ),
    )
    p.add_argument("--anchor-utc", default=None)
    p.add_argument(
        "--apply", action="store_true", help="With --backfill-since-anchor, apply writes"
    )
    p.add_argument("--receipt-path", type=Path, default=None)
    p.add_argument("--audit-ref", default=None)
    p.add_argument("--activity-id", action="append", default=None)
    p.add_argument("--max-rows", type=int, default=_DEFAULT_ADJUDICATE_MAX_ROWS)
    p.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip this many least-recently-attempted unresolved parked rows (>= 0)",
    )
    p.add_argument("--max-lookups", type=int, default=_DEFAULT_ADJUDICATE_MAX_LOOKUPS)
    p.add_argument("--deadline-secs", type=float, default=_DEFAULT_ADJUDICATE_DEADLINE_SECS)
    p.add_argument("--backfill-window-start", default=None)
    p.add_argument("--backfill-window-end", default=None)
    p.add_argument(
        "--backfill-order-ids",
        default=None,
        help="Comma-separated broker order ids, or @PATH to a file with one id per line",
    )
    args = p.parse_args()
    if args.resolve_parked_fills is not None:
        print(json.dumps(_run_resolve_parked_fills_cli(args), sort_keys=True, default=str))
        return
    if args.backfill_since_anchor is not None:
        print(json.dumps(_run_backfill_since_anchor_cli(args), sort_keys=True, default=str))
        return
    if (
        args.supervise_live
        or args.live_self_check
        or args.confirm_tv_alert_live
        or args.live_tier3_status
    ):
        # Before anything else: the paper options below change the process environment.
        if args.account is not None or args.alpaca_rpm is not None:
            raise PermissionError(
                "Refused --account / --alpaca-rpm with a live mode: they select paper lanes "
                "and paper rate profiles; the live lane has one account and one venue"
            )
        shared_dir: Path = args.manifest_dir
        live_dir = live_manifest_dir_for(shared_dir)
        if args.live_tier3_status:
            report = run_live_tier3_status(
                live_dir,
                shared_dir=shared_dir,
                init_state=args.init_merit_state,
                refresh_state=args.refresh_merit_state,
            )
            print(json.dumps(report, indent=2))
            return
        if args.confirm_tv_alert_live:
            from tier0_sota.live.execution import submit_confirmed_tv_preset_live

            receipt = submit_confirmed_tv_preset_live(
                shared_dir,
                alert_id=args.confirm_tv_alert_live,
                live_manifest_dir=live_dir,
                qty=args.tv_qty,
                dry_run=args.dry_run,
            )
            print(json.dumps(receipt, indent=2))
            return
        if args.live_self_check:
            report = run_live_self_check(live_dir, shared_dir=shared_dir)
            print(json.dumps(report, indent=2))
            raise SystemExit(1 if report["start_blockers"] else 0)
        from tier0_sota.live.execution import run_execution

        verify_live_environment()
        run_execution(live_dir, venue_profile=engine.LIVE_TIERED_VENUE_ID, shared_dir=shared_dir)
        # No stop was asked for, so a return means every market-data stream ended on its own:
        # that is a failure of the supervisor, and the unit must restart it.
        raise SystemExit("Live supervision ended: every market data stream stopped")
    target_account: str | None = None
    if args.account is not None:
        if not args.confirm_tv_alert:
            raise ValueError("--account is only supported with --confirm-tv-alert")
        target_account = str(args.account).strip().upper()
        if target_account not in ALPACA_LANE_PROFILES:
            allowed = ", ".join(sorted(ALPACA_LANE_PROFILES))
            raise PermissionError(
                f"Refused non-paper or unknown Alpaca lane account {args.account!r}; "
                f"allowed paper lanes: {allowed}"
            )
    if args.alpaca_rpm is not None:
        _, resolved_rpm = resolve_alpaca_paper_venue_profile(
            env={"TIER0_ALPACA_RPM": str(args.alpaca_rpm)}
        )
        os.environ["TIER0_ALPACA_RPM"] = str(resolved_rpm)
    if args.confirm_paper:
        from tier0_sota.live.execution import run_execution

        run_execution(args.manifest_dir)
        return
    if args.confirm_tv_alert:
        from tier0_sota.live.execution import submit_confirmed_tv_preset_paper

        receipt = submit_confirmed_tv_preset_paper(
            args.manifest_dir,
            alert_id=args.confirm_tv_alert,
            qty=args.tv_qty,
            dry_run=args.dry_run,
            target_account=target_account,
        )
        print(json.dumps(receipt, indent=2))
        return
    if args.ibkr_health:
        adapter = IbkrPaperAdapter(args.manifest_dir)
        reachable = ibkr_health(adapter)
        status = _read_json_dict(adapter.status_path)
        du_verified = status.get("ready") is True
        print(
            json.dumps(
                {
                    "paper_port": 4002,
                    "tcp_reachable": reachable,
                    "du_login_verified": du_verified,
                    "ready": du_verified,
                    "account_id": status.get("account_id"),
                    "equity": status.get("equity"),
                    "probe_error": status.get("probe_error"),
                }
            )
        )
        raise SystemExit(0 if reachable else 1)
    print(
        json.dumps(
            run_cycle(
                args.manifest_dir,
                top_k=args.top_k,
                pins=_resolve_pin_symbols(args.pin_symbols),
            )
        )
    )


if __name__ == "__main__":
    main()
