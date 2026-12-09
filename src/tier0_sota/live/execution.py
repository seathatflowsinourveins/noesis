"""Alpaca paper order management driven by the native SIP and BOATS trade streams."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import errno
import functools
import hashlib
import json
import logging
import math
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable, Mapping, MutableMapping, Sequence
from collections.abc import Set as AbstractSet
from concurrent import futures as concurrent_futures
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal, InvalidOperation
from logging.handlers import RotatingFileHandler
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback without POSIX fcntl
    _fcntl = None  # type: ignore[assignment]

import duckdb
import polars as pl
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from alpaca.data.live import StockDataStream
from alpaca.data.live.websocket import websockets as _alpaca_websockets
from alpaca.data.requests import StockLatestQuoteRequest, StockLatestTradeRequest
from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
from alpaca.trading.requests import (
    GetOrderByIdRequest,
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
    StopOrderRequest,
)
from pydantic import TypeAdapter, ValidationError

from tier0_sota import conviction, discovery, engine, risk
from tier0_sota.catalysts import PrePlannedCatalystFactorV1, assert_catalyst_pit_safe
from tier0_sota.live import merit as live_merit
from tier0_sota.live import runner, terminal_feed_store
from tier0_sota.live.compounding_feedback import (
    evaluate_symbol_feedback_gate,
    load_compounding_feedback_policy,
    read_json_retry,
    resolve_be_activation_r_multiple,
    resolve_session_be_plus_fee_bps,
)
from tier0_sota.live.paper_farm import (
    _ENTRY_REJECT_CAUSE_PREFIX,
    _PAPER_FARM_RUNNER_ID,
    ALPACA_LANE_PROFILES,
    CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX,
    IBKR_PAPER_ACCOUNT,
    INVERSE_HEDGE_SYMBOLS,
    LIVE_ENTRY_REPEG_SECS,
    MICRO_LIVE_MAX_QTY,
    MICRO_LIVE_ORIGIN_PREFIX,
    RTH_ENTRY_COLLAR_PCT,
    SESSIONS_24X5,
    SINGLE_STOCK_INVERSE_ETF_MAP,
    AlpacaPaperLane,
    EntryAuthority,
    ExtendedHoursStopSupervision,
    PaperFarmCoordinator,
    PaperLaneEntryPlan,
    RouteHold,
    _atomic_write_json,
    _duckdb_filename,
    _ensure_entry_decisions_table,
    _entry_refusal_http,
    _feedback_notional,
    _lane_exit_reserve_intact,
    _paper_scanner_rows,
    build_live_venue_coordinator,
    build_symbol_24x5_session_presets,
    compute_dynamic_lossless_profit_stop,
    compute_fast_reverse_trigger,
    compute_symbol_min_trailing_pct,
    default_live_manifest_dir,
    evaluate_mtf_decisive_entry,
    has_causal_structural_trigger,
    is_causal_neutral_admission,
    is_confidence_scaled_live_origin,
    is_live_auto_leverage_high_confidence_enabled,
    is_live_dynamic_confidence_sizing_enabled,
    is_live_micro_1share_enabled,
    is_micro_live_origin,
    is_prewall_paper_only_signal,
    load_adverse_selection_tca_map,
    load_armed_supervised_stops_duckdb,
    open_bounded_duckdb,
    persist_supervised_stop_duckdb,
    resolve_dynamic_confidence_sizing,
    resolve_effective_rpm_governor,
    resolve_lane_entry_plan,
    resolve_live_confidence_bounds,
    resolve_mtf_sync_context,
    select_short_or_inverse_fallback,
    select_situation_lane,
)
from tier0_sota.live.runner import refresh_accounts, verify_paper_environment
from tier0_sota.live.scanner import (
    INVERSE_ETF_ANNUAL_EXPENSE_RATES,
    MTF_SYNC_INTERVAL_NS,
    MTF_SYNC_INTERVALS,
    MTF_SYNC_SCHEMA,
    ExtremeMoverScanner,
    load_extreme_mover_calibration,
    lookup_alpaca_paper_borrow,
    resolve_alpaca_env_creds,
    resolve_session_market_feed,
)

LOG = logging.getLogger(__name__)
TERMINAL = {"filled", "expired", "canceled", "rejected"}
MIN_LIQUID_ENTRY_PRICE = Decimal("10.00")
MAX_RTH_QUOTED_SPREAD_BPS = Decimal("12")
MAX_EXT_QUOTED_SPREAD_BPS = Decimal("35")
_INVERSE_HEDGE_SYMBOLS = INVERSE_HEDGE_SYMBOLS | frozenset(
    spec.short_proxy
    for spec in conviction.VERIFIED_LEVERAGED_PROXY_MAP.values()
    if spec.short_proxy
)
_SEMI_SECTOR_SYMBOLS = frozenset(
    {
        "NVDA",
        "SOXL",
        "AMD",
        "SMCI",
        "AVGO",
        "MU",
        "MRVL",
        "ARM",
        "ASML",
        "TSM",
        "INTC",
        "QCOM",
        "SOXX",
        "SMH",
        "NVDL",
    }
)
_ADOPTED_EXTERNAL_ORIGIN = "ADOPTED_EXTERNAL_POSITION"
# Ledger authority of a position the owner opened and the harness adopted.
_OWNER_ADOPTED_AUTHORITY = "OWNER_ADOPTED"
_FRESH_FILL_SETTLE_SECS = 10.0
EXIT_REPEG_MIN_AGE_SECS = 15.0
STEADY_STATE_REPORT_INTERVAL_SECS = 3.0
DEFAULT_VALKEY_HOST = "127.0.0.1"
DEFAULT_VALKEY_PORT = 6379
DEFAULT_VALKEY_EXECUTION_CHANNEL = "tier0:live:execution"
_VALKEY_FORBIDDEN_PORTS = frozenset({4001, 7496, 8798, 8796})
ADVERSE_BELOW_ENTRY_MIN_TICKS = 3
# Owner 2026-12-08 20:08 EST (Item 736, spec early-entry-below-entry-autosell-spec-v1 §1):
# PAPER-only early-entry below-entry auto-sell. Off by default; hard-ignored on any LIVE lane.
PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENV = "TIER0_PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENABLED"
ADVERSE_CUT_MODE_EARLY_V1 = "EARLY_BELOW_ENTRY_V1"
ADVERSE_CUT_MODE_LEGACY = "LEGACY_NON_NOISE_TRAIL"
EARLY_BELOW_ENTRY_GRACE_SECS = Decimal("5.0")
EARLY_BELOW_ENTRY_MIN_TICKS = 2
EARLY_BELOW_ENTRY_SHARP_FAILURE_MULT = Decimal("2")
EARLY_BELOW_ENTRY_NBBO_MAX_AGE_SECS = 5.0
# (floor, cap, fallback when no spread is known) for the spread tolerance, per session class.
EARLY_BELOW_ENTRY_RTH_TOLERANCE = (Decimal("0.0005"), Decimal("0.0020"), Decimal("0.0010"))
EARLY_BELOW_ENTRY_EXT_TOLERANCE = (Decimal("0.0010"), Decimal("0.0035"), Decimal("0.0020"))
# ``Guard.spread_bps`` default: a guard still at it has no measured spread.
_GUARD_DEFAULT_SPREAD_BPS = Decimal("5")
LIVE_TCA_SYNC_INTERVAL_SECS = 30.0


def paper_early_below_entry_autosell_enabled(lane: Any) -> bool:
    """True only for a PAPER, paper-only, non-live lane with the env flag set to true.

    The lane is checked before the flag, so a LIVE lane or one with ``live_execution_enabled``
    never takes the early cut whatever the environment says. Missing attributes fail closed.
    """
    if lane is None:
        return False
    if getattr(lane, "environment", None) != "PAPER":
        return False
    if getattr(lane, "paper_only", False) is not True:
        return False
    if getattr(lane, "live_execution_enabled", True) is not False:
        return False
    raw = os.environ.get(PAPER_EARLY_BELOW_ENTRY_AUTOSELL_ENV, "")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _merge_scanner_candidate_rows(
    doc: Mapping[str, Any],
    *,
    default_session: str = "RTH",
) -> dict[str, dict[str, Any]]:
    """Merge ``entries`` with ``first_hint_unusual_volume_movers`` & ``early_stage_ignition_movers``."""  # noqa: E501
    rows: dict[str, dict[str, Any]] = {}
    for raw in doc.get("entries") or ():
        if not isinstance(raw, Mapping):
            continue
        sym = str(raw.get("symbol") or "").strip().upper()
        if sym and sym not in rows:
            rows[sym] = dict(raw) | {"symbol": sym}
    fallback_gen = doc.get("generated_at_utc")
    for pool_key, src_tag in (
        ("first_hint_unusual_volume_movers", "first_hint"),
        ("early_stage_ignition_movers", "early_stage_ignition"),
    ):
        for raw in doc.get(pool_key) or ():
            if not isinstance(raw, Mapping):
                continue
            sym = str(raw.get("symbol") or "").strip().upper()
            if not sym or sym in rows:
                continue
            item = dict(raw)
            item["symbol"] = sym
            raw_side = str(item.get("side") or "").strip().upper()
            if raw_side not in {"BUY", "SELL"}:
                raw_chg = item.get("daily_change_pct")
                if raw_chg is None:
                    raw_chg = item.get("session_move_pct")
                try:
                    chg_f = float(raw_chg) if raw_chg is not None else 0.0
                except (TypeError, ValueError):
                    chg_f = 0.0
                item["side"] = "SELL" if chg_f < 0.0 else "BUY"
            else:
                item["side"] = raw_side
            if not item.get("session"):
                item["session"] = default_session
            if not item.get("bar_close_utc") and fallback_gen is not None:
                item["bar_close_utc"] = fallback_gen
            item["extreme_mover_eligible"] = True
            item["_early_pool_source"] = src_tag
            raw_natr = item.get("natr_pct")
            natr_ok = False
            if raw_natr not in (None, "") and not isinstance(raw_natr, bool):
                try:
                    natr_f = float(raw_natr)
                    natr_ok = math.isfinite(natr_f) and natr_f > 0.0
                except (TypeError, ValueError):
                    natr_ok = False
            if not natr_ok:
                item["natr_pct"] = 0.015
            rows[sym] = item
    return rows


def _report_tier1_ratelimit(evidence_dir: Path, now: datetime) -> dict[str, Any] | None:
    """Unattributed Tier-1 headers are display-only; never write them into a lane."""
    filename = "live_account_tier1_telemetry_manifest.json"
    doc = _read_json_mapping(evidence_dir / filename)
    if not doc:
        return None
    try:
        stamp = datetime.fromisoformat(doc["generated_at_utc"])
    except (KeyError, TypeError, ValueError):
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    if not -60 <= (now - stamp).total_seconds() <= 120:
        return None
    rb = doc.get("rate_budget")
    budget = rb if isinstance(rb, Mapping) else {}
    limit = budget.get("broker_ratelimit_limit", doc.get("broker_ratelimit_limit"))
    remaining = budget.get("broker_ratelimit_remaining", doc.get("broker_ratelimit_remaining"))
    return {
        "source": filename,
        "generated_at_utc": stamp.isoformat(),
        "limit": limit if type(limit) is int and limit > 0 else None,
        "remaining": remaining if type(remaining) is int and remaining >= 0 else None,
    }


def _normalize_guard_entry_authority(
    raw: Any,
    *,
    default: EntryAuthority = "AUTONOMOUS",
) -> EntryAuthority:
    """Map persisted authority tokens (incl. legacy OWNER_ADOPTED) to canonical EntryAuthority."""
    val = str(raw or "").strip().upper()
    if val in {"OWNER_LINEAGE", _OWNER_ADOPTED_AUTHORITY}:
        return "OWNER_LINEAGE"
    if val == "OPERATOR_CONFIRMED":
        return "OPERATOR_CONFIRMED"
    if val == "AUTONOMOUS":
        return "AUTONOMOUS"
    return default


def _format_micro_live_origin(origin: str) -> str:
    """Tag an entry/reverse/re-entry origin with the 1-share micro-live prefix."""
    raw = str(origin or "").strip().upper() or "AUTO_ENTRY"
    if raw.startswith(MICRO_LIVE_ORIGIN_PREFIX):
        return raw
    return f"{MICRO_LIVE_ORIGIN_PREFIX}{raw}"


def _format_confidence_scaled_live_origin(origin: str) -> str:
    """Tag an entry/reverse/re-entry origin with the confidence-scaled live prefix."""
    raw = str(origin or "").strip().upper() or "AUTO_ENTRY"
    if raw.startswith(CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX):
        return raw
    if raw.startswith(MICRO_LIVE_ORIGIN_PREFIX):
        raw = raw[len(MICRO_LIVE_ORIGIN_PREFIX) :] or "AUTO_ENTRY"
    return f"{CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX}{raw}"


def _format_live_reverse_origin(
    origin: str,
    *,
    is_micro_live_rev: bool,
    is_conf_scaled_live_rev: bool,
    source_origin: str = "",
) -> str:
    """Preserve live confidence, micro-live, or owner/operator lineage prefixes on reverse."""
    raw = str(origin or "").strip().upper() or "AUTO_ENTRY"
    if is_conf_scaled_live_rev:
        return _format_confidence_scaled_live_origin(raw)
    if is_micro_live_rev:
        return _format_micro_live_origin(raw)
    src = str(source_origin or "").strip().upper()
    for prefix in ("OWNER_LINEAGE_", "OPERATOR_"):
        if src.startswith(prefix) and not raw.startswith(prefix):
            return f"{prefix}{raw}"
    return raw


def _open_live_notional_usd(guards: Mapping[str, Any]) -> Decimal:
    """Return total open LIVE guard notional in exact Decimal USD."""
    total = Decimal("0")
    for g in guards.values():
        if g.lane.environment != "LIVE":
            continue
        qty_i = g._closed_qty() or 0
        if qty_i <= 0:
            continue
        ref_px = g._reference_entry_price() or g.initial
        total += abs(Decimal(qty_i)) * ref_px
    return total


def encode_resp_publish(channel: str, payload: str) -> bytes:
    """Encode a Redis/Valkey RESP2 PUBLISH command using stdlib bytes only."""
    parts = (b"PUBLISH", channel.encode("utf-8"), payload.encode("utf-8"))
    chunks = [f"*{len(parts)}\r\n".encode("ascii")]
    for part in parts:
        chunks.append(f"${len(part)}\r\n".encode("ascii"))
        chunks.append(part + b"\r\n")
    return b"".join(chunks)


async def _publish_resp_once(
    payload_json: str,
    *,
    host: str = DEFAULT_VALKEY_HOST,
    port: int = DEFAULT_VALKEY_PORT,
    channel: str = DEFAULT_VALKEY_EXECUTION_CHANNEL,
    timeout_s: float = 0.25,
) -> bool:
    """Best-effort single RESP2 PUBLISH to local Valkey over asyncio TCP streams."""
    if port in _VALKEY_FORBIDDEN_PORTS:
        return False
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout_s
        )
        writer.write(encode_resp_publish(channel, payload_json))
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)
        reply = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        return reply.startswith(b":")
    except (OSError, TimeoutError):
        return False
    finally:
        if writer is not None:
            writer.close()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.05)


def publish_valkey_once(
    payload: Mapping[str, Any] | str,
    *,
    host: str = DEFAULT_VALKEY_HOST,
    port: int = DEFAULT_VALKEY_PORT,
    channel: str = DEFAULT_VALKEY_EXECUTION_CHANNEL,
    timeout_s: float = 0.25,
) -> bool:
    """Synchronously publish one JSON payload to Valkey (best-effort, never raises)."""
    body = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    try:
        return asyncio.run(
            _publish_resp_once(body, host=host, port=port, channel=channel, timeout_s=timeout_s)
        )
    except (OSError, RuntimeError, TimeoutError):
        return False


def build_valkey_execution_payload(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Attach OpenBB /ws/live_positions `rows` (keyed by `POS:<acct>:<sym>`) to execution state."""
    rows: list[dict[str, Any]] = []
    status = snapshot.get("status")
    event_type = snapshot.get("event_type")
    generated_at_utc = snapshot.get("generated_at_utc")
    active_session = snapshot.get("active_session")
    snap_paper_only = bool(snapshot.get("paper_only", True))
    snap_live_enabled = bool(snapshot.get("live_execution_enabled", False))
    active_positions = snapshot.get("active_positions")
    if isinstance(active_positions, list):
        for pos in active_positions:
            if not isinstance(pos, Mapping):
                continue
            acct = str(pos.get("account") or "UNKNOWN").strip().upper()
            sym = str(pos.get("symbol") or "").strip().upper()
            if not sym:
                continue
            rows.append(
                {
                    **dict(pos),
                    "row_id": f"POS:{acct}:{sym}",
                    "row_kind": "ACTIVE_POSITION",
                    "status": status,
                    "event_type": event_type,
                    "generated_at_utc": generated_at_utc,
                    "active_session": active_session,
                    "paper_only": snap_paper_only,
                    "live_execution_enabled": snap_live_enabled,
                }
            )
    if not rows:
        rpm_doc = snapshot.get("rate_budget_live_rpm")
        per_acct = rpm_doc.get("per_account") if isinstance(rpm_doc, Mapping) else None
        if isinstance(per_acct, Mapping):
            for acct_raw, acct_meta in sorted(per_acct.items()):
                acct = str(acct_raw).strip().upper()
                if not acct:
                    continue
                meta_map = dict(acct_meta) if isinstance(acct_meta, Mapping) else {}
                rows.append(
                    {
                        "row_id": f"ACCT:{acct}",
                        "row_kind": "ACCOUNT_STATUS",
                        "account": acct,
                        "lane_id": meta_map.get("lane_id"),
                        "venue_profile": meta_map.get("venue_profile"),
                        "used_rpm_60s": meta_map.get("used_rpm_60s", 0),
                        "max_rpm": meta_map.get("max_rpm", 0),
                        "status": status,
                        "event_type": event_type,
                        "generated_at_utc": generated_at_utc,
                        "active_session": active_session,
                        "paper_only": snap_paper_only,
                        "live_execution_enabled": snap_live_enabled,
                    }
                )
    return {**dict(snapshot), "rows": rows}


class ValkeyExecutionPublisher:
    """Non-blocking best-effort Valkey Pub/Sub publisher for execution state deltas."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_VALKEY_HOST,
        port: int = DEFAULT_VALKEY_PORT,
        channel: str = DEFAULT_VALKEY_EXECUTION_CHANNEL,
        enabled: bool = True,
        timeout_s: float = 0.25,
        retry_backoff_secs: float = 2.0,
        max_queue_size: int = 64,
    ) -> None:
        if port in _VALKEY_FORBIDDEN_PORTS:
            raise PermissionError(f"Refused forbidden live broker port {port} for Valkey publish")
        self.host = host
        self.port = int(port)
        self.channel = channel
        self.enabled = bool(enabled)
        self.timeout_s = max(0.05, float(timeout_s))
        self.retry_backoff_secs = max(0.0, float(retry_backoff_secs))
        self._queue: queue.Queue[str | None] = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._closed = False
        self._backoff_until = 0.0
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.published_count = 0
        self.failed_count = 0
        self.dropped_count = 0
        if self.enabled:
            self._thread = threading.Thread(
                target=self._run_worker,
                name="tier0-valkey-exec-pub",
                daemon=True,
            )
            self._thread.start()

    @classmethod
    def from_env(cls) -> ValkeyExecutionPublisher:
        raw_enabled = os.environ.get("TIER0_VALKEY_ENABLED", "").strip().lower()
        if raw_enabled in {"0", "false", "no", "off"}:
            enabled = False
        elif raw_enabled in {"1", "true", "yes", "on"}:
            enabled = True
        else:
            # Avoid publishing synthetic pytest fixtures onto the live host Valkey channel.
            enabled = "PYTEST_CURRENT_TEST" not in os.environ
        host = os.environ.get("TIER0_VALKEY_HOST", "").strip() or DEFAULT_VALKEY_HOST
        raw_port = os.environ.get("TIER0_VALKEY_PORT", "").strip()
        try:
            port = int(raw_port) if raw_port else DEFAULT_VALKEY_PORT
        except ValueError:
            port = DEFAULT_VALKEY_PORT
        channel = (
            os.environ.get("TIER0_VALKEY_CHANNEL", "").strip() or DEFAULT_VALKEY_EXECUTION_CHANNEL
        )
        return cls(host=host, port=port, channel=channel, enabled=enabled)

    def publish(self, payload: Mapping[str, Any] | str) -> bool:
        """Enqueue a JSON payload for non-blocking background Valkey publish."""
        if not self.enabled or self._closed:
            return False
        if isinstance(payload, str):
            body = payload
        else:
            normalized = (
                build_valkey_execution_payload(payload)
                if "rows" not in payload
                and ("active_positions" in payload or "rate_budget_live_rpm" in payload)
                else payload
            )
            body = json.dumps(normalized, separators=(",", ":"))
        try:
            self._queue.put_nowait(body)
            return True
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.task_done()
                self.dropped_count += 1
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(body)
                return True
            except queue.Full:
                self.dropped_count += 1
                return False

    def _run_worker(self) -> None:
        loop = asyncio.new_event_loop()
        try:
            while True:
                item = self._queue.get()
                try:
                    if item is None:
                        return
                    now_mono = time.monotonic()
                    if now_mono < self._backoff_until:
                        self.dropped_count += 1
                        continue
                    ok = loop.run_until_complete(
                        _publish_resp_once(
                            item,
                            host=self.host,
                            port=self.port,
                            channel=self.channel,
                            timeout_s=self.timeout_s,
                        )
                    )
                    if ok:
                        self.published_count += 1
                        self._backoff_until = 0.0
                    else:
                        self.failed_count += 1
                        self._backoff_until = time.monotonic() + self.retry_backoff_secs
                finally:
                    self._queue.task_done()
        finally:
            loop.close()

    def flush(self, timeout_s: float = 1.0) -> None:
        """Wait boundedly for queued publish items to drain (used in tests/shutdown)."""
        if not self.enabled or self._thread is None:
            return
        deadline = time.monotonic() + max(0.0, timeout_s)
        while self._queue.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.01)

    def close(self, timeout_s: float = 1.0) -> None:
        """Signal the background worker to exit cleanly."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        if not self.enabled or self._thread is None:
            return
        while True:
            try:
                self._queue.put_nowait(None)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self._queue.task_done()
                except queue.Empty:
                    break
        self._thread.join(timeout=max(0.05, timeout_s))


def compute_execution_transition_signature(
    *,
    status: str,
    entry_fault: bool,
    guards: Mapping[str, Any],
    pending_reverses: Mapping[str, Any],
    reentry_cooldowns: Mapping[str, Any],
    lanes: Mapping[str, Any],
) -> tuple[Any, ...]:
    """Deterministic fingerprint of execution transitions that bypass steady-state throttling."""
    guard_sig = tuple(
        (
            sym,
            g.lane.account,
            g.side,
            int(g.lock_tier),
            str(g.stop),
            bool(g.triggered),
            bool(g.reverse_flatten),
            bool(g.fast_sell_armed),
            bool(g.peak_reverse_armed),
            int(g.exit_repeg_count),
            g.reverse_candidate is not None,
            g.reentry_eligible_after_utc,
            str(getattr(g.parent, "filled_qty", "") or ""),
            str(getattr(g.child, "id", "") or ""),
            str(getattr(g.child, "stop_price", "") or ""),
        )
        for sym, g in sorted(guards.items())
    )
    lane_sig = tuple(
        (
            acct,
            int(ln.counters.get("entries", 0)),
            int(ln.counters.get("fills", 0)),
            int(ln.counters.get("stop_replaces", 0)),
            int(ln.counters.get("fast_sells", 0)),
            int(ln.counters.get("gain_protect_exits", 0)),
            int(ln.counters.get("reverses", 0)),
            int(ln.counters.get("reentries", 0)),
            int(ln.counters.get("exit_repegs", 0)),
            int(ln.counters.get("auto_reverses_dispatched", 0)),
            int(ln.counters.get("rapid_reentries_admitted", 0)),
            int(ln.counters.get("fast_sell_reentries", 0)),
            int(ln.counters.get("reentry_cooldown_blocks", 0)),
        )
        for acct, ln in sorted(lanes.items())
    )
    return (
        status,
        bool(entry_fault),
        guard_sig,
        tuple(sorted(pending_reverses)),
        tuple(sorted(reentry_cooldowns)),
        lane_sig,
    )


def should_flush_execution_report(
    *,
    transition_sig: tuple[Any, ...],
    previous_transition_sig: tuple[Any, ...] | None,
    elapsed_secs: float,
    steady_state_interval_secs: float = STEADY_STATE_REPORT_INTERVAL_SECS,
    force: bool = False,
) -> tuple[bool, str]:
    """Return (should_flush, event_type) with immediate transition flushes and <=3s steady state."""
    if force or previous_transition_sig is None or transition_sig != previous_transition_sig:
        return True, "STATE_TRANSITION"
    if elapsed_secs >= steady_state_interval_secs:
        return True, "HEARTBEAT"
    return False, "THROTTLED"


MAX_SUPERVISED_EXIT_ATTEMPTS = 12
PENDING_REVERSE_TTL_SECS = 300.0
RAPID_REENTRY_COOLDOWN_SECS = 60.0
# Stop coverage (R1): the supervisor loop reconciles resting stops against broker positions on
# this cadence, independent of trade prints and of the scanner file. A refused attach backs off.
STOP_COVERAGE_RECONCILE_SECS = 2.0
# Scanner reconcile (the refresh pass that builds entry candidates). A pass that raises builds
# nothing and is retried: on the next loop tick when it failed before claiming its scan
# generation, on the next generation when it failed after. Its health turns FAILING once this
# many generations in a row have failed, or once this long has passed since the first failure
# with no pass completing (a missing scan file or a locked ledger never reaches a generation).
# One lost race with a writer on the manifest mount is neither.
RECONCILE_FAILING_AFTER_GENERATIONS = 2
RECONCILE_FAILING_AFTER_SECS = 120.0
RECONCILE_ERROR_TEXT_MAX_CHARS = 240
# The loop writes the status at least this often, so a status file older than that means the
# supervisor is stopped or blocked, never that its reconcile is failing quietly.
STATUS_HEARTBEAT_SECS = 5.0
OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS = 60.0
STOP_ATTACH_BACKOFF_BASE_SECS = 2.0
STOP_ATTACH_BACKOFF_MAX_SECS = 60.0
# Off-hours, a native stop the broker refuses as at-or-through its validation price (HTTP 422)
# leaves the position tick-supervised until the retry. That retry becomes due at
# ``Guard.next_stop_attach_mono`` and is sent by the stop-coverage reconcile, which audits
# coverage first and attaches after: for one cadence the retry is due and not yet sent. The
# coverage audit excuses the missing stop for this long past the due time, so that window does
# not hold entries for one cycle on every retry. A retry later than that is overdue and holds.
CROSSED_STOP_RETRY_GRACE_SECS = 2.0 * STOP_COVERAGE_RECONCILE_SECS
REBUILD_RETRY_HOLD_SECS = 60.0
# Exit ladder (R4): the collar widens one rung per EXIT_LADDER_ATTEMPTS_PER_RUNG spent exit
# orders and per rejected or refused exit, up to EXIT_LADDER_MAX_COLLAR_MULT times the session
# collar. After MAX_SUPERVISED_EXIT_ATTEMPTS orders or EXIT_LADDER_MAX_REFUSALS refusals the
# final attempts use the most aggressive session-eligible order; exhaustion raises a guard fault.
EXIT_LADDER_ATTEMPTS_PER_RUNG = 4
EXIT_LADDER_MAX_COLLAR_MULT = 3
EXIT_LADDER_MAX_REFUSALS = 3
CLOSE_RUNG_MAX_ATTEMPTS = 3
EXIT_REFUSAL_BACKOFF_MAX_SECS = 60.0
PROTECTION_FAULT_ALERT_COUNT = 3
# Data plane (R2). A guard acts on any print that is not older than the last exchange timestamp
# it saw; only entries keep the wall-clock freshness gate. A guard without a confirmed price for
# GUARD_PRICE_REST_FALLBACK_SECS is driven from a REST latest-trade poll (every
# GUARD_REST_POLL_SECS); above GUARD_DATA_STALE_SECS the status says DATA_STALE.
ENTRY_PRINT_MAX_AGE_SECS = 5.0
GUARD_PRICE_REST_FALLBACK_SECS = 2.0
GUARD_REST_POLL_SECS = 1.0
GUARD_DATA_STALE_SECS = 30.0
# Host clock against the broker clock: read at start and on this cadence. Above the limit
# entries are blocked and sessions are classified from broker time.
CLOCK_SKEW_CHECK_SECS = 30.0
CLOCK_SKEW_MAX_SECS = Decimal("1.0")
# A stream whose run() raises is restarted with a doubling pause. After this many failures in a
# row it is given up; supervision continues on the other streams and the REST fallback.
STREAM_RESTART_BACKOFF_BASE_SECS = 1.0
STREAM_RESTART_BACKOFF_MAX_SECS = 60.0
STREAM_RESTART_MAX_CONSECUTIVE = 8
STREAM_HEALTHY_RUN_SECS = 60.0
STREAM_END_GRACE_SECS = 1.0
# Market-data stream subscribe/unsubscribe sync health: failed stream-sync websocket sends
# are retried on the next loop tick while preserving unconfirmed deltas; after this many
# consecutive ticks with failed stream-sync sends the supervisor surfaces
# STREAM_SYNC_DEGRADED (not a general disconnected-stream alarm: when alpaca-py sets
# _running=False during reconnect, _subscribe/_unsubscribe update _handlers locally and
# _drive_run replays them on reconnect rather than raising a send error).
STREAM_SYNC_FAILING_AFTER_CONSECUTIVE = 5
STREAM_SYNC_RETRYABLE_EXCEPTIONS: tuple[type[Exception], ...] = (
    _alpaca_websockets.WebSocketException,
    OSError,
    AttributeError,
    RuntimeError,
)
# Rate (R14): at most one stop replace per guard in this many seconds (LIVE and fallback).
STOP_REPLACE_MIN_INTERVAL_SECS = 1.0
# Item 785 Wave 2A (PAPER-only PROSPECTIVE_PAPER_UNFITTED_PRIOR bounds; LIVE stays unchanged).
PAPER_WS_BAR_FRESHNESS_SECS = 15.0
PAPER_SCANNER_BAR_FRESHNESS_SECS = 90.0
LIVE_BAR_FRESHNESS_SECS = 60.0
PAPER_WS_ENTRY_PRINT_MAX_AGE_SECS = 15.0
TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS = 1.0
TRADING_STATUS_RESUME_COOLDOWN_SECS = 60.0
WS_BOUNDED_CHANNEL_MAX_SYMBOLS = 120
ASSET_CACHE_TTL_SECS = 900.0
ALLOWED_SHORT_BORROW_STATUSES: frozenset[str] = frozenset({"ETB", "EASY_TO_BORROW"})
PAPER_STOP_RATCHET_MIN_STEP_BPS = Decimal("15")
PAPER_BE_TRIGGER_MAX_PCT = Decimal("0.0045")
PAPER_FAST_SELL_GAIN_PROTECT_MAX_PCT = Decimal("0.0040")
PAPER_PRIORITY_FAST_FILL_COLLAR_PCT = Decimal("0.0010")
PAPER_PRIORITY_FAST_FILL_TTL_SECS = 4.0
PAPER_PRIORITY_FAST_FILL_REPEG_SECS = 1.5
PAPER_H130_MAX_SAME_SESSION_FIRES = 2
_QUALITY_TIER_SORT_RANK: dict[str, int] = {
    "TIER_1": 0,
    "TIER_1_MEGA_FLAGSHIP_LIQUID": 0,
    "TIER_2": 1,
    "TIER_2_MID_INSTITUTIONAL_LIQUID": 1,
    "TIER_3": 2,
    "TIER_3_SMALL_CAP_OR_WIDE_SPREAD": 2,
}


def _is_single_share_qty(qty: int | Decimal | None) -> bool:
    if qty is None or isinstance(qty, bool):
        return False
    try:
        return Decimal(str(qty)) == Decimal("1")
    except InvalidOperation:
        return False


DYNAMIC_RATCHET_MIN_REMAINING_RPM = 400


def _parse_bounded_secs(raw: Any, default: float, *, allow_zero: bool = False) -> float:
    """Parse finite positive (or non-negative) seconds config cleanly."""
    try:
        secs = float(raw)
    except (TypeError, ValueError):
        return default
    valid = math.isfinite(secs) and (secs >= 0.0 if allow_zero else secs > 0.0)
    return secs if valid else default


def _lane_remaining_total_rpm(lane: AlpacaPaperLane, now_s: float | None = None) -> int:
    """Remaining 60s request budget on ``lane`` across entries, modifies, and exits."""
    now = time.time() if now_s is None else now_s
    rb = lane.rate_budget
    cutoff = now - 60.0
    with lane._budget_lock:
        used = sum(1 for ts in rb._timestamps if ts > cutoff)
    return max(0, int(rb.max_rpm) - used)


def _lane_reentry_cooldown_secs(
    lane: AlpacaPaperLane | None,
    *,
    exit_in_profit: bool = False,
    qty: int | Decimal | None = None,
    fast_sell_exit: bool = False,
) -> float:
    """Asymmetric re-entry cooldown: fast-sell gain protect < winner < strict loser cut."""
    if lane is None:
        return RAPID_REENTRY_COOLDOWN_SECS
    if lane.environment == "LIVE":
        live_winner_ok = is_live_dynamic_confidence_sizing_enabled() or (
            is_live_micro_1share_enabled() and _is_single_share_qty(qty)
        )
        if exit_in_profit and live_winner_ok:
            win_secs = _parse_bounded_secs(
                lane.profile.get("winner_reentry_cooldown_secs", 15.0),
                15.0,
                allow_zero=True,
            )
            if fast_sell_exit:
                return _parse_bounded_secs(
                    lane.profile.get("fast_sell_reentry_cooldown_secs", 8.0),
                    win_secs,
                    allow_zero=True,
                )
            return win_secs
        return RAPID_REENTRY_COOLDOWN_SECS
    base_loss = _parse_bounded_secs(
        lane.profile.get("reentry_cooldown_secs", RAPID_REENTRY_COOLDOWN_SECS),
        RAPID_REENTRY_COOLDOWN_SECS,
        allow_zero=True,
    )
    if not exit_in_profit:
        return base_loss
    win_secs = _parse_bounded_secs(
        lane.profile.get("winner_reentry_cooldown_secs", base_loss),
        base_loss,
        allow_zero=True,
    )
    if fast_sell_exit:
        return _parse_bounded_secs(
            lane.profile.get("fast_sell_reentry_cooldown_secs", win_secs),
            win_secs,
            allow_zero=True,
        )
    return win_secs


def _lane_trailing_modify_cadence_secs(
    lane: AlpacaPaperLane | None,
    *,
    qty: int | Decimal | None = None,
    fast_sell_armed: bool = False,
    remaining_rpm: int | None = None,
    active_guards_count: int = 1,
) -> float:
    """LIVE order modifications use only the 200-regime floor and order-family slowdown."""
    if lane is None:
        return STOP_REPLACE_MIN_INTERVAL_SECS
    if lane.environment == "LIVE":
        return 2.0 if lane.order_remaining_low else 1.5
    n_guards = max(1, int(active_guards_count))
    obs_lim, obs_rem = lane._paper_pacing_headers
    if (obs_lim is not None and obs_lim <= 250) or (obs_rem is not None and obs_rem < 40):
        base_200 = 2.0 if obs_rem is not None and obs_rem < 40 else 1.5
        return max(base_200, 0.40 * n_guards)
    if remaining_rpm is not None and remaining_rpm < DYNAMIC_RATCHET_MIN_REMAINING_RPM:
        return max(STOP_REPLACE_MIN_INTERVAL_SECS, 0.40 * n_guards)
    base_cadence = _parse_bounded_secs(
        lane.profile.get("trailing_modify_cadence_secs", STOP_REPLACE_MIN_INTERVAL_SECS),
        STOP_REPLACE_MIN_INTERVAL_SECS,
    )
    if fast_sell_armed:
        base_cadence = _parse_bounded_secs(
            lane.profile.get("fast_gain_protect_cadence_secs", 0.35),
            base_cadence,
        )
    if n_guards > 1:
        return max(base_cadence, 0.40 * n_guards)
    return base_cadence


PASSIVE_ENTRY_REPEG_MIN_HEADROOM_RPM = 200
PASSIVE_ENTRY_COLLAR_MAX_PCT = Decimal("0.0010")
ADVERSE_WATCH_ENTRY_COLLAR_MAX_PCT = Decimal("0.0005")
PASSIVE_ENTRY_REPEG_MAX_ATTEMPTS = 3
PASSIVE_ENTRY_REPEG_CADENCE_SECS = 1.0


def unused_entry_modify_rpm_headroom(lane: AlpacaPaperLane, now_s: float | None = None) -> int:
    """Unused entry/modify RPM headroom outside the protected 10% exit reserve."""
    now = time.time() if now_s is None else now_s
    rb = lane.rate_budget
    entry_budget = max(0, int(rb.max_rpm) - int(rb.exit_reserve_rpm))
    cutoff = now - 60.0
    with lane._budget_lock:
        used = sum(1 for ts in rb._timestamps if ts > cutoff)
    return max(0, entry_budget - used)


def effective_passive_entry_repeg_min_headroom_rpm(lane: AlpacaPaperLane) -> int:
    """Scale passive-entry re-peg headroom floor cleanly for <=200 RPM Alpaca re-baseline.

    Preserves the 200 RPM headroom requirement at 1,000 RPM while scaling to 20% of usable
    entry budget (floor 10 RPM; 36 RPM at 200 RPM max / 20 RPM exit reserve) when ``max_rpm``
    is below 1,000 so passive-first entries and re-pegs are not silently disabled.
    """
    rb = lane.rate_budget
    max_rpm = int(rb.max_rpm)
    if max_rpm >= 1000:
        return PASSIVE_ENTRY_REPEG_MIN_HEADROOM_RPM
    entry_budget = max(0, max_rpm - int(rb.exit_reserve_rpm))
    return max(10, min(PASSIVE_ENTRY_REPEG_MIN_HEADROOM_RPM, entry_budget // 5))


def compute_passive_first_entry_limit(
    bid: Decimal,
    ask: Decimal,
    *,
    side: risk.Side,
    session: str,
    max_collar_pct: Decimal = PASSIVE_ENTRY_COLLAR_MAX_PCT,
) -> tuple[Decimal, Decimal, Decimal]:
    """Return ``(passive_initial_limit, hard_session_limit, passive_collar_pct)``."""
    prof = engine.get_session_protection_profile(session)
    session_collar = prof.limit_collar_pct if session != "RTH" else RTH_ENTRY_COLLAR_PCT
    ref_px = ask if side == "LONG" else bid
    hard_limit = engine.compute_collared_entry_limit_price(ref_px, side, session_collar)
    passive_collar = min(max_collar_pct, session_collar)
    mid = (bid + ask) / Decimal("2")
    raw_passive = engine.compute_collared_entry_limit_price(mid, side, passive_collar)
    passive_limit = min(hard_limit, raw_passive) if side == "LONG" else max(hard_limit, raw_passive)
    return passive_limit, hard_limit, passive_collar


@dataclass
class PendingEntryRepeg:
    """Bounded passive-first entry re-pegger; select cadence once at construction."""

    lane: AlpacaPaperLane
    symbol: str
    side: risk.Side
    client_order_id: str
    broker_order_id: str
    session: str
    initial_limit_price: Decimal
    current_limit_price: Decimal
    hard_limit_price: Decimal
    qty: int = 1
    repeg_count: int = 0
    max_repegs: int = PASSIVE_ENTRY_REPEG_MAX_ATTEMPTS
    cadence_secs: float = PASSIVE_ENTRY_REPEG_CADENCE_SECS
    last_repeg_mono: float = 0.0
    completed: bool = False
    passive_filled: bool = False
    entry_origin: str = ""
    symbol_quality_tier: str | None = None
    submitted_mono: float = 0.0
    ttl_secs: float | None = None
    is_priority_fast_fill: bool = False

    def __post_init__(self) -> None:
        if self.lane.environment == "LIVE":
            self.cadence_secs = LIVE_ENTRY_REPEG_SECS
        if self.submitted_mono <= 0.0 and self.ttl_secs is not None:
            self.submitted_mono = self.last_repeg_mono or time.monotonic()


def reconcile_pending_entry_repeg(
    repeg: PendingEntryRepeg,
    *,
    data: Any,
    feed: DataFeed,
    now_mono: float | None = None,
    now_s: float | None = None,
) -> str:
    """Advance one working passive entry order up to 3 bounded steps within hard collar."""
    if repeg.completed:
        return "COMPLETED"
    repeg.lane.assert_integrity()
    if repeg.lane.environment == "LIVE":
        if os.environ.get("LIVE_EXECUTION_ENABLED", "false").lower() != "false":
            raise PermissionError("Refused entry re-peg when LIVE_EXECUTION_ENABLED is not false")
        qty_i = int(repeg.qty)
        is_conf_scaled = (
            is_live_dynamic_confidence_sizing_enabled()
            and is_confidence_scaled_live_origin(repeg.entry_origin)
        )
        if not is_live_micro_1share_enabled() and not is_conf_scaled:
            repeg.completed = True
            return "LIVE_MICRO_DISABLED"
        if qty_i != MICRO_LIVE_MAX_QTY:
            if not is_conf_scaled:
                repeg.completed = True
                return "LIVE_QTY_CAP_REFUSED"
            qual = (
                str(repeg.symbol_quality_tier or "TIER_3_SMALL_CAP_OR_WIDE_SPREAD").strip().upper()
            )
            if qual == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD" or qty_i < MICRO_LIVE_MAX_QTY:
                repeg.completed = True
                return "LIVE_QTY_CAP_REFUSED"
            max_notional_bound, _, _ = resolve_live_confidence_bounds()
            if (
                Decimal(qty_i) * repeg.hard_limit_price
                > max_notional_bound * repeg.lane.start_equity
            ):
                repeg.completed = True
                return "LIVE_QTY_CAP_REFUSED"
    broker = repeg.lane.trading_client
    try:
        order = broker.get_order_by_id(repeg.broker_order_id)
    except APIError as exc:
        if exc.status_code in (404, 422):
            repeg.completed = True
            return "ORDER_MISSING"
        raise
    status = _enum_text(getattr(order, "status", ""))
    if status == "filled":
        repeg.completed = True
        if repeg.repeg_count == 0 or (
            repeg.current_limit_price < repeg.hard_limit_price
            if repeg.side == "LONG"
            else repeg.current_limit_price > repeg.hard_limit_price
        ):
            repeg.passive_filled = True
            repeg.lane.counters["passive_entry_fills"] = (
                repeg.lane.counters.get("passive_entry_fills", 0) + 1
            )
        return "FILLED"
    if status in TERMINAL:
        repeg.completed = True
        return "TERMINAL"
    if status in {"pending_new", "pending_replace", "pending_cancel"}:
        return "PENDING_REPLACE"
    now_m = time.monotonic() if now_mono is None else now_mono
    if (
        repeg.lane.environment != "LIVE"
        and repeg.ttl_secs is not None
        and repeg.submitted_mono > 0.0
        and (now_m - repeg.submitted_mono) >= repeg.ttl_secs
    ):
        filled_qty = runner._finite_decimal(getattr(order, "filled_qty", None)) or Decimal("0")
        try:
            repeg.lane.broker_cancel(repeg.broker_order_id)
        except APIError as exc:
            if exc.status_code not in (404, 422):
                raise
        repeg.completed = True
        return "TTL_CANCELED_PARTIAL" if filled_qty > Decimal("0") else "TTL_CANCELED_UNFILLED"
    if repeg.repeg_count >= repeg.max_repegs:
        repeg.completed = True
        return "MAX_REPEGS_REACHED"
    if now_m - repeg.last_repeg_mono < repeg.cadence_secs:
        return "CADENCE_WAIT"
    now_epoch = time.time() if now_s is None else now_s
    if unused_entry_modify_rpm_headroom(repeg.lane, now_s=now_epoch) < (
        effective_passive_entry_repeg_min_headroom_rpm(repeg.lane)
    ):
        return "LOW_HEADROOM"
    if not repeg.lane.rate_budget.try_consume(now_epoch, is_exit=False):
        return "RATE_LIMITED"
    next_step = repeg.repeg_count + 1
    target_limit = repeg.hard_limit_price
    if next_step < repeg.max_repegs:
        try:
            quotes = data.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=repeg.symbol, feed=feed)
            )
            quote = quotes.get(repeg.symbol) if isinstance(quotes, Mapping) else None
            bid = _parse_positive_decimal(getattr(quote, "bid_price", None))
            ask = _parse_positive_decimal(getattr(quote, "ask_price", None))
        except Exception:
            bid = ask = None
        frac = Decimal(next_step) / Decimal(repeg.max_repegs)
        anchor = (
            repeg.hard_limit_price
            if bid is None or ask is None or bid > ask
            else (
                min(repeg.hard_limit_price, ask)
                if repeg.side == "LONG"
                else max(repeg.hard_limit_price, bid)
            )
        )
        raw_step = repeg.initial_limit_price + (anchor - repeg.initial_limit_price) * frac
        target_limit = risk.quantize_rule_612(raw_step, side=repeg.side, is_stop=False)
    if repeg.side == "LONG":
        target_limit = min(repeg.hard_limit_price, max(repeg.current_limit_price, target_limit))
    else:
        target_limit = max(repeg.hard_limit_price, min(repeg.current_limit_price, target_limit))
    if target_limit == repeg.current_limit_price and next_step == repeg.max_repegs:
        target_limit = repeg.hard_limit_price
    if target_limit == repeg.current_limit_price:
        repeg.repeg_count = next_step
        repeg.last_repeg_mono = now_m
        if repeg.repeg_count >= repeg.max_repegs:
            repeg.completed = True
        return "NOOP_UNCHANGED"
    try:
        replaced = repeg.lane.broker_replace(
            repeg.broker_order_id, ReplaceOrderRequest(limit_price=float(target_limit))
        )
    except APIError as exc:
        if exc.status_code in (404, 422):
            repeg.completed = True
            return "REPLACE_RACE"
        raise
    repeg.broker_order_id = str(getattr(replaced, "id", "") or repeg.broker_order_id)
    repeg.client_order_id = str(getattr(replaced, "client_order_id", "") or repeg.client_order_id)
    repeg.repeg_count = next_step
    repeg.current_limit_price = target_limit
    repeg.last_repeg_mono = now_m
    repeg.lane.counters["entry_repegs"] = repeg.lane.counters.get("entry_repegs", 0) + 1
    repeg.lane.record_rpm_activity("entry_repegs", now_epoch)
    if repeg.repeg_count >= repeg.max_repegs:
        repeg.completed = True
    return "REPEGGED"


def should_emit_terminal_feed(
    now_mono: float,
    last_emit_mono: float,
    *,
    min_interval_secs: float = TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS,
    force: bool = False,
) -> bool:
    """Throttle terminal feed manifest writes to ``>= 1.0s`` to avoid fsync storms."""
    if force:
        return True
    if last_emit_mono <= 0.0:
        return True
    return (now_mono - last_emit_mono) >= max(0.0, float(min_interval_secs))


def _parse_iso_utc_safe(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def resolve_entry_bar_freshness(
    row: Mapping[str, Any],
    *,
    now_utc: datetime,
    is_live: bool,
    mtf_sync_buffer: Any | None = None,
    symbol: str | None = None,
) -> tuple[bool, str | None]:
    """Check bar freshness fail-closed: LIVE `< 60s` REST; PAPER WS `< 15s` or scanner `< 90s`."""
    if is_live:
        raw_bar = row.get("bar_close_utc")
        bar_dt = _parse_iso_utc_safe(raw_bar)
        if bar_dt is None:
            return False, None
        age = (now_utc - bar_dt).total_seconds()
        return (0.0 <= age < LIVE_BAR_FRESHNESS_SECS), str(raw_bar)
    # PAPER: prefer fresh live WS closed bar (< 15s), then scanner bar (< 90s).
    ws_raw = row.get("mtf_bar_close_utc")
    if ws_raw is None and mtf_sync_buffer is not None:
        eff_sym = str(symbol or row.get("symbol") or "").strip().upper()
        latest_fn = getattr(mtf_sync_buffer, "latest_closed_bar_close_utc", None)
        if eff_sym and callable(latest_fn):
            ws_raw = latest_fn(eff_sym, as_of_utc=now_utc)
    ws_dt = _parse_iso_utc_safe(ws_raw)
    if ws_dt is not None:
        ws_age = (now_utc - ws_dt).total_seconds()
        if -1.0 <= ws_age < PAPER_WS_BAR_FRESHNESS_SECS:
            return True, str(ws_raw)
    raw_bar = row.get("bar_close_utc")
    bar_dt = _parse_iso_utc_safe(raw_bar)
    if bar_dt is not None:
        bar_age = (now_utc - bar_dt).total_seconds()
        if 0.0 <= bar_age < PAPER_SCANNER_BAR_FRESHNESS_SECS:
            return True, str(raw_bar)
    return False, None


def is_entry_print_fresh(
    trade_ts: datetime,
    *,
    now_utc: datetime,
    is_live: bool,
    mtf_sync_buffer: Any | None = None,
    symbol: str | None = None,
) -> bool:
    """LIVE keeps strict 0..5s print freshness; PAPER tolerates WS-backed ticks <= 15s."""
    age = (now_utc - trade_ts).total_seconds()
    if is_live:
        return 0.0 <= age <= ENTRY_PRINT_MAX_AGE_SECS
    if -1.0 <= age <= ENTRY_PRINT_MAX_AGE_SECS:
        return True
    if ENTRY_PRINT_MAX_AGE_SECS < age <= PAPER_WS_ENTRY_PRINT_MAX_AGE_SECS and (
        mtf_sync_buffer is not None and symbol
    ):
        has_fresh_ws = getattr(mtf_sync_buffer, "has_fresh_ws_activity", None)
        if callable(has_fresh_ws) and has_fresh_ws(
            symbol, now_utc=now_utc, max_age_secs=PAPER_WS_ENTRY_PRINT_MAX_AGE_SECS
        ):
            return True
    return False


def evaluate_paper_rpm_admission(
    headroom_rpm: int,
    *,
    max_rpm: int = 200,
    potential_priority_score: float | None = None,
    is_climax_reverse: bool = False,
) -> tuple[bool, bool, str | None]:
    """RPM-tiered PAPER admission preserving 25 RPM ratchet buffer + 20 RPM exit reserve.

    Returns ``(admit_entry, allow_passive_repeg, hold_reason)``.
    """
    if int(max_rpm) < 100:
        return True, headroom_rpm > 0, None
    if headroom_rpm < 25:
        return False, False, "RPM_RATCHET_BUFFER_PRESERVED"
    if headroom_rpm < 60:
        if is_climax_reverse or (
            potential_priority_score is not None and float(potential_priority_score) >= 75.0
        ):
            return True, False, None
        return False, False, "RPM_PRIORITY_SCORE_BELOW_75"
    if potential_priority_score is not None and float(potential_priority_score) < 50.0:
        return False, True, "RPM_PRIORITY_SCORE_BELOW_50"
    return True, True, None


def _row_potential_priority_score(row: Mapping[str, Any]) -> float | None:
    raw = row.get("potential_priority_score")
    if raw is None or isinstance(raw, bool):
        sig = row.get("early_second_signal")
        raw = getattr(sig, "potential_priority_score", None) if sig is not None else None
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _paper_priority_sort_key(
    row: Mapping[str, Any], mtf_priority_rank: int
) -> tuple[int, float, int, float, float, str]:
    """Blueprint §5.2 deterministic PAPER priority queue tie-break ascending."""
    pps = _row_potential_priority_score(row)
    pps_val = round(pps, 4) if pps is not None else -1.0
    qt = str(row.get("symbol_quality_tier") or "").strip().upper()
    qt_rank = _QUALITY_TIER_SORT_RANK.get(qt, 3)
    raw_sp = row.get("spread_bps")
    try:
        sp_val = (
            float(raw_sp)
            if raw_sp is not None and not isinstance(raw_sp, bool) and math.isfinite(float(raw_sp))
            else 9999.0
        )
    except (TypeError, ValueError):
        sp_val = 9999.0
    rvol = float(_row_rvol(row) or 0.0)
    sym = str(row.get("symbol") or "").strip().upper()
    return (mtf_priority_rank, -pps_val, qt_rank, sp_val, -rvol, sym)


def select_bounded_ws_symbols(
    pinned_symbols: Iterable[str],
    candidate_rows: Mapping[str, Mapping[str, Any]] | None = None,
    extra_symbols: Iterable[str] = (),
    *,
    max_symbols: int = WS_BOUNDED_CHANNEL_MAX_SYMBOLS,
) -> set[str]:
    """Bound per-channel WS subscriptions to ``<= max_symbols``; pinned guards never evicted."""
    pinned = {
        str(s).strip().upper()
        for s in pinned_symbols
        if str(s or "").strip() and str(s).strip() != "*"
    }
    cap = max(1, int(max_symbols))
    if len(pinned) >= cap:
        return pinned
    rows_map = candidate_rows or {}
    pool: set[str] = set()
    for s in rows_map:
        su = str(s or "").strip().upper()
        if su and su != "*" and su not in pinned:
            pool.add(su)
    for s in extra_symbols:
        su = str(s or "").strip().upper()
        if su and su != "*" and su not in pinned:
            pool.add(su)
    ranked = sorted(
        pool,
        key=lambda s: _paper_priority_sort_key(rows_map.get(s, {"symbol": s}), 0),
    )
    remaining = cap - len(pinned)
    return pinned | set(ranked[:remaining])


def should_buffer_stream_bar(
    bar: Any,
    *,
    active_symbols: AbstractSet[str],
    split_wildcard_active: bool,
) -> bool:
    """Gate wildcard ``bars('*')`` buffering on PAPER to the bounded active keep set."""
    if not split_wildcard_active:
        return True
    raw_sym = (
        bar.get("symbol") or bar.get("S")
        if isinstance(bar, Mapping)
        else getattr(bar, "symbol", None)
    )
    sym = str(raw_sym or "").strip().upper()
    return bool(sym and sym in active_symbols)


def should_veto_h130_same_session_fire(
    same_session_fire_number: int,
    *,
    origin: str = "",
    is_climax_reverse: bool = False,
) -> bool:
    """Canonical H130 per-symbol same-session <= 2 entry cap (0-based prior fires)."""
    origin_u = str(origin or "").strip().upper()
    if is_climax_reverse or "AUTO_REVERSE" in origin_u or "CLIMAX_REVERSE" in origin_u:
        return False
    return int(same_session_fire_number) >= PAPER_H130_MAX_SAME_SESSION_FIRES


def _resolve_ibkr_routing_ready(
    ibkr: Any, *, is_live: bool, session: str, now_utc: datetime
) -> bool:
    """PAPER-only IBKR routing readiness for a session (LIVE and Alpaca sessions: ``False``).

    EARLY requires an armed native submitter (no gateway-only plan_only trap); OVERNIGHT
    keeps the gateway-ready contract its submitter auto-attach and plan path rely on.
    """
    if is_live or session not in ("OVERNIGHT", "EARLY"):
        return False
    if session == "EARLY":
        return bool(ibkr.is_submitter_ready(now_utc=now_utc))
    return bool(ibkr.is_gateway_ready(now_utc=now_utc))


def resolve_cached_asset_entry_eligibility(
    broker: Any,
    symbol: str,
    *,
    side: risk.Side,
    session: str,
    cache: MutableMapping[tuple[str, str], tuple[float, Any]],
    account: str = "",
    now_mono: float | None = None,
    ttl_secs: float = ASSET_CACHE_TTL_SECS,
) -> tuple[bool, Any, bool, str | None]:
    """15m TTL asset eligibility check with fail-closed tradable/shortable/ETB allowlist."""
    sym = str(symbol or "").strip().upper()
    now_m = time.monotonic() if now_mono is None else now_mono
    cache_key = (str(account or ""), sym)
    cached = cache.get(cache_key)
    if cached is not None and (now_m - cached[0]) < max(0.0, float(ttl_secs)):
        asset = cached[1]
    else:
        asset = broker.get_asset(sym)
        cache[cache_key] = (now_m, asset)
    attrs = getattr(asset, "attributes", None) or []
    overnight = "overnight_tradable" in attrs and "overnight_halted" not in attrs
    if not bool(getattr(asset, "tradable", False)) or (session == "OVERNIGHT" and not overnight):
        return False, asset, overnight, "ASSET_UNTRADABLE_OR_NOT_OVERNIGHT"
    if side == "SHORT":
        if session == "OVERNIGHT":
            return False, asset, overnight, "SHORT_OVERNIGHT_OR_NOT_ETB"
        shortable = bool(getattr(asset, "shortable", False))
        raw_bs = getattr(asset, "borrow_status", None)
        raw_etb = getattr(asset, "easy_to_borrow", None)
        if raw_bs is not None:
            bs_norm = str(getattr(raw_bs, "value", raw_bs) or "").strip().upper()
            etb_ok = bs_norm in ALLOWED_SHORT_BORROW_STATUSES and (raw_etb is not False)
        else:
            etb_ok = bool(raw_etb)
        if not (shortable and etb_ok):
            return False, asset, overnight, "SHORT_OVERNIGHT_OR_NOT_ETB"
    return True, asset, overnight, None


def _session_fee_buffer_pct(manifest_dir: Path | None, session: str) -> Decimal:
    """Session-aware round-trip fee buffer in Decimal fraction (10/15/20 bps defaults)."""
    sess_u = str(session or "RTH").strip().upper()
    default_bps = (
        Decimal("10")
        if sess_u == "RTH"
        else (Decimal("20") if sess_u == "OVERNIGHT" else Decimal("15"))
    )
    if manifest_dir is not None:
        bps = resolve_session_be_plus_fee_bps(manifest_dir, sess_u, default_bps=default_bps)
        return max(default_bps, bps) / Decimal("10000")
    return default_bps / Decimal("10000")


# Coverage auditor (R12).
LOSSLESS_COVERAGE_SCHEMA = "tier0.lossless-coverage.v1"
LOSSLESS_COVERAGE_MANIFEST = "lossless_coverage_manifest.json"
LOSSLESS_COVERAGE_GENERATOR = "tier0_sota.live.execution.build_lossless_coverage_record"
LOSSLESS_COVERAGE_REPORT_SECS = 5.0
SYNTHETIC_PRICE_AGE_MAX_SECS = 5.0
SYNTHETIC_HEARTBEAT_MAX_SECS = 10.0
_SUPERVISION_FAULT_PREFIX = "SUPERVISION_ERROR_"
# Fault codes that alert on their first occurrence: the guard has nothing left to try.
_IMMEDIATE_ALERT_FAULT_CODES = frozenset({"EXIT_LADDER_EXHAUSTED"})
# Stated in the coverage record: what an off-hours exit can and cannot do.
_OFFHOURS_EXIT_NOTE = (
    "Outside the regular session a resting stop or trailing stop does not trigger: the exits "
    "are the supervisor's collared limit orders, including the final rung. Resting stops "
    "arm at the next regular open."
)
_HARNESS_STOP_PREFIX = "stop-"
_HARNESS_EXIT_PREFIX = "exit-"
# R18: the most replacement hops one resolution of a pending deferred stop follows.
_DEFERRED_OWNER_CHAIN_LIMIT = 4
# R19: the most pages (newest first) of the account's FILL activities one resolution of a
# pending deferred stop reads for its own executions, and the page size.
_DEFERRED_OWNER_ACTIVITY_PAGES = 5
_DEFERRED_OWNER_ACTIVITY_PAGE_SIZE = 100
# R20: an execution of the deferred stop's lineage counts for its breach only when it happened at
# or after the first breached print, on the broker's own clock, less this allowance for a stop
# triggered by the same move and executed just before the print reached the supervisor.
_DEFERRED_BREACH_FILL_LEAD = timedelta(seconds=1)
_WORKING_ORDER_STATUSES = frozenset(
    {"new", "accepted", "partially_filled", "pending_new", "pending_replace"}
)
_CONFIRMED_WORKING_STOP_STATUSES = frozenset({"new", "partially_filled"})
_PENDING_PRIOR_STOP_STATUSES = frozenset({"pending_replace", "pending_cancel"})
_RESERVING_STOP_STATUSES = frozenset(
    {"new", "accepted", "partially_filled", "pending_replace", "pending_cancel"}
)
_STOP_LIFECYCLE_EVENTS = frozenset(
    {
        "new",
        "accepted",
        "partial_fill",
        "fill",
        "canceled",
        "expired",
        "replaced",
        "rejected",
        "done_for_day",
        "suspended",
        "pending_new",
        "pending_replace",
        "pending_cancel",
    }
)
_MAX_SEEN_STOP_EXECUTION_IDS = 512
_STOP_ORDER_TYPES = frozenset({"stop", "stop_limit"})
_TRAILING_STOP_ORDER_TYPE = "trailing_stop"
_REBUILD_ACTIONS = frozenset({"UNMANAGED", "SIDE_FLIP", "FLAT", "LIFECYCLE_ENDED"})
_OPPOSING_INVERSE_FAMILIES: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"TQQQ", "QQQ", "QLD"}), frozenset({"SQQQ", "QID", "PSQ"})),
    (frozenset({"SOXL", "SOXX", "SMH"}), frozenset({"SOXS", "SSG"})),
    (frozenset({"UPRO", "SPXL", "SPY", "SSO"}), frozenset({"SPXS", "SPXU", "SH", "SDS"})),
    (frozenset({"UDOW", "DIA", "DDM"}), frozenset({"SDOW", "DXD", "DOG"})),
    (frozenset({"TNA", "IWM", "UWM"}), frozenset({"TZA", "TWM", "RWM"})),
    (frozenset({"TECL", "XLK"}), frozenset({"TECS"})),
    (frozenset({"NVDA", "NVDL", "NVDX"}), frozenset({"NVDS", "NVD", "NVDQ"})),
    (frozenset({"TSLA", "TSLL"}), frozenset({"TSLS", "TSLQ"})),
    (frozenset({"MSTR", "MSTU", "MSTX"}), frozenset({"MSTZ", "SMST"})),
)


def _build_opposing_inverse_pair_map() -> dict[str, frozenset[str]]:
    pairs: dict[str, set[str]] = {}
    for bull_group, bear_group in _OPPOSING_INVERSE_FAMILIES:
        for sym in bull_group:
            pairs.setdefault(sym, set()).update(bear_group)
        for sym in bear_group:
            pairs.setdefault(sym, set()).update(bull_group)
    return {sym: frozenset(opps) for sym, opps in pairs.items()}


OPPOSING_INVERSE_PAIR_MAP: dict[str, frozenset[str]] = _build_opposing_inverse_pair_map()


def find_opposing_inverse_pair_conflict(
    symbol: str,
    side: risk.Side,
    active_sides: Mapping[str, tuple[risk.Side, str]],
) -> dict[str, str] | None:
    """Block simultaneous opposing leveraged/inverse legs until flatten-first completes."""
    sym = symbol.strip().upper()
    partners = OPPOSING_INVERSE_PAIR_MAP.get(sym)
    if not partners:
        return None
    for partner in sorted(partners):
        active = active_sides.get(partner)
        if active is not None and active[0] == side:
            return {
                "symbol": sym,
                "side": side,
                "opposing_symbol": partner,
                "opposing_side": active[0],
                "opposing_owner": active[1],
            }
    return None


def _collect_open_symbol_sides(
    farm: PaperFarmCoordinator,
    *,
    positions: Mapping[str, Mapping[str, Any]] | None = None,
    guards: Mapping[str, Guard] | None = None,
) -> dict[str, tuple[risk.Side, str]]:
    """Collect active open symbol directions across guards, broker positions, ledgers, and locks."""
    active: dict[str, tuple[risk.Side, str]] = {}
    for sym, guard in (guards or {}).items():
        u_sym = sym.strip().upper()
        if u_sym:
            active[u_sym] = (guard.side, guard.lane.account)
    for acct, acct_positions in (positions or {}).items():
        for pos in (acct_positions or {}).values():
            parsed = _parse_position_for_adoption(pos)
            if parsed is not None:
                active.setdefault(parsed[0], (parsed[1], acct))
    for acct, lane in farm.lanes.items():
        if not lane.duckdb_path.is_file():
            continue
        with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                continue
            rows = db.execute(
                "SELECT symbol, side FROM paper_entry_decisions WHERE closed_at IS NULL"
            ).fetchall()
        for raw_sym, raw_side in rows:
            u_sym = str(raw_sym or "").strip().upper()
            side_norm = str(raw_side or "").strip().upper()
            if u_sym and side_norm in ("LONG", "SHORT"):
                side_val: risk.Side = "LONG" if side_norm == "LONG" else "SHORT"
                active.setdefault(u_sym, (side_val, acct))
    for locked_sym, owner_acct in farm.symbol_lock.snapshot().items():
        u_sym = locked_sym.strip().upper()
        if u_sym in OPPOSING_INVERSE_PAIR_MAP and u_sym not in active:
            active[u_sym] = ("LONG", owner_acct)
    return active


def _order_created_utc(order: Any) -> datetime | None:
    for attr in ("created_at", "submitted_at"):
        raw = getattr(order, attr, None)
        if isinstance(raw, datetime):
            return raw.replace(tzinfo=UTC) if raw.tzinfo is None else raw.astimezone(UTC)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
            except ValueError:
                continue
            return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return None


def _order_age_secs(order: Any, now_utc: datetime, last_submit_mono: float) -> float | None:
    created_utc = _order_created_utc(order)
    if created_utc is not None:
        return max(0.0, (now_utc - created_utc).total_seconds())
    if last_submit_mono > 0.0:
        return max(0.0, time.monotonic() - last_submit_mono)
    return None


def _order_limit_decimal(order: Any) -> Decimal | None:
    raw = getattr(order, "limit_price", None)
    if raw in (None, "", "0", 0) or isinstance(raw, bool):
        return None
    dec = Decimal(str(raw))
    return dec if dec.is_finite() and dec > Decimal("0") else None


def _should_cancel_stale_exit_for_repeg(
    existing: Any,
    *,
    side: risk.Side,
    price: Decimal,
    target_limit: Decimal,
    session: str,
    now_utc: datetime,
    min_age_secs: float = EXIT_REPEG_MIN_AGE_SECS,
    last_submit_mono: float = 0.0,
) -> tuple[bool, str]:
    """Return (True, reason) when an open supervised exit is stale, cross-session, or off-market."""
    raw_status = getattr(existing, "status", "")
    status = str(getattr(raw_status, "value", raw_status) or "").strip().lower()
    if status in TERMINAL or status == "pending_cancel":
        return False, ""
    created_utc = _order_created_utc(existing)
    if created_utc is not None:
        created_ns = int(created_utc.timestamp() * 1_000_000_000)
        created_session = engine.classify_us_equity_session_et(created_ns)
        if created_session != session:
            return True, f"CROSS_SESSION_{created_session}_TO_{session}"
    if session == "RTH" and getattr(existing, "extended_hours", False) is True:
        return True, "EXTENDED_HOURS_EXIT_IN_RTH"
    if (
        session in {"PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"}
        and _order_type_text(existing) == "market"
    ):
        return True, "MARKET_EXIT_OUTSIDE_RTH"
    age_secs = _order_age_secs(existing, now_utc, last_submit_mono)
    if age_secs is None or age_secs < min_age_secs:
        return False, ""
    if status == "pending_new":
        return True, "STUCK_PENDING_NEW"
    if status in {"new", "accepted", "partially_filled"}:
        existing_limit = _order_limit_decimal(existing)
        if existing_limit is not None:
            if side == "LONG" and existing_limit > price and existing_limit > target_limit:
                return True, "OUT_OF_MARKET_COLLAR_REPEG"
            if side == "SHORT" and existing_limit < price and existing_limit < target_limit:
                return True, "OUT_OF_MARKET_COLLAR_REPEG"
    return False, ""


def quote_microstructure_allows_entry(bid: Decimal, ask: Decimal, session: str) -> bool:
    """Reject sub-$10 tick-floor traps and wide-spread quotes that breach the 2x TCA envelope."""
    if not (bid.is_finite() and ask.is_finite() and Decimal("0") < bid <= ask):
        return False
    mid = (bid + ask) / Decimal("2")
    if mid < MIN_LIQUID_ENTRY_PRICE:
        return False
    spread_bps = ((ask - bid) / mid) * Decimal("10000")
    max_spread = MAX_RTH_QUOTED_SPREAD_BPS if session == "RTH" else MAX_EXT_QUOTED_SPREAD_BPS
    return spread_bps <= max_spread


PAPER_FARM_WRITER_LOCK_FILENAME = ".paper_farm_writer.lock"
EXTERNAL_FARM_WRITER_LOCK_HELD = "EXTERNAL_FARM_WRITER_LOCK_HELD"
_HEARTBEAT_FUTURE_SKEW_TOLERANCE_SECS = 5.0
_HEARTBEAT_FRESH_WINDOW_SECS = 120.0


class PaperFarmWriterLock:
    """OS-level non-blocking exclusive writer lock for a paper farm manifest directory.

    Acquires ``fcntl.flock(fd, LOCK_EX | LOCK_NB)`` on
    ``<manifest_dir>/.paper_farm_writer.lock`` for the full lifetime of the owning
    execution process so concurrent starts before the first status write are atomically
    arbitrated. The winner proceeds; any concurrent loser fails closed with
    ``EXTERNAL_FARM_WRITER_LOCK_HELD``. Never unlinks the lock file on release so the
    underlying inode stays stable across lock handoffs.
    """

    def __init__(self, manifest_dir: Path, *, runner_id: str | None = None) -> None:
        self.manifest_dir = Path(manifest_dir)
        self.lock_path = self.manifest_dir / PAPER_FARM_WRITER_LOCK_FILENAME
        self.runner_id = runner_id or _PAPER_FARM_RUNNER_ID
        self._fd: int | None = None

    @property
    def is_held(self) -> bool:
        return self._fd is not None

    def acquire(self) -> PaperFarmWriterLock:
        if self._fd is not None:
            return self
        if _fcntl is None:
            raise PermissionError(
                f"{EXTERNAL_FARM_WRITER_LOCK_HELD}: POSIX fcntl unavailable for {self.lock_path}"
            )
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if isinstance(exc, BlockingIOError) or exc.errno in (errno.EACCES, errno.EAGAIN):
                raise PermissionError(
                    f"{EXTERNAL_FARM_WRITER_LOCK_HELD}: {self.lock_path}"
                ) from exc
            raise PermissionError(
                f"{EXTERNAL_FARM_WRITER_LOCK_HELD}: {self.lock_path} ({exc})"
            ) from exc
        meta = json.dumps(
            {
                "writer_pid": os.getpid(),
                "runner_id": self.runner_id,
                "acquired_at_utc": datetime.now(UTC).isoformat(),
            },
            sort_keys=True,
        ).encode("utf-8")
        try:
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, meta)
        except OSError:
            pass
        self._fd = fd
        return self

    def release(self) -> None:
        fd = self._fd
        if fd is None:
            return
        self._fd = None
        try:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def __enter__(self) -> PaperFarmWriterLock:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.release()


def _probe_external_writer_lock(manifest_dir: Path) -> tuple[bool, dict[str, Any] | None]:
    """Return ``(True, info)`` iff another open file description holds the OS writer lock."""
    lock_path = Path(manifest_dir) / PAPER_FARM_WRITER_LOCK_FILENAME
    if not lock_path.exists():
        return False, None
    if _fcntl is None:
        return True, {
            "account": None,
            "reason": EXTERNAL_FARM_WRITER_LOCK_HELD,
            "lock_path": str(lock_path),
            "writer_pid": None,
            "runner_id": None,
        }
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except FileNotFoundError:
        return False, None
    except OSError:
        return True, {
            "account": None,
            "reason": EXTERNAL_FARM_WRITER_LOCK_HELD,
            "lock_path": str(lock_path),
            "writer_pid": None,
            "runner_id": None,
        }
    try:
        _fcntl.flock(fd, _fcntl.LOCK_SH | _fcntl.LOCK_NB)
    except OSError:
        holder_pid: int | None = None
        holder_runner: str | None = None
        try:
            raw_meta = lock_path.read_text(encoding="utf-8")
            parsed = json.loads(raw_meta)
            if isinstance(parsed, Mapping):
                p = parsed.get("writer_pid")
                if isinstance(p, int) and not isinstance(p, bool) and p > 0:
                    holder_pid = p
                r = parsed.get("runner_id")
                if isinstance(r, str) and r.strip():
                    holder_runner = r
        except (OSError, ValueError):
            pass
        os.close(fd)
        return True, {
            "account": None,
            "reason": EXTERNAL_FARM_WRITER_LOCK_HELD,
            "lock_path": str(lock_path),
            "writer_pid": holder_pid,
            "runner_id": holder_runner,
        }
    try:
        _fcntl.flock(fd, _fcntl.LOCK_UN)
    finally:
        os.close(fd)
    return False, None


def _is_pid_alive(pid: int) -> bool:
    """Return True iff an OS process with ``pid`` currently exists."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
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


def _has_live_external_farm_owner(
    farm: PaperFarmCoordinator,
    now_utc: datetime,
    *,
    current_pid: int | None = None,
    current_runner_id: str | None = None,
) -> tuple[bool, dict[str, Any] | None]:
    """Check whether a distinct LIVE external farm process owns this manifest directory.

    Fail-closed controls:
    - Probes the OS-level ``.paper_farm_writer.lock`` unless ``farm`` itself holds the lock;
      returns ``EXTERNAL_FARM_WRITER_LOCK_HELD`` when another fd/process holds it.
    - Unreadable, invalid-JSON, non-object, missing/malformed-heartbeat, future-dated
      (``age_s < -5.0``), and stale-heartbeat-with-live-distinct-PID status files all fail
      closed rather than returning ``(False, None)``.
    - Timezone-naive ``heartbeat_utc`` (or ``now_utc``) is normalized to UTC and never raises
      ``TypeError``.
    - Never self-locks on status files written by the current PID / runner_id, and never
      blocks on status files left by a dead PID or stale legacy files without a live PID.
    """
    owner_lock = getattr(farm, "_writer_lock", None)
    holds_own_lock = (
        isinstance(owner_lock, PaperFarmWriterLock)
        and owner_lock.is_held
        and owner_lock.manifest_dir == Path(farm.manifest_dir)
    )
    if not holds_own_lock:
        lock_held, lock_info = _probe_external_writer_lock(farm.manifest_dir)
        if lock_held:
            return True, lock_info

    ref_now = now_utc.replace(tzinfo=UTC) if now_utc.tzinfo is None else now_utc.astimezone(UTC)
    my_pid = os.getpid() if current_pid is None else int(current_pid)
    for other in farm.lanes.values():
        if not other.status_path.exists():
            continue
        try:
            raw_text = other.status_path.read_text("utf-8")
        except OSError:
            return True, {
                "account": other.account,
                "reason": "STATUS_UNREADABLE",
                "writer_pid": None,
                "runner_id": None,
            }
        try:
            doc = json.loads(raw_text)
        except ValueError:
            return True, {
                "account": other.account,
                "reason": "STATUS_INVALID_JSON",
                "writer_pid": None,
                "runner_id": None,
            }
        if not isinstance(doc, Mapping):
            return True, {
                "account": other.account,
                "reason": "STATUS_NOT_OBJECT",
                "writer_pid": None,
                "runner_id": None,
            }
        raw_pid = doc.get("writer_pid")
        valid_pid = (
            raw_pid
            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 0
            else None
        )
        raw_runner = doc.get("runner_id")
        hb = doc.get("heartbeat_utc")
        if not isinstance(hb, str) or not hb.strip():
            return True, {
                "account": other.account,
                "reason": "HEARTBEAT_MISSING",
                "writer_pid": valid_pid,
                "runner_id": raw_runner,
            }
        try:
            hb_dt = datetime.fromisoformat(hb.strip())
        except ValueError:
            return True, {
                "account": other.account,
                "reason": "HEARTBEAT_MALFORMED",
                "writer_pid": valid_pid,
                "runner_id": raw_runner,
            }
        hb_dt = hb_dt.replace(tzinfo=UTC) if hb_dt.tzinfo is None else hb_dt.astimezone(UTC)
        age_s = (ref_now - hb_dt).total_seconds()
        if age_s < -_HEARTBEAT_FUTURE_SKEW_TOLERANCE_SECS:
            return True, {
                "account": other.account,
                "reason": "HEARTBEAT_FUTURE_DATED",
                "writer_pid": valid_pid,
                "runner_id": raw_runner,
                "heartbeat_age_secs": round(age_s, 2),
            }
        is_fresh = age_s < _HEARTBEAT_FRESH_WINDOW_SECS
        if valid_pid is not None:
            if valid_pid == my_pid:
                continue
            if _is_pid_alive(valid_pid):
                return True, {
                    "account": other.account,
                    "reason": (
                        "LIVE_EXTERNAL_PID" if is_fresh else "STALE_HEARTBEAT_LIVE_EXTERNAL_PID"
                    ),
                    "writer_pid": valid_pid,
                    "runner_id": raw_runner,
                    "heartbeat_age_secs": round(age_s, 2),
                }
            continue
        if (
            raw_pid is None
            and current_runner_id
            and isinstance(raw_runner, str)
            and raw_runner == current_runner_id
        ):
            continue
        if is_fresh:
            # Legacy or non-positive-PID status file with fresh heartbeat: fail closed.
            return True, {
                "account": other.account,
                "reason": "LEGACY_FRESH_HEARTBEAT_NO_PID",
                "writer_pid": None,
                "runner_id": raw_runner,
                "heartbeat_age_secs": round(age_s, 2),
            }
    return False, None


def evaluate_cost_calibration_detail(
    manifest_dir: Path, *, environment: Literal["PAPER", "LIVE"] = "PAPER"
) -> tuple[bool, str]:
    """Evaluate TCA cost-calibration admission gate bounded strictly to local ``paper_tca_fills``.

    When ``tca_calibration_manifest.json`` is absent on PAPER, this gate inspects ONLY locally
    persisted DuckDB ``paper_tca_fills`` tables under ``manifest_dir`` and does NOT assert
    completeness over unreconciled remote broker fill histories (e.g. missing PA1 fills tracked
    separately). LIVE ``measured_only`` semantics are strictly preserved: any non-PAPER
    environment opens ONLY on a published reconciliation with >= 1 measured fill inside the
    2x envelope.
    """
    measured_only = environment != "PAPER"
    path = manifest_dir / "tca_calibration_manifest.json"
    if not path.exists():
        if measured_only:
            return False, "TCA_MANIFEST_MISSING_LIVE_HOLD"
        for account in (*ALPACA_LANE_PROFILES, IBKR_PAPER_ACCOUNT):
            ledger = manifest_dir / _duckdb_filename(account)
            if ledger.is_file():
                with open_bounded_duckdb(ledger, read_only=True) as db:
                    if ("paper_tca_fills",) in db.execute("SHOW TABLES").fetchall() and db.execute(
                        "SELECT 1 FROM paper_tca_fills LIMIT 1"
                    ).fetchone():
                        return False, "MANIFEST_MISSING_WITH_PAPER_FILLS"
        return True, "NO_LOCAL_PAPER_TCA_FILLS_PAPER_ALLOWED"
    try:
        receipt = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return False, "TCA_MANIFEST_UNREADABLE"
    if not isinstance(receipt, dict):
        return False, "TCA_MANIFEST_NOT_OBJECT"
    if receipt.get("schema_version") != "tier0.tca-calibration-manifest.v1":
        return False, "TCA_SCHEMA_INVALID"
    if receipt.get("paper_only") is not True or receipt.get("live_execution_enabled") is not False:
        return False, "TCA_NON_PAPER_FLAGS"
    if receipt.get("duckdb_errors") != []:
        return False, "TCA_DUCKDB_ERRORS"
    if receipt.get("liquid_ge10_within_2x_envelope") is False:
        return False, "TCA_LIQUID_GE10_ADVERSE"
    if measured_only:
        measured_rows = receipt.get("duckdb_tca_rows")
        if isinstance(measured_rows, bool) or not isinstance(measured_rows, int):
            return False, "TCA_LIVE_MEASURED_ROWS_INVALID"
        if measured_rows < 1:
            return False, "TCA_LIVE_NO_MEASURED_FILLS"
    if receipt.get("parity_within_2x_envelope") is True:
        return True, "OK_PARITY_WITHIN_2X"
    liquid_rows = receipt.get("liquid_ge10_tca_rows")
    min_liquid_px = receipt.get("min_liquid_entry_price_usd")
    liquid_ok = (
        receipt.get("liquid_ge10_within_2x_envelope") is True
        and not isinstance(liquid_rows, bool)
        and isinstance(liquid_rows, int)
        and liquid_rows > 0
        and not isinstance(min_liquid_px, bool)
        and isinstance(min_liquid_px, (int, float))
        and Decimal(str(min_liquid_px)).is_finite()
        and Decimal(str(min_liquid_px)) >= MIN_LIQUID_ENTRY_PRICE
    )
    if liquid_ok:
        return True, "OK_LIQUID_GE10_WITHIN_2X"
    return False, "TCA_PARITY_OUTSIDE_2X_ENVELOPE"


def refresh_paper_tca_calibration_manifest(manifest_dir: Path) -> dict[str, Any] | None:
    """Atomically refresh PAPER-only ``tca_calibration_manifest.json`` from local TCA fills.

    Strictly observational post-wall PAPER telemetry scoped solely to locally persisted
    ``paper_tca_fills`` rows under ``manifest_dir``: never asserts completeness over
    unreconciled remote broker histories, never touches LIVE evidence or FIT ``<= 2026-10-15``
    calibration, and never weakens the 2x envelope or liquid >= $10 checks.
    """
    from tier0_sota.live import tca_parity

    raw_fills, lanes_queried, duckdb_errors = tca_parity._load_paper_fills_from_duckdb(manifest_dir)
    if not raw_fills or duckdb_errors:
        return None
    sim_base_1x = float(tca_parity.TCA_CALIBRATED_COST_BPS_1X)
    sim_base_2x = float(tca_parity.TCA_CALIBRATED_COST_BPS_2X)
    normalized_fills: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_fills):
        fill_px = max(0.0, tca_parity._safe_float(row.get("fill_price"), 100.0))
        arr_px = max(0.0, tca_parity._safe_float(row.get("arrival_price"), fill_px))
        hor_px = max(0.0, tca_parity._safe_float(row.get("horizon_price"), fill_px))
        leg = tca_parity.normalize_leg_side(row.get("leg") or row.get("side"))
        order_qty = max(
            1.0,
            tca_parity._safe_float(
                row.get("order_qty"), tca_parity._safe_float(row.get("filled_qty"), 1.0)
            ),
        )
        filled_qty = max(0.0, tca_parity._safe_float(row.get("filled_qty"), order_qty))
        is_bps = tca_parity._safe_float(row.get("implementation_shortfall_bps"), 0.0)
        has_exec_col = "execution_bps" in row and row.get("execution_bps") is not None
        execution_bps = (
            tca_parity._safe_float(row.get("execution_bps"), 0.0)
            if has_exec_col
            else max(0.0, is_bps)
        )
        has_delay_col = "delay_bps" in row and row.get("delay_bps") is not None
        delay_bps = tca_parity._safe_float(row.get("delay_bps"), 0.0) if has_delay_col else 0.0
        raw_mk60 = row.get("markout_60s_bps")
        has_mk60_col = raw_mk60 is not None and not isinstance(raw_mk60, bool)
        markout_bps = tca_parity._safe_float(raw_mk60, 0.0) if has_mk60_col else 0.0
        has_markout_60s = has_mk60_col
        if not has_mk60_col and arr_px > 0.0 and hor_px > 0.0 and hor_px != fill_px:
            direction = 1.0 if leg == "LONG" else -1.0
            markout_bps = direction * ((hor_px - fill_px) / arr_px) * 10_000.0
            has_markout_60s = True
        normalized_fills.append(
            {
                "account": str(row.get("account") or ""),
                "symbol": str(row.get("symbol") or "UNKNOWN").strip().upper() or "UNKNOWN",
                "order_id": str(row.get("broker_order_id") or f"ord-{idx}"),
                "order_qty": order_qty,
                "filled_qty": filled_qty,
                "fill_price": fill_px,
                "arrival_price": arr_px,
                "horizon_price": hor_px,
                "notional_usd": filled_qty * fill_px,
                "is_bps": is_bps,
                "execution_bps": execution_bps,
                "delay_bps": delay_bps,
                "markout_60s_bps": markout_bps,
                "has_markout_60s": has_markout_60s,
            }
        )
    mean_is = sum(f["is_bps"] for f in normalized_fills) / max(1, len(normalized_fills))
    rec_1x = round(max(sim_base_1x, max(0.0, mean_is)), 2)
    rec_2x = round(2.0 * rec_1x, 2)
    overall_within_2x = -100.0 <= mean_is <= sim_base_2x
    cal_payload = tca_parity._build_calibration_manifest_payload(
        raw_fills=raw_fills,
        normalized_fills=normalized_fills,
        lanes_queried=lanes_queried,
        duckdb_errors=duckdb_errors,
        sim_base_1x=sim_base_1x,
        sim_base_2x=sim_base_2x,
        rec_1x=rec_1x,
        rec_2x=rec_2x,
        overall_within_2x=overall_within_2x,
        be_fee_by_session={},
    )
    cal_payload["calibration_scope"] = "local_paper_tca_fills_only"
    cal_payload["broker_history_completeness_asserted"] = False
    _atomic_write_json(manifest_dir / "tca_calibration_manifest.json", cal_payload)
    return cal_payload


def cost_calibration_allows_entry(
    manifest_dir: Path, *, environment: Literal["PAPER", "LIVE"] = "PAPER"
) -> bool:
    """Honor the published Dagster reconciliation, including an adverse measured cost.

    A paper farm with neither a published reconciliation nor a recorded fill may enter: there is
    nothing to calibrate against yet. A live lane never gets that benefit of the doubt. For any
    ``environment`` other than ``PAPER`` the gate opens only on a published reconciliation that
    measured at least one fill, so a fresh directory or an empty receipt is a HOLD.
    """
    allowed, _ = evaluate_cost_calibration_detail(manifest_dir, environment=environment)
    return allowed


def evaluate_cost_calibration_gate(
    manifest_dir: Path, *, environment: Literal["PAPER", "LIVE", "SIM"] = "PAPER"
) -> dict[str, Any]:
    """Evaluate cost calibration with Dec 7 un-gated observational semantics for PAPER/SIM.

    In ``PAPER`` and ``SIM`` environments, an adverse calibration receipt is recorded strictly
    as an observation (``observational_only=True``, ``would_block=True``, ``allowed=True``) so
    PAPER execution is never hard-blocked while conservative ``LIVE`` enforcement stays intact.
    """
    env_u = str(environment).strip().upper()
    if env_u in {"PAPER", "SIM"}:
        raw_ok = cost_calibration_allows_entry(manifest_dir, environment="PAPER")
        return {
            "allowed": True,
            "would_block": not raw_ok,
            "observational_only": True,
            "environment": env_u,
            "reason": "OK" if raw_ok else "TCA_RECALIBRATION_OBSERVED_ONLY",
        }
    raw_ok = cost_calibration_allows_entry(manifest_dir, environment="LIVE")
    return {
        "allowed": raw_ok,
        "would_block": not raw_ok,
        "observational_only": False,
        "environment": "LIVE",
        "reason": "OK" if raw_ok else "TCA_RECALIBRATION_REQUIRED",
    }


def _cost_calibration_allows_runtime_entry(manifest_dir: Path, *, environment: str) -> bool:
    """Runtime entry wrapper: observational-only in PAPER/SIM, strict fail-closed in LIVE."""
    env_u = str(environment).strip().upper()
    if env_u in {"PAPER", "SIM"}:
        raw_ok = cost_calibration_allows_entry(manifest_dir)
        if not raw_ok:
            LOG.info(
                "PAPER observational TCA cost calibration signal: would_block=True "
                "(continuing un-gated per Dec 7 observational PAPER mandate)"
            )
        return True
    return cost_calibration_allows_entry(manifest_dir, environment="LIVE")


def _configure_execution_file_logging(log_path: Path) -> RotatingFileHandler:
    """Configure bounded 50MB x 5 rotating file logging for execution supervision.

    Attaches directly to the root logger (replacing only any prior ``FileHandler`` targeting
    the same resolved path) so preconfigured non-file handlers such as pytest ``caplog`` or
    OTel exporters are preserved while file logs are never silently dropped.
    Note: stdlib ``RotatingFileHandler`` is the primary rotator; if host ``logrotate`` is
    configured on the same path, prefer ``copytruncate`` (or disable external rotation) so
    the open file descriptor stays valid across rotations.
    """
    target_path = log_path.resolve()
    root = logging.getLogger()
    for existing in list(root.handlers):
        if isinstance(existing, logging.FileHandler):
            existing_base = getattr(existing, "baseFilename", None)
            if isinstance(existing_base, str) and Path(existing_base).resolve() == target_path:
                root.removeHandler(existing)
                existing.close()
    handler = RotatingFileHandler(
        log_path,
        maxBytes=50 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s"))
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > logging.INFO:
        root.setLevel(logging.INFO)
    return handler


def _row_rvol(row: Mapping[str, Any]) -> Any:
    return row.get("rvol_normalized") if row.get("rvol_normalized") is not None else row.get("rvol")


def _parse_calibrated_min_trailing_pct(raw: Any) -> Decimal | None:
    """Parse a positive finite per-symbol calibrated min_trailing_pct fail-closed."""
    if raw is None or isinstance(raw, bool):
        return None
    try:
        dec = raw if isinstance(raw, Decimal) else Decimal(str(raw))
    except Exception:  # noqa: BLE001
        return None
    if not dec.is_finite() or dec <= Decimal("0"):
        return None
    return dec


def _infer_lock_tier(
    entry_px: Decimal | None,
    initial_stop: Decimal,
    active_stop: Decimal,
    side: risk.Side,
) -> int:
    """Infer monotonic 4-tier profit-lock tier from persisted (entry, initial_stop, active_stop)."""
    if entry_px is None or entry_px <= Decimal("0") or not entry_px.is_finite():
        return 0
    is_long = side == "LONG"
    locked_gain = (active_stop - entry_px) if is_long else (entry_px - active_stop)
    if locked_gain <= Decimal("0"):
        return 0
    leg_risk = max(risk.tick_size_for(entry_px), abs(entry_px - initial_stop))
    locked_r = locked_gain / leg_risk
    if locked_r >= Decimal("2.30"):
        return 4
    if locked_r >= Decimal("1.30"):
        return 3
    if locked_r >= Decimal("0.40"):
        return 2
    return 1


_FILL_EVENT_MAX_RETRIES = 4
_FALLBACK_FILL_UNCONFIRMED_MAX_RETRIES = 2
_FALLBACK_FILL_MAX_UNRESOLVED_READS_PER_GUARD = 6
_SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS = 10
_BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS = 6


def _scaled_exit_headroom_slots(
    rate_budget: Any,
    base_slots: int,
    *,
    min_slots: int = 4,
) -> int:
    """Scale speculative exit-headroom floor relative to lane ``exit_reserve_rpm``.

    At 1000 RPM (``exit_reserve_rpm == 100``), preserves the exact baseline thresholds
    (10 / 6). At 200 RPM (``exit_reserve_rpm == 20``), scales down proportionally with a
    hard >= 4-slot protective floor so speculative probes cannot starve genuine protective
    exits (R11 F5 / Sentinel 708 R2 P1-2R) while keeping final cancel+flatten exit slots
    reserved.
    """
    exit_reserve = int(getattr(rate_budget, "exit_reserve_rpm", 100) or 100)
    if exit_reserve >= 100:
        return int(base_slots)
    scaled = (int(base_slots) * exit_reserve) // 100
    floor = max(4, int(min_slots))
    return min(int(base_slots), max(floor, scaled))


_BREACH_UNRESOLVED_FILL_MAX_CHECKS = 2
_BREACH_SPECULATIVE_REPLAY_WINDOW_SECS = 60.0
_BREACH_SPECULATIVE_MAX_PROBES_PER_WINDOW = 24
_BREACH_RECONCILE_CANDIDATE_LIMIT = 64
_FALLBACK_FILL_SEEN_KEYS_LIMIT = 256
_PENDING_UNLINKED_FILL_CACHE_LIMIT = 512
_ORDER_REPLACEMENT_CACHE_LIMIT = 2048


def _parse_trade_update_ts(value: Any) -> datetime | None:
    """Parse an optional broker trade-update timestamp into UTC datetime, or None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        return parsed.astimezone(UTC) if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
    return None


@dataclass(frozen=True)
class _CorroboratedWorkingStop:
    """Confirmed working stop terms observed from a normal broker read or linked venue event."""

    order_id: str
    symbol: str
    side: str
    order_type: str
    time_in_force: str
    qty: Decimal
    filled_qty: Decimal
    remaining_qty: Decimal
    stop_price: Decimal | None
    limit_price: Decimal | None
    trail_percent: Decimal | None = None
    trail_price: Decimal | None = None
    status: str = "new"
    replaces: str = ""
    replaced_by: str = ""
    terminal: bool = False


@dataclass(frozen=True)
class _QueuedTradeUpdate:
    account: str
    event: str
    order_id: str
    replaces: str
    replaced_by: str
    symbol: str
    side: str
    order_type: str
    client_order_id: str
    order_qty: Decimal | None
    order_filled_qty: Decimal | None
    position_qty: Decimal | None
    execution_id: str = ""
    event_ts: datetime | None = None
    time_in_force: str = ""
    stop_price: Decimal | None = None
    limit_price: Decimal | None = None
    trail_percent: Decimal | None = None
    trail_price: Decimal | None = None
    order_status: str = ""


def _fallback_fill_event_key(ev: _QueuedTradeUpdate) -> tuple[str, ...]:
    """Stable identity key for deduplicating fallback fill reconciliation across drains."""
    if ev.order_id:
        if ev.event == "fill":
            return ("terminal", ev.order_id)
        return (
            "partial",
            ev.order_id,
            ev.execution_id or str(ev.order_filled_qty if ev.order_filled_qty is not None else ""),
        )
    return (
        "anon",
        ev.symbol,
        ev.side,
        ev.event,
        ev.execution_id,
        str(ev.order_filled_qty if ev.order_filled_qty is not None else ""),
        str(ev.position_qty if ev.position_qty is not None else ""),
    )


@dataclass
class Guard:
    lane: AlpacaPaperLane
    client_id: str
    symbol: str
    side: risk.Side
    initial: Decimal
    stop: Decimal
    natr: Decimal
    entered_session: str
    triggered: bool
    parent: Any
    child: Any = None
    # Id of the order the guard's own stop replace last returned: its stop price is the guard's
    # own, whatever share count it holds. In memory only; never journaled.
    own_replace_id: str | None = None
    # Id of the child a trade-update fill event named, handed over under the supervisor's lock:
    # the next print reads that child from the exit reserve (#75). In memory only; never journaled.
    child_fill_event_id: str | None = None
    child_fill_event_source_id: str | None = None
    child_fill_event_replaces: str | None = None
    child_fill_event_execution_id: str | None = None
    child_fill_event_ts: datetime | None = None
    child_fill_event_filled_qty: Decimal | None = None
    child_fill_event_chain_depth: int = 0
    child_fill_event_position_dropped: bool = False
    child_fill_event_terminal: bool = False
    child_fill_event_attempts: int = 0
    child_fill_event_post_qty: Decimal | None = None
    child_fill_event_post_remaining: Decimal | None = None
    child_fill_event_confirmed_chain: bool = True
    fallback_fill_unresolved_reads: int = 0
    breach_reconcile_unlinked_child_id: str | None = None
    breach_reconcile_verified_child_id: str | None = None
    breach_reconcile_checked_child_id: str | None = None
    breach_reconcile_attempts: int = 0
    breach_reconcile_allowed_attempts: int = _BREACH_UNRESOLVED_FILL_MAX_CHECKS
    seen_breach_replacement_pairs: dict[tuple[str, str], None] = field(default_factory=dict)
    breach_speculative_probe_timestamps: list[float] = field(default_factory=list)
    child_fill_event_lineage_ids: dict[str, None] = field(default_factory=dict)
    _last_fetch_book_incomplete: bool = False
    _last_fetch_visited_child_ids: list[str] = field(default_factory=list)
    breach_reconcile_candidate_sources: dict[
        str, tuple[str, bool, Decimal | None, Decimal | None]
    ] = field(default_factory=dict)
    deferred_breach_child_id: str | None = None
    deferred_breach_ts: datetime | None = None
    deferred_breach_price: Decimal | None = None
    # R14: the whole shares held when the breach was deferred, and whether a by-ID 404 with a
    # complete page (and a smaller position or a fill naming it) has since ended that stop.
    deferred_breach_position_qty: Decimal | None = None
    deferred_breach_stop_gone: bool = False
    # Residual-cover handoff: preserve individually executable working exit-side stops and size
    # corrective exits strictly to uncovered whole shares within the broker's quantity bound.
    deferred_residual_exit: bool = False
    deferred_residual_breach_id: str | None = None
    deferred_residual_breach_price: Decimal | None = None
    deferred_residual_allow_nonstop_release: bool = True
    deferred_full_cover_observed: bool = False
    # After-timer split-cover tracking: retain a late deferred-lineage fill notice without making
    # intact split cover pending, and record crossed-price coverage shortfalls from reconcile.
    deferred_late_own_fill_confirmed: bool = False
    deferred_late_fill_source_id: str | None = None
    deferred_late_fill_notice_ts: datetime | None = None
    crossed_stop_cover_shortfall: bool = False
    partial_cover_check_mono: float = 0.0
    last_price: Decimal | None = None
    elected_stop_order_ids: set[str] = field(default_factory=set)
    last_stop_classifications: list[dict[str, Any]] = field(default_factory=list)
    corroborated_working_stops: dict[str, _CorroboratedWorkingStop] = field(default_factory=dict)
    terminal_stop_order_ids: set[str] = field(default_factory=set)
    superseded_stop_order_ids: set[str] = field(default_factory=set)
    seen_stop_fill_execution_ids: dict[str, None] = field(default_factory=dict)
    # R14: a child kept from its last snapshot because no read could confirm it (by-ID 404 or a
    # terminal answer, with an incomplete page). It is neither working cover nor gone until read.
    unverified_child_id: str | None = None
    # R15: when the last read of an unverified child was attempted. Only an actual read moves it,
    # so prints arriving inside the one-second gate never postpone the next read (P1-2b).
    unverified_child_read_mono: float = 0.0
    # R17: the deferred stop went missing by ID (404, absent from a complete page) while fewer
    # whole shares are held, and nothing of its own says it filled. Which order took the shares
    # is unknown: a complete page proves absence, not fill identity, and a foreign notice's
    # position is historical. The breach is held, never latched, until the stop's own evidence
    # (its fill notice or a by-ID read) settles it.
    deferred_breach_owner_pending: bool = False
    # R17: when the last by-ID read of a pending deferred stop was attempted (paced 1/s).
    deferred_owner_read_mono: float = 0.0
    # R19: the deferred stop's lineage (itself and successors a truthful ``replaced`` answer
    # named), each with its cumulative filled quantity when the breach was deferred. Only an
    # execution of one of these orders beyond that baseline is the stop's own fill; a position
    # fall, a complete page or another order's cumulative fill never identifies it.
    deferred_lineage_filled: dict[str, Decimal] = field(default_factory=dict)
    # R19: the stop's own fill is confirmed, but working stop orders fully covered the shares
    # held (or the page could not tell), so the breach was not latched. Each paced cycle checks
    # the cover again and latches once it falls short.
    deferred_owner_fill_confirmed: bool = False
    # R20 P1-1: the broker's clock when the breach was first deferred: read then from a spare
    # read slot (never the exit reserve), else derived on first need from one paced clock read
    # less the monotonic time elapsed since (the print's own timestamp if the clock cannot be
    # read). Executions and notices of the lineage before it, less
    # ``_DEFERRED_BREACH_FILL_LEAD``, are history, never the breach's fill.
    deferred_breach_mono: float | None = None
    deferred_breach_broker_ts: datetime | None = None
    # R20 P1-3: the event time of the stop's own fill notice, until the paced resolver has
    # placed it against the breach (``_resolve_pending_deferred_owner``).
    deferred_owner_notice_ts: datetime | None = None
    # R22: the shares the stop's own fill event attests were held after it (the broker's
    # position on that event); the cover check never counts more than these.
    deferred_owner_held_hint: Decimal | None = None
    # R20 P1-2: the last FILL activity read for this breach by a scan the page bound stopped.
    # The next paced scan resumes after it (oldest first from the breach); a scan that reaches
    # the newest execution clears it, so the next starts again from the breach.
    deferred_activity_cursor: str = ""
    _last_fetch_child_missing_by_id: bool = False
    seen_fallback_fill_keys: dict[tuple[str, ...], None] = field(default_factory=dict)
    observed_position_qty: Decimal | None = None
    position_grew_since_fetch: bool = False
    checked: float = 0
    last_exit_check: float = 0
    reverse_flatten: bool = False
    lock_tier: int = 0
    trailing_schedule: str = ""
    adopted_external: bool = False
    non_noise_min_trail_pct: Decimal = Decimal("0")
    execution_mechanism: str = ""
    peak_favorable_px: Decimal = Decimal("0")
    fast_sell_armed: bool = False
    peak_reverse_armed: bool = False
    reentry_eligible_after_utc: str | None = None
    archetype: str = "EARLY_EP_MOMENTUM_BURST"
    spread_bps: Decimal = Decimal("5")
    calibrated_min_trailing_pct: Decimal | None = None
    reverse_candidate: dict[str, Any] | None = None
    last_exit_submit_mono: float = 0.0
    exit_repeg_count: int = 0
    last_exit_repeg_reason: str | None = None
    _synthetic_parent: bool = False
    # One lifecycle = one position from first fill to flat. Its id is part of every client
    # order id this guard sends, so an id is never reused by a later position in the symbol.
    lifecycle_id: str = ""
    # Price at which a position adopted under water was first seen: the trailing reference in
    # place of the fill price. Persisted once in the ledger and reused on restart.
    adoption_anchor_price: Decimal | None = None
    fractional_remainder: Decimal = Decimal("0")
    protection_fault_code: str | None = None
    protection_fault_count: int = 0
    exit_refusal_count: int = 0
    next_exit_attempt_mono: float = 0.0
    stop_attach_fault_count: int = 0
    next_stop_attach_mono: float = 0.0
    native_stop_waiting_for_price: bool = False
    native_stop_crossed_price_backoff: bool = False
    last_stop_replace_mono: float = 0.0
    side_flip_detected: bool = False
    lifecycle_closed: bool = False
    # Data plane (R2): the newest exchange timestamp this guard acted on, and when (monotonic)
    # its price was last confirmed by a stream print or a REST latest-trade poll.
    last_trade_ts: datetime | None = None
    last_price_mono: float = 0.0
    last_price_source: str = ""
    supervised_since_mono: float = 0.0
    last_heartbeat_mono: float = 0.0
    # Regime flip (R7): consecutive scan generations in which the regime stood against this
    # position, since when, and whether reverse_flatten was set by that flip alone.
    regime_flip_generations: int = 0
    regime_flip_since: datetime | None = None
    regime_flip_flatten: bool = False
    trigger_cause: str = ""
    gain_protect_counted: bool = False
    strategy_assignment: PaperLaneEntryPlan | None = None
    entry_origin: str = ""
    adverse_below_entry_ticks: int = 0
    adverse_macro_regime: int | None = None
    adverse_below_entry_cut: bool = False
    adverse_cut_trigger_px: Decimal | None = None
    # Spec §3.1 attribution of an ADVERSE_BELOW_ENTRY_CUT (unset while no cut has fired).
    adverse_cut_mode: str | None = None
    adverse_cut_tolerance_bps: Decimal | None = None
    adverse_cut_entry_px: Decimal | None = None
    adverse_cut_excursion_bps: Decimal | None = None
    adverse_cut_elapsed_secs: Decimal | None = None
    # The attribution of the last evaluation that said "cut"; applied only when the cut latches.
    _adverse_cut_candidate: dict[str, Any] | None = field(default=None, repr=False)
    # Newest NBBO seen for this symbol: (bid, ask, received monotonic, exchange time). One tuple,
    # assigned whole, because the quote stream writes it outside the supervisor lock.
    nbbo_quote: tuple[Decimal, Decimal, float, datetime | None] | None = field(
        default=None, repr=False
    )
    regt_trim_target_qty: int | None = None
    regt_trim_reserved_exit_ts: float | None = None
    last_pyramid_mono: float = 0.0
    macro_regime: int | None = None
    stress_vix_level: Decimal | None = None
    crash_detected: bool = False
    conviction_score: Decimal | None = None
    realized_vol_annual: Decimal | None = None
    target_vol_annual: Decimal = Decimal("0.45")
    reconcile_reverse_decision: dict[str, Any] | None = None
    reconcile_context: dict[str, Any] | None = None
    confidence_tier: str | None = None
    symbol_quality_tier: str | None = None
    decisive_confidence_score: Decimal | None = None
    entry_authority: EntryAuthority = "AUTONOMOUS"
    early_stage_opportunity: bool = False
    mtf_sync_state: str | None = None
    catalyst_trailing_mult: Decimal | None = None
    catalyst_event_ids: tuple[str, ...] = ()
    catalyst_factor: PrePlannedCatalystFactorV1 | None = None
    lossless_trailing_profile: str = "4_TIER_LOSSLESS_PROGRESSIVE"
    early_second_stage: str | None = None
    mtf_sync_score: Decimal | None = None
    auto_leverage_decision: conviction.MaxAutoLeverageDecision | None = None
    # Partial-fill timestamp fallback (Alpaca leaves parent.filled_at None until terminal fill).
    first_fill_utc: datetime | None = None
    # Active guard count hint for N_g-scaled PAPER stop-ratchet cadence.
    active_guards_hint: int = 1

    def __post_init__(self) -> None:
        if self.strategy_assignment is not None:
            if self.lane.environment != "PAPER":
                raise PermissionError("Refused paper assignment on a live guard")
            self.archetype = self.strategy_assignment.archetype or self.archetype
            if (
                self.catalyst_factor is None
                and self.strategy_assignment.catalyst_factor is not None
            ):
                self.catalyst_factor = self.strategy_assignment.catalyst_factor
            if self.catalyst_trailing_mult is None:
                self.catalyst_trailing_mult = (
                    self.strategy_assignment.catalyst_trailing_mult
                    if self.strategy_assignment.catalyst_trailing_mult is not None
                    else (
                        self.catalyst_factor.trailing_tightness_mult
                        if self.catalyst_factor is not None
                        else None
                    )
                )
            if not self.catalyst_event_ids:
                self.catalyst_event_ids = self.strategy_assignment.catalyst_event_ids or (
                    self.catalyst_factor.active_event_ids if self.catalyst_factor else ()
                )
            if (
                self.auto_leverage_decision is None
                and self.strategy_assignment.opportunity_leverage is not None
            ):
                self.auto_leverage_decision = self.strategy_assignment.opportunity_leverage
        self.lossless_trailing_profile = (
            self.lossless_trailing_profile or "4_TIER_LOSSLESS_PROGRESSIVE"
        )
        if self.auto_leverage_decision is not None and self.conviction_score is None:
            self.conviction_score = (
                self.auto_leverage_decision.confidence_score * Decimal("100")
            ).quantize(Decimal("0.01"))
        self.calibrated_min_trailing_pct = _parse_calibrated_min_trailing_pct(
            self.calibrated_min_trailing_pct
        )
        if self.supervised_since_mono <= 0:
            self.supervised_since_mono = time.monotonic()
        if self.last_heartbeat_mono <= 0:
            self.last_heartbeat_mono = self.supervised_since_mono
        if not self.lifecycle_id:
            self.lifecycle_id = str(getattr(self.parent, "id", "") or self.client_id)
        entry_px = self._reference_entry_price()
        if self.peak_favorable_px <= Decimal("0") and entry_px is not None:
            self.peak_favorable_px = entry_px
        if entry_px is not None:
            self.lock_tier = max(
                int(self.lock_tier),
                _infer_lock_tier(entry_px, self.initial, self.stop, self.side),
            )
            if self.lock_tier >= 1:
                self.fast_sell_armed = True
        ref_px = entry_px if entry_px is not None else self.initial
        if ref_px > Decimal("0"):
            spec = self._trail_spec(self.entered_session, ref_px)
            if (
                self.non_noise_min_trail_pct <= Decimal("0")
                or self.calibrated_min_trailing_pct is not None
            ):
                self.non_noise_min_trail_pct = self._effective_non_noise_min_trail_pct(
                    self.entered_session, ref_px, spec
                )
            if not self.execution_mechanism:
                self.execution_mechanism = str(spec["execution_mechanism"])
            if not self.trailing_schedule:
                self.trailing_schedule = str(spec["trailing_schedule"])
        self._note_partial_first_fill()

    def _note_partial_first_fill(self) -> None:
        """Record first_fill_utc when partially_filled has filled_qty > 0 and no filled_at."""
        if self.first_fill_utc is not None:
            return
        status_txt = _enum_text(getattr(self.parent, "status", ""))
        if status_txt != "partially_filled":
            return
        if getattr(self.parent, "filled_at", None) is not None:
            return
        filled_d = _parse_finite_decimal(getattr(self.parent, "filled_qty", None))
        if filled_d is None or filled_d <= Decimal("0"):
            return
        raw_upd = getattr(self.parent, "updated_at", None)
        if isinstance(raw_upd, datetime) and raw_upd.tzinfo is not None:
            self.first_fill_utc = raw_upd.astimezone(UTC)
        elif isinstance(self.last_trade_ts, datetime) and self.last_trade_ts.tzinfo is not None:
            self.first_fill_utc = self.last_trade_ts.astimezone(UTC)
        else:
            self.first_fill_utc = datetime.now(UTC)

    def _filled_entry_price(self) -> Decimal | None:
        raw = getattr(self.parent, "filled_avg_price", None)
        if raw in (None, "", "0", 0):
            return None
        dec = Decimal(str(raw))
        return dec if dec.is_finite() and dec > Decimal("0") else None

    def _reference_entry_price(self) -> Decimal | None:
        """Trailing reference: the under-water adoption anchor when there is one, else the fill."""
        anchor = self.adoption_anchor_price
        if anchor is not None and anchor.is_finite() and anchor > Decimal("0"):
            return anchor
        return self._filled_entry_price()

    def _closed_qty(self) -> int | None:
        for obj in (self.parent, self.child):
            for attr in ("filled_qty", "qty"):
                raw = getattr(obj, attr, None)
                if raw in (None, "", "0", 0) or isinstance(raw, bool):
                    continue
                try:
                    val = int(Decimal(str(raw)))
                except (InvalidOperation, ValueError):
                    continue
                if val > 0:
                    return val
        return None

    def is_exit_in_profit(self, exit_price: Decimal | None = None) -> bool:
        """True when position closes in locked profit without an adverse below-entry cut."""
        if self.adverse_below_entry_cut or self.trigger_cause == "ADVERSE_BELOW_ENTRY_CUT":
            return False
        if self.lock_tier >= 1:
            return True
        entry_px = self._reference_entry_price()
        if entry_px is None or entry_px <= Decimal("0"):
            return False
        candidates: list[Decimal] = []
        if exit_price is not None and exit_price.is_finite() and exit_price > Decimal("0"):
            candidates.append(exit_price)
        child_fill = getattr(self.child, "filled_avg_price", None)
        parsed_child = _parse_positive_decimal(child_fill)
        if parsed_child is not None:
            candidates.append(parsed_child)
        if self.stop.is_finite() and self.stop > Decimal("0"):
            candidates.append(self.stop)
        for ref in candidates:
            if self.side == "LONG" and ref > entry_px:
                return True
            if self.side == "SHORT" and ref < entry_px:
                return True
        return False

    def _order_id_stem(self) -> str:
        """Lifecycle-unique stem of this guard's client order ids.

        The broker's own order id for an entry the harness sent; the adoption id (which ends in
        the lifecycle id) for an adopted position.
        """
        return str(getattr(self.parent, "id", "") or self.client_id)

    def _next_stop_client_id(self) -> str:
        """A fresh client order id for a standalone stop of this lifecycle (never reused)."""
        return f"{_HARNESS_STOP_PREFIX}{self._order_id_stem()}-{uuid4().hex[:8]}"

    def _reset_stop_attach_backoff(self) -> None:
        self.stop_attach_fault_count = 0
        self.next_stop_attach_mono = 0.0
        self.native_stop_crossed_price_backoff = False

    def _note_protection_fault(self, code: str, detail: object = "") -> None:
        """Record a protective failure on this guard; it never touches the entry fault."""
        self.protection_fault_code = code
        self.protection_fault_count += 1
        counters = self.lane.counters
        counters["protection_faults"] = counters.get("protection_faults", 0) + 1
        count = self.protection_fault_count
        if count > PROTECTION_FAULT_ALERT_COUNT and count % 60:
            return  # Already alerted; a standing fault is logged again once a minute at most.
        emit = LOG.error if protection_fault_alerts(code, count) else LOG.warning
        emit(
            "Protection fault %s on %s %s (consecutive=%d): %s",
            code,
            self.lane.account,
            self.symbol,
            self.protection_fault_count,
            detail,
        )

    def _clear_protection_fault(self) -> None:
        self.protection_fault_code = None
        self.protection_fault_count = 0
        self.exit_refusal_count = 0
        self.next_exit_attempt_mono = 0.0

    def price_age_secs(self, now_mono: float | None = None) -> float:
        """Seconds since this guard's price was last confirmed (since it began, if never)."""
        now = time.monotonic() if now_mono is None else now_mono
        return max(0.0, now - (self.last_price_mono or self.supervised_since_mono))

    def heartbeat_age_secs(self, now_mono: float | None = None) -> float:
        """Seconds since the supervisor last looked at this guard (a print or a reconcile)."""
        now = time.monotonic() if now_mono is None else now_mono
        return max(0.0, now - max(self.last_heartbeat_mono, self.last_price_mono))

    def _trail_spec(self, session: str, entry_px: Decimal) -> dict[str, Any]:
        return engine.compute_non_noise_min_trail_spec(
            symbol=self.symbol,
            entry_price=entry_px,
            side=self.side,
            session=session,
            natr_pct=self.natr,
            spread_bps=self.spread_bps,
            archetype=self.archetype,
            venue_profile=self.lane.venue_profile,
            catalyst_trailing_mult=self.catalyst_trailing_mult,
        )

    def _effective_non_noise_min_trail_pct(
        self, session: str, entry_px: Decimal, trail_spec: Mapping[str, Any]
    ) -> Decimal:
        """Apply calibrated per-symbol min_trailing_pct bounded by Rule-612 & noise floors."""
        calibrated = (
            self.strategy_assignment.min_trailing_pct
            if self.strategy_assignment is not None
            else self.calibrated_min_trailing_pct
        )
        if calibrated is not None and calibrated > Decimal("0") and entry_px > Decimal("0"):
            return compute_symbol_min_trailing_pct(
                price=entry_px,
                natr_pct=self.natr,
                session=session,
                spread_bps=self.spread_bps,
                calibrated_min_trailing_pct=calibrated,
                symbol=self.symbol,
                side=self.side,
                archetype=self.archetype,
                venue_profile=self.lane.venue_profile,
            )
        return Decimal(str(trail_spec["non_noise_min_trail_pct"]))

    def is_rapid_reentry_ready(self, now_utc: datetime | None = None) -> bool:
        if not _lane_daily_breaker_allows_entry(self.lane):
            return False
        if (self.lane.rate_budget.max_rpm - self.lane.rate_budget.exit_reserve_rpm) <= 0:
            return False
        if self.reentry_eligible_after_utc is None:
            return True
        now = now_utc or datetime.now(UTC)
        try:
            eligible_at = datetime.fromisoformat(self.reentry_eligible_after_utc)
        except ValueError:
            return False
        return now >= eligible_at

    def _record_reverse_candidate(
        self,
        trigger_px: Decimal,
        session: str,
        trail_spec: dict[str, Any],
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        sym = self.symbol.strip().upper()
        fallback_inv = SINGLE_STOCK_INVERSE_ETF_MAP.get(
            sym, "SOXS" if sym in _SEMI_SECTOR_SYMBOLS else "SQQQ"
        )
        if self.side == "LONG":
            if session == "OVERNIGHT" and self.lane.venue_profile.startswith("ALPACA"):
                reverse_symbol = fallback_inv
                reverse_side: risk.Side = "LONG"
                reverse_origin = f"INVERSE_HEDGE_{fallback_inv}"
            else:
                reverse_symbol = sym
                reverse_side = "SHORT"
                reverse_origin = "DIRECT_SHORT_ETB"
        else:
            reverse_symbol = sym
            reverse_side = "LONG"
            reverse_origin = "DIRECT_LONG_REVERSAL"
        eff_nn_pct = self._effective_non_noise_min_trail_pct(
            session, self._filled_entry_price() or self.initial, trail_spec
        )
        cand: dict[str, Any] = {
            "source_symbol": sym,
            "source_side": self.side,
            "reverse_symbol": reverse_symbol,
            "reverse_side": reverse_side,
            "reverse_origin": reverse_origin,
            "fallback_inverse_symbol": fallback_inv,
            "policy": str(trail_spec["auto_reverse_policy"]),
            "session": session,
            "peak_favorable_px": float(self.peak_favorable_px),
            "trigger_px": float(trigger_px),
            "non_noise_min_trail_pct": float(eff_nn_pct),
            "venue_profile": self.lane.venue_profile,
            "armed_at_utc": (now_utc or datetime.now(UTC)).isoformat(),
            "flatten_first": True,
            # From the lane's environment (its account), never a constant: tier 3 exists on live.
            "paper_only": self.lane.environment == "PAPER",
            "live_execution_enabled": (
                self.lane.environment == "LIVE" and self.lane.live_execution_enabled is True
            ),
        }
        self.reverse_candidate = cand
        return cand

    def flatten_first_climax_reverse(
        self,
        price: Decimal,
        session: str,
        *,
        now_utc: datetime | None = None,
    ) -> dict[str, Any]:
        """Trigger flatten-first peak-climax reverse and stage the opposite-leg candidate."""
        cand = self._arm_climax_reverse(price, session, now_utc=now_utc)
        self.on_price(price, session)
        return cand

    def _arm_climax_reverse(
        self, price: Decimal, session: str, *, now_utc: datetime | None
    ) -> dict[str, Any]:
        now = now_utc or datetime.now(UTC)
        entry_px = self._reference_entry_price() or self.initial
        trail_spec = self._trail_spec(session, entry_px)
        self.peak_reverse_armed = True
        self.reverse_flatten = True
        self.regime_flip_flatten = False  # the climax owns this flatten: a regime revert keeps it
        cand = self._record_reverse_candidate(price, session, trail_spec, now_utc=now)
        self.reentry_eligible_after_utc = (
            now
            + timedelta(
                seconds=_lane_reentry_cooldown_secs(
                    self.lane,
                    exit_in_profit=self.is_exit_in_profit(price),
                    qty=self._closed_qty(),
                )
            )
        ).isoformat()
        return cand

    def _reconcile_state_payload(self) -> str | None:
        if (
            self.reconcile_reverse_decision is None
            and self.reverse_candidate is None
            and self.reconcile_context is None
            and not self.reverse_flatten
            and not self.peak_reverse_armed
            and not self.deferred_residual_exit
        ):
            return None
        payload: dict[str, Any] = {
            "reconcile_reverse_decision": self.reconcile_reverse_decision,
            "reverse_candidate": self.reverse_candidate,
            "reverse_flatten": bool(self.reverse_flatten),
            "peak_reverse_armed": bool(self.peak_reverse_armed),
            "reconcile_context": self.reconcile_context,
        }
        if self.deferred_residual_exit:
            payload["deferred_residual_exit"] = True
            payload["deferred_residual_allow_nonstop_release"] = bool(
                self.deferred_residual_allow_nonstop_release
            )
            if self.deferred_residual_breach_id is not None:
                payload["deferred_residual_breach_id"] = self.deferred_residual_breach_id
            if self.deferred_residual_breach_price is not None:
                payload["deferred_residual_breach_price"] = str(self.deferred_residual_breach_price)
            if self.protection_fault_code:
                payload["protection_fault_code"] = self.protection_fault_code
        return json.dumps(payload, default=str)

    def _apply_reconcile_state_payload(self, raw: Any) -> None:
        if not raw or not isinstance(raw, str):
            return
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError, json.JSONDecodeError):
            return
        if not isinstance(parsed, Mapping):
            return
        rev_dec = parsed.get("reconcile_reverse_decision")
        if self.reconcile_reverse_decision is None and isinstance(rev_dec, Mapping):
            self.reconcile_reverse_decision = dict(rev_dec)
        rev_cand = parsed.get("reverse_candidate")
        if self.reverse_candidate is None and isinstance(rev_cand, Mapping):
            self.reverse_candidate = dict(rev_cand)
        rev_ctx = parsed.get("reconcile_context")
        if self.reconcile_context is None and isinstance(rev_ctx, Mapping):
            self.reconcile_context = dict(rev_ctx)
        self.reverse_flatten = bool(self.reverse_flatten or parsed.get("reverse_flatten"))
        self.peak_reverse_armed = bool(self.peak_reverse_armed or parsed.get("peak_reverse_armed"))
        if parsed.get("deferred_residual_exit"):
            self.deferred_residual_exit = True
            if "deferred_residual_allow_nonstop_release" in parsed:
                self.deferred_residual_allow_nonstop_release = bool(
                    parsed.get("deferred_residual_allow_nonstop_release")
                )
            if self.deferred_residual_breach_id is None and parsed.get(
                "deferred_residual_breach_id"
            ):
                self.deferred_residual_breach_id = str(parsed["deferred_residual_breach_id"])
            if self.deferred_residual_breach_price is None:
                raw_bp = runner._positive_decimal(parsed.get("deferred_residual_breach_price"))
                if raw_bp is not None:
                    self.deferred_residual_breach_price = raw_bp
            raw_fault = parsed.get("protection_fault_code")
            if self.protection_fault_code is None and isinstance(raw_fault, str) and raw_fault:
                self.protection_fault_code = raw_fault
                self.protection_fault_count = max(1, int(self.protection_fault_count))

    def _build_extreme_volume_reconcile_input(
        self,
        price: Decimal,
        session: str,
        *,
        unprotected_shares_count: int = 0,
    ) -> conviction.ExtremeVolumeReconcileInput | None:
        ctx = self.reconcile_context
        if not isinstance(ctx, Mapping):
            return None
        raw_reconcile = ctx.get("reconcile_level_px")
        if raw_reconcile is None:
            return None

        def _dec_or(val: Any, default: Decimal) -> Decimal:
            if val is None or isinstance(val, bool) or val == "":
                return default
            try:
                parsed = Decimal(str(val).strip())
            except (InvalidOperation, ValueError):
                return default
            return parsed if parsed.is_finite() else default

        reconcile_px = _dec_or(raw_reconcile, Decimal("0"))
        if reconcile_px <= Decimal("0"):
            return None
        entry_ref = self._reference_entry_price() or self.initial
        vwap_px = _dec_or(ctx.get("vwap_price"), entry_ref if entry_ref > Decimal("0") else price)
        if vwap_px <= Decimal("0"):
            vwap_px = price
        sess_norm = str(session).strip().upper()
        sess_lit: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT", "CLOSED"]
        if sess_norm == "PRE_MARKET":
            sess_lit = "PRE_MARKET"
        elif sess_norm == "AFTER_HOURS":
            sess_lit = "AFTER_HOURS"
        elif sess_norm == "OVERNIGHT":
            sess_lit = "OVERNIGHT"
        elif sess_norm == "CLOSED":
            sess_lit = "CLOSED"
        else:
            sess_lit = "RTH"

        natr_clamped = min(Decimal("0.50"), max(Decimal("0.0001"), self.natr))
        fav_r = _dec_or(ctx.get("favorable_r_multiple"), Decimal("0"))
        if ctx.get("favorable_r_multiple") is None and entry_ref > Decimal("0"):
            leg_risk = max(risk.tick_size_for(entry_ref), abs(entry_ref - self.initial))
            fav_px = self.peak_favorable_px if self.peak_favorable_px > Decimal("0") else price
            fav_gain = (fav_px - entry_ref) if self.side == "LONG" else (entry_ref - fav_px)
            fav_r = fav_gain / leg_risk

        vwap_ext = _dec_or(ctx.get("vwap_extension_natr"), Decimal("0"))
        if ctx.get("vwap_extension_natr") is None and vwap_px > Decimal("0"):
            vwap_ext = abs(price - vwap_px) / max(Decimal("0.0001"), vwap_px * natr_clamped)

        etb_flag = bool(ctx.get("etb_available", False))
        eff_unprot = max(
            0, int(unprotected_shares_count), int(ctx.get("unprotected_shares_count") or 0)
        )
        raw_risk_pct = _dec_or(self.lane.profile.get("risk_per_trade_pct"), Decimal("0.0050"))
        eff_risk_pct = min(Decimal("0.0150"), max(Decimal("0.0001"), raw_risk_pct))
        raw_notional = _dec_or(self.lane.profile.get("max_notional_pct"), Decimal("0.50"))
        eff_notional = min(Decimal("1.00"), max(Decimal("0.0001"), raw_notional))
        eq_usd = (
            self.lane.start_equity if self.lane.start_equity > Decimal("0") else Decimal("100000")
        )
        return conviction.ExtremeVolumeReconcileInput(
            symbol=self.symbol.strip().upper(),
            position_side=self.side,
            session=sess_lit,
            current_price=price,
            vwap_price=vwap_px,
            reconcile_level_px=reconcile_px,
            natr_pct=natr_clamped,
            favorable_r_multiple=fav_r,
            vwap_extension_natr=vwap_ext,
            climax_bar_vol_ratio=max(
                Decimal("0"), _dec_or(ctx.get("climax_bar_vol_ratio"), Decimal("0"))
            ),
            tod_rvol=max(Decimal("0"), _dec_or(ctx.get("tod_rvol"), Decimal("0"))),
            climax_vol_zscore=_dec_or(ctx.get("climax_vol_zscore"), Decimal("0")),
            rejection_wick_ratio=min(
                Decimal("1"),
                max(Decimal("0"), _dec_or(ctx.get("rejection_wick_ratio"), Decimal("0"))),
            ),
            failed_continuation=bool(ctx.get("failed_continuation", False)),
            at_session_extreme=bool(ctx.get("at_session_extreme", False)),
            n_reconcile_events=max(0, int(ctx.get("n_reconcile_events") or 0)),
            reconcile_reversal_hit_rate=min(
                Decimal("1"),
                max(Decimal("0"), _dec_or(ctx.get("reconcile_reversal_hit_rate"), Decimal("0.45"))),
            ),
            etb_available=etb_flag,
            equity_usd=eq_usd,
            risk_per_trade_pct=eff_risk_pct,
            max_notional_pct=eff_notional,
            unprotected_shares_count=eff_unprot,
        )

    def maybe_trigger_extreme_volume_reconcile_reverse(
        self,
        req: conviction.ExtremeVolumeReconcileInput,
        *,
        now_utc: datetime | None = None,
        drawdown_breaker: risk.DailyDrawdownBreaker | None = None,
        rate_budget: risk.ProtectiveExitRateBudget | None = None,
        now_s: float = 0.0,
    ) -> tuple[bool, conviction.ExtremeVolumeReconcileDecision, dict[str, Any] | None]:
        """Evaluate climax reconcile reversal; arm flatten-first reverse only when confirmed."""
        guard_sym = self.symbol.strip().upper()
        if req.symbol != guard_sym or req.position_side != self.side:
            raise ValueError(
                f"ExtremeVolumeReconcileInput ({req.symbol}/{req.position_side}) does not match "
                f"Guard ({guard_sym}/{self.side})"
            )
        paper_breaker_override = (
            drawdown_breaker is not None
            and not drawdown_breaker.allow_entry()
            and self.lane.paper_breaker_record_only
            and not self.lane._account_entries_gated
        )
        if paper_breaker_override:
            LOG.warning(
                "PAPER daily drawdown breaker tripped (record-only); permitting reconcile "
                "reverse evaluation for %s %s on %s",
                guard_sym,
                self.side,
                self.lane.account,
            )
        decision = conviction.evaluate_extreme_volume_reconcile_reverse(
            req,
            drawdown_breaker=None if paper_breaker_override else drawdown_breaker,
            rate_budget=rate_budget,
            now_s=now_s,
        )
        if not (decision.should_reverse and decision.flatten_first):
            return False, decision, None
        # A qualifying signal (including a scanner refresh) cannot reverse an unfilled order.
        if Decimal(str(getattr(self.parent, "filled_qty", None) or "0")) <= 0:
            return False, decision, None

        cand = self._arm_climax_reverse(req.current_price, req.session, now_utc=now_utc)
        if decision.route_type == "INVERSE_HEDGE_ETF":
            rev_origin = f"INVERSE_HEDGE_{decision.resolved_symbol}"
        elif decision.route_type == "DIRECT_SHORT_ETB":
            rev_origin = "DIRECT_SHORT_ETB"
        else:
            rev_origin = "DIRECT_LONG_REVERSAL"

        reconcile_meta: dict[str, Any] = {
            "symbol": decision.symbol,
            "position_side": decision.position_side,
            "target_side": decision.target_side,
            "execution_side": decision.execution_side,
            "resolved_symbol": decision.resolved_symbol,
            "reconcile_level_px": float(req.reconcile_level_px),
            "reconcile_confidence": float(decision.reconcile_confidence),
            "shrunk_reconcile_hit_rate": float(decision.shrunk_reconcile_hit_rate),
            "high_conviction_climax": bool(decision.high_conviction_climax),
            "reverse_route": decision.route_type,
            "reverse_origin": rev_origin,
            "reverse_stop_price": float(decision.rule_612_stop_price),
            "reverse_stop_distance_pct": float(decision.rule_612_stop_distance_pct),
            "reverse_trailing_policy": decision.reverse_trailing_policy,
            "flatten_first": True,
            "unprotected_shares_count": 0,
            "paper_only": bool(cand.get("paper_only", self.lane.environment == "PAPER")),
            "live_execution_enabled": bool(cand.get("live_execution_enabled", False)),
            "taken_under_paper_breaker_override": paper_breaker_override,
            "reasons": list(decision.reasons),
        }
        enriched = dict(cand)
        enriched["reverse_symbol"] = decision.resolved_symbol
        enriched["reverse_side"] = decision.execution_side
        enriched["reverse_origin"] = rev_origin
        enriched["unprotected_shares_count"] = 0
        enriched["reconcile_reverse_decision"] = reconcile_meta
        self.reverse_candidate = enriched
        self.reconcile_reverse_decision = dict(reconcile_meta)
        # Write the opposite-leg intent before the exit can reach the broker. It is
        # not dispatchable until restore/reconcile confirms the source lifecycle is flat.
        staged = PendingReverseCandidate(
            source_symbol=self.symbol,
            source_side=self.side,
            source_client_id=self.client_id,
            reverse_symbol=decision.resolved_symbol,
            reverse_side=decision.execution_side,
            reverse_origin=rev_origin,
            fallback_inverse_symbol=enriched["fallback_inverse_symbol"],
            session=req.session,
            natr_pct=self.natr,
            spread_bps=self.spread_bps,
            trigger_px=req.current_price,
            armed_at_utc=enriched["armed_at_utc"],
            enqueued_at_utc=enriched["armed_at_utc"],
            preferred_account=self.lane.account,
            journal_account=self.lane.account,
            paper_only=self.lane.environment == "PAPER",
            live_execution_enabled=self.lane.live_execution_enabled,
            entry_authority=self.entry_authority,
            reconcile_reverse_decision=reconcile_meta,
            calibrated_min_trailing_pct=self.calibrated_min_trailing_pct
            if decision.resolved_symbol == self.symbol
            else None,
            early_second_stage=self.early_second_stage,
            mtf_sync_score=self.mtf_sync_score,
            archetype=self.strategy_assignment.archetype if self.strategy_assignment else "",
        )
        if self.lane.environment == "LIVE" and self.entry_authority == "OPERATOR_CONFIRMED":
            staged = replace(
                staged,
                reverse_origin=_format_live_reverse_origin(
                    rev_origin,
                    source_origin=self.entry_origin,
                    is_micro_live_rev=is_micro_live_origin(self.entry_origin),
                    is_conf_scaled_live_rev=is_confidence_scaled_live_origin(self.entry_origin),
                ),
            )
        self.save(reverse_intent=staged)
        self.on_price(req.current_price, req.session)
        return True, decision, dict(enriched)

    def evaluate_live_climax_reconcile_from_row(
        self,
        row: Mapping[str, Any],
        *,
        current_price: Decimal,
        session: str,
        now_utc: datetime | None = None,
    ) -> dict[str, Any] | None:
        """Evaluate climax-volume reconcile reversal from a mover/bar row; None if not armed."""
        if not isinstance(row, Mapping):
            return None
        if (
            self.triggered
            or self.reverse_flatten
            or self.lifecycle_closed
            or self.regt_trim_target_qty is not None
        ):
            return None
        guard_sym = self.symbol.strip().upper()
        row_sym = str(row.get("symbol") or guard_sym).strip().upper()
        if row_sym != guard_sym:
            return None
        if not current_price.is_finite() or current_price <= Decimal("0"):
            return None
        sess_u = str(session or "RTH").strip().upper()
        if sess_u not in {"PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"}:
            return None
        sess_lit: Literal["PRE_MARKET", "RTH", "AFTER_HOURS", "OVERNIGHT"] = sess_u  # type: ignore[assignment]

        raw_tech = row.get("technicals")
        tech: Mapping[str, Any] = raw_tech if isinstance(raw_tech, Mapping) else {}
        raw_hc = row.get("historical_context")
        hist_ctx: Mapping[str, Any] = raw_hc if isinstance(raw_hc, Mapping) else {}

        bvr = _parse_finite_decimal(
            row.get("climax_bar_vol_ratio")
            if row.get("climax_bar_vol_ratio") is not None
            else row.get("bar_vol_ratio")
        )
        wick_raw = (
            row.get("rejection_wick_ratio")
            if row.get("rejection_wick_ratio") is not None
            else (
                row.get("upper_wick_ratio") if self.side == "LONG" else row.get("lower_wick_ratio")
            )
        )
        wick = _parse_finite_decimal(wick_raw)
        if bvr is None or bvr < Decimal("0") or wick is None:
            return None
        wick = min(Decimal("1"), max(Decimal("0"), wick))

        vwap_px = (
            _parse_positive_decimal(row.get("vwap_price"))
            or _parse_positive_decimal(row.get("vwap"))
            or _parse_positive_decimal(row.get("avwap_price"))
            or _parse_positive_decimal(row.get("avwap_trigger_price"))
            or _parse_positive_decimal(tech.get("vwap"))
        )
        reconcile_px = (
            _parse_positive_decimal(row.get("reconcile_level_px"))
            or _parse_positive_decimal(row.get("reconcile_level"))
            or _parse_positive_decimal(row.get("reversal_trigger_price"))
            or _parse_positive_decimal(tech.get("ema5_1m"))
        )
        if vwap_px is None or reconcile_px is None:
            return None

        natr_raw = _parse_positive_decimal(row.get("natr_pct")) or self.natr
        natr_val = min(Decimal("0.50"), max(Decimal("0.0001"), natr_raw))

        fav_r = _parse_finite_decimal(row.get("favorable_r_multiple"))
        if fav_r is None:
            entry_px = self._reference_entry_price()
            risk_per_share = (
                abs(entry_px - self.initial)
                if entry_px is not None and entry_px > Decimal("0")
                else Decimal("0")
            )
            if entry_px is not None and risk_per_share > Decimal("0"):
                fav_move = (
                    (current_price - entry_px)
                    if self.side == "LONG"
                    else (entry_px - current_price)
                )
                fav_r = fav_move / risk_per_share
            else:
                fav_r = Decimal("0")

        vwap_ext = _parse_finite_decimal(row.get("vwap_extension_natr"))
        if vwap_ext is None:
            denom = vwap_px * natr_val
            vwap_ext = (
                abs(current_price - vwap_px) / denom if denom > Decimal("0") else Decimal("0")
            )

        tod_rvol = max(
            Decimal("0"),
            _parse_finite_decimal(
                row.get("tod_rvol")
                if row.get("tod_rvol") is not None
                else (
                    row.get("rvol_normalized")
                    if row.get("rvol_normalized") is not None
                    else row.get("rvol")
                )
            )
            or Decimal("0"),
        )
        vol_z = _parse_finite_decimal(
            row.get("climax_vol_zscore")
            if row.get("climax_vol_zscore") is not None
            else row.get("vol_zscore")
        ) or Decimal("0")

        if "failed_continuation" in row:
            failed_cont = bool(row.get("failed_continuation"))
        elif self.side == "LONG":
            failed_cont = bool(row.get("peak_confirmed"))
        else:
            failed_cont = bool(row.get("oversold_climax_confirmed"))

        n_rec_raw = _parse_finite_decimal(
            row.get("n_reconcile_events")
            if row.get("n_reconcile_events") is not None
            else (
                hist_ctx.get("n_reconcile_events")
                if hist_ctx.get("n_reconcile_events") is not None
                else hist_ctx.get("climax_reverse_events")
            )
        )
        n_rec = max(0, int(n_rec_raw)) if n_rec_raw is not None else 0

        rec_hit_raw = (
            _parse_finite_decimal(row.get("reconcile_reversal_hit_rate"))
            or _parse_finite_decimal(hist_ctx.get("reconcile_reversal_hit_rate"))
            or _parse_finite_decimal(hist_ctx.get("climax_reverse_win_1r"))
        )
        rec_hit = (
            min(Decimal("1"), max(Decimal("0"), rec_hit_raw))
            if rec_hit_raw is not None
            else Decimal("0.45")
        )

        unprotected = 0
        raw_unprot = _parse_finite_decimal(row.get("unprotected_shares_count"))
        if raw_unprot is not None:
            unprotected = max(0, int(raw_unprot))
        elif self.protection_fault_code and sess_lit == "RTH" and self.child is None:
            unprotected = 1

        etb_avail = bool(row.get("etb_available") or row.get("easy_to_borrow"))
        eq_usd = (
            self.lane.start_equity if self.lane.start_equity > Decimal("0") else Decimal("100000")
        )
        prewall_cutoff = str(
            row.get("prewall_cutoff_date")
            or hist_ctx.get("prewall_cutoff_date")
            or hist_ctx.get("prewall_cutoff_iso")
            or conviction.PREWALL_CUTOFF_ISO
        ).strip()
        raw_as_of = (
            row.get("as_of_ns") if row.get("as_of_ns") is not None else hist_ctx.get("as_of_ns")
        )
        as_of_ns = (
            int(raw_as_of)
            if isinstance(raw_as_of, int) and not isinstance(raw_as_of, bool) and raw_as_of > 0
            else None
        )

        req = conviction.ExtremeVolumeReconcileInput(
            symbol=guard_sym,
            position_side=self.side,
            session=sess_lit,
            current_price=current_price,
            vwap_price=vwap_px,
            reconcile_level_px=reconcile_px,
            natr_pct=natr_val,
            favorable_r_multiple=fav_r,
            vwap_extension_natr=vwap_ext,
            climax_bar_vol_ratio=bvr,
            tod_rvol=tod_rvol,
            climax_vol_zscore=vol_z,
            rejection_wick_ratio=wick,
            failed_continuation=failed_cont,
            at_session_extreme=bool(row.get("at_session_extreme", False)),
            n_reconcile_events=n_rec,
            reconcile_reversal_hit_rate=rec_hit,
            etb_available=etb_avail,
            equity_usd=eq_usd,
            unprotected_shares_count=unprotected,
            prewall_cutoff_date=prewall_cutoff,
            as_of_ns=as_of_ns,
        )
        now = now_utc or datetime.now(UTC)
        triggered, _decision, cand = self.maybe_trigger_extreme_volume_reconcile_reverse(
            req,
            now_utc=now,
            drawdown_breaker=self.lane.breaker,
            rate_budget=None,
            now_s=now.timestamp(),
        )
        if not triggered or cand is None:
            return None
        return cand

    def to_position_snapshot(self, session: str) -> dict[str, Any]:
        """Serialize active trailed Paper Farm guard for TV cockpit & FINOS/OpenBB sync."""
        sched_name, schedule = engine.select_pooled_trailing_schedule(self.natr)
        prof = engine.get_session_protection_profile(session, schedule)
        filled_qty_raw = getattr(self.parent, "filled_qty", None) or "0"
        entry_dec = self._filled_entry_price()
        entry_px = float(entry_dec) if entry_dec is not None else None
        ref_dec = self._reference_entry_price()
        eff_ref = ref_dec if ref_dec is not None else self.initial
        trail_spec = self._trail_spec(session, eff_ref)
        eff_nn_pct = self._effective_non_noise_min_trail_pct(session, eff_ref, trail_spec)
        nn_pct = (
            eff_nn_pct
            if self.calibrated_min_trailing_pct is not None
            else (
                self.non_noise_min_trail_pct
                if self.non_noise_min_trail_pct > Decimal("0")
                else eff_nn_pct
            )
        )
        eff_lock_tier = max(
            int(self.lock_tier),
            _infer_lock_tier(ref_dec, self.initial, self.stop, self.side),
        )
        exec_mech = str(trail_spec["execution_mechanism"])
        broker_exit = str(trail_spec["broker_exit_order"])
        raw_child_id = str(getattr(self.child, "id", "") or "").strip()
        broker_stop_order_id = (
            raw_child_id if (raw_child_id and not raw_child_id.startswith("adopted-")) else None
        )
        broker_stop_resting = broker_stop_order_id is not None
        if session == "CLOSED" and not broker_stop_resting:
            exec_mech = "SESSION_CLOSED_SUPERVISED_PENDING_RTH_STOP"
            broker_exit = "PENDING_NEXT_SESSION_STOP_OR_COLLARED_EXIT"
        raw_parent_id = str(getattr(self.parent, "id", "") or "").strip()
        is_synthetic_id = self._synthetic_parent or raw_parent_id.startswith("adopted-")
        effective_broker_order_id: str | None = (
            broker_stop_order_id if is_synthetic_id else (raw_parent_id or None)
        )
        reverse_trigger_px: float | None = None
        if self.reverse_candidate and self.reverse_candidate.get("trigger_px") is not None:
            reverse_trigger_px = float(Decimal(str(self.reverse_candidate["trigger_px"])))
        elif entry_px is not None:
            climax_pct = Decimal(str(trail_spec["peak_climax_reverse_trigger_pct"]))
            entry_d = Decimal(str(entry_px))
            raw_rev = (
                entry_d * (Decimal("1") + climax_pct)
                if self.side == "LONG"
                else entry_d * (Decimal("1") - climax_pct)
            )
            reverse_trigger_px = float(
                risk.quantize_rule_612(
                    max(risk.TICK_SUB_DOLLAR, raw_rev), side=self.side, is_stop=False
                )
            )
        eff_opp_lev = self.auto_leverage_decision or (
            self.strategy_assignment.opportunity_leverage
            if self.strategy_assignment is not None
            else None
        )
        opp_lev_fields: dict[str, Any] = {}
        if eff_opp_lev is not None:
            opp_lev_fields = {
                "auto_leverage_tier": eff_opp_lev.tier,
                "max_permitted_leverage": float(eff_opp_lev.max_permitted_leverage),
                "symbol_quality_score": float(eff_opp_lev.symbol_quality_score),
                "confidence_score": float(eff_opp_lev.confidence_score),
            }
        return {
            "symbol": self.symbol,
            "account": self.lane.account,
            "lane_id": self.lane.profile["lane_id"],
            **(
                {
                    "strategy_assignment": self.strategy_assignment.model_dump(mode="json")
                    if self.strategy_assignment
                    else {"account": self.lane.account, "lane_id": self.lane.profile["lane_id"]},
                    "auto_leverage": (
                        eff_opp_lev.model_dump(mode="json")
                        if eff_opp_lev is not None
                        else (
                            self.strategy_assignment.auto_leverage.model_dump(mode="json")
                            if self.strategy_assignment and self.strategy_assignment.auto_leverage
                            else None
                        )
                    ),
                    "opportunity_leverage": (
                        eff_opp_lev.model_dump(mode="json") if eff_opp_lev is not None else None
                    ),
                }
                if self.lane.environment == "PAPER"
                else {}
            ),
            "lossless_trailing_profile": (
                self.lossless_trailing_profile or "4_TIER_LOSSLESS_PROGRESSIVE"
            ),
            "early_second_stage": self.early_second_stage,
            "mtf_sync_score": (
                float(self.mtf_sync_score) if self.mtf_sync_score is not None else None
            ),
            **opp_lev_fields,
            "venue_profile": self.lane.venue_profile,
            "side": self.side,
            "qty": float(Decimal(str(filled_qty_raw))),
            "entry_price": entry_px,
            "initial_stop": float(self.initial),
            "active_stop": float(self.stop),
            "natr_pct": float(self.natr),
            "entered_session": self.entered_session,
            "active_session": session,
            "trailing_schedule": self.trailing_schedule or sched_name,
            "lock_tier": eff_lock_tier,
            "order_mode": prof.order_mode,
            "collar_bps": float(prof.limit_collar_bps),
            "outside_rth": bool(prof.outside_rth),
            "exit_triggered": bool(self.triggered),
            "exit_repeg_count": int(self.exit_repeg_count),
            "last_exit_repeg_reason": self.last_exit_repeg_reason,
            "reverse_flatten": bool(self.reverse_flatten),
            "adopted_external": bool(self.adopted_external),
            "auto_adopted_by_engine": True,
            "archetype": self.archetype,
            "min_trailing_pct": float(nn_pct),
            "non_noise_min_trail_pct": float(nn_pct),
            "calibrated_min_trailing_pct": (
                float(self.calibrated_min_trailing_pct)
                if self.calibrated_min_trailing_pct is not None
                else None
            ),
            "adaptive_breakeven_trigger_pct": float(trail_spec["adaptive_breakeven_trigger_pct"]),
            "ultra_liquid_tier": bool(trail_spec["ultra_liquid_tier"]),
            "fast_sell_non_noise_reversal_pct": float(nn_pct),
            "peak_climax_reverse_trigger_pct": float(trail_spec["peak_climax_reverse_trigger_pct"]),
            "auto_reverse_policy": str(trail_spec["auto_reverse_policy"]),
            "execution_mechanism": exec_mech,
            "broker_exit_order": broker_exit,
            "broker_stop_resting": broker_stop_resting,
            "broker_stop_order_id": broker_stop_order_id,
            "peak_favorable_px": (
                float(self.peak_favorable_px) if self.peak_favorable_px > Decimal("0") else entry_px
            ),
            "fast_sell_armed": bool(self.fast_sell_armed),
            "peak_reverse_armed": bool(self.peak_reverse_armed),
            "reverse_trigger_px": reverse_trigger_px,
            "reverse_candidate": dict(self.reverse_candidate) if self.reverse_candidate else None,
            "reconcile_reverse_decision": (
                dict(self.reconcile_reverse_decision)
                if self.reconcile_reverse_decision is not None
                else None
            ),
            "reentry_eligible_after_utc": self.reentry_eligible_after_utc,
            "rapid_reentry_cooldown_until": self.reentry_eligible_after_utc,
            "rapid_reentry_ready": self.is_rapid_reentry_ready(),
            "rapid_reentry_rpm_budget": int(
                self.lane.rate_budget.max_rpm - self.lane.rate_budget.exit_reserve_rpm
            ),
            "client_order_id": self.client_id,
            "broker_order_id": effective_broker_order_id,
            "lifecycle_id": self.lifecycle_id,
            "adoption_anchor_price": (
                float(self.adoption_anchor_price)
                if self.adoption_anchor_price is not None
                else None
            ),
            "unprotected_fractional_qty": float(self.fractional_remainder),
            "protection_fault_code": self.protection_fault_code,
            "protection_fault_count": int(self.protection_fault_count),
            "price_age_secs": round(self.price_age_secs(), 3),
            "last_price_source": self.last_price_source,
            "data_stale": bool(
                session != "CLOSED" and self.price_age_secs() > GUARD_DATA_STALE_SECS
            ),
            "last_trade_utc": (
                self.last_trade_ts.isoformat() if self.last_trade_ts is not None else None
            ),
            "regime_flip_generations": int(self.regime_flip_generations),
            "regime_flip_flatten": bool(self.regime_flip_flatten),
            "entry_origin": self.entry_origin,
            "entry_authority": self.entry_authority,
            "confidence_tier": self.confidence_tier,
            "symbol_quality_tier": self.symbol_quality_tier,
            "decisive_confidence_score": (
                float(self.decisive_confidence_score)
                if self.decisive_confidence_score is not None
                else None
            ),
            "early_stage_opportunity": bool(self.early_stage_opportunity),
            "catalyst_factor_applied": bool(
                (self.strategy_assignment and self.strategy_assignment.catalyst_factor_applied)
                or self.catalyst_trailing_mult is not None
                or bool(self.catalyst_event_ids)
            ),
            "catalyst_event_ids": list(self.catalyst_event_ids),
            "catalyst_leverage_cap": (
                float(self.strategy_assignment.catalyst_leverage_cap)
                if self.strategy_assignment
                and self.strategy_assignment.catalyst_leverage_cap is not None
                else None
            ),
            "catalyst_trailing_mult": (
                float(self.catalyst_trailing_mult)
                if self.catalyst_trailing_mult is not None
                else None
            ),
            "adverse_below_entry_cut": bool(self.adverse_below_entry_cut),
            "adverse_below_entry_ticks": int(self.adverse_below_entry_ticks),
            **self.adverse_cut_attribution(),
        }

    def save(self, *, reverse_intent: PendingReverseCandidate | None = None) -> None:
        reconcile_json = self._reconcile_state_payload()
        with open_bounded_duckdb(self.lane.duckdb_path) as db:
            _ensure_entry_decisions_table(db)
            if reverse_intent is not None:
                # One durable write: even a broker stop filling during arming cannot
                # expose a saved guard without its post-exit candidate.
                row = db.execute(
                    "UPDATE paper_entry_decisions SET active_stop=?,exit_triggered=?,"
                    "reconcile_reverse_state=?,reverse_queue_state=? WHERE client_order_id=? "
                    "RETURNING client_order_id",
                    [
                        self.stop,
                        self.triggered,
                        reconcile_json,
                        _REVERSE_QUEUE.dump_json(reverse_intent).decode(),
                        self.client_id,
                    ],
                ).fetchone()
                if row is None:
                    raise RuntimeError(f"Missing reverse source lifecycle: {self.client_id}")
                self._persist_adverse_cut_attribution(db)
                return
            db.execute(
                "UPDATE paper_entry_decisions SET active_stop=?,exit_triggered=?,"
                "reconcile_reverse_state=? WHERE client_order_id=?",
                (self.stop, self.triggered, reconcile_json, self.client_id),
            )
            self._persist_adverse_cut_attribution(db)

    def _persist_adverse_cut_attribution(self, db: Any) -> None:
        """Write the §3.1 cut attribution onto this lifecycle's row once a cut has latched."""
        if not self.adverse_cut_mode:
            return
        db.execute(
            "UPDATE paper_entry_decisions SET adverse_cut_mode=?,adverse_cut_tolerance_bps=?,"
            "adverse_cut_entry_px=?,adverse_cut_trigger_px=?,adverse_cut_excursion_bps=?,"
            "adverse_cut_elapsed_secs=? WHERE client_order_id=?",
            (
                self.adverse_cut_mode,
                self.adverse_cut_tolerance_bps,
                self.adverse_cut_entry_px,
                self.adverse_cut_trigger_px,
                self.adverse_cut_excursion_bps,
                self.adverse_cut_elapsed_secs,
                self.client_id,
            ),
        )

    def _sync_supervised_stop_floor(
        self,
        session: str,
        collar_pct: Decimal,
        *,
        profile: engine.SessionProtectionProfile | None = None,
    ) -> None:
        parent_id = str(getattr(self.parent, "id", "") or self.client_id)
        sup = self.lane.supervised_stops.get(parent_id)
        if sup is None:
            if session == "RTH" or self.triggered:
                return
            ref_px = self._filled_entry_price() or self.initial
            raw_qty = Decimal(str(getattr(self.parent, "filled_qty", "1") or "1"))
            qty_int = max(1, int(abs(raw_qty))) if raw_qty.is_finite() else 1
            collar_bps = (
                profile.limit_collar_bps if profile is not None else collar_pct * Decimal("10000")
            )
            max_loss_pct = (
                profile.initial_max_loss_pct if profile is not None else risk.MAX_STOP_LOSS_PCT
            )
            revised = ExtendedHoursStopSupervision(
                ts_utc=datetime.now(UTC).isoformat(),
                account=self.lane.account,
                lane_id=self.lane.profile["lane_id"],
                broker_order_id=parent_id,
                symbol=self.symbol,
                side=self.side,
                qty=qty_int,
                session=session,
                protective_stop_mode="COLLARED_STOP_LIMIT_SUPERVISED",
                ref_price=ref_px,
                stop_price=self.stop,
                stop_limit_price=engine.compute_collared_limit_price(
                    self.stop, self.side, collar_pct
                ),
                collar_bps=collar_bps,
                max_loss_pct=max_loss_pct,
                status="ARMED",
            )
            self.lane.supervised_stops[parent_id] = revised
            persist_supervised_stop_duckdb(self.lane.duckdb_path, revised)
            return
        if sup.status != "ARMED":
            return
        revised = sup.model_copy(
            update={
                "ts_utc": datetime.now(UTC).isoformat(),
                "session": session,
                "stop_price": self.stop,
                "stop_limit_price": engine.compute_collared_limit_price(
                    self.stop, self.side, collar_pct
                ),
            }
        )
        self.lane.supervised_stops[parent_id] = revised
        persist_supervised_stop_duckdb(self.lane.duckdb_path, revised)

    def _clear_child_fill_event(self, *, keep_breach_check: bool = False) -> None:
        self.child_fill_event_id = None
        self.child_fill_event_source_id = None
        self.child_fill_event_replaces = None
        self.child_fill_event_execution_id = None
        self.child_fill_event_ts = None
        self.child_fill_event_filled_qty = None
        self.child_fill_event_chain_depth = 0
        self.child_fill_event_position_dropped = False
        self.child_fill_event_terminal = False
        self.child_fill_event_attempts = 0
        self.child_fill_event_post_qty = None
        self.child_fill_event_post_remaining = None
        self.child_fill_event_confirmed_chain = True
        if not keep_breach_check:
            self.breach_reconcile_unlinked_child_id = None
            self.breach_reconcile_attempts = 0
            self.breach_reconcile_allowed_attempts = _BREACH_UNRESOLVED_FILL_MAX_CHECKS
            self.deferred_breach_child_id = None
            self.deferred_breach_ts = None
            self.deferred_breach_price = None
            self.deferred_breach_position_qty = None
            self.deferred_breach_stop_gone = False
            self.deferred_residual_exit = False
            self.deferred_residual_breach_id = None
            self.deferred_residual_breach_price = None
            self.deferred_residual_allow_nonstop_release = True
            self.deferred_full_cover_observed = False
            self.deferred_late_own_fill_confirmed = False
            self.deferred_late_fill_source_id = None
            self.deferred_late_fill_notice_ts = None
            self.crossed_stop_cover_shortfall = False
            self.deferred_breach_owner_pending = False
            self.deferred_owner_fill_confirmed = False
            self.deferred_lineage_filled.clear()
            self.deferred_breach_mono = None
            self.deferred_breach_broker_ts = None
            self.deferred_owner_notice_ts = None
            self.deferred_owner_held_hint = None
            self.deferred_activity_cursor = ""
            self.child_fill_event_lineage_ids.clear()

    def _defer_breach_to_child(
        self, child_id: str, price: Decimal, whole: Decimal, *, ts: datetime | None = None
    ) -> None:
        """Retain a breached print against ``child_id`` with the whole shares held at the time.

        A later breach deferred to the same stop refreshes the print but keeps the shares held at
        the first one, so a fill in between stays visible (R15). R18 P1-3 / R23 P1-1: while a
        breach is held pending resolution or already latched gone, a later breaching print never
        moves or clears it (including on the same cached ``child_id`` before the coverage timer).
        """
        if (
            self.deferred_breach_owner_pending or self.deferred_breach_stop_gone
        ) and self.deferred_breach_child_id is not None:
            return
        same_stop = self.deferred_breach_child_id == child_id
        self.deferred_breach_child_id = child_id
        self.deferred_breach_ts = ts or self.last_trade_ts or datetime.now(UTC)
        self.deferred_breach_price = price
        if not same_stop or self.deferred_breach_position_qty is None:
            self.deferred_breach_position_qty = whole
            snap = self.child
            baseline = (
                _parse_finite_decimal(getattr(snap, "filled_qty", None))
                if snap is not None and str(getattr(snap, "id", "") or "") == child_id
                else None
            )
            self.deferred_lineage_filled = {child_id: baseline or Decimal(0)}
            self.deferred_breach_mono = time.monotonic()
            self.deferred_breach_broker_ts = None
            self.deferred_activity_cursor = ""
            if self.lane.rate_budget.try_consume(time.time(), is_exit=False):
                self.deferred_breach_broker_ts = self._read_broker_clock()
        self.deferred_breach_stop_gone = False
        self.deferred_residual_exit = False
        self.deferred_residual_breach_id = None
        self.deferred_residual_breach_price = None
        self.deferred_residual_allow_nonstop_release = True
        if not same_stop:
            self.deferred_full_cover_observed = False
            self.deferred_late_own_fill_confirmed = False
            self.deferred_late_fill_source_id = None
            self.deferred_late_fill_notice_ts = None
        self.deferred_breach_owner_pending = False
        self.deferred_owner_fill_confirmed = False
        self.deferred_owner_notice_ts = None
        self.deferred_owner_held_hint = None

    def _drop_deferred_breach(self) -> None:
        """Forget a retained breach whose stop ended without filling (R17)."""
        self.deferred_breach_child_id = None
        self.deferred_breach_ts = None
        self.deferred_breach_price = None
        self.deferred_breach_position_qty = None
        self.deferred_breach_stop_gone = False
        self.deferred_residual_exit = False
        self.deferred_residual_breach_id = None
        self.deferred_residual_breach_price = None
        self.deferred_residual_allow_nonstop_release = True
        self.deferred_full_cover_observed = False
        self.deferred_late_own_fill_confirmed = False
        self.deferred_late_fill_source_id = None
        self.deferred_late_fill_notice_ts = None
        self.crossed_stop_cover_shortfall = False
        self.deferred_breach_owner_pending = False
        self.deferred_owner_fill_confirmed = False
        self.deferred_lineage_filled.clear()
        self.deferred_breach_mono = None
        self.deferred_breach_broker_ts = None
        self.deferred_owner_notice_ts = None
        self.deferred_owner_held_hint = None
        self.deferred_activity_cursor = ""

    def _read_broker_clock(self) -> datetime | None:
        """The broker's clock now (the caller holds the slot); ``None`` if unreadable (R20)."""
        reader = getattr(self.lane.trading_client, "get_clock", None)
        if not callable(reader):
            return None
        try:
            return _as_utc(getattr(reader(), "timestamp", None))
        except Exception as exc:  # noqa: BLE001 - an unreadable clock leaves the print's
            self._note_protection_fault("DEFERRED_BREACH_CLOCK_UNREADABLE", exc)
            return None

    def _deferred_breach_anchor(self) -> datetime | None:
        """The broker-clock time of the first deferred breach (R20 P1-1).

        Read at the breach itself when a read slot is spare (``_defer_breach_to_child``; the
        exit reserve is never spent on it, so a stop working through the print costs nothing
        from it). Otherwise the first evidence that needs timing takes one paced read of the
        broker clock, less the monotonic time elapsed since the breach. An unreadable clock
        falls back to the print's own timestamp; no slot leaves it unknown (``None``) for a
        later cycle.
        """
        if self.deferred_breach_broker_ts is not None or self.deferred_breach_ts is None:
            return self.deferred_breach_broker_ts
        if self.deferred_breach_mono is None:
            self.deferred_breach_broker_ts = _as_utc(self.deferred_breach_ts)
            return self.deferred_breach_broker_ts
        now_s = time.time()
        if not (
            _consume_read_slot(self.lane, now_s)
            or self.lane.rate_budget.try_consume(now_s, is_exit=True)
        ):
            return None
        broker_now = self._read_broker_clock()
        if broker_now is None:
            self.deferred_breach_broker_ts = _as_utc(self.deferred_breach_ts)
        else:
            elapsed = max(time.monotonic() - self.deferred_breach_mono, 0.0)
            self.deferred_breach_broker_ts = broker_now - timedelta(seconds=elapsed)
        return self.deferred_breach_broker_ts

    def _after_deferred_breach(self, moment: Any) -> bool | None:
        """Whether a lineage execution at ``moment`` belongs to the breach (R20 P1-1).

        ``None`` when either time is unknown. Executions before the first breached print (less
        ``_DEFERRED_BREACH_FILL_LEAD``) are history the cached baseline may have missed.
        """
        when = moment if isinstance(moment, datetime) else _parse_activity_time(moment)
        when = _as_utc(when)
        if when is None:
            return None
        anchor = self._deferred_breach_anchor()
        if anchor is None:
            return None
        return when >= anchor - _DEFERRED_BREACH_FILL_LEAD

    def _note_deferred_stop_exit_fill(
        self,
        order_id: str,
        replaces: str,
        event_ts: datetime | None = None,
        post_qty: Decimal | None = None,
    ) -> bool:
        """Whether an exit fill notice is the deferred stop's own fill (R16 P1-3, R17, R20).

        Such a notice is the stop's own evidence, even when the guard now tracks another stop.
        A foreign notice settles nothing (R17 P1-3): its position is historical, and only the
        stop's own fill identifies the stop's shares. R20: an own notice is placed against the
        breach by the paced resolver on the next print (no read here): one of an execution
        before the breach is history and settles nothing (P1-1); one at or after it confirms
        ownership, and the breach then latches through the same working-cover check as every
        other confirmation (P1-3). R21 P1-2: of several own notices before that print, the
        latest decides, so a delayed pre-breach notice never hides a later genuine one; an
        untimed notice confirms as in R19. When the coverage timer already relinked ``self.child``
        to intact split cover (not pending), a late own notice is retained lazily without marking
        the guard pending so intact split cover stays quiet while any later withdrawal still knows
        the post-breach fill ownership; duplicates during an active residual exit are ignored.
        """
        if not order_id:
            return False
        deferred = self.deferred_breach_child_id
        lineage = {
            oid
            for oid in (
                deferred,
                self.deferred_residual_breach_id,
                self.deferred_late_fill_source_id,
                *self.deferred_lineage_filled,
            )
            if oid
        }
        if not lineage:
            return False
        if order_id in lineage or (replaces and replaces in lineage):
            if self.triggered and self.deferred_residual_exit:
                return True
            if self.deferred_breach_owner_pending:
                self._confirm_deferred_own_fill(event_ts)
            elif deferred is not None:
                self._note_deferred_held_hint(post_qty)
                when = _as_utc(event_ts) if event_ts else None
                if not self.deferred_late_own_fill_confirmed:
                    self.deferred_late_own_fill_confirmed = True
                    self.deferred_late_fill_source_id = order_id
                    self.deferred_late_fill_notice_ts = when
                elif self.deferred_late_fill_notice_ts is not None and (
                    when is None or when > self.deferred_late_fill_notice_ts
                ):
                    self.deferred_late_fill_source_id = order_id
                    self.deferred_late_fill_notice_ts = when
            return True
        return False

    def _stop_market_prices(
        self,
        *,
        price: Decimal | None = None,
        broker_price: Decimal | None = None,
    ) -> list[tuple[str, Any]]:
        """Assemble market price evidence for stop-limit executability classification."""
        obs: list[tuple[str, Any]] = []
        if price is not None:
            obs.append(("trade_print", price))
        elif self.last_price is not None:
            obs.append(("guard_last_price", self.last_price))
        if broker_price is not None:
            obs.append(("broker_position_current_price", broker_price))
        return obs

    def _observe_order_provenance(self, order: Any, *, exit_side: str | None = None) -> None:
        """Update corroborated working-stop state from one normal broker order snapshot."""
        if order is None:
            return
        expected_side = exit_side or ("sell" if self.side == "LONG" else "buy")
        order_sym = str(getattr(order, "symbol", "") or "").strip().upper()
        if order_sym and order_sym != self.symbol:
            return
        order_side = _enum_text(getattr(order, "side", ""))
        oid = str(getattr(order, "id", "") or "").strip()
        if not oid:
            return
        status = _enum_text(getattr(order, "status", ""))
        kind = _order_type_text(order)
        tif = _enum_text(getattr(order, "time_in_force", None))
        replaces = str(getattr(order, "replaces", "") or "").strip()
        replaced_by = str(getattr(order, "replaced_by", "") or "").strip()
        total_qty = _parse_finite_decimal(getattr(order, "qty", None))
        filled_raw = _parse_finite_decimal(getattr(order, "filled_qty", None))
        stop_px = runner._positive_decimal(getattr(order, "stop_price", None))
        limit_px = runner._positive_decimal(getattr(order, "limit_price", None))
        trail_pct = runner._positive_decimal(getattr(order, "trail_percent", None))
        trail_px = runner._positive_decimal(getattr(order, "trail_price", None))
        is_stop = kind in _STOP_ORDER_TYPES or kind == _TRAILING_STOP_ORDER_TYPE
        if not is_stop and oid not in self.corroborated_working_stops:
            return
        if order_side and order_side != expected_side:
            return
        self.record_stop_venue_event(
            event=status,
            order_id=oid,
            symbol=order_sym or self.symbol,
            side=order_side,
            order_type=kind,
            time_in_force=tif,
            order_qty=total_qty,
            order_filled_qty=filled_raw,
            stop_price=stop_px,
            limit_price=limit_px,
            trail_percent=trail_pct,
            trail_price=trail_px,
            replaces=replaces,
            replaced_by=replaced_by,
        )

    def _observe_open_orders_provenance(
        self, orders: Iterable[Any], *, exit_side: str | None = None
    ) -> None:
        """Update corroborated working-stop state from an open-order book snapshot."""
        expected_side = exit_side or ("sell" if self.side == "LONG" else "buy")
        for order in orders:
            self._observe_order_provenance(order, exit_side=expected_side)

    def record_stop_venue_event(
        self,
        *,
        event: str,
        order_id: str,
        symbol: str = "",
        side: str = "",
        order_type: str = "",
        time_in_force: str = "",
        order_qty: Decimal | None = None,
        order_filled_qty: Decimal | None = None,
        stop_price: Decimal | None = None,
        limit_price: Decimal | None = None,
        trail_percent: Decimal | None = None,
        trail_price: Decimal | None = None,
        replaces: str = "",
        replaced_by: str = "",
        execution_id: str = "",
    ) -> None:
        """Apply a normal broker read or linked venue stop event without double counting."""
        oid = str(order_id or "").strip()
        if not oid:
            return
        expected_side = "sell" if self.side == "LONG" else "buy"
        sym = str(symbol or "").strip().upper()
        if sym and sym != self.symbol:
            return
        norm_side = _enum_text(side)
        if norm_side and norm_side != expected_side:
            return
        ev = _enum_text(event)
        if not ev:
            return
        rep = str(replaces or "").strip()
        rep_by = str(replaced_by or "").strip()
        exec_id = str(execution_id or "").strip()
        if exec_id and ev in {"partial_fill", "fill"}:
            if exec_id in self.seen_stop_fill_execution_ids:
                if ev != "fill":
                    return
            else:
                self.seen_stop_fill_execution_ids[exec_id] = None
                while len(self.seen_stop_fill_execution_ids) > _MAX_SEEN_STOP_EXECUTION_IDS:
                    self.seen_stop_fill_execution_ids.pop(
                        next(iter(self.seen_stop_fill_execution_ids))
                    )

        prev = self.corroborated_working_stops.get(oid)

        def _mark_terminal(target_id: str, *, replaced_by_id: str = "") -> None:
            if not target_id:
                return
            self.terminal_stop_order_ids.add(target_id)
            existing = self.corroborated_working_stops.get(target_id)
            if existing is not None:
                self.corroborated_working_stops[target_id] = replace(
                    existing,
                    filled_qty=existing.qty,
                    remaining_qty=Decimal("0"),
                    replaced_by=replaced_by_id or existing.replaced_by,
                    terminal=True,
                )

        def _mark_superseded(pred_id: str, succ_id: str) -> None:
            if not pred_id or pred_id == succ_id:
                return
            self.superseded_stop_order_ids.add(pred_id)
            existing = self.corroborated_working_stops.get(pred_id)
            if existing is not None:
                self.corroborated_working_stops[pred_id] = replace(
                    existing,
                    remaining_qty=Decimal("0"),
                    replaced_by=succ_id or existing.replaced_by,
                    terminal=True,
                )

        if ev in (TERMINAL | {"fill"}):
            # A rejected replacement successor does NOT cancel/supersede its predecessor.
            _mark_terminal(oid, replaced_by_id=rep_by)
            if ev == "replaced" and rep_by:
                self.superseded_stop_order_ids.add(oid)
            return

        if ev in {"new", "partially_filled", "partial_fill"}:
            if oid in self.terminal_stop_order_ids or oid in self.superseded_stop_order_ids:
                # Out-of-order late working callback after a terminal/superseded event.
                return
            if ev in {"partially_filled", "partial_fill"}:
                self.elected_stop_order_ids.add(oid)
            if rep:
                _mark_superseded(rep, oid)
            kind = _enum_text(order_type) or (prev.order_type if prev is not None else "")
            if kind not in _STOP_ORDER_TYPES and kind != _TRAILING_STOP_ORDER_TYPE:
                return
            eff_side = norm_side or (prev.side if prev is not None else "")
            if eff_side != expected_side:
                return
            eff_tif = _enum_text(time_in_force) or (prev.time_in_force if prev is not None else "")
            eff_stop = (
                stop_price
                if stop_price is not None
                else (prev.stop_price if prev is not None else None)
            )
            eff_limit = (
                limit_price
                if limit_price is not None
                else (prev.limit_price if prev is not None else None)
            )
            eff_trail_pct = (
                trail_percent
                if trail_percent is not None
                else (prev.trail_percent if prev is not None else None)
            )
            eff_trail_px = (
                trail_price
                if trail_price is not None
                else (prev.trail_price if prev is not None else None)
            )
            if kind == "stop" and eff_stop is None:
                return
            if kind == "stop_limit" and (eff_stop is None or eff_limit is None):
                return
            if kind == _TRAILING_STOP_ORDER_TYPE and (
                eff_stop is None and eff_trail_pct is None and eff_trail_px is None
            ):
                return
            eff_qty = (
                order_qty if order_qty is not None else (prev.qty if prev is not None else None)
            )
            if eff_qty is None or eff_qty <= Decimal("0"):
                return
            if order_filled_qty is not None and order_filled_qty < Decimal("0"):
                return
            incoming_filled = order_filled_qty if order_filled_qty is not None else Decimal("0")
            eff_filled = max(incoming_filled, prev.filled_qty if prev is not None else Decimal("0"))
            eff_remaining = max(Decimal("0"), eff_qty - eff_filled)
            if eff_remaining <= Decimal("0"):
                _mark_terminal(oid, replaced_by_id=rep_by)
                return
            self.corroborated_working_stops[oid] = _CorroboratedWorkingStop(
                order_id=oid,
                symbol=self.symbol,
                side=eff_side,
                order_type=kind,
                time_in_force=eff_tif,
                qty=eff_qty,
                filled_qty=eff_filled,
                remaining_qty=eff_remaining,
                stop_price=eff_stop,
                limit_price=eff_limit,
                trail_percent=eff_trail_pct,
                trail_price=eff_trail_px,
                status="partially_filled" if eff_filled > Decimal("0") else "new",
                replaces=rep or (prev.replaces if prev is not None else ""),
                replaced_by=rep_by or (prev.replaced_by if prev is not None else ""),
                terminal=False,
            )
            return

        if ev in _PENDING_PRIOR_STOP_STATUSES:
            # Never create fresh corroboration from pending_replace/pending_cancel alone;
            # only advance monotonic filled_qty on an already corroborated working order.
            if prev is None or prev.terminal or oid in self.terminal_stop_order_ids:
                return
            if order_filled_qty is not None and order_filled_qty > prev.filled_qty:
                eff_filled = order_filled_qty
                eff_remaining = max(Decimal("0"), prev.qty - eff_filled)
                if eff_remaining <= Decimal("0"):
                    _mark_terminal(oid, replaced_by_id=rep_by)
                    return
                self.elected_stop_order_ids.add(oid)
                self.corroborated_working_stops[oid] = replace(
                    prev,
                    filled_qty=eff_filled,
                    remaining_qty=eff_remaining,
                    replaced_by=rep_by or prev.replaced_by,
                )
            elif rep_by and rep_by != prev.replaced_by:
                self.corroborated_working_stops[oid] = replace(prev, replaced_by=rep_by)
            return

    def _note_observed_stop_elections(
        self, orders: Iterable[Any], price: Decimal | None, session: str
    ) -> None:
        """Record exit-side stop-limit IDs whose stop trigger has been reached in RTH."""
        if session != "RTH" or price is None:
            return
        px = runner._positive_decimal(price)
        if px is None:
            return
        long = self.side == "LONG"
        exit_side = "sell" if long else "buy"
        matched_orders, page_superseded = _symbol_exit_stop_orders(orders, self.symbol, exit_side)
        all_superseded = set(self.superseded_stop_order_ids) | page_superseded
        for order in matched_orders:
            if _order_type_text(order) != "stop_limit":
                continue
            status = _enum_text(getattr(order, "status", ""))
            oid = str(getattr(order, "id", "") or "").strip()
            if not oid or oid in self.terminal_stop_order_ids or oid in all_superseded:
                continue
            prior = self.corroborated_working_stops.get(oid)
            if prior is not None and prior.terminal:
                continue
            if status not in _CONFIRMED_WORKING_STOP_STATUSES and not (
                status in _PENDING_PRIOR_STOP_STATUSES and prior is not None
            ):
                continue
            stop_px = runner._positive_decimal(getattr(order, "stop_price", None))
            if stop_px is not None and runner._at_or_through(px, stop_px, long=long):
                self.elected_stop_order_ids.add(oid)

    def _has_confirmed_late_post_breach_fill(self) -> bool:
        """Whether a late deferred-lineage fill notice is confirmed at or after the breach."""
        if not self.deferred_late_own_fill_confirmed:
            return False
        if self.deferred_late_fill_notice_ts is None:
            return True
        belongs = self._after_deferred_breach(self.deferred_late_fill_notice_ts)
        if belongs is False:
            self.deferred_late_own_fill_confirmed = False
            self.deferred_late_fill_source_id = None
            self.deferred_late_fill_notice_ts = None
            return False
        if belongs is None and self.deferred_breach_broker_ts is None:
            return False
        self.deferred_late_fill_notice_ts = None
        return True

    def _reconcile_crossed_partial_stop_shortfall(
        self,
        *,
        price: Decimal,
        session: str,
    ) -> bool:
        """Reconcile partial working-stop cover on a crossed print without cancelling survivors.

        When a breached RTH print would otherwise defer to a working stop that covers fewer shares
        than the current position, read broker truth (position + complete open-order book) paced at
        1 Hz. Full cover across split stops keeps deferring. An uncovered shortfall on actually
        available shares (or behind a non-stop reservation after a confirmed post-breach deferred
        stop fill) latches the ordinary residual exit ladder, preserving surviving working stops
        and sizing strictly to ``held - working_stop_cover - working_harness_exit`` within
        ``qty_available``.
        """
        if (
            self.triggered
            or self.deferred_breach_owner_pending
            or self.lifecycle_closed
            or self.regt_trim_target_qty is not None
            or session != "RTH"
        ):
            return False
        now_mono = time.monotonic()
        if not self.crossed_stop_cover_shortfall and now_mono - self.partial_cover_check_mono < 1:
            return False
        confirmed_late_fill = self._has_confirmed_late_post_breach_fill()
        allow_exit_reserve = bool(self.crossed_stop_cover_shortfall or confirmed_late_fill)
        now_s = time.time()
        if not (
            _consume_read_slot(self.lane, now_s)
            or (allow_exit_reserve and self.lane.rate_budget.try_consume(now_s, is_exit=True))
        ):
            return False
        self.partial_cover_check_mono = now_mono
        broker = self.lane.trading_client
        long = self.side == "LONG"
        exit_side = "sell" if long else "buy"
        try:
            pos = broker.get_open_position(self.symbol)
        except APIError as exc:
            if exc.status_code == 404:
                self._end_lifecycle_when_flat()
                return False
            self._note_protection_fault(f"PARTIAL_COVER_POS_{exc.status_code}", exc)
            return False
        except OSError as exc:
            self._note_protection_fault("PARTIAL_COVER_POS_IO", exc)
            return False
        exposure = Decimal(str(pos.qty))
        if exposure == 0:
            self._end_lifecycle_when_flat()
            return False
        if (exposure > 0) != long:
            self.side_flip_detected = True
            return False
        held = abs(exposure)
        pos_whole = held.to_integral_value(rounding=ROUND_FLOOR)
        self.parent.filled_qty = str(held)
        self.observed_position_qty = None
        self.position_grew_since_fetch = False
        self.fractional_remainder = held - pos_whole
        if pos_whole < 1:
            self._end_lifecycle_when_flat()
            return False
        if not (
            _consume_read_slot(self.lane, time.time())
            or (allow_exit_reserve and self.lane.rate_budget.try_consume(time.time(), is_exit=True))
        ):
            return False
        open_orders, book_complete = _read_open_order_book(broker)
        if open_orders is None or not book_complete:
            if allow_exit_reserve:
                self._note_protection_fault(
                    "DEFERRED_STOP_FILLED_COVER_UNKNOWN",
                    "crossed-price partial cover cannot be verified on an incomplete "
                    "open-order page",
                )
            return False
        broker_px = runner._positive_decimal(getattr(pos, "current_price", None))
        self._observe_open_orders_provenance(open_orders, exit_side=exit_side)
        self._note_observed_stop_elections(open_orders, price, session)
        market_obs = self._stop_market_prices(price=price, broker_price=broker_px)
        stop_classes = _classify_open_stop_orders(
            open_orders,
            self.symbol,
            exit_side,
            session=session,
            market_prices=market_obs,
            elected_order_ids=self.elected_stop_order_ids,
            corroborated_stops=self.corroborated_working_stops,
            terminal_order_ids=self.terminal_stop_order_ids,
            superseded_order_ids=self.superseded_stop_order_ids,
        )
        self.last_stop_classifications = [cls.to_record() for cls in stop_classes]
        working_cover = _working_stop_cover_qty(
            open_orders,
            self.symbol,
            exit_side,
            session=session,
            market_prices=market_obs,
            elected_order_ids=self.elected_stop_order_ids,
            corroborated_stops=self.corroborated_working_stops,
            terminal_order_ids=self.terminal_stop_order_ids,
            superseded_order_ids=self.superseded_stop_order_ids,
        )
        if working_cover >= pos_whole:
            self.deferred_full_cover_observed = True
            self.crossed_stop_cover_shortfall = False
            return False
        pending_exit = _working_harness_exit_qty(open_orders, self.symbol, exit_side)
        target_exit_total = max(
            Decimal("0"),
            (pos_whole - working_cover).to_integral_value(rounding=ROUND_FLOOR),
        )
        uncovered_need = max(
            Decimal("0"),
            (target_exit_total - pending_exit).to_integral_value(rounding=ROUND_FLOOR),
        )
        if uncovered_need < 1:
            return False
        qty_available = _available_qty(pos, long=long)
        available = (
            qty_available.to_integral_value(rounding=ROUND_FLOOR)
            if qty_available is not None
            else pos_whole
        )
        has_unknown_stop_reservation = any(cls.state == "UNKNOWN" for cls in stop_classes)
        has_releasable_reservation = any(
            _is_releasable_exit_reservation(
                order,
                side=self.side,
                session=session,
                market_prices=market_obs,
                elected_order_ids=self.elected_stop_order_ids,
                corroborated_stops=self.corroborated_working_stops,
                terminal_order_ids=self.terminal_stop_order_ids,
                superseded_order_ids=self.superseded_stop_order_ids,
            )
            for order in _exit_side_orders(open_orders, self.symbol, exit_side)
        )
        if available < 1 and not (confirmed_late_fill and has_releasable_reservation):
            if has_unknown_stop_reservation:
                self._note_protection_fault(
                    "STOP_LIMIT_COVER_UNKNOWN",
                    f"stop-limit cover classification unknown ({working_cover}/{pos_whole}); "
                    f"preserving reservations with available={available}",
                )
            elif any(cls.state == "ELECTED_LIMIT_BLOCKED" for cls in stop_classes):
                self._note_protection_fault(
                    "STOP_LIMIT_ELECTED_LIMIT_BLOCKED",
                    f"elected stop-limit blocked by limit ({working_cover}/{pos_whole}); "
                    f"shortfall={uncovered_need} available={available}",
                )
            return False
        crossed_now = runner._at_or_through(price, self.stop, long=long) or (
            broker_px is not None and runner._at_or_through(broker_px, self.stop, long=long)
        )
        if not crossed_now and not self.native_stop_waiting_for_price:
            return False
        self.triggered = True
        self.trigger_cause = (
            "FAST_SELL_GAIN_PROTECT"
            if self.fast_sell_armed and self.is_exit_in_profit(price)
            else "STOP_BREACH"
        )
        self.deferred_residual_exit = True
        self.deferred_residual_allow_nonstop_release = confirmed_late_fill
        self.deferred_residual_breach_id = (
            self.deferred_late_fill_source_id if confirmed_late_fill else None
        )
        self.deferred_residual_breach_price = price
        self.crossed_stop_cover_shortfall = False
        self.deferred_breach_child_id = None
        self.deferred_breach_ts = None
        self.deferred_breach_price = None
        self.deferred_breach_stop_gone = False
        self.deferred_breach_owner_pending = False
        self.breach_reconcile_unlinked_child_id = None
        self._note_protection_fault(
            "DEFERRED_STOP_FILLED_UNCOVERED",
            f"working stop cover short at crossed price ({working_cover}/{pos_whole}); "
            f"shortfall={uncovered_need} available={available}",
        )
        self.save()
        return True

    def _confirm_deferred_own_fill(self, event_ts: datetime | None) -> None:
        """Record an own fill of the deferred stop for the paced resolver to settle (R21/R22).

        The latest event time decides (R21 P1-2); an untimed event confirms as in R19. The
        resolver places a timed one against the breach (history settles nothing) and latches a
        confirmed one only through the complete-page working-cover check.
        """
        when = _as_utc(event_ts) if event_ts else None
        if not self.deferred_owner_fill_confirmed:
            self.deferred_owner_fill_confirmed = True
            self.deferred_owner_notice_ts = when
        elif self.deferred_owner_notice_ts is not None and (
            when is None or when > self.deferred_owner_notice_ts
        ):
            self.deferred_owner_notice_ts = when
        self.deferred_owner_read_mono = 0.0  # the next print settles it at once

    def _resolve_pending_deferred_owner(
        self, *, price: Decimal | None = None, session: str = "RTH"
    ) -> None:
        """One paced resolution of a pending deferred stop from its own evidence (R17-R19).

        The stop's lineage is read by ID. A stated fill beyond the baseline at the breach means
        the stop took shares past the breached print. A truthful ``replaced`` answer hands the
        obligation to the named successor, which is read in turn (R18 P1-2). A terminal answer
        with no fill and no successor is a cancellation: the breach is dropped and the owner's
        orders stay. A working answer restores the stop. When the lineage cannot be read (404 or
        an error), the account's FILL activities are read for the lineage's own executions
        (R19): one beyond the baseline is the stop's fill; none settles nothing, and the breach
        stays pending with no order touched. A position fall, a complete page or another
        order's cumulative fill never decides ownership (R19 P1-1/P1-2). Once the fill is the
        stop's own, the breach latches unless working stop orders fully cover the shares held
        (``_latch_confirmed_deferred_fill``).
        """
        deferred = self.deferred_breach_child_id
        if not self.deferred_breach_owner_pending or deferred is None or self.triggered:
            return
        if time.monotonic() - self.deferred_owner_read_mono < 1:
            return
        now_s = time.time()
        if not (
            _consume_read_slot(self.lane, now_s)
            or self.lane.rate_budget.try_consume(now_s, is_exit=True)
        ):
            return
        self.deferred_owner_read_mono = time.monotonic()
        if self.deferred_owner_fill_confirmed and self.deferred_owner_notice_ts is not None:
            # R20 P1-1/P1-3: an own notice confirms only an execution at or after the breach.
            notice_ts = self.deferred_owner_notice_ts
            belongs = self._after_deferred_breach(notice_ts)
            if belongs is None and self.deferred_breach_broker_ts is None:
                self.deferred_owner_read_mono = 0.0
                return  # no clock slot yet: placed against the breach on the next cycle
            self.deferred_owner_notice_ts = None
            if belongs is False:
                self.deferred_owner_fill_confirmed = False
                return  # history: the stop is read by ID on the next cycle
            self._latch_confirmed_deferred_fill(
                slot_taken=False, current_price=price, session=session
            )
            return
        if self.deferred_owner_fill_confirmed:
            self._latch_confirmed_deferred_fill(
                slot_taken=True, current_price=price, session=session
            )
            return
        exit_side = "sell" if self.side == "LONG" else "buy"
        seen: set[str] = set()
        while True:
            seen.add(deferred)
            try:
                snap = self.lane.trading_client.get_order_by_id(deferred)
            except (APIError, OSError) as exc:
                status_code = getattr(exc, "status_code", None)
                self._note_protection_fault(f"DEFERRED_OWNER_READ_{status_code or 'IO'}", exc)
                if self._deferred_lineage_filled_in_activities() is True:
                    self._latch_confirmed_deferred_fill(
                        slot_taken=False, current_price=price, session=session
                    )
                return
            if str(getattr(snap, "id", "") or "") != deferred:
                return
            filled = _parse_finite_decimal(getattr(snap, "filled_qty", None)) or Decimal(0)
            status = _enum_text(getattr(snap, "status", ""))
            successor = str(getattr(snap, "replaced_by", None) or "")
            if filled > self.deferred_lineage_filled.get(deferred, Decimal(0)):
                # R20 P1-1: a cumulative fill above a possibly stale baseline says the stop
                # filled, not when. R21 P1-1: the snapshot's own ``filled_at`` (its completing
                # fill) decides first. Else its executions decide: one at or after the breach
                # confirms; none since the breach is history only once the newest execution
                # before the breach states the same cumulative quantity. An execution not yet
                # published, an unreadable or unfinished feed, or no such proof decides nothing:
                # the breach stays pending, never dropped, until the evidence reconciles.
                timed = self._after_deferred_breach(getattr(snap, "filled_at", None))
                if timed is None:
                    timed = self._deferred_lineage_filled_in_activities()
                    if timed is False:
                        timed = self._deferred_fill_history_proven(deferred, filled)
                if timed is True or (timed is None and self.deferred_breach_mono is None):
                    self._latch_confirmed_deferred_fill(
                        slot_taken=False, current_price=price, session=session
                    )
                    return
                if timed is None:
                    self._note_protection_fault(
                        "DEFERRED_STOP_FILL_UNRECONCILED",
                        f"stop {deferred} states {filled} filled; no execution since the breach "
                        "and no earlier one accounts for it yet; held pending",
                    )
                    return
            if status == "replaced" and successor and successor not in seen:
                # R18 P1-2: the obligation follows the stop's lineage to its successor.
                self.deferred_lineage_filled.setdefault(successor, Decimal(0))
                self.deferred_breach_child_id = successor
                if len(seen) >= _DEFERRED_OWNER_CHAIN_LIMIT or not (
                    _consume_read_slot(self.lane, now_s)
                    or self.lane.rate_budget.try_consume(now_s, is_exit=True)
                ):
                    return  # the lineage continues from its newest known stop next cycle
                deferred = successor
                continue
            if status in _WORKING_ORDER_STATUSES:
                self.deferred_breach_owner_pending = False
                self.child = _normalize_broker_stop_child(
                    snap, symbol=self.symbol, exit_side=exit_side
                )
                return
            self._drop_deferred_breach()
            self._note_protection_fault(
                "DEFERRED_STOP_ENDED_UNFILLED",
                f"stop {deferred} ended {status or '-'} with no fill since the breach; the "
                "owner's orders stay",
            )
            return

    def _deferred_fill_history_proven(self, order_id: str, filled: Decimal) -> bool | None:
        """``False`` when the stop's fills all precede the breach; ``None`` when unproven (R21).

        One paced read of the newest FILL page before the breach (``until``, newest first): the
        stop's newest execution there states its cumulative quantity at the breach. When that
        equals the quantity the stop states now, nothing of it filled since. Anything else (no
        such row on the page, a smaller cumulative, an unreadable feed) proves nothing, so an
        execution the feed has not yet published is never taken for history.
        """
        getter = getattr(self.lane.trading_client, "get", None)
        anchor = self.deferred_breach_broker_ts
        if not callable(getter) or anchor is None:
            return None
        now_s = time.time()
        if not (
            _consume_read_slot(self.lane, now_s)
            or self.lane.rate_budget.try_consume(now_s, is_exit=True)
        ):
            return None
        params = {
            "direction": "desc",
            "page_size": str(_DEFERRED_OWNER_ACTIVITY_PAGE_SIZE),
            "until": (anchor - _DEFERRED_BREACH_FILL_LEAD).isoformat(),
        }
        try:
            page = getter("/account/activities/FILL", params)
        except Exception as exc:  # noqa: BLE001 - an unreadable feed proves nothing
            self._note_protection_fault("DEFERRED_OWNER_ACTIVITIES_UNREADABLE", exc)
            return None
        if not isinstance(page, list):
            return None
        exit_side = "sell" if self.side == "LONG" else "buy"
        for act in page:
            if not isinstance(act, dict) or str(act.get("order_id") or "") != order_id:
                continue
            if str(act.get("symbol") or "").strip().upper() != self.symbol:
                continue
            if str(act.get("side") or "").removesuffix("_short") != exit_side:
                continue
            cum = _parse_finite_decimal(act.get("cum_qty"))
            return False if cum is not None and cum >= filled else None
        return None

    def _deferred_lineage_filled_in_activities(self) -> bool | None:
        """Whether the broker's FILL activities show the lineage's own fill of this breach.

        ``True``: an execution of a lineage order at or after the first breached print (R20
        P1-1; with no clock anchor, one beyond that order's baseline, as in R19). ``False``: the
        feed was read through to its newest execution with none. ``None``: unreadable, or the
        page bound was reached first. The feed is read oldest first from the breach (``after``),
        so the stop's execution is on the first page however many newer ones follow it (R20
        P1-2). A scan stopped by the page bound resumes after the last activity it read; one
        that reaches the newest starts again from the breach, so an execution the feed shows
        late is still found. Each paced cycle reads at most ``_DEFERRED_OWNER_ACTIVITY_PAGES``
        pages. Executions of other orders are never counted, so an owner's limit filling before
        or after the breach neither stands in for nor hides the stop's fill (R19).
        """
        getter = getattr(self.lane.trading_client, "get", None)
        if not callable(getter) or not self.deferred_lineage_filled:
            return None
        exit_side = "sell" if self.side == "LONG" else "buy"
        anchor = self._deferred_breach_anchor()
        if anchor is None and self.deferred_breach_mono is not None:
            return None  # no clock slot yet: nothing can be placed against the breach
        params: dict[str, str] = {
            "direction": "asc",
            "page_size": str(_DEFERRED_OWNER_ACTIVITY_PAGE_SIZE),
        }
        if anchor is not None:
            after = anchor - _DEFERRED_BREACH_FILL_LEAD - timedelta(milliseconds=1)
            params["after"] = after.isoformat()
        for _ in range(_DEFERRED_OWNER_ACTIVITY_PAGES):
            if self.deferred_activity_cursor:
                params["page_token"] = self.deferred_activity_cursor
            now_s = time.time()
            if not (
                _consume_read_slot(self.lane, now_s)
                or self.lane.rate_budget.try_consume(now_s, is_exit=True)
            ):
                return None
            try:
                page = getter("/account/activities/FILL", dict(params))
            except Exception as exc:  # noqa: BLE001 - an unreadable feed settles nothing
                self._note_protection_fault("DEFERRED_OWNER_ACTIVITIES_UNREADABLE", exc)
                return None
            if not isinstance(page, list):
                return None
            for act in page:
                if not isinstance(act, dict):
                    continue
                order_id = str(act.get("order_id") or "")
                if order_id not in self.deferred_lineage_filled:
                    continue
                if str(act.get("symbol") or "").strip().upper() != self.symbol:
                    continue
                if str(act.get("side") or "").removesuffix("_short") != exit_side:
                    continue
                belongs = self._after_deferred_breach(act.get("transaction_time"))
                if belongs is True:
                    return True
                if belongs is None:
                    cum = _parse_finite_decimal(act.get("cum_qty"))
                    if cum is not None and cum > self.deferred_lineage_filled[order_id]:
                        return True
            last = page[-1] if page else None
            token = str(last.get("id") or "") if isinstance(last, dict) else ""
            if token:
                self.deferred_activity_cursor = token
            if len(page) < _DEFERRED_OWNER_ACTIVITY_PAGE_SIZE or not token:
                # The newest execution is read: the next scan starts again from the breach, so
                # an execution the feed shows late is still reached.
                self.deferred_activity_cursor = ""
                return False
        return None

    def _try_restore_withdrawn_stop_cover(
        self,
        open_orders: list[Any],
        *,
        current_price: Decimal | None,
        session: str,
    ) -> str:
        """Restore native protective stop cover on actually available shares after withdrawal.

        Returns ``"RESTORED"`` once a fresh complete open-order page verifies full working stop
        cover, ``"FLAT"``/``"SIDE_FLIP"`` if the broker position closed or flipped, ``"DEFERRED"``
        on rate-budget/incomplete-book deferral, ``"BLOCKED_RESERVATION"`` when price is clear
        but reservations prevent full stop cover (retaining the uncovered fault), or ``"BREACHED"``
        when price is at or through ``self.stop`` and a resting stop is illegal without shifting.
        """
        long = self.side == "LONG"
        exit_side = "sell" if long else "buy"
        broker = self.lane.trading_client
        now_s = time.time()
        if not (
            _consume_read_slot(self.lane, now_s)
            or self.lane.rate_budget.try_consume(now_s, is_exit=True)
        ):
            return "DEFERRED"
        try:
            pos = broker.get_open_position(self.symbol)
        except APIError as exc:
            if exc.status_code != 404:
                self._note_protection_fault(f"DEFERRED_RESTORE_POS_{exc.status_code}", exc)
                return "DEFERRED"
            self._end_lifecycle_when_flat()
            return "FLAT"
        except OSError as exc:
            self._note_protection_fault("DEFERRED_RESTORE_POS_IO", exc)
            return "DEFERRED"
        exposure = Decimal(str(pos.qty))
        if exposure == 0:
            self._end_lifecycle_when_flat()
            return "FLAT"
        if (exposure > 0) != long:
            self.side_flip_detected = True
            LOG.warning(
                "Position side flipped at broker for %s on %s; guard side %s stands down",
                self.symbol,
                self.lane.account,
                self.side,
            )
            return "SIDE_FLIP"
        held = abs(exposure)
        pos_whole = held.to_integral_value(rounding=ROUND_FLOOR)
        self.parent.filled_qty = str(held)
        self.fractional_remainder = held - pos_whole
        if pos_whole < 1:
            self._end_lifecycle_when_flat()
            return "FLAT"
        broker_px = runner._positive_decimal(getattr(pos, "current_price", None))
        self._observe_open_orders_provenance(open_orders, exit_side=exit_side)
        self._note_observed_stop_elections(
            open_orders, current_price if current_price is not None else broker_px, session
        )
        market_obs = self._stop_market_prices(price=current_price, broker_price=broker_px)
        working_cover = _working_stop_cover_qty(
            open_orders,
            self.symbol,
            exit_side,
            session=session,
            market_prices=market_obs,
            elected_order_ids=self.elected_stop_order_ids,
            corroborated_stops=self.corroborated_working_stops,
            terminal_order_ids=self.terminal_stop_order_ids,
            superseded_order_ids=self.superseded_stop_order_ids,
        )
        if working_cover >= pos_whole:
            self._clear_protection_fault()
            return "RESTORED"
        breached_now = (
            current_price is not None and runner._at_or_through(current_price, self.stop, long=long)
        ) or (broker_px is not None and runner._at_or_through(broker_px, self.stop, long=long))
        if breached_now or self.native_stop_waiting_for_price:
            return "BREACHED"
        qty_available = _available_qty(pos, long=long)
        available = (
            qty_available.to_integral_value(rounding=ROUND_FLOOR)
            if qty_available is not None
            else pos_whole
        )
        pending_exit = _working_harness_exit_qty(open_orders, self.symbol, exit_side)
        if pending_exit > Decimal("0"):
            self._note_protection_fault(
                "DEFERRED_STOP_FILLED_UNCOVERED",
                f"residual exit reserves {pending_exit} shares while {pos_whole} held "
                f"and {working_cover} under working stops",
            )
            return "BLOCKED_RESERVATION"
        if available < 1:
            has_non_stop_reservation = any(
                _is_releasable_exit_reservation(
                    order,
                    side=self.side,
                    session=session,
                    market_prices=market_obs,
                    elected_order_ids=self.elected_stop_order_ids,
                    corroborated_stops=self.corroborated_working_stops,
                    terminal_order_ids=self.terminal_stop_order_ids,
                    superseded_order_ids=self.superseded_stop_order_ids,
                )
                for order in _exit_side_orders(open_orders, self.symbol, exit_side)
            )
            if has_non_stop_reservation:
                return "UNCOVERED_EXIT"
            self._note_protection_fault(
                "DEFERRED_STOP_FILLED_UNCOVERED",
                f"stop cover short after withdrawal ({working_cover}/{pos_whole}); "
                f"qty_available={available} blocked by reservations",
            )
            return "BLOCKED_RESERVATION"
        attach_px = current_price if current_price is not None else broker_px
        now_utc = datetime.fromtimestamp(time.time(), tz=UTC)
        actions = _ensure_guard_stop_coverage(
            self.lane,
            self,
            position_qty=held,
            qty_available=qty_available,
            current_price=attach_px,
            open_orders=open_orders,
            session=session,
            now_utc=now_utc,
        )
        if any(a.endswith(":STOP_AT_OR_THROUGH_BROKER_PRICE") for a in actions):
            return "BREACHED"
        if any(a.endswith((":DEFERRED_RATE_BUDGET", ":BACKOFF", ":VERIFY_FAULT")) for a in actions):
            self._note_protection_fault(
                "DEFERRED_STOP_FILLED_COVER_UNKNOWN",
                f"native stop restoration deferred ({', '.join(actions)})",
            )
            return "DEFERRED"
        re_orders, re_complete = _read_open_order_book(broker)
        if re_orders is None or not re_complete:
            self._note_protection_fault(
                "DEFERRED_STOP_FILLED_COVER_UNKNOWN",
                "restored stop cannot be verified on an incomplete open-order page",
            )
            return "DEFERRED"
        self._observe_open_orders_provenance(re_orders, exit_side=exit_side)
        verified_cover = _working_stop_cover_qty(
            re_orders,
            self.symbol,
            exit_side,
            session=session,
            market_prices=market_obs,
            elected_order_ids=self.elected_stop_order_ids,
            corroborated_stops=self.corroborated_working_stops,
            terminal_order_ids=self.terminal_stop_order_ids,
            superseded_order_ids=self.superseded_stop_order_ids,
        )
        if verified_cover >= pos_whole:
            self._clear_protection_fault()
            return "RESTORED"
        if any(
            _is_releasable_exit_reservation(
                order,
                side=self.side,
                session=session,
                market_prices=market_obs,
                elected_order_ids=self.elected_stop_order_ids,
                corroborated_stops=self.corroborated_working_stops,
                terminal_order_ids=self.terminal_stop_order_ids,
                superseded_order_ids=self.superseded_stop_order_ids,
            )
            for order in _exit_side_orders(re_orders, self.symbol, exit_side)
        ):
            return "UNCOVERED_EXIT"
        self._note_protection_fault(
            "DEFERRED_STOP_FILLED_UNCOVERED",
            f"stop cover remains short after reconciliation ({verified_cover}/{pos_whole}; "
            f"actions={actions or ['NONE']})",
        )
        return "BLOCKED_RESERVATION"

    def _latch_confirmed_deferred_fill(
        self,
        *,
        slot_taken: bool,
        current_price: Decimal | None = None,
        session: str = "RTH",
    ) -> None:
        """Latch a breach whose stop's own fill is confirmed, unless working cover is full (R19).

        The shares held are compared with the remaining quantity of working exit-side stop
        orders on one complete open-order page. Full cover (an owner's replacement stop) keeps
        every order; an unreadable or incomplete page decides nothing. When full cover had been
        established and a subsequent external cancellation reduces working stops below held
        shares, native protective-stop reconciliation runs first on actually available shares
        whenever legal; only a breached price, blocking non-stop reservation, or unestablished
        cover latches a residual exit.
        """
        self.deferred_owner_fill_confirmed = True
        held = _parse_finite_decimal(getattr(self.parent, "filled_qty", None))
        if held is None:
            return
        whole = held.to_integral_value(rounding=ROUND_FLOOR)
        if self.deferred_owner_held_hint is not None:
            # R22: the guard's record may predate the stop's own fill; the fill event's own
            # position (the broker's, after it) bounds the shares left to cover.
            whole = min(whole, self.deferred_owner_held_hint)
        if whole < 1:
            return
        now_s = time.time()
        if not slot_taken and not (
            _consume_read_slot(self.lane, now_s)
            or self.lane.rate_budget.try_consume(now_s, is_exit=True)
        ):
            return
        orders, complete = _read_open_order_book(self.lane.trading_client)
        if orders is None or not complete:
            self._note_protection_fault(
                "DEFERRED_STOP_FILLED_COVER_UNKNOWN",
                "the stop's own fill is confirmed; the open-order page cannot show the cover",
            )
            return
        exit_side = "sell" if self.side == "LONG" else "buy"
        self._observe_open_orders_provenance(orders, exit_side=exit_side)
        self._note_observed_stop_elections(orders, current_price, session)
        market_obs = self._stop_market_prices(price=current_price)
        stop_classes = _classify_open_stop_orders(
            orders,
            self.symbol,
            exit_side,
            session=session,
            market_prices=market_obs,
            elected_order_ids=self.elected_stop_order_ids,
            corroborated_stops=self.corroborated_working_stops,
            terminal_order_ids=self.terminal_stop_order_ids,
            superseded_order_ids=self.superseded_stop_order_ids,
        )
        self.last_stop_classifications = [cls.to_record() for cls in stop_classes]
        cover = _working_stop_cover_qty(
            orders,
            self.symbol,
            exit_side,
            session=session,
            market_prices=market_obs,
            elected_order_ids=self.elected_stop_order_ids,
            corroborated_stops=self.corroborated_working_stops,
            terminal_order_ids=self.terminal_stop_order_ids,
            superseded_order_ids=self.superseded_stop_order_ids,
        )
        if cover >= whole:
            self.deferred_full_cover_observed = True
            return
        if self.deferred_full_cover_observed:
            outcome = self._try_restore_withdrawn_stop_cover(
                orders, current_price=current_price, session=session
            )
            if outcome not in {"BREACHED", "UNCOVERED_EXIT"}:
                return
        self.deferred_breach_owner_pending = False
        self.deferred_owner_fill_confirmed = False
        self.deferred_breach_stop_gone = True
        self.deferred_residual_exit = True
        self.deferred_residual_allow_nonstop_release = True
        self._note_protection_fault(
            "DEFERRED_STOP_FILLED_UNCOVERED",
            f"stop {self.deferred_breach_child_id} filled past the breach; {whole} held, "
            f"{cover} under working stops",
        )

    def _child_unverified(self) -> bool:
        """Whether ``self.child`` is a kept snapshot that no broker read has confirmed (R14)."""
        return bool(
            self.child is not None
            and self.unverified_child_id is not None
            and str(getattr(self.child, "id", "") or "") == self.unverified_child_id
        )

    def _deferred_stop_ended(
        self,
        stop_ids: Iterable[str],
        position_qty: Decimal,
        *,
        missing_by_id: bool,
        snapshot_filled_qty: Decimal | None = None,
    ) -> str:
        """How the deferred stop ended: ``filled``, ``confirmed``, ``pending`` or ``""``.

        Position, order lineage and queued fills are read together, and a reduction counts only
        when the stop's own evidence says it is the stop's (R15 P1-3/P1-4, R17):

        - ``filled``: with no breach clock anchor (a breach retained from before R20), a
          terminal by-ID snapshot that states filled shares, or a fill event whose source is the
          stop, proves the stop filled.
        - ``confirmed`` (R21 P1-3/P1-4): the stop's own fill event, timed at or after the breach
          (or untimed). The breach is held as a confirmed own fill that latches only through the
          working-cover check (``_latch_confirmed_deferred_fill``); one timed before the breach
          is history and settles nothing.
        - ``pending``: the stop went missing by ID (404, absent from a complete page) while fewer
          whole shares are held than at the breach. A complete page proves absence, not fill
          identity, and another order (an owner's limit) may hold the shares; no inference from
          quantities is made. The breach is held until the stop's own evidence settles it
          (``_note_deferred_stop_exit_fill``, ``_resolve_pending_deferred_owner``).
        - ``""``: no fall, or a truthful zero-filled answer. A stop that ended with no fill of
          its own is a cancellation: the governing stop the page shows takes over, and no owner
          order is released on its account.
        """
        ids = {oid for oid in stop_ids if oid}
        if self.triggered or not ids or self.deferred_breach_child_id not in ids:
            return ""
        whole = position_qty.to_integral_value(rounding=ROUND_FLOOR)
        if whole < 1:
            return ""
        baseline = self.deferred_lineage_filled.get(self.deferred_breach_child_id, Decimal(0))
        if snapshot_filled_qty is not None and snapshot_filled_qty > baseline:
            # R20 P1-1: a cumulative snapshot says the stop filled, not when. With the breach's
            # clock anchor known, its executions decide in the paced resolver (``pending``).
            return "filled" if self.deferred_breach_mono is None else "pending"
        own_fill_source = self.child_fill_event_source_id or self.child_fill_event_id
        if self.child_fill_event_confirmed_chain and own_fill_source in ids:
            # R21 P1-3/P1-4: the stop's own fill event, timed like every other notice. One of
            # an execution before the breach is history and settles nothing; any other confirms
            # the fill, which latches only through the working-cover check (``confirmed``).
            if self.deferred_breach_mono is None:
                return "filled"
            if self._after_deferred_breach(self.child_fill_event_ts) is not False:
                return "confirmed"
        if any(oid in ids for oid in self.breach_reconcile_candidate_sources):
            return "filled"
        if not missing_by_id:
            return ""
        breach_whole = self.deferred_breach_position_qty
        return "pending" if breach_whole is not None and whole < breach_whole else ""

    def _verify_uncertain_child(self) -> bool:
        """One paced exit-reserve read of an unverified child; True once a read settles it (R14).

        The child is the stop whose breach is in question, so its read is protective: it takes a
        read slot, or else one of the exit reserve, at most once a second. False means it is still
        unknown: no exit may be authorized from it, and the broker is not taken to own the trigger
        either.
        """
        if time.monotonic() - self.unverified_child_read_mono < 1:
            return False
        now_s = time.time()
        if not (
            _consume_read_slot(self.lane, now_s)
            or self.lane.rate_budget.try_consume(now_s, is_exit=True)
        ):
            return False
        # R15 P1-2b: the gate is timed from this read attempt, never from a held print.
        self.unverified_child_read_mono = time.monotonic()
        own_stop = self.stop
        try:
            self.fetch()
        except (APIError, OSError) as exc:
            status_code = getattr(exc, "status_code", None)
            self._note_protection_fault(f"BREACH_VERIFY_ERROR_{status_code or 'IO'}", exc)
            return False
        if str(getattr(self.child, "id", "") or "") != self.own_replace_id:
            self.stop = own_stop
        if self._child_unverified():
            return False
        child_id = str(getattr(self.child, "id", "") or "") if self.child is not None else ""
        if (
            child_id
            and child_id == self.deferred_breach_child_id
            and _is_harness_stop(self.child)
            and _enum_text(getattr(self.child, "status", "")) in {"new", "accepted"}
        ):
            # The guard's own stop is confirmed working: the broker owns its trigger, and no fill
            # of an owner's stop can follow from this breach.
            self.deferred_breach_child_id = None
            self.deferred_breach_ts = None
            self.deferred_breach_price = None
            self.deferred_breach_position_qty = None
        return True

    def _hold_unverified_breach(self, price: Decimal | None, whole: Decimal) -> None:
        """Keep a breach against an unverified child pending: no exit, no broker ownership."""
        child_id = str(getattr(self.child, "id", "") or "") if self.child is not None else ""
        if (
            price is not None
            and child_id
            and self._child_unverified()
            and self.deferred_breach_child_id != child_id
        ):
            self._defer_breach_to_child(child_id, price, whole)
        # R15 P1-2b: no timestamp moves here. A held print made no read, so it must not postpone
        # the next one; only the read attempt in _verify_uncertain_child paces it.
        self._note_protection_fault(
            "BREACH_CHILD_UNVERIFIED",
            f"child {child_id or '-'} is kept from its last snapshot; no read has confirmed it",
        )

    def _record_child_fill_lineage(self, *order_ids: str | None) -> None:
        """Retain proven ancestor/successor child IDs until the pending fill reconciles (F1)."""
        for raw_id in order_ids:
            oid = str(raw_id or "")
            if not oid:
                continue
            self.child_fill_event_lineage_ids.pop(oid, None)
            self.child_fill_event_lineage_ids[oid] = None
        while len(self.child_fill_event_lineage_ids) > _BREACH_RECONCILE_CANDIDATE_LIMIT:
            self.child_fill_event_lineage_ids.pop(next(iter(self.child_fill_event_lineage_ids)))

    def _record_breach_replacement_pair(self, order_id: str, replaces: str) -> bool:
        """Record a (order_id, replaces) pair; returns True if materially unseen."""
        if not order_id or not replaces:
            return False
        pair = (order_id, replaces)
        if pair in self.seen_breach_replacement_pairs:
            return False
        self.seen_breach_replacement_pairs[pair] = None
        while len(self.seen_breach_replacement_pairs) > _BREACH_RECONCILE_CANDIDATE_LIMIT:
            self.seen_breach_replacement_pairs.pop(next(iter(self.seen_breach_replacement_pairs)))
        return True

    def _record_breach_candidate_source(
        self,
        *,
        order_id: str,
        replaces: str,
        terminal: bool,
        post_qty: Decimal | None,
        post_remaining: Decimal | None,
    ) -> None:
        if not order_id:
            return
        prev = self.breach_reconcile_candidate_sources.pop(order_id, None)
        if prev is not None:
            prev_rep, prev_term, prev_qty, prev_rem = prev
            replaces = replaces or prev_rep
            if prev_term and not terminal:
                terminal = True
                post_qty = prev_qty if prev_qty is not None else post_qty
                post_remaining = Decimal("0")
            elif prev_term and terminal:
                post_qty = prev_qty if prev_qty is not None else post_qty
                post_remaining = Decimal("0")
            elif terminal:
                post_remaining = Decimal("0")
            else:
                if post_remaining is None:
                    post_remaining = prev_rem
                elif prev_rem is not None:
                    post_remaining = min(prev_rem, post_remaining)
                if post_qty is None:
                    post_qty = prev_qty
        self.breach_reconcile_candidate_sources[order_id] = (
            replaces,
            terminal,
            post_qty,
            Decimal("0") if terminal else post_remaining,
        )
        while len(self.breach_reconcile_candidate_sources) > _BREACH_RECONCILE_CANDIDATE_LIMIT:
            self.breach_reconcile_candidate_sources.pop(
                next(iter(self.breach_reconcile_candidate_sources))
            )

    def _promote_breach_candidate_if_matched(self, cur_child_id: str) -> bool:
        """Promote a REST-reached successor to confirmed fill if it matches a recorded candidate."""
        if not cur_child_id:
            return False
        matched_oid = ""
        matched_meta: tuple[str, bool, Decimal | None, Decimal | None] | None = None
        if cur_child_id in self.breach_reconcile_candidate_sources:
            matched_oid = cur_child_id
            matched_meta = self.breach_reconcile_candidate_sources[cur_child_id]
        else:
            for cand_oid, meta in self.breach_reconcile_candidate_sources.items():
                if meta[0] and meta[0] == cur_child_id:
                    matched_oid = cand_oid
                    matched_meta = meta
                    break
        if matched_meta is None:
            return False
        replaces_id, terminal, post_qty, post_remaining = matched_meta
        self._record_child_fill_event(
            child_id=cur_child_id,
            terminal=terminal,
            confirmed_chain=True,
            post_qty=post_qty,
            post_remaining=post_remaining,
            source_order_id=matched_oid,
            replaces_order_id=replaces_id,
            chain_depth=0 if matched_oid == cur_child_id else 1,
        )
        return True

    def _advance_fill_tracking_to_child(self, prev_child_id: str, new_child: Any) -> None:
        """Carry pending fill/breach tracking when ``self.child`` relinks in its lineage."""
        cur_child_id = str(getattr(new_child, "id", "") or "") if new_child is not None else ""
        if not cur_child_id or cur_child_id == prev_child_id:
            return
        cur_status = _enum_text(getattr(new_child, "status", "")) if new_child is not None else ""
        cur_replaces = str(getattr(new_child, "replaces", "") or "")
        lineage_matched = bool(
            cur_child_id in self.child_fill_event_lineage_ids
            or (cur_replaces and cur_replaces in self.child_fill_event_lineage_ids)
        )
        fill_linked = bool(
            self.child_fill_event_id is not None
            and (
                self.child_fill_event_id == prev_child_id
                or cur_child_id in {self.child_fill_event_source_id, self.child_fill_event_replaces}
                or lineage_matched
                or (
                    cur_replaces
                    and cur_replaces
                    in {
                        self.child_fill_event_id,
                        self.child_fill_event_source_id,
                        self.child_fill_event_replaces,
                    }
                )
            )
        )
        cand_matched = cur_child_id in self.breach_reconcile_candidate_sources or any(
            meta[0] and meta[0] == cur_child_id
            for meta in self.breach_reconcile_candidate_sources.values()
        )
        breach_linked = bool(
            self.breach_reconcile_unlinked_child_id is not None
            and (
                self.breach_reconcile_unlinked_child_id == prev_child_id
                or cur_replaces == self.breach_reconcile_unlinked_child_id
                or lineage_matched
                or cand_matched
                or fill_linked
            )
        )
        if fill_linked or cand_matched or breach_linked:
            self._record_child_fill_lineage(prev_child_id, cur_child_id, cur_replaces)
        if cur_status in {"new", "accepted"}:
            if fill_linked:
                self.child_fill_event_id = cur_child_id
                if cur_child_id in {
                    self.child_fill_event_source_id,
                    self.child_fill_event_replaces,
                }:
                    self.child_fill_event_confirmed_chain = True
                    self.child_fill_event_chain_depth = 0
                    self.child_fill_event_attempts = 0
                elif self.child_fill_event_chain_depth > 0:
                    self.child_fill_event_chain_depth -= 1
            elif cand_matched:
                self._promote_breach_candidate_if_matched(cur_child_id)
            if breach_linked:
                self.breach_reconcile_unlinked_child_id = cur_child_id
                self.breach_reconcile_attempts = 0
                self.breach_reconcile_allowed_attempts = _BREACH_UNRESOLVED_FILL_MAX_CHECKS
        if (
            self.deferred_breach_child_id is not None
            and not (self.deferred_breach_owner_pending or self.deferred_breach_stop_gone)
            and cur_status in {"new", "accepted", "partially_filled", "filled"}
            and (
                self.deferred_breach_child_id == prev_child_id
                or cur_replaces == self.deferred_breach_child_id
                or lineage_matched
                or fill_linked
                or cand_matched
            )
        ):
            self.deferred_breach_child_id = cur_child_id

    def _reconcile_unresolved_breach_child(
        self,
        *,
        long: bool,
    ) -> tuple[bool, bool]:
        """Run one paced breach/rebound reconciliation of ``self.child`` against broker truth.

        Returns ``(should_return, ran_reconcile)``:
        - ``should_return=True`` when transport/open-book outage or stale-book contradiction set
          backoff (without charging an attempt) or broker truth confirmed flat and closed the
          lifecycle.
        - ``ran_reconcile=True`` when either ``fetch()`` resolved the child or a complete,
          consistent open-order book was read and accounted for.
        """
        if self.breach_reconcile_attempts >= self.breach_reconcile_allowed_attempts:
            return False, False
        now_mono = time.monotonic()
        if now_mono - self.last_exit_check < 1:
            return False, False
        now_breach_s = time.time()
        # R11 F6: Require child-linked (confirmed-chain) evidence before allowing speculative
        # reconciliation into the final six exit-reserve slots; an unrelated position drop (such
        # as a scale-out limit fill) must never bypass the reserve floor.
        breach_speculative = not (
            self.child_fill_event_id is not None and self.child_fill_event_confirmed_chain
        )
        if breach_speculative:
            # R11 F5: Enforce a rolling 60-second time-bounded replay budget alongside the 6-slot
            # reserve floor so materially new replacement pairs replenish without unbounded burn.
            cutoff_mono = now_mono - _BREACH_SPECULATIVE_REPLAY_WINDOW_SECS
            self.breach_speculative_probe_timestamps = [
                ts for ts in self.breach_speculative_probe_timestamps if ts > cutoff_mono
            ]
            if (
                len(self.breach_speculative_probe_timestamps)
                >= _BREACH_SPECULATIVE_MAX_PROBES_PER_WINDOW
            ):
                return False, False
        breach_headroom_ok = not breach_speculative or _rate_budget_has_capacity(
            self.lane.rate_budget,
            now_breach_s,
            is_exit=True,
            slots=_scaled_exit_headroom_slots(
                self.lane.rate_budget, _BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS, min_slots=4
            )
            + 1,
        )
        if not (
            breach_headroom_ok and self.lane.rate_budget.try_consume(now_breach_s, is_exit=True)
        ):
            return False, False
        if breach_speculative:
            self.breach_speculative_probe_timestamps.append(now_mono)
        # R8 P1-1 / P1-4 / R9 P1-4..P1-6 / R10 P1-4..P1-6 / R11 F2..F6: Reconcile current position
        # and complete open working orders before deferring a breached/rebound price to a cached
        # ancestor. Transport errors, incomplete open books, and stale-book contradictions NEVER
        # exhaust breach-check attempts; they pace and retry until a truthful complete read answers.
        own_stop = self.stop
        orig_child_id = str(getattr(self.child, "id", "") or "")
        prev_filled_qty = Decimal(self.parent.filled_qty or "0")
        try:
            self.fetch()
        except (APIError, OSError) as exc:
            self.last_exit_check = time.monotonic()
            status_code = getattr(exc, "status_code", None)
            self._note_protection_fault(f"BREACH_RECONCILE_ERROR_{status_code or 'IO'}", exc)
            return True, False
        if str(getattr(self.child, "id", "") or "") != self.own_replace_id:
            self.stop = own_stop
        if self._last_fetch_book_incomplete:
            # R11 F3: Canceled-child discovery could not read a complete open-order book. Keep the
            # last coherent working snapshot and pending breach check without charging an attempt.
            self.last_exit_check = time.monotonic()
            self._note_protection_fault(
                "BREACH_OPEN_BOOK_INCOMPLETE",
                "canceled-child open-order discovery failed or returned incomplete page",
            )
            return True, False
        cur_child_id = str(getattr(self.child, "id", "") or "")
        cur_filled_qty = Decimal(self.parent.filled_qty or "0")
        cur_status = _enum_text(getattr(self.child, "status", "")) if self.child else ""
        if cur_filled_qty < prev_filled_qty:
            self.child_fill_event_position_dropped = True
        if cur_filled_qty < 1 and self._synthetic_parent:
            self.breach_reconcile_checked_child_id = cur_child_id or orig_child_id
            self.breach_reconcile_attempts += 1
            self._clear_child_fill_event()
            self._end_lifecycle_when_flat()
            return True, True
        # R11 F2: Commit successor child + tracking identities atomically right after fetch() and
        # BEFORE open-book verification so an open-book outage after A -> C never severs breach
        # reconciliation or deferred-breach rebound tracking.
        if cur_child_id and cur_child_id != orig_child_id:
            self._record_child_fill_lineage(
                orig_child_id,
                *self._last_fetch_visited_child_ids,
                cur_child_id,
                getattr(self.child, "replaces", None),
            )
            if self.breach_reconcile_unlinked_child_id == orig_child_id:
                self.breach_reconcile_unlinked_child_id = cur_child_id
            if (
                not (self.deferred_breach_owner_pending or self.deferred_breach_stop_gone)
                and self.deferred_breach_child_id == orig_child_id
            ):
                self.deferred_breach_child_id = cur_child_id
            if self.child_fill_event_id == orig_child_id:
                self.child_fill_event_id = cur_child_id
                if cur_child_id in {
                    self.child_fill_event_source_id,
                    self.child_fill_event_replaces,
                }:
                    self.child_fill_event_confirmed_chain = True
                    self.child_fill_event_chain_depth = 0
                elif self.child_fill_event_chain_depth > 0:
                    self.child_fill_event_chain_depth -= 1
            else:
                self._promote_breach_candidate_if_matched(cur_child_id)
        if self.child is not None and cur_status in {"new", "accepted"}:
            # R9 P1-4 / R10 P1-5 / R11 F4: Inspect the complete open-order book for the current
            # child before charging a completed probe or deferring to a cached "new" snapshot.
            open_orders, complete_book = _read_open_order_book(self.lane.trading_client)
            if open_orders is None or not complete_book:
                self.last_exit_check = time.monotonic()
                self._note_protection_fault(
                    "BREACH_OPEN_BOOK_INCOMPLETE",
                    "open-order book read failed or returned incomplete page",
                )
                return True, False
            exit_side_str = "sell" if long else "buy"
            exit_orders = _exit_side_orders(open_orders, self.symbol, exit_side_str)
            still_open = any(
                str(getattr(order, "id", "") or "") == cur_child_id for order in exit_orders
            )
            if not still_open:
                prev_book_child_id = cur_child_id
                self.child = _find_open_broker_stop(
                    self.lane.trading_client,
                    self.symbol,
                    exit_side_str,
                    open_orders=open_orders,
                )
                cur_child_id = str(getattr(self.child, "id", "") or "")
                cur_status = _enum_text(getattr(self.child, "status", "")) if self.child else ""
                if cur_child_id and cur_child_id != prev_book_child_id:
                    # R12 P1-2: Rebind/promote pending fill & breach identities whenever
                    # complete-book discovery changes the tracked child (e.g. A -> C).
                    self._record_child_fill_lineage(
                        orig_child_id,
                        prev_book_child_id,
                        cur_child_id,
                        getattr(self.child, "replaces", None),
                    )
                    if self.breach_reconcile_unlinked_child_id in {
                        orig_child_id,
                        prev_book_child_id,
                    }:
                        self.breach_reconcile_unlinked_child_id = cur_child_id
                    if not (
                        self.deferred_breach_owner_pending or self.deferred_breach_stop_gone
                    ) and self.deferred_breach_child_id in {orig_child_id, prev_book_child_id}:
                        self.deferred_breach_child_id = cur_child_id
                    if self.child_fill_event_id in {orig_child_id, prev_book_child_id}:
                        self.child_fill_event_id = cur_child_id
                        if cur_child_id in {
                            self.child_fill_event_source_id,
                            self.child_fill_event_replaces,
                        }:
                            self.child_fill_event_confirmed_chain = True
                            self.child_fill_event_chain_depth = 0
                        elif self.child_fill_event_chain_depth > 0:
                            self.child_fill_event_chain_depth -= 1
                    else:
                        self._promote_breach_candidate_if_matched(cur_child_id)
            if self.child is not None and cur_status in {"new", "accepted"}:
                open_exit_qty = sum(
                    (_order_remaining_qty(order) or Decimal("0")) for order in exit_orders
                )
                cur_whole = cur_filled_qty.to_integral_value(rounding=ROUND_FLOOR)
                book_contradicts_position = open_exit_qty > cur_filled_qty
                candidate_matches_qty = any(
                    meta[2] is not None
                    and meta[2].to_integral_value(rounding=ROUND_FLOOR) == cur_whole
                    for meta in self.breach_reconcile_candidate_sources.values()
                )
                if not self._confirmed_uncovered_fill_pending(cur_whole) and (
                    book_contradicts_position
                    or (self.child_fill_event_position_dropped and candidate_matches_qty)
                ):
                    # R11 F4 / R12 P1-2: Apply whole-page contradiction check both when the
                    # original child is still open and when complete-book discovery installed a
                    # stale working successor. Keep pending without verifying or exhausting checks.
                    self.last_exit_check = time.monotonic()
                    self._note_protection_fault(
                        "BREACH_OPEN_BOOK_CONTRADICTION",
                        f"open_exit_qty={open_exit_qty} pos={cur_filled_qty}",
                    )
                    return True, False
                if (
                    still_open
                    and cur_filled_qty >= prev_filled_qty
                    and cur_child_id == orig_child_id
                    and not self.child_fill_event_position_dropped
                ):
                    self.breach_reconcile_verified_child_id = cur_child_id
                    self.breach_reconcile_unlinked_child_id = None
        # Count attempt ONLY after either child resolved via fetch() or complete consistent book.
        self.breach_reconcile_checked_child_id = cur_child_id or orig_child_id
        self.breach_reconcile_attempts += 1
        child_resolved = (
            self.child is None or cur_filled_qty < 1 or cur_status not in {"new", "accepted"}
        )
        if child_resolved:
            self._clear_child_fill_event(
                keep_breach_check=self.deferred_breach_child_id is not None and cur_filled_qty >= 1
            )
        return False, True

    def _fill_event_max_attempts(self) -> int:
        if self.child_fill_event_confirmed_chain or self.child_fill_event_position_dropped:
            return _FILL_EVENT_MAX_RETRIES
        return _FALLBACK_FILL_UNCONFIRMED_MAX_RETRIES

    def _record_seen_fallback_fill_key(self, key: tuple[str, ...]) -> None:
        self.seen_fallback_fill_keys.pop(key, None)
        self.seen_fallback_fill_keys[key] = None
        while len(self.seen_fallback_fill_keys) > _FALLBACK_FILL_SEEN_KEYS_LIMIT:
            self.seen_fallback_fill_keys.pop(next(iter(self.seen_fallback_fill_keys)))

    def _record_child_fill_event(
        self,
        *,
        child_id: str,
        terminal: bool,
        confirmed_chain: bool,
        post_qty: Decimal | None,
        post_remaining: Decimal | None,
        source_order_id: str = "",
        replaces_order_id: str = "",
        execution_id: str = "",
        event_ts: datetime | None = None,
        order_filled_qty: Decimal | None = None,
        chain_depth: int = 0,
    ) -> None:
        if not child_id:
            return
        src_id = source_order_id or child_id
        post_whole = (
            post_qty.to_integral_value(rounding=ROUND_FLOOR) if post_qty is not None else None
        )
        # An unconfirmed fallback event attesting 0 whole shares must never trigger a flat shortcut
        # or disturb any tracked fill state.
        if not confirmed_chain and post_whole is not None and post_whole < 1:
            return
        if self.child_fill_event_id == child_id:
            # Rule 1: Unconfirmed fallback events must never alter or overwrite a confirmed event.
            if self.child_fill_event_confirmed_chain and not confirmed_chain:
                return
            # Rule 2: A confirmed-chain event cleanly replaces any prior unconfirmed fallback event.
            if not self.child_fill_event_confirmed_chain and confirmed_chain:
                self.child_fill_event_id = child_id
                self.child_fill_event_source_id = src_id
                self.child_fill_event_replaces = replaces_order_id or None
                self.child_fill_event_execution_id = execution_id or None
                self.child_fill_event_ts = event_ts
                self.child_fill_event_filled_qty = order_filled_qty
                self.child_fill_event_chain_depth = chain_depth
                self.child_fill_event_position_dropped = False
                self.child_fill_event_terminal = terminal
                self.child_fill_event_attempts = 0
                self.child_fill_event_post_qty = post_qty
                self.child_fill_event_post_remaining = Decimal("0") if terminal else post_remaining
                self.child_fill_event_confirmed_chain = True
                return
            existing_src = self.child_fill_event_source_id or self.child_fill_event_id
            # Rule 3: Distinct source orders never overwrite each other's evidence blindly.
            if src_id != existing_src:
                if not confirmed_chain:
                    if self._fill_event_needs_reconcile():
                        return
                else:
                    if chain_depth < self.child_fill_event_chain_depth:
                        return
                    if (
                        chain_depth == self.child_fill_event_chain_depth
                        and event_ts is not None
                        and self.child_fill_event_ts is not None
                        and event_ts <= self.child_fill_event_ts
                    ):
                        return
                self.child_fill_event_id = child_id
                self.child_fill_event_source_id = src_id
                self.child_fill_event_replaces = replaces_order_id or None
                self.child_fill_event_execution_id = execution_id or None
                self.child_fill_event_ts = event_ts
                self.child_fill_event_filled_qty = order_filled_qty
                self.child_fill_event_chain_depth = chain_depth
                self.child_fill_event_position_dropped = False
                self.child_fill_event_terminal = terminal
                self.child_fill_event_attempts = 0
                self.child_fill_event_post_qty = post_qty
                self.child_fill_event_post_remaining = Decimal("0") if terminal else post_remaining
                self.child_fill_event_confirmed_chain = confirmed_chain
                return
            # Rule 4: Same source order — merge monotonically without letting replays or older
            # events overwrite confirmed evidence or reset retry counters, while allowing an
            # enriched replay (even with identical execution UUID) to populate previously absent
            # optional TradeUpdate fields such as position_qty (R8 P1-3).
            if self.child_fill_event_replaces is None and replaces_order_id:
                self.child_fill_event_replaces = replaces_order_id
            if self.child_fill_event_terminal:
                if not terminal:
                    return
                if self.child_fill_event_post_qty is None and post_qty is not None:
                    self.child_fill_event_post_qty = post_qty
                if self.child_fill_event_execution_id is None and execution_id:
                    self.child_fill_event_execution_id = execution_id
                if self.child_fill_event_ts is None and event_ts is not None:
                    self.child_fill_event_ts = event_ts
                if self.child_fill_event_filled_qty is None and order_filled_qty is not None:
                    self.child_fill_event_filled_qty = order_filled_qty
                return
            if terminal:
                # R9 P1-3: Advancing to a new terminal execution must clear the prior partial
                # execution's position_qty when the terminal update omits it, so a subsequent
                # enriched replay of that terminal execution UUID populates the terminal value
                # (including confirmed 0) instead of being shadowed by the earlier partial fill.
                self.child_fill_event_terminal = True
                self.child_fill_event_post_remaining = Decimal("0")
                self.child_fill_event_post_qty = post_qty
                self.child_fill_event_execution_id = execution_id or None
                if event_ts is not None:
                    self.child_fill_event_ts = event_ts
                if order_filled_qty is not None:
                    self.child_fill_event_filled_qty = (
                        order_filled_qty
                        if self.child_fill_event_filled_qty is None
                        else max(self.child_fill_event_filled_qty, order_filled_qty)
                    )
                self.child_fill_event_attempts = 0
                return
            if (
                order_filled_qty is not None
                and self.child_fill_event_filled_qty is not None
                and order_filled_qty < self.child_fill_event_filled_qty
            ):
                return
            if (
                event_ts is not None
                and self.child_fill_event_ts is not None
                and event_ts < self.child_fill_event_ts
            ):
                return
            if execution_id and execution_id == self.child_fill_event_execution_id:
                if self.child_fill_event_post_qty is None and post_qty is not None:
                    self.child_fill_event_post_qty = post_qty
                if self.child_fill_event_post_remaining is None and post_remaining is not None:
                    self.child_fill_event_post_remaining = post_remaining
                if self.child_fill_event_filled_qty is None and order_filled_qty is not None:
                    self.child_fill_event_filled_qty = order_filled_qty
                if self.child_fill_event_ts is None and event_ts is not None:
                    self.child_fill_event_ts = event_ts
                return
            progressed = False
            if order_filled_qty is not None and (
                self.child_fill_event_filled_qty is None
                or order_filled_qty > self.child_fill_event_filled_qty
            ):
                self.child_fill_event_filled_qty = order_filled_qty
                progressed = True
            if post_remaining is not None and (
                self.child_fill_event_post_remaining is None
                or post_remaining < self.child_fill_event_post_remaining
            ):
                self.child_fill_event_post_remaining = post_remaining
                progressed = True
            if progressed:
                self.child_fill_event_post_qty = post_qty
                self.child_fill_event_execution_id = execution_id or None
            elif post_qty is not None and self.child_fill_event_post_qty is None:
                self.child_fill_event_post_qty = post_qty
            if event_ts is not None and (
                self.child_fill_event_ts is None or event_ts > self.child_fill_event_ts
            ):
                self.child_fill_event_ts = event_ts
            return
        self.child_fill_event_id = child_id
        self.child_fill_event_source_id = src_id
        self.child_fill_event_replaces = replaces_order_id or None
        self.child_fill_event_execution_id = execution_id or None
        self.child_fill_event_ts = event_ts
        self.child_fill_event_filled_qty = order_filled_qty
        self.child_fill_event_chain_depth = chain_depth
        self.child_fill_event_position_dropped = False
        self.child_fill_event_terminal = terminal
        self.child_fill_event_attempts = 0
        self.child_fill_event_post_qty = post_qty
        self.child_fill_event_post_remaining = Decimal("0") if terminal else post_remaining
        self.child_fill_event_confirmed_chain = confirmed_chain
        self._record_child_fill_lineage(child_id, src_id, replaces_order_id)

    def _retained_fill_needs_cover_check(self, child_id: str) -> bool:
        """Whether a fill event against the retained breach must not latch directly (R22)."""
        filled_order = self.child_fill_event_source_id or self.child_fill_event_id
        if filled_order and filled_order != child_id:
            return True  # another order's shares: only the whole working-stop book can say
        return self._after_deferred_breach(self.child_fill_event_ts) is False

    def _note_deferred_held_hint(self, post_qty: Decimal | None) -> None:
        """Keep the fewest shares an own fill event attests were held after it (R22)."""
        if post_qty is None:
            return
        whole = abs(post_qty).to_integral_value(rounding=ROUND_FLOOR)
        hint = self.deferred_owner_held_hint
        self.deferred_owner_held_hint = whole if hint is None else min(hint, whole)

    def _hold_retained_fill_for_cover_check(self) -> None:
        """Hand a fill event against the retained breach to the paced resolver (R22/R23)."""
        filled_order = self.child_fill_event_source_id or self.child_fill_event_id
        fill_ts = self.child_fill_event_ts
        self._note_deferred_held_hint(self.child_fill_event_post_qty)
        self._clear_child_fill_event(keep_breach_check=True)
        if filled_order and filled_order != self.deferred_breach_child_id:
            # R23 P1-2: keep deferred_breach_child_id bound to the stop that actually filled
            # (not the replacement working stop adopted at the timer), so the resolver queries
            # the filled stop and a subsequent coverage shortfall never strands gone dormant.
            self.deferred_breach_child_id = filled_order
            self.deferred_lineage_filled.setdefault(filled_order, Decimal(0))
        self.deferred_breach_owner_pending = True
        self._confirm_deferred_own_fill(fill_ts)
        self._note_protection_fault(
            "DEFERRED_STOP_FILL_COVER_CHECK",
            "fill event against the retained breach; held until placed against the breach and "
            "checked against every working stop",
        )

    def _confirmed_uncovered_fill_pending(self, effective_whole: Decimal) -> bool:
        """Whether confirmed fill evidence proves uncovered shares remain on ``self.child``.

        R21 P1-4: a fill event of another order (the stop the breach was deferred to) proves
        nothing about a verified working child outside its lineage that covers every share held
        (an owner's full replacement such as F50).
        """
        if not (self.child_fill_event_confirmed_chain and self._fill_event_needs_reconcile()):
            return False
        if self._fill_event_beside_covering_child(effective_whole):
            return False
        if self.child_fill_event_terminal:
            return True
        post_fill_whole = (
            self.child_fill_event_post_qty.to_integral_value(rounding=ROUND_FLOOR)
            if self.child_fill_event_post_qty is not None
            else effective_whole
        )
        if self.child_fill_event_post_remaining is not None:
            return post_fill_whole > self.child_fill_event_post_remaining
        return post_fill_whole >= 1 and not _stop_covers_position(self.child, post_fill_whole)

    def _has_breach_unresolved_fill_check(self) -> bool:
        """Whether a breached print must reconcile ``self.child`` before deferring to it."""
        if (
            self.child is None
            or not self._synthetic_parent
            or _is_harness_stop(self.child)
            or _enum_text(getattr(self.child, "status", "")) not in {"new", "accepted"}
        ):
            return False
        cur_id = str(getattr(self.child, "id", "") or "")
        if not cur_id:
            return False
        if self.breach_reconcile_unlinked_child_id == cur_id:
            return True
        return self._fill_event_needs_reconcile() and (
            self.child_fill_event_attempts >= self._fill_event_max_attempts()
            or not self.child_fill_event_confirmed_chain
        )

    def _has_pending_child_fill_event(self) -> bool:
        return (
            self.child is not None
            and self.child_fill_event_id is not None
            and str(getattr(self.child, "id", "") or "") == self.child_fill_event_id
            and _enum_text(getattr(self.child, "status", "")) in {"new", "accepted"}
            and self._synthetic_parent
            and not _is_harness_stop(self.child)
        )

    def _fill_event_beside_covering_child(self, effective_whole: Decimal) -> bool:
        """Whether the pending fill event is another order's and ``self.child`` covers (R21)."""
        child = self.child
        if child is None or self._child_unverified() or effective_whole < 1:
            return False
        if _enum_text(getattr(child, "status", "")) not in {"new", "accepted"}:
            return False
        if _order_type_text(child) not in _STOP_ORDER_TYPES:
            return False
        child_id = str(getattr(child, "id", "") or "")
        # The order that filled is the event's source; the event may since have been matched to
        # the current child (R7), which says nothing about whose shares filled.
        filled_order = self.child_fill_event_source_id or self.child_fill_event_id
        replaces = str(getattr(child, "replaces", None) or "")
        if not child_id or not filled_order or filled_order in {child_id, replaces}:
            return False
        # The fill event's own position (the broker's, after the fill) is the shares to cover;
        # the guard's record may still predate it.
        post = self.child_fill_event_post_qty
        held = post.to_integral_value(rounding=ROUND_FLOOR) if post is not None else effective_whole
        return held < 1 or _stop_covers_position(child, held)

    def _fill_event_needs_reconcile(self) -> bool:
        """Whether a pending fill event for ``self.child`` needs a protective exit-reserve read."""
        if not self._has_pending_child_fill_event():
            return False
        if self.child_fill_event_attempts > 0:
            # Already qualified on an earlier attempt; keep retrying until reconciled or capped.
            return True
        recorded = Decimal(self.parent.filled_qty or "0")
        post_qty = self.child_fill_event_post_qty
        if post_qty is not None:
            post_whole = post_qty.to_integral_value(rounding=ROUND_FLOOR)
            if post_whole < 1:
                return False  # Broker trade update attested position is flat (0 whole shares).
            post_rem = self.child_fill_event_post_remaining
            if post_rem is None:
                return True
            return post_rem < post_whole
        effective_qty = (
            max(recorded, self.observed_position_qty)
            if self.observed_position_qty is not None
            else recorded
        )
        if effective_qty < 1:
            return False
        effective_whole = effective_qty.to_integral_value(rounding=ROUND_FLOOR)
        return self.position_grew_since_fetch or not _stop_covers_position(
            self.child, effective_whole
        )

    def _may_take_stop_price(self, stop: Any, whole: Decimal) -> bool:
        """Whether ``stop``'s price may become this guard's stop for all ``whole`` shares.

        A stop that holds every whole share may (#214). So may one with the harness's id (a
        Reg-T relabel included) and the order the guard's own replace returned: the harness sent
        those prices, whatever share count they hold. An owner's stop for part of the shares
        may not: when it fills, the rest stays at the guard's own stop (owner ruling, Item #75).
        """
        return (
            _is_harness_stop(stop)
            or str(getattr(stop, "id", "") or "") == self.own_replace_id
            or _stop_covers_position(stop, whole)
        )

    def fetch(self) -> None:
        broker = self.lane.trading_client
        self.checked = time.monotonic()
        self._last_fetch_book_incomplete = False
        self._last_fetch_child_missing_by_id = False
        self._last_fetch_visited_child_ids = []
        if self._synthetic_parent:
            prev_child_snapshot = self.child
            prev_child_snapshot_id = (
                str(getattr(prev_child_snapshot, "id", "") or "")
                if prev_child_snapshot is not None
                else ""
            )
            prev_child_snapshot_status = (
                _enum_text(getattr(prev_child_snapshot, "status", ""))
                if prev_child_snapshot is not None
                else ""
            )
            try:
                pos = broker.get_open_position(self.symbol)
            except APIError as exc:
                if exc.status_code != 404:
                    raise
                self.parent.filled_qty = "0"
                self.observed_position_qty = None
                self.position_grew_since_fetch = False
                self._clear_child_fill_event()
                return
            raw_qty = abs(Decimal(str(getattr(pos, "qty", "0") or "0")))
            avg_px = getattr(pos, "avg_entry_price", None)
            exit_side_str = "sell" if self.side == "LONG" else "buy"
            # R12 P1-1: Stage child fetch and replacement-chain traversal locally before publishing
            # self.child / filled_qty so a mid-chain transport error (e.g. A -> B -> OSError on C)
            # never strands self.child on intermediate replaced order B while tracking names A.
            staged_child = self.child
            staged_visited: list[str] = []
            unlisted_child_page: list[Any] | None = None
            unlisted_child_page_complete = False
            listed_only_by_page = False
            if staged_child and getattr(staged_child, "id", None):
                try:
                    fetched_child = broker.get_order_by_id(staged_child.id)
                    # R10 P1-9: Never fabricate a missing/blank broker stop_price from self.stop.
                    staged_child = _normalize_broker_stop_child(
                        fetched_child,
                        symbol=self.symbol,
                        exit_side=exit_side_str,
                        stop_price=None,
                    )
                except APIError as exc:
                    if exc.status_code != 404:
                        raise
                    staged_child = None
                    self._last_fetch_child_missing_by_id = True
                    if not self.triggered:
                        # R13 P1: One by-ID 404 is a failed lookup, not terminal evidence. The
                        # open-order page is a second read of the same order: listed there, it
                        # still works and stands in for the by-ID answer. Absent from the page, it
                        # is resolved below with the canceled child, where only a complete page
                        # corroborates that it is gone. A triggered guard keeps the child unset,
                        # so its exit ladder releases shares and submits in the same callback.
                        page, unlisted_child_page_complete = _read_open_order_book(broker)
                        unlisted_child_page = page or []
                        listed_child = next(
                            (
                                order
                                for order in unlisted_child_page
                                if str(getattr(order, "id", "") or "") == prev_child_snapshot_id
                            ),
                            None,
                        )
                        if listed_child is not None:
                            # R15 P1-2a: The listing contradicts the by-ID 404 and may be stale.
                            # Keep the stop, its pending fill and deferred breach, but as
                            # unverified until a fresh read resolves the conflict.
                            unlisted_child_page = None
                            listed_only_by_page = True
                            staged_child = _normalize_broker_stop_child(
                                listed_child,
                                symbol=self.symbol,
                                exit_side=exit_side_str,
                                stop_price=None,
                            )
            visited = set()
            while staged_child and getattr(staged_child, "replaced_by", None):
                if staged_child.id in visited:
                    raise RuntimeError("Cyclic broker replacement chain")
                visited.add(staged_child.id)
                staged_visited.append(str(staged_child.id))
                fetched_rep = broker.get_order_by_id(staged_child.replaced_by)
                staged_child = _normalize_broker_stop_child(
                    fetched_rep,
                    symbol=self.symbol,
                    exit_side=exit_side_str,
                    stop_price=None,
                )
            if staged_child and getattr(staged_child, "id", None) and staged_visited:
                staged_visited.append(str(staged_child.id))
            self.parent.filled_qty = str(raw_qty)
            self.observed_position_qty = None
            self.position_grew_since_fetch = False
            if avg_px not in (None, "", "0", 0):
                self.parent.filled_avg_price = str(avg_px)
            self._last_fetch_visited_child_ids = staged_visited
            self.child = staged_child
            # R14: this read settles the child unless the incomplete-page branch below keeps it;
            # R15: a child only a page listed, against a by-ID 404, stays unverified too.
            self.unverified_child_id = (
                str(getattr(staged_child, "id", "") or "") or None
                if listed_only_by_page and staged_child is not None
                else None
            )
            if self.child or unlisted_child_page is not None:
                child_status = _enum_text(getattr(self.child, "status", ""))
                if child_status in {"new", "accepted", "partially_filled", "filled"}:
                    child_px = runner._positive_decimal(getattr(self.child, "stop_price", None))
                    # Judged against the position just read: an owner's stop that filled, or
                    # holds part of the shares, leaves the rest at the guard's own stop.
                    if (
                        child_px is not None
                        and not self._child_unverified()
                        and not self._has_pending_child_fill_event()
                        and not self._has_breach_unresolved_fill_check()
                        and self._may_take_stop_price(
                            self.child, raw_qty.to_integral_value(rounding=ROUND_FLOOR)
                        )
                    ):
                        better = max if self.side == "LONG" else min
                        self.stop = better(self.stop, child_px)
                elif unlisted_child_page is not None or child_status in {
                    "rejected",
                    "canceled",
                    "expired",
                }:
                    # R11 F3 / R12 P1-3: Propagate open-book completeness through canceled-child
                    # discovery; never accept a partial/weaker visible stop on a saturated page.
                    # R13 P1: A child missing by ID is resolved from the page that did not list it.
                    found, book_complete = _find_open_broker_stop_with_completeness(
                        broker,
                        self.symbol,
                        exit_side_str,
                        open_orders=unlisted_child_page,
                        complete_book=unlisted_child_page_complete,
                    )
                    if book_complete:
                        ended_ids = (
                            prev_child_snapshot_id,
                            str(getattr(self.child, "id", "") or "") if self.child else "",
                        )
                        snapshot_filled = (
                            _parse_finite_decimal(getattr(self.child, "filled_qty", None))
                            if self.child is not None
                            else None
                        )
                        ended_how = self._deferred_stop_ended(
                            ended_ids,
                            raw_qty,
                            missing_by_id=unlisted_child_page is not None,
                            snapshot_filled_qty=snapshot_filled,
                        )
                        if ended_how:
                            # R14 P1-4 / R15 P1-3/P1-4: The stop that owned a retained breach
                            # ended after filling (its own terminal snapshot or fill event), so
                            # shares it left are past the breached print. Keep that breach for
                            # the next print to latch. R17: after a 404 with fewer shares held
                            # and no evidence of its own, keep it pending: not latched, and no
                            # owner order released, until the stop's own evidence settles it.
                            ended_fill_ts = self.child_fill_event_ts
                            ended_post_qty = self.child_fill_event_post_qty
                            # R22: a breach already latched from the stop's own confirmed fill
                            # (the cover check found shares uncovered) stays latched; this read
                            # of the same ended stop never demotes it to pending.
                            latched = self.deferred_breach_stop_gone
                            self._clear_child_fill_event(keep_breach_check=True)
                            self.deferred_breach_stop_gone = latched or ended_how == "filled"
                            self.deferred_breach_owner_pending = (
                                not self.deferred_breach_stop_gone
                                and ended_how in {"pending", "confirmed"}
                            )
                            if ended_how == "confirmed" and self.deferred_breach_owner_pending:
                                # R21 P1-3/P1-4: the stop's own fill is confirmed; the next
                                # print latches it only if working stops leave shares uncovered.
                                # R22: its event time is kept, so the resolver can still place
                                # it against the breach if the anchor was unreadable here.
                                self._note_deferred_held_hint(ended_post_qty)
                                self._confirm_deferred_own_fill(ended_fill_ts)
                            if ended_how == "pending" and self.deferred_breach_owner_pending:
                                self._note_protection_fault(
                                    "DEFERRED_STOP_OWNER_UNCONFIRMED",
                                    "stop missing by ID with fewer shares held; held until its "
                                    "own fill or a by-ID read settles it",
                                )
                        else:
                            self._clear_child_fill_event(
                                keep_breach_check=bool(
                                    self.triggered
                                    or self.deferred_breach_owner_pending
                                    or self.deferred_breach_stop_gone
                                    or self.deferred_residual_exit
                                    or self.deferred_late_own_fill_confirmed
                                )
                            )
                        self.child = found
                        if found is not None:
                            self._observe_order_provenance(found)
                    else:
                        self._last_fetch_book_incomplete = True
                        if (
                            not self.triggered
                            and prev_child_snapshot is not None
                            and prev_child_snapshot_status
                            in {"new", "accepted", "pending_new", "pending_replace"}
                        ):
                            # R14 P1-2 / P1-3: Keep the last snapshot, a pending replacement
                            # included, but only as unverified: it is neither working cover nor
                            # gone until a read confirms it.
                            self.child = prev_child_snapshot
                            self.unverified_child_id = prev_child_snapshot_id or None
                            if prev_child_snapshot_id:
                                self.breach_reconcile_unlinked_child_id = prev_child_snapshot_id
                        else:
                            self._clear_child_fill_event()
                            self.child = None
            return
        self.parent = broker.get_order_by_id(self.parent.id, GetOrderByIdRequest(nested=True))
        visited_parent: set[Any] = set()
        while self.parent and getattr(self.parent, "replaced_by", None):
            if self.parent.id in visited_parent:
                raise RuntimeError("Cyclic broker replacement chain")
            visited_parent.add(self.parent.id)
            self.parent = broker.get_order_by_id(
                self.parent.replaced_by, GetOrderByIdRequest(nested=True)
            )
        self.child = next((leg for leg in self.parent.legs or [] if leg.stop_price), None)
        visited = set()
        while self.child and self.child.replaced_by:
            if self.child.id in visited:
                raise RuntimeError("Cyclic broker replacement chain")
            visited.add(self.child.id)
            self.child = broker.get_order_by_id(self.child.replaced_by)
        if self.child:
            if self.child.symbol != self.symbol or self.child.side.value != (
                "sell" if self.side == "LONG" else "buy"
            ):
                raise PermissionError("Protective child disagrees with its owned parent")
            self._observe_order_provenance(self.child)
            if _enum_text(getattr(self.child, "status", "")) in {
                "new",
                "accepted",
                "partially_filled",
                "filled",
            }:
                child_px = runner._positive_decimal(getattr(self.child, "stop_price", None))
                if child_px is not None:
                    better = max if self.side == "LONG" else min
                    self.stop = better(self.stop, child_px)
        entry_px = self._reference_entry_price()
        self._note_partial_first_fill()
        if entry_px is not None:
            self.lock_tier = max(
                int(self.lock_tier),
                _infer_lock_tier(entry_px, self.initial, self.stop, self.side),
            )
            if self.lock_tier >= 1:
                self.fast_sell_armed = True

    def note_nbbo_quote(
        self,
        bid: Any,
        ask: Any,
        *,
        quote_ts: Any = None,
        now_mono: float | None = None,
    ) -> bool:
        """Cache one valid NBBO (positive bid <= ask) for the early below-entry corroboration."""
        bid_d = _parse_positive_decimal(bid)
        ask_d = _parse_positive_decimal(ask)
        if bid_d is None or ask_d is None or bid_d > ask_d:
            return False
        self.nbbo_quote = (
            bid_d,
            ask_d,
            time.monotonic() if now_mono is None else now_mono,
            _as_utc(quote_ts),
        )
        return True

    def _fresh_nbbo(self, now_mono: float | None = None) -> tuple[Decimal, Decimal] | None:
        """The cached NBBO when at most 5 s old by receipt and by exchange time vs the print."""
        quote = self.nbbo_quote
        if quote is None:
            return None
        bid, ask, recv_mono, quote_ts = quote
        now = time.monotonic() if now_mono is None else now_mono
        if not 0.0 <= now - recv_mono <= EARLY_BELOW_ENTRY_NBBO_MAX_AGE_SECS:
            return None
        if quote_ts is not None and self.last_trade_ts is not None:
            gap = abs((self.last_trade_ts - quote_ts).total_seconds())
            if gap > EARLY_BELOW_ENTRY_NBBO_MAX_AGE_SECS:
                return None
        return bid, ask

    def _early_below_entry_v1_eligible(self) -> bool:
        """Spec §1.1: flag on a PAPER non-live lane, and a lifecycle the harness opened itself."""
        if not paper_early_below_entry_autosell_enabled(self.lane):
            return False
        return not (
            self.adopted_external
            or self._synthetic_parent
            or self.entry_origin == _ADOPTED_EXTERNAL_ORIGIN
            or self.adoption_anchor_price is not None
            or str(self.client_id).startswith("adopted-")
        )

    def _early_below_entry_elapsed_secs(self) -> Decimal | None:
        """Seconds from the broker fill to the print being judged; None when unknowable.

        The print's exchange time is the clock when the guard has one, so a skewed host clock
        cannot shorten the grace. A missing, naive or future ``filled_at`` gives None, except
        when ``filled_at`` is None on a partial fill with a valid tz-aware ``first_fill_utc``.
        """
        filled_at = getattr(self.parent, "filled_at", None)
        if not isinstance(filled_at, datetime) or filled_at.tzinfo is None:
            if (
                filled_at is None
                and isinstance(self.first_fill_utc, datetime)
                and self.first_fill_utc.tzinfo is not None
            ):
                filled_at = self.first_fill_utc
            else:
                return None
        now_ref = self.last_trade_ts or datetime.now(UTC)
        elapsed = Decimal(str((now_ref - filled_at).total_seconds()))
        return elapsed if elapsed >= Decimal("0") else None

    def _early_below_entry_tolerance_pct(
        self, session: str, nbbo: tuple[Decimal, Decimal] | None
    ) -> Decimal:
        """Spec §1.3 spread tolerance, clamped to ``min(non_noise_min_trail_pct, 2.00 %)``."""
        floor, cap, fallback = (
            EARLY_BELOW_ENTRY_RTH_TOLERANCE if session == "RTH" else EARLY_BELOW_ENTRY_EXT_TOLERANCE
        )
        spread_pct: Decimal | None = None
        if nbbo is not None:
            bid, ask = nbbo
            mid = (bid + ask) / Decimal("2")
            if mid > Decimal("0"):
                spread_pct = (ask - bid) / mid
        elif (
            self.spread_bps.is_finite()
            and self.spread_bps > Decimal("0")
            and self.spread_bps != _GUARD_DEFAULT_SPREAD_BPS
        ):
            spread_pct = self.spread_bps / Decimal("10000")
        tolerance = (
            fallback if spread_pct is None else max(floor, min(cap, Decimal("1.0") * spread_pct))
        )
        return min(tolerance, self.non_noise_min_trail_pct, risk.MAX_STOP_LOSS_PCT)

    def _evaluate_adverse_below_entry_cut(
        self,
        price: Decimal,
        entry_px: Decimal | None,
        *,
        eff_lock_tier: int,
        filled: Decimal,
        session: str = "RTH",
    ) -> bool:
        """Causal early cut before the full initial stop while lock_tier == 0.

        ``EARLY_BELOW_ENTRY_V1`` (PAPER flag, harness-opened lifecycles): a spread tolerance
        under the broker fill price, after a 5 s settle grace, confirmed by two prints, one
        print with the macro regime against the position, or one print at twice the tolerance.
        Everything else keeps ``LEGACY_NON_NOISE_TRAIL``: ``non_noise_min_trail_pct`` and three
        prints (or one with the regime against). Neither path touches the resting broker stop;
        the exit goes through ``_run_exit_ladder``.
        """
        self._adverse_cut_candidate = None
        if (
            self.triggered
            or filled <= Decimal("0")
            or entry_px is None
            or entry_px <= Decimal("0")
            or eff_lock_tier > 0
            or self.fast_sell_armed
            or self.non_noise_min_trail_pct <= Decimal("0")
        ):
            self.adverse_below_entry_ticks = 0
            return False
        long = self.side == "LONG"
        opposing_regime = self.adverse_macro_regime is not None and (
            (long and self.adverse_macro_regime < 0) or (not long and self.adverse_macro_regime > 0)
        )
        if self._early_below_entry_v1_eligible():
            fill_px = self._filled_entry_price()
            if fill_px is None:
                self.adverse_below_entry_ticks = 0
                return False
            if self.last_price_source == "REST_QUOTE":
                # A protective NBBO mark from the REST keepalive is not a trade print: it
                # neither confirms nor resets the early cut (its quote refreshed the NBBO).
                return False
            elapsed = self._early_below_entry_elapsed_secs()
            if elapsed is None or elapsed < EARLY_BELOW_ENTRY_GRACE_SECS:
                self.adverse_below_entry_ticks = 0
                return False
            nbbo = self._fresh_nbbo()
            tolerance = self._early_below_entry_tolerance_pct(session, nbbo)
            if long:
                adverse_pct = (fill_px - price) / fill_px
                adverse = price <= fill_px * (Decimal("1") - tolerance) and (
                    nbbo is None or nbbo[0] <= fill_px
                )
            else:
                adverse_pct = (price - fill_px) / fill_px
                adverse = price >= fill_px * (Decimal("1") + tolerance) and (
                    nbbo is None or nbbo[1] >= fill_px
                )
            if not adverse:
                self.adverse_below_entry_ticks = 0
                return False
            self.adverse_below_entry_ticks += 1
            fired = (
                self.adverse_below_entry_ticks >= EARLY_BELOW_ENTRY_MIN_TICKS
                or opposing_regime
                or adverse_pct >= EARLY_BELOW_ENTRY_SHARP_FAILURE_MULT * tolerance
            )
            if fired:
                self._adverse_cut_candidate = {
                    "mode": ADVERSE_CUT_MODE_EARLY_V1,
                    "tolerance_pct": tolerance,
                    "entry_px": fill_px,
                    "adverse_pct": adverse_pct,
                    "elapsed_secs": elapsed,
                }
            return fired
        adverse_pct = (entry_px - price) / entry_px if long else (price - entry_px) / entry_px
        if adverse_pct < self.non_noise_min_trail_pct:
            self.adverse_below_entry_ticks = 0
            return False
        self.adverse_below_entry_ticks += 1
        fired = opposing_regime or self.adverse_below_entry_ticks >= ADVERSE_BELOW_ENTRY_MIN_TICKS
        if fired:
            self._adverse_cut_candidate = {
                "mode": ADVERSE_CUT_MODE_LEGACY,
                "tolerance_pct": self.non_noise_min_trail_pct,
                "entry_px": entry_px,
                "adverse_pct": adverse_pct,
                "elapsed_secs": self._early_below_entry_elapsed_secs(),
            }
        return fired

    def _latch_adverse_cut_attribution(self, price: Decimal) -> None:
        """Record the §3.1 attribution of the cut that just latched ``ADVERSE_BELOW_ENTRY_CUT``."""
        cand = self._adverse_cut_candidate or {}
        bps = Decimal("10000")
        q = Decimal("0.0001")
        self.adverse_cut_mode = str(cand.get("mode") or ADVERSE_CUT_MODE_LEGACY)
        tol = cand.get("tolerance_pct")
        self.adverse_cut_tolerance_bps = (tol * bps).quantize(q) if tol is not None else None
        self.adverse_cut_entry_px = cand.get("entry_px")
        adv = cand.get("adverse_pct")
        self.adverse_cut_excursion_bps = (adv * bps).quantize(q) if adv is not None else None
        elapsed = cand.get("elapsed_secs")
        self.adverse_cut_elapsed_secs = (
            elapsed.quantize(Decimal("0.001")) if elapsed is not None else None
        )
        self.adverse_cut_trigger_px = price
        self._adverse_cut_candidate = None

    def adverse_cut_attribution(self) -> dict[str, Any]:
        """The §3.1 attribution fields as JSON-safe values (all None while no cut fired)."""

        def _f(val: Decimal | None) -> float | None:
            return float(val) if val is not None else None

        return {
            "adverse_cut_mode": self.adverse_cut_mode,
            "adverse_cut_tolerance_bps": _f(self.adverse_cut_tolerance_bps),
            "adverse_cut_entry_px": _f(self.adverse_cut_entry_px),
            "adverse_cut_trigger_px": _f(self.adverse_cut_trigger_px),
            "adverse_cut_excursion_bps": _f(self.adverse_cut_excursion_bps),
            "adverse_cut_elapsed_secs": _f(self.adverse_cut_elapsed_secs),
        }

    def on_price(
        self,
        price: Decimal,
        session: str,
        *,
        reconcile_input: conviction.ExtremeVolumeReconcileInput | None = None,
        unprotected_shares_count: int = 0,
    ) -> None:
        """Tighten a native stop or supervise a collared extended-session exit."""
        if self.lifecycle_closed:
            return  # Broker truth said flat: this lifecycle must not act on a later position.
        prev_price = self.last_price
        self.last_price = price
        self.last_price_mono = time.monotonic()
        self._note_partial_first_fill()
        if session == "RTH" and self.child is not None:
            self._note_observed_stop_elections((self.child,), price, session)
        # R17 P1-1: a deferred stop that went missing with fewer shares held is settled by its
        # own by-ID answer before any print may act on it, so no owner order is cancelled on an
        # inferred fill.
        self._resolve_pending_deferred_owner(price=price, session=session)
        long = self.side == "LONG"
        better = max if long else min
        behind = (lambda a, b: a < b) if long else (lambda a, b: a > b)
        breached_pre = price <= self.stop if long else price >= self.stop
        pre_recorded = Decimal(self.parent.filled_qty or "0").to_integral_value(
            rounding=ROUND_FLOOR
        )
        pre_effective_whole = (
            max(
                pre_recorded,
                self.observed_position_qty.to_integral_value(rounding=ROUND_FLOOR),
            )
            if self.observed_position_qty is not None
            else pre_recorded
        )
        cur_pre_id = str(getattr(self.child, "id", "") or "") if self.child is not None else ""
        cur_pre_status = (
            _enum_text(getattr(self.child, "status", "")) if self.child is not None else ""
        )
        # R14 P1-4 / R23 P1-2: The stop that owned a retained breach ended after filling while
        # shares it left remain uncovered (Guard.fetch or _latch_confirmed_deferred_fill confirmed
        # it against the complete open-order book); this print latches it.
        deferred_stop_gone = bool(
            self.deferred_breach_stop_gone
            and self.deferred_breach_child_id is not None
            and self._synthetic_parent
            and pre_effective_whole >= 1
        )
        if (
            not self.triggered
            and breached_pre
            and self._synthetic_parent
            and self.child is not None
            and cur_pre_id
            and (
                (not _is_harness_stop(self.child) and cur_pre_status in {"new", "accepted"})
                # R14 P1-2: an unverified child, the guard's own stop included, keeps its breach.
                or self._child_unverified()
            )
            and not deferred_stop_gone
        ):
            # R10 P1-8 / P1-4: Capture sole-breach facts BEFORE any fallible speculative or
            # status fetch so a transient broker 500 cannot preempt breach capture. Liquidation is
            # still authorized ONLY after matching uncovered-fill evidence is confirmed.
            self._defer_breach_to_child(cur_pre_id, price, pre_effective_whole)
        retained_breach = bool(
            self.deferred_breach_child_id is not None
            and self.child is not None
            and cur_pre_id == self.deferred_breach_child_id
        )
        broker_confirmed_uncovered_child = bool(
            self.child is not None
            and self._synthetic_parent
            and not _is_harness_stop(self.child)
            and cur_pre_status in {"partially_filled", "filled"}
            and pre_effective_whole >= 1
            and not _stop_covers_position(self.child, pre_effective_whole)
        )
        if (
            not self.triggered
            and not deferred_stop_gone
            and retained_breach
            and self.deferred_breach_mono is not None
            and self._confirmed_uncovered_fill_pending(pre_effective_whole)
            and self._retained_fill_needs_cover_check(cur_pre_id)
        ):
            # R22 P1-1/P1-2 / R23 P1-1: whether this print breaches or rebounds, a fill event of
            # another order than the current child (an owner's split cover took over), or one timed
            # strictly before the breach, never latches here. It is handed to the paced resolver
            # like any notice: placed against the breach (history settles nothing) and latched only
            # through the complete-page working-cover check, which sums every working stop. The
            # retained stop's own fill since the breach still latches at once (R8 P1-6 / R10 P1-8).
            self._hold_retained_fill_for_cover_check()
        if not self.triggered and (
            deferred_stop_gone
            or (
                (breached_pre or retained_breach)
                and (
                    self._confirmed_uncovered_fill_pending(pre_effective_whole)
                    or (retained_breach and broker_confirmed_uncovered_child)
                )
            )
        ):
            # R8 P1-6 / R9 P1-7 / R10 P1-7: Latch a breached (or deferred-breach) guard from
            # confirmed fill or broker-confirmed partially_filled/filled uncovered-share evidence
            # BEFORE any fallible broker refresh so a transient HTTP 500 on the sole breached
            # print or first recovery read cannot lose the trigger.
            latch_px = (
                price
                if breached_pre
                else (
                    self.deferred_breach_price if self.deferred_breach_price is not None else price
                )
            )
            self.triggered = True
            self.trigger_cause = (
                "FAST_SELL_GAIN_PROTECT"
                if self.fast_sell_armed and self.is_exit_in_profit(latch_px)
                else "STOP_BREACH"
            )
            if deferred_stop_gone and self.deferred_residual_exit:
                self.deferred_residual_breach_id = self.deferred_breach_child_id
                self.deferred_residual_breach_price = latch_px
            else:
                self.deferred_residual_exit = False
                self.deferred_residual_breach_id = None
                self.deferred_residual_breach_price = None
            self.deferred_breach_child_id = None
            self.deferred_breach_ts = None
            self.deferred_breach_price = None
            self.deferred_breach_stop_gone = False
            self.deferred_breach_owner_pending = False
            self.breach_reconcile_unlinked_child_id = None
            self.save()
        fetched_now = False
        if (
            self.parent.status.value not in TERMINAL
            or (
                self.child is not None
                and (
                    self.child.status.value in {"held", "pending_replace", "pending_new"}
                    or (
                        self.child.status.value in {"new", "accepted"}
                        and runner._positive_decimal(getattr(self.child, "stop_price", None))
                        is None
                    )
                )
            )
        ) and (
            time.monotonic() - self.checked >= 1
            # A status read never takes a slot of the exit reserve (R14).
            and _consume_read_slot(self.lane, time.time())
        ):
            fetched_now = True
            self.fetch()
        elif (
            not self.triggered
            and self._fill_event_needs_reconcile()
            and self.child_fill_event_attempts < self._fill_event_max_attempts()
        ):
            now_s = time.time()
            speculative_unconfirmed = (
                not self.child_fill_event_confirmed_chain
                and not self.child_fill_event_position_dropped
            )
            final_reserve_floor_ok = self.child_fill_event_confirmed_chain or (
                _rate_budget_has_capacity(
                    self.lane.rate_budget,
                    now_s,
                    is_exit=True,
                    slots=_scaled_exit_headroom_slots(
                        self.lane.rate_budget,
                        _BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS,
                        min_slots=4,
                    )
                    + 1,
                )
            )
            speculative_allowed = final_reserve_floor_ok and (
                not speculative_unconfirmed
                or (
                    self.fallback_fill_unresolved_reads
                    < _FALLBACK_FILL_MAX_UNRESOLVED_READS_PER_GUARD
                    and _rate_budget_has_capacity(
                        self.lane.rate_budget,
                        now_s,
                        is_exit=True,
                        slots=_scaled_exit_headroom_slots(
                            self.lane.rate_budget,
                            _SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS,
                            min_slots=4,
                        )
                        + 1,
                    )
                )
            )
            if not speculative_allowed:
                # R8 P1-4 / P1-5 / R11 F6: Preserve exit-reserve headroom on clear-side prints
                # while arming a bounded breach-time check of position and open orders.
                cur_id = str(getattr(self.child, "id", "") or "")
                if cur_id:
                    self.breach_reconcile_unlinked_child_id = cur_id
                    self._record_child_fill_lineage(cur_id)
            elif self.lane.rate_budget.try_consume(now_s, is_exit=True):
                # The broker reported a fill of an owner's stop that leaves uncovered shares, while
                # this guard still holds the stop as working. Keep the pending event across
                # transient read faults or a lagging pre-fill snapshot up to a bounded retry count
                # from the exit reserve until reconciliation accounts for it (owner ruling, #75).
                self.child_fill_event_attempts += 1
                counted_unresolved = speculative_unconfirmed
                if counted_unresolved:
                    self.fallback_fill_unresolved_reads += 1
                own_stop = self.stop
                prev_child_id = str(getattr(self.child, "id", "") or "")
                prev_filled_qty = Decimal(self.parent.filled_qty or "0")
                fetched_now = True
                self.fetch()
                if str(getattr(self.child, "id", "") or "") != self.own_replace_id:
                    # The read ends the wait; it raises the stop to no price but the guard's own.
                    # A stop that holds every share left (the owner sold the others first, unseen
                    # by this guard's share count) sets no exit for the rest, as on main.
                    self.stop = own_stop
                if self._last_fetch_book_incomplete:
                    self.child_fill_event_attempts = max(0, self.child_fill_event_attempts - 1)
                    if counted_unresolved:
                        self.fallback_fill_unresolved_reads = max(
                            0, self.fallback_fill_unresolved_reads - 1
                        )
                else:
                    cur_child_id = str(getattr(self.child, "id", "") or "")
                    cur_filled_qty = Decimal(self.parent.filled_qty or "0")
                    child_resolved = (
                        self.child is None
                        or cur_filled_qty < 1
                        or _enum_text(getattr(self.child, "status", "")) not in {"new", "accepted"}
                    )
                    position_dropped = cur_filled_qty < prev_filled_qty
                    if position_dropped:
                        self.child_fill_event_position_dropped = True
                    if counted_unresolved and (
                        child_resolved or cur_child_id != prev_child_id or position_dropped
                    ):
                        self.fallback_fill_unresolved_reads = max(
                            0, self.fallback_fill_unresolved_reads - 1
                        )
                    if child_resolved:
                        self._clear_child_fill_event(
                            keep_breach_check=retained_breach and cur_filled_qty >= 1
                        )
                        if (
                            retained_breach
                            and not self.triggered
                            and cur_filled_qty >= 1
                            and self._synthetic_parent
                        ):
                            post_whole = cur_filled_qty.to_integral_value(rounding=ROUND_FLOOR)
                            post_status = (
                                _enum_text(getattr(self.child, "status", "")) if self.child else ""
                            )
                            if self.child is None or (
                                post_status in {"partially_filled", "filled"}
                                and not _stop_covers_position(self.child, post_whole)
                            ):
                                latch_px = (
                                    self.deferred_breach_price
                                    if self.deferred_breach_price is not None
                                    else price
                                )
                                self.triggered = True
                                self.trigger_cause = (
                                    "FAST_SELL_GAIN_PROTECT"
                                    if self.fast_sell_armed and self.is_exit_in_profit(latch_px)
                                    else "STOP_BREACH"
                                )
                                self.deferred_breach_child_id = None
                                self.deferred_breach_ts = None
                                self.deferred_breach_price = None
                                self.breach_reconcile_unlinked_child_id = None
                                self.save()
                    else:
                        if cur_child_id and cur_child_id != prev_child_id:
                            self._record_child_fill_lineage(
                                prev_child_id,
                                *self._last_fetch_visited_child_ids,
                                cur_child_id,
                                getattr(self.child, "replaces", None),
                            )
                            if (
                                not (
                                    self.deferred_breach_owner_pending
                                    or self.deferred_breach_stop_gone
                                )
                                and self.deferred_breach_child_id == prev_child_id
                            ):
                                self.deferred_breach_child_id = cur_child_id
                            if self.breach_reconcile_unlinked_child_id == prev_child_id:
                                self.breach_reconcile_unlinked_child_id = cur_child_id
                        if (
                            self.child_fill_event_id == prev_child_id
                            and cur_child_id
                            and cur_child_id != prev_child_id
                        ):
                            # R8 P1-2: fetch() followed broker replaced_by links to a successor
                            # whose read still lagged working; promote identity if REST reached
                            # the reported fill source (or its immediate predecessor), including
                            # on the last read.
                            self.child_fill_event_id = cur_child_id
                            if cur_child_id in {
                                self.child_fill_event_source_id,
                                self.child_fill_event_replaces,
                            }:
                                self.child_fill_event_confirmed_chain = True
                                self.child_fill_event_chain_depth = 0
                            elif self.child_fill_event_chain_depth > 0:
                                self.child_fill_event_chain_depth -= 1
                        if (
                            not self.child_fill_event_confirmed_chain
                            and self.child_fill_event_attempts >= self._fill_event_max_attempts()
                        ):
                            # R8 P1-1: Clear-side read budget expired. Arm a bounded breach-time
                            # check before deferring to this ancestor, and retain the unresolved
                            # fill event whenever broker position dropped so stale ancestor A can
                            # never look like full cover or pull guard.stop tighter on clear-side
                            # prints.
                            if cur_child_id:
                                self.breach_reconcile_unlinked_child_id = cur_child_id
                                self._record_child_fill_lineage(cur_child_id)
                            if not self.child_fill_event_position_dropped:
                                self._clear_child_fill_event(keep_breach_check=True)
        sched_name, schedule = engine.select_pooled_trailing_schedule(self.natr)
        self.trailing_schedule = sched_name
        profile = engine.get_session_protection_profile(session, schedule)
        entry_px = self._reference_entry_price()
        ref_px = entry_px if entry_px is not None else self.initial
        trail_spec = self._trail_spec(session, ref_px)
        self.non_noise_min_trail_pct = self._effective_non_noise_min_trail_pct(
            session, ref_px, trail_spec
        )
        self.execution_mechanism = str(trail_spec["execution_mechanism"])

        guard_manifest_dir = getattr(self.lane, "manifest_dir", None) or getattr(
            getattr(self.lane, "duckdb_path", None), "parent", None
        )
        is_paper_lane = getattr(self.lane, "environment", "") == "PAPER"
        fee_buffer_pct = _session_fee_buffer_pct(guard_manifest_dir, session)
        eff_be_trigger, session_be_floor, fb_policy_active = (
            _resolve_be_activation_excursion_and_floor(
                guard_manifest_dir,
                entry_px=ref_px,
                initial_stop=self.initial,
                side=self.side,
                session=session,
                default_be_trigger_pct=trail_spec["adaptive_breakeven_trigger_pct"],
            )
        )
        fast_sell_gain_protect_pct = eff_be_trigger
        if is_paper_lane:
            # PAPER-only (PROSPECTIVE_PAPER_UNFITTED_PRIOR): cap BE/fast-sell activation
            # while strictly enforcing > session round-trip fee_buffer_pct.
            min_lossless_trigger = fee_buffer_pct + Decimal("0.0005")
            eff_be_trigger = max(
                min_lossless_trigger, min(eff_be_trigger, PAPER_BE_TRIGGER_MAX_PCT)
            )
            fast_sell_gain_protect_pct = max(
                min_lossless_trigger,
                min(eff_be_trigger, PAPER_FAST_SELL_GAIN_PROTECT_MAX_PCT),
            )
        fav_gain_pct = Decimal("0")
        if entry_px is not None:
            base_peak = (
                self.peak_favorable_px if self.peak_favorable_px > Decimal("0") else entry_px
            )
            self.peak_favorable_px = better(base_peak, better(entry_px, price))
            fav_gain = (
                (self.peak_favorable_px - entry_px) if long else (entry_px - self.peak_favorable_px)
            )
            fav_gain_pct = fav_gain / entry_px
            if fav_gain_pct >= (fast_sell_gain_protect_pct if is_paper_lane else eff_be_trigger):
                self.fast_sell_armed = True
            if fav_gain_pct >= trail_spec["peak_climax_reverse_trigger_pct"]:
                self.peak_reverse_armed = True

        breached = price <= self.stop if long else price >= self.stop
        if not breached and self.fast_sell_armed and self.peak_favorable_px > Decimal("0"):
            pullback_pct = (
                (self.peak_favorable_px - price) / self.peak_favorable_px
                if long
                else (price - self.peak_favorable_px) / self.peak_favorable_px
            )
            eff_giveback = self.non_noise_min_trail_pct
            if entry_px is not None and eff_giveback > Decimal("0"):
                fav_gain_pct_now = (
                    (self.peak_favorable_px - entry_px)
                    if long
                    else (entry_px - self.peak_favorable_px)
                ) / entry_px
                if fav_gain_pct_now >= Decimal("0.0300"):
                    eff_giveback = min(eff_giveback, Decimal("0.0025"))
                elif fav_gain_pct_now >= Decimal("0.0150"):
                    eff_giveback = min(eff_giveback, Decimal("0.0035"))
            if pullback_pct >= eff_giveback:
                if is_paper_lane:
                    nbbo = self._fresh_nbbo()
                    nbbo_confirms = nbbo is None or (
                        nbbo[0] < self.peak_favorable_px
                        if long
                        else nbbo[1] > self.peak_favorable_px
                    )
                    momentum_turn = prev_price is None or (
                        price < prev_price if long else price > prev_price
                    )
                    net_gain_pct = (
                        ((price - entry_px) / entry_px if long else (entry_px - price) / entry_px)
                        if entry_px is not None and entry_px > Decimal("0")
                        else Decimal("0")
                    )
                    if nbbo_confirms and momentum_turn and net_gain_pct > fee_buffer_pct:
                        breached = True
                else:
                    breached = True
        filled = Decimal(self.parent.filled_qty or "0")
        if (
            filled > Decimal("0")
            and not self.triggered
            and not self.reverse_flatten
            and self.reverse_candidate is None
            and self.regt_trim_target_qty != 0
        ):
            eff_req = reconcile_input or self._build_extreme_volume_reconcile_input(
                price,
                session,
                unprotected_shares_count=unprotected_shares_count,
            )
            if eff_req is not None:
                rev_ok, _rev_dec, _rev_cand = self.maybe_trigger_extreme_volume_reconcile_reverse(
                    eff_req,
                    drawdown_breaker=self.lane.breaker,
                    rate_budget=self.lane.rate_budget,
                    now_s=time.time(),
                )
                if rev_ok:
                    return
        eff_lock_tier = max(
            int(self.lock_tier),
            _infer_lock_tier(entry_px, self.initial, self.stop, self.side)
            if entry_px is not None
            else 0,
        )
        self.lock_tier = max(int(self.lock_tier), eff_lock_tier)
        adverse_cut_fired = (
            False
            if breached
            else self._evaluate_adverse_below_entry_cut(
                price,
                entry_px,
                eff_lock_tier=eff_lock_tier,
                filled=filled,
                session=session,
            )
        )
        force_exit = self.reverse_flatten
        child_stop_px = (
            runner._positive_decimal(getattr(self.child, "stop_price", None))
            if self.child is not None
            else None
        )
        native = (
            session == "RTH"
            and self.child is not None
            and child_stop_px is not None
            and self.child.status.value in {"new", "accepted"}
            and not self._child_unverified()
        )
        whole_recorded = filled.to_integral_value(rounding=ROUND_FLOOR)
        effective_whole = (
            max(
                whole_recorded,
                self.observed_position_qty.to_integral_value(rounding=ROUND_FLOOR),
            )
            if self.observed_position_qty is not None
            else whole_recorded
        )
        if not filled and not breached and not force_exit and not adverse_cut_fired:
            return
        if not breached and not self.triggered and not force_exit and not adverse_cut_fired:
            rebound_triggered = False
            if retained_breach and (
                self._child_unverified() or self._has_breach_unresolved_fill_check()
            ):
                latch_px = (
                    self.deferred_breach_price if self.deferred_breach_price is not None else price
                )
                if self._child_unverified():
                    # R14 P1-2: The breach was deferred to a stop no read has confirmed. Read it
                    # (once a second, exit reserve) before the rebound decides; unknown holds.
                    if fetched_now or not self._verify_uncertain_child():
                        self._hold_unverified_breach(None, effective_whole)
                        return
                    should_return, ran_reconcile = False, True
                else:
                    should_return, ran_reconcile = self._reconcile_unresolved_breach_child(
                        long=long
                    )
                if should_return:
                    return
                if ran_reconcile:
                    filled = Decimal(self.parent.filled_qty or "0")
                    whole_recorded = filled.to_integral_value(rounding=ROUND_FLOOR)
                    effective_whole = (
                        max(
                            whole_recorded,
                            self.observed_position_qty.to_integral_value(rounding=ROUND_FLOOR),
                        )
                        if self.observed_position_qty is not None
                        else whole_recorded
                    )
                    child_stop_px = (
                        runner._positive_decimal(getattr(self.child, "stop_price", None))
                        if self.child is not None
                        else None
                    )
                    native = (
                        session == "RTH"
                        and self.child is not None
                        and child_stop_px is not None
                        and self.child.status.value in {"new", "accepted"}
                        and not self._child_unverified()
                    )
                    partial_stop_limit = bool(
                        self.child is not None
                        and _order_type_text(self.child) == "stop_limit"
                        and effective_whole >= 1
                        and not _stop_covers_position(self.child, effective_whole)
                        and not _is_working_stop_order(
                            self.child,
                            side=self.side,
                            session=session,
                            market_price=latch_px,
                            previously_elected=bool(
                                str(getattr(self.child, "id", "") or "")
                                in self.elected_stop_order_ids
                            ),
                        )
                    )
                    confirmed_uncovered_fill_pending = self._confirmed_uncovered_fill_pending(
                        effective_whole
                    )
                    broker_stop_covers_latch = bool(
                        native
                        and child_stop_px is not None
                        and not partial_stop_limit
                        and not confirmed_uncovered_fill_pending
                        and (
                            child_stop_px >= self.stop and latch_px <= child_stop_px
                            if long
                            else child_stop_px <= self.stop and latch_px >= child_stop_px
                        )
                    )
                    if not broker_stop_covers_latch:
                        self.triggered = True
                        self.trigger_cause = (
                            "FAST_SELL_GAIN_PROTECT"
                            if self.fast_sell_armed and self.is_exit_in_profit(latch_px)
                            else "STOP_BREACH"
                        )
                        self.deferred_breach_child_id = None
                        self.deferred_breach_ts = None
                        self.deferred_breach_price = None
                        self.breach_reconcile_unlinked_child_id = None
                        self.save()
                        rebound_triggered = True
                    else:
                        self.last_exit_check = time.monotonic()
            if not rebound_triggered:
                if entry_px is None:
                    return
                if (
                    not is_paper_lane
                    and fb_policy_active
                    and eff_lock_tier == 0
                    and fav_gain_pct < eff_be_trigger
                ):
                    return
                prev_lock_tier = int(self.lock_tier)
                prog_stop, tier, _ = engine.compute_progressive_trailing_stop(
                    entry_price=entry_px,
                    side=self.side,
                    favorable_extreme=self.peak_favorable_px,
                    current_stop=self.stop,
                    initial_stop=self.initial,
                    natr_pct=self.natr,
                    profile=profile,
                    breakeven_trigger_override=eff_be_trigger,
                    catalyst_trailing_mult=self.catalyst_trailing_mult,
                )
                desired = self.stop
                if behind(prog_stop, price):
                    desired = better(desired, prog_stop)
                if (
                    session_be_floor is not None
                    and fav_gain_pct >= eff_be_trigger
                    and behind(session_be_floor, price)
                    and behind(session_be_floor, self.peak_favorable_px)
                ):
                    desired = better(desired, session_be_floor)
                lane_prof = self.lane.profile
                dyn_profit_stop = compute_dynamic_lossless_profit_stop(
                    entry_price=entry_px,
                    side=self.side,
                    favorable_extreme=self.peak_favorable_px,
                    current_stop=self.stop,
                    profit_lock_mid=Decimal(str(lane_prof.get("profit_lock_mid", "0.55"))),
                    profit_lock_high=Decimal(str(lane_prof.get("profit_lock_high", "0.70"))),
                    profit_lock_climax=Decimal(str(lane_prof.get("profit_lock_climax", "0.82"))),
                    be_trigger_pct=eff_be_trigger,
                    fee_buffer_pct=fee_buffer_pct if is_paper_lane else Decimal("0.0010"),
                )
                if behind(dyn_profit_stop, price):
                    desired = better(desired, dyn_profit_stop)
                self.lock_tier = max(self.lock_tier, int(tier))
                tier_jumped = self.lock_tier > prev_lock_tier
                if tier >= 1 or self.fast_sell_armed:
                    self.fast_sell_armed = True
                    nn_mult = (
                        Decimal("1") - self.non_noise_min_trail_pct
                        if long
                        else Decimal("1") + self.non_noise_min_trail_pct
                    )
                    nn_raw = max(risk.TICK_SUB_DOLLAR, self.peak_favorable_px * nn_mult)
                    nn_stop = risk.quantize_rule_612(nn_raw, side=self.side, is_stop=True)
                    if behind(nn_stop, self.peak_favorable_px) and behind(nn_stop, price):
                        desired = better(desired, nn_stop)
                desired = better(self.stop, desired)
                if native and child_stop_px is not None:
                    child_px = child_stop_px
                    if (
                        behind(desired, child_px)
                        and not self._fill_event_needs_reconcile()
                        and not self._has_breach_unresolved_fill_check()
                        and _stop_covers_position(self.child, effective_whole)
                    ):
                        # A working stop that covers every whole share is never replaced with a
                        # looser one; its price is taken in memory only, and only while the print is
                        # clear of it.
                        if behind(child_px, price):
                            self.stop = child_px
                        return
                    if behind(desired, child_px) and not _is_harness_stop(self.child):
                        # An owner's stop for part of the shares is never replaced and its price
                        # never taken: the rest stays at the guard's own stop when it fills (owner
                        # ruling, Item #75). The guard's own ratchet still moves.
                        if desired != self.stop:
                            self.lane.record_rpm_activity("stop_ratchets")
                            self.stop = desired
                            self.save()
                        return
                if desired == self.stop and (not native or child_stop_px == desired):
                    return
                if native:
                    if (
                        is_paper_lane
                        and child_stop_px is not None
                        and not tier_jumped
                        and child_stop_px > Decimal("0")
                    ):
                        step_bps = (abs(desired - child_stop_px) / child_stop_px) * Decimal("10000")
                        if step_bps < PAPER_STOP_RATCHET_MIN_STEP_BPS:
                            # Keep in-memory protection tight while sparing broker modify RPM.
                            if desired != self.stop:
                                self.stop = desired
                            return
                    if time.monotonic() - self.last_stop_replace_mono < (
                        _lane_trailing_modify_cadence_secs(
                            self.lane,
                            qty=self._closed_qty(),
                            fast_sell_armed=self.fast_sell_armed,
                            remaining_rpm=_lane_remaining_total_rpm(self.lane),
                            active_guards_count=self.active_guards_hint,
                        )
                    ):
                        return  # Per-lane stop-replace cadence; the next print retries.
                    # PAPER stop ratchets consume from the entry/modify pool (is_exit=False),
                    # preserving the 20 RPM exit reserve strictly for real protective exits.
                    if not self.lane.rate_budget.try_consume(
                        time.time(), is_exit=not is_paper_lane
                    ):
                        return
                    self.last_stop_replace_mono = time.monotonic()
                    replacement = ReplaceOrderRequest(stop_price=float(desired))
                    if _is_harness_stop(self.child):
                        # A replacement is a new order: it keeps the harness's stop id form, so the
                        # stop-coverage reconciler still knows it as its own and can resize it.
                        replacement.client_order_id = self._next_stop_client_id()
                    try:
                        self.child = self.lane.broker_replace(self.child.id, replacement)
                    except APIError as exc:
                        if exc.status_code not in (404, 422):
                            raise
                        LOG.warning(
                            "Protective stop replace race for %s (%s): %s; "
                            "reconciling broker state",
                            self.symbol,
                            self.child.id,
                            exc,
                        )
                        self.fetch()
                        return
                    self.own_replace_id = str(self.child.id)
                    if self.child.status.value == "rejected":
                        raise RuntimeError("Broker rejected protective stop replacement")
                    self._reset_stop_attach_backoff()
                    self.lane.counters["stop_replaces"] = (
                        self.lane.counters.get("stop_replaces", 0) + 1
                    )
                    self.lane.record_rpm_activity("stop_ratchets")
                    if self.child.status.value not in {"new", "accepted"}:
                        return
                    replaced_px = runner._positive_decimal(getattr(self.child, "stop_price", None))
                    if replaced_px is not None:
                        desired = replaced_px
                elif (
                    session == "RTH"
                    and self.entered_session == "RTH"
                    and self.child
                    and self.child.status.value not in TERMINAL
                ):
                    return  # A pending replacement has no confirmed new stop price yet.
                if not native and desired != self.stop:
                    self.lane.record_rpm_activity("stop_ratchets")
                self.stop = desired
                if session != "RTH":
                    self._sync_supervised_stop_floor(
                        session, profile.limit_collar_pct, profile=profile
                    )
                self.save()
                return

        if (
            not self.triggered
            and not force_exit
            and (breached or adverse_cut_fired)
            and self._child_unverified()
        ):
            # R14 P1-2 / P1-3: No read has confirmed the tracked stop (a by-ID 404 or a terminal
            # answer with an incomplete page, a pending replacement included). It is neither the
            # broker's trigger nor proof the stop is gone, so the exit ladder, which would cancel
            # the owner's orders, waits for one paced read to settle it; unknown holds the breach.
            if fetched_now or not self._verify_uncertain_child():
                self._hold_unverified_breach(price if breached else None, effective_whole)
                return
            filled = Decimal(self.parent.filled_qty or "0")
            whole_recorded = filled.to_integral_value(rounding=ROUND_FLOOR)
            effective_whole = (
                max(
                    whole_recorded,
                    self.observed_position_qty.to_integral_value(rounding=ROUND_FLOOR),
                )
                if self.observed_position_qty is not None
                else whole_recorded
            )
            child_stop_px = (
                runner._positive_decimal(getattr(self.child, "stop_price", None))
                if self.child is not None
                else None
            )
            native = (
                session == "RTH"
                and self.child is not None
                and child_stop_px is not None
                and self.child.status.value in {"new", "accepted"}
            )
        now_utc = datetime.now(UTC)
        fast_sell_gain_protect = bool(
            breached and self.fast_sell_armed and self.is_exit_in_profit(price)
        )
        if (
            (self.peak_reverse_armed or force_exit)
            and self.reverse_candidate is None
            and self.regt_trim_target_qty != 0
        ):
            self._record_reverse_candidate(price, session, trail_spec, now_utc=now_utc)
        if self.reentry_eligible_after_utc is None:
            self.reentry_eligible_after_utc = (
                now_utc
                + timedelta(
                    seconds=_lane_reentry_cooldown_secs(
                        self.lane,
                        exit_in_profit=self.is_exit_in_profit(price),
                        qty=self._closed_qty(),
                        fast_sell_exit=fast_sell_gain_protect
                        or self.trigger_cause == "FAST_SELL_GAIN_PROTECT",
                    )
                )
            ).isoformat()

        partial_stop_limit = bool(
            self.child is not None
            and _order_type_text(self.child) == "stop_limit"
            and effective_whole >= 1
            and not _stop_covers_position(self.child, effective_whole)
            and not _is_working_stop_order(
                self.child,
                side=self.side,
                session=session,
                market_price=price,
                previously_elected=bool(
                    str(getattr(self.child, "id", "") or "") in self.elected_stop_order_ids
                ),
            )
        )
        confirmed_uncovered_fill_pending = self._confirmed_uncovered_fill_pending(effective_whole)
        broker_stop_covers_price = bool(
            native
            and child_stop_px is not None
            and not partial_stop_limit
            and not confirmed_uncovered_fill_pending
            and (
                child_stop_px >= self.stop and price <= child_stop_px
                if long
                else child_stop_px <= self.stop and price >= child_stop_px
            )
        )
        if (
            not self.triggered
            and not force_exit
            and not self.adverse_below_entry_cut
            and not adverse_cut_fired
            and broker_stop_covers_price
            and breached
            and self._has_breach_unresolved_fill_check()
        ):
            should_return, ran_reconcile = self._reconcile_unresolved_breach_child(long=long)
            if should_return:
                return
            if ran_reconcile:
                filled = Decimal(self.parent.filled_qty or "0")
                whole_recorded = filled.to_integral_value(rounding=ROUND_FLOOR)
                effective_whole = (
                    max(
                        whole_recorded,
                        self.observed_position_qty.to_integral_value(rounding=ROUND_FLOOR),
                    )
                    if self.observed_position_qty is not None
                    else whole_recorded
                )
                child_stop_px = (
                    runner._positive_decimal(getattr(self.child, "stop_price", None))
                    if self.child is not None
                    else None
                )
                native = (
                    session == "RTH"
                    and self.child is not None
                    and child_stop_px is not None
                    and self.child.status.value in {"new", "accepted"}
                    and not self._child_unverified()
                )
                partial_stop_limit = bool(
                    self.child is not None
                    and _order_type_text(self.child) == "stop_limit"
                    and effective_whole >= 1
                    and not _stop_covers_position(self.child, effective_whole)
                    and not _is_working_stop_order(
                        self.child,
                        side=self.side,
                        session=session,
                        market_price=price,
                        previously_elected=bool(
                            str(getattr(self.child, "id", "") or "") in self.elected_stop_order_ids
                        ),
                        corroborated_stops=self.corroborated_working_stops,
                        terminal_order_ids=self.terminal_stop_order_ids,
                        superseded_order_ids=self.superseded_stop_order_ids,
                    )
                )
                confirmed_uncovered_fill_pending = self._confirmed_uncovered_fill_pending(
                    effective_whole
                )
                broker_stop_covers_price = bool(
                    native
                    and child_stop_px is not None
                    and not partial_stop_limit
                    and not confirmed_uncovered_fill_pending
                    and (
                        child_stop_px >= self.stop and price <= child_stop_px
                        if long
                        else child_stop_px <= self.stop and price >= child_stop_px
                    )
                )
                if broker_stop_covers_price:
                    self.last_exit_check = time.monotonic()
        if (
            not self.triggered
            and not force_exit
            and not self.adverse_below_entry_cut
            and not adverse_cut_fired
            and partial_stop_limit
            and breached
            and session == "RTH"
            and self._synthetic_parent
            and self.child is not None
            and not self.deferred_breach_owner_pending
            and effective_whole >= 1
        ):
            if self._reconcile_crossed_partial_stop_shortfall(price=price, session=session):
                # Residual exit latched; fall through to _run_exit_ladder preserving genuine stops.
                pass
            elif self.protection_fault_code == "STOP_LIMIT_COVER_UNKNOWN":
                return  # Ambiguous market evidence: hold entries and respect order reservations.
        if (
            not self.triggered
            and not force_exit
            and not self.adverse_below_entry_cut
            and not adverse_cut_fired
            and broker_stop_covers_price
        ):
            if (
                breached
                and self._synthetic_parent
                and self.child is not None
                and not self.deferred_breach_owner_pending
                and effective_whole >= 1
                and (
                    not _stop_covers_position(self.child, effective_whole)
                    or self.crossed_stop_cover_shortfall
                )
                and self._reconcile_crossed_partial_stop_shortfall(price=price, session=session)
            ):
                pass  # Residual exit latched; fall through to _run_exit_ladder below.
            else:
                if (
                    breached
                    and self._synthetic_parent
                    and self.child is not None
                    and not _is_harness_stop(self.child)
                ):
                    # R9 P1-7: Retain the breached print while deferring to a cached native owner
                    # stop so a subsequent confirmed partial/terminal fill update arriving after
                    # this print resolves the breach even if prints rebound before the fill event
                    # is processed.
                    deferred_id = str(getattr(self.child, "id", "") or "")
                    if deferred_id:
                        self._defer_breach_to_child(
                            deferred_id, price, effective_whole, ts=self.last_trade_ts or now_utc
                        )
                    elif not (self.deferred_breach_owner_pending or self.deferred_breach_stop_gone):
                        self.deferred_breach_child_id = None
                        self.deferred_breach_ts = self.last_trade_ts or now_utc
                        self.deferred_breach_price = price
                if fast_sell_gain_protect and self.trigger_cause != "FAST_SELL_GAIN_PROTECT":
                    self.trigger_cause = "FAST_SELL_GAIN_PROTECT"
                    self.save()
                return  # The broker owns this trigger.
        if not self.triggered:
            self.triggered = True
            self.deferred_breach_child_id = None
            self.deferred_breach_ts = None
            self.deferred_breach_price = None
            self.breach_reconcile_unlinked_child_id = None
            # A trigger that came from a flatten request alone can be withdrawn while no exit
            # has been sent (R7); one that came from the stop or adverse cut cannot.
            if breached:
                self.trigger_cause = (
                    "FAST_SELL_GAIN_PROTECT" if fast_sell_gain_protect else "STOP_BREACH"
                )
            elif adverse_cut_fired:
                self.trigger_cause = "ADVERSE_BELOW_ENTRY_CUT"
                self.adverse_below_entry_cut = True
                self._latch_adverse_cut_attribution(price)
                self.lane.counters["adverse_below_entry_cuts"] = (
                    self.lane.counters.get("adverse_below_entry_cuts", 0) + 1
                )
                if self.adverse_cut_mode == ADVERSE_CUT_MODE_EARLY_V1:
                    self.lane.counters["early_below_entry_v1_cuts"] = (
                        self.lane.counters.get("early_below_entry_v1_cuts", 0) + 1
                    )
            else:
                self.trigger_cause = "REVERSE_FLATTEN"
            self.save()
        if time.monotonic() - self.last_exit_check < 1:
            return
        if not self.lane.rate_budget.try_consume(time.time(), is_exit=True):
            return
        self.last_exit_check = time.monotonic()
        try:
            self._run_exit_ladder(
                price, session, profile=profile, force_exit=force_exit, now_utc=now_utc
            )
        except (APIError, OSError) as exc:
            # A broker or transport error on the exit path is a protection fault of this guard,
            # retried on the next tick. It is never raised into the supervisor's entry fault.
            status_code = getattr(exc, "status_code", None)
            self._note_protection_fault(f"EXIT_BROKER_ERROR_{status_code or 'IO'}", exc)

    def _end_lifecycle_when_flat(self) -> None:
        """Broker truth says flat: close this lifecycle so it cannot act on a later position.

        An adopted position is closed at once. An entry the harness sent keeps the conditions
        ``restore_guards`` applies (entry order done, stop leg done, fill settled), because the
        position list can lag a fresh fill.
        """
        self._clear_protection_fault()
        if not self._synthetic_parent:
            if self.parent.status.value not in TERMINAL:
                return
            if self.child and self.child.status.value not in TERMINAL:
                return
            filled_at = getattr(self.parent, "filled_at", None)
            if isinstance(filled_at, datetime):
                filled_utc = (
                    filled_at if filled_at.tzinfo is not None else filled_at.replace(tzinfo=UTC)
                )
                if 0 <= (datetime.now(UTC) - filled_utc).total_seconds() < _FRESH_FILL_SETTLE_SECS:
                    return
        self.lifecycle_closed = True
        self.deferred_residual_exit = False
        self.deferred_residual_allow_nonstop_release = True
        self.deferred_full_cover_observed = False
        self.deferred_late_own_fill_confirmed = False
        self.deferred_late_fill_source_id = None
        self.deferred_late_fill_notice_ts = None
        self.crossed_stop_cover_shortfall = False
        fallback_cause = self.trigger_cause or "NATIVE_STOP_OR_EXTERNAL_CLOSE"
        with open_bounded_duckdb(self.lane.duckdb_path) as db:
            _ensure_entry_decisions_table(db)
            db.execute(
                "UPDATE paper_entry_decisions SET closed_at=current_timestamp, "
                "active_stop=?, close_cause=coalesce(close_cause, ?) "
                "WHERE client_order_id=? AND closed_at IS NULL",
                [float(self.stop), fallback_cause, self.client_id],
            )

    def _cancel_open_orders_on_side(
        self,
        broker: Any,
        target_side: str,
        *,
        reason_counter: str | None = None,
        preserve_stops: bool = False,
        open_orders: list[Any] | None = None,
        session: str = "RTH",
        market_prices: Sequence[tuple[str, Any]] | None = None,
    ) -> bool:
        """Cancel open orders for this symbol on ``target_side`` using the exit rate reserve."""
        orders = _read_open_orders(broker) if open_orders is None else open_orders
        if not orders:
            return False
        released = False
        for order in _exit_side_orders(orders, self.symbol, target_side):
            if preserve_stops and not _is_releasable_exit_reservation(
                order,
                side=self.side,
                session=session,
                market_prices=market_prices,
                elected_order_ids=self.elected_stop_order_ids,
                corroborated_stops=self.corroborated_working_stops,
                terminal_order_ids=self.terminal_stop_order_ids,
                superseded_order_ids=self.superseded_stop_order_ids,
            ):
                continue
            if not self.lane.rate_budget.try_consume(time.time(), is_exit=True):
                return True  # Out of budget this second: retry release on the next tick.
            try:
                self.lane.broker_cancel(order.id)
            except APIError as exc:
                if exc.status_code not in (404, 422):
                    raise
            if reason_counter:
                self.lane.counters[reason_counter] = self.lane.counters.get(reason_counter, 0) + 1
                LOG.warning(
                    "Cancelled opposite-side %s order %s (%s) on %s/%s so protective exit is "
                    "not blocked by broker wash-trade protection",
                    target_side.upper(),
                    getattr(order, "id", ""),
                    getattr(order, "client_order_id", ""),
                    self.lane.account,
                    self.symbol,
                )
            released = True
        return released

    def _release_reserved_shares(
        self,
        broker: Any,
        *,
        preserve_stops: bool = False,
        open_orders: list[Any] | None = None,
        session: str = "RTH",
        market_prices: Sequence[tuple[str, Any]] | None = None,
    ) -> bool:
        """Cancel resting exit-side orders that hold this position's shares; True if any did.

        A resting stop (also one this guard does not track, a trailing stop, or a resting limit)
        reserves the shares it would sell, so the protective exit cannot be sent while it rests.
        With ``preserve_stops=True``, working executable stops, stops with unknown classification
        (ambiguous market evidence), and working harness exits are kept intact; only non-stop
        orders (such as owner limits) and elected limit-blocked stop-limits are released.
        """
        exit_side = "sell" if self.side == "LONG" else "buy"
        return self._cancel_open_orders_on_side(
            broker,
            exit_side,
            preserve_stops=preserve_stops,
            open_orders=open_orders,
            session=session,
            market_prices=market_prices,
        )

    def _release_opposite_side_orders(self, broker: Any) -> bool:
        """Cancel resting opposite-side orders blocking a protective exit via wash-trade 403.

        Under the Lossless Harness Rule, protective exits strictly preempt working opposite-side
        orders on the same symbol using the reserved exit rate budget.
        """
        opposite_side = "buy" if self.side == "LONG" else "sell"
        return self._cancel_open_orders_on_side(
            broker,
            opposite_side,
            reason_counter="exit_preempted_opposite_side_cancels",
        )

    def _run_exit_ladder(
        self,
        price: Decimal,
        session: str,
        *,
        profile: engine.SessionProtectionProfile,
        force_exit: bool,
        now_utc: datetime,
    ) -> None:
        """Drive the triggered exit to flat from broker truth, up a bounded ladder.

        The quantity is what the broker says is held, never ``filled - covered``. A rejected,
        refused or spent exit climbs the ladder within the current session's order types.
        """
        long = self.side == "LONG"
        exit_side = "sell" if long else "buy"
        preserve_working_stops = bool(
            self.deferred_residual_exit and not force_exit and not self.adverse_below_entry_cut
        )
        self.fetch()
        broker = self.lane.trading_client
        # Wait for the broker to release reserved shares and settle late partial fills.
        for order in (self.parent, self.child):
            if order and order.status.value not in TERMINAL:
                if order is self.child and preserve_working_stops:
                    child_oid = str(getattr(order, "id", "") or "")
                    child_cls = classify_stop_order_protection(
                        order,
                        side=self.side,
                        session=session,
                        market_price=price,
                        previously_elected=bool(
                            child_oid and child_oid in self.elected_stop_order_ids
                        ),
                        corroborated_stops=self.corroborated_working_stops,
                        terminal_order_ids=self.terminal_stop_order_ids,
                        superseded_order_ids=self.superseded_stop_order_ids,
                    )
                    if (
                        child_cls.counts_as_executable_cover
                        or child_cls.state == "UNKNOWN"
                        or (
                            child_cls.state == "ELECTED_LIMIT_BLOCKED"
                            and not self.deferred_residual_allow_nonstop_release
                        )
                    ):
                        # Keep individually executable working stop cover, ambiguous-evidence
                        # stop-limits, and non-releasable reservations intact; only uncovered
                        # shares bounded by broker qty_available exit.
                        continue
                if (
                    order is self.child
                    and not force_exit
                    and session == "RTH"
                    and order.status.value in {"pending_replace", "pending_new"}
                ):
                    return
                if order.status.value != "pending_cancel":
                    try:
                        self.lane.broker_cancel(order.id)
                    except APIError as exc:
                        if exc.status_code not in (404, 422):
                            raise
                        LOG.warning(
                            "Protective order cancel race for %s (%s): %s; reconciling state",
                            self.symbol,
                            order.id,
                            exc,
                        )
                        self.fetch()
                        if (self.parent is None or self.parent.status.value in TERMINAL) and (
                            self.child is None or self.child.status.value in TERMINAL
                        ):
                            # R9 P1-2: Refresh confirmed the tracked child/parent are already
                            # terminal (e.g. promoted successor C was already filled); continue
                            # immediately into reserved-share release in this same breach callback.
                            break
                return
        if Decimal(self.parent.filled_qty or "0") == 0:
            if self._synthetic_parent:
                self._end_lifecycle_when_flat()  # fetch() found no position for this adoption
            return
        if not self._synthetic_parent and self.child and self.child.status.value == "filled":
            return  # The stop leg of this entry sold it.
        collar_base = profile.limit_collar_pct if session != "RTH" else RTH_ENTRY_COLLAR_PCT
        base_id = f"{_HARNESS_EXIT_PREFIX}{self._order_id_stem()}"
        max_orders = MAX_SUPERVISED_EXIT_ATTEMPTS + CLOSE_RUNG_MAX_ATTEMPTS
        attempt = 0
        rejected = 0
        active_exit_qty = Decimal("0")
        exit_client_id = base_id
        limit = engine.compute_collared_limit_price(price, self.side, collar_base)
        while attempt < max_orders:
            exit_client_id = base_id if attempt == 0 else f"{base_id}-{attempt}"
            limit = engine.compute_collared_limit_price(
                price,
                self.side,
                collar_base * _exit_collar_mult(attempt, rejected + self.exit_refusal_count),
            )
            try:
                existing = broker.get_order_by_client_id(exit_client_id)
            except APIError as exc:
                if exc.status_code != 404:
                    raise
                break
            visited_exit: set[str] = set()
            while getattr(existing, "replaced_by", None):
                cur_id = str(getattr(existing, "id", "") or "")
                if cur_id in visited_exit:
                    raise RuntimeError("Cyclic broker exit replacement chain")
                visited_exit.add(cur_id)
                existing = broker.get_order_by_id(existing.replaced_by)
            raw_exit_status = getattr(existing, "status", "")
            exit_status = (
                str(getattr(raw_exit_status, "value", raw_exit_status) or "").strip().lower()
            )
            if exit_status not in TERMINAL:
                should_cancel, repeg_reason = _should_cancel_stale_exit_for_repeg(
                    existing,
                    side=self.side,
                    price=price,
                    target_limit=limit,
                    session=session,
                    now_utc=now_utc,
                    last_submit_mono=self.last_exit_submit_mono,
                )
                if should_cancel and attempt + 1 >= max_orders:
                    self._note_protection_fault(
                        "EXIT_LADDER_EXHAUSTED",
                        f"last exit order {exit_client_id} is stale and no rung is left",
                    )
                    return
                if should_cancel and self.lane.rate_budget.try_consume(time.time(), is_exit=True):
                    try:
                        self.lane.broker_cancel(existing.id)
                    except APIError as exc:
                        if exc.status_code not in (404, 422):
                            raise
                        LOG.warning(
                            "Supervised exit cancel race for %s (%s): %s",
                            self.symbol,
                            exit_client_id,
                            exc,
                        )
                        return
                    self.exit_repeg_count += 1
                    self.last_exit_repeg_reason = repeg_reason
                    self.lane.counters["exit_repegs"] = self.lane.counters.get("exit_repegs", 0) + 1
                    LOG.warning(
                        "Cancelled stale supervised exit %s for %s (%s, attempt=%d/%d); "
                        "re-pegging to collared limit %s in %s",
                        exit_client_id,
                        self.symbol,
                        repeg_reason,
                        attempt + 1,
                        max_orders,
                        limit,
                        session,
                    )
                    return
                if preserve_working_stops:
                    rem = _order_remaining_qty(existing)
                    if rem is not None and rem > Decimal("0"):
                        active_exit_qty += rem
                    attempt += 1
                    continue
                return
            # A spent order (filled in part, cancelled, expired or rejected) is history: what
            # is still held comes from the position below, never from summing these fills.
            rejected += int(exit_status == "rejected")
            attempt += 1
        else:
            if active_exit_qty > Decimal("0"):
                return
            self._note_protection_fault(
                "EXIT_LADDER_EXHAUSTED", f"{max_orders} exit orders ended without reaching flat"
            )
            return
        refusals = rejected + self.exit_refusal_count
        closing = attempt >= MAX_SUPERVISED_EXIT_ATTEMPTS or refusals >= EXIT_LADDER_MAX_REFUSALS
        if time.monotonic() < self.next_exit_attempt_mono:
            return  # Backing off after a refused close-position order.
        try:
            position = broker.get_open_position(self.symbol)
        except APIError as exc:
            if exc.status_code != 404:
                raise
            self._end_lifecycle_when_flat()
            return
        exposure = Decimal(str(position.qty))
        if exposure == 0:
            return
        if (exposure > 0) != long:
            # The broker holds the other side now: this guard must not trade it. The next
            # reconcile closes this lifecycle and adopts the position with its real side.
            self.side_flip_detected = True
            LOG.warning(
                "Position side flipped at the broker for %s on %s; guard side %s stands down",
                self.symbol,
                self.lane.account,
                self.side,
            )
            return
        held = abs(exposure)
        whole = held.to_integral_value(rounding=ROUND_FLOOR)
        self.fractional_remainder = held - whole
        stated_available = _available_qty(position, long=long)
        available = stated_available if stated_available is not None else held
        if preserve_working_stops:
            if whole < 1:
                self._end_lifecycle_when_flat()
                return
            open_orders, book_complete = _read_open_order_book(broker)
            if open_orders is None or not book_complete:
                self._note_protection_fault(
                    "DEFERRED_STOP_FILLED_COVER_UNKNOWN",
                    "residual exit cannot verify stop cover on an incomplete open-order page",
                )
                return
            pos_px = runner._positive_decimal(getattr(position, "current_price", None))
            self._observe_open_orders_provenance(open_orders, exit_side=exit_side)
            self._note_observed_stop_elections(open_orders, price, session)
            market_obs = self._stop_market_prices(price=price, broker_price=pos_px)
            stop_classes = _classify_open_stop_orders(
                open_orders,
                self.symbol,
                exit_side,
                session=session,
                market_prices=market_obs,
                elected_order_ids=self.elected_stop_order_ids,
                corroborated_stops=self.corroborated_working_stops,
                terminal_order_ids=self.terminal_stop_order_ids,
                superseded_order_ids=self.superseded_stop_order_ids,
            )
            self.last_stop_classifications = [cls.to_record() for cls in stop_classes]
            working_stop_cover = _working_stop_cover_qty(
                open_orders,
                self.symbol,
                exit_side,
                session=session,
                market_prices=market_obs,
                elected_order_ids=self.elected_stop_order_ids,
                corroborated_stops=self.corroborated_working_stops,
                terminal_order_ids=self.terminal_stop_order_ids,
                superseded_order_ids=self.superseded_stop_order_ids,
            )
            pending_exit_qty = max(
                active_exit_qty, _working_harness_exit_qty(open_orders, self.symbol, exit_side)
            )
            target_exit_total = max(
                Decimal("0"),
                (whole - working_stop_cover).to_integral_value(rounding=ROUND_FLOOR),
            )
            if target_exit_total < 1:
                if pending_exit_qty == Decimal("0"):
                    # Remaining whole shares are fully covered by working executable stops: stand
                    # down from active exit while retaining cover monitoring for later withdrawals.
                    self.triggered = False
                    self.deferred_residual_exit = False
                    self.deferred_residual_allow_nonstop_release = True
                    self.crossed_stop_cover_shortfall = False
                    self.protection_fault_code = None
                    self.protection_fault_count = 0
                    self._clear_child_fill_event(keep_breach_check=True)
                    if self.deferred_residual_breach_id:
                        self.deferred_breach_child_id = self.deferred_residual_breach_id
                        self.deferred_breach_price = self.deferred_residual_breach_price
                        self.deferred_breach_owner_pending = True
                        self.deferred_owner_fill_confirmed = True
                        self.deferred_full_cover_observed = True
                        self.deferred_owner_notice_ts = None
                        self.deferred_owner_held_hint = None
                        self.deferred_owner_read_mono = time.monotonic()
                    self.save()
                return
            uncovered_need = max(
                Decimal("0"),
                (target_exit_total - pending_exit_qty).to_integral_value(rounding=ROUND_FLOOR),
            )
            if uncovered_need < 1:
                return  # Uncovered shares already have a working exit in flight.
            if (
                available < uncovered_need
                and self.deferred_residual_allow_nonstop_release
                and self._release_reserved_shares(
                    broker,
                    preserve_stops=True,
                    open_orders=open_orders,
                    session=session,
                    market_prices=market_obs,
                )
            ):
                if not self.lane.rate_budget.try_consume(time.time(), is_exit=True):
                    return
                try:
                    position = broker.get_open_position(self.symbol)
                except APIError as exc:
                    if exc.status_code != 404:
                        raise
                    self._end_lifecycle_when_flat()
                    return
                exposure = Decimal(str(position.qty))
                if exposure == 0:
                    return
                if (exposure > 0) != long:
                    self.side_flip_detected = True
                    LOG.warning(
                        "Position side flipped at broker for %s on %s; guard side %s stands down",
                        self.symbol,
                        self.lane.account,
                        self.side,
                    )
                    return
                held = abs(exposure)
                whole = held.to_integral_value(rounding=ROUND_FLOOR)
                self.fractional_remainder = held - whole
                if whole < 1:
                    self._end_lifecycle_when_flat()
                    return
                stated_available = _available_qty(position, long=long)
                available = stated_available if stated_available is not None else held
                open_orders, book_complete = _read_open_order_book(broker)
                if open_orders is None or not book_complete:
                    self._note_protection_fault(
                        "DEFERRED_STOP_FILLED_COVER_UNKNOWN",
                        "residual exit cannot verify stop cover after releasing non-stop orders",
                    )
                    return
                re_pos_px = runner._positive_decimal(getattr(position, "current_price", None))
                self._observe_open_orders_provenance(open_orders, exit_side=exit_side)
                re_market_obs = self._stop_market_prices(price=price, broker_price=re_pos_px)
                re_stop_classes = _classify_open_stop_orders(
                    open_orders,
                    self.symbol,
                    exit_side,
                    session=session,
                    market_prices=re_market_obs,
                    elected_order_ids=self.elected_stop_order_ids,
                    corroborated_stops=self.corroborated_working_stops,
                    terminal_order_ids=self.terminal_stop_order_ids,
                    superseded_order_ids=self.superseded_stop_order_ids,
                )
                self.last_stop_classifications = [cls.to_record() for cls in re_stop_classes]
                working_stop_cover = _working_stop_cover_qty(
                    open_orders,
                    self.symbol,
                    exit_side,
                    session=session,
                    market_prices=re_market_obs,
                    elected_order_ids=self.elected_stop_order_ids,
                    corroborated_stops=self.corroborated_working_stops,
                    terminal_order_ids=self.terminal_stop_order_ids,
                    superseded_order_ids=self.superseded_stop_order_ids,
                )
                pending_exit_qty = max(
                    active_exit_qty, _working_harness_exit_qty(open_orders, self.symbol, exit_side)
                )
                target_exit_total = max(
                    Decimal("0"),
                    (whole - working_stop_cover).to_integral_value(rounding=ROUND_FLOOR),
                )
                if target_exit_total < 1:
                    if pending_exit_qty == Decimal("0"):
                        self.triggered = False
                        self.deferred_residual_exit = False
                        self.deferred_residual_allow_nonstop_release = True
                        self.crossed_stop_cover_shortfall = False
                        self.protection_fault_code = None
                        self.protection_fault_count = 0
                        self._clear_child_fill_event(keep_breach_check=True)
                        if self.deferred_residual_breach_id:
                            self.deferred_breach_child_id = self.deferred_residual_breach_id
                            self.deferred_breach_price = self.deferred_residual_breach_price
                            self.deferred_breach_owner_pending = True
                            self.deferred_owner_fill_confirmed = True
                            self.deferred_full_cover_observed = True
                            self.deferred_owner_notice_ts = None
                            self.deferred_owner_held_hint = None
                            self.deferred_owner_read_mono = time.monotonic()
                        self.save()
                    return
                uncovered_need = max(
                    Decimal("0"),
                    (target_exit_total - pending_exit_qty).to_integral_value(rounding=ROUND_FLOOR),
                )
                if uncovered_need < 1:
                    return
                if available < uncovered_need:
                    return  # Non-stop cancel is still settling; retry on the next tick.
            qty = min(uncovered_need, available.to_integral_value(rounding=ROUND_FLOOR))
        else:
            if whole >= 1 and available < whole and self._release_reserved_shares(broker):
                # R10 P1-1: Re-read position within the reserved exit budget right after releasing
                # resting same-side orders so a broker that frees shares synchronously submits the
                # protective exit in this same breach callback instead of deferring to a later tick.
                if not self.lane.rate_budget.try_consume(time.time(), is_exit=True):
                    return
                try:
                    position = broker.get_open_position(self.symbol)
                except APIError as exc:
                    if exc.status_code != 404:
                        raise
                    self._end_lifecycle_when_flat()
                    return
                exposure = Decimal(str(position.qty))
                if exposure == 0:
                    return
                if (exposure > 0) != long:
                    self.side_flip_detected = True
                    LOG.warning(
                        "Position side flipped at broker for %s on %s; guard side %s stands down",
                        self.symbol,
                        self.lane.account,
                        self.side,
                    )
                    return
                held = abs(exposure)
                whole = held.to_integral_value(rounding=ROUND_FLOOR)
                self.fractional_remainder = held - whole
                stated_available = _available_qty(position, long=long)
                available = stated_available if stated_available is not None else held
                if whole >= 1 and available < whole:
                    return  # Shares are still settling after cancel; retry on the next tick.
            qty = min(whole, available.to_integral_value(rounding=ROUND_FLOOR))
        if qty < 1:
            if whole >= 1:
                self._note_protection_fault(
                    "EXIT_BLOCKED_NO_QTY_AVAILABLE",
                    f"held={held} available={available}",
                )
            else:
                # Less than one share is left: the whole-share part this guard supervises is
                # sold, so its lifecycle ends here instead of returning on every tick. The
                # remainder is reported by adoption as a fractional-only position.
                self._end_lifecycle_when_flat()
            return
        if closing:
            self._note_protection_fault(
                "EXIT_ESCALATED_CLOSE_POSITION",
                f"{exit_client_id}: {attempt} spent exit orders, {refusals} refusals",
            )
        exit_req: LimitOrderRequest | MarketOrderRequest
        exit_order_type: str
        exit_record_price: float
        if session == "RTH":
            exit_req = MarketOrderRequest(
                symbol=self.symbol,
                qty=float(qty),
                side=OrderSide.SELL if long else OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                client_order_id=exit_client_id,
            )
            exit_order_type = "STOP_MARKET_FAST_EXIT"
            exit_record_price = float(price)
        else:
            exit_req = LimitOrderRequest(
                symbol=self.symbol,
                qty=float(qty),
                side=OrderSide.SELL if long else OrderSide.BUY,
                limit_price=float(limit),
                time_in_force=TimeInForce.DAY,
                extended_hours=True,
                client_order_id=exit_client_id,
            )
            exit_order_type = "STOP_LIMIT_SUPERVISED_EXIT"
            exit_record_price = float(limit)
        try:
            submitted_exit = self.lane.broker_submit(exit_req, intent="PROTECTIVE")
        except APIError as exc:
            status_code = exc.status_code
            if status_code == 403 and self._release_opposite_side_orders(broker):
                return
            # Refused outright: no order exists, so this client id is still free. A definitive
            # refusal (4xx other than rate limiting) climbs the ladder, and a refused
            # close-position order backs off. A transient error (429, 5xx) is retried on the
            # next tick on the same rung.
            if status_code is not None and 400 <= status_code < 500 and status_code != 429:
                self.exit_refusal_count += 1
                if closing:
                    self.next_exit_attempt_mono = time.monotonic() + min(
                        EXIT_REFUSAL_BACKOFF_MAX_SECS,
                        float(2 ** min(self.exit_refusal_count, 6)),
                    )
            self._note_protection_fault(f"EXIT_REFUSED_HTTP_{status_code}", exc)
            return
        self.last_exit_submit_mono = time.monotonic()
        self.lane.record_rpm_activity("exits")
        exit_ack = _enum_text(getattr(submitted_exit, "status", ""))
        exit_oid = str(getattr(submitted_exit, "id", "") or "")
        if exit_oid:
            exit_raw_st = getattr(submitted_exit, "status", "submitted")
            exit_st = str(getattr(exit_raw_st, "value", exit_raw_st) or "submitted")
            self.lane._record_order(
                (
                    now_utc.isoformat(),
                    self.lane.account,
                    self.lane.profile["lane_id"],
                    exit_oid,
                    self.symbol,
                    "SHORT" if long else "LONG",
                    float(qty),
                    exit_order_type,
                    exit_record_price,
                    float(self.stop),
                    session,
                    exit_st,
                    0.0,
                )
            )
        if exit_ack == "rejected":
            # The rejected order keeps its client id at the broker: the next tick counts it and
            # sends the next rung.
            self._note_protection_fault("EXIT_REJECTED", exit_client_id)
            return
        # The refusal count stays for the life of the lifecycle: the ladder never steps back.
        self.next_exit_attempt_mono = 0.0
        if not closing:
            if preserve_working_stops and exit_ack != "filled":
                # An accepted unfilled or partially-filled residual exit is a market reservation,
                # not working stop cover: retain the uncovered fault until full execution or
                # verified working stops resolve the shortfall.
                self._note_protection_fault(
                    "DEFERRED_STOP_FILLED_UNCOVERED",
                    f"residual exit {exit_client_id} is {exit_ack or 'open'} ({qty} shares); "
                    "working stop cover remains short until execution completes",
                )
            else:
                self.protection_fault_code = None
                self.protection_fault_count = 0
        parent_id = str(getattr(self.parent, "id", "") or self.client_id)
        if (sup := self.lane.supervised_stops.get(parent_id)) is not None and sup.status == "ARMED":
            trig_sup = sup.model_copy(
                update={"ts_utc": datetime.now(UTC).isoformat(), "status": "TRIGGERED"}
            )
            self.lane.supervised_stops[parent_id] = trig_sup
            persist_supervised_stop_duckdb(self.lane.duckdb_path, trig_sup)
        if self.trigger_cause == "FAST_SELL_GAIN_PROTECT":
            if not self.gain_protect_counted:
                self.gain_protect_counted = True
                self.lane.counters["fast_sells"] += 1
                self.lane.counters["gain_protect_exits"] = (
                    self.lane.counters.get("gain_protect_exits", 0) + 1
                )
        elif self.fast_sell_armed:
            self.lane.counters["fast_sells"] += 1
        if force_exit or self.peak_reverse_armed:
            self.lane.counters["reverses"] += 1


def guard_should_flatten_for_flip(
    guard: Guard,
    *,
    market_regime: int,
    rows: dict[str, dict[str, Any]],
    session: str,
) -> bool:
    """Return True when live macro regime or scan route flips opposite an open managed guard."""
    if session == "CLOSED" or market_regime not in (-1, 0, 1):
        return False
    sym = guard.symbol.strip().upper()
    auto_lev = guard.strategy_assignment.auto_leverage if guard.strategy_assignment else None
    is_inverse = sym in _INVERSE_HEDGE_SYMBOLS or (
        auto_lev is not None and auto_lev.requested_side == "SHORT" and guard.side == "LONG"
    )
    if market_regime == -1 and guard.side == "LONG" and not is_inverse:
        return True
    if market_regime == 1 and (guard.side == "SHORT" or (guard.side == "LONG" and is_inverse)):
        return True
    row = rows.get(sym)
    if not row or not row.get("extreme_mover_eligible") or row.get("session") != session:
        return False
    route = select_short_or_inverse_fallback(
        sym,
        market_regime=market_regime,
        borrow_meta=row,
        session=session,
    )
    if not route:
        return False
    target_sym, target_side, origin = route
    if target_sym == sym and target_side != guard.side:
        return True
    return target_sym != sym and guard.side == "LONG" and origin.startswith("INVERSE_HEDGE_")


def apply_regime_flip_policy(
    guards: Mapping[str, Guard],
    *,
    market_regime: int,
    rows: dict[str, dict[str, Any]],
    session: str,
    generation_utc: datetime,
) -> list[str]:
    """Regime-flip flatten for one scan generation (R7); returns ``"<symbol>:<ACTION>"`` tags.

    A flip sets ``reverse_flatten``. On a paper lane it does so at once. On a live lane the flip
    must have stood for ``engine.REGIME_FLIP_MIN_GENERATIONS`` consecutive scan generations and
    ``engine.REGIME_FLIP_MIN_SECONDS`` (measured between scan timestamps), and a position whose
    opposing leveraged/inverse partner is held on the same lane (a pair the owner holds on
    purpose) is not flattened by a regime reading at all.

    When the regime reverts, the count starts over and a ``reverse_flatten`` that this policy
    set is withdrawn, provided no exit order has been sent. A trigger that came from the
    flatten request alone is withdrawn with it, so the stop-coverage reconciler puts the
    resting stop back. A flatten set by the peak-climax reverse is never touched here.
    """
    actions: list[str] = []
    for sym, guard in guards.items():
        if guard.lifecycle_closed:
            continue
        guard.adverse_macro_regime = int(market_regime)
        if not guard_should_flatten_for_flip(
            guard, market_regime=market_regime, rows=rows, session=session
        ):
            guard.regime_flip_generations = 0
            guard.regime_flip_since = None
            if not guard.regime_flip_flatten:
                continue
            guard.regime_flip_flatten = False
            if guard.last_exit_submit_mono > 0.0 or not guard.reverse_flatten:
                actions.append(f"{sym}:REGIME_REVERTED_EXIT_ALREADY_SENT")
                continue
            guard.reverse_flatten = False
            if guard.triggered and guard.trigger_cause == "REVERSE_FLATTEN":
                guard.triggered = False
                guard.trigger_cause = ""
                guard.save()
            actions.append(f"{sym}:REGIME_FLIP_CLEARED")
            continue
        guard.regime_flip_generations += 1
        if guard.regime_flip_since is None:
            guard.regime_flip_since = generation_utc
        if guard.reverse_flatten:
            continue
        if guard.lane.environment == "LIVE":
            same_lane = {
                other_sym.strip().upper(): (other.side, other.lane.account)
                for other_sym, other in guards.items()
                if other.lane is guard.lane and not other.lifecycle_closed
            }
            if find_opposing_inverse_pair_conflict(sym, guard.side, same_lane) is not None:
                actions.append(f"{sym}:REGIME_FLIP_HELD_OPPOSING_PAIR")
                continue
            stood_secs = (generation_utc - guard.regime_flip_since).total_seconds()
            if (
                guard.regime_flip_generations < engine.REGIME_FLIP_MIN_GENERATIONS
                or stood_secs < engine.REGIME_FLIP_MIN_SECONDS
            ):
                actions.append(f"{sym}:REGIME_FLIP_PENDING")
                continue
        guard.reverse_flatten = True
        guard.regime_flip_flatten = True
        actions.append(f"{sym}:REGIME_FLIP_FLATTEN")
    return actions


def protection_fault_alerts(code: str | None, consecutive: int) -> bool:
    """Whether a guard's protection fault is an alert (R13).

    Three in a row of any code, and at once for a code after which the guard sends nothing
    more on its own (a spent exit ladder): those shares then wait for an operator.
    """
    if not code:
        return False
    return consecutive >= PROTECTION_FAULT_ALERT_COUNT or code in _IMMEDIATE_ALERT_FAULT_CODES


def _parse_activity_time(raw: Any) -> datetime | None:
    """A broker activity's ``transaction_time`` as an aware datetime; ``None`` if unparseable."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return _as_utc(datetime.fromisoformat(raw.strip().replace("Z", "+00:00")))
    except ValueError:
        return None


def _consume_read_slot(lane: AlpacaPaperLane, now_s: float) -> bool:
    """Take one rate-budget slot for a broker read, never from the exit reserve (R14).

    A read that finds only the exit reserve left is deferred and counted
    (``reads_deferred_total``); the caller skips it and tries again on its next cycle.
    """
    if lane.rate_budget.try_consume(now_s, is_exit=False):
        return True
    lane.counters["reads_deferred_total"] = lane.counters.get("reads_deferred_total", 0) + 1
    return False


def _as_utc(moment: Any) -> datetime | None:
    """``moment`` as an aware UTC datetime; ``None`` when it is not a datetime."""
    if not isinstance(moment, datetime):
        return None
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def _parse_positive_decimal(raw: Any) -> Decimal | None:
    if raw in (None, "") or isinstance(raw, bool):
        return None
    try:
        val = raw if isinstance(raw, Decimal) else Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    return val if val.is_finite() and val > Decimal("0") else None


def _parse_finite_decimal(raw: Any) -> Decimal | None:
    if raw in (None, "") or isinstance(raw, bool):
        return None
    try:
        val = raw if isinstance(raw, Decimal) else Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    return val if val.is_finite() else None


def _select_causal_nbbo_mark(quote: Any, side: str) -> Decimal | None:
    """Return causal protective NBBO mark: bid for LONG, ask for SHORT, midpoint fallback."""
    bid = _parse_positive_decimal(getattr(quote, "bid_price", None))
    ask = _parse_positive_decimal(getattr(quote, "ask_price", None))
    if bid is not None and ask is not None:
        if bid > ask:
            return None
        if side == "LONG":
            return bid
        if side == "SHORT":
            return ask
        return (bid + ask) / Decimal("2")
    return bid if side == "LONG" else ask


def drive_guard_price(
    guard: Guard,
    price: Decimal,
    session: str,
    *,
    trade_ts: Any,
    source: Literal["STREAM", "REST", "REST_QUOTE"] = "STREAM",
    now_utc: datetime | None = None,
    unprotected_shares_count: int = 0,
) -> bool:
    """Feed one print to a guard (R2); True when the guard acted on it.

    The print is taken when its exchange timestamp is not older than the last one the guard
    acted on. No wall clock is involved, so a host clock that runs behind or ahead cannot
    blind a guard. A guard that has had no price for ``GUARD_PRICE_REST_FALLBACK_SECS`` takes
    the next print whatever its timestamp, so one bad timestamp cannot starve it either.

    A REST latest-trade poll that returns the print the guard already has confirms that
    nothing newer traded: the price age restarts, and the guard is driven again only when it
    has an exit in progress (the exit ladder advances on every tick).

    An error while supervising this position is this guard's protection fault (R13) with a
    consecutive count; it is never raised, so other symbols and entries carry on.
    """
    if not price.is_finite() or price <= 0:
        return False
    now_mono = time.monotonic()
    guard.last_heartbeat_mono = now_mono
    stamp = _as_utc(trade_ts)
    last = guard.last_trade_ts
    if stamp is not None and last is not None:
        starving = guard.price_age_secs(now_mono) > GUARD_PRICE_REST_FALLBACK_SECS
        if stamp < last and not starving:
            return False  # An out-of-order print: the guard already acted on a newer one.
        if stamp == last and source == "REST" and not (guard.triggered or guard.reverse_flatten):
            guard.last_price_mono = now_mono
            guard.last_price_source = source
            return False
    if stamp is not None and (source == "STREAM" or last is None or stamp >= last):
        guard.last_trade_ts = stamp
    guard.last_price_source = source
    try:
        guard.on_price(price, session, unprotected_shares_count=unprotected_shares_count)
    except Exception as exc:  # noqa: BLE001
        guard.last_price_mono = now_mono
        guard._note_protection_fault(
            f"{_SUPERVISION_FAULT_PREFIX}{type(exc).__name__.upper()}", exc
        )
        return False
    if (guard.protection_fault_code or "").startswith(_SUPERVISION_FAULT_PREFIX):
        guard.protection_fault_code = None
        guard.protection_fault_count = 0
    if (
        guard.native_stop_waiting_for_price
        and session != "CLOSED"
        and stamp is not None
        and (last is None or stamp > last)
        and 0
        <= ((now_utc or datetime.now(UTC)) - stamp).total_seconds()
        <= SYNTHETIC_PRICE_AGE_MAX_SECS
        and engine.classify_us_equity_session_et(int(stamp.timestamp() * 1_000_000_000)) == session
        and not runner._at_or_through(price, guard.stop, long=guard.side == "LONG")
    ):
        guard.native_stop_waiting_for_price = False
        if guard.native_stop_crossed_price_backoff and guard.next_stop_attach_mono == 0.0:
            # The first eligible print makes the retry due immediately. Anchor the coverage
            # grace here so later prints cannot extend it if the reconcile misses the retry.
            guard.next_stop_attach_mono = now_mono
    return True


def _measure_broker_clock_skew_and_open(broker: Any) -> tuple[Decimal | None, bool | None]:
    """Read broker clock once, returning ``(skew_secs_or_None, is_open_or_None)``."""
    get_clock = getattr(broker, "get_clock", None)
    if not callable(get_clock):
        return None, None
    sent = time.time()
    try:
        clock = get_clock()
    except Exception as exc:  # noqa: BLE001
        LOG.warning("Broker clock unreadable: %s", exc)
        return None, None
    received = time.time()
    raw_open = getattr(clock, "is_open", None)
    is_open = bool(raw_open) if isinstance(raw_open, bool) else None
    stamp = _as_utc(getattr(clock, "timestamp", None))
    if stamp is None or received - sent > 2 * float(CLOCK_SKEW_MAX_SECS):
        return None, is_open
    host_mid = (Decimal(str(sent)) + Decimal(str(received))) / 2
    return (Decimal(str(stamp.timestamp())) - host_mid).quantize(Decimal("0.001")), is_open


def _measure_broker_clock_skew(broker: Any) -> Decimal | None:
    """Broker clock minus host clock, in seconds; ``None`` when it cannot be measured.

    The host time is the midpoint of the request. A read that takes longer than twice the
    skew limit cannot decide a one-second question and is discarded, as is a clock that
    states no timestamp.
    """
    skew, _ = _measure_broker_clock_skew_and_open(broker)
    return skew


_DEFAULT_MEASURE_BROKER_CLOCK_SKEW = _measure_broker_clock_skew


def _exit_collar_mult(attempt: int, refusals: int) -> int:
    """Collar rung of the exit ladder: 1x, widening to ``EXIT_LADDER_MAX_COLLAR_MULT`` x."""
    return min(
        EXIT_LADDER_MAX_COLLAR_MULT,
        1 + max(0, attempt) // EXIT_LADDER_ATTEMPTS_PER_RUNG + max(0, refusals),
    )


def _enum_text(raw: Any) -> str:
    """Lower-case text of a broker enum, or of the plain string a broker double carries."""
    return str(getattr(raw, "value", raw) or "").strip().lower()


def _is_harness_stop(order: Any) -> bool:
    """True for a standalone fixed stop this harness placed (client order id ``stop-...``)."""
    return (
        str(getattr(order, "client_order_id", "") or "").startswith(_HARNESS_STOP_PREFIX)
        and _order_type_text(order) != _TRAILING_STOP_ORDER_TYPE
    )


def _available_qty(position: Any, *, long: bool) -> Decimal | None:
    """Shares of a position no resting order has reserved; ``None`` when the broker states none.

    For a long the figure goes below zero when resting orders hold more than is left: that is
    read as nothing free. For a short the broker reports it with the position's sign, so the
    magnitude is taken.
    """
    raw = getattr(position, "qty_available", None)
    if raw in (None, "") or isinstance(raw, bool):
        return None
    try:
        available = Decimal(str(raw))
    except (InvalidOperation, ValueError):
        return None
    if not available.is_finite():
        return None
    return max(Decimal("0"), available) if long else abs(available)


def _order_type_text(order: Any) -> str:
    return _enum_text(getattr(order, "type", None) or getattr(order, "order_type", None))


def _order_remaining_qty(order: Any) -> Decimal | None:
    """Unfilled share quantity of an order; ``None`` when the order states no quantity."""
    raw_qty = getattr(order, "qty", None)
    if raw_qty in (None, "") or isinstance(raw_qty, bool):
        return None
    try:
        qty = Decimal(str(raw_qty))
        filled = Decimal(str(getattr(order, "filled_qty", None) or "0"))
    except (InvalidOperation, ValueError):
        return None
    if not qty.is_finite() or not filled.is_finite():
        return None
    return max(Decimal("0"), qty - filled)


def _normalize_broker_stop_child(
    order: Any, *, symbol: str, exit_side: str, stop_price: Decimal | None = None
) -> Any:
    raw_status = getattr(order, "status", "new")
    status_val = str(getattr(raw_status, "value", raw_status) or "new")
    raw_side = getattr(order, "side", exit_side)
    side_val = str(getattr(raw_side, "value", raw_side) or exit_side)
    raw_qty = getattr(order, "qty", None)
    raw_stop_price = getattr(order, "stop_price", None)
    is_blank_stop = raw_stop_price is None or (
        isinstance(raw_stop_price, str) and not raw_stop_price.strip()
    )
    parsed_stop = (
        runner._positive_decimal(stop_price)
        if is_blank_stop and stop_price is not None
        else runner._positive_decimal(raw_stop_price)
    )
    parsed_limit = runner._positive_decimal(getattr(order, "limit_price", None))
    return SimpleNamespace(
        id=str(getattr(order, "id", "") or ""),
        symbol=str(getattr(order, "symbol", None) or symbol),
        side=SimpleNamespace(value=side_val),
        status=SimpleNamespace(value=status_val),
        stop_price=None if parsed_stop is None else str(parsed_stop),
        limit_price=None if parsed_limit is None else str(parsed_limit),
        replaces=getattr(order, "replaces", None),
        replaced_by=getattr(order, "replaced_by", None),
        filled_qty=str(getattr(order, "filled_qty", None) or "0"),
        qty=None if raw_qty in (None, "") else str(raw_qty),
        client_order_id=str(getattr(order, "client_order_id", "") or ""),
        order_type=_order_type_text(order),
        time_in_force=_enum_text(getattr(order, "time_in_force", None)),
    )


def _retain_linked_stop(guard: Guard) -> None:
    """Raise the guard's stop in memory to a confirmed child's tighter price; never journal it.

    The journal stop also feeds the profit-lock tier and fast-sell arming of every guard rebuilt
    from it, so an owner's price written there would arm an exit the harness never chose.
    """
    child = guard.child
    # A partly filled stop has already triggered: taking its price would exit the remainder.
    if child is None or _enum_text(child.status) not in {"new", "accepted"}:
        return
    child_px = runner._positive_decimal(getattr(child, "stop_price", None))
    if child_px is None:
        return
    better = max if guard.side == "LONG" else min
    guard.stop = better(guard.stop, child_px)


def _stop_covers_position(child: Any, whole: Decimal) -> bool:
    """True when the stop's unfilled quantity covers ``whole`` shares (at least one).

    The coverage pass links, and raises to, a stop only once the position is fully covered: a
    stop for part of the shares must not set the exit level for all of them.
    """
    if whole < 1:
        return False
    remaining = _order_remaining_qty(child)
    # A stop that states no quantity is taken to cover the whole position.
    return remaining is None or remaining >= whole


def _flatten_open_orders(orders: Iterable[Any]) -> list[Any]:
    pending = list(orders)
    flat: list[Any] = []
    seen: set[str] = set()
    pending.reverse()
    while pending:
        order = pending.pop()
        key = str(getattr(order, "id", "") or id(order))
        if key in seen:
            continue
        seen.add(key)
        flat.append(order)
        pending.extend(getattr(order, "legs", None) or ())
    return flat


def _read_open_order_book(broker: Any) -> tuple[list[Any] | None, bool]:
    """Return flattened orders and whether the raw response attests a complete page."""
    try:
        orders = broker.get_orders(GetOrdersRequest(limit=runner.OPEN_ORDER_READ_LIMIT))
        pending = list(orders or ())
    except Exception:  # noqa: BLE001
        return None, False
    complete = isinstance(orders, list) and len(pending) < runner.OPEN_ORDER_READ_LIMIT
    return _flatten_open_orders(pending), complete


def _read_open_orders(broker: Any) -> list[Any] | None:
    """Every open order of the account with multi-leg orders flattened; ``None`` if unreadable."""
    orders, _ = _read_open_order_book(broker)
    return orders


def _exit_side_orders(open_orders: Iterable[Any], symbol: str, exit_side: str) -> list[Any]:
    """Working exit-side orders of ``symbol``.

    A ``held`` leg waits for its parent and reserves no shares, an order with absent status is
    unverified, and an order on its way out (``pending_cancel``) is no longer working: none of
    these is listed.
    """
    matched: list[Any] = []
    for order in open_orders:
        if str(getattr(order, "symbol", "") or "").strip().upper() != symbol:
            continue
        if _enum_text(getattr(order, "side", "")) != exit_side:
            continue
        if _enum_text(getattr(order, "status", "")) in _WORKING_ORDER_STATUSES:
            matched.append(order)
    return matched


def _symbol_exit_stop_orders(
    open_orders: Iterable[Any],
    symbol: str,
    exit_side: str,
    *,
    include_gtc_only: bool = False,
) -> tuple[list[Any], set[str]]:
    """Collect exit-side stop orders for ``symbol`` (deduplicated) and page-superseded IDs."""
    matched: list[Any] = []
    seen_ids: set[str] = set()
    page_superseded: set[str] = set()
    by_id: dict[str, str] = {}
    raw_matches: list[Any] = []
    for order in open_orders:
        if str(getattr(order, "symbol", "") or "").strip().upper() != symbol:
            continue
        if _enum_text(getattr(order, "side", "")) != exit_side:
            continue
        oid = str(getattr(order, "id", "") or "").strip()
        status = _enum_text(getattr(order, "status", ""))
        if oid:
            if oid in seen_ids:
                continue
            seen_ids.add(oid)
            by_id[oid] = status
        raw_matches.append(order)
        replaces = str(getattr(order, "replaces", "") or "").strip()
        if replaces and status in _CONFIRMED_WORKING_STOP_STATUSES:
            page_superseded.add(replaces)
    for order in raw_matches:
        oid = str(getattr(order, "id", "") or "").strip()
        rep_by = str(getattr(order, "replaced_by", "") or "").strip()
        if oid and rep_by:
            succ_status = by_id.get(rep_by, "")
            if succ_status in (_CONFIRMED_WORKING_STOP_STATUSES | (TERMINAL - {"rejected"})):
                page_superseded.add(oid)
        kind = _order_type_text(order)
        if kind not in _STOP_ORDER_TYPES and kind != _TRAILING_STOP_ORDER_TYPE:
            continue
        if include_gtc_only and _enum_text(getattr(order, "time_in_force", None)) != "gtc":
            continue
        matched.append(order)
    return matched, page_superseded


def _pending_cancel_cover_stops(
    open_orders: Iterable[Any], symbol: str, exit_side: str
) -> list[Any]:
    """Resting GTC stops in ``pending_cancel`` that still reserve shares and protect position."""
    matched: list[Any] = []
    for order in open_orders:
        if str(getattr(order, "symbol", "") or "").strip().upper() != symbol:
            continue
        if _enum_text(getattr(order, "side", "")) != exit_side:
            continue
        if _enum_text(getattr(order, "status", "")) != "pending_cancel":
            continue
        if _is_resting_cover_stop(order):
            matched.append(order)
    return matched


def _rate_budget_has_capacity(
    budget: risk.ProtectiveExitRateBudget,
    now_s: float,
    *,
    is_exit: bool,
    slots: int = 1,
) -> bool:
    """Read-only check whether ``budget`` has ``slots`` capacity without consuming tokens."""
    if slots < 1:
        return True
    cutoff = now_s - 60.0
    used = sum(1 for ts in getattr(budget, "_timestamps", ()) if ts > cutoff)
    limit = budget.max_rpm if is_exit else max(0, budget.max_rpm - budget.exit_reserve_rpm)
    return used + slots <= limit


type StopProtectionState = Literal[
    "ACCEPTED_PRE_ELECTION",
    "ELECTED_EXECUTABLE",
    "ELECTED_LIMIT_BLOCKED",
    "UNKNOWN",
    "NOT_WORKING_STOP",
]

_KNOWN_STOP_SESSIONS = frozenset({"RTH", "PRE_MARKET", "AFTER_HOURS", "OVERNIGHT", "CLOSED"})


@dataclass(frozen=True)
class StopProtectionClassification:
    """Explicit classification and market/order evidence for one protective stop order."""

    state: StopProtectionState
    counts_as_executable_cover: bool
    reserves_shares: bool
    remaining_qty: Decimal
    order_id: str
    order_type: str
    status: str
    side: str
    time_in_force: str
    session: str
    stop_price: Decimal | None
    limit_price: Decimal | None
    market_price: Decimal | None
    market_price_sources: tuple[str, ...]
    reason: str
    evidence: dict[str, Any]

    def to_record(self) -> dict[str, Any]:
        """Serialize as a strictly JSON-safe, float-free evidence record."""
        return {
            "order_id": self.order_id,
            "order_type": self.order_type,
            "status": self.status,
            "side": self.side,
            "time_in_force": self.time_in_force,
            "session": self.session,
            "state": self.state,
            "counts_as_executable_cover": self.counts_as_executable_cover,
            "reserves_shares": self.reserves_shares,
            "remaining_qty": str(self.remaining_qty),
            "stop_price": str(self.stop_price) if self.stop_price is not None else None,
            "limit_price": str(self.limit_price) if self.limit_price is not None else None,
            "market_price": str(self.market_price) if self.market_price is not None else None,
            "market_price_sources": list(self.market_price_sources),
            "reason": self.reason,
            "evidence": dict(self.evidence),
        }


def classify_stop_order_protection(
    order: Any,
    *,
    side: risk.Side | None = None,
    session: str = "RTH",
    market_price: Decimal | None = None,
    market_prices: Sequence[tuple[str, Any]] | None = None,
    require_gtc: bool = False,
    previously_elected: bool = False,
    corroborated_stops: Mapping[str, _CorroboratedWorkingStop] | None = None,
    terminal_order_ids: AbstractSet[str] = frozenset(),
    superseded_order_ids: AbstractSet[str] = frozenset(),
) -> StopProtectionClassification:
    """Classify a broker order's working-stop protection state from order and market evidence.

    Distinguishes:
    - ``ACCEPTED_PRE_ELECTION``: proven working protective stop not yet elected (counts as cover
      in RTH for plain/trailing stops and ``stop_limit`` orders whose limit is marketable at the
      stop trigger; non-cover in RTH when a ``stop_limit`` limit is not marketable at the stop
      trigger, and dormant/non-executable off-hours while still reserving shares).
    - ``ELECTED_EXECUTABLE``: proven elected protective stop that is currently marketable /
      executable (plain/trailing stop in RTH, or elected ``stop_limit`` within its limit).
    - ``ELECTED_LIMIT_BLOCKED``: elected ``stop_limit`` whose limit is through the current RTH
      market price (does NOT count as executable cover, but still reserves shares).
    - ``UNKNOWN``: missing status/identity/side/pricing, unrouted RTH ``accepted``, uncorroborated
      ``pending_replace``/``pending_cancel``, unknown session/side, or missing/conflicting market
      evidence (fail-closed: does NOT count as cover, preserves reservation).
    - ``NOT_WORKING_STOP``: non-stop type, terminal/held/``pending_new``/superseded status, wrong
      direction, non-GTC when required, or zero remaining shares.
    """
    order_id = str(getattr(order, "id", "") or "").strip()
    status = _enum_text(getattr(order, "status", ""))
    kind = _order_type_text(order)
    order_side = _enum_text(getattr(order, "side", ""))
    tif = _enum_text(getattr(order, "time_in_force", None))
    total_qty = _parse_finite_decimal(getattr(order, "qty", None))
    filled_raw = _parse_finite_decimal(getattr(order, "filled_qty", None))
    filled = filled_raw if filled_raw is not None and filled_raw >= Decimal("0") else Decimal("0")
    remaining_raw = _order_remaining_qty(order)
    remaining = remaining_raw if remaining_raw is not None else Decimal("0")
    raw_stop_price = getattr(order, "stop_price", None)
    raw_limit_price = getattr(order, "limit_price", None)
    stop_px = runner._positive_decimal(raw_stop_price)
    limit_px = runner._positive_decimal(raw_limit_price)
    trail_pct = runner._positive_decimal(getattr(order, "trail_percent", None))
    trail_px = runner._positive_decimal(getattr(order, "trail_price", None))
    reserves_shares = bool(
        (status in _RESERVING_STOP_STATUSES or status == "")
        and (not order_id or order_id not in terminal_order_ids)
        and (not order_id or order_id not in superseded_order_ids)
        and (remaining_raw is None or remaining_raw > Decimal("0"))
    )

    observations: list[tuple[str, Decimal]] = []
    invalid_observations: list[dict[str, str]] = []
    seen_obs: set[tuple[str, Decimal]] = set()
    if market_prices is not None:
        for src, raw_val in market_prices:
            if raw_val is None:
                continue
            parsed = runner._positive_decimal(raw_val)
            if parsed is None:
                invalid_observations.append({"source": str(src), "raw": str(raw_val)})
            elif (str(src), parsed) not in seen_obs:
                seen_obs.add((str(src), parsed))
                observations.append((str(src), parsed))
    if market_price is not None:
        parsed_single = runner._positive_decimal(market_price)
        if parsed_single is None:
            invalid_observations.append({"source": "market_price", "raw": str(market_price)})
        elif ("market_price", parsed_single) not in seen_obs and not any(
            px == parsed_single for _, px in observations
        ):
            seen_obs.add(("market_price", parsed_single))
            observations.append(("market_price", parsed_single))

    primary_px = observations[0][1] if observations else None
    obs_sources = tuple(src for src, _ in observations)
    base_evidence: dict[str, Any] = {
        "order_status": status,
        "order_type": kind,
        "order_side": order_side,
        "time_in_force": tif,
        "filled_qty": str(filled),
        "previously_elected": bool(previously_elected),
        "market_observations": [{"source": src, "price": str(px)} for src, px in observations],
        "invalid_market_observations": invalid_observations,
    }

    def _result(
        state: StopProtectionState,
        *,
        executable: bool,
        reason: str,
        extra: dict[str, Any] | None = None,
        reserves: bool | None = None,
    ) -> StopProtectionClassification:
        ev = dict(base_evidence)
        ev["filled_qty"] = str(filled)
        if extra:
            ev.update(extra)
        return StopProtectionClassification(
            state=state,
            counts_as_executable_cover=executable,
            reserves_shares=reserves_shares if reserves is None else reserves,
            remaining_qty=remaining,
            order_id=order_id,
            order_type=kind,
            status=status,
            side=order_side,
            time_in_force=tif,
            session=session,
            stop_price=stop_px,
            limit_price=limit_px,
            market_price=primary_px,
            market_price_sources=obs_sources,
            reason=reason,
            evidence=ev,
        )

    long: bool | None
    if side is not None:
        expected_exit_side = "sell" if side == "LONG" else "buy"
        if order_side and order_side != expected_exit_side:
            return _result("NOT_WORKING_STOP", executable=False, reason="WRONG_SIDE")
        long = side == "LONG"
    elif order_side in {"sell", "buy"}:
        long = order_side == "sell"
    else:
        long = None

    if kind not in _STOP_ORDER_TYPES and kind != _TRAILING_STOP_ORDER_TYPE:
        return _result("NOT_WORKING_STOP", executable=False, reason="NON_STOP_ORDER_TYPE")
    if side is not None and not order_side:
        return _result("UNKNOWN", executable=False, reason="MISSING_ORDER_SIDE")
    if status in TERMINAL or status == "held":
        return _result(
            "NOT_WORKING_STOP",
            executable=False,
            reason=f"STATUS_{status.upper()}",
            reserves=False,
        )
    if status == "pending_new":
        return _result(
            "NOT_WORKING_STOP",
            executable=False,
            reason="STATUS_PENDING_NEW",
            reserves=False,
        )
    if not status:
        return _result("UNKNOWN", executable=False, reason="MISSING_ORDER_STATUS")
    if not order_id:
        return _result("UNKNOWN", executable=False, reason="MISSING_ORDER_ID")
    if order_id in terminal_order_ids:
        return _result(
            "NOT_WORKING_STOP",
            executable=False,
            reason="ORDER_TERMINAL_VIA_EVENT",
            reserves=False,
        )
    if order_id in superseded_order_ids:
        return _result(
            "NOT_WORKING_STOP",
            executable=False,
            reason="PREDECESSOR_SUPERSEDED",
            reserves=False,
        )
    if require_gtc and tif != "gtc":
        return _result(
            "NOT_WORKING_STOP",
            executable=False,
            reason=f"TIF_{(tif or 'MISSING').upper()}_NOT_GTC",
        )
    if remaining_raw is None:
        return _result("UNKNOWN", executable=False, reason="MISSING_OR_INVALID_QTY")
    if remaining_raw <= Decimal("0"):
        return _result(
            "NOT_WORKING_STOP", executable=False, reason="ZERO_REMAINING_QTY", reserves=False
        )
    if session not in _KNOWN_STOP_SESSIONS:
        return _result("UNKNOWN", executable=False, reason="UNKNOWN_SESSION")

    prior = corroborated_stops.get(order_id) if corroborated_stops else None
    corroborated_predecessor = False

    if status in _CONFIRMED_WORKING_STOP_STATUSES:
        if prior is not None:
            if prior.terminal:
                return _result(
                    "NOT_WORKING_STOP",
                    executable=False,
                    reason="ORDER_TERMINAL_VIA_EVENT",
                    reserves=False,
                )
            eff_filled = max(filled, prior.filled_qty)
            if total_qty is not None:
                eff_remaining = max(Decimal("0"), total_qty - eff_filled)
            else:
                eff_remaining = min(remaining, prior.remaining_qty)
            filled = eff_filled
            remaining = eff_remaining
            if remaining <= Decimal("0"):
                return _result(
                    "NOT_WORKING_STOP",
                    executable=False,
                    reason="ZERO_REMAINING_QTY",
                    reserves=False,
                )
    elif status == "accepted":
        if session == "RTH":
            return _result(
                "UNKNOWN",
                executable=False,
                reason="STATUS_ACCEPTED_UNROUTED",
                extra={"unrouted_accepted": True},
            )
    elif status in _PENDING_PRIOR_STOP_STATUSES:
        if prior is None:
            return _result(
                "UNKNOWN",
                executable=False,
                reason=f"STATUS_{status.upper()}_UNCORROBORATED",
                extra={"corroborated_predecessor": False},
            )
        if prior.terminal:
            return _result(
                "NOT_WORKING_STOP",
                executable=False,
                reason="PREDECESSOR_TERMINAL",
                extra={"corroborated_predecessor": False},
                reserves=False,
            )
        order_sym = str(getattr(order, "symbol", "") or "").strip().upper()
        if (
            (order_sym and order_sym != prior.symbol)
            or order_side != prior.side
            or kind != prior.order_type
            or tif != prior.time_in_force
            or (total_qty is not None and total_qty > prior.qty)
        ):
            return _result(
                "UNKNOWN",
                executable=False,
                reason=f"STATUS_{status.upper()}_TERMS_MISMATCH",
                extra={"corroborated_predecessor": False},
            )
        price_ok = (
            (kind == "stop" and prior.stop_price is not None and stop_px == prior.stop_price)
            or (
                kind == "stop_limit"
                and prior.stop_price is not None
                and prior.limit_price is not None
                and stop_px == prior.stop_price
                and limit_px == prior.limit_price
            )
            or (
                kind == _TRAILING_STOP_ORDER_TYPE
                and (prior.stop_price is None or stop_px is None or stop_px == prior.stop_price)
                and prior.trail_percent == trail_pct
                and prior.trail_price == trail_px
            )
        )
        if not price_ok:
            return _result(
                "UNKNOWN",
                executable=False,
                reason=f"STATUS_{status.upper()}_PRICE_MISMATCH",
                extra={"corroborated_predecessor": False},
            )
        eff_filled = max(filled, prior.filled_qty)
        bounded_total = min(total_qty, prior.qty) if total_qty is not None else prior.qty
        eff_remaining = max(
            Decimal("0"),
            min(remaining, bounded_total - eff_filled, prior.remaining_qty),
        )
        filled = eff_filled
        remaining = eff_remaining
        if remaining <= Decimal("0"):
            return _result(
                "NOT_WORKING_STOP",
                executable=False,
                reason="ZERO_REMAINING_QTY",
                extra={"corroborated_predecessor": True},
                reserves=False,
            )
        corroborated_predecessor = True
    else:
        return _result("UNKNOWN", executable=False, reason=f"STATUS_{status.upper()}")

    if session != "RTH":
        if kind == "stop" and raw_stop_price not in (None, "") and stop_px is None:
            return _result("UNKNOWN", executable=False, reason="INVALID_STOP_PRICE")
        if kind == "stop_limit" and (stop_px is None or limit_px is None):
            return _result(
                "UNKNOWN", executable=False, reason="MISSING_OR_INVALID_STOP_LIMIT_PRICES"
            )
        return _result(
            "ACCEPTED_PRE_ELECTION",
            executable=False,
            reason=f"SESSION_{session}_STOPS_DORMANT",
            extra={
                "dormant_offhours": True,
                "corroborated_predecessor": corroborated_predecessor,
            },
        )

    pred_extra = {"corroborated_predecessor": corroborated_predecessor}
    already_elected = bool(
        previously_elected or status == "partially_filled" or filled > Decimal("0")
    )
    if kind in {"stop", _TRAILING_STOP_ORDER_TYPE}:
        if kind == "stop" and stop_px is None:
            return _result("UNKNOWN", executable=False, reason="MISSING_OR_INVALID_STOP_PRICE")
        if stop_px is not None and observations and long is not None:
            elected_any = already_elected or any(
                runner._at_or_through(px, stop_px, long=long) for _, px in observations
            )
            if elected_any:
                return _result(
                    "ELECTED_EXECUTABLE",
                    executable=True,
                    reason="MARKET_STOP_ELECTED",
                    extra=pred_extra,
                )
            return _result(
                "ACCEPTED_PRE_ELECTION",
                executable=True,
                reason="BEFORE_STOP_ELECTION",
                extra=pred_extra,
            )
        if already_elected:
            return _result(
                "ELECTED_EXECUTABLE",
                executable=True,
                reason="MARKET_STOP_PARTIAL_FILL",
                extra=pred_extra,
            )
        return _result(
            "ACCEPTED_PRE_ELECTION",
            executable=True,
            reason="WORKING_MARKET_STOP",
            extra=pred_extra,
        )

    # kind == "stop_limit" in RTH
    if long is None:
        return _result("UNKNOWN", executable=False, reason="UNKNOWN_POSITION_SIDE")
    if stop_px is None or limit_px is None:
        return _result("UNKNOWN", executable=False, reason="MISSING_OR_INVALID_STOP_LIMIT_PRICES")
    if invalid_observations:
        return _result("UNKNOWN", executable=False, reason="INVALID_MARKET_PRICE_EVIDENCE")
    if not observations:
        return _result("UNKNOWN", executable=False, reason="MISSING_MARKET_PRICE_EVIDENCE")

    limit_marketable_at_stop = (limit_px <= stop_px) if long else (limit_px >= stop_px)
    per_obs: list[dict[str, Any]] = []
    states: set[StopProtectionState] = set()
    exec_flags: set[bool] = set()
    for src, px in observations:
        elected = already_elected or runner._at_or_through(px, stop_px, long=long)
        marketable = (px >= limit_px) if long else (px <= limit_px)
        obs_state: StopProtectionState
        if not elected:
            obs_state = "ACCEPTED_PRE_ELECTION"
            obs_exec = limit_marketable_at_stop
        elif marketable:
            obs_state = "ELECTED_EXECUTABLE"
            obs_exec = True
        else:
            obs_state = "ELECTED_LIMIT_BLOCKED"
            obs_exec = False
        states.add(obs_state)
        exec_flags.add(obs_exec)
        per_obs.append(
            {
                "source": src,
                "price": str(px),
                "elected": elected,
                "marketable": marketable,
                "state": obs_state,
                "executable": obs_exec,
            }
        )

    extra_obs = {
        "market_observations": per_obs,
        "corroborated_predecessor": corroborated_predecessor,
        "limit_marketable_at_stop": limit_marketable_at_stop,
    }
    if len(exec_flags) > 1:
        return _result(
            "UNKNOWN",
            executable=False,
            reason="AMBIGUOUS_MARKET_PRICE_EVIDENCE",
            extra=extra_obs,
        )
    if states == {"ELECTED_LIMIT_BLOCKED"}:
        return _result(
            "ELECTED_LIMIT_BLOCKED",
            executable=False,
            reason="ELECTED_PRICE_THROUGH_LIMIT",
            extra=extra_obs,
        )
    if "ELECTED_EXECUTABLE" in states:
        return _result(
            "ELECTED_EXECUTABLE",
            executable=True,
            reason="ELECTED_WITHIN_LIMIT",
            extra=extra_obs,
        )
    if not limit_marketable_at_stop:
        return _result(
            "ACCEPTED_PRE_ELECTION",
            executable=False,
            reason="PRE_ELECTION_LIMIT_NOT_MARKETABLE_AT_STOP",
            extra=extra_obs,
        )
    return _result(
        "ACCEPTED_PRE_ELECTION",
        executable=True,
        reason="BEFORE_STOP_ELECTION",
        extra=extra_obs,
    )


def _classify_open_stop_orders(
    open_orders: Iterable[Any],
    symbol: str,
    exit_side: str,
    *,
    session: str = "RTH",
    market_price: Decimal | None = None,
    market_prices: Sequence[tuple[str, Any]] | None = None,
    require_gtc: bool = False,
    elected_order_ids: Iterable[str] = (),
    corroborated_stops: Mapping[str, _CorroboratedWorkingStop] | None = None,
    terminal_order_ids: AbstractSet[str] = frozenset(),
    superseded_order_ids: AbstractSet[str] = frozenset(),
    include_gtc_only: bool = False,
) -> list[StopProtectionClassification]:
    """Classify all exit-side stop orders on ``symbol`` with full evidence records."""
    side: risk.Side = "LONG" if exit_side == "sell" else "SHORT"
    elected_set = set(elected_order_ids)
    orders, page_superseded = _symbol_exit_stop_orders(
        open_orders, symbol, exit_side, include_gtc_only=include_gtc_only
    )
    all_superseded = set(superseded_order_ids) | page_superseded
    results: list[StopProtectionClassification] = []
    for order in orders:
        oid = str(getattr(order, "id", "") or "").strip()
        results.append(
            classify_stop_order_protection(
                order,
                side=side,
                session=session,
                market_price=market_price,
                market_prices=market_prices,
                require_gtc=require_gtc,
                previously_elected=bool(oid and oid in elected_set),
                corroborated_stops=corroborated_stops,
                terminal_order_ids=terminal_order_ids,
                superseded_order_ids=all_superseded,
            )
        )
    return results


def _is_releasable_exit_reservation(
    order: Any,
    *,
    side: risk.Side,
    session: str = "RTH",
    market_price: Decimal | None = None,
    market_prices: Sequence[tuple[str, Any]] | None = None,
    elected_order_ids: Iterable[str] = (),
    corroborated_stops: Mapping[str, _CorroboratedWorkingStop] | None = None,
    terminal_order_ids: AbstractSet[str] = frozenset(),
    superseded_order_ids: AbstractSet[str] = frozenset(),
) -> bool:
    """True when an open exit-side order can be cancelled to free shares for a residual exit.

    Preserves harness exits, individually executable working stops, and stop-limits whose
    executability is ``UNKNOWN`` (ambiguous market evidence or unverified status). Releases
    non-stop reservations (e.g. owner limits) and ``stop_limit`` orders proven
    ``ELECTED_LIMIT_BLOCKED``.
    """
    if str(getattr(order, "client_order_id", "") or "").startswith(_HARNESS_EXIT_PREFIX):
        return False
    oid = str(getattr(order, "id", "") or "").strip()
    elected_set = set(elected_order_ids)
    cls = classify_stop_order_protection(
        order,
        side=side,
        session=session,
        market_price=market_price,
        market_prices=market_prices,
        previously_elected=bool(oid and oid in elected_set),
        corroborated_stops=corroborated_stops,
        terminal_order_ids=terminal_order_ids,
        superseded_order_ids=superseded_order_ids,
    )
    if cls.counts_as_executable_cover or cls.state == "UNKNOWN":
        return False
    if cls.state == "ELECTED_LIMIT_BLOCKED":
        return True
    return cls.state == "NOT_WORKING_STOP" and cls.reason == "NON_STOP_ORDER_TYPE"


def _is_working_stop_order(
    order: Any,
    *,
    side: risk.Side | None = None,
    session: str = "RTH",
    market_price: Decimal | None = None,
    market_prices: Sequence[tuple[str, Any]] | None = None,
    require_gtc: bool = False,
    previously_elected: bool = False,
    corroborated_stops: Mapping[str, _CorroboratedWorkingStop] | None = None,
    terminal_order_ids: AbstractSet[str] = frozenset(),
    superseded_order_ids: AbstractSet[str] = frozenset(),
) -> bool:
    """True when ``order`` is an individually executable working broker stop."""
    return classify_stop_order_protection(
        order,
        side=side,
        session=session,
        market_price=market_price,
        market_prices=market_prices,
        require_gtc=require_gtc,
        previously_elected=previously_elected,
        corroborated_stops=corroborated_stops,
        terminal_order_ids=terminal_order_ids,
        superseded_order_ids=superseded_order_ids,
    ).counts_as_executable_cover


def _working_stop_cover_qty(
    open_orders: Iterable[Any],
    symbol: str,
    exit_side: str,
    *,
    session: str = "RTH",
    market_price: Decimal | None = None,
    market_prices: Sequence[tuple[str, Any]] | None = None,
    require_gtc: bool = False,
    elected_order_ids: Iterable[str] = (),
    corroborated_stops: Mapping[str, _CorroboratedWorkingStop] | None = None,
    terminal_order_ids: AbstractSet[str] = frozenset(),
    superseded_order_ids: AbstractSet[str] = frozenset(),
) -> Decimal:
    """Remaining quantity of individually executable proven working exit-side stop orders."""
    classes = _classify_open_stop_orders(
        open_orders,
        symbol,
        exit_side,
        session=session,
        market_price=market_price,
        market_prices=market_prices,
        require_gtc=require_gtc,
        elected_order_ids=elected_order_ids,
        corroborated_stops=corroborated_stops,
        terminal_order_ids=terminal_order_ids,
        superseded_order_ids=superseded_order_ids,
    )
    return sum(
        (
            cls.remaining_qty
            for cls in classes
            if cls.counts_as_executable_cover and cls.remaining_qty > Decimal("0")
        ),
        Decimal("0"),
    )


def _working_harness_exit_qty(open_orders: Iterable[Any], symbol: str, exit_side: str) -> Decimal:
    """Remaining quantity of working harness-submitted exit orders on ``exit_side``."""
    pending = Decimal("0")
    for order in _exit_side_orders(open_orders, symbol, exit_side):
        if not str(getattr(order, "client_order_id", "") or "").startswith(_HARNESS_EXIT_PREFIX):
            continue
        remaining = _order_remaining_qty(order)
        if remaining is not None and remaining > Decimal("0"):
            pending += remaining
    return pending


def _is_resting_cover_stop(order: Any) -> bool:
    """True for a GTC stop, stop-limit or trailing stop: the only orders that count as cover.

    A DAY stop lapses at the close, so it is not cover. An order that states no type counts as
    a stop when it carries a stop price, and one that states no time in force is taken as
    resting: hand-built broker doubles state neither, the broker always states both.
    """
    order_type = _order_type_text(order)
    if order_type:
        if order_type not in _STOP_ORDER_TYPES and order_type != _TRAILING_STOP_ORDER_TYPE:
            return False
    elif runner._positive_decimal(getattr(order, "stop_price", None)) is None:
        return False
    return _enum_text(getattr(order, "time_in_force", None)) in ("", "gtc")


def _verify_normalized_stop_child(
    lane: AlpacaPaperLane,
    order: Any,
    *,
    symbol: str,
    exit_side: str,
) -> Any:
    """Normalize a broker stop ack without fabricating missing prices; verify by ID when blank."""
    child = _normalize_broker_stop_child(order, symbol=symbol, exit_side=exit_side, stop_price=None)
    if (
        child.stop_price is None
        and child.id
        and _enum_text(getattr(child, "status", "")) not in TERMINAL
        and hasattr(lane.trading_client, "get_order_by_id")
    ):
        now_s = time.time()
        can_verify = _consume_read_slot(lane, now_s) or (
            _rate_budget_has_capacity(
                lane.rate_budget,
                now_s,
                is_exit=True,
                slots=_scaled_exit_headroom_slots(
                    lane.rate_budget, _BREACH_SPECULATIVE_MIN_EXIT_HEADROOM_SLOTS, min_slots=4
                )
                + 1,
            )
            and lane.rate_budget.try_consume(now_s, is_exit=True)
        )
        if can_verify:
            try:
                fetched = lane.trading_client.get_order_by_id(child.id)
            except (APIError, OSError):
                fetched = None
            if fetched is not None:
                verified = _normalize_broker_stop_child(
                    fetched, symbol=symbol, exit_side=exit_side, stop_price=None
                )
                if (
                    verified.stop_price is not None
                    or _enum_text(getattr(verified, "status", "")) in TERMINAL
                ):
                    return verified
    return child


def _find_open_broker_stop_with_completeness(
    broker: Any,
    symbol: str,
    exit_side: str,
    *,
    open_orders: list[Any] | None = None,
    complete_book: bool | None = None,
) -> tuple[Any, bool]:
    """Return ``(best_fixed_stop, book_complete)``; ``(None, False)`` means book unreadable/full."""
    if open_orders is None:
        orders, book_ok = _read_open_order_book(broker)
    else:
        orders = open_orders
        book_ok = True if complete_book is None else bool(complete_book)
    if orders is None:
        return None, False
    best: Any = None
    best_stop: Decimal | None = None
    best_remaining = Decimal("-1")
    for ord_ in _exit_side_orders(orders, symbol, exit_side):
        if not _is_resting_cover_stop(ord_) or _order_type_text(ord_) == _TRAILING_STOP_ORDER_TYPE:
            continue
        parsed_stop = runner._positive_decimal(getattr(ord_, "stop_price", None))
        if parsed_stop is None:
            continue
        remaining = _order_remaining_qty(ord_)
        rank = remaining if remaining is not None else Decimal("0")
        if rank > best_remaining:
            best, best_stop, best_remaining = ord_, parsed_stop, rank
    if best is None or best_stop is None:
        return None, book_ok
    return (
        _normalize_broker_stop_child(
            best, symbol=symbol, exit_side=exit_side, stop_price=best_stop
        ),
        book_ok,
    )


def _find_open_broker_stop(
    broker: Any, symbol: str, exit_side: str, *, open_orders: list[Any] | None = None
) -> Any:
    """The resting fixed stop a guard can track and replace: right side, type and status.

    Side must be the exit side, the type a stop or stop-limit (never a trailing stop, whose
    stop price cannot be replaced), the order working, GTC and not ``held``. Of several, the
    one with the largest unfilled quantity is returned; its ``qty`` lets the caller top up
    partial coverage.
    """
    found, _ = _find_open_broker_stop_with_completeness(
        broker, symbol, exit_side, open_orders=open_orders
    )
    return found


def _note_stop_fault(
    lane: AlpacaPaperLane,
    guard: Guard,
    exc: APIError,
    *,
    fault_counter: str,
    action: str,
    opposite_side_resting: bool = False,
) -> str:
    """Count a refused stop order, back the guard off and return the action tag."""
    guard.stop_attach_fault_count += 1
    lane.counters[fault_counter] = lane.counters.get(fault_counter, 0) + 1
    msg = str(exc).lower()
    if exc.status_code == 422 and (
        "stop price must be less than current price" in msg
        or "stop price must be greater than current price" in msg
    ):
        # The broker's native stop validation price can differ from Position.current_price.
        # A new session-eligible print must supersede this refusal before another attach.
        guard.native_stop_waiting_for_price = True
        guard.native_stop_crossed_price_backoff = True
        delay = 0.0
        if guard.stop_attach_fault_count >= 2:
            delay = min(
                STOP_ATTACH_BACKOFF_MAX_SECS,
                STOP_ATTACH_BACKOFF_BASE_SECS
                * float(2 ** min(guard.stop_attach_fault_count - 2, 6)),
            )
        guard.next_stop_attach_mono = time.monotonic() + delay if delay else 0.0
        LOG.warning(
            "Native stop crossed broker validation price for %s on %s (HTTP 422, refusal %d); "
            "awaiting a fresh print, backoff %.0f s; tick supervision remains active",
            guard.symbol,
            lane.account,
            guard.stop_attach_fault_count,
            delay,
        )
        return "STOP_AT_OR_THROUGH_BROKER_PRICE"
    insufficient_qty = "insufficient qty" in msg or "held_for_orders" in msg
    opposite_side = "wash trade" in msg or (
        exc.status_code == 403 and opposite_side_resting and not insufficient_qty
    )
    delay = (
        STOP_ATTACH_BACKOFF_MAX_SECS
        if opposite_side
        else min(
            STOP_ATTACH_BACKOFF_MAX_SECS,
            STOP_ATTACH_BACKOFF_BASE_SECS * float(2 ** min(guard.stop_attach_fault_count - 1, 6)),
        )
    )
    guard.next_stop_attach_mono = time.monotonic() + delay
    if opposite_side:
        lane.counters["stop_attach_blocked_opposite_side"] = (
            lane.counters.get("stop_attach_blocked_opposite_side", 0) + 1
        )
    LOG.warning(
        "Native stop %s refused for %s on %s (HTTP %s): %s; the position is tick-supervised "
        "and the next try is in %.0f s",
        action,
        guard.symbol,
        lane.account,
        exc.status_code,
        exc,
        delay,
    )
    return "BLOCKED_BY_OPPOSITE_SIDE_ORDER" if opposite_side else f"FAULT_HTTP_{exc.status_code}"


def _stop_mutation_gate(lane: AlpacaPaperLane, guard: Guard, now_utc: datetime) -> str | None:
    """``None`` when a stop order may be sent for this guard now, else why not (an action tag).

    A rate-budget refusal is counted (``stop_attach_deferred_total``) and retried next tick.
    """
    if time.monotonic() < guard.next_stop_attach_mono:
        return "BACKOFF"
    if not lane.rate_budget.try_consume(now_utc.timestamp(), is_exit=True):
        lane.counters["stop_attach_deferred_total"] = (
            lane.counters.get("stop_attach_deferred_total", 0) + 1
        )
        return "DEFERRED_RATE_BUDGET"
    return None


def _ensure_guard_stop_coverage(
    lane: AlpacaPaperLane,
    guard: Guard,
    *,
    position_qty: Decimal,
    qty_available: Decimal | None,
    current_price: Decimal | None,
    open_orders: list[Any],
    session: str,
    now_utc: datetime,
    fault_counter: str = "stop_attach_faults",
) -> list[str]:
    """Bring one guard's resting exit-side stop quantity to its whole-share position.

    Cover is every working GTC stop on the exit side. Stops this harness placed (client order
    id ``stop-...``) are sized to what the other cover leaves open: attached when missing,
    resized when the position grows or shrinks, released when other cover (an activated stop
    leg) already holds the shares. A fractional remainder is recorded on the guard, not stopped.
    """
    tag = f"{lane.account}:{guard.symbol}:"
    whole = position_qty.to_integral_value(rounding=ROUND_FLOOR)
    guard.fractional_remainder = position_qty - whole
    if guard.triggered or guard.reverse_flatten or guard.lifecycle_closed:
        return []  # The exit state machine owns these shares.
    exit_side = "sell" if guard.side == "LONG" else "buy"
    entry_side = "buy" if guard.side == "LONG" else "sell"
    guard._observe_open_orders_provenance(open_orders, exit_side=exit_side)
    opposite_side_resting = bool(_exit_side_orders(open_orders, guard.symbol, entry_side))
    working = _exit_side_orders(open_orders, guard.symbol, exit_side)
    if any(
        str(getattr(order, "client_order_id", "") or "").startswith(_HARNESS_EXIT_PREFIX)
        for order in working
    ):
        return []  # An exit of this guard is in flight.
    if whole < 1:
        return [tag + "FRACTIONAL_ONLY"]
    target_whole = whole
    if guard.regt_trim_target_qty is not None:
        if whole <= Decimal(guard.regt_trim_target_qty):
            guard.regt_trim_target_qty = None
            guard.regt_trim_reserved_exit_ts = None
        elif guard.regt_trim_target_qty >= 1:
            target_whole = Decimal(guard.regt_trim_target_qty)
    cover = [order for order in working if _is_resting_cover_stop(order)]
    ensure_market_obs = guard._stop_market_prices(broker_price=current_price)
    if session == "RTH" and current_price is not None:
        guard._note_observed_stop_elections(open_orders, current_price, session)
    _, page_superseded = _symbol_exit_stop_orders(open_orders, guard.symbol, exit_side)
    all_superseded = set(guard.superseded_stop_order_ids) | page_superseded

    def _stop_cover_class(order: Any) -> StopProtectionClassification:
        oid = str(getattr(order, "id", "") or "").strip()
        return classify_stop_order_protection(
            order,
            side=guard.side,
            session=session,
            market_prices=ensure_market_obs,
            require_gtc=True,
            previously_elected=bool(oid and oid in guard.elected_stop_order_ids),
            corroborated_stops=guard.corroborated_working_stops,
            terminal_order_ids=guard.terminal_stop_order_ids,
            superseded_order_ids=all_superseded,
        )

    def _counts_for_session(cls: StopProtectionClassification) -> bool:
        return bool(
            cls.counts_as_executable_cover
            or (
                session != "RTH"
                and cls.state == "ACCEPTED_PRE_ELECTION"
                and cls.evidence.get("dormant_offhours") is True
            )
        )

    pending_cancel_cover = _pending_cancel_cover_stops(open_orders, guard.symbol, exit_side)
    pending_cancel_qty = Decimal("0")
    for pc_order in pending_cancel_cover:
        pc_cls = _stop_cover_class(pc_order)
        if _counts_for_session(pc_cls):
            pending_cancel_qty += pc_cls.remaining_qty
    own: list[Any] = []
    other_qty = Decimal("0")
    confirmed_other_qty = Decimal("0")
    for order in cover:
        if _is_harness_stop(order):
            own.append(order)
            continue
        order_status = _enum_text(getattr(order, "status", ""))
        if order_status == "pending_new":
            continue  # A replacement successor holds no shares until active.
        cls = _stop_cover_class(order)
        if not _counts_for_session(cls):
            # Unverified, pre-routing RTH accepted, uncorroborated pending, or limit-blocked
            # stops do not count as proven cover; their reservations stay in qty_available.
            continue
        other_qty += cls.remaining_qty
        if order_status in _CONFIRMED_WORKING_STOP_STATUSES or (
            session != "RTH" and order_status == "accepted"
        ):
            confirmed_other_qty += cls.remaining_qty
    if any(
        _enum_text(getattr(order, "status", "")) in ("pending_replace", "pending_new")
        for order in own
    ):
        return []  # A harness stop replacement is in transit; wait for broker settlement.
    if guard.regt_trim_target_qty is not None and any(
        _enum_text(getattr(order, "status", "")) in ("pending_replace", "pending_new")
        for order in cover
    ):
        return []  # An EOD Reg-T cover-stop replacement is in transit; wait before releasing own.
    own_qty = sum((_order_remaining_qty(order) or Decimal("0") for order in own), Decimal("0"))
    child = guard.child
    listed = {str(getattr(order, "id", "") or "") for order in cover}
    if (
        other_qty + own_qty + pending_cancel_qty < whole
        and child is not None
        and str(getattr(child, "id", "") or "") not in listed
    ):
        # The list does not show the stop this guard already knows. Ask for it by id before
        # sending another: a just-accepted order can be missing from the list.
        try:
            guard.fetch()
        except (APIError, OSError) as exc:
            LOG.warning(
                "Stop verification failed for %s on %s: %s", guard.symbol, lane.account, exc
            )
            return [tag + "VERIFY_FAULT"]
        child = guard.child
        if (
            child is not None
            and str(getattr(child, "id", "") or "") not in listed
            and _enum_text(getattr(child, "status", ""))
            in (_WORKING_ORDER_STATUSES | {"pending_cancel"})
            # R14 P1-1: Only a by-ID answer is fresh evidence for a stop this page omits. A by-ID
            # 404 leaves a second page listing (which contradicts this one) or a kept snapshot:
            # neither is cover, so it never releases a listed stop. Not counting it can only add
            # cover, bounded by the broker's qty_available.
            and not guard._last_fetch_child_missing_by_id
            and not guard._child_unverified()
        ):
            remaining = _order_remaining_qty(child)
            child_qty = remaining if remaining is not None else whole
            if _enum_text(getattr(child, "status", "")) == "pending_cancel":
                if _is_resting_cover_stop(child) and str(getattr(child, "id", "") or "") not in {
                    str(getattr(o, "id", "") or "") for o in pending_cancel_cover
                }:
                    pending_cancel_cover.append(child)
                    pending_cancel_qty += child_qty
            elif _is_harness_stop(child):
                own.append(child)
                own_qty += child_qty
            else:
                other_qty += child_qty
    target_own = max(Decimal("0"), target_whole - other_qty)
    available = (
        qty_available.to_integral_value(rounding=ROUND_FLOOR)
        if qty_available is not None
        else whole
    )
    broker = lane.trading_client
    stop_side = OrderSide.SELL if guard.side == "LONG" else OrderSide.BUY

    def link_child() -> None:
        # An adopted guard tracks the resting fixed stop it finds, so that it ratchets it.
        if guard._synthetic_parent:
            found = _find_open_broker_stop(broker, guard.symbol, exit_side, open_orders=open_orders)
            if found is not None and (
                guard.child is None
                or str(getattr(guard.child, "id", "")) != found.id
                or _enum_text(getattr(guard.child, "status", ""))
                != _enum_text(getattr(found, "status", ""))
            ):
                prev_child_id = (
                    str(getattr(guard.child, "id", "") or "") if guard.child is not None else ""
                )
                guard.child = found
                if prev_child_id:
                    guard._advance_fill_tracking_to_child(prev_child_id, found)
                # An owner's stop for part of the shares sets no exit for all of them.
                if (
                    guard._may_take_stop_price(found, whole)
                    and not guard._fill_event_needs_reconcile()
                    and not guard._has_breach_unresolved_fill_check()
                ):
                    _retain_linked_stop(guard)

    if len(own) > 1:
        # One harness stop per guard: reconcile before any controllable withdrawal so releasing a
        # duplicate never drops working stop cover below ``target_whole``. Where free shares allow
        # an atomic PATCH resize of the primary stop first, grow it before releasing extras; if
        # cancelling an extra would create an uncovered gap, keep it resting instead.
        own.sort(key=lambda order: _order_remaining_qty(order) or Decimal("0"), reverse=True)
        keep = own[0]
        keep_qty = _order_remaining_qty(keep) or Decimal("0")
        keep_status = _enum_text(getattr(keep, "status", ""))
        if other_qty + keep_qty < target_whole and available >= 1 and keep_status == "new":
            raw_keep_px = getattr(keep, "stop_price", None)
            keep_px = (
                Decimal(str(raw_keep_px)) if raw_keep_px not in (None, "", "0", 0) else guard.stop
            )
            keep_behind = keep_px < guard.stop if guard.side == "LONG" else keep_px > guard.stop
            replace_px = guard.stop if keep_behind else keep_px
            replace_due_dup = (
                time.monotonic() - guard.last_stop_replace_mono
                >= _lane_trailing_modify_cadence_secs(lane, qty=guard._closed_qty())
            )
            crossed_dup = guard.native_stop_waiting_for_price or (
                current_price is not None
                and runner._at_or_through(current_price, replace_px, long=guard.side == "LONG")
            )
            if not crossed_dup and replace_due_dup:
                if (gate := _stop_mutation_gate(lane, guard, now_utc)) is not None:
                    return [tag + gate]
                desired_keep_qty = min(target_own, keep_qty + available)
                keep_filled = Decimal(str(getattr(keep, "filled_qty", None) or "0"))
                try:
                    replaced_dup = lane.broker_replace(
                        keep.id,
                        ReplaceOrderRequest(
                            qty=int(desired_keep_qty + keep_filled),
                            stop_price=float(replace_px),
                            client_order_id=guard._next_stop_client_id(),
                        ),
                    )
                except APIError as exc:
                    return [
                        tag
                        + _note_stop_fault(
                            lane, guard, exc, fault_counter=fault_counter, action="resize"
                        )
                    ]
                guard.last_stop_replace_mono = time.monotonic()
                if _enum_text(getattr(replaced_dup, "status", "")) == "rejected":
                    lane.counters[fault_counter] = lane.counters.get(fault_counter, 0) + 1
                    guard.stop_attach_fault_count += 1
                    guard.next_stop_attach_mono = time.monotonic() + STOP_ATTACH_BACKOFF_BASE_SECS
                    return [tag + "STOP_REJECTED"]
                guard._reset_stop_attach_backoff()
                lane.counters["stop_resizes"] = lane.counters.get("stop_resizes", 0) + 1
                lane.record_rpm_activity("stop_ratchets")
                if guard._synthetic_parent:
                    guard.child = _verify_normalized_stop_child(
                        lane, replaced_dup, symbol=guard.symbol, exit_side=exit_side
                    )
                    guard._observe_order_provenance(guard.child, exit_side=exit_side)
                else:
                    guard._observe_order_provenance(replaced_dup, exit_side=exit_side)
                return [tag + "STOP_RESIZED"]
        actions: list[str] = []
        confirmed_own_qtys: dict[int, Decimal] = {}
        for idx, own_ord in enumerate(own):
            own_st = _enum_text(getattr(own_ord, "status", ""))
            own_cls = _stop_cover_class(own_ord)
            if _counts_for_session(own_cls) and (
                own_st in _CONFIRMED_WORKING_STOP_STATUSES
                or (session != "RTH" and own_st == "accepted")
            ):
                confirmed_own_qtys[idx] = own_cls.remaining_qty
            else:
                confirmed_own_qtys[idx] = Decimal("0")
        remaining_confirmed_own = sum(confirmed_own_qtys.values(), Decimal("0"))
        for idx, extra in enumerate(own[1:], start=1):
            extra_confirmed = confirmed_own_qtys[idx]
            if confirmed_other_qty + (remaining_confirmed_own - extra_confirmed) < target_whole:
                # Releasing this duplicate would leave held shares uncovered because the broker has
                # no multi-order atomic merge; hold both stops active to preserve full cover.
                actions.append(tag + "STOP_DUPLICATE_HELD_FOR_COVER")
                continue
            if (gate := _stop_mutation_gate(lane, guard, now_utc)) is not None:
                return [*actions, tag + gate]
            try:
                lane.broker_cancel(extra.id)
            except APIError as exc:
                if exc.status_code not in (404, 422):
                    return [
                        *actions,
                        tag
                        + _note_stop_fault(
                            lane, guard, exc, fault_counter=fault_counter, action="release"
                        ),
                    ]
            remaining_confirmed_own -= extra_confirmed
            actions.append(tag + "STOP_DUPLICATE_RELEASED")
        return actions

    if not own:
        if target_own == 0:
            guard._reset_stop_attach_backoff()
            guard.crossed_stop_cover_shortfall = False
            link_child()
            return []
        attach_qty = min(target_own, available)
        if attach_qty < 1:
            if pending_cancel_cover and other_qty + pending_cancel_qty >= target_whole:
                return []  # Deferred cancel stop still protects the shares and holds qty_available.
            return [tag + "UNCOVERED_NO_QTY_AVAILABLE"]
        if guard.native_stop_waiting_for_price or (
            current_price is not None
            and runner._at_or_through(current_price, guard.stop, long=guard.side == "LONG")
        ):
            # A resting stop at this level is invalid. Preserve the ratchet and let a
            # session-eligible trade print drive the supervised exit.
            guard.crossed_stop_cover_shortfall = True
            return [tag + "STOP_AT_OR_THROUGH_BROKER_PRICE"]
        if (gate := _stop_mutation_gate(lane, guard, now_utc)) is not None:
            return [tag + gate]
        stop_req = StopOrderRequest(
            symbol=guard.symbol,
            qty=float(attach_qty),
            side=stop_side,
            stop_price=float(guard.stop),
            time_in_force=TimeInForce.GTC,
            client_order_id=guard._next_stop_client_id(),
        )
        try:
            submitted_stop = lane.broker_submit(stop_req, intent="PROTECTIVE")
        except APIError as exc:
            # A refused native stop must not leave this position, or the ones after it, without
            # a Guard: record the fault and supervise on ticks instead.
            return [
                tag
                + _note_stop_fault(
                    lane,
                    guard,
                    exc,
                    fault_counter=fault_counter,
                    action="attach",
                    opposite_side_resting=opposite_side_resting,
                )
            ]
        if _enum_text(getattr(submitted_stop, "status", "")) == "rejected":
            lane.counters[fault_counter] = lane.counters.get(fault_counter, 0) + 1
            guard.stop_attach_fault_count += 1
            guard.next_stop_attach_mono = time.monotonic() + STOP_ATTACH_BACKOFF_BASE_SECS
            return [tag + "STOP_REJECTED"]
        guard._reset_stop_attach_backoff()
        if attach_qty == target_own:
            guard.crossed_stop_cover_shortfall = False
        lane.counters["stop_attaches"] = lane.counters.get("stop_attaches", 0) + 1
        if guard._synthetic_parent:
            guard.child = _verify_normalized_stop_child(
                lane, submitted_stop, symbol=guard.symbol, exit_side=exit_side
            )
            guard._observe_order_provenance(guard.child, exit_side=exit_side)
        else:
            guard._observe_order_provenance(submitted_stop, exit_side=exit_side)
        return [tag + ("STOP_ATTACHED" if attach_qty == target_own else "STOP_ATTACHED_PARTIAL")]

    stop_order = own[0]
    stop_status = _enum_text(getattr(stop_order, "status", ""))
    if stop_status in ("partially_filled", "pending_replace", "pending_new"):
        return []  # Executing or in transit: nothing to size until it settles.
    current = _order_remaining_qty(stop_order)
    current_qty = current if current is not None else target_own
    if target_own == 0:
        if confirmed_other_qty < target_whole:
            return []  # Do not release our working stop until other cover is confirmed working.
        if (gate := _stop_mutation_gate(lane, guard, now_utc)) is not None:
            return [tag + gate]
        try:
            lane.broker_cancel(stop_order.id)
        except APIError as exc:
            if exc.status_code not in (404, 422):
                return [
                    tag
                    + _note_stop_fault(
                        lane, guard, exc, fault_counter=fault_counter, action="release"
                    )
                ]
        guard._reset_stop_attach_backoff()
        lane.counters["stop_releases"] = lane.counters.get("stop_releases", 0) + 1
        if guard._synthetic_parent and str(getattr(guard.child, "id", "")) == str(stop_order.id):
            guard.child = None
        return [tag + "STOP_RELEASED"]
    # A grown position can only be covered up to what the broker has not reserved elsewhere.
    new_qty = min(target_own, current_qty + available) if target_own > current_qty else target_own
    raw_stop_px = getattr(stop_order, "stop_price", None)
    stop_px = Decimal(str(raw_stop_px)) if raw_stop_px not in (None, "", "0", 0) else guard.stop
    behind = stop_px < guard.stop if guard.side == "LONG" else stop_px > guard.stop
    replace_due = (
        time.monotonic() - guard.last_stop_replace_mono
        >= _lane_trailing_modify_cadence_secs(lane, qty=guard._closed_qty())
    )
    reprice = session == "RTH" and behind and replace_due
    if new_qty == current_qty and not reprice:
        guard._reset_stop_attach_backoff()
        link_child()
        if new_qty == target_own:
            guard.crossed_stop_cover_shortfall = False
            return []
        if pending_cancel_cover and other_qty + own_qty + pending_cancel_qty >= target_whole:
            return []
        return [tag + "UNCOVERED_NO_QTY_AVAILABLE"]
    if not replace_due:
        # On PAPER, exempt partial-fill quantity growth resizes from price-ratchet throttle so
        # newly filled shares receive immediate protective stop cover via the exit reserve.
        qty_growth_resize = lane.environment == "PAPER" and new_qty > current_qty
        if not qty_growth_resize:
            # R14: one stop replace per guard and second, a resize included. The next reconcile
            # sends it; until then the coverage audit shows what this stop does not cover.
            lane.counters["stop_replace_deferred_total"] = (
                lane.counters.get("stop_replace_deferred_total", 0) + 1
            )
            return [tag + "REPLACE_THROTTLED"]
    replace_price = guard.stop if behind else stop_px
    if guard.native_stop_waiting_for_price or (
        current_price is not None
        and runner._at_or_through(current_price, replace_price, long=guard.side == "LONG")
    ):
        if new_qty > current_qty:
            guard.crossed_stop_cover_shortfall = True
        return [tag + "STOP_AT_OR_THROUGH_BROKER_PRICE"]
    if (gate := _stop_mutation_gate(lane, guard, now_utc)) is not None:
        return [tag + gate]
    filled = Decimal(str(getattr(stop_order, "filled_qty", None) or "0"))
    try:
        replaced = lane.broker_replace(
            stop_order.id,
            ReplaceOrderRequest(
                qty=int(new_qty + filled),
                stop_price=float(replace_price),
                # The replacement is a new order: it keeps the harness's own id form.
                client_order_id=guard._next_stop_client_id(),
            ),
        )
    except APIError as exc:
        return [
            tag + _note_stop_fault(lane, guard, exc, fault_counter=fault_counter, action="resize")
        ]
    guard.last_stop_replace_mono = time.monotonic()
    if _enum_text(getattr(replaced, "status", "")) == "rejected":
        lane.counters[fault_counter] = lane.counters.get(fault_counter, 0) + 1
        guard.stop_attach_fault_count += 1
        guard.next_stop_attach_mono = time.monotonic() + STOP_ATTACH_BACKOFF_BASE_SECS
        return [tag + "STOP_REJECTED"]
    guard._reset_stop_attach_backoff()
    counter = "stop_resizes" if new_qty != current_qty else "stop_reprices"
    lane.counters[counter] = lane.counters.get(counter, 0) + 1
    lane.record_rpm_activity("stop_ratchets")
    if guard._synthetic_parent:
        # R11 F7 / R12 P1-4: Never fabricate guard.stop when a resize/reprice acknowledgment omits
        # or blanks stop_price; preserve unknown pricing and verify by order ID. Once a verified
        # full-cover replacement stop is confirmed clear of current_price, apply its tighter price
        # to synthetic protection immediately (preserving the partial-owner rule) so direct
        # transition into after-hours triggers on the first breach without another clear RTH print.
        guard.child = _verify_normalized_stop_child(
            lane, replaced, symbol=guard.symbol, exit_side=exit_side
        )
        guard._observe_order_provenance(guard.child, exit_side=exit_side)
        verified_px = (
            runner._positive_decimal(getattr(guard.child, "stop_price", None))
            if guard.child is not None
            else None
        )
        if (
            guard.child is not None
            and verified_px is not None
            and _stop_covers_position(guard.child, whole)
            and guard._may_take_stop_price(guard.child, whole)
            and not guard._fill_event_needs_reconcile()
            and not guard._has_breach_unresolved_fill_check()
            and (
                current_price is None
                or not runner._at_or_through(current_price, verified_px, long=guard.side == "LONG")
            )
        ):
            _retain_linked_stop(guard)
    return [tag + ("STOP_RESIZED" if new_qty != current_qty else "STOP_REPRICED")]


def ensure_native_protective_stops(
    farm: PaperFarmCoordinator,
    guards: dict[str, Guard],
    *,
    session: str,
    now_utc: datetime,
    snapshots: Mapping[str, tuple[list[Any], list[Any]]] | None = None,
) -> list[str]:
    """Stop-coverage reconciler (R1): resting exit-side stop quantity equals each position.

    Reads positions and open orders of every lane itself and acts per position, in every
    session: a GTC stop rests off-hours and arms at the next open, alongside the synthetic
    tick supervision. It re-attaches after an external cancel, resizes when the position grows
    or shrinks, tops up partial coverage and covers a partially filled OTO parent. A standalone
    stop of this harness whose symbol is no longer held is released. A rate-budget refusal is
    counted (``stop_attach_deferred_total``) and retried on the next call.

    ``snapshots`` (account -> positions, flattened open orders) lets a caller that has just
    read the broker hand those reads in, so that one pair of reads per lane serves both this
    reconciler and the coverage auditor. An account missing from it was not read this cycle
    and is left alone; the caller that read knows and reports why.

    Returns one ``"<account>:<symbol>:<ACTION>"`` tag per action or finding. ``UNMANAGED`` (a
    position without a guard), ``SIDE_FLIP``, ``FLAT`` (a filled guard without a position) and
    ``LIFECYCLE_ENDED`` ask the caller to rebuild the guards (``restore_guards`` + adoption).
    Never raises on a broker refusal; a lane that fails its integrity check does raise.
    """
    actions: list[str] = []
    heartbeat_mono = time.monotonic()
    for acct, lane in farm.lanes.items():
        lane.assert_integrity()
        broker = lane.trading_client
        open_orders: list[Any] | None
        if snapshots is not None:
            if acct not in snapshots:
                continue
            positions, open_orders = snapshots[acct]
        else:
            try:
                positions = list(broker.get_all_positions() or ())
            except (APIError, OSError) as exc:
                LOG.warning("Stop coverage: positions of %s unreadable: %s", acct, exc)
                actions.append(f"{acct}:*:READ_FAULT")
                continue
            open_orders = _read_open_orders(broker)
            if open_orders is None:
                LOG.warning("Stop coverage: open orders of %s unreadable", acct)
                actions.append(f"{acct}:*:READ_FAULT")
                continue
        for guard in guards.values():
            if guard.lane is lane:
                guard.last_heartbeat_mono = heartbeat_mono  # the supervisor looked at it
        held_symbols: set[str] = set()
        listed_symbols: set[str] = set()
        for pos in positions:
            listed_symbols.add(str(getattr(pos, "symbol", "") or "").strip().upper())
            parsed = _parse_position_for_adoption(pos)
            if parsed is None:
                continue
            sym, side, abs_qty, _entry_px, _curr_px = parsed
            held_symbols.add(sym)
            guard = guards.get(sym)
            if guard is None or guard.lane is not lane:
                actions.append(f"{acct}:{sym}:UNMANAGED")
                continue
            if guard.lifecycle_closed:
                actions.append(f"{acct}:{sym}:LIFECYCLE_ENDED")
                continue
            if guard.side != side:
                guard.side_flip_detected = True
                actions.append(f"{acct}:{sym}:SIDE_FLIP")
                continue
            actions.extend(
                _ensure_guard_stop_coverage(
                    lane,
                    guard,
                    position_qty=abs_qty,
                    qty_available=_available_qty(pos, long=side == "LONG"),
                    current_price=runner._positive_decimal(getattr(pos, "current_price", None)),
                    open_orders=open_orders,
                    session=session,
                    now_utc=now_utc,
                )
            )
        for sym, guard in guards.items():
            if guard.lane is not lane or sym in held_symbols:
                continue
            if guard.lifecycle_closed:
                actions.append(f"{acct}:{sym}:LIFECYCLE_ENDED")
            elif guard._synthetic_parent or Decimal(
                str(getattr(guard.parent, "filled_qty", None) or "0")
            ) > Decimal("0"):
                actions.append(f"{acct}:{sym}:FLAT")
        # A standalone stop of this harness whose symbol is no longer held covers nothing: left
        # resting it would open a position when it triggers. Release it, but only once its
        # guard is gone: the rebuild that removes the guard reads the positions a second time,
        # so one wrong position list never costs a held position its stop.
        for order in open_orders:
            orphan_sym = str(getattr(order, "symbol", "") or "").strip().upper()
            if orphan_sym in listed_symbols or not _is_harness_stop(order):
                continue
            if _enum_text(getattr(order, "status", "")) not in _WORKING_ORDER_STATUSES:
                continue
            standing = guards.get(orphan_sym)
            if standing is not None and standing.lane is lane and not standing.lifecycle_closed:
                continue
            if not lane.rate_budget.try_consume(now_utc.timestamp(), is_exit=True):
                lane.counters["stop_attach_deferred_total"] = (
                    lane.counters.get("stop_attach_deferred_total", 0) + 1
                )
                actions.append(f"{acct}:{orphan_sym}:DEFERRED_RATE_BUDGET")
                continue
            try:
                lane.broker_cancel(order.id)
            except APIError as exc:
                if exc.status_code not in (404, 422):
                    LOG.warning(
                        "Orphan stop release refused for %s on %s (HTTP %s): %s",
                        orphan_sym,
                        acct,
                        exc.status_code,
                        exc,
                    )
                    actions.append(f"{acct}:{orphan_sym}:FAULT_HTTP_{exc.status_code}")
                    continue
            lane.counters["stop_orphan_releases"] = lane.counters.get("stop_orphan_releases", 0) + 1
            actions.append(f"{acct}:{orphan_sym}:STOP_ORPHAN_RELEASED")
    return actions


type _BrokerPairs = dict[str, tuple[list[Any], list[Any]]]


def _broker_mutation_attempts(farm: PaperFarmCoordinator) -> int:
    # The supervisor holds its lock across the reads, intervening decisions and coverage.
    return sum(lane.broker_mutation_attempts for lane in farm.lanes.values())


def _read_lane_broker_snapshot_pair(
    acct: str, lane: AlpacaPaperLane, now_s: float
) -> tuple[tuple[list[Any], list[Any]] | None, str | None]:
    """Read one lane's ``(positions, open_orders)`` using two budgeted read slots (R14)."""
    if not (_consume_read_slot(lane, now_s) and _consume_read_slot(lane, now_s)):
        return None, f"{acct}:*:READ_DEFERRED"
    try:
        positions = list(lane.trading_client.get_all_positions() or ())
    except (APIError, OSError) as exc:
        LOG.warning("Broker snapshot: positions of %s unreadable: %s", acct, exc)
        return None, f"{acct}:*:READ_FAULT"
    open_orders = _read_open_orders(lane.trading_client)
    if open_orders is None:
        LOG.warning("Broker snapshot: open orders of %s unreadable", acct)
        return None, f"{acct}:*:READ_FAULT"
    return (positions, open_orders), None


def _read_broker_snapshots(
    farm: PaperFarmCoordinator, now_s: float, same_tick: _BrokerPairs | None = None
) -> tuple[dict[str, tuple[list[Any], list[Any]]], list[str]]:
    """Use the Reg-T pair where available, otherwise take two budgeted reads per lane (R14).

    A lane whose read budget is spent (``READ_DEFERRED``) or whose broker cannot be read
    (``READ_FAULT``) is left out and named in the returned tags. Only a broker or transport
    error is absorbed; anything else propagates to the caller's fault counter.
    """
    snapshots: dict[str, tuple[list[Any], list[Any]]] = {}
    faults: list[str] = []
    for acct, lane in farm.lanes.items():
        lane.assert_integrity()
        if same_tick is not None and acct in same_tick:
            snapshots[acct] = same_tick[acct]
            continue
        pair, fault = _read_lane_broker_snapshot_pair(acct, lane, now_s)
        if fault is not None or pair is None:
            if fault is not None:
                faults.append(fault)
            continue
        snapshots[acct] = pair
    return snapshots, faults


def _read_startup_coverage_snapshots(
    farm: PaperFarmCoordinator,
    now_s: float,
    *,
    raw_snapshots: _BrokerPairs | None = None,
    lane_mutation_attempts: Mapping[str, int] | None = None,
) -> dict[str, tuple[list[Any], list[Any]]]:
    """Build startup RTH coverage snapshots off the cadence ``_read_broker_snapshots`` path.

    Reuses the startup ``refresh_accounts`` pair for any lane whose broker state was not mutated
    during startup recovery; otherwise takes two budgeted reads outside the exit reserve (R14).
    """
    snapshots: dict[str, tuple[list[Any], list[Any]]] = {}
    for acct, lane in farm.lanes.items():
        lane.assert_integrity()
        if (
            raw_snapshots is not None
            and acct in raw_snapshots
            and lane_mutation_attempts is not None
            and lane.broker_mutation_attempts == lane_mutation_attempts.get(acct)
        ):
            pos, raw_orders = raw_snapshots[acct]
            snapshots[acct] = (pos, _flatten_open_orders(raw_orders))
            continue
        pair, _fault = _read_lane_broker_snapshot_pair(acct, lane, now_s)
        if pair is not None:
            snapshots[acct] = pair
    return snapshots


def _position_identity(pos: Any) -> tuple[str, risk.Side, Decimal] | None:
    """``(symbol, side, absolute quantity)`` of a broker position; ``None`` when it holds none."""
    sym = str(getattr(pos, "symbol", "") or "").strip().upper()
    try:
        raw_qty = Decimal(str(getattr(pos, "qty", "0") or "0"))
    except (InvalidOperation, ValueError):
        return None
    if not sym or not raw_qty.is_finite() or raw_qty == 0:
        return None
    raw_side = _enum_text(getattr(pos, "side", ""))
    side: risk.Side = "SHORT" if (raw_qty < 0 or raw_side in ("short", "sell")) else "LONG"
    return sym, side, abs(raw_qty)


def _synthetic_coverage_gap(
    guard: Guard | None, session: str, now_utc: datetime, now_mono: float
) -> str:
    """Explain which current-session evidence is missing for a supervised whole-share exit."""
    if session == "CLOSED":
        return "MARKET_CLOSED"
    if guard is None:
        return "NO_GUARD"
    if guard.protection_fault_code:
        return guard.protection_fault_code
    stamp = guard.last_trade_ts
    if stamp is None or not guard.last_price_mono:
        return "NO_CONFIRMED_PRICE"
    same_session = (
        engine.classify_us_equity_session_et(int(stamp.timestamp() * 1_000_000_000)) == session
    )
    max_exchange_age = (
        GUARD_DATA_STALE_SECS
        if guard.last_price_source in ("REST", "REST_QUOTE") and same_session
        else SYNTHETIC_PRICE_AGE_MAX_SECS
    )
    age = (now_utc - stamp).total_seconds()
    if not 0 <= age <= max_exchange_age or (
        guard.price_age_secs(now_mono) > SYNTHETIC_PRICE_AGE_MAX_SECS
    ):
        return "DATA_STALE"
    if not same_session:
        return "PRICE_OUTSIDE_SESSION"
    if guard.heartbeat_age_secs(now_mono) > SYNTHETIC_HEARTBEAT_MAX_SECS:
        return "HEARTBEAT_STALE"
    if session == "OVERNIGHT":
        if not _consume_read_slot(guard.lane, time.time()):
            return "OVERNIGHT_ELIGIBILITY_UNVERIFIED"
        try:
            asset = guard.lane.trading_client.get_asset(guard.symbol)
        except (APIError, OSError):
            return "OVERNIGHT_ELIGIBILITY_UNVERIFIED"
        attrs = getattr(asset, "attributes", None) or ()
        if (
            not getattr(asset, "tradable", False)
            or "overnight_tradable" not in attrs
            or "overnight_halted" in attrs
        ):
            return "ASSET_NOT_OVERNIGHT_TRADABLE"
    return ""


def _coverage_rows(
    farm: PaperFarmCoordinator,
    guards: Mapping[str, Guard],
    positions: Mapping[str, Mapping[str, Any]],
    open_orders: Mapping[str, list[Any] | None],
    *,
    session: str,
    now_utc: datetime,
    ineligible: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Per-position share protection from broker truth, and the positions that hold entries.

    Native cover in RTH is the unfilled quantity of resting exit-side GTC stops (stop, stop-limit
    or trailing), capped at the whole-share position. Outside RTH those stops are dormant.
    The remainder is synthetically supervised when a guard of the same lane and side has a
    confirmed price no older than ``SYNTHETIC_PRICE_AGE_MAX_SECS`` and was looked at within
    ``SYNTHETIC_HEARTBEAT_MAX_SECS``, in a session in which an exit can execute; the rest is
    unprotected. Guards only classify that remainder: no share count comes from a guard.

    The second value lists ``"<account>:<symbol>"`` of every position that fails the entry
    protection check (R13): no guard, or neither full native cover nor an exit in flight.
    Positions adoption found ineligible (``ineligible``) are reported but hold no entries.
    """
    now_mono = time.monotonic()
    rows: list[dict[str, Any]] = []
    gaps: list[str] = []
    skipped = ineligible or {}
    for acct, lane in farm.lanes.items():
        lane_orders = open_orders.get(acct)
        for pos in (positions.get(acct) or {}).values():
            ident = _position_identity(pos)
            if ident is None:
                continue
            sym, side, abs_qty = ident
            whole = int(abs_qty.to_integral_value(rounding=ROUND_FLOOR))
            exit_side = "sell" if side == "LONG" else "buy"
            guard = guards.get(sym)
            if guard is not None and (
                guard.lane is not lane or guard.lifecycle_closed or guard.side != side
            ):
                guard = None
            broker_px = runner._positive_decimal(getattr(pos, "current_price", None))
            cov_market_obs: list[tuple[str, Any]] = []
            if guard is not None and guard.last_price is not None:
                cov_market_obs.append(("guard_last_price", guard.last_price))
            if broker_px is not None:
                cov_market_obs.append(("broker_position_current_price", broker_px))
            if guard is not None and lane_orders is not None:
                guard._observe_open_orders_provenance(lane_orders, exit_side=exit_side)
                if session == "RTH":
                    for _, obs_px in cov_market_obs:
                        guard._note_observed_stop_elections(lane_orders, obs_px, session)
            elected_ids = guard.elected_stop_order_ids if guard is not None else frozenset()
            corroborated_stops = guard.corroborated_working_stops if guard is not None else None
            terminal_ids = guard.terminal_stop_order_ids if guard is not None else frozenset()
            superseded_ids = guard.superseded_stop_order_ids if guard is not None else frozenset()
            working = _exit_side_orders(lane_orders or (), sym, exit_side)
            resting = Decimal("0")
            limit_blocked_stop_qty = Decimal("0")
            non_marketable_stop_limit_qty = Decimal("0")
            unknown_stop_qty = Decimal("0")
            exit_qty = Decimal("0")
            market_exit_qty = Decimal("0")
            regt_trim_exit_qty = Decimal("0")
            regt_trim_market_exit_qty = Decimal("0")
            corrective_rth_exit_qty = Decimal("0")
            stop_ids: list[str] = []
            stop_classifications: list[dict[str, Any]] = []
            gtc_stop_classes = _classify_open_stop_orders(
                lane_orders or (),
                sym,
                exit_side,
                session=session,
                market_prices=cov_market_obs,
                require_gtc=True,
                elected_order_ids=elected_ids,
                corroborated_stops=corroborated_stops,
                terminal_order_ids=terminal_ids,
                superseded_order_ids=superseded_ids,
                include_gtc_only=True,
            )
            for cls in gtc_stop_classes:
                stop_classifications.append(cls.to_record())
                if cls.counts_as_executable_cover or (
                    session != "RTH"
                    and cls.state == "ACCEPTED_PRE_ELECTION"
                    and cls.evidence.get("dormant_offhours") is True
                ):
                    resting += cls.remaining_qty
                    stop_ids.append(cls.order_id)
                elif cls.state == "ELECTED_LIMIT_BLOCKED":
                    limit_blocked_stop_qty += cls.remaining_qty
                elif cls.state == "ACCEPTED_PRE_ELECTION" and session == "RTH":
                    non_marketable_stop_limit_qty += cls.remaining_qty
                elif cls.state == "UNKNOWN":
                    unknown_stop_qty += cls.remaining_qty
            for order in working:
                order_status = _enum_text(getattr(order, "status", ""))
                if order_status not in {"new", "accepted", "partially_filled"}:
                    # Exit reservations stay separate from unconfirmed pending_new/pending_replace.
                    continue
                order_cid = str(getattr(order, "client_order_id", "") or "")
                if not order_cid.startswith(_HARNESS_EXIT_PREFIX):
                    continue
                remaining = _order_remaining_qty(order) or Decimal("0")
                kind = _order_type_text(order)
                tif = _enum_text(getattr(order, "time_in_force", None))
                if (session == "RTH" and kind in {"market", "limit"}) or (
                    session in {"PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"}
                    and kind == "limit"
                    and getattr(order, "extended_hours", False) is True
                    and tif in {"day", "gtc"}
                ):
                    exit_qty += remaining
                    is_regt_trim = order_cid.startswith(_REGT_TRIM_EXIT_PREFIX)
                    if is_regt_trim:
                        regt_trim_exit_qty += remaining
                    elif session == "RTH":
                        corrective_rth_exit_qty += remaining
                    if session == "RTH" and kind == "market":
                        market_exit_qty += remaining
                        if is_regt_trim:
                            regt_trim_market_exit_qty += remaining
            resting_shares = min(whole, int(resting))
            native_shares = resting_shares if session == "RTH" else 0
            price_age = guard.price_age_secs(now_mono) if guard is not None else None
            heartbeat_age = guard.heartbeat_age_secs(now_mono) if guard is not None else None
            remainder = whole - native_shares
            reason = ""
            stop_limit_non_exec = session == "RTH" and (
                limit_blocked_stop_qty > Decimal("0")
                or non_marketable_stop_limit_qty > Decimal("0")
                or unknown_stop_qty > Decimal("0")
            )
            unverified_corrective_rth_exit = bool(
                session == "RTH"
                and corrective_rth_exit_qty > Decimal("0")
                and resting_shares < whole
            )
            residual_market_unverified = bool(
                stop_limit_non_exec
                or unverified_corrective_rth_exit
                or (
                    guard is not None
                    and (
                        guard.deferred_residual_exit
                        or guard.protection_fault_code == "DEFERRED_STOP_FILLED_UNCOVERED"
                        or guard.crossed_stop_cover_shortfall
                    )
                )
            )
            market_covered = (
                0
                if (
                    guard is None or residual_market_unverified or bool(guard.protection_fault_code)
                )
                else (min(remainder, int(regt_trim_market_exit_qty)) if session == "RTH" else 0)
            )
            unbacked_remainder = remainder - market_covered
            if unbacked_remainder:
                reason = (
                    _synthetic_coverage_gap(guard, session, now_utc, now_mono)
                    if lane_orders is not None
                    else "ORDERS_UNREADABLE"
                )
                if not reason and session == "RTH":
                    if limit_blocked_stop_qty > Decimal("0"):
                        reason = "STOP_LIMIT_ELECTED_LIMIT_BLOCKED"
                    elif non_marketable_stop_limit_qty > Decimal("0"):
                        reason = "STOP_LIMIT_NOT_MARKETABLE_AT_STOP"
                    elif unknown_stop_qty > Decimal("0"):
                        reason = "STOP_LIMIT_COVER_UNKNOWN"
                    elif unverified_corrective_rth_exit or (
                        guard is not None and guard.deferred_residual_exit
                    ):
                        reason = "DEFERRED_STOP_FILLED_UNCOVERED"
                    elif guard is not None and guard.crossed_stop_cover_shortfall:
                        reason = "CROSSED_STOP_COVER_SHORTFALL"
            synthetic_shares = remainder if not reason else market_covered
            unprotected_shares = remainder - synthetic_shares
            if whole < 1:
                owner_held_transition: str | None = "FRACTIONAL_SHARES_NO_GTC_STOP"
            elif native_shares >= whole:
                owner_held_transition = None
            elif session == "CLOSED":
                owner_held_transition = "CLOSED_SESSION_EXECUTION_IMPOSSIBLE"
            elif session != "RTH":
                owner_held_transition = "OFFHOURS_SESSION_NATIVE_STOPS_DORMANT"
            elif lane_orders is None:
                owner_held_transition = "ORDERS_UNREADABLE"
            elif limit_blocked_stop_qty > Decimal("0"):
                owner_held_transition = "STOP_LIMIT_ELECTED_LIMIT_BLOCKED_RESERVING_SHARES"
            elif non_marketable_stop_limit_qty > Decimal("0"):
                owner_held_transition = "STOP_LIMIT_NOT_MARKETABLE_AT_STOP_RESERVING_SHARES"
            elif unknown_stop_qty > Decimal("0"):
                owner_held_transition = "STOP_LIMIT_PROTECTION_UNKNOWN_MARKET_EVIDENCE"
            elif residual_market_unverified or (
                guard is not None and guard.crossed_stop_cover_shortfall
            ):
                owner_held_transition = (
                    "EXTERNAL_STOP_WITHDRAWAL_AT_CROSSED_PRICE_UNTIL_FILL_OR_REBOUND"
                )
            else:
                owner_held_transition = "WORKING_STOP_COVER_SHORTFALL_UNTIL_RESTORATION"
            if whole < 1:
                mode = "UNPROTECTED:FRACTIONAL_ONLY"
            elif native_shares >= whole:
                mode = "NATIVE_BROKER_STOP"
            elif native_shares > 0:
                mode = "NATIVE_PARTIAL"
            elif not reason:
                mode = "SYNTHETIC_TICK_SUPERVISED"
            else:
                mode = f"UNPROTECTED:{reason}"
            rows.append(
                {
                    "account": acct,
                    "symbol": sym,
                    "side": side,
                    "position_qty": str(abs_qty),
                    "whole_shares": whole,
                    "resting_stop_shares": resting_shares,
                    "natively_protected_shares": native_shares,
                    "executable_stop_cover_shares": native_shares,
                    "limit_blocked_stop_shares": min(
                        whole, int(limit_blocked_stop_qty + non_marketable_stop_limit_qty)
                    ),
                    "unknown_stop_shares": min(whole, int(unknown_stop_qty)),
                    "synthetically_supervised_shares": synthetic_shares,
                    "unprotected_shares_count": unprotected_shares,
                    "fractional_unprotected_qty": str(abs_qty - whole),
                    "mode": mode,
                    "unprotected_reason": reason if unprotected_shares else None,
                    "owner_criterion_held_transition": owner_held_transition,
                    "stop_protection_classifications": stop_classifications,
                    "exit_in_flight": exit_qty > 0,
                    "exit_in_flight_shares": min(whole, int(exit_qty)),
                    "orders_readable": lane_orders is not None,
                    "native_stop_order_ids": sorted(stop_ids),
                    "guard_client_order_id": guard.client_id if guard is not None else None,
                    "guard_price_age_secs": None if price_age is None else int(price_age),
                    "guard_heartbeat_age_secs": (
                        None if heartbeat_age is None else int(heartbeat_age)
                    ),
                    "protection_fault_code": (
                        guard.protection_fault_code if guard is not None else None
                    ),
                    "protection_fault_count": (
                        int(guard.protection_fault_count) if guard is not None else 0
                    ),
                }
            )
            key = f"{acct}:{sym}"
            offhours_crossed_price_supervised = (
                session in {"PRE_MARKET", "AFTER_HOURS", "OVERNIGHT"}
                and guard is not None
                and not guard.protection_fault_code
                and unprotected_shares == 0
                and (
                    guard.native_stop_waiting_for_price
                    or (
                        guard.native_stop_crossed_price_backoff
                        and now_mono <= guard.next_stop_attach_mono + CROSSED_STOP_RETRY_GRACE_SECS
                    )
                )
            )
            creditable_exit_qty = (
                Decimal("0")
                if residual_market_unverified
                else (regt_trim_exit_qty if session == "RTH" else exit_qty)
            )
            if (
                whole >= 1
                and key not in skipped
                and (
                    guard is None
                    or (
                        resting_shares + creditable_exit_qty < whole
                        and not offhours_crossed_price_supervised
                    )
                    or (session != "CLOSED" and unprotected_shares > 0)
                )
            ):
                gaps.append(key)
    rows.sort(key=lambda row: (row["account"], row["symbol"]))
    return rows, sorted(gaps)


def _ledger_broker_delta(
    lane: AlpacaPaperLane, lane_positions: Mapping[str, Any]
) -> dict[str, Any]:
    """Open ledger lifecycles against broker positions of one lane, by symbol and side."""
    broker_side: dict[str, str] = {}
    for pos in lane_positions.values():
        ident = _position_identity(pos)
        if ident is not None:
            broker_side[ident[0]] = ident[1]
    ledger_side: dict[str, str] = {}
    readable = True
    if lane.duckdb_path.is_file():
        try:
            with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
                if ("paper_entry_decisions",) in db.execute("SHOW TABLES").fetchall():
                    for raw_sym, raw_side in db.execute(
                        "SELECT symbol, side FROM paper_entry_decisions WHERE closed_at IS NULL"
                    ).fetchall():
                        ledger_side[str(raw_sym or "").strip().upper()] = str(raw_side or "")
        except duckdb.Error as exc:
            LOG.warning("Coverage audit: ledger of %s unreadable: %s", lane.account, exc)
            readable = False
    return {
        "ledger_readable": readable,
        "ledger_open_not_at_broker": sorted(set(ledger_side) - set(broker_side)),
        "broker_position_not_in_ledger": sorted(set(broker_side) - set(ledger_side)),
        "side_mismatch": sorted(
            sym
            for sym in set(ledger_side) & set(broker_side)
            if ledger_side[sym] != broker_side[sym]
        ),
    }


def build_lossless_coverage_record(
    farm: PaperFarmCoordinator,
    guards: Mapping[str, Guard],
    positions: Mapping[str, Mapping[str, Any]],
    *,
    session: str,
    now_utc: datetime,
    last_feed_trade: Mapping[Any, datetime],
    open_orders: Mapping[str, list[Any] | None] | None = None,
    ineligible: Mapping[str, Any] | None = None,
    coverage_rows: tuple[list[dict[str, Any]], list[str]] | None = None,
) -> dict[str, Any]:
    """Lossless coverage record (R12), schema ``tier0.lossless-coverage.v1``.

    An audit that does not trust the supervisor's guards: every share count comes from two
    broker reads per lane, the positions (``positions``, as read by the caller) and the open
    orders with their legs (read here unless the caller hands in ``open_orders`` from the same
    read cycle). Per symbol and in total it states ``natively_protected_shares``,
    ``synthetically_supervised_shares`` and ``unprotected_shares_count``; a fractional
    remainder is reported apart, because it cannot carry a stop. All values are ``int`` or
    text: no float is written.
    """
    # A caller that hands in open orders has done this cycle's reads: an account it could not
    # read stays unread here (its orders count as unreadable), no request is added.
    orders_by_acct: dict[str, list[Any] | None] = {
        acct: (
            open_orders.get(acct)
            if open_orders is not None
            else _read_open_orders(lane.trading_client)
        )
        for acct, lane in farm.lanes.items()
    }
    rows, gaps = coverage_rows or _coverage_rows(
        farm,
        guards,
        positions,
        orders_by_acct,
        session=session,
        now_utc=now_utc,
        ineligible=ineligible,
    )
    fractional = sum((Decimal(row["fractional_unprotected_qty"]) for row in rows), Decimal("0"))
    unprotected = sum(row["unprotected_shares_count"] for row in rows)
    now_s = now_utc.timestamp()
    rate_budget: dict[str, dict[str, int]] = {}
    for acct, lane in sorted(farm.lanes.items()):
        budget = lane.rate_budget
        used = sum(1 for ts in tuple(getattr(budget, "_timestamps", ())) if ts > now_s - 60.0)
        rate_budget[acct] = {
            "used_rpm_60s": used,
            "max_rpm": int(budget.max_rpm),
            "entry_modify_rpm_budget": int(budget.max_rpm - budget.exit_reserve_rpm),
            "exit_reserve_rpm": int(budget.exit_reserve_rpm),
        }
    inputs = {
        "session": session,
        "positions": sorted(
            (row["account"], row["symbol"], row["side"], row["position_qty"]) for row in rows
        ),
        "orders": sorted(
            (
                acct,
                str(getattr(order, "id", "") or ""),
                str(getattr(order, "symbol", "") or ""),
                _enum_text(getattr(order, "side", "")),
                _order_type_text(order),
                _enum_text(getattr(order, "time_in_force", None)),
                _enum_text(getattr(order, "status", "")),
                str(getattr(order, "qty", "") or ""),
                str(getattr(order, "filled_qty", "") or ""),
            )
            for acct, lane_orders in orders_by_acct.items()
            for order in lane_orders or ()
        ),
        "orders_unreadable": sorted(a for a, o in orders_by_acct.items() if o is None),
        "guards": sorted(
            (guard.lane.account, sym, guard.side, guard.client_id) for sym, guard in guards.items()
        ),
    }
    return {
        "schema_version": LOSSLESS_COVERAGE_SCHEMA,
        "generator": LOSSLESS_COVERAGE_GENERATOR,
        "generated_at_utc": now_utc.isoformat(),
        "environment": farm.environment,
        "paper_only": farm.environment == "PAPER",
        "live_execution_enabled": farm.autonomous_opt_in is True,
        "session": session,
        "inputs_hash": hashlib.sha256(
            json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "all_shares_protected": (
            unprotected == 0
            and fractional == 0
            and not inputs["orders_unreadable"]
            and set(positions) >= set(farm.required_accounts)
        ),
        "position_shares_total": sum(row["whole_shares"] for row in rows),
        "natively_protected_shares": sum(row["natively_protected_shares"] for row in rows),
        "synthetically_supervised_shares": sum(
            row["synthetically_supervised_shares"] for row in rows
        ),
        "unprotected_shares_count": unprotected,
        "fractional_unprotected_qty": str(fractional),
        "fractional_protection_policy": {
            "mode": "EXPLICIT_FRACTIONAL_GUARD_RTH_DAY_CLOSE",
            "has_unprotected_fractional": fractional > Decimal("0"),
            "policy_note": (
                "Alpaca GTC stops cover whole shares only; fractional quantities require RTH DAY "
                "market/limit close on fractionable US equities and keep "
                "all_shares_protected=False until flat."
            ),
            "fractional_positions_summary": [
                {
                    "account": row["account"],
                    "symbol": row["symbol"],
                    "side": row["side"],
                    "whole_shares": row["whole_shares"],
                    "fractional_qty": row["fractional_unprotected_qty"],
                    "rth_day_close_eligible": session == "RTH",
                }
                for row in rows
                if Decimal(row["fractional_unprotected_qty"]) > Decimal("0")
            ],
        },
        "share_protection_table": rows,
        "offhours_exit_note": _OFFHOURS_EXIT_NOTE,
        "entry_hold_positions": gaps,
        "orders_unreadable_accounts": inputs["orders_unreadable"],
        "ledger_broker_delta": {
            acct: _ledger_broker_delta(lane, positions.get(acct) or {})
            for acct, lane in sorted(farm.lanes.items())
        },
        "rate_budget": rate_budget,
        "last_feed_trade_utc": {
            str(getattr(feed, "value", feed)): stamp.isoformat()
            for feed, stamp in last_feed_trade.items()
        },
    }


def close_fractional_remainder_rth(
    lane: AlpacaPaperLane,
    symbol: str,
    *,
    side: risk.Side,
    qty: Decimal,
    session: str,
    client_order_id: str | None = None,
) -> dict[str, Any]:
    """Explicit fractional-share protective guard: close a ``0 < qty < 1`` remainder in RTH.

    Alpaca prohibits GTC stops on fractional quantities and requires ``time_in_force=DAY`` on
    simple orders for fractionable US equities. All submissions ride ``lane.broker_submit`` with
    ``intent="PROTECTIVE"`` and fail closed outside RTH or when the asset is not fractionable.
    """
    lane.assert_integrity()
    sym = symbol.strip().upper()
    qty_d = Decimal(str(qty))
    if not qty_d.is_finite() or not (Decimal("0") < qty_d < Decimal("1")):
        raise ValueError(f"Expected fractional qty in (0, 1), got {qty!r}")
    if session != "RTH":
        return {
            "ok": False,
            "submitted": False,
            "reason": "FRACTIONAL_REQUIRES_RTH_DAY",
            "symbol": sym,
            "qty": str(qty_d),
            "session": session,
        }
    broker = lane.trading_client
    asset = broker.get_asset(sym)
    if not getattr(asset, "tradable", False) or not getattr(asset, "fractionable", False):
        return {
            "ok": False,
            "submitted": False,
            "reason": "ASSET_NOT_FRACTIONABLE",
            "symbol": sym,
            "qty": str(qty_d),
            "session": session,
        }
    if not lane.rate_budget.try_consume(time.time(), is_exit=True):
        return {
            "ok": False,
            "submitted": False,
            "reason": "DEFERRED_RATE_BUDGET",
            "symbol": sym,
            "qty": str(qty_d),
            "session": session,
        }
    cid = client_order_id or f"{_HARNESS_EXIT_PREFIX}frac-{sym.lower()}-{int(time.time() * 1000)}"
    order_side = OrderSide.SELL if side == "LONG" else OrderSide.BUY
    req = MarketOrderRequest(
        symbol=sym,
        qty=float(qty_d),
        side=order_side,
        time_in_force=TimeInForce.DAY,
        client_order_id=cid,
    )
    order = lane.broker_submit(req, intent="PROTECTIVE")
    lane.counters["fractional_protective_exits"] = (
        lane.counters.get("fractional_protective_exits", 0) + 1
    )
    return {
        "ok": True,
        "submitted": True,
        "reason": "FRACTIONAL_PROTECTIVE_DAY_EXIT_SUBMITTED",
        "symbol": sym,
        "side": side,
        "qty": str(qty_d),
        "session": session,
        "broker_order_id": str(getattr(order, "id", "")),
        "client_order_id": cid,
        "status": _enum_text(getattr(order, "status", "")),
    }


_NY_TZ = ZoneInfo("America/New_York")
_REGT_TRIM_EXIT_PREFIX = f"{_HARNESS_EXIT_PREFIX}regt-trim-"


def _minute_of_day_et(now_utc: datetime) -> int:
    utc_dt = now_utc.replace(tzinfo=UTC) if now_utc.tzinfo is None else now_utc.astimezone(UTC)
    et_dt = utc_dt.astimezone(_NY_TZ)
    return et_dt.hour * 60 + et_dt.minute


def _extract_valid_capital_step(detail: Any, leg: str | None) -> dict[str, Any] | None:
    """Validate and extract the active CAPITAL_LADDER step from live merit detail."""
    if leg is None or not isinstance(detail, Mapping):
        return None
    state = detail.get("state")
    legs = state.get("legs") if isinstance(state, Mapping) else None
    leg_entry = legs.get(leg) if isinstance(legs, Mapping) else None
    step = leg_entry.get("capital_step") if isinstance(leg_entry, Mapping) else None
    if not isinstance(step, Mapping):
        return None
    idx = step.get("index")
    if (
        isinstance(idx, bool)
        or not isinstance(idx, int)
        or not (0 <= idx < len(live_merit.CAPITAL_LADDER))
    ):
        return None
    max_qty_val = step.get("max_qty")
    if max_qty_val is not None and (
        isinstance(max_qty_val, bool) or not isinstance(max_qty_val, int) or max_qty_val < 1
    ):
        return None
    frac_raw = step.get("risk_qty_fraction")
    frac_dec: Decimal | None = None
    if frac_raw is not None:
        if isinstance(frac_raw, bool):
            return None
        try:
            frac_dec = Decimal(str(frac_raw))
        except (InvalidOperation, ValueError):
            return None
        if not frac_dec.is_finite() or not (Decimal("0") < frac_dec <= Decimal("1")):
            return None
    if max_qty_val is None and frac_dec is None:
        return None
    return {
        "index": idx,
        "name": str(step.get("name") or ""),
        "max_qty": max_qty_val,
        "risk_qty_fraction": frac_dec,
    }


def _get_or_fetch_asset_margin_policy(
    broker: Any,
    sym: str,
    side: risk.Side,
    asset_cache: MutableMapping[Any, conviction.AssetMarginPolicy] | None = None,
) -> conviction.AssetMarginPolicy:
    cache_key = (sym, side)
    if asset_cache is not None:
        cached = asset_cache.get(cache_key)
        if cached is not None and cached.side == side:
            return cached
        legacy_cached = asset_cache.get(sym)
        if legacy_cached is not None and legacy_cached.side == side:
            return legacy_cached
    asset = broker.get_asset(sym)
    policy = conviction.extract_asset_margin_policy(asset, side=side, symbol=sym)
    if asset_cache is not None:
        asset_cache[cache_key] = policy
    return policy


def _sync_guard_pyramid_metadata(
    guard: Guard,
    *,
    macro_regime: int | None = None,
    stress_vix_level: Decimal | None = None,
    crash_detected: bool | None = None,
    row_meta: Mapping[str, Any] | None = None,
) -> None:
    if macro_regime is not None:
        guard.macro_regime = int(macro_regime)
    if crash_detected is not None:
        guard.crash_detected = bool(crash_detected)
    if stress_vix_level is not None and stress_vix_level.is_finite() and stress_vix_level >= 0:
        guard.stress_vix_level = stress_vix_level
    if guard.realized_vol_annual is None and guard.natr.is_finite() and guard.natr > Decimal("0"):
        guard.realized_vol_annual = min(
            Decimal("1.50"), max(Decimal("0.10"), guard.natr * Decimal("15.8745"))
        )
    if (
        guard.auto_leverage_decision is None
        and guard.strategy_assignment is not None
        and guard.strategy_assignment.opportunity_leverage is not None
    ):
        guard.auto_leverage_decision = guard.strategy_assignment.opportunity_leverage
    if isinstance(row_meta, Mapping):
        raw_opp_lev = row_meta.get("auto_leverage_decision") or row_meta.get("opportunity_leverage")
        if (
            isinstance(raw_opp_lev, conviction.MaxAutoLeverageDecision)
            and raw_opp_lev.symbol == guard.symbol
            and raw_opp_lev.side == guard.side
        ):
            guard.auto_leverage_decision = raw_opp_lev
        if guard.early_second_stage is None and row_meta.get("early_second_stage"):
            guard.early_second_stage = str(row_meta["early_second_stage"]).strip() or None
        if guard.mtf_sync_score is None and row_meta.get("mtf_sync_score") not in (None, ""):
            try:
                mtf_d = Decimal(str(row_meta["mtf_sync_score"]))
                if mtf_d.is_finite():
                    guard.mtf_sync_score = mtf_d
            except (InvalidOperation, ValueError):
                pass
    if guard.auto_leverage_decision is not None and guard.conviction_score is None:
        guard.conviction_score = (
            guard.auto_leverage_decision.confidence_score * Decimal("100")
        ).quantize(Decimal("0.01"))
    if not isinstance(row_meta, Mapping):
        return
    if "_macro_regime" in row_meta and row_meta["_macro_regime"] is not None:
        guard.macro_regime = int(row_meta["_macro_regime"])
    if "crash_detected" in row_meta and row_meta["crash_detected"] is not None:
        guard.crash_detected = bool(row_meta["crash_detected"])
    dec_meta = row_meta.get("_decisive_decision")
    dec_map: Mapping[str, Any] = dec_meta if isinstance(dec_meta, Mapping) else row_meta
    raw_conf_tier = dec_map.get("confidence_tier") or row_meta.get("confidence_tier")
    if raw_conf_tier:
        guard.confidence_tier = str(raw_conf_tier).strip().upper()
    raw_qual_tier = dec_map.get("symbol_quality_tier") or row_meta.get("symbol_quality_tier")
    if raw_qual_tier:
        guard.symbol_quality_tier = str(raw_qual_tier).strip().upper()
    if bool(dec_map.get("early_stage_opportunity") or row_meta.get("early_stage_opportunity")):
        guard.early_stage_opportunity = True
    mtf_sync_doc = row_meta.get("_mtf_sync_doc")
    if isinstance(mtf_sync_doc, Mapping) and mtf_sync_doc.get("mtf_sync_state"):
        guard.mtf_sync_state = str(mtf_sync_doc["mtf_sync_state"]).strip().upper()
    elif row_meta.get("mtf_sync_state"):
        guard.mtf_sync_state = str(row_meta["mtf_sync_state"]).strip().upper()
    raw_dec_score = dec_map.get("decisive_confidence_score") or row_meta.get(
        "decisive_confidence_score"
    )
    if raw_dec_score not in (None, "") and not isinstance(raw_dec_score, bool):
        try:
            d_sc = Decimal(str(raw_dec_score))
            if d_sc.is_finite() and d_sc >= Decimal("0"):
                guard.decisive_confidence_score = d_sc
                if guard.conviction_score is None:
                    guard.conviction_score = d_sc
        except (InvalidOperation, ValueError):
            pass
    raw_vix = row_meta.get("stress_vix_level")
    if raw_vix not in (None, "") and not isinstance(raw_vix, bool):
        try:
            vix_d = Decimal(str(raw_vix))
            if vix_d.is_finite() and vix_d >= Decimal("0"):
                guard.stress_vix_level = vix_d
        except (InvalidOperation, ValueError):
            pass
    sig = row_meta.get("conviction_signal")
    if sig is not None:
        raw_score = getattr(sig, "research_conviction_score", None)
        raw_rvol = getattr(sig, "realized_vol_annual", None)
        raw_tvol = getattr(sig, "target_vol_annual", None)
    else:
        raw_score = row_meta.get("research_conviction_score")
        raw_rvol = row_meta.get("realized_vol_annual")
        raw_tvol = row_meta.get("target_vol_annual")
    for attr_name, raw_val, positive_only in (
        ("conviction_score", raw_score, False),
        ("realized_vol_annual", raw_rvol, True),
        ("target_vol_annual", raw_tvol, True),
    ):
        if raw_val in (None, "") or isinstance(raw_val, bool):
            continue
        try:
            dec = Decimal(str(raw_val))
        except (InvalidOperation, ValueError):
            continue
        if dec.is_finite() and (dec > Decimal("0") if positive_only else dec >= Decimal("0")):
            setattr(guard, attr_name, dec)
    rev_conv = row_meta.get("reversal_convergence")
    rev_map: Mapping[str, Any] = rev_conv if isinstance(rev_conv, Mapping) else {}
    vol_bp = row_meta.get("volume_breakpoint")
    vb_map: Mapping[str, Any] = vol_bp if isinstance(vol_bp, Mapping) else {}
    pb_scarcity = row_meta.get("playback_scarcity")
    pb_map: Mapping[str, Any] = pb_scarcity if isinstance(pb_scarcity, Mapping) else {}
    reconcile_px = rev_map.get("reconcile_level_px", row_meta.get("reconcile_level_px"))
    if reconcile_px is not None:
        prev_ctx = (
            dict(guard.reconcile_context) if isinstance(guard.reconcile_context, Mapping) else {}
        )
        rev_stage = str(rev_map.get("reversal_stage") or "").strip().upper()
        failed_cont = row_meta.get("failed_continuation")
        if failed_cont is None:
            failed_cont = bool(
                rev_map.get("auto_reverse_ready") is True
                or rev_stage == "AT_DECISIVE_REVERSAL"
                or row_meta.get("peak_confirmed") is True
            )
        prev_ctx.update(
            {
                "reconcile_level_px": reconcile_px,
                "vwap_price": row_meta.get("vwap_price", prev_ctx.get("vwap_price")),
                "vwap_extension_natr": rev_map.get(
                    "vwap_dist_natr",
                    row_meta.get("vwap_extension_natr", prev_ctx.get("vwap_extension_natr")),
                ),
                "climax_bar_vol_ratio": vb_map.get(
                    "bar_vol_ratio",
                    row_meta.get("climax_bar_vol_ratio", prev_ctx.get("climax_bar_vol_ratio", "0")),
                ),
                "tod_rvol": vb_map.get(
                    "tod_rvol", row_meta.get("tod_rvol", prev_ctx.get("tod_rvol", "0"))
                ),
                "climax_vol_zscore": vb_map.get(
                    "vol_zscore",
                    row_meta.get("climax_vol_zscore", prev_ctx.get("climax_vol_zscore", "0")),
                ),
                "rejection_wick_ratio": rev_map.get(
                    "wick_rejection_ratio",
                    row_meta.get("rejection_wick_ratio", prev_ctx.get("rejection_wick_ratio", "0")),
                ),
                "failed_continuation": bool(failed_cont),
                "at_session_extreme": bool(
                    row_meta["at_session_extreme"]
                    if "at_session_extreme" in row_meta
                    and row_meta["at_session_extreme"] is not None
                    else (
                        rev_stage == "AT_DECISIVE_REVERSAL"
                        or prev_ctx.get("at_session_extreme", False)
                    )
                ),
                "n_reconcile_events": pb_map.get(
                    "reconcile_events_n",
                    row_meta.get("n_reconcile_events", prev_ctx.get("n_reconcile_events", 0)),
                ),
                "reconcile_reversal_hit_rate": pb_map.get(
                    "shrunk_reconcile_hit_rate",
                    row_meta.get(
                        "reconcile_reversal_hit_rate",
                        prev_ctx.get("reconcile_reversal_hit_rate", "0.45"),
                    ),
                ),
                "etb_available": bool(
                    row_meta.get("etb_available", prev_ctx.get("etb_available", False))
                ),
            }
        )
        guard.reconcile_context = prev_ctx
    row_cf = getattr(sig, "catalyst_factor", None) if sig is not None else None
    if row_cf is None:
        row_cf = row_meta.get("catalyst_factor")
    if row_cf is not None:
        if isinstance(row_cf, Mapping):
            row_cf = PrePlannedCatalystFactorV1.model_validate(row_cf)
        if not isinstance(row_cf, PrePlannedCatalystFactorV1):
            raise TypeError(
                "Expected PrePlannedCatalystFactorV1 for catalyst_factor, "
                f"got {type(row_cf).__name__}"
            )
        allowed_symbols = {guard.symbol.strip().upper(), "*"}
        if guard.strategy_assignment is not None and guard.strategy_assignment.source_symbol:
            allowed_symbols.add(guard.strategy_assignment.source_symbol.strip().upper())
        if row_cf.symbol not in allowed_symbols:
            raise ValueError(
                f"Catalyst factor symbol {row_cf.symbol!r} does not match guard symbol "
                f"{guard.symbol!r}"
            )
        if not row_cf.prewall_enforced:
            raise ValueError(f"Catalyst factor for {guard.symbol!r} requires prewall_enforced=True")
        assert_catalyst_pit_safe(
            known_at_ns=row_cf.known_at_ns,
            as_of_ns=row_cf.as_of_ns,
            prewall_enforced=row_cf.prewall_enforced,
            context=f"_sync_guard_pyramid_metadata:{guard.symbol}",
        )
        guard.catalyst_factor = row_cf
        guard.catalyst_trailing_mult = row_cf.trailing_tightness_mult
        if row_cf.active_event_ids and not guard.catalyst_event_ids:
            guard.catalyst_event_ids = row_cf.active_event_ids


def _macro_stress_vix(macro_doc: Mapping[str, Any] | None) -> Decimal | None:
    if not isinstance(macro_doc, Mapping):
        return None
    raw_vix = macro_doc.get("stress_vix_level")
    if raw_vix not in (None, "") and not isinstance(raw_vix, bool):
        try:
            vix_d = Decimal(str(raw_vix))
            if vix_d.is_finite() and vix_d >= Decimal("0"):
                return vix_d
        except (InvalidOperation, ValueError):
            pass
    raw_vixy = macro_doc.get("vix_proxy_daily_pct")
    if raw_vixy not in (None, "") and not isinstance(raw_vixy, bool):
        try:
            vixy_d = Decimal(str(raw_vixy))
            if vixy_d.is_finite():
                if vixy_d >= Decimal("15"):
                    return Decimal("30")
                if vixy_d >= Decimal("7.5"):
                    return Decimal("25")
        except (InvalidOperation, ValueError):
            pass
    if macro_doc.get("vix_available") is not True:
        return Decimal("25")
    return None


def _clear_regt_trim_target(guard: Guard) -> None:
    guard.regt_trim_target_qty = None
    guard.regt_trim_reserved_exit_ts = None


def _has_active_regt_reserved_exit(guard: Guard, now_s: float) -> bool:
    reserved_ts = guard.regt_trim_reserved_exit_ts
    return reserved_ts is not None and (now_s - reserved_ts) < 60.0


def _reserve_regt_followup_exit(lane: AlpacaPaperLane, guard: Guard, now_s: float) -> None:
    if _has_active_regt_reserved_exit(guard, now_s):
        return
    with lane._budget_lock:
        if lane.rate_budget.try_consume(now_s, is_exit=True):
            guard.regt_trim_reserved_exit_ts = now_s
        else:
            guard.regt_trim_reserved_exit_ts = None


def _consume_regt_stop_budget(
    lane: AlpacaPaperLane, guard: Guard, now_utc: datetime, *, needed_slots: int
) -> str | None:
    if time.monotonic() < guard.next_stop_attach_mono:
        return "BACKOFF"
    now_s = now_utc.timestamp()
    reserved_followup = 1 if _has_active_regt_reserved_exit(guard, now_s) else 0
    effective_slots = max(1, needed_slots - reserved_followup)
    with lane._budget_lock:
        has_budget = _rate_budget_has_capacity(
            lane.rate_budget, now_s, is_exit=True, slots=effective_slots
        )
        if has_budget:
            has_budget = lane.rate_budget.try_consume(now_s, is_exit=True)
    if not has_budget:
        lane.counters["stop_attach_deferred_total"] = (
            lane.counters.get("stop_attach_deferred_total", 0) + 1
        )
        return "REGT_TRIM_DEFERRED_RATE_BUDGET"
    return None


def _consume_regt_additional_exit_slot(lane: AlpacaPaperLane, now_s: float) -> bool:
    with lane._budget_lock:
        return lane.rate_budget.try_consume(now_s, is_exit=True)


def _replace_fixed_stop_for_regt(
    lane: AlpacaPaperLane,
    guard: Guard,
    target_stop: Any,
    *,
    desired_stop_qty: int,
    side: risk.Side,
    sym: str,
    exit_side: str,
    assign_harness_id: bool,
) -> tuple[str | None, bool]:
    """Cancel or replace one fixed stop for EOD Reg-T trim.

    Returns ``(action_tag, pending_replace)`` where ``action_tag is None`` on sync/settled
    completion and ``pending_replace=True`` when the replacement awaits broker settlement.
    """
    better = max if side == "LONG" else min
    raw_stop_px = getattr(target_stop, "stop_price", None)
    stop_px = Decimal(str(raw_stop_px)) if raw_stop_px not in (None, "", "0", 0) else guard.stop
    replace_price = better(guard.stop, stop_px)
    filled = Decimal(str(getattr(target_stop, "filled_qty", None) or "0"))
    if desired_stop_qty == 0 and filled == 0:
        try:
            lane.broker_cancel(target_stop.id)
        except APIError as exc:
            _clear_regt_trim_target(guard)
            if exc.status_code == 422:
                return "REGT_TRIM_REPLACE_DEFERRED_422", False
            return (
                _note_stop_fault(
                    lane,
                    guard,
                    exc,
                    fault_counter="stop_attach_faults",
                    action="regt_trim_release",
                ),
                False,
            )
        guard.last_stop_replace_mono = time.monotonic()
        lane.counters["stop_releases"] = lane.counters.get("stop_releases", 0) + 1
        if guard._synthetic_parent and str(getattr(guard.child, "id", "")) == str(target_stop.id):
            guard.child = None
        return None, False

    replace_kwargs: dict[str, Any] = {
        "qty": int(Decimal(desired_stop_qty) + filled),
        "stop_price": float(replace_price),
    }
    if assign_harness_id:
        replace_kwargs["client_order_id"] = guard._next_stop_client_id()
    try:
        replaced = lane.broker_replace(target_stop.id, ReplaceOrderRequest(**replace_kwargs))
    except APIError as exc:
        _clear_regt_trim_target(guard)
        if exc.status_code == 422:
            return "REGT_TRIM_REPLACE_DEFERRED_422", False
        return (
            _note_stop_fault(
                lane,
                guard,
                exc,
                fault_counter="stop_attach_faults",
                action="regt_trim_resize",
            ),
            False,
        )
    rep_status = _enum_text(getattr(replaced, "status", ""))
    if rep_status == "rejected":
        lane.counters["stop_attach_faults"] = lane.counters.get("stop_attach_faults", 0) + 1
        guard.stop_attach_fault_count += 1
        delay = min(
            STOP_ATTACH_BACKOFF_MAX_SECS,
            STOP_ATTACH_BACKOFF_BASE_SECS * float(2 ** min(guard.stop_attach_fault_count - 1, 6)),
        )
        guard.next_stop_attach_mono = time.monotonic() + delay
        _clear_regt_trim_target(guard)
        return "REGT_TRIM_STOP_RESIZE_REJECTED", False
    guard._reset_stop_attach_backoff()
    guard.last_stop_replace_mono = time.monotonic()
    lane.counters["stop_resizes"] = lane.counters.get("stop_resizes", 0) + 1
    if guard._synthetic_parent and assign_harness_id:
        guard.child = _verify_normalized_stop_child(lane, replaced, symbol=sym, exit_side=exit_side)
    if rep_status in ("pending_new", "pending_replace"):
        return "REGT_TRIM_STOP_RESIZE_PENDING", True
    return None, False


def _attach_fixed_stop_for_regt(
    lane: AlpacaPaperLane,
    guard: Guard,
    *,
    qty: int,
    side: risk.Side,
    sym: str,
    exit_side: str,
    client_order_id: str | None = None,
) -> str | None:
    """Attach a fixed GTC protective stop for ``qty`` shares during EOD Reg-T reconciliation."""
    stop_req = StopOrderRequest(
        symbol=sym,
        qty=int(qty),
        side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
        stop_price=float(guard.stop),
        time_in_force=TimeInForce.GTC,
        client_order_id=client_order_id or guard._next_stop_client_id(),
    )
    try:
        submitted = lane.broker_submit(stop_req, intent="PROTECTIVE")
    except APIError as exc:
        _clear_regt_trim_target(guard)
        return _note_stop_fault(
            lane,
            guard,
            exc,
            fault_counter="stop_attach_faults",
            action="regt_trim_attach",
        )
    sub_status = _enum_text(getattr(submitted, "status", ""))
    if sub_status == "rejected":
        lane.counters["stop_attach_faults"] = lane.counters.get("stop_attach_faults", 0) + 1
        guard.stop_attach_fault_count += 1
        guard.next_stop_attach_mono = time.monotonic() + STOP_ATTACH_BACKOFF_BASE_SECS
        _clear_regt_trim_target(guard)
        return "STOP_REJECTED"
    guard._reset_stop_attach_backoff()
    guard.last_stop_replace_mono = time.monotonic()
    lane.counters["stop_attaches"] = lane.counters.get("stop_attaches", 0) + 1
    if guard._synthetic_parent and client_order_id is None:
        guard.child = _verify_normalized_stop_child(
            lane, submitted, symbol=sym, exit_side=exit_side
        )
    if sub_status == "pending_new":
        return "REGT_TRIM_STOP_RESIZE_PENDING"
    return None


def _pick_single_fixed_target(
    own: list[Any],
    other_fixed: list[Any],
    *,
    cover_qty: Decimal,
    remaining_qty: int,
) -> tuple[Any | None, int, bool]:
    """Choose one fixed stop that brings total cover to ``remaining_qty`` in a single mutation.

    Prefers keeping ``own[0]`` active when ``desired >= 1``, else shrinking/canceling an external
    fixed stop first so ``own[0]`` is never canceled while ``other_qty > remaining_qty``.
    """
    for stop_ord in own:
        q = _order_remaining_qty(stop_ord) or Decimal("0")
        other_qty = int(cover_qty - q)
        if other_qty < remaining_qty:
            return stop_ord, remaining_qty - other_qty, True
    for stop_ord in other_fixed:
        q = _order_remaining_qty(stop_ord) or Decimal("0")
        other_qty = int(cover_qty - q)
        if other_qty <= remaining_qty:
            return stop_ord, remaining_qty - other_qty, len(own) == 0
    for stop_ord in own:
        q = _order_remaining_qty(stop_ord) or Decimal("0")
        other_qty = int(cover_qty - q)
        if other_qty <= remaining_qty:
            return stop_ord, remaining_qty - other_qty, True
    return None, 0, False


def _reconcile_regt_split_cover(
    lane: AlpacaPaperLane,
    guard: Guard,
    *,
    sym: str,
    side: risk.Side,
    whole: int,
    exit_side: str,
    cover: list[Any],
    cover_qty: Decimal,
    trim_plan: conviction.RegTCloseTrimPlan,
    now_utc: datetime,
) -> tuple[str | None, bool]:
    """Bring split/trailing resting stops to ``trim_plan.remaining_qty`` without coverage drops.

    Returns ``(action_tag, stop_released)`` where ``stop_released`` is ``True`` whenever any
    stop was canceled/released during reconciliation (so the caller can recheck ``qty_available``
    and immediately submit a partial trim for any freed shares).
    """
    effective_cover = [
        order for order in cover if _enum_text(getattr(order, "status", "")) != "pending_new"
    ]
    if len(effective_cover) != len(cover):
        cover = effective_cover
        cover_qty = sum(
            (_order_remaining_qty(order) or Decimal("0") for order in cover), Decimal("0")
        )
    if cover_qty <= Decimal(trim_plan.remaining_qty):
        return "REGT_TRIM_AWAITING_QTY_AVAILABLE", False
    if time.monotonic() - guard.last_stop_replace_mono < STOP_REPLACE_MIN_INTERVAL_SECS:
        return "REGT_TRIM_REPLACE_THROTTLED", False

    own = sorted(
        (order for order in cover if _is_harness_stop(order)),
        key=lambda order: _order_remaining_qty(order) or Decimal("0"),
        reverse=True,
    )
    other_fixed = sorted(
        (
            order
            for order in cover
            if not _is_harness_stop(order) and _order_type_text(order) != _TRAILING_STOP_ORDER_TYPE
        ),
        key=lambda order: _order_remaining_qty(order) or Decimal("0"),
        reverse=True,
    )
    other_trailing = sorted(
        (order for order in cover if _order_type_text(order) == _TRAILING_STOP_ORDER_TYPE),
        key=lambda order: _order_remaining_qty(order) or Decimal("0"),
        reverse=True,
    )

    single_target, single_desired, assign_id = _pick_single_fixed_target(
        own, other_fixed, cover_qty=cover_qty, remaining_qty=trim_plan.remaining_qty
    )
    if single_target is not None:
        if (gate := _consume_regt_stop_budget(lane, guard, now_utc, needed_slots=2)) is not None:
            _clear_regt_trim_target(guard)
            return gate, False
        tag, is_pending = _replace_fixed_stop_for_regt(
            lane,
            guard,
            single_target,
            desired_stop_qty=single_desired,
            side=side,
            sym=sym,
            exit_side=exit_side,
            assign_harness_id=assign_id,
        )
        if is_pending:
            _reserve_regt_followup_exit(lane, guard, now_utc.timestamp())
        return tag, (tag is None and single_desired == 0)

    broker = lane.trading_client
    now_s = now_utc.timestamp()

    if other_trailing:
        trail_stop = other_trailing[0]
        trail_qty = int(_order_remaining_qty(trail_stop) or Decimal("0"))
        other_excl_trail = int(cover_qty) - trail_qty
        desired_trail_qty = max(0, trim_plan.remaining_qty - other_excl_trail)
        trail_filled = Decimal(str(getattr(trail_stop, "filled_qty", None) or "0"))
        need_fixed_topup = other_excl_trail < trim_plan.remaining_qty
        need_fixed_shrink = other_excl_trail > trim_plan.remaining_qty
        try_replace_trail = desired_trail_qty >= 1 and trail_filled == 0
        fixed_op_slots = 0
        if need_fixed_topup and own:
            own_qty_0 = int(_order_remaining_qty(own[0]) or Decimal("0"))
            new_own_qty = own_qty_0 + (trim_plan.remaining_qty - other_excl_trail)
            avail_after_cancel_est = max(0, whole - other_excl_trail)
            fixed_op_slots = 2 if new_own_qty <= avail_after_cancel_est else 1
        elif need_fixed_topup or need_fixed_shrink:
            fixed_op_slots = 1
        needed_slots = (1 if try_replace_trail else 0) + 1 + fixed_op_slots + 1
        if (
            gate := _consume_regt_stop_budget(lane, guard, now_utc, needed_slots=needed_slots)
        ) is not None:
            _clear_regt_trim_target(guard)
            return gate, False

        trail_gone = False
        if try_replace_trail:
            try:
                replaced_trail = lane.broker_replace(
                    trail_stop.id,
                    ReplaceOrderRequest(
                        qty=int(Decimal(desired_trail_qty) + trail_filled),
                        client_order_id=f"regt-trail-{guard._order_id_stem()}-{uuid4().hex[:8]}",
                    ),
                )
            except NotImplementedError:
                pass
            except APIError as exc:
                if exc.status_code == 404:
                    trail_gone = True
            else:
                rep_st = _enum_text(getattr(replaced_trail, "status", ""))
                if rep_st != "rejected":
                    guard._reset_stop_attach_backoff()
                    guard.last_stop_replace_mono = time.monotonic()
                    lane.counters["stop_resizes"] = lane.counters.get("stop_resizes", 0) + 1
                    if rep_st in ("pending_new", "pending_replace"):
                        _reserve_regt_followup_exit(lane, guard, now_s)
                        return "REGT_TRIM_STOP_RESIZE_PENDING", False
                    return None, False
            if not trail_gone and not _consume_regt_additional_exit_slot(lane, now_s):
                _clear_regt_trim_target(guard)
                return "REGT_TRIM_DEFERRED_RATE_BUDGET", False

        if not trail_gone:
            try:
                lane.broker_cancel(trail_stop.id)
            except APIError as exc:
                if exc.status_code == 422:
                    _clear_regt_trim_target(guard)
                    return "REGT_TRIM_REPLACE_DEFERRED_422", False
                if exc.status_code != 404:
                    _clear_regt_trim_target(guard)
                    return (
                        _note_stop_fault(
                            lane,
                            guard,
                            exc,
                            fault_counter="stop_attach_faults",
                            action="regt_trim_release_trailing",
                        ),
                        False,
                    )
            lane.counters["stop_releases"] = lane.counters.get("stop_releases", 0) + 1

        open_after = _read_open_orders(broker)
        if open_after is not None and any(
            str(getattr(o, "id", "") or "") == str(trail_stop.id)
            and _enum_text(getattr(o, "status", ""))
            in (_WORKING_ORDER_STATUSES | {"pending_cancel"})
            for o in open_after
        ):
            _reserve_regt_followup_exit(lane, guard, now_s)
            guard.regt_trim_target_qty = None
            return "REGT_TRIM_PENDING_CANCEL", True

        try:
            pos_after = broker.get_open_position(sym)
        except APIError as exc:
            if exc.status_code == 404:
                _clear_regt_trim_target(guard)
                return None, True
            _clear_regt_trim_target(guard)
            return f"REGT_TRIM_POS_RECHECK_HTTP_{exc.status_code}", True
        avail_after_raw = _available_qty(pos_after, long=side == "LONG")
        avail_after = (
            avail_after_raw.to_integral_value(rounding=ROUND_FLOOR)
            if avail_after_raw is not None
            else max(Decimal("0"), Decimal(whole - other_excl_trail))
        )

        if need_fixed_topup:
            shortfall = trim_plan.remaining_qty - other_excl_trail
            if own:
                own_0 = own[0]
                own_qty_0 = int(_order_remaining_qty(own_0) or Decimal("0"))
                new_own_qty = own_qty_0 + shortfall
                if Decimal(new_own_qty) <= avail_after:
                    if not _consume_regt_additional_exit_slot(lane, now_s):
                        _clear_regt_trim_target(guard)
                        return "REGT_TRIM_DEFERRED_RATE_BUDGET", True
                    attach_tag = _attach_fixed_stop_for_regt(
                        lane, guard, qty=new_own_qty, side=side, sym=sym, exit_side=exit_side
                    )
                    if attach_tag is not None:
                        return attach_tag, True
                    if _consume_regt_additional_exit_slot(lane, now_s):
                        try:
                            lane.broker_cancel(own_0.id)
                        except APIError as exc:
                            if exc.status_code not in (404, 422):
                                return (
                                    _note_stop_fault(
                                        lane,
                                        guard,
                                        exc,
                                        fault_counter="stop_attach_faults",
                                        action="regt_trim_release_old_own",
                                    ),
                                    True,
                                )
                        else:
                            lane.counters["stop_releases"] = (
                                lane.counters.get("stop_releases", 0) + 1
                            )
                    return None, True
                if not _consume_regt_additional_exit_slot(lane, now_s):
                    _clear_regt_trim_target(guard)
                    return "REGT_TRIM_DEFERRED_RATE_BUDGET", True
                tag, is_pending = _replace_fixed_stop_for_regt(
                    lane,
                    guard,
                    own_0,
                    desired_stop_qty=new_own_qty,
                    side=side,
                    sym=sym,
                    exit_side=exit_side,
                    assign_harness_id=True,
                )
                if is_pending:
                    _reserve_regt_followup_exit(lane, guard, now_s)
                return tag, True
            if not _consume_regt_additional_exit_slot(lane, now_s):
                _clear_regt_trim_target(guard)
                return "REGT_TRIM_DEFERRED_RATE_BUDGET", True
            return (
                _attach_fixed_stop_for_regt(
                    lane, guard, qty=shortfall, side=side, sym=sym, exit_side=exit_side
                ),
                True,
            )

        if need_fixed_shrink:
            rem_fixed_qty = Decimal(other_excl_trail)
            rem_target, rem_desired, rem_assign = _pick_single_fixed_target(
                own, other_fixed, cover_qty=rem_fixed_qty, remaining_qty=trim_plan.remaining_qty
            )
            if rem_target is not None:
                if not _consume_regt_additional_exit_slot(lane, now_s):
                    _clear_regt_trim_target(guard)
                    return "REGT_TRIM_DEFERRED_RATE_BUDGET", True
                tag, is_pending = _replace_fixed_stop_for_regt(
                    lane,
                    guard,
                    rem_target,
                    desired_stop_qty=rem_desired,
                    side=side,
                    sym=sym,
                    exit_side=exit_side,
                    assign_harness_id=rem_assign,
                )
                if is_pending:
                    _reserve_regt_followup_exit(lane, guard, now_s)
                return tag, True
        return None, True

    # Multiple fixed stops where no single stop can absorb the full reduction alone.
    anchor = own[0] if own else (other_fixed[-1] if other_fixed else None)
    if anchor is None:
        _clear_regt_trim_target(guard)
        return "REGT_TRIM_NO_FIXED_STOP", False
    anchor_qty = int(_order_remaining_qty(anchor) or Decimal("0"))
    candidates = [s for s in (*other_fixed, *own) if s is not anchor]
    cancels: list[Any] = []
    rem_cover = int(cover_qty)
    for cand in candidates:
        if rem_cover - anchor_qty <= trim_plan.remaining_qty:
            break
        cancels.append(cand)
        rem_cover -= int(_order_remaining_qty(cand) or Decimal("0"))
    anchor_desired = max(0, trim_plan.remaining_qty - (rem_cover - anchor_qty))
    grow_slots = 1 if anchor_desired > anchor_qty and cancels else 0
    needed_slots = max(1, len(cancels)) + 1 + grow_slots + 1
    if (
        gate := _consume_regt_stop_budget(lane, guard, now_utc, needed_slots=needed_slots)
    ) is not None:
        _clear_regt_trim_target(guard)
        return gate, False
    canceled_any = False
    for idx, cand in enumerate(cancels):
        if idx > 0 and not _consume_regt_additional_exit_slot(lane, now_s):
            _clear_regt_trim_target(guard)
            return "REGT_TRIM_DEFERRED_RATE_BUDGET", canceled_any
        try:
            lane.broker_cancel(cand.id)
        except APIError as exc:
            if exc.status_code == 422:
                _clear_regt_trim_target(guard)
                return "REGT_TRIM_REPLACE_DEFERRED_422", canceled_any
            if exc.status_code != 404:
                _clear_regt_trim_target(guard)
                return (
                    _note_stop_fault(
                        lane,
                        guard,
                        exc,
                        fault_counter="stop_attach_faults",
                        action="regt_trim_release_split",
                    ),
                    canceled_any,
                )
        canceled_any = True
        lane.counters["stop_releases"] = lane.counters.get("stop_releases", 0) + 1
    assign_anchor_id = (anchor in own) or (len(own) == 0)
    if anchor_desired == anchor_qty:
        return None, canceled_any
    if cancels and not _consume_regt_additional_exit_slot(lane, now_s):
        _clear_regt_trim_target(guard)
        return "REGT_TRIM_DEFERRED_RATE_BUDGET", canceled_any
    if anchor_desired > anchor_qty and canceled_any:
        try:
            pos_split = broker.get_open_position(sym)
        except APIError:
            pos_split = None
        avail_split_raw = _available_qty(pos_split, long=side == "LONG") if pos_split else None
        avail_split = (
            avail_split_raw.to_integral_value(rounding=ROUND_FLOOR)
            if avail_split_raw is not None
            else Decimal("0")
        )
        if Decimal(anchor_desired) <= avail_split:
            attach_tag = _attach_fixed_stop_for_regt(
                lane, guard, qty=anchor_desired, side=side, sym=sym, exit_side=exit_side
            )
            if attach_tag is not None:
                return attach_tag, True
            if _consume_regt_additional_exit_slot(lane, now_s):
                try:
                    lane.broker_cancel(anchor.id)
                except APIError as exc:
                    if exc.status_code not in (404, 422):
                        return (
                            _note_stop_fault(
                                lane,
                                guard,
                                exc,
                                fault_counter="stop_attach_faults",
                                action="regt_trim_release_old_anchor",
                            ),
                            True,
                        )
                else:
                    lane.counters["stop_releases"] = lane.counters.get("stop_releases", 0) + 1
            return None, True
    tag, is_pending = _replace_fixed_stop_for_regt(
        lane,
        guard,
        anchor,
        desired_stop_qty=anchor_desired,
        side=side,
        sym=sym,
        exit_side=exit_side,
        assign_harness_id=assign_anchor_id,
    )
    if is_pending:
        _reserve_regt_followup_exit(lane, guard, now_s)
    return tag, canceled_any or (tag is None and anchor_desired == 0)


def reconcile_eod_regt_trims(
    farm: PaperFarmCoordinator,
    guards: Mapping[str, Guard],
    *,
    session: str,
    now_utc: datetime,
    snapshots: Mapping[str, tuple[list[Any], list[Any]]] | None = None,
    asset_cache: MutableMapping[Any, conviction.AssetMarginPolicy] | None = None,
    minute_of_day_et: int | None = None,
    coverage_pairs: _BrokerPairs | None = None,
) -> list[str]:
    """Enforce 15:50 ET RTH Reg-T trim while keeping ``unprotected_shares_count == 0``.

    For positions exceeding Reg-T overnight notional limits when ``minute_of_day_et >= 950``:
    - If ``remaining_qty >= 1``: resizes the resting protective stop down to ``remaining_qty``
      first (respecting ``STOP_REPLACE_MIN_INTERVAL_SECS`` and ``pending_replace``/``422``
      deferrals), prevents ``_ensure_guard_stop_coverage`` from resizing it back up via
      ``guard.regt_trim_target_qty``, and once ``qty_available >= trim_qty`` submits an idempotent
      ``PROTECTIVE`` RTH ``MarketOrderRequest`` (``client_order_id`` prefixed ``exit-regt-trim-``).
    - If ``remaining_qty == 0``: triggers a safe full flatten via ``guard.reverse_flatten = True``
      and ``guard.on_price`` without queuing an overnight reverse entry.

    Publish complete pairs read here to ``coverage_pairs`` only if no mutation was attempted
    before the return. Supplied snapshots never qualify as reads of this invocation.
    """
    if coverage_pairs is not None:
        coverage_pairs.clear()
    if session != "RTH":
        return []
    et_minute = minute_of_day_et if minute_of_day_et is not None else _minute_of_day_et(now_utc)
    if et_minute < conviction.DEFAULT_EOD_REGT_TRIM_MINUTE_ET:
        return []

    actions: list[str] = []
    mutation_attempts = _broker_mutation_attempts(farm) if coverage_pairs is not None else None
    read_pairs: _BrokerPairs = {}
    heartbeat_mono = time.monotonic()
    for acct, lane in farm.lanes.items():
        lane.assert_integrity()
        if lane.margin_snapshot is None:
            continue
        lane_guards = [
            g
            for g in guards.values()
            if g.lane is lane
            and not g.lifecycle_closed
            and (not g.triggered or g.regt_trim_target_qty == 0)
        ]
        if not lane_guards and snapshots is None:
            continue
        broker = lane.trading_client
        open_orders: list[Any] | None
        if snapshots is not None:
            if acct not in snapshots:
                continue
            positions, open_orders = snapshots[acct]
        else:
            try:
                raw_positions = broker.get_all_positions()
                positions = list(raw_positions or ())
            except (APIError, OSError) as exc:
                LOG.warning("EOD Reg-T trim: positions of %s unreadable: %s", acct, exc)
                actions.append(f"{acct}:*:READ_FAULT")
                continue
            open_orders, complete = _read_open_order_book(broker)
            if open_orders is None:
                LOG.warning("EOD Reg-T trim: open orders of %s unreadable", acct)
                actions.append(f"{acct}:*:READ_FAULT")
                continue
            if coverage_pairs is not None and isinstance(raw_positions, list) and complete:
                read_pairs[acct] = (positions, open_orders)
        if open_orders is None:
            continue

        pos_contexts: list[dict[str, Any]] = []
        account_inputs: list[conviction.AccountRegTPositionInput] = []
        for pos in positions:
            parsed = _parse_position_for_adoption(pos)
            if parsed is None:
                continue
            sym, side, abs_qty, _entry_px, curr_px = parsed
            whole = int(abs_qty.to_integral_value(rounding=ROUND_FLOOR))
            frac_qty = max(Decimal("0"), abs_qty - Decimal(whole))
            guard = guards.get(sym)
            exit_side = "sell" if side == "LONG" else "buy"
            working_exits = _exit_side_orders(open_orders, sym, exit_side) if whole >= 1 else []
            has_regt_in_flight = any(
                str(getattr(order, "client_order_id", "") or "").startswith(_REGT_TRIM_EXIT_PREFIX)
                for order in working_exits
            )
            has_harness_exit = any(
                str(getattr(order, "client_order_id", "") or "").startswith(_HARNESS_EXIT_PREFIX)
                for order in working_exits
            )
            in_flight_exit_whole = int(
                sum(
                    (
                        _order_remaining_qty(order) or Decimal("0")
                        for order in working_exits
                        if str(getattr(order, "client_order_id", "") or "").startswith(
                            _HARNESS_EXIT_PREFIX
                        )
                    ),
                    Decimal("0"),
                ).to_integral_value(rounding=ROUND_FLOOR)
            )

            if (
                whole < 1
                or guard is None
                or guard.lane is not lane
                or guard.lifecycle_closed
                or guard.side != side
            ):
                account_inputs.append(
                    conviction.AccountRegTPositionInput(
                        symbol=sym,
                        side=side,
                        current_qty=whole,
                        fractional_qty=frac_qty,
                        mark_price=curr_px,
                        asset_policy=None,
                        trimmable=False,
                        projected_qty_override=max(0, whole - in_flight_exit_whole)
                        if has_harness_exit
                        else whole,
                    )
                )
                continue

            if guard.triggered and guard.regt_trim_target_qty != 0:
                account_inputs.append(
                    conviction.AccountRegTPositionInput(
                        symbol=sym,
                        side=side,
                        current_qty=whole,
                        fractional_qty=frac_qty,
                        mark_price=curr_px,
                        asset_policy=None,
                        trimmable=False,
                        projected_qty_override=max(0, whole - in_flight_exit_whole)
                        if has_harness_exit
                        else whole,
                    )
                )
                continue

            guard.last_heartbeat_mono = heartbeat_mono
            if has_regt_in_flight:
                actions.append(f"{acct}:{sym}:REGT_TRIM_IN_FLIGHT")
                account_inputs.append(
                    conviction.AccountRegTPositionInput(
                        symbol=sym,
                        side=side,
                        current_qty=whole,
                        fractional_qty=frac_qty,
                        mark_price=curr_px,
                        asset_policy=None,
                        trimmable=False,
                        projected_qty_override=max(0, whole - in_flight_exit_whole),
                    )
                )
                continue
            if has_harness_exit:
                account_inputs.append(
                    conviction.AccountRegTPositionInput(
                        symbol=sym,
                        side=side,
                        current_qty=whole,
                        fractional_qty=frac_qty,
                        mark_price=curr_px,
                        asset_policy=None,
                        trimmable=False,
                        projected_qty_override=max(0, whole - in_flight_exit_whole),
                    )
                )
                continue

            if guard.triggered or guard.reverse_flatten:
                if guard.regt_trim_target_qty == 0:
                    guard.last_price_mono = time.monotonic()
                    try:
                        guard.on_price(curr_px, session)
                    except Exception as exc:  # noqa: BLE001
                        guard._note_protection_fault(
                            f"{_SUPERVISION_FAULT_PREFIX}{type(exc).__name__.upper()}", exc
                        )
                    actions.append(f"{acct}:{sym}:REGT_TRIM_FULL_FLATTEN")
                account_inputs.append(
                    conviction.AccountRegTPositionInput(
                        symbol=sym,
                        side=side,
                        current_qty=whole,
                        fractional_qty=frac_qty,
                        mark_price=curr_px,
                        asset_policy=None,
                        trimmable=False,
                        projected_qty_override=0
                        if guard.regt_trim_target_qty == 0
                        else max(0, whole - in_flight_exit_whole),
                    )
                )
                continue

            try:
                asset_policy = _get_or_fetch_asset_margin_policy(
                    broker, sym, side, asset_cache=asset_cache
                )
            except (APIError, OSError) as exc:
                LOG.warning("EOD Reg-T trim: get_asset(%s) failed: %s", sym, exc)
                actions.append(f"{acct}:{sym}:REGT_TRIM_ASSET_UNREADABLE")
                account_inputs.append(
                    conviction.AccountRegTPositionInput(
                        symbol=sym,
                        side=side,
                        current_qty=whole,
                        fractional_qty=frac_qty,
                        mark_price=curr_px,
                        asset_policy=None,
                        trimmable=False,
                        projected_qty_override=whole,
                    )
                )
                continue

            proj_override = (
                guard.regt_trim_target_qty
                if guard.regt_trim_target_qty is not None
                and 0 <= guard.regt_trim_target_qty < whole
                else None
            )
            account_inputs.append(
                conviction.AccountRegTPositionInput(
                    symbol=sym,
                    side=side,
                    current_qty=whole,
                    fractional_qty=frac_qty,
                    mark_price=curr_px,
                    asset_policy=asset_policy,
                    trimmable=True,
                    projected_qty_override=proj_override,
                )
            )
            pos_contexts.append(
                {
                    "pos": pos,
                    "sym": sym,
                    "side": side,
                    "whole": whole,
                    "curr_px": curr_px,
                    "guard": guard,
                    "exit_side": exit_side,
                    "working_exits": working_exits,
                }
            )

        if not pos_contexts:
            continue

        cat_factors_by_sym: dict[str, PrePlannedCatalystFactorV1] = {}
        for ctx in pos_contexts:
            g = ctx["guard"]
            g_sym = str(ctx["sym"]).strip().upper()
            g_cf = getattr(g, "catalyst_factor", None)
            if g_cf is None and getattr(g, "strategy_assignment", None) is not None:
                g_cf = getattr(g.strategy_assignment, "catalyst_factor", None)
            if isinstance(g_cf, PrePlannedCatalystFactorV1):
                if g_cf.symbol in (g_sym, "*"):
                    cat_factors_by_sym[g_sym] = g_cf
                elif (
                    getattr(g, "strategy_assignment", None) is not None
                    and g.strategy_assignment.source_symbol
                    and g_cf.symbol == g.strategy_assignment.source_symbol.strip().upper()
                ):
                    cat_factors_by_sym[g_sym] = g_cf.model_copy(update={"symbol": g_sym})
        trim_plans = conviction.plan_account_eod_regt_trims(
            positions=account_inputs,
            snapshot=lane.margin_snapshot,
            minute_of_day_et=et_minute,
            catalyst_factors=cat_factors_by_sym or None,
        )

        for ctx in pos_contexts:
            pos = ctx["pos"]
            sym = ctx["sym"]
            side = ctx["side"]
            whole = ctx["whole"]
            curr_px = ctx["curr_px"]
            guard = ctx["guard"]
            exit_side = ctx["exit_side"]
            working_exits = ctx["working_exits"]

            trim_plan = trim_plans[sym]
            if not trim_plan.trim_required:
                if (
                    guard.regt_trim_target_qty is not None
                    or guard.regt_trim_reserved_exit_ts is not None
                ):
                    _clear_regt_trim_target(guard)
                    guard.last_stop_replace_mono = 0.0
                continue

            if trim_plan.remaining_qty == 0:
                stated_avail = _available_qty(pos, long=side == "LONG")
                avail_whole = (
                    stated_avail.to_integral_value(rounding=ROUND_FLOOR)
                    if stated_avail is not None
                    else Decimal(whole)
                )
                stops_to_cancel = working_exits if avail_whole < Decimal(whole) else []
                needed_tokens = len(stops_to_cancel) + 1
                with lane._budget_lock:
                    has_budget = _rate_budget_has_capacity(
                        lane.rate_budget, now_utc.timestamp(), is_exit=True, slots=needed_tokens
                    )
                if not has_budget:
                    actions.append(f"{acct}:{sym}:REGT_TRIM_DEFERRED_RATE_BUDGET")
                    continue

                guard.regt_trim_target_qty = 0
                guard.regt_trim_reserved_exit_ts = None
                guard.reverse_flatten = True
                guard.triggered = True
                guard.trigger_cause = "REVERSE_FLATTEN"
                guard.last_price_mono = time.monotonic()
                guard.save()
                if stops_to_cancel:
                    cancel_failed = False
                    canceled_any = False
                    for ord_ in stops_to_cancel:
                        if not lane.rate_budget.try_consume(now_utc.timestamp(), is_exit=True):
                            actions.append(f"{acct}:{sym}:REGT_TRIM_DEFERRED_RATE_BUDGET")
                            cancel_failed = True
                            break
                        try:
                            lane.broker_cancel(ord_.id)
                            canceled_any = True
                        except APIError as exc:
                            if exc.status_code not in (404, 422):
                                guard._note_protection_fault(
                                    f"REGT_FLATTEN_CANCEL_HTTP_{exc.status_code}", exc
                                )
                    if cancel_failed:
                        if not canceled_any:
                            guard.reverse_flatten = False
                            guard.triggered = False
                            guard.trigger_cause = ""
                            _clear_regt_trim_target(guard)
                            guard.last_stop_replace_mono = 0.0
                            guard.save()
                        continue
                    try:
                        pos_after = broker.get_open_position(sym)
                    except APIError as exc:
                        if exc.status_code == 404:
                            _clear_regt_trim_target(guard)
                            actions.append(f"{acct}:{sym}:REGT_TRIM_FULL_FLATTEN")
                            continue
                        avail_whole = Decimal("0")
                    else:
                        avail_after = _available_qty(pos_after, long=side == "LONG")
                        avail_whole = (
                            avail_after.to_integral_value(rounding=ROUND_FLOOR)
                            if avail_after is not None
                            else Decimal(whole)
                        )
                if avail_whole < Decimal(whole):
                    actions.append(f"{acct}:{sym}:REGT_TRIM_FULL_FLATTEN")
                    continue
                if not lane.rate_budget.try_consume(now_utc.timestamp(), is_exit=True):
                    guard.reverse_flatten = False
                    guard.triggered = False
                    guard.trigger_cause = ""
                    _clear_regt_trim_target(guard)
                    guard.last_stop_replace_mono = 0.0
                    guard.save()
                    actions.append(f"{acct}:{sym}:REGT_TRIM_DEFERRED_RATE_BUDGET")
                    continue
                flat_cid = f"{_REGT_TRIM_EXIT_PREFIX}{guard._order_id_stem()}-{uuid4().hex[:8]}"
                flat_req = MarketOrderRequest(
                    symbol=sym,
                    qty=int(whole),
                    side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                    client_order_id=flat_cid,
                )
                try:
                    submitted_flat = lane.broker_submit(flat_req, intent="PROTECTIVE")
                except APIError as exc:
                    guard.reverse_flatten = False
                    guard.triggered = False
                    guard.trigger_cause = ""
                    _clear_regt_trim_target(guard)
                    guard.last_stop_replace_mono = 0.0
                    guard.save()
                    guard._note_protection_fault(f"REGT_FLATTEN_SUBMIT_HTTP_{exc.status_code}", exc)
                    actions.append(f"{acct}:{sym}:REGT_TRIM_SUBMIT_HTTP_{exc.status_code}")
                    continue
                if _enum_text(getattr(submitted_flat, "status", "")) == "rejected":
                    guard.reverse_flatten = False
                    guard.triggered = False
                    guard.trigger_cause = ""
                    _clear_regt_trim_target(guard)
                    guard.last_stop_replace_mono = 0.0
                    guard.save()
                    guard._note_protection_fault("REGT_FLATTEN_REJECTED", flat_cid)
                    actions.append(f"{acct}:{sym}:REGT_TRIM_REJECTED")
                    continue
                lane.counters["regt_eod_trims"] = lane.counters.get("regt_eod_trims", 0) + 1
                lane.record_rpm_activity("exits", now_utc.timestamp())
                guard.last_exit_submit_mono = time.monotonic()
                guard.last_heartbeat_mono = guard.last_exit_submit_mono
                flat_oid = str(getattr(submitted_flat, "id", "") or "")
                if flat_oid:
                    flat_raw_st = getattr(submitted_flat, "status", "submitted")
                    flat_st = str(getattr(flat_raw_st, "value", flat_raw_st) or "submitted")
                    lane._record_order(
                        (
                            now_utc.isoformat(),
                            lane.account,
                            lane.profile["lane_id"],
                            flat_oid,
                            sym,
                            "SHORT" if side == "LONG" else "LONG",
                            float(whole),
                            "REGT_EOD_TRIM_MARKET",
                            float(curr_px),
                            float(guard.stop),
                            session,
                            flat_st,
                            0.0,
                        )
                    )
                actions.append(f"{acct}:{sym}:REGT_TRIM_FULL_FLATTEN")
                continue

            guard._observe_open_orders_provenance(open_orders, exit_side=exit_side)
            cover = [order for order in working_exits if _is_resting_cover_stop(order)]
            effective_cover = [
                order
                for order in cover
                if _enum_text(getattr(order, "status", "")) != "pending_new"
            ]
            effective_cover_qty = sum(
                (_order_remaining_qty(order) or Decimal("0") for order in effective_cover),
                Decimal("0"),
            )
            pending_cancel_cover = _pending_cancel_cover_stops(open_orders, sym, exit_side)
            pending_cancel_qty = sum(
                (_order_remaining_qty(order) or Decimal("0") for order in pending_cancel_cover),
                Decimal("0"),
            )
            stated_avail = _available_qty(pos, long=side == "LONG")
            avail_whole = (
                stated_avail.to_integral_value(rounding=ROUND_FLOOR)
                if stated_avail is not None
                else max(Decimal("0"), Decimal(whole) - effective_cover_qty - pending_cancel_qty)
            )
            has_pending_replace = any(
                _enum_text(getattr(order, "status", ""))
                in ("pending_replace", "pending_new", "partially_filled")
                for order in cover
            )
            trim_qty_now = int(trim_plan.trim_qty)
            if avail_whole < Decimal(trim_plan.trim_qty):
                uncovered_by_all_stops = max(
                    0, whole - int(effective_cover_qty + pending_cancel_qty)
                )
                if pending_cancel_cover:
                    if avail_whole >= Decimal("1") and uncovered_by_all_stops >= 1:
                        trim_qty_now = min(trim_qty_now, int(avail_whole), uncovered_by_all_stops)
                        guard.regt_trim_target_qty = max(
                            trim_plan.remaining_qty, whole - trim_qty_now
                        )
                    else:
                        guard.regt_trim_target_qty = (
                            trim_plan.remaining_qty if has_pending_replace else None
                        )
                        actions.append(f"{acct}:{sym}:REGT_TRIM_PENDING_CANCEL")
                        continue
                elif has_pending_replace:
                    uncovered_by_cover = max(0, whole - int(effective_cover_qty))
                    if avail_whole >= Decimal("1") and uncovered_by_cover >= 1:
                        trim_qty_now = min(trim_qty_now, int(avail_whole), uncovered_by_cover)
                        guard.regt_trim_target_qty = max(
                            trim_plan.remaining_qty, whole - trim_qty_now
                        )
                    else:
                        guard.regt_trim_target_qty = trim_plan.remaining_qty
                        actions.append(f"{acct}:{sym}:REGT_TRIM_PENDING_REPLACE")
                        continue
                elif avail_whole >= Decimal("1") and (
                    effective_cover_qty < Decimal(whole)
                    or _has_active_regt_reserved_exit(guard, now_utc.timestamp())
                ):
                    trim_qty_now = min(trim_qty_now, int(avail_whole))
                    guard.regt_trim_target_qty = max(trim_plan.remaining_qty, whole - trim_qty_now)
                else:
                    guard.regt_trim_target_qty = trim_plan.remaining_qty
                    split_tag, stop_released = _reconcile_regt_split_cover(
                        lane,
                        guard,
                        sym=sym,
                        side=side,
                        whole=whole,
                        exit_side=exit_side,
                        cover=effective_cover,
                        cover_qty=effective_cover_qty,
                        trim_plan=trim_plan,
                        now_utc=now_utc,
                    )
                    if split_tag is not None and not stop_released:
                        if split_tag != "REGT_TRIM_STOP_RESIZE_PENDING":
                            if split_tag == "REGT_TRIM_PENDING_CANCEL":
                                guard.regt_trim_target_qty = None
                            else:
                                _clear_regt_trim_target(guard)
                        actions.append(f"{acct}:{sym}:{split_tag}")
                        continue
                    try:
                        pos_after = broker.get_open_position(sym)
                    except APIError as exc:
                        if exc.status_code == 404:
                            _clear_regt_trim_target(guard)
                            continue
                        _clear_regt_trim_target(guard)
                        actions.append(f"{acct}:{sym}:REGT_TRIM_POS_RECHECK_HTTP_{exc.status_code}")
                        continue
                    avail_after = _available_qty(pos_after, long=side == "LONG")
                    avail_whole = (
                        avail_after.to_integral_value(rounding=ROUND_FLOOR)
                        if avail_after is not None
                        else (Decimal(trim_plan.trim_qty) if split_tag is None else Decimal("0"))
                    )
                    if avail_whole >= Decimal("1"):
                        if (open_orders_after := _read_open_orders(broker)) is not None:
                            guard._observe_open_orders_provenance(
                                open_orders_after, exit_side=exit_side
                            )
                            working_after = _exit_side_orders(open_orders_after, sym, exit_side)
                            cover = [o for o in working_after if _is_resting_cover_stop(o)]
                            effective_cover = [
                                o
                                for o in cover
                                if _enum_text(getattr(o, "status", "")) != "pending_new"
                            ]
                            effective_cover_qty = sum(
                                (_order_remaining_qty(o) or Decimal("0") for o in effective_cover),
                                Decimal("0"),
                            )
                            pending_cancel_cover = _pending_cancel_cover_stops(
                                open_orders_after, sym, exit_side
                            )
                            pending_cancel_qty = sum(
                                (
                                    _order_remaining_qty(o) or Decimal("0")
                                    for o in pending_cancel_cover
                                ),
                                Decimal("0"),
                            )
                        trim_qty_now = min(trim_plan.trim_qty, int(avail_whole))
                        guard.regt_trim_target_qty = max(
                            trim_plan.remaining_qty, whole - trim_qty_now
                        )
                    else:
                        if split_tag is not None:
                            if split_tag != "REGT_TRIM_STOP_RESIZE_PENDING":
                                if split_tag == "REGT_TRIM_PENDING_CANCEL":
                                    guard.regt_trim_target_qty = None
                                else:
                                    _clear_regt_trim_target(guard)
                            actions.append(f"{acct}:{sym}:{split_tag}")
                            continue
                        _reserve_regt_followup_exit(lane, guard, now_utc.timestamp())
                        guard.regt_trim_target_qty = None
                        actions.append(f"{acct}:{sym}:REGT_TRIM_AWAITING_QTY_AVAILABLE")
                        continue
            else:
                guard.regt_trim_target_qty = trim_plan.remaining_qty

            now_s = now_utc.timestamp()
            protected_qty = int(
                effective_cover_qty + pending_cancel_qty
                if pending_cancel_cover
                else effective_cover_qty
            )
            if whole - trim_qty_now > protected_qty and trim_plan.remaining_qty >= 1:
                shortfall = (whole - trim_qty_now) - protected_qty
                saved_reserved_ts = (
                    guard.regt_trim_reserved_exit_ts
                    if _has_active_regt_reserved_exit(guard, now_s)
                    else None
                )
                attach_budget_slots = 1 if saved_reserved_ts is not None else 2
                stop_invalid = guard.native_stop_waiting_for_price or runner._at_or_through(
                    curr_px, guard.stop, long=side == "LONG"
                )
                attached_ok = False
                attach_err_tag: str | None = (
                    "STOP_AT_OR_THROUGH_BROKER_PRICE" if stop_invalid else None
                )
                if (
                    not stop_invalid
                    and int(avail_whole) >= trim_qty_now + shortfall
                    and time.monotonic() >= guard.next_stop_attach_mono
                ):
                    with lane._budget_lock:
                        has_attach_budget = _rate_budget_has_capacity(
                            lane.rate_budget, now_s, is_exit=True, slots=attach_budget_slots
                        )
                        if has_attach_budget:
                            has_attach_budget = lane.rate_budget.try_consume(now_s, is_exit=True)
                    if not has_attach_budget:
                        attach_err_tag = "REGT_TRIM_DEFERRED_RATE_BUDGET"
                    else:
                        has_own_stop = any(_is_harness_stop(order) for order in cover)
                        sup_cid = (
                            f"regt-stop-{guard._order_id_stem()}-{uuid4().hex[:8]}"
                            if has_own_stop
                            else None
                        )
                        attach_err_tag = _attach_fixed_stop_for_regt(
                            lane,
                            guard,
                            qty=shortfall,
                            side=side,
                            sym=sym,
                            exit_side=exit_side,
                            client_order_id=sup_cid,
                        )
                        if attach_err_tag is None:
                            attached_ok = True
                            effective_cover_qty += Decimal(shortfall)
                            protected_qty += shortfall
                            avail_whole = max(Decimal("0"), avail_whole - Decimal(shortfall))
                if not attached_ok and whole - trim_qty_now > protected_qty:
                    if protected_qty > 0:
                        needed_to_cover = max(0, whole - protected_qty)
                        if int(avail_whole) >= needed_to_cover and needed_to_cover >= 1:
                            if saved_reserved_ts is not None:
                                guard.regt_trim_reserved_exit_ts = saved_reserved_ts
                            trim_qty_now = min(int(avail_whole), needed_to_cover)
                            guard.regt_trim_target_qty = max(
                                trim_plan.remaining_qty, whole - trim_qty_now
                            )
                        else:
                            _clear_regt_trim_target(guard)
                            err_act = attach_err_tag or "REGT_TRIM_AWAITING_QTY_AVAILABLE"
                            actions.append(f"{acct}:{sym}:{err_act}")
                            continue
                    else:
                        _clear_regt_trim_target(guard)
                        actions.append(
                            f"{acct}:{sym}:{attach_err_tag or 'REGT_TRIM_DEFERRED_RATE_BUDGET'}"
                        )
                        continue

            with lane._budget_lock:
                if _has_active_regt_reserved_exit(guard, now_s):
                    guard.regt_trim_reserved_exit_ts = None
                    can_submit_trim = True
                else:
                    guard.regt_trim_reserved_exit_ts = None
                    can_submit_trim = lane.rate_budget.try_consume(now_s, is_exit=True)
            if not can_submit_trim:
                _clear_regt_trim_target(guard)
                actions.append(f"{acct}:{sym}:REGT_TRIM_DEFERRED_RATE_BUDGET")
                continue
            trim_cid = f"{_REGT_TRIM_EXIT_PREFIX}{guard._order_id_stem()}-{uuid4().hex[:8]}"
            trim_req = MarketOrderRequest(
                symbol=sym,
                qty=trim_qty_now,
                side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
                client_order_id=trim_cid,
            )
            try:
                submitted_trim = lane.broker_submit(trim_req, intent="PROTECTIVE")
            except APIError as exc:
                _clear_regt_trim_target(guard)
                guard.last_stop_replace_mono = 0.0
                actions.append(f"{acct}:{sym}:REGT_TRIM_SUBMIT_HTTP_{exc.status_code}")
                continue
            if _enum_text(getattr(submitted_trim, "status", "")) == "rejected":
                _clear_regt_trim_target(guard)
                guard.last_stop_replace_mono = 0.0
                actions.append(f"{acct}:{sym}:REGT_TRIM_REJECTED")
                continue
            lane.counters["regt_eod_trims"] = lane.counters.get("regt_eod_trims", 0) + 1
            guard.last_heartbeat_mono = time.monotonic()
            trim_oid = str(getattr(submitted_trim, "id", "") or "")
            if trim_oid:
                trim_raw_st = getattr(submitted_trim, "status", "submitted")
                trim_st = str(getattr(trim_raw_st, "value", trim_raw_st) or "submitted")
                lane._record_order(
                    (
                        now_utc.isoformat(),
                        lane.account,
                        lane.profile["lane_id"],
                        trim_oid,
                        sym,
                        "SHORT" if side == "LONG" else "LONG",
                        float(trim_qty_now),
                        "REGT_EOD_TRIM_MARKET",
                        float(curr_px),
                        float(guard.stop),
                        session,
                        trim_st,
                        0.0,
                    )
                )
            actions.append(f"{acct}:{sym}:REGT_TRIM_SUBMITTED")
    if coverage_pairs is not None and mutation_attempts == _broker_mutation_attempts(farm):
        coverage_pairs.update(read_pairs)
    return actions


def _restore_protective_stop_after_pyramid_abort(
    lane: AlpacaPaperLane,
    guard: Guard,
    *,
    sym: str,
    qty: int,
    stop_side: OrderSide,
    exit_side: str,
) -> bool:
    """Immediately re-attach a resting GTC stop for ``qty`` at ``guard.stop`` after an abort."""
    restore_req = StopOrderRequest(
        symbol=sym,
        qty=qty,
        side=stop_side,
        stop_price=float(guard.stop),
        time_in_force=TimeInForce.GTC,
        client_order_id=guard._next_stop_client_id(),
    )
    try:
        restored = lane.broker_submit(restore_req, intent="PROTECTIVE")
    except APIError as exc:
        guard.child = None
        guard._note_protection_fault(f"PYRAMID_STOP_RESTORE_HTTP_{exc.status_code}", exc)
        return False
    if _enum_text(getattr(restored, "status", "")) == "rejected":
        guard.child = None
        guard._note_protection_fault(
            "PYRAMID_STOP_RESTORE_REJECTED",
            f"restore stop {restore_req.client_order_id} returned status=rejected",
        )
        return False
    guard._synthetic_parent = True
    guard.child = _verify_normalized_stop_child(lane, restored, symbol=sym, exit_side=exit_side)
    guard.last_stop_replace_mono = time.monotonic()
    guard._reset_stop_attach_backoff()
    return True


def _pyramid_in_memory_preflight_reason(
    lane: AlpacaPaperLane,
    guard: Guard,
    *,
    session: str,
    minute_et: int,
    quote_price: Decimal | None = None,
    spread_bps: Decimal | None = None,
    macro_regime: int | None = None,
    conviction_score: Decimal | None = None,
    realized_vol_annual: Decimal | None = None,
    target_vol_annual: Decimal | None = None,
    stress_vix_level: Decimal | None = None,
    crash_detected: bool | None = None,
    already_realized_pnl_usd: Decimal | None = None,
    now_s: float | None = None,
    unprotected_shares_count: int = 0,
    entry_hold_held: bool = False,
    check_spread: bool = True,
) -> tuple[str | None, dict[str, Any]]:
    """Cheap in-memory pyramid eligibility check run BEFORE any DuckDB or broker REST reads."""
    sym = guard.symbol.strip().upper()
    if entry_hold_held:
        return "ENTRY_HOLD_ACTIVE", {}
    if unprotected_shares_count != 0:
        return "UNPROTECTED_SHARES_PRESENT", {}
    if session != "RTH":
        return "RTH_ONLY_FOR_PYRAMID", {}
    if minute_et >= conviction.DEFAULT_EOD_REGT_TRIM_MINUTE_ET:
        return "EOD_REGT_TRIM_WINDOW_NO_NEW_PYRAMID", {}
    if lane.margin_snapshot is None:
        return "MARGIN_SNAPSHOT_MISSING", {}
    if (
        guard.lock_tier < 1
        or guard.triggered
        or guard.reverse_flatten
        or guard.lifecycle_closed
        or guard.protection_fault_code
        or guard.regt_trim_target_qty is not None
    ):
        return "GUARD_NOT_ELIGIBLE_FOR_PYRAMID", {}
    now_mono = time.monotonic()
    if (
        now_mono - guard.last_pyramid_mono < STOP_REPLACE_MIN_INTERVAL_SECS
        or now_mono - guard.last_stop_replace_mono < STOP_REPLACE_MIN_INTERVAL_SECS
    ):
        return "PYRAMID_COOLDOWN_ACTIVE", {}
    if quote_price is not None and (not quote_price.is_finite() or quote_price <= Decimal("0")):
        return "INVALID_QUOTE_PRICE", {}

    eff_macro = macro_regime if macro_regime is not None else guard.macro_regime
    eff_conv = conviction_score if conviction_score is not None else guard.conviction_score
    eff_rvol = realized_vol_annual if realized_vol_annual is not None else guard.realized_vol_annual
    eff_tvol = target_vol_annual if target_vol_annual is not None else guard.target_vol_annual
    eff_vix = stress_vix_level if stress_vix_level is not None else guard.stress_vix_level
    eff_crash = guard.crash_detected if crash_detected is None else bool(crash_detected)
    eff_spread = spread_bps if spread_bps is not None else guard.spread_bps
    if eff_macro is None or eff_conv is None or eff_rvol is None:
        return "PYRAMID_METADATA_UNAVAILABLE", {}
    if eff_macro == -1:
        macro_literal: Literal[-1, 0, 1] = -1
    elif eff_macro == 0:
        macro_literal = 0
    elif eff_macro == 1:
        macro_literal = 1
    else:
        return "INVALID_MACRO_REGIME", {}

    is_proxy_sym, _, _ = conviction._lookup_proxy_leverage(sym, None)
    if is_proxy_sym:
        return "LEVERAGED_ETF_PYRAMID_FORBIDDEN", {}
    if guard.confidence_tier is not None and guard.confidence_tier != "DECISIVE_TIER_S":
        return "LOW_CONFIDENCE_PYRAMID_FORBIDDEN", {}
    if (
        guard.symbol_quality_tier is not None
        and guard.symbol_quality_tier != "TIER_1_MEGA_FLAGSHIP_LIQUID"
    ):
        return "NON_TIER1_PYRAMID_FORBIDDEN", {}
    sync_up = str(guard.mtf_sync_state or "").strip().upper()
    long_aligned = macro_literal == 1 or (
        macro_literal == 0 and sync_up in {"STRONG_LONG", "PULLBACK_LONG_DIP"}
    )
    short_aligned = macro_literal == -1 or (
        macro_literal == 0 and sync_up in {"STRONG_SHORT", "BOUNCE_SHORT_FADE"}
    )
    auto_dec = guard.auto_leverage_decision or (
        guard.strategy_assignment.opportunity_leverage
        if guard.strategy_assignment is not None
        else None
    )
    if auto_dec is not None and (
        auto_dec.tier in ("SCARCE_OR_LOW_CONFIDENCE", "DISARMED")
        or auto_dec.is_leveraged_or_inverse
        or (not auto_dec.arm_house_money_pyramid and not auto_dec.arm_rth_pyramid_on_open)
    ):
        return "AUTO_LEVERAGE_PYRAMID_DISARMED", {}
    if (
        eff_crash
        or (guard.side == "LONG" and not long_aligned)
        or (guard.side == "SHORT" and not short_aligned)
        or (eff_vix is not None and eff_vix >= Decimal("25"))
    ):
        return "REGIME_OR_STRESS_VETO", {}
    min_conv = (
        Decimal("85")
        if guard.confidence_tier is not None
        else conviction.MIN_PROXY_CONVICTION_SCORE
    )
    if eff_conv < min_conv:
        return "CONVICTION_BELOW_THRESHOLD", {}
    if eff_tvol / eff_rvol <= Decimal("1"):
        return "REALIZED_VOL_EXCEEDS_TARGET", {}
    if check_spread and eff_spread > conviction.DEFAULT_PYRAMID_MAX_SPREAD_BPS:
        return "SPREAD_ABOVE_ULTRA_LIQUID_LIMIT", {}

    if already_realized_pnl_usd is not None:
        eff_realized = already_realized_pnl_usd
    else:
        snap = lane.margin_snapshot
        realized_from_equity = min(Decimal("0"), snap.equity_usd - lane.start_equity)
        realized_from_breaker = min(
            Decimal("0"), getattr(lane.breaker, "realized_pnl", Decimal("0"))
        )
        eff_realized = min(realized_from_equity, realized_from_breaker)
    prior_loss_usd = max(Decimal("0"), -eff_realized)
    fuse_start_eq = getattr(lane.breaker, "start_equity", None) or lane.start_equity
    if not lane.breaker.allow_entry() or (
        fuse_start_eq > Decimal("0")
        and prior_loss_usd / fuse_start_eq >= risk.DAILY_DRAWDOWN_BREAKER_PCT
    ):
        return "DAILY_DRAWDOWN_FUSE_TRIPPED", {}

    if now_s is not None:
        with lane._budget_lock:
            has_entry_slot = _rate_budget_has_capacity(lane.rate_budget, now_s, is_exit=False)
        if not has_entry_slot:
            return "PROTECTIVE_EXIT_RATE_RESERVE_ONLY", {}

    return None, {
        "macro_literal": macro_literal,
        "eff_conv": eff_conv,
        "eff_rvol": eff_rvol,
        "eff_tvol": eff_tvol,
        "eff_vix": eff_vix,
        "eff_crash": eff_crash,
        "eff_spread": eff_spread,
        "eff_realized": eff_realized,
    }


def execute_house_money_pyramid_tranche(
    lane: AlpacaPaperLane,
    guard: Guard,
    *,
    session: str,
    now_utc: datetime,
    quote_price: Decimal,
    spread_bps: Decimal | None = None,
    macro_regime: int | None = None,
    conviction_score: Decimal | None = None,
    realized_vol_annual: Decimal | None = None,
    target_vol_annual: Decimal | None = None,
    stress_vix_level: Decimal | None = None,
    crash_detected: bool | None = None,
    already_realized_pnl_usd: Decimal | None = None,
    asset_policy: conviction.AssetMarginPolicy | None = None,
    asset_cache: MutableMapping[Any, conviction.AssetMarginPolicy] | None = None,
    evidence_dir: Path | None = None,
    manifest_dir: Path | None = None,
    entry_authority: EntryAuthority = "AUTONOMOUS",
    unprotected_shares_count: int = 0,
    entry_hold_held: bool = False,
) -> dict[str, Any]:
    """Execute a wash-trade-safe RTH house-money pyramid tranche with pooled monotonic stops.

    Enforces ``session == "RTH"``, ``minute_of_day_et < 950``, ``lock_tier >= 1``,
    ``unprotected_shares_count == 0``, ``STOP_REPLACE_MIN_INTERVAL_SECS`` cooldown,
    ``LIVE`` Tier-3 merit + opt-in + ``CAPITAL_LADDER`` caps (or ``OWNER_LINEAGE``),
    and ``conviction.evaluate_house_money_pyramid_tranche`` before executing:
    1. Cancel existing resting protective stop (abort cleanly if ``defer_cancels`` leaves it open).
    2. Submit IOC ``LimitOrderRequest`` via ``lane.broker_submit``.
    3. Read updated position, monotonically tighten ``guard.stop``, and immediately attach
       the pooled GTC ``StopOrderRequest`` (or restore the prior stop on any refusal/0-fill).
    """
    lane.assert_integrity()
    sym = guard.symbol.strip().upper()

    def _blocked(
        reason: str,
        *,
        plan: conviction.HouseMoneyPyramidPlan | None = None,
        touch_cooldown: bool = True,
    ) -> dict[str, Any]:
        if touch_cooldown:
            guard.last_pyramid_mono = time.monotonic()
        return {
            "ok": False,
            "allowed": False,
            "reason": reason,
            "symbol": sym,
            "plan": plan,
        }

    minute_et = _minute_of_day_et(now_utc)
    pre_reason, pre_ctx = _pyramid_in_memory_preflight_reason(
        lane,
        guard,
        session=session,
        minute_et=minute_et,
        quote_price=quote_price,
        spread_bps=spread_bps,
        macro_regime=macro_regime,
        conviction_score=conviction_score,
        realized_vol_annual=realized_vol_annual,
        target_vol_annual=target_vol_annual,
        stress_vix_level=stress_vix_level,
        crash_detected=crash_detected,
        already_realized_pnl_usd=already_realized_pnl_usd,
        now_s=now_utc.timestamp(),
        unprotected_shares_count=unprotected_shares_count,
        entry_hold_held=entry_hold_held,
        check_spread=True,
    )
    if pre_reason is not None:
        return _blocked(pre_reason, touch_cooldown=pre_reason != "PYRAMID_COOLDOWN_ACTIVE")

    mf_dir_fb = evidence_dir or manifest_dir or getattr(lane, "manifest_dir", None)
    fb_gate = evaluate_symbol_feedback_gate(mf_dir_fb, sym, lane_account=lane.account)
    if fb_gate.get("allowed") is not True:
        return _blocked("COMPOUNDING_BLEED_QUARANTINE")
    if not fb_gate.get("auto_leverage_allowed", True):
        return _blocked("COMPOUNDING_FEEDBACK_AUTO_LEVERAGE_DISABLED")

    margin_snapshot = lane.margin_snapshot
    if margin_snapshot is None:
        return _blocked("MARGIN_SNAPSHOT_MISSING")

    macro_literal: Literal[-1, 0, 1] = pre_ctx["macro_literal"]
    eff_conv: Decimal = pre_ctx["eff_conv"]
    eff_rvol: Decimal = pre_ctx["eff_rvol"]
    eff_tvol: Decimal = pre_ctx["eff_tvol"]
    eff_vix: Decimal | None = pre_ctx["eff_vix"]
    eff_crash: bool = pre_ctx["eff_crash"]
    eff_spread: Decimal = pre_ctx["eff_spread"]
    eff_realized: Decimal = pre_ctx["eff_realized"]

    authority: EntryAuthority = (
        entry_authority
        if entry_authority in {"OWNER_LINEAGE", "OPERATOR_CONFIRMED"}
        else "AUTONOMOUS"
    )
    leg_merit = False
    capital_step: dict[str, Any] | None = None
    if lane.environment == "LIVE":
        if authority == "AUTONOMOUS":
            ev_dir = evidence_dir or lane.manifest_dir
            mf_dir = manifest_dir or lane.manifest_dir
            leg = guard.side
            leg_merit, merit_detail = evaluate_live_tier3_leg_merit(
                ev_dir, mf_dir, leg, now_utc=now_utc
            )
            hold_reason = lane.entry_hold_reason("AUTONOMOUS_ENTRY", leg_merit=leg_merit)
            if hold_reason is not None:
                return _blocked(hold_reason)
            capital_step = _extract_valid_capital_step(merit_detail, leg)
            if capital_step is None:
                return _blocked("HOLD_LIVE_CAPITAL_STEP_INVALID")
        elif authority == "OPERATOR_CONFIRMED":
            if not is_live_auto_leverage_high_confidence_enabled():
                return _blocked("HOLD_LIVE_AUTO_LEVERAGE_DISABLED")
            hold_reason = lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY")
            if hold_reason is not None:
                return _blocked(hold_reason)
        else:
            hold_reason = lane.entry_hold_reason("OWNER_LINEAGE_ENTRY")
            if hold_reason is not None:
                return _blocked(hold_reason)

    broker = lane.trading_client
    try:
        pos = broker.get_open_position(sym)
    except APIError as exc:
        return _blocked(f"POSITION_UNREADABLE_HTTP_{exc.status_code}")
    parsed = _parse_position_for_adoption(pos)
    if parsed is None:
        return _blocked("POSITION_INVALID")
    _psym, pos_side, abs_qty, avg_entry_price, _curr_px = parsed
    if pos_side != guard.side:
        return _blocked("POSITION_SIDE_MISMATCH")
    existing_qty = int(abs_qty.to_integral_value(rounding=ROUND_FLOOR))
    if existing_qty < 1:
        return _blocked("NO_WHOLE_SHARES")

    open_orders = _read_open_orders(broker)
    if open_orders is None:
        return _blocked("OPEN_ORDERS_UNREADABLE")
    exit_side = "sell" if guard.side == "LONG" else "buy"
    working_exits = _exit_side_orders(open_orders, sym, exit_side)
    if any(
        str(getattr(order, "client_order_id", "") or "").startswith(_HARNESS_EXIT_PREFIX)
        for order in working_exits
    ):
        return _blocked("EXIT_IN_FLIGHT")
    if _pending_cancel_cover_stops(open_orders, sym, exit_side):
        return _blocked("STOP_CANCEL_DEFERRED")
    cover = [order for order in working_exits if _is_resting_cover_stop(order)]
    if any(
        _enum_text(getattr(order, "status", "")) in ("pending_replace", "pending_new")
        for order in cover
    ):
        return _blocked("STOP_REPLACE_IN_TRANSIT")
    cover_qty = sum((_order_remaining_qty(order) or Decimal("0") for order in cover), Decimal("0"))
    if cover_qty < Decimal(existing_qty):
        return _blocked("UNPROTECTED_SHARES_PRESENT")
    fixed_stops = [order for order in cover if _order_type_text(order) != _TRAILING_STOP_ORDER_TYPE]
    if len(cover) != 1 or len(fixed_stops) != 1:
        return _blocked("NO_SINGLE_FIXED_PROTECTIVE_STOP")
    stop_order = fixed_stops[0]

    if asset_policy is None:
        try:
            asset_policy = _get_or_fetch_asset_margin_policy(
                broker, sym, guard.side, asset_cache=asset_cache
            )
        except (APIError, OSError) as exc:
            return _blocked(f"ASSET_UNREADABLE_HTTP_{getattr(exc, 'status_code', 'IO')}")

    sa = guard.strategy_assignment
    g_cf = guard.catalyst_factor
    if g_cf is None and sa is not None:
        g_cf = sa.catalyst_factor
    if isinstance(g_cf, PrePlannedCatalystFactorV1) and g_cf.symbol not in (sym, "*"):
        if sa is not None and sa.source_symbol and g_cf.symbol == sa.source_symbol.strip().upper():
            g_cf = g_cf.model_copy(update={"symbol": sym})
        else:
            g_cf = None
    fuse_start_eq = getattr(lane.breaker, "start_equity", None) or lane.start_equity
    pyramid_req = conviction.HouseMoneyPyramidInput(
        symbol=sym,
        side=guard.side,
        session="RTH",
        equity_usd=margin_snapshot.equity_usd,
        start_equity_usd=fuse_start_eq,
        existing_qty=existing_qty,
        avg_entry_price=avg_entry_price,
        current_price=quote_price,
        current_stop_price=guard.stop,
        current_lock_tier=guard.lock_tier,
        unprotected_shares_count=unprotected_shares_count,
        already_realized_pnl_usd=eff_realized,
        macro_regime=macro_literal,
        crash_detected=eff_crash,
        stress_vix_level=eff_vix,
        research_conviction_score=eff_conv,
        target_vol_annual=eff_tvol,
        realized_vol_annual=eff_rvol,
        natr_pct=guard.natr,
        spread_bps=eff_spread,
        minute_of_day_et=minute_et,
        is_leveraged_or_inverse=asset_policy.is_leveraged_or_inverse,
        catalyst_factor=g_cf,
    )
    plan = conviction.evaluate_house_money_pyramid_tranche(
        pyramid_req,
        margin_snapshot=margin_snapshot,
        asset_policy=asset_policy,
        drawdown_breaker=lane.breaker,
        rate_budget=None,
        now_s=now_utc.timestamp(),
    )
    if not plan.allowed or plan.add_qty < 1:
        return _blocked(plan.blocked_reason or "PYRAMID_NOT_ALLOWED", plan=plan)

    add_qty = plan.add_qty
    auto_dec = guard.auto_leverage_decision or (
        guard.strategy_assignment.opportunity_leverage
        if guard.strategy_assignment is not None
        else None
    )
    if auto_dec is not None and quote_price > Decimal("0"):
        cap_mult = (
            auto_dec.rth_pyramid_target_mult
            if auto_dec.arm_rth_pyramid_on_open
            else auto_dec.max_permitted_leverage
        )
        if cap_mult <= Decimal("0"):
            return _blocked("AUTO_LEVERAGE_PYRAMID_DISARMED", plan=plan)
        max_total_by_auto = int(
            ((margin_snapshot.equity_usd * cap_mult) / quote_price).to_integral_value(
                rounding=ROUND_FLOOR
            )
        )
        add_qty = min(add_qty, max(0, max_total_by_auto - existing_qty))
        if add_qty < 1:
            return _blocked("AUTO_LEVERAGE_PYRAMID_CAPPED", plan=plan)
    if capital_step is not None:
        if capital_step["risk_qty_fraction"] is not None:
            add_qty = int(
                (Decimal(add_qty) * capital_step["risk_qty_fraction"]).to_integral_value(
                    rounding=ROUND_FLOOR
                )
            )
        if capital_step["max_qty"] is not None:
            add_qty = min(add_qty, max(0, capital_step["max_qty"] - existing_qty))
        if add_qty < 1:
            return _blocked("CAPITAL_LADDER_CAPPED", plan=plan)

    with lane._budget_lock:
        if not _rate_budget_has_capacity(lane.rate_budget, now_utc.timestamp(), is_exit=False):
            return _blocked("PROTECTIVE_EXIT_RATE_RESERVE_ONLY", plan=plan)
        can_cancel_and_reattach = lane.rate_budget.try_consume(now_utc.timestamp(), is_exit=True)
    if not can_cancel_and_reattach:
        return _blocked("PROTECTIVE_EXIT_RATE_RESERVE_EXHAUSTED", plan=plan)

    stop_side = OrderSide.SELL if guard.side == "LONG" else OrderSide.BUY
    try:
        lane.broker_cancel(stop_order.id)
    except APIError as exc:
        if exc.status_code == 422:
            return _blocked("STOP_CANCEL_DEFERRED_422", plan=plan)
        return _blocked(f"STOP_CANCEL_HTTP_{exc.status_code}", plan=plan)

    post_cancel_orders = _read_open_orders(broker)
    if post_cancel_orders is None:
        still_open = False
        try:
            pos_chk = broker.get_open_position(sym)
            avail_chk = _available_qty(pos_chk, long=guard.side == "LONG")
            if avail_chk is not None and avail_chk < Decimal(existing_qty):
                still_open = True
        except APIError:
            try:
                ord_chk = broker.get_order_by_id(stop_order.id)
                if _enum_text(getattr(ord_chk, "status", "")) not in TERMINAL:
                    still_open = True
            except APIError:
                still_open = False
        if still_open:
            return _blocked("STOP_CANCEL_DEFERRED", plan=plan)
        _restore_protective_stop_after_pyramid_abort(
            lane, guard, sym=sym, qty=existing_qty, stop_side=stop_side, exit_side=exit_side
        )
        return _blocked("STOP_CANCEL_READ_FAULT_RESTORED", plan=plan)
    if any(
        str(getattr(o, "symbol", "") or "").strip().upper() == sym
        and _enum_text(getattr(o, "side", "")) == exit_side
        and _enum_text(getattr(o, "status", "")) not in TERMINAL
        and (str(getattr(o, "id", "") or "") == str(stop_order.id) or _is_resting_cover_stop(o))
        for o in post_cancel_orders
    ):
        return _blocked("STOP_CANCEL_DEFERRED", plan=plan)

    with lane._budget_lock:
        can_submit_entry = lane.rate_budget.try_consume(now_utc.timestamp(), is_exit=False)
    if not can_submit_entry:
        _restore_protective_stop_after_pyramid_abort(
            lane, guard, sym=sym, qty=existing_qty, stop_side=stop_side, exit_side=exit_side
        )
        return _blocked("PROTECTIVE_EXIT_RATE_RESERVE_ONLY", plan=plan)

    limit_px = engine.compute_collared_entry_limit_price(
        quote_price, guard.side, RTH_ENTRY_COLLAR_PCT
    )
    add_cid = f"noesis-pyr-{guard._order_id_stem()}-{uuid4().hex[:8]}"
    add_req = LimitOrderRequest(
        symbol=sym,
        qty=add_qty,
        side=OrderSide.BUY if guard.side == "LONG" else OrderSide.SELL,
        limit_price=float(limit_px),
        time_in_force=TimeInForce.IOC,
        client_order_id=add_cid,
    )
    try:
        add_order = lane.submit_house_money_pyramid_entry(
            add_req, entry_authority=authority, leg_merit=leg_merit
        )
    except (APIError, PermissionError, ValueError) as exc:
        _restore_protective_stop_after_pyramid_abort(
            lane, guard, sym=sym, qty=existing_qty, stop_side=stop_side, exit_side=exit_side
        )
        code = getattr(exc, "status_code", None)
        reason = (
            f"PYRAMID_ENTRY_REFUSED_HTTP_{code}" if code is not None else "PYRAMID_ENTRY_REFUSED"
        )
        return _blocked(reason, plan=plan)
    except Exception:
        _restore_protective_stop_after_pyramid_abort(
            lane, guard, sym=sym, qty=existing_qty, stop_side=stop_side, exit_side=exit_side
        )
        raise

    try:
        updated_pos = broker.get_open_position(sym)
    except APIError:
        _restore_protective_stop_after_pyramid_abort(
            lane, guard, sym=sym, qty=existing_qty, stop_side=stop_side, exit_side=exit_side
        )
        return _blocked("PYRAMID_POSITION_UNREADABLE", plan=plan)

    updated_parsed = _parse_position_for_adoption(updated_pos)
    new_whole_qty = (
        int(updated_parsed[2].to_integral_value(rounding=ROUND_FLOOR))
        if updated_parsed is not None
        else existing_qty
    )
    new_avg_px = updated_parsed[3] if updated_parsed is not None else avg_entry_price

    if new_whole_qty <= existing_qty:
        _restore_protective_stop_after_pyramid_abort(
            lane, guard, sym=sym, qty=existing_qty, stop_side=stop_side, exit_side=exit_side
        )
        return _blocked("PYRAMID_IOC_UNFILLED", plan=plan)

    better = max if guard.side == "LONG" else min
    guard.stop = better(guard.stop, plan.pooled_stop_price)
    guard._synthetic_parent = True
    guard.parent = SimpleNamespace(
        id=str(getattr(guard.parent, "id", "") or guard.client_id),
        client_order_id=guard.client_id,
        symbol=sym,
        status=SimpleNamespace(value="filled"),
        filled_qty=str(new_whole_qty),
        filled_avg_price=str(new_avg_px),
        submitted_at=getattr(guard.parent, "submitted_at", None),
        filled_at=getattr(guard.parent, "filled_at", None),
    )
    guard.last_pyramid_mono = time.monotonic()
    guard.last_heartbeat_mono = guard.last_pyramid_mono
    guard.save()
    if lane.duckdb_path.is_file():
        with open_bounded_duckdb(lane.duckdb_path) as db:
            _ensure_entry_decisions_table(db)
            db.execute(
                "UPDATE paper_entry_decisions SET entry_qty=? "
                "WHERE client_order_id=? AND closed_at IS NULL",
                (new_whole_qty, guard.client_id),
            )
    lane.counters["house_money_pyramids"] = lane.counters.get("house_money_pyramids", 0) + 1
    lane.counters["pyramid_tranches_executed"] = (
        lane.counters.get("pyramid_tranches_executed", 0) + 1
    )
    lane.counters["orders_submitted"] = lane.counters.get("orders_submitted", 0) + 1

    pooled_stop_req = StopOrderRequest(
        symbol=sym,
        qty=new_whole_qty,
        side=stop_side,
        stop_price=float(guard.stop),
        time_in_force=TimeInForce.GTC,
        client_order_id=guard._next_stop_client_id(),
    )
    try:
        attached_stop = lane.broker_submit(pooled_stop_req, intent="PROTECTIVE")
    except APIError as exc:
        guard.child = None
        guard._note_protection_fault(f"PYRAMID_STOP_ATTACH_HTTP_{exc.status_code}", exc)
        return {
            "ok": False,
            "allowed": True,
            "reason": f"PYRAMID_STOP_ATTACH_HTTP_{exc.status_code}",
            "symbol": sym,
            "add_qty": new_whole_qty - existing_qty,
            "total_qty_after": new_whole_qty,
            "pooled_stop_price": str(guard.stop),
            "plan": plan,
        }
    if _enum_text(getattr(attached_stop, "status", "")) == "rejected":
        guard.child = None
        guard._note_protection_fault(
            "PYRAMID_STOP_ATTACH_REJECTED",
            f"pooled stop {pooled_stop_req.client_order_id} returned status=rejected",
        )
        return {
            "ok": False,
            "allowed": True,
            "reason": "PYRAMID_STOP_ATTACH_REJECTED",
            "symbol": sym,
            "add_qty": new_whole_qty - existing_qty,
            "total_qty_after": new_whole_qty,
            "pooled_stop_price": str(guard.stop),
            "plan": plan,
        }

    guard.child = _verify_normalized_stop_child(
        lane, attached_stop, symbol=sym, exit_side=exit_side
    )
    guard.last_stop_replace_mono = time.monotonic()
    guard._reset_stop_attach_backoff()
    add_oid = str(getattr(add_order, "id", "") or "")
    if add_oid:
        add_raw_st = getattr(add_order, "status", "submitted")
        add_st = str(getattr(add_raw_st, "value", add_raw_st) or "submitted")
        lane._record_order(
            (
                now_utc.isoformat(),
                lane.account,
                lane.profile["lane_id"],
                add_oid,
                sym,
                guard.side,
                float(new_whole_qty - existing_qty),
                "PYRAMID_IOC_LIMIT",
                float(limit_px),
                float(guard.stop),
                session,
                add_st,
                0.0,
            )
        )
    return {
        "ok": True,
        "allowed": True,
        "reason": "PYRAMID_EXECUTED",
        "symbol": sym,
        "add_qty": new_whole_qty - existing_qty,
        "total_qty_after": new_whole_qty,
        "pooled_stop_price": str(guard.stop),
        "requires_eod_regt_trim": Decimal(new_whole_qty) * quote_price
        > margin_snapshot.equity_usd * conviction.DEFAULT_REGT_OVERNIGHT_MULT,
        "plan": plan,
    }


def _symbol_has_owner_lineage(lane: AlpacaPaperLane, symbol: str) -> bool:
    """True iff ``symbol`` has a prior closed owner-opened or lineage lifecycle on ``lane``."""
    if not lane.duckdb_path.is_file():
        return False
    sym = symbol.strip().upper()
    try:
        with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                return False
            cols = {
                row[1]
                for row in db.execute("PRAGMA table_info('paper_entry_decisions')").fetchall()
            }
            if "entry_authority" not in cols:
                return False
            row = db.execute(
                "SELECT 1 FROM paper_entry_decisions WHERE symbol=? "
                "AND closed_at IS NOT NULL "
                "AND entry_authority IN ('OWNER_ADOPTED', 'OWNER_LINEAGE') "
                "AND (close_cause IS NULL OR NOT starts_with(close_cause, ?)) LIMIT 1",
                [sym, _ENTRY_REJECT_CAUSE_PREFIX],
            ).fetchone()
            return row is not None
    except duckdb.Error:
        return False


LIVE_PROMOTION_STATE_FILENAME = "live_promotion_state.json"
LIVE_PROMOTION_EVIDENCE_FILENAME = "live_promotion_live_evidence.json"


def _read_optional_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def evaluate_live_tier3_leg_merit(
    evidence_dir: Path,
    live_manifest_dir: Path,
    leg: str,
    *,
    now_utc: datetime | None = None,
    thresholds: live_merit.LivePromotionThresholds | None = None,
    persist_demotion: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Evaluate Key A per-leg paper merit & demotion latch via ``tier0_sota.live.merit``.

    Fail-closed on any missing, stale, or malformed evidence or promotion state. When a
    previously ``PROMOTED`` leg decays into ``DEMOTED``, the latched state is atomically
    persisted to ``live_manifest_dir / live_promotion_state.json``.
    """
    now = now_utc or datetime.now(UTC)
    state_path = live_manifest_dir / LIVE_PROMOTION_STATE_FILENAME
    live_ev_path = live_manifest_dir / LIVE_PROMOTION_EVIDENCE_FILENAME
    prior_state = _read_optional_json_object(state_path)
    live_evidence = _read_optional_json_object(live_ev_path)
    next_state, record = live_merit.evaluate_promotion_state_with_freshness(
        evidence_dir,
        prior_state=prior_state,
        live_evidence=live_evidence,
        now_utc=now,
        thresholds=thresholds,
    )
    has_merit = live_merit.live_entry_leg_merit(
        next_state, record, leg, now_utc=now, thresholds=thresholds
    )
    if persist_demotion and prior_state is not None:
        prior_leg_status = (
            prior_state.get("legs", {}).get(leg, {}).get("status")
            if isinstance(prior_state.get("legs"), dict)
            else None
        )
        next_leg_entry = next_state.get("legs", {}).get(leg, {})
        if (
            prior_leg_status == "PROMOTED"
            and next_leg_entry.get("status") == "DEMOTED"
            and live_manifest_dir.is_dir()
        ):

            def _write_demotion_locked(
                current_disk: dict[str, Any] | None,
            ) -> dict[str, Any] | None:
                if current_disk is None:
                    return next_state
                cur_legs = current_disk.get("legs")
                cur_leg = cur_legs.get(leg) if isinstance(cur_legs, dict) else None
                if (
                    isinstance(cur_leg, dict)
                    and cur_leg.get("status") == "DEMOTED"
                    and cur_leg.get("latched") is True
                ):
                    return None
                if current_disk == prior_state:
                    return next_state
                cur_live_ev = _read_optional_json_object(live_ev_path)
                cur_next, _ = live_merit.evaluate_promotion_state_with_freshness(
                    evidence_dir,
                    prior_state=current_disk,
                    live_evidence=cur_live_ev,
                    now_utc=now,
                    thresholds=thresholds,
                )
                return live_merit.merge_leg_demotion_state(
                    current_disk,
                    cur_next,
                    fallback_demoted_state=next_state,
                    target_leg=leg,
                    now_utc=now,
                )

            persisted = live_merit.persist_promotion_state_locked(
                state_path, _write_demotion_locked
            )
            if persisted is not None:
                next_state = persisted
    return has_merit, {
        "leg": leg,
        "merit": has_merit,
        "state": next_state,
        "record": record,
    }


def _pending_reverse_is_paper(candidate: PendingReverseCandidate) -> bool:
    return bool(vars(candidate).get("paper_only", True))


def _parse_position_for_adoption(
    pos: Any,
) -> tuple[str, risk.Side, Decimal, Decimal, Decimal] | None:
    sym = str(getattr(pos, "symbol", "") or "").strip().upper()
    if not sym:
        return None
    raw_qty = Decimal(str(getattr(pos, "qty", "0") or "0"))
    if not raw_qty.is_finite() or raw_qty == Decimal("0"):
        return None
    raw_side = str(getattr(pos, "side", "") or "").strip().lower()
    side: risk.Side = (
        "SHORT" if (raw_qty < Decimal("0") or raw_side in ("short", "sell")) else "LONG"
    )
    raw_entry = getattr(pos, "avg_entry_price", None) or getattr(pos, "current_price", None)
    if raw_entry in (None, "", "0", 0):
        return None
    entry_px = Decimal(str(raw_entry))
    if not entry_px.is_finite() or entry_px <= Decimal("0"):
        return None
    raw_curr = getattr(pos, "current_price", None)
    curr_px = entry_px
    if raw_curr not in (None, "", "0", 0):
        cand_curr = Decimal(str(raw_curr))
        if cand_curr.is_finite() and cand_curr > Decimal("0"):
            curr_px = cand_curr
    return sym, side, abs(raw_qty), entry_px, curr_px


def _adoption_ineligible_reason(pos: Any, broker: Any, abs_qty: Decimal) -> str | None:
    """Why a broker position cannot be put under a guard; ``None`` when it can (R5).

    Eligible: a US equity with at least one whole share whose asset is tradable. A field the
    position or the asset does not state never disqualifies it, and neither does an asset
    lookup that fails: an unguarded position is the worse outcome.
    """
    raw_class = getattr(pos, "asset_class", None)
    if raw_class is not None and _enum_text(raw_class) not in ("", "us_equity"):
        return "NOT_US_EQUITY"
    if abs_qty.to_integral_value(rounding=ROUND_FLOOR) < 1:
        return "FRACTIONAL_ONLY"
    get_asset = getattr(broker, "get_asset", None)
    if callable(get_asset):
        try:
            asset = get_asset(str(getattr(pos, "symbol", "") or "").strip().upper())
        except Exception:  # noqa: BLE001
            return None
        if getattr(asset, "tradable", True) is False:
            return "ASSET_NOT_TRADABLE"
    return None


def adopt_unmanaged_broker_positions(
    farm: PaperFarmCoordinator,
    guards: dict[str, Guard],
    *,
    positions: dict[str, dict[str, Any]] | None = None,
    session: str | None = None,
    movers_by_symbol: dict[str, dict[str, Any]] | None = None,
    calibration_trails: Mapping[str, float | Decimal] | None = None,
    now_utc: datetime | None = None,
    skipped: dict[str, dict[str, Any]] | None = None,
) -> list[Guard]:
    """Auto-adopt any unmanaged open position into 24/5 lossless trailing supervision.

    Needs broker truth only: ``movers_by_symbol`` refines the trailing width when the scanner
    knows the symbol and is optional. Each adoption starts a new lifecycle (its id ends the
    adoption's client order id). The whole-share part of the quantity is supervised; a
    fractional remainder is recorded on the guard. A position first seen under water anchors
    its stop at the price at which it was first seen (``adoption_anchor_price``, written once).
    In RTH the native stop is attached here; in every other session the stop-coverage
    reconciler (``ensure_native_protective_stops``) places the resting GTC stop.

    ``skipped`` receives ``"<account>:<symbol>" -> {"reason", "qty", "side"}`` for every
    position that is not eligible (not a US equity, no whole share, asset not tradable).
    """
    now = now_utc or datetime.now(UTC)
    active_session = session or engine.classify_us_equity_session_et(
        int(now.timestamp() * 1_000_000_000)
    )
    adopted: list[Guard] = []
    movers = movers_by_symbol or {}
    cal_trails = calibration_trails or {}

    for acct, lane in farm.lanes.items():
        lane.assert_integrity()
        broker = lane.trading_client
        if positions is not None and acct in positions:
            open_positions = list(positions[acct].values())
        else:
            open_positions = list(broker.get_all_positions() or ())
        lane_open_orders: list[Any] | None = None
        for pos in open_positions:
            parsed = _parse_position_for_adoption(pos)
            if parsed is None:
                continue
            sym, side, abs_qty, entry_px, curr_px = parsed
            if sym in guards:
                continue
            ineligible = _adoption_ineligible_reason(pos, broker, abs_qty)
            if ineligible is not None:
                if skipped is not None:
                    skipped[f"{acct}:{sym}"] = {
                        "reason": ineligible,
                        "qty": str(abs_qty),
                        "side": side,
                    }
                continue
            whole_qty = abs_qty.to_integral_value(rounding=ROUND_FLOOR)
            mover = movers.get(sym, {})
            raw_natr = mover.get("natr_pct")
            natr_d = Decimal("0.015")
            if raw_natr not in (None, "", 0) and not isinstance(raw_natr, bool):
                cand_natr = Decimal(str(raw_natr))
                if cand_natr.is_finite() and cand_natr > Decimal("0"):
                    natr_d = cand_natr
            raw_spread = mover.get("spread_bps")
            spread_d = Decimal("5") if active_session == "RTH" else Decimal("8")
            if raw_spread not in (None, "") and not isinstance(raw_spread, bool):
                cand_sp = Decimal(str(raw_spread))
                if cand_sp.is_finite() and cand_sp >= Decimal("0"):
                    spread_d = cand_sp
            default_arch = (
                "PREMARKET_EARLY_IGNITION"
                if active_session == "PRE_MARKET"
                else "EARLY_EP_MOMENTUM_BURST"
            )
            archetype = (
                str(mover.get("potential_category") or mover.get("archetype") or default_arch)
                .strip()
                .upper()
            )
            is_long = side == "LONG"
            better = max if is_long else min
            behind = (lambda a, b: a < b) if is_long else (lambda a, b: a > b)
            # Owner decision: a position first seen under water anchors its stop at the price
            # at which it is first seen, not at a fill price the market has already left. The
            # anchor then is the trailing reference for the life of this adoption.
            under_water = behind(curr_px, entry_px)
            anchor_px = curr_px if under_water else None
            ref_px = anchor_px if anchor_px is not None else entry_px
            trail_spec = engine.compute_non_noise_min_trail_spec(
                symbol=sym,
                entry_price=ref_px,
                side=side,
                session=active_session,
                natr_pct=natr_d,
                spread_bps=spread_d,
                archetype=archetype,
                venue_profile=lane.venue_profile,
            )
            cal_trail = _parse_calibrated_min_trailing_pct(
                mover.get("min_trailing_pct")
            ) or _parse_calibrated_min_trailing_pct(cal_trails.get(sym))
            eff_nn_pct: Decimal = (
                compute_symbol_min_trailing_pct(
                    price=ref_px,
                    natr_pct=natr_d,
                    session=active_session,
                    spread_bps=spread_d,
                    calibrated_min_trailing_pct=cal_trail,
                    symbol=sym,
                    side=side,
                    archetype=archetype,
                    venue_profile=lane.venue_profile,
                )
                if cal_trail is not None
                else trail_spec["non_noise_min_trail_pct"]
            )
            initial_stop: Decimal = trail_spec["initial_stop_price"]
            peak_px = better(ref_px, curr_px)
            active_stop = initial_stop
            lock_tier = 0
            fast_sell_armed = False
            peak_reverse_armed = False
            sched_name, sp_map = engine.select_pooled_trailing_schedule(natr_d)
            prof = engine.get_session_protection_profile(active_session, sp_map)
            adopt_mf_dir = getattr(lane, "manifest_dir", None) or lane.duckdb_path.parent
            eff_be_trigger, session_be_floor, _ = _resolve_be_activation_excursion_and_floor(
                adopt_mf_dir,
                entry_px=ref_px,
                initial_stop=initial_stop,
                side=side,
                session=active_session,
                default_be_trigger_pct=trail_spec["adaptive_breakeven_trigger_pct"],
            )
            fav_gain = (peak_px - ref_px) if is_long else (ref_px - peak_px)
            fav_gain_pct = fav_gain / ref_px
            if fav_gain_pct >= eff_be_trigger:
                fast_sell_armed = True
                prog_stop, lock_tier, _ = engine.compute_progressive_trailing_stop(
                    entry_price=ref_px,
                    side=side,
                    favorable_extreme=peak_px,
                    current_stop=initial_stop,
                    initial_stop=initial_stop,
                    natr_pct=natr_d,
                    profile=prof,
                    breakeven_trigger_override=eff_be_trigger,
                )
                nn_raw = max(
                    risk.TICK_SUB_DOLLAR,
                    peak_px * (Decimal("1") - eff_nn_pct if is_long else Decimal("1") + eff_nn_pct),
                )
                nn_stop = risk.quantize_rule_612(nn_raw, side=side, is_stop=True)
                cand_stop = better(prog_stop, nn_stop) if behind(nn_stop, peak_px) else prog_stop
                if session_be_floor is not None and behind(session_be_floor, peak_px):
                    cand_stop = better(cand_stop, session_be_floor)
                if behind(cand_stop, curr_px):
                    active_stop = better(initial_stop, cand_stop)
            if fav_gain_pct >= trail_spec["peak_climax_reverse_trigger_pct"]:
                peak_reverse_armed = True

            # A new lifecycle per adoption: the id ends the adoption id and so is part of every
            # stop and exit client order id of this guard. Nothing is recycled when the same
            # symbol is held again later, even at the same average price.
            lifecycle_id = uuid4().hex[:12]
            cid = f"adopted-{acct.lower()}-{sym.lower()}-{lifecycle_id}"

            # The ledger row comes first: the anchor is on record before any order is sent.
            lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
            with open_bounded_duckdb(lane.duckdb_path) as db:
                _ensure_entry_decisions_table(db)
                db.execute(
                    "INSERT INTO paper_entry_decisions "
                    "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
                    "annual_rate,prior_close,initial_stop,natr_pct,active_stop,exit_triggered,"
                    "adopted_external,entry_authority,entry_qty,adoption_anchor_price) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        cid,
                        sym,
                        side,
                        entry_px,
                        curr_px,
                        active_session,
                        _ADOPTED_EXTERNAL_ORIGIN,
                        Decimal("0"),
                        None,
                        initial_stop,
                        natr_d,
                        active_stop,
                        False,
                        True,
                        _OWNER_ADOPTED_AUTHORITY,
                        whole_qty,
                        anchor_px,
                    ),
                )
            if active_session != "RTH":
                stop_limit_px = engine.compute_collared_limit_price(
                    active_stop, side, trail_spec["limit_collar_pct"]
                )
                supervision = ExtendedHoursStopSupervision(
                    ts_utc=now.isoformat(),
                    account=lane.account,
                    lane_id=lane.profile["lane_id"],
                    broker_order_id=cid,
                    symbol=sym,
                    side=side,
                    qty=max(1, int(whole_qty)),
                    session=active_session,
                    protective_stop_mode="COLLARED_STOP_LIMIT_SUPERVISED",
                    ref_price=ref_px,
                    stop_price=active_stop,
                    stop_limit_price=stop_limit_px,
                    collar_bps=trail_spec["collar_bps"],
                    max_loss_pct=trail_spec["initial_max_loss_pct"],
                    status="ARMED",
                )
                lane.supervised_stops[cid] = supervision
                persist_supervised_stop_duckdb(lane.duckdb_path, supervision)
                lane.counters["extended_hours_protected"] = (
                    lane.counters.get("extended_hours_protected", 0) + 1
                )
            farm.symbol_lock.try_claim(sym, acct)
            lane.counters["adopted_external"] = lane.counters.get("adopted_external", 0) + 1
            parent_stub = SimpleNamespace(
                id=cid,
                client_order_id=cid,
                symbol=sym,
                status=SimpleNamespace(value="filled"),
                filled_qty=str(abs_qty),
                filled_avg_price=str(entry_px),
                legs=[],
                submitted_at=now,
            )
            guard = Guard(
                lane=lane,
                client_id=cid,
                symbol=sym,
                side=side,
                initial=initial_stop,
                stop=active_stop,
                natr=natr_d,
                entered_session=active_session,
                triggered=False,
                parent=parent_stub,
                child=None,
                lock_tier=lock_tier,
                trailing_schedule=sched_name,
                adopted_external=True,
                non_noise_min_trail_pct=eff_nn_pct,
                execution_mechanism=str(trail_spec["execution_mechanism"]),
                peak_favorable_px=peak_px,
                fast_sell_armed=fast_sell_armed,
                peak_reverse_armed=peak_reverse_armed,
                archetype=archetype,
                spread_bps=spread_d,
                calibrated_min_trailing_pct=cal_trail,
                _synthetic_parent=True,
                lifecycle_id=lifecycle_id,
                adoption_anchor_price=anchor_px,
                fractional_remainder=abs_qty - whole_qty,
                entry_authority="OWNER_LINEAGE",
            )
            guards[sym] = guard
            adopted.append(guard)
            if active_session == "RTH":
                # Native stop now: an existing resting stop is tracked and topped up, a missing
                # one attached. A refusal is counted and leaves the guard tick-supervised.
                if lane_open_orders is None:
                    lane_open_orders = _read_open_orders(broker) or []
                guard._observe_open_orders_provenance(lane_open_orders)
                _ensure_guard_stop_coverage(
                    lane,
                    guard,
                    position_qty=abs_qty,
                    qty_available=_available_qty(pos, long=is_long),
                    current_price=runner._positive_decimal(getattr(pos, "current_price", None)),
                    open_orders=lane_open_orders,
                    session=active_session,
                    now_utc=now,
                    fault_counter="adoption_stop_attach_faults",
                )
                if guard.child is not None:
                    guard._observe_order_provenance(guard.child)
                    parent_stub.legs = [guard.child]
    return adopted


def _merge_guard_runtime_state(guard: Guard, prev: Guard | None) -> Guard:
    """Preserve monotonic in-memory trailing/reverse state across supervisor refreshes."""
    if prev is None or prev.client_id != guard.client_id or prev.side != guard.side:
        return guard
    better = max if guard.side == "LONG" else min
    guard.stop = better(guard.stop, prev.stop)
    guard.lock_tier = max(int(guard.lock_tier), int(prev.lock_tier))
    if prev.peak_favorable_px > Decimal("0"):
        guard.peak_favorable_px = (
            better(guard.peak_favorable_px, prev.peak_favorable_px)
            if guard.peak_favorable_px > Decimal("0")
            else prev.peak_favorable_px
        )
    guard.fast_sell_armed = bool(guard.fast_sell_armed or prev.fast_sell_armed)
    if not guard.trigger_cause and prev.trigger_cause:
        guard.trigger_cause = prev.trigger_cause
    guard.gain_protect_counted = bool(guard.gain_protect_counted or prev.gain_protect_counted)
    guard.peak_reverse_armed = bool(guard.peak_reverse_armed or prev.peak_reverse_armed)
    guard.reverse_flatten = bool(guard.reverse_flatten or prev.reverse_flatten)
    if guard.reverse_candidate is None and prev.reverse_candidate is not None:
        guard.reverse_candidate = dict(prev.reverse_candidate)
    if guard.reconcile_reverse_decision is None and prev.reconcile_reverse_decision is not None:
        guard.reconcile_reverse_decision = dict(prev.reconcile_reverse_decision)
    if guard.reconcile_context is None and prev.reconcile_context is not None:
        guard.reconcile_context = dict(prev.reconcile_context)
    if guard.reentry_eligible_after_utc is None and prev.reentry_eligible_after_utc is not None:
        guard.reentry_eligible_after_utc = prev.reentry_eligible_after_utc
    guard.last_exit_check = max(guard.last_exit_check, prev.last_exit_check)
    guard.last_exit_submit_mono = max(guard.last_exit_submit_mono, prev.last_exit_submit_mono)
    guard.exit_repeg_count = max(int(guard.exit_repeg_count), int(prev.exit_repeg_count))
    if guard.last_exit_repeg_reason is None and prev.last_exit_repeg_reason is not None:
        guard.last_exit_repeg_reason = prev.last_exit_repeg_reason
    if guard.calibrated_min_trailing_pct is None and prev.calibrated_min_trailing_pct is not None:
        guard.calibrated_min_trailing_pct = prev.calibrated_min_trailing_pct
        ref_px = guard._reference_entry_price() or guard.initial
        if ref_px > Decimal("0"):
            guard.non_noise_min_trail_pct = guard._effective_non_noise_min_trail_pct(
                guard.entered_session, ref_px, guard._trail_spec(guard.entered_session, ref_px)
            )
    # Same lifecycle (same client id): the anchor, the ladder position and the fault state
    # survive a rebuild, so a bounded ladder cannot start over on every reconcile.
    if guard.adoption_anchor_price is None:
        guard.adoption_anchor_price = prev.adoption_anchor_price
    if guard.confidence_tier is None and prev.confidence_tier is not None:
        guard.confidence_tier = prev.confidence_tier
    if guard.symbol_quality_tier is None and prev.symbol_quality_tier is not None:
        guard.symbol_quality_tier = prev.symbol_quality_tier
    if guard.decisive_confidence_score is None and prev.decisive_confidence_score is not None:
        guard.decisive_confidence_score = prev.decisive_confidence_score
    if guard.mtf_sync_state is None and prev.mtf_sync_state is not None:
        guard.mtf_sync_state = prev.mtf_sync_state
    guard.early_stage_opportunity = bool(
        guard.early_stage_opportunity or prev.early_stage_opportunity
    )
    if guard.entry_authority == "AUTONOMOUS" and prev.entry_authority != "AUTONOMOUS":
        guard.entry_authority = prev.entry_authority
    if prev._synthetic_parent and not guard._synthetic_parent:
        guard._synthetic_parent = True
        guard.parent = prev.parent
        guard.fractional_remainder = prev.fractional_remainder
        if prev.child is not None:
            guard.child = prev.child
    elif guard._synthetic_parent and guard.child is None and prev.child is not None:
        # The open-order list did not show the stop this guard was tracking. Keep it: the
        # stop-coverage reconciler asks for it by id before it sends another.
        guard.child = prev.child
    if guard.regt_trim_target_qty is None and prev.regt_trim_target_qty is not None:
        guard.regt_trim_target_qty = prev.regt_trim_target_qty
    if (
        guard.regt_trim_reserved_exit_ts is None
        and prev.regt_trim_reserved_exit_ts is not None
        and (
            guard.regt_trim_target_qty is not None
            or _has_active_regt_reserved_exit(prev, time.time())
        )
    ):
        guard.regt_trim_reserved_exit_ts = prev.regt_trim_reserved_exit_ts
    guard.last_pyramid_mono = max(guard.last_pyramid_mono, prev.last_pyramid_mono)
    if guard.macro_regime is None and prev.macro_regime is not None:
        guard.macro_regime = prev.macro_regime
    if guard.stress_vix_level is None and prev.stress_vix_level is not None:
        guard.stress_vix_level = prev.stress_vix_level
    guard.crash_detected = bool(guard.crash_detected or prev.crash_detected)
    if guard.conviction_score is None and prev.conviction_score is not None:
        guard.conviction_score = prev.conviction_score
    if guard.realized_vol_annual is None and prev.realized_vol_annual is not None:
        guard.realized_vol_annual = prev.realized_vol_annual
    if prev.target_vol_annual != Decimal("0.20") and guard.target_vol_annual == Decimal("0.20"):
        guard.target_vol_annual = prev.target_vol_annual
    if prev.spread_bps != Decimal("5") and guard.spread_bps == Decimal("5"):
        guard.spread_bps = prev.spread_bps
    if guard.catalyst_factor is None and prev.catalyst_factor is not None:
        guard.catalyst_factor = prev.catalyst_factor
    if guard.catalyst_trailing_mult is None and prev.catalyst_trailing_mult is not None:
        guard.catalyst_trailing_mult = prev.catalyst_trailing_mult
        if guard.strategy_assignment is None:
            ref_px = guard._reference_entry_price() or guard.initial
            if ref_px > Decimal("0"):
                guard.non_noise_min_trail_pct = guard._effective_non_noise_min_trail_pct(
                    guard.entered_session,
                    ref_px,
                    guard._trail_spec(guard.entered_session, ref_px),
                )
    if not guard.catalyst_event_ids and prev.catalyst_event_ids:
        guard.catalyst_event_ids = prev.catalyst_event_ids
    guard.protection_fault_code = prev.protection_fault_code
    guard.protection_fault_count = int(prev.protection_fault_count)
    guard.exit_refusal_count = int(prev.exit_refusal_count)
    guard.next_exit_attempt_mono = prev.next_exit_attempt_mono
    guard.stop_attach_fault_count = int(prev.stop_attach_fault_count)
    guard.next_stop_attach_mono = prev.next_stop_attach_mono
    guard.native_stop_waiting_for_price = prev.native_stop_waiting_for_price
    guard.native_stop_crossed_price_backoff = prev.native_stop_crossed_price_backoff
    guard.last_stop_replace_mono = prev.last_stop_replace_mono
    guard.own_replace_id = guard.own_replace_id or prev.own_replace_id
    guard.fallback_fill_unresolved_reads = int(prev.fallback_fill_unresolved_reads)
    guard.seen_fallback_fill_keys = dict(prev.seen_fallback_fill_keys)
    guard.seen_breach_replacement_pairs = dict(prev.seen_breach_replacement_pairs)
    guard.breach_speculative_probe_timestamps = list(prev.breach_speculative_probe_timestamps)
    guard.child_fill_event_lineage_ids = dict(prev.child_fill_event_lineage_ids)
    guard.breach_reconcile_verified_child_id = prev.breach_reconcile_verified_child_id
    guard.breach_reconcile_checked_child_id = prev.breach_reconcile_checked_child_id
    guard.breach_reconcile_allowed_attempts = int(prev.breach_reconcile_allowed_attempts)
    guard.breach_reconcile_candidate_sources = dict(prev.breach_reconcile_candidate_sources)
    cur_child_id = str(getattr(guard.child, "id", "") or "") if guard.child is not None else ""
    if prev.unverified_child_id is not None and cur_child_id == prev.unverified_child_id:
        # R16 P1-1: A rebuild that keeps the same stop (kept from the last guard, or listed
        # again by a page that may be stale) has not read it. Its uncertainty survives until a
        # by-ID read settles it, so a cached working status never stands in for cover.
        guard.unverified_child_id = prev.unverified_child_id
        guard.unverified_child_read_mono = prev.unverified_child_read_mono
    cur_child_status = (
        _enum_text(getattr(guard.child, "status", "")) if guard.child is not None else ""
    )
    cur_child_replaces = (
        str(getattr(guard.child, "replaces", "") or "") if guard.child is not None else ""
    )
    lineage_match = bool(
        cur_child_id
        and (
            cur_child_id in prev.child_fill_event_lineage_ids
            or (cur_child_replaces and cur_child_replaces in prev.child_fill_event_lineage_ids)
        )
    )
    cand_matched = bool(
        cur_child_id
        and (
            cur_child_id in prev.breach_reconcile_candidate_sources
            or any(
                meta[0] and meta[0] == cur_child_id
                for meta in prev.breach_reconcile_candidate_sources.values()
            )
        )
    )
    fill_direct_match = bool(
        cur_child_id
        and prev.child_fill_event_id is not None
        and cur_child_id == prev.child_fill_event_id
    )
    fill_source_match = bool(
        cur_child_id
        and prev.child_fill_event_id is not None
        and cur_child_id in {prev.child_fill_event_source_id, prev.child_fill_event_replaces}
    )
    fill_replaces_match = bool(
        cur_child_replaces
        and prev.child_fill_event_id is not None
        and cur_child_replaces
        in {
            prev.child_fill_event_id,
            prev.child_fill_event_source_id,
            prev.child_fill_event_replaces,
        }
    )
    fill_lineage_match = bool(prev.child_fill_event_id is not None and lineage_match)
    breach_direct_match = bool(
        cur_child_id
        and prev.breach_reconcile_unlinked_child_id is not None
        and cur_child_id == prev.breach_reconcile_unlinked_child_id
    )
    breach_successor_match = bool(
        cur_child_id
        and prev.breach_reconcile_unlinked_child_id is not None
        and (
            cur_child_replaces == prev.breach_reconcile_unlinked_child_id
            or lineage_match
            or cand_matched
            or fill_source_match
            or fill_replaces_match
        )
    )
    if (
        guard.child is not None
        and prev.breach_reconcile_unlinked_child_id is not None
        and (breach_direct_match or breach_successor_match)
        and cur_child_status in {"new", "accepted"}
    ):
        guard.breach_reconcile_unlinked_child_id = cur_child_id
        guard._record_child_fill_lineage(cur_child_id, cur_child_replaces)
        if breach_direct_match:
            guard.breach_reconcile_attempts = int(prev.breach_reconcile_attempts)
        else:
            guard.breach_reconcile_attempts = 0
            guard.breach_reconcile_allowed_attempts = _BREACH_UNRESOLVED_FILL_MAX_CHECKS
    if (
        not (prev.deferred_breach_stop_gone or prev.deferred_breach_owner_pending)
        and guard.child is not None
        and prev.deferred_breach_child_id is not None
        and cur_child_status in {"new", "accepted", "partially_filled", "filled"}
        and (
            cur_child_id == prev.deferred_breach_child_id
            or cur_child_replaces == prev.deferred_breach_child_id
            or lineage_match
            or fill_source_match
            or fill_replaces_match
            or cand_matched
        )
    ):
        # R10 P1-7 / P1-3 / R11 F1: Carry sole-breach deferral across warm rebuilds even when the
        # broker's same-lifecycle child is partially_filled/filled, advanced, or regressed.
        guard.deferred_breach_child_id = cur_child_id
        guard.deferred_breach_ts = prev.deferred_breach_ts
        guard.deferred_breach_price = prev.deferred_breach_price
        guard.deferred_breach_position_qty = prev.deferred_breach_position_qty
    elif (
        prev.deferred_breach_stop_gone or prev.deferred_breach_owner_pending
    ) and prev.deferred_breach_child_id is not None:
        # R14 P1-4: A breach whose stop ended with shares past it stays latched for the next print.
        # R17: one whose ended stop is still unconfirmed stays pending, with its read pacing.
        guard.deferred_breach_child_id = prev.deferred_breach_child_id
        guard.deferred_breach_ts = prev.deferred_breach_ts
        guard.deferred_breach_price = prev.deferred_breach_price
        guard.deferred_breach_position_qty = prev.deferred_breach_position_qty
        guard.deferred_breach_stop_gone = prev.deferred_breach_stop_gone
        guard.deferred_breach_owner_pending = prev.deferred_breach_owner_pending
        guard.deferred_owner_read_mono = prev.deferred_owner_read_mono
        guard.deferred_owner_fill_confirmed = prev.deferred_owner_fill_confirmed
        guard.deferred_residual_exit = prev.deferred_residual_exit
        guard.deferred_residual_breach_id = prev.deferred_residual_breach_id
        guard.deferred_residual_breach_price = prev.deferred_residual_breach_price
        guard.deferred_residual_allow_nonstop_release = prev.deferred_residual_allow_nonstop_release
        guard.deferred_full_cover_observed = prev.deferred_full_cover_observed
    elif prev.deferred_residual_exit and guard.triggered:
        guard.deferred_residual_exit = True
        guard.deferred_residual_breach_id = prev.deferred_residual_breach_id
        guard.deferred_residual_breach_price = prev.deferred_residual_breach_price
        guard.deferred_residual_allow_nonstop_release = prev.deferred_residual_allow_nonstop_release
        guard.deferred_full_cover_observed = prev.deferred_full_cover_observed
        guard.deferred_breach_ts = prev.deferred_breach_ts
        guard.deferred_breach_position_qty = prev.deferred_breach_position_qty
    if (
        guard.deferred_breach_child_id is not None
        or guard.deferred_residual_exit
        or prev.deferred_late_own_fill_confirmed
        or prev.crossed_stop_cover_shortfall
    ):
        guard.deferred_lineage_filled = dict(prev.deferred_lineage_filled)
        guard.deferred_breach_mono = prev.deferred_breach_mono
        guard.deferred_breach_broker_ts = prev.deferred_breach_broker_ts
        guard.deferred_owner_notice_ts = prev.deferred_owner_notice_ts
        guard.deferred_owner_held_hint = prev.deferred_owner_held_hint
        guard.deferred_activity_cursor = prev.deferred_activity_cursor
        guard.deferred_late_own_fill_confirmed = prev.deferred_late_own_fill_confirmed
        guard.deferred_late_fill_source_id = prev.deferred_late_fill_source_id
        guard.deferred_late_fill_notice_ts = prev.deferred_late_fill_notice_ts
        guard.crossed_stop_cover_shortfall = prev.crossed_stop_cover_shortfall
        guard.partial_cover_check_mono = prev.partial_cover_check_mono
    if (
        guard.child is not None
        and prev.child_fill_event_id is not None
        and (fill_direct_match or fill_source_match or fill_replaces_match or fill_lineage_match)
        and cur_child_status in {"new", "accepted"}
    ):
        # R10 P1-3 / R11 F1: Retain pending fill tracking when warm restore advances to successor C
        # OR regresses back to a proven ancestor A in child_fill_event_lineage_ids.
        guard.child_fill_event_id = cur_child_id
        guard.child_fill_event_source_id = prev.child_fill_event_source_id
        guard.child_fill_event_replaces = prev.child_fill_event_replaces
        guard.child_fill_event_execution_id = prev.child_fill_event_execution_id
        guard.child_fill_event_ts = prev.child_fill_event_ts
        guard.child_fill_event_filled_qty = prev.child_fill_event_filled_qty
        guard.child_fill_event_position_dropped = bool(prev.child_fill_event_position_dropped)
        guard.child_fill_event_terminal = prev.child_fill_event_terminal
        guard.child_fill_event_post_qty = prev.child_fill_event_post_qty
        guard.child_fill_event_post_remaining = prev.child_fill_event_post_remaining
        guard._record_child_fill_lineage(cur_child_id, cur_child_replaces)
        if fill_source_match:
            guard.child_fill_event_confirmed_chain = True
            guard.child_fill_event_chain_depth = 0
            guard.child_fill_event_attempts = 0
        else:
            guard.child_fill_event_chain_depth = int(prev.child_fill_event_chain_depth)
            guard.child_fill_event_attempts = prev.child_fill_event_attempts
            guard.child_fill_event_confirmed_chain = prev.child_fill_event_confirmed_chain
    elif (
        guard.child is not None
        and cur_child_id
        and cur_child_status in {"new", "accepted"}
        and cand_matched
    ):
        guard._promote_breach_candidate_if_matched(cur_child_id)
    # Data-plane and regime-flip state belongs to the lifecycle, not to one guard object.
    guard.last_trade_ts = prev.last_trade_ts
    guard.last_price = prev.last_price
    guard.last_price_mono = prev.last_price_mono
    guard.last_price_source = prev.last_price_source
    guard.elected_stop_order_ids = set(prev.elected_stop_order_ids)
    guard.last_stop_classifications = list(prev.last_stop_classifications)
    merged_corroborated = dict(prev.corroborated_working_stops)
    for oid, rec in guard.corroborated_working_stops.items():
        prev_rec = merged_corroborated.get(oid)
        if prev_rec is None:
            merged_corroborated[oid] = rec
        elif prev_rec.terminal or rec.terminal:
            merged_corroborated[oid] = replace(
                rec,
                filled_qty=max(prev_rec.filled_qty, rec.filled_qty),
                remaining_qty=Decimal("0"),
                replaced_by=rec.replaced_by or prev_rec.replaced_by,
                terminal=True,
            )
        else:
            eff_filled = max(prev_rec.filled_qty, rec.filled_qty)
            eff_rem = max(Decimal("0"), min(prev_rec.qty, rec.qty) - eff_filled)
            merged_corroborated[oid] = replace(
                rec,
                filled_qty=eff_filled,
                remaining_qty=eff_rem,
                replaced_by=rec.replaced_by or prev_rec.replaced_by,
                terminal=eff_rem <= Decimal("0"),
            )
    guard.corroborated_working_stops = merged_corroborated
    guard.terminal_stop_order_ids = set(prev.terminal_stop_order_ids) | set(
        guard.terminal_stop_order_ids
    )
    guard.superseded_stop_order_ids = set(prev.superseded_stop_order_ids) | set(
        guard.superseded_stop_order_ids
    )
    guard.seen_stop_fill_execution_ids = dict(prev.seen_stop_fill_execution_ids) | dict(
        guard.seen_stop_fill_execution_ids
    )
    guard.supervised_since_mono = prev.supervised_since_mono
    guard.last_heartbeat_mono = max(guard.last_heartbeat_mono, prev.last_heartbeat_mono)
    guard.regime_flip_generations = int(prev.regime_flip_generations)
    guard.regime_flip_since = prev.regime_flip_since
    guard.regime_flip_flatten = bool(prev.regime_flip_flatten)
    guard.trigger_cause = prev.trigger_cause
    if not guard.entry_origin and prev.entry_origin:
        guard.entry_origin = prev.entry_origin
    guard.adverse_below_entry_ticks = max(
        int(guard.adverse_below_entry_ticks), int(prev.adverse_below_entry_ticks)
    )
    if guard.adverse_macro_regime is None:
        guard.adverse_macro_regime = prev.adverse_macro_regime
    guard.adverse_below_entry_cut = bool(
        guard.adverse_below_entry_cut or prev.adverse_below_entry_cut
    )
    if guard.adverse_cut_trigger_px is None:
        guard.adverse_cut_trigger_px = prev.adverse_cut_trigger_px
    if guard.adverse_cut_mode is None and prev.adverse_cut_mode is not None:
        guard.adverse_cut_mode = prev.adverse_cut_mode
        guard.adverse_cut_tolerance_bps = prev.adverse_cut_tolerance_bps
        guard.adverse_cut_entry_px = prev.adverse_cut_entry_px
        guard.adverse_cut_excursion_bps = prev.adverse_cut_excursion_bps
        guard.adverse_cut_elapsed_secs = prev.adverse_cut_elapsed_secs
    if guard.nbbo_quote is None:
        guard.nbbo_quote = prev.nbbo_quote
    return guard


def _close_flipped_lifecycle(
    lane: AlpacaPaperLane,
    cid: str,
    symbol: str,
    ledger_side: str,
    *,
    child: Any,
    open_orders: list[Any] | None,
    parent: Any = None,
) -> None:
    """The broker holds the other side of a managed symbol: end the old-side lifecycle.

    Its resting stops would now add to the position instead of closing it, so the stop the
    guard tracked and every stop this harness placed on the old exit side are cancelled (and a
    still-working entry order, so that it fills no further); the ledger row is closed. Adoption
    then builds a guard for the side the broker really holds.
    """
    old_exit_side = "sell" if ledger_side == "LONG" else "buy"
    stale_ids: dict[str, Any] = {}
    if parent is not None and _enum_text(getattr(parent, "status", "")) in _WORKING_ORDER_STATUSES:
        stale_ids[str(getattr(parent, "id", "") or "")] = parent.id
    if child is not None and _enum_text(getattr(child, "status", "")) in (
        _WORKING_ORDER_STATUSES | {"held"}
    ):
        stale_ids[str(getattr(child, "id", "") or "")] = child.id
    for order in _exit_side_orders(open_orders or (), symbol, old_exit_side):
        if _is_harness_stop(order):
            stale_ids[str(getattr(order, "id", "") or "")] = order.id
    for order_id in stale_ids.values():
        try:
            lane.broker_cancel(order_id)
        except APIError as exc:
            if exc.status_code not in (404, 422):
                raise
    with open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET closed_at=current_timestamp, "
            "close_cause=coalesce(close_cause, ?) WHERE client_order_id=?",
            ["SIDE_FLIP_REBUILD", cid],
        )
    lane.counters["side_flip_rebuilds"] = lane.counters.get("side_flip_rebuilds", 0) + 1
    LOG.warning(
        "Position side of %s on %s flipped against ledger side %s; lifecycle %s closed",
        symbol,
        lane.account,
        ledger_side,
        cid,
    )


def _close_flat_entry_decision(
    lane: AlpacaPaperLane,
    *,
    sym: str,
    cid: str,
    prev_map: Mapping[str, Guard],
) -> None:
    """Close flat entry decision in DuckDB while preserving trigger cause & active stop."""
    prev_guard_row = prev_map.get(sym)
    same_cid_prev = prev_guard_row is not None and prev_guard_row.client_id == cid
    prev_cause = (
        prev_guard_row.trigger_cause
        if same_cid_prev and prev_guard_row.trigger_cause
        else "NATIVE_STOP_OR_EXTERNAL_CLOSE"
    )
    prev_stop_f = float(prev_guard_row.stop) if same_cid_prev else None
    with open_bounded_duckdb(lane.duckdb_path) as db:
        db.execute(
            "UPDATE paper_entry_decisions SET closed_at=current_timestamp, "
            "active_stop=coalesce(?, active_stop), "
            "close_cause=coalesce(close_cause, ?) "
            "WHERE client_order_id=?",
            [prev_stop_f, prev_cause, cid],
        )


def _recover_guard_corrective_exit_state(
    guard: Guard,
    *,
    open_orders: Iterable[Any],
    whole_qty: Decimal,
    current_price: Decimal | None,
) -> None:
    """Reconcile residual corrective-exit state from broker book truth on cold restore."""
    if whole_qty < Decimal("1"):
        return
    exit_side = "sell" if guard.side == "LONG" else "buy"
    market_obs: list[tuple[str, Any]] = []
    if current_price is not None and current_price > Decimal("0"):
        market_obs.append(("broker_position_current_price", current_price))
    working_cover = _working_stop_cover_qty(
        open_orders,
        guard.symbol,
        exit_side,
        session="RTH",
        market_prices=market_obs,
        require_gtc=True,
    )
    open_corrective_exit = Decimal("0")
    open_corrective_market_exit = Decimal("0")
    for order in _exit_side_orders(open_orders, guard.symbol, exit_side):
        if _enum_text(getattr(order, "status", "")) not in {"new", "accepted", "partially_filled"}:
            continue
        cid = str(getattr(order, "client_order_id", "") or "")
        if not cid.startswith(_HARNESS_EXIT_PREFIX) or cid.startswith(_REGT_TRIM_EXIT_PREFIX):
            continue
        rem = _order_remaining_qty(order) or Decimal("0")
        open_corrective_exit += rem
        if _order_type_text(order) == "market":
            open_corrective_market_exit += rem
    if working_cover < whole_qty and (
        guard.deferred_residual_exit
        or (open_corrective_exit > Decimal("0") and working_cover > Decimal("0"))
        or (open_corrective_market_exit > Decimal("0") and guard.triggered)
    ):
        if working_cover > Decimal("0") or guard.deferred_residual_exit:
            guard.deferred_residual_exit = True
        if guard.protection_fault_code is None:
            guard._note_protection_fault(
                "DEFERRED_STOP_FILLED_UNCOVERED",
                f"cold recovery found {working_cover}/{whole_qty} working stop cover "
                f"with {open_corrective_exit} corrective exit open",
            )
    elif (
        guard.deferred_residual_exit
        and working_cover >= whole_qty
        and open_corrective_exit == Decimal("0")
    ):
        guard.triggered = False
        guard.deferred_residual_exit = False
        guard.crossed_stop_cover_shortfall = False
        guard.protection_fault_code = None
        guard.protection_fault_count = 0
        guard.save()


def restore_guards(
    farm: PaperFarmCoordinator,
    positions: dict[str, dict[str, Any]],
    *,
    existing_guards: dict[str, Guard] | None = None,
) -> dict[str, Guard]:
    guards: dict[str, Guard] = {}
    prev_map = existing_guards or {}
    for acct, lane in farm.lanes.items():
        for oid, sup in load_armed_supervised_stops_duckdb(lane.duckdb_path).items():
            lane.supervised_stops.setdefault(oid, sup)
        with open_bounded_duckdb(lane.duckdb_path) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                continue
            _ensure_entry_decisions_table(db)  # a ledger older than the tier columns gains them
            rows = db.execute(
                "SELECT client_order_id,symbol,side,initial_stop,"
                "coalesce(active_stop,initial_stop),"
                "natr_pct,session,exit_triggered,origin,adoption_anchor_price,"
                "strategy_assignment,reconcile_reverse_state,entry_authority,macro_regime "
                "FROM paper_entry_decisions WHERE closed_at IS NULL"
            ).fetchall()
        lane_open_orders: list[Any] | None = None
        for (
            cid,
            sym,
            side,
            initial,
            stop,
            natr,
            session,
            triggered,
            origin,
            anchor,
            assignment,
            reconcile_state,
            entry_auth,
            row_macro_regime,
        ) in rows:
            is_synthetic_adopted = origin == _ADOPTED_EXTERNAL_ORIGIN or str(cid).startswith(
                "adopted-"
            )
            if is_synthetic_adopted:
                pos = positions.get(acct, {}).get(sym)
                if pos is None:
                    _close_flat_entry_decision(lane, sym=sym, cid=cid, prev_map=prev_map)
                    continue
                parsed = _parse_position_for_adoption(pos)
                if parsed is None:
                    continue
                _, pos_side, abs_qty, entry_px, curr_px = parsed
                if lane_open_orders is None:
                    lane_open_orders = _read_open_orders(lane.trading_client) or []
                if pos_side != side:
                    prev_guard = prev_map.get(sym)
                    _close_flipped_lifecycle(
                        lane,
                        cid,
                        sym,
                        side,
                        child=prev_guard.child if prev_guard is not None else None,
                        open_orders=lane_open_orders,
                    )
                    continue
                exit_side_str = "sell" if side == "LONG" else "buy"
                child = _find_open_broker_stop(
                    lane.trading_client, sym, exit_side_str, open_orders=lane_open_orders
                )
                anchor_px = (
                    Decimal(str(anchor))
                    if anchor is not None and Decimal(str(anchor)) > Decimal("0")
                    else None
                )
                ref_px = anchor_px if anchor_px is not None else entry_px
                parent_stub = SimpleNamespace(
                    id=cid,
                    client_order_id=cid,
                    symbol=sym,
                    status=SimpleNamespace(value="filled"),
                    filled_qty=str(abs_qty),
                    filled_avg_price=str(entry_px),
                    legs=[child] if child is not None else [],
                    submitted_at=datetime.now(UTC),
                )
                peak_px = max(ref_px, curr_px) if side == "LONG" else min(ref_px, curr_px)
                whole_qty = abs_qty.to_integral_value(rounding=ROUND_FLOOR)
                guard = Guard(
                    lane,
                    cid,
                    sym,
                    side,
                    initial,
                    stop,
                    natr,
                    session,
                    triggered,
                    parent_stub,
                    child=child,
                    adopted_external=True,
                    peak_favorable_px=peak_px,
                    _synthetic_parent=True,
                    # The adoption id ends in its lifecycle id; the anchor is the one written
                    # when the position was first seen, so the stop stays where it was.
                    lifecycle_id=str(cid).rsplit("-", 1)[-1],
                    adoption_anchor_price=anchor_px,
                    fractional_remainder=abs_qty - whole_qty,
                    entry_authority=_normalize_guard_entry_authority(
                        entry_auth, default="OWNER_LINEAGE"
                    ),
                    macro_regime=(int(row_macro_regime) if row_macro_regime is not None else None),
                )
                guard._apply_reconcile_state_payload(reconcile_state)
                if sym in guards:
                    raise PermissionError("Overlapping managed paper orders")
                # R9 P1-1: Merge warm runtime pending-fill/unresolved-successor identity BEFORE
                # deciding whether a stop in the open-order list may tighten the guard's stop.
                prev_adopted = prev_map.get(sym)
                guard = _merge_guard_runtime_state(guard, prev_adopted)
                if prev_adopted is None:
                    _recover_guard_corrective_exit_state(
                        guard,
                        open_orders=lane_open_orders,
                        whole_qty=whole_qty,
                        current_price=curr_px,
                    )
                # Raise only to a stop clear of a price the broker states: one at or through
                # the market would breach on the next off-hours print and exit the position.
                # Only a stop for every whole share: one for part must not set the exit of all.
                stated_px = runner._positive_decimal(getattr(pos, "current_price", None))
                child_px = (
                    runner._positive_decimal(getattr(guard.child, "stop_price", None))
                    if guard.child is not None
                    else None
                )
                if (
                    guard.child is not None
                    and not guard._child_unverified()
                    and child_px is not None
                    and stated_px is not None
                    and not runner._at_or_through(stated_px, child_px, long=side == "LONG")
                    and _stop_covers_position(guard.child, whole_qty)
                    and not guard._fill_event_needs_reconcile()
                    and not guard._has_breach_unresolved_fill_check()
                ):
                    _retain_linked_stop(guard)
                guards[sym] = guard
                continue
            try:
                parent = lane.trading_client.get_order_by_client_id(cid)
            except APIError as exc:
                if exc.status_code != 404:
                    raise
                # An ambiguous submission reserves its symbol in the durable entry journal.
                continue
            is_tv_adopted = origin == "TV_HALF_AUTO_CONFIRMED" or str(cid).startswith("noesis-tv-")
            entry_plan = None
            if assignment and lane.environment == "PAPER":
                try:
                    entry_plan = PaperLaneEntryPlan.model_validate_json(assignment)
                    if (entry_plan.account, entry_plan.symbol, entry_plan.side) != (
                        acct,
                        sym,
                        side,
                    ):
                        raise ValueError("assignment does not match broker leg")
                except ValueError:
                    # Corrupt optional research metadata must never disable stop supervision.
                    LOG.exception("Ignoring invalid paper assignment for %s/%s", acct, sym)
                    entry_plan = None
            guard = Guard(
                lane,
                cid,
                sym,
                side,
                initial,
                stop,
                natr,
                session,
                triggered,
                parent,
                adopted_external=is_tv_adopted,
                strategy_assignment=entry_plan,
                entry_origin=str(origin or ""),
                entry_authority=_normalize_guard_entry_authority(
                    entry_auth,
                    default=("OWNER_LINEAGE" if is_tv_adopted else "AUTONOMOUS"),
                ),
                macro_regime=(int(row_macro_regime) if row_macro_regime is not None else None),
            )
            guard._apply_reconcile_state_payload(reconcile_state)
            guard.fetch()
            held = positions.get(acct, {}).get(sym)
            held_parsed = _parse_position_for_adoption(held) if held is not None else None
            if (
                held_parsed is not None
                and held_parsed[1] != side
                and Decimal(str(getattr(guard.parent, "filled_qty", None) or "0")) > Decimal("0")
            ):
                # This entry filled, yet the broker holds the other side (an unfilled entry
                # proves nothing and is left alone).
                if lane_open_orders is None:
                    lane_open_orders = _read_open_orders(lane.trading_client) or []
                _close_flipped_lifecycle(
                    lane,
                    cid,
                    sym,
                    side,
                    child=guard.child,
                    open_orders=lane_open_orders,
                    parent=guard.parent,
                )
                continue
            prev_guard = prev_map.get(sym)
            prev_is_synth = (
                prev_guard is not None
                and prev_guard.client_id == cid
                and prev_guard.side == side
                and prev_guard._synthetic_parent
            )
            parent_filled = Decimal(str(getattr(guard.parent, "filled_qty", None) or "0"))
            oto_child_status = (
                _enum_text(getattr(guard.child, "status", "")) if guard.child is not None else ""
            )
            if (
                held_parsed is not None
                and held_parsed[1] == side
                and (
                    prev_is_synth
                    or (
                        parent_filled > Decimal("0")
                        and (
                            oto_child_status in {"canceled", "expired", "rejected"}
                            or guard.child is None
                            or held_parsed[2] != parent_filled
                        )
                    )
                )
            ):
                if lane_open_orders is None:
                    lane_open_orders = _read_open_orders(lane.trading_client) or []
                exit_side_str = "sell" if side == "LONG" else "buy"
                pooled_child = _find_open_broker_stop(
                    lane.trading_client, sym, exit_side_str, open_orders=lane_open_orders
                )
                abs_qty_pos = held_parsed[2]
                entry_px_pos = held_parsed[3]
                whole_pos = abs_qty_pos.to_integral_value(rounding=ROUND_FLOOR)
                guard._synthetic_parent = True
                guard.parent = SimpleNamespace(
                    id=str(getattr(guard.parent, "id", "") or cid),
                    client_order_id=cid,
                    symbol=sym,
                    status=SimpleNamespace(value="filled"),
                    filled_qty=str(abs_qty_pos),
                    filled_avg_price=str(entry_px_pos),
                    legs=[pooled_child] if pooled_child is not None else [],
                    submitted_at=getattr(guard.parent, "submitted_at", None),
                    filled_at=getattr(guard.parent, "filled_at", None),
                )
                if (
                    prev_guard is not None
                    and prev_guard.client_id == cid
                    and prev_guard.side == side
                ):
                    guard.own_replace_id = guard.own_replace_id or prev_guard.own_replace_id
                guard.child = pooled_child
                guard.fractional_remainder = abs_qty_pos - whole_pos
                pooled_child_id = (
                    str(getattr(pooled_child, "id", "") or "") if pooled_child is not None else ""
                )
                pooled_child_replaces = (
                    str(getattr(pooled_child, "replaces", "") or "")
                    if pooled_child is not None
                    else ""
                )
                prev_pending_pooled_fill = bool(
                    prev_guard is not None
                    and prev_guard.client_id == cid
                    and prev_guard.side == side
                    and pooled_child_id
                    and (
                        prev_guard.child_fill_event_id == pooled_child_id
                        or prev_guard.child_fill_event_source_id == pooled_child_id
                        or prev_guard.child_fill_event_replaces == pooled_child_id
                        or (
                            pooled_child_replaces
                            and pooled_child_replaces
                            in {
                                prev_guard.child_fill_event_id,
                                prev_guard.child_fill_event_source_id,
                                prev_guard.child_fill_event_replaces,
                                prev_guard.breach_reconcile_unlinked_child_id,
                            }
                        )
                        or prev_guard.breach_reconcile_unlinked_child_id == pooled_child_id
                        or pooled_child_id in prev_guard.child_fill_event_lineage_ids
                        or (
                            pooled_child_replaces
                            and pooled_child_replaces in prev_guard.child_fill_event_lineage_ids
                        )
                        or pooled_child_id in prev_guard.breach_reconcile_candidate_sources
                        or any(
                            meta[0] and meta[0] == pooled_child_id
                            for meta in prev_guard.breach_reconcile_candidate_sources.values()
                        )
                    )
                )
                if pooled_child is not None and _enum_text(getattr(pooled_child, "status", "")) in {
                    "new",
                    "accepted",
                }:
                    pooled_px = runner._positive_decimal(getattr(pooled_child, "stop_price", None))
                    # R8 P1-7 / R9 P1-1: Apply ownership, whole-quantity coverage, and pending-fill
                    # checks before adopting an owner stop's price on pooled managed restore so a
                    # partial or stale-filled owner stop never overwrites the journal stop.
                    if (
                        pooled_px is not None
                        and not prev_pending_pooled_fill
                        and guard._may_take_stop_price(pooled_child, whole_pos)
                    ):
                        better = max if side == "LONG" else min
                        guard.stop = better(guard.stop, pooled_px)
                if entry_px_pos > Decimal("0"):
                    guard.lock_tier = max(
                        int(guard.lock_tier),
                        _infer_lock_tier(entry_px_pos, guard.initial, guard.stop, guard.side),
                    )
                    if guard.lock_tier >= 1:
                        guard.fast_sell_armed = True
            filled_at = getattr(guard.parent, "filled_at", None)
            freshly_filled = False
            if (
                guard.parent.status.value == "filled"
                and Decimal(str(getattr(guard.parent, "filled_qty", "0") or "0")) > Decimal("0")
                and isinstance(filled_at, datetime)
            ):
                filled_utc = (
                    filled_at if filled_at.tzinfo is not None else filled_at.replace(tzinfo=UTC)
                )
                freshly_filled = (
                    0
                    <= (datetime.now(UTC) - filled_utc).total_seconds()
                    < (_FRESH_FILL_SETTLE_SECS)
                )
            if (
                guard.parent.status.value in TERMINAL
                and sym not in positions[acct]
                and (prev_is_synth or not freshly_filled)
                and (not guard.child or guard.child.status.value in TERMINAL)
            ):
                _close_flat_entry_decision(lane, sym=sym, cid=cid, prev_map=prev_map)
                continue
            if (
                guard.parent.status.value not in TERMINAL | {"pending_cancel"}
                and guard.parent.submitted_at
                and (datetime.now(UTC) - guard.parent.submitted_at).total_seconds() >= 60
            ):
                lane.broker_cancel(guard.parent.id)
            if sym in guards:
                raise PermissionError("Overlapping managed paper orders")
            prev_managed = prev_map.get(sym)
            guard = _merge_guard_runtime_state(guard, prev_managed)
            if (
                prev_managed is None
                and held_parsed is not None
                and held_parsed[1] == side
                and (guard.triggered or guard.deferred_residual_exit)
            ):
                if lane_open_orders is None:
                    lane_open_orders = _read_open_orders(lane.trading_client) or []
                _recover_guard_corrective_exit_state(
                    guard,
                    open_orders=lane_open_orders,
                    whole_qty=held_parsed[2].to_integral_value(rounding=ROUND_FLOOR),
                    current_price=held_parsed[4],
                )
            guards[sym] = guard
    return guards


@dataclass(frozen=True)
class PendingReverseCandidate:
    """Staged flatten-first reverse queued ONLY after broker-side flat confirmation."""

    source_symbol: str
    source_side: risk.Side
    source_client_id: str
    reverse_symbol: str
    reverse_side: risk.Side
    reverse_origin: str
    fallback_inverse_symbol: str
    session: str
    natr_pct: Decimal
    spread_bps: Decimal
    trigger_px: Decimal
    armed_at_utc: str
    enqueued_at_utc: str
    preferred_account: str
    calibrated_min_trailing_pct: Decimal | None = None
    paper_only: bool = True
    live_execution_enabled: bool = False
    flatten_first: bool = True
    entry_authority: EntryAuthority = "AUTONOMOUS"

    archetype: str = ""
    conviction_stage: str | None = None
    strategy_assignment: PaperLaneEntryPlan | None = None
    reconcile_reverse_decision: dict[str, Any] | None = None
    early_second_stage: str | None = None
    mtf_sync_score: Decimal | None = None
    lossless_trailing_profile: str = "4_TIER_LOSSLESS_PROGRESSIVE"
    auto_leverage_decision: conviction.MaxAutoLeverageDecision | None = None
    journal_account: str | None = None  # Immutable source ledger, even after route changes.

    def to_dict(self) -> dict[str, Any]:
        return {
            **(
                {
                    "archetype": self.archetype,
                    "conviction_stage": self.conviction_stage,
                    "strategy_assignment": self.strategy_assignment.model_dump(mode="json")
                    if self.strategy_assignment
                    else None,
                    "auto_leverage_decision": self.auto_leverage_decision.model_dump(mode="json")
                    if self.auto_leverage_decision is not None
                    else None,
                }
                if _pending_reverse_is_paper(self)
                else {}
            ),
            "lossless_trailing_profile": (
                self.lossless_trailing_profile or "4_TIER_LOSSLESS_PROGRESSIVE"
            ),
            "early_second_stage": self.early_second_stage,
            "mtf_sync_score": (
                float(self.mtf_sync_score) if self.mtf_sync_score is not None else None
            ),
            "reconcile_reverse_decision": (
                dict(self.reconcile_reverse_decision)
                if self.reconcile_reverse_decision is not None
                else None
            ),
            "source_symbol": self.source_symbol,
            "source_side": self.source_side,
            "source_client_id": self.source_client_id,
            "reverse_symbol": self.reverse_symbol,
            "reverse_side": self.reverse_side,
            "reverse_origin": self.reverse_origin,
            "fallback_inverse_symbol": self.fallback_inverse_symbol,
            "session": self.session,
            "natr_pct": float(self.natr_pct),
            "spread_bps": float(self.spread_bps),
            "trigger_px": float(self.trigger_px),
            "armed_at_utc": self.armed_at_utc,
            "enqueued_at_utc": self.enqueued_at_utc,
            "preferred_account": self.preferred_account,
            "calibrated_min_trailing_pct": (
                float(self.calibrated_min_trailing_pct)
                if self.calibrated_min_trailing_pct is not None
                else None
            ),
            "paper_only": _pending_reverse_is_paper(self),
            "live_execution_enabled": self.live_execution_enabled,
            "flatten_first": self.flatten_first,
            "entry_authority": self.entry_authority,
        }


@dataclass(frozen=True)
class RapidReentryCooldown:
    """Per-symbol asymmetric rapid re-entry cooldown recorded on confirmed guard close."""

    symbol: str
    closed_side: risk.Side
    reentry_eligible_after_utc: str
    closed_at_utc: str
    source_client_id: str
    account: str
    exit_in_profit: bool = False
    closed_qty: int | None = None
    fast_sell_exit: bool = False

    def _eligible_at_dt(self) -> datetime | None:
        try:
            eligible_at = datetime.fromisoformat(self.reentry_eligible_after_utc)
        except ValueError:
            return None
        if eligible_at.tzinfo is None:
            eligible_at = eligible_at.replace(tzinfo=UTC)
        return eligible_at

    def is_ready(self, now_utc: datetime | None = None) -> bool:
        now = now_utc or datetime.now(UTC)
        eligible_at = self._eligible_at_dt()
        return eligible_at is not None and now >= eligible_at

    def cooldown_remaining_secs(self, now_utc: datetime | None = None) -> float:
        now = now_utc or datetime.now(UTC)
        eligible_at = self._eligible_at_dt()
        if eligible_at is None:
            return float(RAPID_REENTRY_COOLDOWN_SECS)
        return max(0.0, round((eligible_at - now).total_seconds(), 2))

    def to_dict(self, now_utc: datetime | None = None) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "closed_side": self.closed_side,
            "reentry_eligible_after_utc": self.reentry_eligible_after_utc,
            "reentry_eligible": self.is_ready(now_utc),
            "cooldown_remaining_secs": self.cooldown_remaining_secs(now_utc),
            "closed_at_utc": self.closed_at_utc,
            "source_client_id": self.source_client_id,
            "account": self.account,
            "exit_in_profit": self.exit_in_profit,
            "fast_sell_exit": self.fast_sell_exit,
        }


def _lane_daily_breaker_allows_entry(lane: Any) -> bool:
    """Return daily-breaker admission with fail-closed fallback for lightweight stubs."""
    checker = getattr(lane, "daily_breaker_allows_entry", None)
    if callable(checker):
        return bool(checker())
    breaker = getattr(lane, "breaker", None)
    allow_fn = getattr(breaker, "allow_entry", None)
    if callable(allow_fn):
        return bool(allow_fn())
    return False


def is_rapid_reentry_ready_for_lane(
    lane: AlpacaPaperLane,
    cooldown: RapidReentryCooldown | None,
    *,
    side: risk.Side,
    now_utc: datetime | None = None,
    opposite_side_cooldown_secs: float = 0.0,
) -> tuple[bool, str]:
    """Enforce Guard.is_rapid_reentry_ready() semantics for same-side and opposite-side cooldown."""
    lane.assert_integrity()
    if not _lane_daily_breaker_allows_entry(lane):
        return False, "BREAKER_TRIPPED"
    now = now_utc or datetime.now(UTC)
    if not _lane_exit_reserve_intact(lane, now.timestamp()):
        return False, "EXIT_RESERVE_EXHAUSTED"
    if cooldown is None:
        return True, "NO_SAME_SIDE_COOLDOWN"
    if cooldown.closed_side != side:
        opp_cd = max(0.0, float(opposite_side_cooldown_secs))
        if opp_cd > 0.0:
            try:
                closed_dt = datetime.fromisoformat(cooldown.closed_at_utc.replace("Z", "+00:00"))
                if closed_dt.tzinfo is None:
                    closed_dt = closed_dt.replace(tzinfo=UTC)
            except (ValueError, TypeError, AttributeError):
                return False, "OPPOSITE_SIDE_COOLDOWN_ACTIVE"
            if (now - closed_dt).total_seconds() < opp_cd:
                return False, "OPPOSITE_SIDE_COOLDOWN_ACTIVE"
        return True, "NO_SAME_SIDE_COOLDOWN"
    if not cooldown.is_ready(now):
        return False, "REENTRY_COOLDOWN_ACTIVE"
    return True, "RAPID_REENTRY_READY"


_REVERSE_QUEUE = TypeAdapter(PendingReverseCandidate)


def _write_reverse_queue(
    lane: AlpacaPaperLane, item: PendingReverseCandidate, *, clear: bool = False
) -> None:
    if item.journal_account is None:
        return  # Other reverse policies do not participate in the ADR-0044 journal.
    with open_bounded_duckdb(lane.duckdb_path) as db:
        updated = db.execute(
            "UPDATE paper_entry_decisions SET reverse_queue_state=? WHERE client_order_id=? "
            "RETURNING client_order_id",
            [None if clear else _REVERSE_QUEUE.dump_json(item).decode(), item.source_client_id],
        ).fetchone()
    if updated is None:
        raise RuntimeError(f"Missing reverse source lifecycle: {item.source_client_id}")


def _restore_reverse_queue(
    farm: PaperFarmCoordinator, pending: dict[str, PendingReverseCandidate], *, now_utc: datetime
) -> None:
    """Rehydrate closed-source intents, never a broker request. The entry journal owns
    a submitted leg (including ambiguous ACKs), independent of its route or account.
    Only a fresh tick can pass the all-account flat, stop, venue, TTL and admission gates.
    """
    for lane in farm.lanes.values():
        if not lane.duckdb_path.is_file():
            continue
        with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                continue
            columns = db.execute("PRAGMA table_info('paper_entry_decisions')").fetchall()
            if not any(col[1] == "reverse_queue_state" for col in columns):
                continue  # Legacy ledger: there was no durable queue to restore.
            rows = db.execute(
                "SELECT client_order_id,symbol,side,close_cause,reverse_queue_state "
                "FROM paper_entry_decisions WHERE closed_at IS NOT NULL "
                "AND reverse_queue_state IS NOT NULL ORDER BY closed_at"
            ).fetchall()
        for cid, symbol, side, cause, raw in rows:
            try:
                item = _REVERSE_QUEUE.validate_json(raw)
                age = (now_utc - datetime.fromisoformat(item.enqueued_at_utc)).total_seconds()
            except (ValidationError, TypeError, ValueError):
                LOG.error("HOLD invalid reverse journal %s/%s", lane.account, cid)
                continue
            if (
                item.source_client_id,
                item.source_symbol,
                item.source_side,
                item.journal_account,
            ) != (cid, symbol, side, lane.account) or (
                not item.flatten_first
                or _pending_reverse_is_paper(item) != (lane.environment == "PAPER")
                or item.live_execution_enabled != lane.live_execution_enabled
            ):
                LOG.error("HOLD mismatched reverse journal %s/%s", lane.account, cid)
                continue
            if cause == "SIDE_FLIP_REBUILD" or not 0 <= age <= PENDING_REVERSE_TTL_SECS:
                LOG.info("Retiring stale or flipped reverse %s/%s", lane.account, cid)
                _write_reverse_queue(lane, item, clear=True)
                continue
            if any(p.source_client_id == cid for p in pending.values()):
                continue
            if _reverse_entry_claimed(farm, cid):
                LOG.info("Reverse %s already belongs to the entry journal", cid)
                _write_reverse_queue(lane, item, clear=True)
                continue
            if item.reverse_symbol in pending:
                LOG.warning("HOLD colliding reverse intents for %s", item.reverse_symbol)
                continue
            pending[item.reverse_symbol] = item


def _reverse_entry_claimed(farm: PaperFarmCoordinator, source_id: str) -> bool:
    for lane in farm.lanes.values():
        if not lane.duckdb_path.is_file():
            continue
        with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) in db.execute("SHOW TABLES").fetchall() and db.execute(
                "SELECT 1 FROM paper_entry_decisions WHERE lineage_parent_id=? "
                "AND starts_with(client_order_id,'noesis-rev-') LIMIT 1",
                [source_id],
            ).fetchone():
                return True
    return False


def resolve_reverse_candidate_for_session(
    candidate: Mapping[str, Any],
    *,
    session: str,
    venue_profile: str,
    borrow_etb: bool | None = None,
) -> tuple[str, risk.Side, str]:
    """Resolve reverse target symbol/side/origin for the active session and ETB state."""
    source_sym = str(candidate.get("source_symbol") or "").strip().upper()
    source_side = str(candidate.get("source_side") or "").strip().upper()
    staged_sym = str(candidate.get("reverse_symbol") or source_sym).strip().upper()
    staged_origin = str(candidate.get("reverse_origin") or "").strip().upper()
    fallback_inv = (
        str(
            candidate.get("fallback_inverse_symbol")
            or SINGLE_STOCK_INVERSE_ETF_MAP.get(
                source_sym, "SOXS" if source_sym in _SEMI_SECTOR_SYMBOLS else "SQQQ"
            )
        )
        .strip()
        .upper()
    )

    if source_side == "SHORT":
        return source_sym, "LONG", "DIRECT_LONG_REVERSAL"
    if session == "OVERNIGHT" and venue_profile.strip().upper().startswith("ALPACA"):
        return fallback_inv, "LONG", f"INVERSE_HEDGE_{fallback_inv}"
    if borrow_etb is False:
        return fallback_inv, "LONG", f"INVERSE_HEDGE_{fallback_inv}"
    if "INVERSE_HEDGE_" in staged_origin:
        return staged_sym, "LONG", staged_origin
    return source_sym, "SHORT", "DIRECT_SHORT_ETB"


def _guard_broker_flat_confirmed(
    guard: Guard,
    *,
    positions: Mapping[str, Mapping[str, Any]],
) -> bool:
    """Return True iff broker position is flat and resting parent/child orders are terminal."""
    sym = guard.symbol.strip().upper()
    for acct_positions in positions.values():
        if sym in (acct_positions or {}):
            return False
    parent_status = str(getattr(getattr(guard.parent, "status", None), "value", "") or "").lower()
    if not guard._synthetic_parent and parent_status not in TERMINAL:
        return False
    if guard.child is not None:
        child_status = str(getattr(getattr(guard.child, "status", None), "value", "") or "").lower()
        if child_status not in TERMINAL:
            return False
    return True


def reconcile_closed_guards_for_reverse_and_reentry(
    farm: PaperFarmCoordinator,
    *,
    prev_guards: Mapping[str, Guard],
    active_guards: Mapping[str, Guard],
    positions: Mapping[str, Mapping[str, Any]],
    pending_reverses: dict[str, PendingReverseCandidate],
    reentry_cooldowns: dict[str, RapidReentryCooldown],
    session: str,
    now_utc: datetime | None = None,
) -> dict[str, list[str]]:
    """Record 60s cooldowns and enqueue flatten-first reverse candidates on confirmed flat close."""
    now = now_utc or datetime.now(UTC)
    now_iso = now.isoformat()
    closed_symbols: list[str] = []
    enqueued_reverses: list[str] = []
    recorded_cooldowns: list[str] = []

    # Prune expired pending reverse candidates so stale entries never linger across sessions.
    for rev_sym in list(pending_reverses):
        item = pending_reverses[rev_sym]
        try:
            enq_dt = datetime.fromisoformat(item.enqueued_at_utc)
            if enq_dt.tzinfo is None:
                enq_dt = enq_dt.replace(tzinfo=UTC)
            age_s = (now - enq_dt).total_seconds()
        except ValueError:
            age_s = PENDING_REVERSE_TTL_SECS + 1.0
        if age_s < 0 or age_s > PENDING_REVERSE_TTL_SECS:
            pending_reverses.pop(rev_sym, None)

    for raw_sym, prev_guard in prev_guards.items():
        sym = raw_sym.strip().upper()
        if sym in active_guards:
            continue
        if not set(farm.required_accounts).issubset(positions) or not _guard_broker_flat_confirmed(
            prev_guard, positions=positions
        ):
            continue
        # Confirm CrossLaneSymbolLock is released on flat close.
        if farm.symbol_lock.snapshot().get(sym) == prev_guard.lane.account:
            farm.symbol_lock.release(sym, prev_guard.lane.account)
        if sym in farm.symbol_lock.snapshot():
            continue

        closed_symbols.append(sym)
        in_profit = prev_guard.is_exit_in_profit()
        fast_sell_exit = bool(in_profit and prev_guard.trigger_cause == "FAST_SELL_GAIN_PROTECT")
        if fast_sell_exit and not prev_guard.gain_protect_counted:
            prev_guard.gain_protect_counted = True
            prev_guard.lane.counters["fast_sells"] = (
                prev_guard.lane.counters.get("fast_sells", 0) + 1
            )
            prev_guard.lane.counters["gain_protect_exits"] = (
                prev_guard.lane.counters.get("gain_protect_exits", 0) + 1
            )
        closed_qty = prev_guard._closed_qty()
        eligible_after = (
            now
            + timedelta(
                seconds=_lane_reentry_cooldown_secs(
                    prev_guard.lane,
                    exit_in_profit=in_profit,
                    qty=closed_qty,
                    fast_sell_exit=fast_sell_exit,
                )
            )
        ).isoformat()
        reentry_cooldowns[sym] = RapidReentryCooldown(
            symbol=sym,
            closed_side=prev_guard.side,
            reentry_eligible_after_utc=eligible_after,
            closed_at_utc=now_iso,
            source_client_id=prev_guard.client_id,
            account=prev_guard.lane.account,
            exit_in_profit=in_profit,
            closed_qty=closed_qty,
            fast_sell_exit=fast_sell_exit,
        )
        recorded_cooldowns.append(sym)

        if not (prev_guard.reverse_flatten or prev_guard.reverse_candidate is not None):
            continue
        prev_guard.lane.assert_integrity()
        is_live_lane = prev_guard.lane.environment == "LIVE"
        has_owner_lineage = (
            _symbol_has_owner_lineage(prev_guard.lane, sym) if is_live_lane else False
        )
        is_conf_scaled_guard = is_live_lane and (
            is_confidence_scaled_live_origin(prev_guard.entry_origin)
            or (not has_owner_lineage and is_live_dynamic_confidence_sizing_enabled())
        )
        is_micro_guard = (
            is_live_lane
            and not is_conf_scaled_guard
            and (
                is_micro_live_origin(prev_guard.entry_origin)
                or (not has_owner_lineage and is_live_micro_1share_enabled())
            )
        )
        if (
            is_live_lane
            and not has_owner_lineage
            and not is_micro_guard
            and not is_conf_scaled_guard
        ):
            continue
        if is_conf_scaled_guard and not is_live_dynamic_confidence_sizing_enabled():
            continue
        if is_micro_guard and not is_live_micro_1share_enabled():
            continue
        raw_cand = prev_guard.reverse_candidate
        if raw_cand is None:
            entry_ref = prev_guard._reference_entry_price() or prev_guard.initial
            raw_cand = prev_guard._record_reverse_candidate(
                prev_guard.stop,
                session,
                prev_guard._trail_spec(session, entry_ref),
                now_utc=now,
            )
        rev_sym, rev_side, rev_origin = resolve_reverse_candidate_for_session(
            raw_cand,
            session=session,
            venue_profile=prev_guard.lane.venue_profile,
        )
        if (
            not is_live_lane
            and session == "OVERNIGHT"
            and prev_guard.side == "LONG"
            and farm.ibkr.is_gateway_ready(now_utc=now)
            and farm.ibkr.daily_breaker_allows_entry()
            and _lane_exit_reserve_intact(farm.ibkr, now.timestamp())
        ):
            rev_sym, rev_side, rev_origin = sym, "SHORT", "DIRECT_SHORT_ETB"
        fallback_inv = (
            str(
                raw_cand.get("fallback_inverse_symbol")
                or SINGLE_STOCK_INVERSE_ETF_MAP.get(
                    sym, "SOXS" if sym in _SEMI_SECTOR_SYMBOLS else "SQQQ"
                )
            )
            .strip()
            .upper()
        )
        trig_raw = raw_cand.get("trigger_px")
        trig_px = (
            Decimal(str(trig_raw))
            if trig_raw not in (None, "", 0) and not isinstance(trig_raw, bool)
            else (prev_guard._reference_entry_price() or prev_guard.initial)
        )
        if not trig_px.is_finite() or trig_px <= Decimal("0"):
            trig_px = prev_guard.initial
        pending_rev_origin = (
            _format_confidence_scaled_live_origin(rev_origin)
            if is_conf_scaled_guard
            else (_format_micro_live_origin(rev_origin) if is_micro_guard else rev_origin)
        )
        raw_reconcile_meta = (
            raw_cand.get("reconcile_reverse_decision") if isinstance(raw_cand, Mapping) else None
        ) or prev_guard.reconcile_reverse_decision
        reconcile_rev_meta = (
            dict(raw_reconcile_meta) if isinstance(raw_reconcile_meta, Mapping) else None
        )
        pending_reverses[rev_sym] = PendingReverseCandidate(
            source_symbol=sym,
            source_side=prev_guard.side,
            source_client_id=prev_guard.client_id,
            reverse_symbol=rev_sym,
            reverse_side=rev_side,
            reverse_origin=pending_rev_origin,
            fallback_inverse_symbol=fallback_inv,
            session=session,
            natr_pct=prev_guard.natr,
            spread_bps=prev_guard.spread_bps,
            trigger_px=trig_px,
            armed_at_utc=str(raw_cand.get("armed_at_utc") or now_iso),
            enqueued_at_utc=now_iso,
            preferred_account=prev_guard.lane.account,
            calibrated_min_trailing_pct=(
                prev_guard.calibrated_min_trailing_pct if rev_sym == sym else None
            ),
            archetype=(prev_guard.strategy_assignment.archetype or rev_origin)
            if prev_guard.strategy_assignment is not None
            else "",
            paper_only=not is_live_lane,
            live_execution_enabled=prev_guard.lane.live_execution_enabled is True,
            journal_account=prev_guard.lane.account if reconcile_rev_meta is not None else None,
            flatten_first=True,
            entry_authority=(
                "OPERATOR_CONFIRMED"
                if (is_micro_guard or is_conf_scaled_guard)
                else ("OWNER_LINEAGE" if is_live_lane else "AUTONOMOUS")
            ),
            reconcile_reverse_decision=reconcile_rev_meta,
            early_second_stage=prev_guard.early_second_stage,
            mtf_sync_score=prev_guard.mtf_sync_score,
            lossless_trailing_profile=(
                prev_guard.lossless_trailing_profile or "4_TIER_LOSSLESS_PROGRESSIVE"
            ),
            auto_leverage_decision=(
                prev_guard.auto_leverage_decision
                if (
                    prev_guard.auto_leverage_decision is not None
                    and rev_sym == sym
                    and prev_guard.auto_leverage_decision.symbol == rev_sym
                    and prev_guard.auto_leverage_decision.side == rev_side
                )
                else None
            ),
        )
        _write_reverse_queue(prev_guard.lane, pending_reverses[rev_sym])
        enqueued_reverses.append(rev_sym)

    return {
        "closed_symbols": closed_symbols,
        "enqueued_reverses": enqueued_reverses,
        "recorded_cooldowns": recorded_cooldowns,
    }


def _select_reverse_lane(
    farm: PaperFarmCoordinator,
    pending_rev: PendingReverseCandidate,
    *,
    origin: str,
    now_s: float,
    session: str,
    side: risk.Side,
    ibkr_ready: bool,
) -> tuple[AlpacaPaperLane | None, str]:
    """Select an eligible lane with integrity, breaker OK and >= 10% exit RPM reserve intact."""
    ordered: list[AlpacaPaperLane] = []
    pref = farm.lanes.get(pending_rev.preferred_account)
    if pref is not None and (
        farm.environment == "LIVE" or not (pending_rev.archetype or pending_rev.conviction_stage)
    ):
        ordered.append(pref)
    sit = select_situation_lane(
        {k: lane for k, lane in farm.lanes.items() if _lane_exit_reserve_intact(lane, now_s)},
        origin=origin,
        natr_pct=pending_rev.natr_pct,
        archetype=pending_rev.archetype,
        conviction_stage=pending_rev.conviction_stage,
        session=session,
        side=side,
        ibkr_ready=ibkr_ready,
    )
    if sit is not None and sit not in ordered:
        ordered.append(sit)
    for acct in sorted(farm.lanes):
        ln = farm.lanes[acct]
        if ln not in ordered:
            ordered.append(ln)

    any_breaker_ok = False
    for lane in ordered:
        lane.assert_integrity()
        if not lane.daily_breaker_allows_entry():
            continue
        any_breaker_ok = True
        if _lane_exit_reserve_intact(lane, now_s):
            return lane, "OK"
    return None, ("EXIT_RESERVE_EXHAUSTED" if any_breaker_ok else "BREAKER_TRIPPED")


def admit_pending_reverse_on_tick(
    *,
    farm: PaperFarmCoordinator,
    manifest_dir: Path,
    data: Any,
    trade: Any,
    feed: DataFeed,
    session: str,
    guards: dict[str, Guard],
    pending_reverses: dict[str, PendingReverseCandidate],
    reentry_cooldowns: Mapping[str, RapidReentryCooldown],
    now_utc: datetime | None = None,
    unprotected_shares_count: int | None = None,
) -> tuple[bool, str]:
    """Consume a queued flatten-first reverse on a fresh tick with full Tier-0 safety gates."""
    sym = str(getattr(trade, "symbol", "") or "").strip().upper()
    pending_rev = pending_reverses.get(sym)
    if pending_rev is None:
        return False, "NO_PENDING_REVERSE"
    farm.assert_single_environment()
    is_live_farm = farm.environment == "LIVE"
    if not is_live_farm and (
        not _pending_reverse_is_paper(pending_rev) or pending_rev.live_execution_enabled
    ):
        raise PermissionError("Live execution disabled; paper_only=True enforced.")
    if not pending_rev.flatten_first:
        return False, "NOT_CONFIRMED_FLAT"
    is_conf_scaled_live_rev = (
        is_live_farm
        and pending_rev.entry_authority == "OPERATOR_CONFIRMED"
        and is_live_dynamic_confidence_sizing_enabled()
        and is_confidence_scaled_live_origin(pending_rev.reverse_origin)
    )
    is_micro_live_rev = (
        is_live_farm
        and not is_conf_scaled_live_rev
        and pending_rev.entry_authority == "OPERATOR_CONFIRMED"
        and is_live_micro_1share_enabled()
        and is_micro_live_origin(pending_rev.reverse_origin)
    )
    if (
        is_live_farm
        and pending_rev.entry_authority != "OWNER_LINEAGE"
        and not is_micro_live_rev
        and not is_conf_scaled_live_rev
    ):
        return False, "HOLD_LIVE_LINEAGE_UNRESOLVED"

    now = now_utc or datetime.now(UTC)
    expected_feed = resolve_session_market_feed(session, int(now.timestamp() * 1_000_000_000))
    if session == "CLOSED" or feed != expected_feed:
        return False, "SESSION_OR_FEED_MISMATCH"
    if not 0 <= (now - trade.timestamp).total_seconds() <= 5 or trade.price <= 0:
        return False, "STALE_OR_INVALID_TRADE"

    try:
        enq_dt = datetime.fromisoformat(pending_rev.enqueued_at_utc)
        if enq_dt.tzinfo is None:
            enq_dt = enq_dt.replace(tzinfo=UTC)
        enq_age = (now - enq_dt).total_seconds()
    except ValueError:
        enq_age = PENDING_REVERSE_TTL_SECS + 1.0
    if enq_age < 0 or enq_age > PENDING_REVERSE_TTL_SECS:
        if pending_rev.journal_account is not None:
            _write_reverse_queue(farm.lanes[pending_rev.journal_account], pending_rev, clear=True)
        pending_reverses.pop(sym, None)
        return False, "PENDING_REVERSE_EXPIRED"

    # Strict flatten-first check: never permit simultaneous opposing legs.
    src_sym = pending_rev.source_symbol
    lock_snap = farm.symbol_lock.snapshot()
    if sym in guards or src_sym in guards or sym in lock_snap or src_sym in lock_snap:
        return False, "NOT_CONFIRMED_FLAT"

    # Respect distinct LIVE external farm ownership before touching broker APIs (never self-lock).
    ext_active, ext_owner = _has_live_external_farm_owner(farm, now)
    if ext_active:
        owner_acct = str((ext_owner or {}).get("account") or "")
        if owner_acct in farm.lanes:
            farm.lanes[owner_acct].counters["external_farm_active_blocks"] = (
                farm.lanes[owner_acct].counters.get("external_farm_active_blocks", 0) + 1
            )
        if (ext_owner or {}).get("reason") == EXTERNAL_FARM_WRITER_LOCK_HELD:
            return False, EXTERNAL_FARM_WRITER_LOCK_HELD
        return False, "EXTERNAL_FARM_ACTIVE"

    # Fast-path IBKR paper reverse when native submitter is unarmed (avoid polling Alpaca REST).
    if (
        not is_live_farm
        and pending_rev.strategy_assignment is not None
        and pending_rev.strategy_assignment.account == IBKR_PAPER_ACCOUNT
        and session in ("OVERNIGHT", "EARLY")
        and pending_rev.source_side == "LONG"
        and farm.ibkr.is_gateway_ready(now_utc=now)
        and not farm.ibkr.is_submitter_ready(now_utc=now)
        and farm.ibkr.daily_breaker_allows_entry()
        and _lane_exit_reserve_intact(farm.ibkr, now.timestamp())
    ):
        return False, farm.ibkr.submitter_block_reason(now_utc=now) or "IBKR_SUBMITTER_UNARMED"

    # Re-verify live broker inventory immediately before admission.
    positions = refresh_accounts(farm, now, session, publish=False) or {}
    lock_snap_live = farm.symbol_lock.snapshot()
    if (
        not set(farm.required_accounts).issubset(positions)
        or sym in lock_snap_live
        or src_sym in lock_snap_live
        or any(
            sym in (acct_pos or {}) or src_sym in (acct_pos or {})
            for acct_pos in positions.values()
        )
    ):
        return False, "NOT_CONFIRMED_FLAT"

    # Re-resolve route for the live session (e.g., AFTER_HOURS -> OVERNIGHT inverse substitution).
    pref_lane = farm.lanes.get(pending_rev.preferred_account) or next(iter(farm.lanes.values()))
    ibkr_ready = (
        not is_live_farm
        and session == "OVERNIGHT"
        and pending_rev.source_side == "LONG"
        and farm.ibkr.is_gateway_ready(now_utc=now)
        and farm.ibkr.daily_breaker_allows_entry()
        and _lane_exit_reserve_intact(farm.ibkr, now.timestamp())
    )
    if (
        ibkr_ready
        and lookup_alpaca_paper_borrow([src_sym], pref_lane.trading_client)
        .get(src_sym, {})
        .get("easy_to_borrow")
        is True
    ):
        eff_sym, eff_side, eff_origin = src_sym, "SHORT", "DIRECT_SHORT_ETB"
    else:
        eff_sym, eff_side, eff_origin = resolve_reverse_candidate_for_session(
            pending_rev.to_dict(),
            session=session,
            venue_profile=pref_lane.venue_profile,
        )
    if eff_sym != sym:
        pending_reverses.pop(sym, None)
        pending_reverses[eff_sym] = replace(
            pending_rev,
            reverse_symbol=eff_sym,
            reverse_side=eff_side,
            reverse_origin=_format_live_reverse_origin(
                eff_origin,
                source_origin=pending_rev.reverse_origin,
                is_micro_live_rev=is_micro_live_rev,
                is_conf_scaled_live_rev=is_conf_scaled_live_rev,
            ),
            session=session,
            calibrated_min_trailing_pct=None,
            strategy_assignment=None,
            auto_leverage_decision=None,
        )
        if pending_rev.journal_account:
            _write_reverse_queue(farm.lanes[pending_rev.journal_account], pending_reverses[eff_sym])
        return False, f"REROUTED_TO_{eff_sym}"

    open_sides = _collect_open_symbol_sides(farm, positions=positions, guards=guards)
    if find_opposing_inverse_pair_conflict(eff_sym, eff_side, open_sides) is not None:
        return False, "OPPOSING_INVERSE_PAIR_CONFLICT"

    target_cd = reentry_cooldowns.get(eff_sym)
    ibkr_short = ibkr_ready and eff_side == "SHORT"
    if ibkr_short:
        # Alpaca supplies asset metadata, not admission authority for a different venue.
        # Its fuse must neither disable IBKR planning nor authorize an IBKR order.
        lane = pref_lane
        if (
            target_cd is not None
            and target_cd.closed_side == eff_side
            and not target_cd.is_ready(now)
        ):
            return False, "REENTRY_COOLDOWN_ACTIVE"
    else:
        lane, lane_reason = _select_reverse_lane(
            farm,
            pending_rev,
            origin=eff_origin,
            now_s=now.timestamp(),
            session=session,
            side=eff_side,
            ibkr_ready=ibkr_ready,
        )
        if lane is None:
            return False, lane_reason
        rev_hold_intent: engine.VenueOrderIntent = (
            "OPERATOR_CONFIRMED_ENTRY"
            if (is_micro_live_rev or is_conf_scaled_live_rev)
            else "OWNER_LINEAGE_ENTRY"
        )
        if is_live_farm and (hold_reason := lane.entry_hold_reason(rev_hold_intent)) is not None:
            return False, hold_reason
        opp_cd_secs = float(
            lane.profile.get("opposite_side_cooldown_secs", OPPOSITE_SIDE_REVERSE_COOLDOWN_SECS)
        )
        cd_ok, cd_reason = is_rapid_reentry_ready_for_lane(
            lane,
            target_cd,
            side=eff_side,
            now_utc=now,
            opposite_side_cooldown_secs=opp_cd_secs,
        )
        if not cd_ok:
            if cd_reason in ("REENTRY_COOLDOWN_ACTIVE", "OPPOSITE_SIDE_COOLDOWN_ACTIVE"):
                lane.counters["reentry_cooldown_blocks"] = (
                    lane.counters.get("reentry_cooldown_blocks", 0) + 1
                )
            return False, cd_reason

    if not _cost_calibration_allows_runtime_entry(manifest_dir, environment=farm.environment):
        return False, "TCA_RECALIBRATION_REQUIRED"

    broker = lane.trading_client
    if session == "RTH" and not broker.get_clock().is_open:
        return False, "MARKET_CLOCK_CLOSED"

    asset = broker.get_asset(eff_sym)
    attrs = getattr(asset, "attributes", None) or []
    overnight = "overnight_tradable" in attrs and "overnight_halted" not in attrs
    if not getattr(asset, "tradable", False) or (session == "OVERNIGHT" and not overnight):
        return False, "ASSET_NOT_TRADABLE"

    if eff_side == "SHORT" and not ibkr_ready:
        if session == "OVERNIGHT":
            return False, "OVERNIGHT_SHORT_REFUSED"
        is_etb = (
            lookup_alpaca_paper_borrow([eff_sym], broker).get(eff_sym, {}).get("easy_to_borrow")
        )
        if is_etb is not True:
            fb_sym, fb_side, fb_origin = resolve_reverse_candidate_for_session(
                pending_rev.to_dict(),
                session=session,
                venue_profile=lane.venue_profile,
                borrow_etb=False,
            )
            if fb_sym != eff_sym:
                pending_reverses.pop(sym, None)
                pending_reverses[fb_sym] = replace(
                    pending_rev,
                    reverse_symbol=fb_sym,
                    reverse_side=fb_side,
                    reverse_origin=_format_live_reverse_origin(
                        fb_origin,
                        source_origin=pending_rev.reverse_origin,
                        is_micro_live_rev=is_micro_live_rev,
                        is_conf_scaled_live_rev=is_conf_scaled_live_rev,
                    ),
                    session=session,
                    preferred_account=lane.account,
                    calibrated_min_trailing_pct=None,
                    strategy_assignment=None,
                    auto_leverage_decision=None,
                )
                if pending_rev.journal_account:
                    _write_reverse_queue(
                        farm.lanes[pending_rev.journal_account], pending_reverses[fb_sym]
                    )
                return False, f"HTB_REROUTED_TO_{fb_sym}"
            return False, "SHORT_NOT_ETB"

    quote = data.get_stock_latest_quote(
        StockLatestQuoteRequest(symbol_or_symbols=eff_sym, feed=feed)
    )[eff_sym]
    quote_now = now_utc or datetime.now(UTC)
    bid, ask = Decimal(str(quote.bid_price)), Decimal(str(quote.ask_price))
    if (
        not Decimal("0") < bid <= ask
        or not 0 <= (quote_now - quote.timestamp).total_seconds() <= 5
        or not quote_microstructure_allows_entry(bid, ask, session)
    ):
        return False, "QUOTE_MICROSTRUCTURE_REJECTED"

    cid = (
        "noesis-rev-"
        + hashlib.sha256(
            f"{pending_rev.source_client_id}:{eff_sym}:{eff_side}:{pending_rev.armed_at_utc}".encode()
        ).hexdigest()[:28]
    )
    if pending_rev.journal_account and _reverse_entry_claimed(farm, pending_rev.source_client_id):
        _write_reverse_queue(farm.lanes[pending_rev.journal_account], pending_rev, clear=True)
        pending_reverses.pop(sym, None)
        return False, "REVERSE_ALREADY_JOURNALED"
    for other in farm.lanes.values():
        if not other.duckdb_path.is_file():
            continue
        with open_bounded_duckdb(other.duckdb_path, read_only=True) as db:
            if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                continue
            if db.execute(
                "SELECT 1 FROM paper_entry_decisions WHERE client_order_id=? OR "
                "(symbol=? AND closed_at IS NULL)",
                [cid, eff_sym],
            ).fetchone():
                if pending_rev.journal_account is None:
                    pending_reverses.pop(sym, None)
                return False, "DUPLICATE_OR_OPEN_IN_LEDGER"
            if db.execute(
                "SELECT 1 FROM paper_entry_decisions WHERE symbol=? AND side=? "
                "AND closed_at>now()-INTERVAL '60 seconds'",
                [eff_sym, eff_side],
            ).fetchone():
                lane.counters["reentry_cooldown_blocks"] = (
                    lane.counters.get("reentry_cooldown_blocks", 0) + 1
                )
                return False, "REENTRY_COOLDOWN_ACTIVE"

    effective_origin = eff_origin
    if "REVERSE" not in effective_origin:
        effective_origin = f"{effective_origin}_AUTO_REVERSE"
    effective_origin = _format_live_reverse_origin(
        effective_origin,
        source_origin=pending_rev.reverse_origin,
        is_micro_live_rev=is_micro_live_rev,
        is_conf_scaled_live_rev=is_conf_scaled_live_rev,
    )

    annual_borrow_rate: Decimal | None = None
    prior_close: Decimal | None = None
    if "INVERSE_HEDGE_" in effective_origin:
        annual_borrow_rate = Decimal(str(INVERSE_ETF_ANNUAL_EXPENSE_RATES.get(eff_sym, 0.0)))
        prior_close = _lookup_mover_prior_close(manifest_dir, eff_sym) or Decimal(str(trade.price))

    if not _cost_calibration_allows_runtime_entry(manifest_dir, environment=farm.environment):
        return False, "TCA_RECALIBRATION_REQUIRED"

    rev_cal_trail = pending_rev.calibrated_min_trailing_pct
    plan = None
    target_natr = pending_rev.natr_pct
    target_spread_bps = (
        (ask - bid) * Decimal("20000") / (bid + ask) if (bid + ask) > 0 else pending_rev.spread_bps
    )
    if not is_live_farm:
        if eff_sym != pending_rev.source_symbol:
            target_row = _lookup_mover_entry(manifest_dir, eff_sym)
            raw_target_natr = target_row.get("natr_pct") if target_row is not None else None
            if raw_target_natr is not None and not isinstance(raw_target_natr, bool):
                parsed_natr = Decimal(str(raw_target_natr))
                if parsed_natr.is_finite() and parsed_natr > 0:
                    target_natr = parsed_natr
        if rev_cal_trail is None:
            rev_cal_trail = _parse_calibrated_min_trailing_pct(
                _load_calibration_trails_from_dir(manifest_dir).get(eff_sym)
            )
        plan = resolve_lane_entry_plan(
            {lane.account: lane},
            symbol=eff_sym,
            side=eff_side,
            session=session,
            origin=eff_origin,
            archetype=pending_rev.archetype,
            conviction_stage=pending_rev.conviction_stage,
            market_rows={
                eff_sym: {
                    "last_price": ask if eff_side == "LONG" else bid,
                    "natr_pct": target_natr,
                    "spread_bps": target_spread_bps,
                    "min_trailing_pct": rev_cal_trail,
                }
            },
            symbol_lock=farm.symbol_lock,
            ibkr=farm.ibkr,
            ibkr_ready=ibkr_ready,
            now_s=now.timestamp(),
            manifest_dir=manifest_dir,
        )
        if (
            plan is None
            or (plan.symbol, plan.side) != (eff_sym, eff_side)
            or (ibkr_short and plan.account != IBKR_PAPER_ACCOUNT)
        ):
            return False, "PAPER_ASSIGNMENT_UNAVAILABLE"
        if plan.account == IBKR_PAPER_ACCOUNT:
            pending_reverses[sym] = replace(pending_rev, strategy_assignment=plan)
            if not farm.ibkr.is_submitter_ready(now_utc=now):
                return (
                    False,
                    farm.ibkr.submitter_block_reason(now_utc=now) or "IBKR_SUBMITTER_UNARMED",
                )
            ibkr_cid = (
                "noesis-ibkr-rev-"
                + hashlib.sha256(
                    f"{pending_rev.source_client_id}:{eff_sym}:{eff_side}:{pending_rev.armed_at_utc}".encode()
                ).hexdigest()[:24]
            )
            ibkr_res = farm.ibkr.submit_guarded_entry(
                symbol=eff_sym,
                side=eff_side,
                ref_price=ask if eff_side == "LONG" else bid,
                natr_pct=plan.natr_pct,
                session=session,
                origin=plan.origin or "PEAK_CLIMAX_AUTO_REVERSE",
                entry_plan=plan,
                client_order_id=ibkr_cid,
                now_utc=now,
            )
            if ibkr_res.get("admitted") is not True:
                return False, str(ibkr_res.get("reason") or "IBKR_NATIVE_SUBMIT_REFUSED")
            if pending_rev.journal_account is not None:
                _write_reverse_queue(
                    farm.lanes[pending_rev.journal_account], pending_rev, clear=True
                )
            pending_reverses.pop(sym, None)
            return True, "IBKR_NATIVE_ORDER_SUBMITTED"
    rev_conf_risk_pct: Decimal | None = None
    rev_conf_notional_pct: Decimal | None = None
    rev_quality_tier: str | None = None
    rev_max_qty: int | None = MICRO_LIVE_MAX_QTY if is_micro_live_rev else None
    rev_fb_env: Literal["PAPER", "LIVE"] = "LIVE" if is_live_farm else "PAPER"
    rev_fb_gate = evaluate_symbol_feedback_gate(
        manifest_dir, eff_sym, lane_account=lane.account, environment=rev_fb_env
    )
    if rev_fb_gate.get("allowed") is not True:
        lane.counters["disarmed_false_alarms"] = lane.counters.get("disarmed_false_alarms", 0) + 1
        return False, "COMPOUNDING_BLEED_QUARANTINE"
    if (
        not is_live_farm
        and plan is not None
        and rev_fb_gate.get("policy_present")
        and rev_fb_gate.get("observational_only") is not True
    ):
        rev_fb_mult = Decimal(str(rev_fb_gate.get("notional_multiplier", "1")))
        if not rev_fb_gate.get("auto_leverage_allowed", True):
            plan = plan.model_copy(update={"auto_leverage": None, "opportunity_leverage": None})
        if rev_fb_mult < Decimal("1") and plan.confidence_notional_pct is None:
            rev_conf_notional_pct = _feedback_notional(
                lane.profile["max_notional_pct"], rev_fb_mult
            )
            if rev_conf_notional_pct <= 0:
                return False, "FEEDBACK_NOTIONAL_ZERO"
    rev_dec: dict[str, Any] | None = None
    rev_mtf_sync: dict[str, Any] | None = None
    rev_macro_regime: int | None = None
    rev_meta: dict[str, Any] = {}
    if is_live_farm:
        rev_row, rev_mtf_sync, rev_market_rows = _lookup_mover_context(manifest_dir, eff_sym)
        _, rev_macro_regime = _load_mtf_sync_from_dir(manifest_dir)
        has_mover_score = rev_row is not None
        reconcile_rev_meta_chk = pending_rev.reconcile_reverse_decision
        explicit_climax_flag = (
            reconcile_rev_meta_chk.get("climax_confirmed")
            if isinstance(reconcile_rev_meta_chk, Mapping)
            and "climax_confirmed" in reconcile_rev_meta_chk
            else None
        )
        climax_confirmed = (explicit_climax_flag is True) or (
            isinstance(rev_row, Mapping) and rev_row.get("peak_confirmed") is True
        )
        if rev_row is not None:
            rev_meta = dict(rev_row)
            rev_meta.setdefault("spread_bps", str(target_spread_bps))
        else:
            rev_meta = {
                "symbol": eff_sym,
                "last_price": str(ask if eff_side == "LONG" else bid),
                "spread_bps": str(target_spread_bps),
                "symbol_quality_tier": "TIER_3_SMALL_CAP_OR_WIDE_SPREAD",
            }
            if climax_confirmed or (
                explicit_climax_flag is not False and eff_sym not in _INVERSE_HEDGE_SYMBOLS
            ):
                rev_meta["peak_confirmed"] = True
        sync_state_up = str((rev_mtf_sync or {}).get("mtf_sync_state") or "").strip().upper()
        dyn_live_on = is_live_dynamic_confidence_sizing_enabled()
        if (
            dyn_live_on
            and eff_sym in _INVERSE_HEDGE_SYMBOLS
            and eff_side == "LONG"
            and sync_state_up in {"STRONG_LONG", "PULLBACK_LONG_DIP"}
            and not climax_confirmed
        ):
            lane.counters["disarmed_false_alarms"] = (
                lane.counters.get("disarmed_false_alarms", 0) + 1
            )
            return False, "MTF_GREEN_TAPE_COUNTERTREND_DISARMED"
        rev_dec = evaluate_mtf_decisive_entry(
            rev_meta,
            mtf_sync=rev_mtf_sync,
            market_rows=rev_market_rows,
            side=eff_side,
            manifest_dir=manifest_dir,
            lane_account=lane.account,
        )
        if (
            dyn_live_on
            and eff_sym in _INVERSE_HEDGE_SYMBOLS
            and eff_side == "LONG"
            and sync_state_up in {"STRONG_LONG", "PULLBACK_LONG_DIP"}
            and float(rev_dec["decisive_confidence_score"]) < 70.0
        ):
            lane.counters["disarmed_false_alarms"] = (
                lane.counters.get("disarmed_false_alarms", 0) + 1
            )
            return False, "MTF_GREEN_TAPE_COUNTERTREND_DISARMED"
        if not rev_dec["admitted"]:
            lane.counters["disarmed_false_alarms"] = (
                lane.counters.get("disarmed_false_alarms", 0) + 1
            )
            if "HOLD_SPARSE_EVIDENCE" in rev_dec["disarm_reasons"]:
                return False, "HOLD_SPARSE_EVIDENCE"
            return False, "MTF_LOW_CONFIDENCE_DISARMED"
        rev_quality_tier = str(rev_dec["symbol_quality_tier"])
        eff_unprotected = (
            int(unprotected_shares_count)
            if unprotected_shares_count is not None
            else _read_unprotected_shares_count(manifest_dir)
        )
        if is_conf_scaled_live_rev:
            open_live_notional = _open_live_notional_usd(guards)
            rev_dyn = resolve_dynamic_confidence_sizing(
                rev_dec,
                environment="LIVE",
                lane_profile=lane.profile,
                equity=lane.start_equity,
                current_open_notional_usd=open_live_notional,
                manifest_dir=manifest_dir,
                symbol=eff_sym,
                lane_account=lane.account,
            )
            if not rev_dyn["admitted"]:
                lane.counters["disarmed_false_alarms"] = (
                    lane.counters.get("disarmed_false_alarms", 0) + 1
                )
                return False, "MTF_LOW_CONFIDENCE_DISARMED"
            rev_conf_risk_pct = rev_dyn["risk_per_trade_pct"]
            rev_conf_notional_pct = rev_dyn["max_notional_pct"]
            clamp_to_one = (
                bool(rev_dyn["force_qty_one"])
                or not has_mover_score
                or rev_quality_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
            )
            rev_max_qty = MICRO_LIVE_MAX_QTY if clamp_to_one else None
        elif (
            is_micro_live_rev
            or not has_mover_score
            or rev_quality_tier == "TIER_3_SMALL_CAP_OR_WIDE_SPREAD"
        ):
            rev_max_qty = MICRO_LIVE_MAX_QTY
        if (rev_max_qty is None or rev_max_qty > MICRO_LIVE_MAX_QTY) and eff_unprotected != 0:
            return False, "UNPROTECTED_SHARES_PRESENT"

    res = lane.submit_guarded_entry(
        symbol=eff_sym,
        side=eff_side,
        ref_price=ask if eff_side == "LONG" else bid,
        arrival_price=(bid + ask) / Decimal("2"),
        decision_price=Decimal(str(trade.price)),
        natr_pct=target_natr,
        session=session,
        origin=effective_origin,
        client_order_id=cid,
        lineage_parent_id=pending_rev.source_client_id if pending_rev.journal_account else None,
        reverse_decision=pending_rev.reconcile_reverse_decision,
        overnight_tradable=overnight,
        annual_borrow_rate=annual_borrow_rate,
        prior_close=prior_close,
        now_s=now.timestamp(),
        entry_authority=pending_rev.entry_authority,
        max_qty=rev_max_qty,
        entry_plan=plan,
        asset_margin_policy=conviction.extract_asset_margin_policy(
            asset, side=eff_side, symbol=eff_sym
        ),
        confidence_risk_pct=rev_conf_risk_pct,
        confidence_notional_pct=rev_conf_notional_pct,
        symbol_quality_tier=rev_quality_tier,
    )
    if not res:
        return False, "SUBMIT_REJECTED"

    if pending_rev.journal_account:
        _write_reverse_queue(farm.lanes[pending_rev.journal_account], pending_rev, clear=True)
    pending_reverses.pop(sym, None)
    lane.counters["auto_reverses_dispatched"] = lane.counters.get("auto_reverses_dispatched", 0) + 1
    parent = broker.get_order_by_id(res["broker_order_id"], GetOrderByIdRequest(nested=True))
    stop = Decimal(str(res["stop_price"]))
    if is_live_farm and rev_cal_trail is None:
        rev_cal_trail = _parse_calibrated_min_trailing_pct(
            _load_calibration_trails_from_dir(manifest_dir).get(eff_sym)
        )
    reconcile_rev_meta = (
        dict(pending_rev.reconcile_reverse_decision)
        if isinstance(pending_rev.reconcile_reverse_decision, Mapping)
        else None
    )
    guards[eff_sym] = Guard(
        lane,
        cid,
        eff_sym,
        eff_side,
        stop,
        stop,
        target_natr,
        session,
        False,
        parent,
        spread_bps=target_spread_bps,
        calibrated_min_trailing_pct=rev_cal_trail,
        strategy_assignment=plan,
        entry_origin=effective_origin,
        reconcile_reverse_decision=reconcile_rev_meta,
        entry_authority=pending_rev.entry_authority,
        macro_regime=rev_macro_regime,
        lossless_trailing_profile=(
            pending_rev.lossless_trailing_profile or "4_TIER_LOSSLESS_PROGRESSIVE"
        ),
        early_second_stage=pending_rev.early_second_stage,
        mtf_sync_score=pending_rev.mtf_sync_score,
        auto_leverage_decision=(
            plan.opportunity_leverage
            if (
                plan is not None
                and plan.opportunity_leverage is not None
                and plan.opportunity_leverage.symbol == eff_sym
                and plan.opportunity_leverage.side == eff_side
            )
            else (
                pending_rev.auto_leverage_decision
                if (
                    pending_rev.auto_leverage_decision is not None
                    and pending_rev.auto_leverage_decision.symbol == pending_rev.reverse_symbol
                    and pending_rev.auto_leverage_decision.side == pending_rev.reverse_side
                    and pending_rev.auto_leverage_decision.symbol == eff_sym
                    and pending_rev.auto_leverage_decision.side == eff_side
                )
                else None
            )
        ),
    )
    if rev_dec is not None or rev_mtf_sync is not None or rev_macro_regime is not None:
        _sync_guard_pyramid_metadata(
            guards[eff_sym],
            macro_regime=rev_macro_regime,
            row_meta=(
                rev_meta
                | ({"_decisive_decision": rev_dec} if rev_dec is not None else {})
                | ({"_mtf_sync_doc": rev_mtf_sync} if rev_mtf_sync is not None else {})
            ),
        )
    guards[eff_sym].fetch()
    if reconcile_rev_meta is not None:
        guards[eff_sym].save()
    init_px = (
        Decimal(str(trade.price))
        if str(getattr(trade, "symbol", "")).strip().upper() == eff_sym
        else (ask if eff_side == "LONG" else bid)
    )
    drive_guard_price(
        guards[eff_sym],
        init_px,
        session,
        trade_ts=getattr(trade, "timestamp", None) or now,
        source="STREAM"
        if str(getattr(trade, "symbol", "")).strip().upper() == eff_sym
        else "REST_QUOTE",
        now_utc=now,
    )
    if session == "RTH":
        guard = guards[eff_sym]
        if not guard.child or (
            Decimal(guard.child.stop_price) < stop
            if eff_side == "LONG"
            else Decimal(guard.child.stop_price) > stop
        ):
            if guard.parent.status.value not in TERMINAL | {"pending_cancel"}:
                lane.broker_cancel(guard.parent.id)
            raise RuntimeError("Broker did not confirm the requested OTO stop")
    return True, "AUTO_REVERSE_DISPATCHED"


def _load_calibration_trails_from_dir(manifest_dir: Path) -> dict[str, float]:
    """Load PIT-validated per-symbol min_trailing_pct table from manifest_dir fail-closed."""
    cal_path = manifest_dir / "historical_extreme_mover_calibration_manifest.json"
    if not cal_path.is_file():
        return {}
    _, sym_trails, _ = load_extreme_mover_calibration(cal_path)
    return sym_trails


def _supervises_live_venue(venue_profile: str | None) -> bool:
    """``None`` supervises the paper farm, the tiered live venue the live lane; else refuse."""
    if venue_profile is None:
        return False
    requested = venue_profile.strip().upper() if isinstance(venue_profile, str) else ""
    if requested == engine.LIVE_TIERED_VENUE_ID:
        return True
    if requested:
        # Any other live venue keeps the engine's own refusal text.
        engine.validate_venue_order_capability(requested)
    raise ValueError(
        "run_execution supervises the paper farm (venue_profile=None) or "
        f"{engine.LIVE_TIERED_VENUE_ID}, got {venue_profile!r}"
    )


def _verified_live_tier3_opt_in() -> bool:
    """Run the runner's live-environment check; its result is the owner's tier-3 opt-in.

    Resolved at call time, so a tree whose runner has no such check cannot supervise live.
    """
    verify = getattr(runner, "verify_live_environment", None)
    if not callable(verify):
        raise PermissionError(
            "Refused live supervision: runner.verify_live_environment is unavailable"
        )
    opt_in = verify()
    if not isinstance(opt_in, bool):
        raise PermissionError(
            "Refused live supervision: the live environment check returned no tier-3 opt-in"
        )
    return opt_in


def _live_evidence_dir(manifest_dir: Path, shared_dir: Path | None) -> Path:
    """The shared (paper) directory the live process reads from and never writes to."""
    if shared_dir is None:
        raise ValueError("Live supervision requires shared_dir, the manifest directory it reads")
    own, shared = manifest_dir.resolve(), shared_dir.resolve()
    if own == shared or own.is_relative_to(shared):
        raise PermissionError(
            "Refused live supervision inside the shared manifest directory; "
            "live manifests are kept separate."
        )
    return shared_dir


def _coerce_ws_ts_ns(raw_ts: Any) -> int | None:
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, int):
        return raw_ts
    if isinstance(raw_ts, float):
        return int(raw_ts) if math.isfinite(raw_ts) else None
    if isinstance(raw_ts, datetime):
        dt = raw_ts.replace(tzinfo=UTC) if raw_ts.tzinfo is None else raw_ts.astimezone(UTC)
        return int(dt.timestamp() * 1_000_000_000)
    if isinstance(raw_ts, str):
        dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
        dt_utc = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
        return int(dt_utc.timestamp() * 1_000_000_000)
    return None


class LiveMTFSyncBuffer:
    """Thread-safe causal multi-interval (`1s..1D`) WS bar/trade/quote sync buffer."""

    def __init__(self, *, max_bars_per_interval: int = 240) -> None:
        self._lock = threading.Lock()
        self._max_bars = max(16, int(max_bars_per_interval))
        self._bars: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
        self._provider_bars: dict[tuple[str, str], dict[int, dict[str, Any]]] = {}
        self._quotes: dict[str, dict[str, Any]] = {}
        self._last_feed_event: dict[DataFeed, datetime] = {}
        self._last_trade_utc: dict[str, str] = {}
        self._last_quote_utc: dict[str, str] = {}
        self._last_bar_utc: dict[str, str] = {}
        self._symbol_feed: dict[str, str] = {}
        self._revising_slots: dict[tuple[str, str], dict[str, Any]] = {}
        self._revising_buckets: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._last_trade_px: dict[str, float] = {}
        self._last_trade_side: dict[str, int] = {}
        self._halted_symbols: dict[str, dict[str, Any]] = {}

    def _trim_buckets(self, buckets: dict[int, dict[str, Any]]) -> None:
        while len(buckets) > self._max_bars:
            oldest = min(buckets)
            buckets.pop(oldest, None)

    def evict_unsubscribed(self, active_symbols: Iterable[str]) -> int:
        """Evict unsubscribed symbols from all buffer maps to bound manifest & heap RAM."""
        raw_keep = {str(s).strip().upper() for s in active_symbols if str(s or "").strip()}
        if raw_keep == {"*"}:
            return 0
        keep = {s for s in raw_keep if s != "*"}
        now_ns = time.time_ns()
        evicted: set[str] = set()
        with self._lock:
            for k in [k for k in self._bars if k[0] not in keep]:
                self._bars.pop(k, None)
                evicted.add(k[0])
            for k in [k for k in self._provider_bars if k[0] not in keep]:
                self._provider_bars.pop(k, None)
                evicted.add(k[0])
            for map_ref in (
                self._quotes,
                self._last_trade_utc,
                self._last_quote_utc,
                self._last_bar_utc,
                self._symbol_feed,
                self._last_trade_px,
                self._last_trade_side,
            ):
                for s in [s for s in map_ref if s not in keep]:
                    map_ref.pop(s, None)
                    evicted.add(s)
            for k in [k for k in self._revising_slots if k[0] not in keep]:
                self._revising_slots.pop(k, None)
                evicted.add(k[0])
            for bk in [bk for bk in self._revising_buckets if bk[0] not in keep]:
                self._revising_buckets.pop(bk, None)
                evicted.add(bk[0])
            for s, st in list(self._halted_symbols.items()):
                if s not in keep and not st.get("halted"):
                    cd_until = st.get("cooldown_until_ns")
                    if cd_until is None or now_ns >= int(cd_until):
                        self._halted_symbols.pop(s, None)
        return len(evicted)

    def on_trading_status(self, status: Any, *, feed: DataFeed | None = None) -> None:
        """Track SIP/CTA/UTP TradingStatus halts and 60s post-resume cooldowns."""
        raw_sym = (
            status.get("symbol") or status.get("S")
            if isinstance(status, Mapping)
            else getattr(status, "symbol", None)
        )
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            return
        raw_code = (
            status.get("status_code") or status.get("sc")
            if isinstance(status, Mapping)
            else (getattr(status, "status_code", None) or getattr(status, "sc", None))
        )
        code = str(getattr(raw_code, "value", raw_code) or "").strip().upper()
        if not code:
            return
        raw_ts = (
            status.get("timestamp") or status.get("t")
            if isinstance(status, Mapping)
            else (getattr(status, "timestamp", None) or getattr(status, "t", None))
        )
        ts_ns = _coerce_ws_ts_ns(raw_ts) or time.time_ns()
        ev_iso = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC).isoformat()
        with self._lock:
            if code in {"H", "P", "Q", "M", "D"}:
                self._halted_symbols[sym] = {
                    "symbol": sym,
                    "halted": True,
                    "status_code": code,
                    "updated_at_utc": ev_iso,
                    "resumed_at_ns": None,
                    "cooldown_until_ns": None,
                }
            elif code == "T":
                prev = self._halted_symbols.get(sym)
                if prev is not None and prev.get("halted"):
                    cd_ns = ts_ns + int(TRADING_STATUS_RESUME_COOLDOWN_SECS * 1_000_000_000)
                    self._halted_symbols[sym] = {
                        "symbol": sym,
                        "halted": False,
                        "status_code": code,
                        "updated_at_utc": ev_iso,
                        "resumed_at_ns": ts_ns,
                        "cooldown_until_ns": cd_ns,
                    }
            if feed is not None:
                ev_dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC)
                prev_dt = self._last_feed_event.get(feed)
                self._last_feed_event[feed] = ev_dt if prev_dt is None else max(prev_dt, ev_dt)

    def is_symbol_halted_or_cooling(
        self, symbol: str, *, now_ns: int | None = None
    ) -> tuple[bool, str | None]:
        """Return ``(blocked, reason)`` when symbol is halted or inside 60s resume cooldown."""
        sym = str(symbol or "").strip().upper()
        if not sym:
            return False, None
        eff_now = time.time_ns() if now_ns is None else int(now_ns)
        with self._lock:
            st = self._halted_symbols.get(sym)
            if st is None:
                return False, None
            if st.get("halted"):
                return True, "TRADING_STATUS_HALTED"
            cd_until = st.get("cooldown_until_ns")
            if cd_until is not None and eff_now < int(cd_until):
                return True, "TRADING_STATUS_RESUME_COOLDOWN"
            self._halted_symbols.pop(sym, None)
            return False, None

    def latest_closed_bar_close_utc(
        self, symbol: str, *, as_of_utc: datetime | None = None
    ) -> str | None:
        """Newest closed WS bar close UTC ISO string for ``symbol`` (strictly ``<= as_of_utc``)."""
        sym = str(symbol or "").strip().upper()
        if not sym:
            return None
        cutoff_ns = (
            int(as_of_utc.astimezone(UTC).timestamp() * 1_000_000_000)
            if as_of_utc is not None
            else time.time_ns()
        )
        best_close_ns: int | None = None
        with self._lock:
            for iv in ("1s", "5s", "15s", "30s", "1m"):
                iv_ns = MTF_SYNC_INTERVAL_NS[iv]
                for store in (self._provider_bars, self._bars):
                    buckets = store.get((sym, iv))
                    if not buckets:
                        continue
                    for b_ns in buckets:
                        close_ns = int(b_ns) + iv_ns
                        if close_ns <= cutoff_ns and (
                            best_close_ns is None or close_ns > best_close_ns
                        ):
                            best_close_ns = close_ns
        if best_close_ns is None:
            return None
        return datetime.fromtimestamp(best_close_ns / 1_000_000_000, tz=UTC).isoformat()

    def has_fresh_ws_activity(
        self,
        symbol: str,
        *,
        now_utc: datetime,
        max_age_secs: float = PAPER_WS_ENTRY_PRINT_MAX_AGE_SECS,
    ) -> bool:
        """True when ``symbol`` has a live WS quote, bar, or trade within ``max_age_secs``."""
        sym = str(symbol or "").strip().upper()
        if not sym:
            return False
        with self._lock:
            stamps = (
                self._last_quote_utc.get(sym),
                self._last_bar_utc.get(sym),
                self._last_trade_utc.get(sym),
            )
        for raw in stamps:
            dt = _parse_iso_utc_safe(raw)
            if dt is not None and -1.0 <= (now_utc - dt).total_seconds() <= max_age_secs:
                return True
        return False

    def on_trade(self, trade: Any, *, feed: DataFeed | None = None) -> None:
        raw_sym = (
            trade.get("symbol") or trade.get("S")
            if isinstance(trade, Mapping)
            else getattr(trade, "symbol", None)
        )
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            return
        raw_px = trade.get("price") if isinstance(trade, Mapping) else getattr(trade, "price", None)
        if raw_px is None and isinstance(trade, Mapping):
            raw_px = trade.get("p")
        try:
            px = float(raw_px) if raw_px is not None else 0.0
        except (ValueError, TypeError):
            px = 0.0
        if not math.isfinite(px) or px <= 0.0:
            return
        raw_sz = trade.get("size") if isinstance(trade, Mapping) else getattr(trade, "size", None)
        if raw_sz is None and isinstance(trade, Mapping):
            raw_sz = trade.get("s")
        try:
            sz = max(0.0, float(raw_sz)) if raw_sz is not None else 0.0
        except (ValueError, TypeError):
            sz = 0.0
        raw_ts = (
            trade.get("timestamp")
            or trade.get("t")
            or trade.get("timestamp_ns")
            or trade.get("t_ns")
            if isinstance(trade, Mapping)
            else (
                getattr(trade, "timestamp", None)
                or getattr(trade, "t", None)
                or getattr(trade, "timestamp_ns", None)
                or getattr(trade, "t_ns", None)
            )
        )
        ts_ns = _coerce_ws_ts_ns(raw_ts)
        if ts_ns is None:
            return
        sess = engine.classify_us_equity_session_et(ts_ns)
        ev_dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC)
        raw_exch = (
            trade.get("exchange") or trade.get("x")
            if isinstance(trade, Mapping)
            else (getattr(trade, "exchange", None) or getattr(trade, "x", None))
        )
        exch_u = str(getattr(raw_exch, "value", raw_exch) or "").strip().upper()
        raw_conds = (
            trade.get("conditions") or trade.get("c")
            if isinstance(trade, Mapping)
            else (getattr(trade, "conditions", None) or getattr(trade, "c", None))
        )
        conds_set: set[str] = set()
        if isinstance(raw_conds, str):
            conds_set = {c.strip().upper() for c in raw_conds.split(",") if c.strip()}
        elif isinstance(raw_conds, Iterable):
            conds_set = {str(c).strip().upper() for c in raw_conds if str(c or "").strip()}
        is_trf = exch_u == "D"
        is_iso = "F" in conds_set

        feed_val = feed.value.lower() if feed is not None else None
        with self._lock:
            # Causal Lee-Ready midpoint + tick-rule buy/sell classification (no future NBBO).
            q_rec = self._quotes.get(sym)
            side_sign = 0
            vol_source = "TICK_RULE"
            if q_rec is not None:
                q_ts_ns = int(q_rec.get("timestamp_ns", 0))
                q_age_ns = ts_ns - q_ts_ns
                q_bid = float(q_rec.get("bid_price", 0.0))
                q_ask = float(q_rec.get("ask_price", 0.0))
                if 0 <= q_age_ns <= 5_000_000_000 and q_bid > 0.0 and q_ask >= q_bid:
                    q_mid = 0.5 * (q_bid + q_ask)
                    if px >= q_ask or px > q_mid:
                        side_sign = 1
                        vol_source = "LEE_READY_QUOTE"
                    elif px <= q_bid or px < q_mid:
                        side_sign = -1
                        vol_source = "LEE_READY_QUOTE"
            if side_sign == 0:
                prev_px = self._last_trade_px.get(sym)
                if prev_px is not None:
                    if px > prev_px:
                        side_sign = 1
                    elif px < prev_px:
                        side_sign = -1
                    else:
                        side_sign = self._last_trade_side.get(sym, 1)
                else:
                    side_sign = 1
                vol_source = "TICK_RULE"
            self._last_trade_px[sym] = px
            self._last_trade_side[sym] = side_sign
            buy_sz = sz if side_sign > 0 else 0.0
            sell_sz = sz if side_sign < 0 else 0.0
            trf_sz = sz if is_trf else 0.0
            iso_sz = sz if is_iso else 0.0
            lr_inc = 1 if vol_source == "LEE_READY_QUOTE" else 0
            tr_inc = 1 if vol_source == "TICK_RULE" else 0
            for iv in MTF_SYNC_INTERVALS:
                iv_ns = MTF_SYNC_INTERVAL_NS[iv]
                bucket_ns = (ts_ns // iv_ns) * iv_ns
                buckets = self._bars.setdefault((sym, iv), {})
                rec = buckets.get(bucket_ns)
                if rec is None:
                    buckets[bucket_ns] = {
                        "symbol": sym,
                        "timestamp_ns": bucket_ns,
                        "max_ts_ns": ts_ns,
                        "open": px,
                        "high": px,
                        "low": px,
                        "close": px,
                        "volume": sz,
                        "buy_volume": buy_sz,
                        "sell_volume": sell_sz,
                        "trf_volume": trf_sz,
                        "iso_volume": iso_sz,
                        "lee_ready_quote_trades": lr_inc,
                        "tick_rule_trades": tr_inc,
                        "_pv": px * sz,
                        "trade_count": 1,
                        "session": sess,
                        "feed": feed_val,
                        "is_trade_synthesized": True,
                        "finality_source": "trade_synthesized_unattested",
                    }
                    self._trim_buckets(buckets)
                else:
                    rec["max_ts_ns"] = max(int(rec.get("max_ts_ns", ts_ns)), ts_ns)
                    rec["high"] = max(rec["high"], px)
                    rec["low"] = min(rec["low"], px)
                    rec["close"] = px
                    rec["volume"] += sz
                    rec["buy_volume"] = float(rec.get("buy_volume", 0.0)) + buy_sz
                    rec["sell_volume"] = float(rec.get("sell_volume", 0.0)) + sell_sz
                    rec["trf_volume"] = float(rec.get("trf_volume", 0.0)) + trf_sz
                    rec["iso_volume"] = float(rec.get("iso_volume", 0.0)) + iso_sz
                    rec["lee_ready_quote_trades"] = (
                        int(rec.get("lee_ready_quote_trades", 0)) + lr_inc
                    )
                    rec["tick_rule_trades"] = int(rec.get("tick_rule_trades", 0)) + tr_inc
                    rec["_pv"] += px * sz
                    rec["trade_count"] += 1
                    rec["finality_source"] = "trade_synthesized_unattested"
                    rec["is_trade_synthesized"] = True
                    if feed_val is not None and rec.get("feed") is None:
                        rec["feed"] = feed_val
            self._last_trade_utc[sym] = ev_dt.isoformat()
            if feed is not None:
                self._symbol_feed[sym] = feed.value
                prev = self._last_feed_event.get(feed)
                self._last_feed_event[feed] = ev_dt if prev is None else max(prev, ev_dt)

    def on_bar(
        self,
        bar: Any,
        *,
        interval: str = "1m",
        feed: DataFeed | None = None,
        is_updated: bool = False,
    ) -> None:
        if interval not in MTF_SYNC_INTERVAL_NS:
            return
        raw_sym = (
            bar.get("symbol") or bar.get("S")
            if isinstance(bar, Mapping)
            else getattr(bar, "symbol", None)
        )
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            return
        raw_cl = bar.get("close") if isinstance(bar, Mapping) else getattr(bar, "close", None)
        if raw_cl is None and isinstance(bar, Mapping):
            raw_cl = bar.get("c")
        try:
            cl = float(raw_cl) if raw_cl is not None else 0.0
        except (ValueError, TypeError):
            cl = 0.0
        if not math.isfinite(cl) or cl <= 0.0:
            return
        raw_ts = (
            bar.get("timestamp") or bar.get("t") or bar.get("timestamp_ns") or bar.get("t_ns")
            if isinstance(bar, Mapping)
            else (
                getattr(bar, "timestamp", None)
                or getattr(bar, "t", None)
                or getattr(bar, "timestamp_ns", None)
                or getattr(bar, "t_ns", None)
            )
        )
        ts_ns = _coerce_ws_ts_ns(raw_ts)
        if ts_ns is None:
            return

        def _fval(attr: str, short: str, default: float) -> float:
            v = bar.get(attr) if isinstance(bar, Mapping) else getattr(bar, attr, None)
            if v is None and isinstance(bar, Mapping):
                v = bar.get(short)
            try:
                fv = float(v) if v is not None else default
                return fv if math.isfinite(fv) else default
            except (ValueError, TypeError):
                return default

        op = _fval("open", "o", cl)
        hi = max(_fval("high", "h", cl), op, cl)
        lo = min(_fval("low", "l", cl), op, cl)
        vol = max(0.0, _fval("volume", "v", 0.0))
        vw = _fval("vwap", "vw", cl)
        tc = max(1, int(_fval("trade_count", "n", 1.0)))
        iv_ns = MTF_SYNC_INTERVAL_NS[interval]
        bucket_ns = (ts_ns // iv_ns) * iv_ns
        sess = engine.classify_us_equity_session_et(bucket_ns)
        ev_dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC)

        feed_val = feed.value.lower() if feed is not None else None
        with self._lock:
            buckets = self._provider_bars.setdefault((sym, interval), {})
            prev_rec = buckets.get(bucket_ns)
            rev_count = (
                int(prev_rec.get("revision_count", 0)) + (1 if is_updated else 0)
                if prev_rec is not None
                else (1 if is_updated else 0)
            )
            buckets[bucket_ns] = {
                "symbol": sym,
                "timestamp_ns": bucket_ns,
                "max_ts_ns": ts_ns,
                "open": op,
                "high": hi,
                "low": lo,
                "close": cl,
                "volume": vol,
                "_pv": (vw if vw > 0.0 else cl) * vol,
                "trade_count": tc,
                "session": sess,
                "feed": feed_val,
                "is_trade_synthesized": False,
                "revision_count": rev_count,
                "is_updated": bool(is_updated),
                "finality_source": (
                    "alpaca_stream_updated_bar" if is_updated else "alpaca_stream_closed_bar"
                ),
            }
            self._trim_buckets(buckets)
            self._last_bar_utc[sym] = ev_dt.isoformat()
            bkey = (sym, interval, bucket_ns)
            if is_updated:
                rev_entry = {
                    "symbol": sym,
                    "interval": interval,
                    "bucket_start_ns": bucket_ns,
                    "bar_open_utc": datetime.fromtimestamp(
                        bucket_ns / 1_000_000_000, tz=UTC
                    ).isoformat(),
                    "bar_close_utc": datetime.fromtimestamp(
                        (bucket_ns + iv_ns) / 1_000_000_000, tz=UTC
                    ).isoformat(),
                    "revision_count": rev_count,
                    "is_revising": True,
                    "updated_at_utc": ev_dt.isoformat(),
                }
                self._revising_buckets[bkey] = rev_entry
            else:
                self._revising_buckets.pop(bkey, None)
            # Evict stale or trimmed revising buckets so Mode 2/3 bars never stall indefinitely.
            max_rev_age_ns = max(3 * iv_ns, 180_000_000_000)
            for rk in [
                rk
                for rk in self._revising_buckets
                if rk[0] == sym
                and rk[1] == interval
                and (rk[2] not in buckets or (bucket_ns - rk[2]) > max_rev_age_ns)
            ]:
                self._revising_buckets.pop(rk, None)
            active_for_slot = [
                v
                for (s, iv_k, _), v in self._revising_buckets.items()
                if s == sym and iv_k == interval
            ]
            if active_for_slot:
                latest_rev = max(active_for_slot, key=lambda x: int(x["bucket_start_ns"]))
                self._revising_slots[(sym, interval)] = {
                    **latest_rev,
                    "revising_buckets": sorted(
                        active_for_slot, key=lambda x: int(x["bucket_start_ns"])
                    ),
                }
            else:
                self._revising_slots.pop((sym, interval), None)
            if feed is not None:
                self._symbol_feed[sym] = feed.value
                prev = self._last_feed_event.get(feed)
                self._last_feed_event[feed] = ev_dt if prev is None else max(prev, ev_dt)

    def on_quote(self, quote: Any, *, feed: DataFeed | None = None) -> None:
        raw_sym = (
            quote.get("symbol") or quote.get("S")
            if isinstance(quote, Mapping)
            else getattr(quote, "symbol", None)
        )
        sym = str(raw_sym or "").strip().upper()
        if not sym:
            return
        raw_bid = (
            quote.get("bid_price")
            if isinstance(quote, Mapping)
            else getattr(quote, "bid_price", None)
        )
        if raw_bid is None and isinstance(quote, Mapping):
            raw_bid = quote.get("bp")
        raw_ask = (
            quote.get("ask_price")
            if isinstance(quote, Mapping)
            else getattr(quote, "ask_price", None)
        )
        if raw_ask is None and isinstance(quote, Mapping):
            raw_ask = quote.get("ap")
        try:
            bid = float(raw_bid) if raw_bid is not None else 0.0
            ask = float(raw_ask) if raw_ask is not None else 0.0
        except (ValueError, TypeError):
            return
        if not (math.isfinite(bid) and math.isfinite(ask) and bid > 0.0 and ask >= bid):
            return
        raw_ts = (
            quote.get("timestamp") or quote.get("t")
            if isinstance(quote, Mapping)
            else (getattr(quote, "timestamp", None) or getattr(quote, "t", None))
        )
        ts_ns = _coerce_ws_ts_ns(raw_ts)
        if ts_ns is None:
            return
        mid = 0.5 * (bid + ask)
        spread_bps = round(((ask - bid) / mid) * 10_000.0, 2) if mid > 0.0 else None
        ev_dt = datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC)
        with self._lock:
            self._quotes[sym] = {
                "symbol": sym,
                "bid_price": bid,
                "ask_price": ask,
                "spread_bps": spread_bps,
                "timestamp_ns": ts_ns,
                "feed": feed.value if feed is not None else None,
            }
            self._last_quote_utc[sym] = ev_dt.isoformat()
            if feed is not None:
                self._symbol_feed[sym] = feed.value
                prev = self._last_feed_event.get(feed)
                self._last_feed_event[feed] = ev_dt if prev is None else max(prev, ev_dt)

    def latest_quote(self, symbol: str) -> dict[str, Any] | None:
        sym = symbol.strip().upper()
        with self._lock:
            rec = self._quotes.get(sym)
            return dict(rec) if rec is not None else None

    def get_mtf_frame(
        self,
        symbols: Sequence[str] | None = None,
        *,
        intervals: Sequence[str] = MTF_SYNC_INTERVALS,
        enforce_prewall: bool = False,
        pit_split_adjusted: bool = False,
        include_orderflow: bool = False,
    ) -> pl.DataFrame:
        sym_filter = (
            {str(s).strip().upper() for s in symbols if str(s or "").strip()}
            if symbols is not None
            else None
        )
        iv_filter = [str(iv) for iv in intervals if str(iv) in MTF_SYNC_INTERVAL_NS]
        schema: dict[str, pl.DataType] = dict(MTF_SYNC_SCHEMA)
        if include_orderflow:
            schema |= {
                "buy_volume": pl.Float64(),
                "sell_volume": pl.Float64(),
                "trf_volume": pl.Float64(),
                "iso_volume": pl.Float64(),
                "buy_vol_source": pl.Utf8(),
            }
        if not iv_filter:
            return pl.DataFrame(schema=schema)
        rows: list[dict[str, Any]] = []
        with self._lock:
            all_keys = set(self._bars) | set(self._provider_bars)
            for sym, iv in all_keys:
                if sym_filter is not None and sym not in sym_filter:
                    continue
                if iv not in iv_filter:
                    continue
                iv_ns = MTF_SYNC_INTERVAL_NS[iv]
                trade_buckets = self._bars.get((sym, iv), {})
                merged_buckets: dict[int, dict[str, Any]] = dict(trade_buckets)
                merged_buckets.update(self._provider_bars.get((sym, iv), {}))
                for bucket_ns in sorted(merged_buckets):
                    rec = merged_buckets[bucket_ns]
                    vol_f = float(rec["volume"])
                    vwap = float(rec["_pv"] / vol_f) if vol_f > 0.0 else float(rec["close"])
                    raw_close_ns = int(bucket_ns) + iv_ns
                    if enforce_prewall:
                        discovery.assert_pre_wall_ns(int(rec.get("max_ts_ns", bucket_ns)))
                        discovery.assert_pre_wall_ns(int(bucket_ns))
                        t_close_ns = min(raw_close_ns, discovery.DISCOVERY_WALL_UTC_NS)
                    else:
                        t_close_ns = raw_close_ns
                    row_out: dict[str, Any] = {
                        "symbol": sym,
                        "timestamp_ns": int(bucket_ns),
                        "t_close_ns": t_close_ns,
                        "interval": iv,
                        "open": float(rec["open"]),
                        "high": float(rec["high"]),
                        "low": float(rec["low"]),
                        "close": float(rec["close"]),
                        "volume": int(round(vol_f)),
                        "vwap": vwap,
                        "trade_count": int(rec["trade_count"]),
                        "session": str(rec["session"]),
                        "pit_split_adjusted": bool(pit_split_adjusted),
                    }
                    if include_orderflow:
                        tb = trade_buckets.get(bucket_ns, rec)
                        bv = float(tb.get("buy_volume", 0.0))
                        sv = float(tb.get("sell_volume", 0.0))
                        lr_n = int(tb.get("lee_ready_quote_trades", 0))
                        tr_n = int(tb.get("tick_rule_trades", 0))
                        if lr_n > 0:
                            b_src = "LEE_READY_QUOTE"
                        elif tr_n > 0:
                            b_src = "TICK_RULE"
                        else:
                            b_src = "BAR_PROXY"
                        row_out |= {
                            "buy_volume": bv,
                            "sell_volume": sv,
                            "trf_volume": float(tb.get("trf_volume", 0.0)),
                            "iso_volume": float(tb.get("iso_volume", 0.0)),
                            "buy_vol_source": b_src,
                        }
                    rows.append(row_out)
        if not rows:
            return pl.DataFrame(schema=schema)
        return pl.DataFrame(rows, schema=schema).sort(["symbol", "interval", "timestamp_ns"])

    def snapshot_summary(self) -> dict[str, Any]:
        with self._lock:
            symbols = sorted(
                {sym for sym, _ in self._bars}
                | {sym for sym, _ in self._provider_bars}
                | set(self._quotes)
            )
            intervals_present = sorted(
                {iv for (_, iv), b in self._bars.items() if b}
                | {iv for (_, iv), b in self._provider_bars.items() if b}
            )
            return {
                "symbols_count": len(symbols),
                "quotes_count": len(self._quotes),
                "intervals_present": intervals_present,
                "last_feed_event_utc": {
                    feed.value: dt.isoformat() for feed, dt in self._last_feed_event.items()
                },
            }

    def snapshot_symbol_clocks_and_closed_bars(
        self,
        *,
        as_of_utc: str | None = None,
        subscribed_symbols: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return per-symbol clocks, closed grid-aligned bars, and revision state."""
        with self._lock:
            return terminal_feed_store.build_symbol_clocks_and_closed_bars_snapshot(
                bars=self._bars,
                provider_bars=self._provider_bars,
                quotes=self._quotes,
                last_feed_event=self._last_feed_event,
                last_trade_utc=self._last_trade_utc,
                last_quote_utc=self._last_quote_utc,
                last_bar_utc=self._last_bar_utc,
                symbol_feed=self._symbol_feed,
                revising_slots=self._revising_slots,
                revising_buckets=self._revising_buckets,
                interval_ns_map=MTF_SYNC_INTERVAL_NS,
                as_of_utc=as_of_utc,
                subscribed_symbols=subscribed_symbols,
            )


_UNSUBSCRIBE_STREAM_CHANNELS: tuple[tuple[str, str], ...] = (
    ("unsubscribe_trades", "trades"),
    ("unsubscribe_bars", "bars"),
    ("unsubscribe_updated_bars", "updatedBars"),
    ("unsubscribe_quotes", "quotes"),
    ("unsubscribe_trading_statuses", "statuses"),
)


def _enabled_subscribe_channels(
    feed: DataFeed,
    stream: Any,
    *,
    trade_callbacks: Mapping[DataFeed, Any],
    bar_callbacks: Mapping[DataFeed, Any] | None,
    updated_bar_callbacks: Mapping[DataFeed, Any] | None,
    quote_callbacks: Mapping[DataFeed, Any] | None,
    status_callbacks: Mapping[DataFeed, Any] | None = None,
) -> list[tuple[str, str, Any, Any]]:
    calls: list[tuple[str, str, Any, Any]] = [
        ("subscribe_trades", "trades", stream.subscribe_trades, trade_callbacks[feed])
    ]
    for method_name, channel, cb_map in (
        ("subscribe_bars", "bars", bar_callbacks),
        ("subscribe_updated_bars", "updatedBars", updated_bar_callbacks),
        ("subscribe_quotes", "quotes", quote_callbacks),
        ("subscribe_trading_statuses", "statuses", status_callbacks),
    ):
        if cb_map:
            method = getattr(stream, method_name, None)
            if callable(method):
                calls.append((method_name, channel, method, cb_map[feed]))
    return calls


def _available_unsubscribe_channels(stream: Any) -> list[tuple[str, str, Any]]:
    calls: list[tuple[str, str, Any]] = []
    for method_name, channel in _UNSUBSCRIBE_STREAM_CHANNELS:
        unsub = getattr(stream, method_name, None)
        if callable(unsub):
            calls.append((method_name, channel, unsub))
    return calls


def _stream_channel_handlers(
    stream: Any,
    channels: Iterable[str],
) -> dict[str, MutableMapping[str, Any]] | None:
    raw_handlers = getattr(stream, "_handlers", None)
    if not isinstance(raw_handlers, Mapping):
        return None
    resolved: dict[str, MutableMapping[str, Any]] = {}
    for channel in channels:
        ch_map = raw_handlers.get(channel)
        if not isinstance(ch_map, MutableMapping):
            return None
        resolved[channel] = ch_map
    return resolved


def _stream_feed_sync_deltas(
    streams: Mapping[DataFeed, Any],
    *,
    desired: set[str],
    watching: set[str],
    feed_watching: Mapping[DataFeed, set[str]] | None,
    trade_callbacks: Mapping[DataFeed, Any],
    bar_callbacks: Mapping[DataFeed, Any] | None = None,
    updated_bar_callbacks: Mapping[DataFeed, Any] | None = None,
    quote_callbacks: Mapping[DataFeed, Any] | None = None,
    status_callbacks: Mapping[DataFeed, Any] | None = None,
    wildcard: bool = False,
) -> dict[DataFeed, tuple[set[str], set[str]]]:
    """Compute per-feed ``(to_add, to_remove)`` symbol deltas against confirmed stream state."""
    wildcard_mode = wildcard or "*" in desired
    deltas: dict[DataFeed, tuple[set[str], set[str]]] = {}
    for feed, stream in streams.items():
        enabled_sub = _enabled_subscribe_channels(
            feed,
            stream,
            trade_callbacks=trade_callbacks,
            bar_callbacks=bar_callbacks,
            updated_bar_callbacks=updated_bar_callbacks,
            quote_callbacks=quote_callbacks,
            status_callbacks=status_callbacks,
        )
        sub_handlers = _stream_channel_handlers(stream, (ch for _, ch, _, _ in enabled_sub))
        avail_unsub = _available_unsubscribe_channels(stream)
        unsub_handlers = (
            _stream_channel_handlers(stream, (ch for _, ch, _ in avail_unsub))
            if avail_unsub
            else None
        )
        known = (
            feed_watching[feed] if feed_watching is not None and feed in feed_watching else watching
        )
        if wildcard_mode:
            need_star = (
                any("*" not in ch_map for ch_map in sub_handlers.values())
                if sub_handlers is not None
                else ("*" not in known)
            )
            deltas[feed] = ({"*"} if need_star else set(), set())
            continue

        if sub_handlers is not None:
            to_add = {
                sym for sym in desired if any(sym not in ch_map for ch_map in sub_handlers.values())
            }
        else:
            to_add = desired - known

        if unsub_handlers is not None:
            present_on_feed: set[str] = set()
            for ch_map in unsub_handlers.values():
                present_on_feed.update(ch_map.keys())
            to_remove = present_on_feed - desired
        elif sub_handlers is not None:
            to_remove = set()
        else:
            to_remove = known - desired

        deltas[feed] = (to_add, to_remove)
    return deltas


def _record_stream_sync_error(
    sync_errors: list[dict[str, Any]] | None,
    *,
    feed: DataFeed,
    operation: str,
    symbol_count: int,
    exc: Exception,
) -> None:
    feed_label = str(getattr(feed, "value", feed))
    err_text = " ".join(str(exc).split())[:RECONCILE_ERROR_TEXT_MAX_CHARS]
    LOG.warning(
        "Market-data stream %s %s failed (%d symbol(s)); "
        "preserving unconfirmed stream-sync delta for retry: %s: %s",
        feed_label,
        operation,
        symbol_count,
        type(exc).__name__,
        err_text,
    )
    if sync_errors is not None:
        sync_errors.append(
            {
                "feed": feed_label,
                "operation": operation,
                "symbol_count": symbol_count,
                "error_type": type(exc).__name__,
                "error": err_text,
            }
        )


def _subscribe_stream_batch(
    feed: DataFeed,
    stream: Any,
    batch: Sequence[str],
    *,
    trade_callbacks: Mapping[DataFeed, Any],
    bar_callbacks: Mapping[DataFeed, Any] | None,
    updated_bar_callbacks: Mapping[DataFeed, Any] | None,
    quote_callbacks: Mapping[DataFeed, Any] | None,
    status_callbacks: Mapping[DataFeed, Any] | None = None,
    sync_errors: list[dict[str, Any]] | None,
) -> bool:
    """Subscribe one feed to ``batch`` across enabled channels; return False on WS failure."""
    calls = _enabled_subscribe_channels(
        feed,
        stream,
        trade_callbacks=trade_callbacks,
        bar_callbacks=bar_callbacks,
        updated_bar_callbacks=updated_bar_callbacks,
        quote_callbacks=quote_callbacks,
        status_callbacks=status_callbacks,
    )
    raw_handlers = getattr(stream, "_handlers", None)
    handlers_map = raw_handlers if isinstance(raw_handlers, Mapping) else None
    for method_name, channel, method, cb in calls:
        channel_handlers: MutableMapping[str, Any] | None = None
        channel_batch: Sequence[str] = batch
        if handlers_map is not None:
            raw_ch = handlers_map.get(channel)
            if isinstance(raw_ch, MutableMapping):
                channel_handlers = raw_ch
                channel_batch = [sym for sym in batch if sym not in channel_handlers]
                if not channel_batch:
                    continue
        try:
            method(cb, *channel_batch)
        except STREAM_SYNC_RETRYABLE_EXCEPTIONS as exc:
            # alpaca-py writes `_handlers[channel][sym] = cb` before sending; roll back
            # newly added symbols so a failed subscribe never leaves orphan replay entries.
            if channel_handlers is not None:
                for sym in channel_batch:
                    channel_handlers.pop(sym, None)
            _record_stream_sync_error(
                sync_errors,
                feed=feed,
                operation=method_name,
                symbol_count=len(channel_batch),
                exc=exc,
            )
            return False
    return True


def _unsubscribe_stream_batch(
    feed: DataFeed,
    stream: Any,
    batch: Sequence[str],
    *,
    sync_errors: list[dict[str, Any]] | None,
) -> bool:
    """Unsubscribe one feed from ``batch`` across available channels; return False on WS failure."""
    raw_handlers = getattr(stream, "_handlers", None)
    handlers_map = raw_handlers if isinstance(raw_handlers, Mapping) else None
    for method_name, channel, unsub in _available_unsubscribe_channels(stream):
        channel_batch: Sequence[str] = batch
        if handlers_map is not None:
            channel_handlers = handlers_map.get(channel)
            if isinstance(channel_handlers, Mapping):
                channel_batch = [sym for sym in batch if sym in channel_handlers]
                if not channel_batch:
                    continue
        try:
            unsub(*channel_batch)
        except STREAM_SYNC_RETRYABLE_EXCEPTIONS as exc:
            _record_stream_sync_error(
                sync_errors,
                feed=feed,
                operation=method_name,
                symbol_count=len(channel_batch),
                exc=exc,
            )
            return False
    return True


def sync_market_data_streams(
    streams: Mapping[DataFeed, Any],
    *,
    desired: set[str],
    watching: set[str],
    trade_callbacks: Mapping[DataFeed, Any],
    bar_callbacks: Mapping[DataFeed, Any] | None = None,
    updated_bar_callbacks: Mapping[DataFeed, Any] | None = None,
    quote_callbacks: Mapping[DataFeed, Any] | None = None,
    status_callbacks: Mapping[DataFeed, Any] | None = None,
    wildcard: bool = False,
    per_channel_split: bool = False,
    chunk_size: int = 1000,
    sync_errors: list[dict[str, Any]] | None = None,
    feed_watching: MutableMapping[DataFeed, set[str]] | None = None,
) -> tuple[set[str], set[str]]:
    """Synchronize off-loop batched/wildcard `StockDataStream` subscriptions safely.

    When ``per_channel_split=True`` and ``wildcard=True`` (PAPER Mode 3 split), ``bars`` and
    ``trading_statuses`` subscribe to ``"*"`` (never LULDs) while ``trades``, ``quotes``, and
    ``updated_bars`` stay strictly bounded to ``desired`` (``<= 120``).

    Failed stream-sync websocket sends roll back unconfirmed ``_handlers`` writes and leave
    per-feed/per-channel deltas pending so the caller's next tick retries them; when
    ``alpaca-py`` sets ``_running=False`` during reconnect, subscribe/unsubscribe updates
    ``_handlers`` locally and ``_drive_run`` replays them on reconnect.
    """
    watching_before = set(watching)
    split_wildcard = bool(per_channel_split and (wildcard or "*" in desired))
    if split_wildcard:
        for feed, stream in streams.items():
            for method_name, channel, cb_map in (
                ("subscribe_bars", "bars", bar_callbacks),
                ("subscribe_trading_statuses", "statuses", status_callbacks),
            ):
                if not cb_map:
                    continue
                method = getattr(stream, method_name, None)
                if not callable(method):
                    continue
                raw_handlers = getattr(stream, "_handlers", None)
                ch_map = (
                    raw_handlers.get(channel)
                    if isinstance(raw_handlers, Mapping)
                    and isinstance(raw_handlers.get(channel), MutableMapping)
                    else None
                )
                if ch_map is not None and "*" in ch_map:
                    continue
                try:
                    method(cb_map[feed], "*")
                except STREAM_SYNC_RETRYABLE_EXCEPTIONS as exc:
                    if ch_map is not None:
                        ch_map.pop("*", None)
                    _record_stream_sync_error(
                        sync_errors,
                        feed=feed,
                        operation=method_name,
                        symbol_count=1,
                        exc=exc,
                    )
        eff_desired = {s for s in desired if s != "*"}
        eff_bar_cbs = None
        eff_status_cbs = None
        wildcard_mode = False
    else:
        eff_desired = desired
        eff_bar_cbs = bar_callbacks
        eff_status_cbs = status_callbacks
        wildcard_mode = wildcard or "*" in desired
    step = max(1, int(chunk_size))
    deltas = _stream_feed_sync_deltas(
        streams,
        desired=eff_desired,
        watching=watching_before,
        feed_watching=feed_watching,
        trade_callbacks=trade_callbacks,
        bar_callbacks=eff_bar_cbs,
        updated_bar_callbacks=updated_bar_callbacks,
        quote_callbacks=quote_callbacks,
        status_callbacks=eff_status_cbs,
        wildcard=wildcard_mode,
    )
    local_feed_state: dict[DataFeed, set[str]] = {
        feed: (
            feed_watching.setdefault(feed, set(watching_before))
            if feed_watching is not None
            else set(watching_before)
        )
        for feed in streams
    }

    for feed, stream in streams.items():
        feed_to_add, feed_to_remove = deltas[feed]
        feed_state = local_feed_state[feed]
        feed_failed = False
        if feed_to_add:
            added_sorted = sorted(feed_to_add)
            for idx in range(0, len(added_sorted), step):
                batch = added_sorted[idx : idx + step]
                if _subscribe_stream_batch(
                    feed,
                    stream,
                    batch,
                    trade_callbacks=trade_callbacks,
                    bar_callbacks=eff_bar_cbs,
                    updated_bar_callbacks=updated_bar_callbacks,
                    quote_callbacks=quote_callbacks,
                    status_callbacks=eff_status_cbs,
                    sync_errors=sync_errors,
                ):
                    feed_state.update(batch)
                else:
                    feed_failed = True
                    break
        if feed_to_remove and not feed_failed:
            removed_sorted = sorted(feed_to_remove)
            for idx in range(0, len(removed_sorted), step):
                batch = removed_sorted[idx : idx + step]
                if _unsubscribe_stream_batch(
                    feed,
                    stream,
                    batch,
                    sync_errors=sync_errors,
                ):
                    feed_state.difference_update(batch)
                else:
                    break

    post_deltas = _stream_feed_sync_deltas(
        streams,
        desired=eff_desired,
        watching=watching_before,
        feed_watching=local_feed_state,
        trade_callbacks=trade_callbacks,
        bar_callbacks=eff_bar_cbs,
        updated_bar_callbacks=updated_bar_callbacks,
        quote_callbacks=quote_callbacks,
        status_callbacks=eff_status_cbs,
        wildcard=wildcard_mode,
    )
    if wildcard_mode:
        if "*" not in watching_before and all("*" not in add for add, _ in post_deltas.values()):
            watching.add("*")
            return {"*"}, set()
        return set(), set()

    pending_add_any: set[str] = set()
    pending_remove_any: set[str] = set()
    for add_set, rem_set in post_deltas.values():
        pending_add_any.update(add_set)
        pending_remove_any.update(rem_set)

    applied_added = (eff_desired - watching_before) - pending_add_any
    applied_removed = (watching_before - eff_desired) - pending_remove_any
    watching.update(applied_added)
    watching.difference_update(applied_removed)
    return applied_added, applied_removed


def evaluate_live_mtf_early_second_signals(
    mtf_sync_buffer: LiveMTFSyncBuffer,
    *,
    symbols: Sequence[str] | None = None,
    as_of_ns: int | None = None,
    enforce_prewall: bool = True,
    macro_regime: Literal[-1, 0, 1] = 1,
    crash_detected: bool = False,
    stress_vix_level: Decimal | float | None = None,
    fundamental_quality_by_symbol: Mapping[str, Any] | None = None,
    liquidity_quality_by_symbol: Mapping[str, Any] | None = None,
    session_count_by_symbol: Mapping[str, int] | None = None,
    margin_snapshot: conviction.BrokerMarginSnapshot | None = None,
    asset_policy_by_symbol: Mapping[str, conviction.AssetMarginPolicy] | None = None,
    drawdown_breaker: risk.DailyDrawdownBreaker | None = None,
    rate_budget: risk.ProtectiveExitRateBudget | None = None,
    equity_usd: Decimal = Decimal("100000"),
    ref_price_by_symbol: Mapping[str, Decimal | float] | None = None,
    etb_by_symbol: Mapping[str, bool] | None = None,
    archetype_by_symbol: Mapping[str, str] | None = None,
    prefer_etf_proxy: bool = True,
    now_s: float = 0.0,
    sec_advisory_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Bridge M1 LiveMTFSyncBuffer -> M2 early-second breaking points -> M3 AutoLeverageDecision."""
    mtf_df = mtf_sync_buffer.get_mtf_frame(symbols=symbols, enforce_prewall=enforce_prewall)
    if mtf_df.height == 0:
        return {}
    stress_f = float(stress_vix_level) if stress_vix_level is not None else None
    signals = discovery.detect_early_second_breaking_points(
        mtf_df,
        as_of_ns=as_of_ns,
        enforce_prewall=enforce_prewall,
        macro_regime=macro_regime,
        crash_detected=crash_detected,
        stress_vix_level=stress_f,
        fundamental_quality_by_symbol=fundamental_quality_by_symbol,
        liquidity_quality_by_symbol=liquidity_quality_by_symbol,
        session_count_by_symbol=session_count_by_symbol,
    )
    if not signals:
        return {}
    latest_by_sym: dict[str, conviction.EarlySecondBreakingPointSignal] = {}
    for sig in signals:
        prev = latest_by_sym.get(sig.symbol)
        if prev is None or (sig.as_of_ns or 0, sig.n_ignition_events) >= (
            prev.as_of_ns or 0,
            prev.n_ignition_events,
        ):
            latest_by_sym[sig.symbol] = sig

    latest_close_by_sym: dict[str, Decimal] = {}
    for row in (
        mtf_df.sort(["symbol", "timestamp_ns"])
        .group_by("symbol")
        .agg(pl.col("close").last().alias("close"))
        .to_dicts()
    ):
        c_val = row.get("close")
        if c_val is not None and float(c_val) > 0.0:
            latest_close_by_sym[str(row["symbol"]).strip().upper()] = Decimal(str(c_val))

    out: dict[str, dict[str, Any]] = {}
    for sym, sig in sorted(latest_by_sym.items()):
        pb_input = conviction.early_second_signal_to_playback_input(sig)
        opp = conviction.evaluate_symbol_opportunity_confidence(
            pb_input, sec_advisory_only=sec_advisory_only
        )
        ref_raw = ref_price_by_symbol.get(sym) if ref_price_by_symbol else None
        if ref_raw is None:
            q_rec = mtf_sync_buffer.latest_quote(sym)
            if q_rec is not None:
                ref_raw = q_rec.get("ask_price") if sig.side == "LONG" else q_rec.get("bid_price")
        ref_px = (
            Decimal(str(ref_raw))
            if ref_raw is not None and float(ref_raw) > 0.0
            else latest_close_by_sym.get(sym, Decimal("100.00"))
        )
        eff_as_of_ns = (
            sig.as_of_ns
            or pb_input.as_of_ns
            or as_of_ns
            or (
                discovery.DISCOVERY_WALL_UTC_NS
                if enforce_prewall
                else max(1, int(time.time() * 1_000_000_000))
            )
        )
        sec_ns = (
            sig.fundamental_quality.sec_accepted_ns if sig.fundamental_quality is not None else None
        )
        conv_sig = conviction.ConvictionSignalInput(
            symbol=sym,
            as_of_ns=eff_as_of_ns,
            sec_accepted_ns=sec_ns,
            enforce_prewall=sig.enforce_prewall,
            research_conviction_score=sig.research_conviction_score,
            side=sig.side,
            macro_regime=sig.macro_regime,
            crash_detected=sig.crash_detected,
            stress_vix_level=sig.stress_vix_level,
            etb_available=bool(etb_by_symbol.get(sym, False)) if etb_by_symbol else False,
            session=sig.session,
            natr_pct=sig.natr_pct,
            entry_price=ref_px,
            equity_usd=equity_usd,
            archetype=(
                archetype_by_symbol.get(sym, "EARLY_EP_MOMENTUM_BURST")
                if archetype_by_symbol
                else "EARLY_EP_MOMENTUM_BURST"
            ),
        )
        asset_pol = asset_policy_by_symbol.get(sym) if asset_policy_by_symbol else None
        dec = conviction.resolve_quality_confidence_auto_leverage(
            conv_sig,
            opp,
            margin_snapshot=margin_snapshot,
            asset_policy=asset_pol,
            drawdown_breaker=drawdown_breaker,
            rate_budget=rate_budget,
            now_s=now_s,
            prefer_etf_proxy=prefer_etf_proxy,
            sec_advisory_only=sec_advisory_only,
        )
        mtf_sync_score = (
            (Decimal(sig.mtf_alignment_count) / Decimal("5")) * Decimal("100")
        ).quantize(Decimal("0.01"))
        out[sym] = {
            "symbol": sym,
            "signal": sig,
            "opportunity": opp,
            "decision": dec,
            "conviction_signal": conv_sig,
            "early_second_stage": sig.breaking_point_stage,
            "mtf_sync_score": mtf_sync_score,
            "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
        }
    return out


_ACTIVE_PAPER_WRITER_LOCK: contextvars.ContextVar[PaperFarmWriterLock | None] = (
    contextvars.ContextVar("_ACTIVE_PAPER_WRITER_LOCK", default=None)
)


def _with_paper_farm_writer_lock(fn: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(fn)
    def _wrapped(
        manifest_dir: Path,
        *,
        stop: threading.Event | None = None,
        venue_profile: str | None = None,
        shared_dir: Path | None = None,
        valkey_publisher: ValkeyExecutionPublisher | None = None,
    ) -> None:
        if _supervises_live_venue(venue_profile):
            fn(
                manifest_dir,
                stop=stop,
                venue_profile=venue_profile,
                shared_dir=shared_dir,
                valkey_publisher=valkey_publisher,
            )
            return
        if shared_dir is not None:
            raise ValueError("shared_dir applies to the live venue only")
        verify_paper_environment()
        manifest_dir.mkdir(parents=True, exist_ok=True)
        with PaperFarmWriterLock(manifest_dir) as writer_lock:
            token = _ACTIVE_PAPER_WRITER_LOCK.set(writer_lock)
            try:
                fn(
                    manifest_dir,
                    stop=stop,
                    venue_profile=venue_profile,
                    shared_dir=shared_dir,
                    valkey_publisher=valkey_publisher,
                )
            finally:
                _ACTIVE_PAPER_WRITER_LOCK.reset(token)

    return _wrapped


@_with_paper_farm_writer_lock
def run_execution(
    manifest_dir: Path,
    *,
    stop: threading.Event | None = None,
    venue_profile: str | None = None,
    shared_dir: Path | None = None,
    valkey_publisher: ValkeyExecutionPublisher | None = None,
) -> None:
    """One exclusive execution process. Each entry requires a fresh trade on its routed feed.

    By default it supervises the paper farm, with every file in ``manifest_dir``. With
    ``venue_profile`` set to the tiered live venue the same supervisor runs the one live lane:
    its status, ledger, log and locks live under ``manifest_dir``, while the scanner manifest and
    the TCA evidence are read from ``shared_dir`` (the paper farm's directory), never written.
    """
    writer_lock = _ACTIVE_PAPER_WRITER_LOCK.get()
    farm: PaperFarmCoordinator
    streams: dict[DataFeed, Any]
    is_live = _supervises_live_venue(venue_profile)
    if is_live:
        autonomous_opt_in = _verified_live_tier3_opt_in()
        evidence_dir = _live_evidence_dir(manifest_dir, shared_dir)
        # Built before anything is written: it refuses a directory that holds a paper ledger.
        live_farm = build_live_venue_coordinator(manifest_dir, autonomous_opt_in=autonomous_opt_in)
        live_farm.assert_single_environment()
        if live_farm.environment != "LIVE" or live_farm.autonomous_opt_in is not autonomous_opt_in:
            raise PermissionError("Refused live supervision: coordinator is not the verified one")
        # Market data comes from the live credential's own connections, never the paper farm's.
        streams = {
            feed: live_farm.market_streams[feed]
            for feed in (DataFeed.SIP, DataFeed.BOATS)
            if feed in live_farm.market_streams
        }
        if len(streams) != 2:
            raise RuntimeError("Missing live market data stream")
        data = live_farm.data_client
        if data is None:
            raise RuntimeError("Missing market data client")
        manifest_dir.mkdir(parents=True, exist_ok=True)
        _configure_execution_file_logging(manifest_dir / "paper_farm_execution.log")
        farm = live_farm
    else:
        if shared_dir is not None:
            raise ValueError("shared_dir applies to the live venue only")
        verify_paper_environment()
        manifest_dir.mkdir(parents=True, exist_ok=True)
        _configure_execution_file_logging(manifest_dir / "paper_farm_execution.log")
        key, secret = resolve_alpaca_env_creds()
        streams = {
            feed: StockDataStream(key, secret, feed=feed) for feed in (DataFeed.SIP, DataFeed.BOATS)
        }
        data = ExtremeMoverScanner.from_env().data_client
        if data is None:
            raise RuntimeError("Missing market data client")
        farm = PaperFarmCoordinator(manifest_dir)
        if farm.environment != "PAPER":
            raise PermissionError("Refused non-paper coordinator on the paper supervision path")
        farm._writer_lock = writer_lock
        if farm.ibkr.submitter is None:
            farm.ibkr.auto_attach_native_submitter()
        evidence_dir = manifest_dir
    scan_path = evidence_dir / "live_whole_market_movers_manifest.json"
    cal_path = evidence_dir / "historical_extreme_mover_calibration_manifest.json"
    tca_path = evidence_dir / "tca_calibration_manifest.json"
    state_path = manifest_dir / "paper_farm_execution_status.json"
    owned_valkey_pub = valkey_publisher is None
    valkey_pub = (
        valkey_publisher if valkey_publisher is not None else ValkeyExecutionPublisher.from_env()
    )
    lock = threading.Lock()
    watching: set[str] = set()
    base_watch = {"SPY", "QQQ"}
    mtf_sync_buffer = LiveMTFSyncBuffer()
    mtf_watch_symbols: set[str] = set()
    mtf_watch_wildcard = {"enabled": False}
    guards: dict[str, Guard] = {}
    candidates: dict[str, tuple[AlpacaPaperLane, dict[str, Any], risk.Side, str]] = {}
    ibkr_candidates: dict[str, tuple[PaperLaneEntryPlan, dict[str, Any], risk.Side, str]] = {}
    paper_candidates: dict[str, PaperLaneEntryPlan] = {}
    tick_admission_skips: dict[str, int] = {}
    tca_calibration_block_reason: str | None = None
    pending_reverses: dict[str, PendingReverseCandidate] = {}
    reentry_cooldowns: dict[str, RapidReentryCooldown] = {}
    attempts: set[str] = set()
    last_feed_trade: dict[DataFeed, datetime] = {}
    previous_transition_sig: tuple[Any, ...] | None = None
    last_report = 0.0
    scan_generation = ""
    cached_scan_sig: tuple[int, int, int] | None = None
    cached_scan_doc: dict[str, Any] | None = None
    cached_scan_ts: datetime | None = None
    cached_cal_sig: tuple[int, int, int] | None = None
    cached_cal_trails: dict[str, float] = {}
    cached_tca_sig: tuple[object, ...] | None = None
    cached_tca_ok: bool | None = None
    cached_ledger_sig: tuple[object, ...] | None = None
    cached_tca_watch_sig: tuple[int, int, int] | None = None
    cached_tca_watch_map: dict[str, dict[str, Any]] = {}
    adverse_watch_symbols: set[str] = set()
    pending_entry_repegs: dict[str, PendingEntryRepeg] = {}
    # Live only: symbol -> why its scanner candidate is held (a quiet HOLD, never a fault).
    entry_holds: dict[str, str] = {}
    entry_capital_steps: dict[str, dict[str, Any]] = {}
    asset_policy_cache: dict[Any, conviction.AssetMarginPolicy] = {}
    asset_meta_cache: dict[tuple[str, str], tuple[float, Any]] = {}
    latest_ws_rows: dict[str, dict[str, Any]] = {}
    hold_reason_detail: dict[str, dict[str, Any]] = {}
    next_mover_rotation_queue: list[dict[str, Any]] = []
    disarmed_false_alarms_total = 0
    # Stop coverage and adoption run from broker truth on their own timer (R1, R5).
    adoption_skips: dict[str, dict[str, Any]] = {}
    rebuild_hold_until: dict[str, float] = {}
    stop_coverage_actions: list[str] = []
    stop_coverage_faults = 0
    last_stop_coverage = 0.0
    # Entry hold (R13). Entries are held only while a broker position fails the protection
    # check, and the hold clears itself on the first check that every position passes. It is
    # process state: nothing is read back from the status file, so an ``entry_fault: true``
    # left there by an earlier process is overwritten by this one's first report.
    entry_hold: dict[str, Any] = {
        "held": False,
        "cause": None,
        "since_utc": None,
        "positions": [],
        "holds_total": 0,
        "last_cleared_utc": None,
    }
    entry_rejections: dict[str, int] = {}
    supervision_faults = {
        "process": 0,
        "reconcile": 0,
        "coverage_audit": 0,
        "rest_poll": 0,
        "report": 0,
        "stream_sync": 0,
        "stream_sync_consecutive": 0,
    }
    # Market-data stream subscribe/unsubscribe sync health (OK, RETRYING or FAILING).
    # Tracks repeated failed stream-sync sends independently of open guards (not a general
    # disconnected-stream alarm: when alpaca-py sets _running=False during reconnect,
    # _subscribe/_unsubscribe update _handlers locally and _drive_run replays them).
    stream_sync_health: dict[str, Any] = {
        "status": "OK",
        "consecutive_failures": 0,
        "failures_total": 0,
        "failing_after_consecutive": STREAM_SYNC_FAILING_AFTER_CONSECUTIVE,
        "first_failure_utc": None,
        "last_failure_utc": None,
        "last_clean_sync_utc": None,
        "last_error_type": None,
        "last_error": None,
        "last_operation": None,
        "last_feed": None,
        "pending_add_count": 0,
        "pending_remove_count": 0,
    }
    reported_stream_sync_status = "OK"
    # Scanner reconcile health (OK, RETRYING or FAILING), published with every status. A pass
    # that raises builds no candidates and used to write no status either: the file went stale
    # and the cause stayed in the log.
    reconcile_health: dict[str, Any] = {
        "status": "OK",
        "consecutive_failures": 0,
        "failed_generations": 0,
        "failures_total": 0,
        "first_failure_utc": None,
        "last_failure_utc": None,
        "last_error_type": None,
        "last_error": None,
        "last_completed_pass_utc": None,
    }
    reconcile_failed_generations: set[str] = set()
    reconcile_first_failure_mono: float | None = None
    reported_reconcile_status = "OK"
    # The scan generation whose reconcile pass ran to its end; scan_generation is claimed first.
    completed_generation = ""
    last_fault_log = 0.0
    # Data plane (R2).
    clock_state: dict[str, Any] = {
        "status": "UNVERIFIED",
        "skew_secs": None,
        "max_skew_secs": str(CLOCK_SKEW_MAX_SECS),
        "checked_at_utc": None,
        "entries_blocked": False,
        "unreadable_checks": 0,
        "is_open": None,
        "checked_mono": 0.0,
    }
    clock_offset_ns = 0
    last_clock_check = 0.0
    last_rest_poll = 0.0
    last_live_tca_sync = 0.0
    last_tca_sync_fills = 0
    rest_polls = 0
    data_stale_symbols: list[str] = []
    base_status = "AWAITING_MARKET_DATA"
    previous_status = ""
    stream_faults: dict[str, int] = {}
    streams_ended: list[str] = []
    trade_update_fills = 0
    # Set by a trade-update fill event; the loop below consumes it and reconciles at once.
    reconcile_requested = threading.Event()
    # Trade-update fill and replacement snapshots put here by each stream's own thread. Under the
    # lock, each print path links replacement chains and hands fill events to matching guards.
    trade_update_events: queue.SimpleQueue[_QueuedTradeUpdate] = queue.SimpleQueue()
    # Bounded per-account order replacement edges (old_id -> new_id), lock-protected.
    order_replacements: dict[str, dict[str, str]] = {}
    # Bounded per-account unlinked stop fill events awaiting late replacement edges, lock-protected.
    pending_unlinked_fills: dict[str, dict[tuple[str, ...], _QueuedTradeUpdate]] = {}
    halt = threading.Event()
    update_streams: dict[str, Any] = {}
    # Coverage auditor (R12).
    coverage_path = manifest_dir / LOSSLESS_COVERAGE_MANIFEST
    coverage_summary: dict[str, Any] = {}
    last_coverage_write = 0.0
    last_coverage_hash = ""

    def current_session() -> str:
        """The session at the supervisor's clock: host time, or broker time when skewed."""
        return engine.classify_us_equity_session_et(time.time_ns() + clock_offset_ns)

    def check_clock() -> None:
        """Compare the host clock with the broker clock (R2): at start and every 30 s."""
        nonlocal clock_offset_ns, last_clock_check
        last_clock_check = time.monotonic()
        lane = next(iter(farm.lanes.values()), None)
        if lane is None or not _consume_read_slot(lane, time.time()):
            return
        if _measure_broker_clock_skew is _DEFAULT_MEASURE_BROKER_CLOCK_SKEW:
            skew, is_open = _measure_broker_clock_skew_and_open(lane.trading_client)
        else:
            # A substituted skew probe (tests, alternate brokers) is honoured verbatim; it
            # states no market-open flag, so the cached open state is left untouched.
            skew = _measure_broker_clock_skew(lane.trading_client)
            is_open = None
        if is_open is not None:
            clock_state["is_open"] = is_open
            clock_state["checked_mono"] = time.monotonic()
        if skew is None:
            # Unreadable: the last measurement stands. With none at all the entry path keeps
            # its own wall-clock gates on the print, the bar and the quote.
            clock_state["unreadable_checks"] += 1
            return
        skewed = abs(skew) > CLOCK_SKEW_MAX_SECS
        if skewed and not clock_state["entries_blocked"]:
            LOG.error(
                "Host clock differs from the broker clock by %s s (limit %s s): entries are "
                "blocked and sessions follow broker time",
                skew,
                CLOCK_SKEW_MAX_SECS,
            )
        clock_state.update(
            status="SKEWED" if skewed else "OK",
            skew_secs=str(skew),
            checked_at_utc=datetime.now(UTC).isoformat(),
            entries_blocked=skewed,
        )
        clock_offset_ns = int(skew * 1_000_000_000) if skewed else 0

    def _file_stat_sig(path: Path) -> tuple[int, int, int] | None:
        try:
            st = path.stat()
        except FileNotFoundError:
            return None
        return (st.st_mtime_ns, st.st_size, st.st_ino)

    def _get_calibration_trails() -> dict[str, float]:
        nonlocal cached_cal_sig, cached_cal_trails
        sig = _file_stat_sig(cal_path)
        if sig is None:
            cached_cal_sig = None
            cached_cal_trails = {}
            return cached_cal_trails
        if sig != cached_cal_sig:
            _, sym_trails, _ = load_extreme_mover_calibration(cal_path)
            cached_cal_sig = sig
            cached_cal_trails = sym_trails
        return cached_cal_trails

    def _ledger_sig() -> tuple[object, ...]:
        return tuple(
            (_file_stat_sig(ledger), _file_stat_sig(Path(f"{ledger}.wal")))
            for ledger in (manifest_dir / _duckdb_filename(acct) for acct in farm.required_accounts)
        )

    def _record_tick_skip(reason: str) -> None:
        tick_admission_skips[reason] = tick_admission_skips.get(reason, 0) + 1

    def _calibration_allows_entry() -> bool:
        nonlocal tca_calibration_block_reason
        if is_live:
            ok_live, live_rsn = evaluate_cost_calibration_detail(evidence_dir, environment="LIVE")
            tca_calibration_block_reason = None if ok_live else live_rsn
            return ok_live
        ok_paper, rsn = evaluate_cost_calibration_detail(manifest_dir, environment="PAPER")
        if not ok_paper and rsn == "MANIFEST_MISSING_WITH_PAPER_FILLS":
            refreshed = refresh_paper_tca_calibration_manifest(manifest_dir)
            if refreshed is not None:
                ok_paper, rsn = evaluate_cost_calibration_detail(manifest_dir, environment="PAPER")
        tca_calibration_block_reason = None if ok_paper else rsn
        return _cost_calibration_allows_runtime_entry(manifest_dir, environment="PAPER")

    perf_manifest_path = manifest_dir / "paper_farm_live_performance_manifest.json"
    mtf_manifest_path = manifest_dir / "multi_interval_sota_decision_manifest.json"

    def _get_adverse_watch_map() -> dict[str, dict[str, Any]]:
        nonlocal cached_tca_watch_sig, cached_tca_watch_map
        sig = _file_stat_sig(perf_manifest_path)
        if sig is None:
            cached_tca_watch_sig = None
            cached_tca_watch_map = {}
            return cached_tca_watch_map
        if sig != cached_tca_watch_sig:
            cached_tca_watch_map = load_adverse_selection_tca_map(manifest_dir)
            cached_tca_watch_sig = sig
        return cached_tca_watch_map

    def _get_mtf_sync_doc(scan_doc: Mapping[str, Any] | None) -> dict[str, Any] | None:
        if isinstance(scan_doc, Mapping) and isinstance(
            scan_doc.get("market_indicator_mtf_sync"), Mapping
        ):
            return dict(scan_doc["market_indicator_mtf_sync"])
        if mtf_manifest_path.is_file():
            try:
                mtf_doc = json.loads(mtf_manifest_path.read_text("utf-8"))
                if isinstance(mtf_doc, Mapping) and isinstance(
                    mtf_doc.get("market_indicator_mtf_sync"), Mapping
                ):
                    return dict(mtf_doc["market_indicator_mtf_sync"])
            except (OSError, ValueError):
                return None
        return None

    def _live_entry_hold(
        lane: AlpacaPaperLane,
        sym: str,
        intent: engine.VenueOrderIntent | None,
        *,
        side: str | None = None,
        origin: str | None = None,
        now_utc: datetime | None = None,
    ) -> tuple[bool, EntryAuthority, bool]:
        """Return ``(held, entry_authority, leg_merit)`` for a live entry; quiet, never raises.

        ``intent`` None is a reverse / re-entry candidate: on live it is checked against the
        DuckDB owner-lineage resolver (``entry_authority IN ('OWNER_ADOPTED', 'OWNER_LINEAGE')``).
        ``AUTONOMOUS_ENTRY`` evaluates Key A via ``evaluate_live_tier3_leg_merit`` fail-closed.
        A paper lane is never held here.
        """
        if lane.environment != "LIVE":
            entry_capital_steps.pop(sym, None)
            return False, "AUTONOMOUS", False
        resolved_authority: EntryAuthority = "AUTONOMOUS"
        resolved_merit = False
        merit_detail: dict[str, Any] | None = None
        merit_leg: str | None = None
        if intent is None:
            entry_capital_steps.pop(sym, None)
            if _symbol_has_owner_lineage(lane, sym):
                resolved_authority = "OWNER_LINEAGE"
                try:
                    reason: str | None = lane.entry_hold_reason("OWNER_LINEAGE_ENTRY")
                except Exception:
                    reason = "HOLD_ENTRY_CHECK_FAILED"
            else:
                reason = "HOLD_LIVE_LINEAGE_UNRESOLVED"
        elif intent == "OPERATOR_CONFIRMED_ENTRY":
            if (
                is_live_dynamic_confidence_sizing_enabled()
                and is_confidence_scaled_live_origin(origin)
            ) or (is_live_micro_1share_enabled() and is_micro_live_origin(origin)):
                resolved_authority = "OPERATOR_CONFIRMED"
                try:
                    reason = lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY")
                except Exception:
                    reason = "HOLD_ENTRY_CHECK_FAILED"
            else:
                reason = "HOLD_TIER_NOT_GRANTED"
        else:
            try:
                if intent == "AUTONOMOUS_ENTRY":
                    merit_leg = (
                        live_merit.leg_of_entry(side, origin)
                        if side is not None and origin is not None
                        else (side if side in live_merit.LEGS else None)
                    )
                    if merit_leg is not None:
                        resolved_merit, merit_detail = evaluate_live_tier3_leg_merit(
                            evidence_dir, manifest_dir, merit_leg, now_utc=now_utc
                        )
                reason = lane.entry_hold_reason(intent, leg_merit=resolved_merit)
            except Exception:
                reason = "HOLD_ENTRY_CHECK_FAILED"
            if reason is None and intent == "AUTONOMOUS_ENTRY" and resolved_merit:
                capital_step = _extract_valid_capital_step(merit_detail, merit_leg)
                if capital_step is None:
                    reason = "HOLD_LIVE_CAPITAL_STEP_INVALID"
                else:
                    entry_capital_steps[sym] = capital_step
        if reason is None:
            entry_holds.pop(sym, None)
            return False, resolved_authority, resolved_merit
        entry_capital_steps.pop(sym, None)
        entry_holds[sym] = reason
        return True, resolved_authority, False

    def _reconcile_live_guards(
        now_dt: datetime,
        sess: str,
        rows_map: dict[str, dict[str, Any]] | None = None,
        *,
        fresh_generation: bool = False,
    ) -> None:
        nonlocal cached_ledger_sig, guards, stop_coverage_actions
        prev_guards = dict(guards)
        cal_trails = _get_calibration_trails()
        with open_bounded_duckdb(
            manifest_dir / "paper_farm_runner.duckdb",
            lock_attempts=30,
            lock_retry_base_sec=0.1,
        ):
            raw_snapshots: _BrokerPairs | None = {} if fresh_generation else None
            mutation_attempts = _broker_mutation_attempts(farm) if fresh_generation else None
            positions = (
                refresh_accounts(farm, now_dt, sess, publish=False, raw_snapshots=raw_snapshots)
                or {}
            )
            guards = restore_guards(farm, positions, existing_guards=guards)
            adoption_skips.clear()
            adopt_unmanaged_broker_positions(
                farm,
                guards,
                positions=positions,
                session=sess,
                movers_by_symbol=rows_map,
                calibration_trails=cal_trails,
                now_utc=now_dt,
                skipped=adoption_skips,
            )
            # Every reconcile ends with the stop-coverage invariant (R1).
            snapshots = None
            if (
                raw_snapshots is not None
                and raw_snapshots.keys() == farm.lanes.keys()
                and mutation_attempts == _broker_mutation_attempts(farm)
            ):
                snapshots = {
                    acct: (pos, _flatten_open_orders(orders))
                    for acct, (pos, orders) in raw_snapshots.items()
                }
            stop_coverage_actions = ensure_native_protective_stops(
                farm, guards, session=sess, now_utc=now_dt, snapshots=snapshots
            )
            reconcile_closed_guards_for_reverse_and_reentry(
                farm,
                prev_guards=prev_guards,
                active_guards=guards,
                positions=positions,
                pending_reverses=pending_reverses,
                reentry_cooldowns=reentry_cooldowns,
                session=sess,
                now_utc=now_dt,
            )
            _restore_reverse_queue(farm, pending_reverses, now_utc=now_dt)
            for g_sym, guard in guards.items():
                row_meta = rows_map.get(g_sym) if rows_map else None
                if isinstance(row_meta, dict):
                    raw_sp = row_meta.get("spread_bps")
                    if raw_sp not in (None, "") and not isinstance(raw_sp, bool):
                        cand_sp = Decimal(str(raw_sp))
                        if cand_sp.is_finite() and cand_sp >= Decimal("0"):
                            guard.spread_bps = cand_sp
                _sync_guard_pyramid_metadata(
                    guard,
                    macro_regime=(
                        cached_scan_doc.get("macro_regime", {}).get("regime")
                        if isinstance(cached_scan_doc, Mapping)
                        and isinstance(cached_scan_doc.get("macro_regime"), Mapping)
                        else None
                    ),
                    row_meta=row_meta if isinstance(row_meta, Mapping) else None,
                )
                cal_raw = (
                    row_meta.get("min_trailing_pct")
                    if isinstance(row_meta, dict) and row_meta.get("min_trailing_pct") is not None
                    else cal_trails.get(g_sym)
                )
                parsed_cal = _parse_calibrated_min_trailing_pct(cal_raw)
                if parsed_cal is not None:
                    guard.calibrated_min_trailing_pct = parsed_cal
                    ref_px = guard._filled_entry_price() or guard.initial
                    if ref_px > Decimal("0"):
                        guard.non_noise_min_trail_pct = guard._effective_non_noise_min_trail_pct(
                            sess, ref_px, guard._trail_spec(sess, ref_px)
                        )
        cached_ledger_sig = _ledger_sig()

    def audit_coverage(
        snapshots: Mapping[str, tuple[list[Any], list[Any]]], now_dt: datetime, sess: str
    ) -> None:
        """Coverage audit of one read cycle: the entry hold (R13) and the manifest (R12).

        The snapshot was read before this cycle's reconcile acts, so it shows what the last
        reconcile left behind plus whatever happened since. Entries are held while a position
        in it has no guard, or neither full native cover nor an exit in flight; the hold
        clears on the first complete audit that finds none. An audit that could not read every
        lane decides nothing. It never raises into the reconcile.
        """
        nonlocal coverage_summary, last_coverage_hash, last_coverage_write
        try:
            positions = {
                acct: {str(getattr(pos, "symbol", "")): pos for pos in lane_positions}
                for acct, (lane_positions, _orders) in snapshots.items()
            }
            orders: dict[str, list[Any] | None] = {
                acct: lane_orders for acct, (_positions, lane_orders) in snapshots.items()
            }
            complete = set(snapshots) >= set(farm.required_accounts)
            rows, gaps = _coverage_rows(
                farm,
                guards,
                positions,
                orders,
                session=sess,
                now_utc=now_dt + timedelta(microseconds=clock_offset_ns // 1000),
                ineligible=adoption_skips,
            )
            hold_report_status: str | None = None
            if complete:
                if gaps:
                    newly_held = not entry_hold["held"]
                    if newly_held:
                        entry_hold["holds_total"] += 1
                        entry_hold["since_utc"] = now_dt.isoformat()
                        entry_hold["status_before"] = base_status
                        LOG.warning("Entries held: no working protective order for %s", gaps)
                    entry_hold.update(held=True, cause="PROTECTION_GAP", positions=gaps)
                    if newly_held:
                        hold_report_status = "ENTRY_HELD"
                elif entry_hold["held"]:
                    LOG.warning("Entry hold cleared: every broker position is protected")
                    entry_hold.update(
                        held=False,
                        cause=None,
                        since_utc=None,
                        positions=[],
                        last_cleared_utc=now_dt.isoformat(),
                    )
                    entry_hold.pop("status_before", None)
                    hold_report_status = base_status
            unprotected = sum(row["unprotected_shares_count"] for row in rows)
            # What the record states, without the ages that move on every cycle.
            stated = [
                [row[key] for key in sorted(row) if not key.endswith("_age_secs")] for row in rows
            ]
            digest = hashlib.sha256(
                json.dumps([stated, gaps, complete], default=str).encode()
            ).hexdigest()
            due = time.monotonic() - last_coverage_write >= LOSSLESS_COVERAGE_REPORT_SECS
            if digest == last_coverage_hash and not due and hold_report_status is None:
                return
            record = build_lossless_coverage_record(
                farm,
                guards,
                positions,
                session=sess,
                now_utc=now_dt,
                last_feed_trade=last_feed_trade,
                open_orders=orders,
                ineligible=adoption_skips,
                coverage_rows=(rows, gaps),
            )
            record["complete"] = complete
            record["accounts_not_read"] = sorted(set(farm.required_accounts) - set(snapshots))
            if not complete:
                # A lane that was not read attests nothing about its shares.
                record["all_shares_protected"] = False
            record["entry_hold"] = dict(entry_hold)
            _atomic_write_json(coverage_path, record)
            last_coverage_write, last_coverage_hash = time.monotonic(), digest
            coverage_summary = {
                "manifest": coverage_path.name,
                "generated_at_utc": record["generated_at_utc"],
                "complete": complete,
                "all_shares_protected": record["all_shares_protected"],
                "position_shares_total": record["position_shares_total"],
                "natively_protected_shares": record["natively_protected_shares"],
                "synthetically_supervised_shares": record["synthetically_supervised_shares"],
                "unprotected_shares_count": unprotected,
                "inputs_hash": record["inputs_hash"],
            }
            if hold_report_status is not None:
                report(hold_report_status, force=True)
        except Exception:
            supervision_faults["coverage_audit"] += 1
            LOG.exception("Coverage audit failed")

    def _reconcile_stop_coverage(
        now_dt: datetime, sess: str, *, forced: bool = False, same_tick: _BrokerPairs | None = None
    ) -> None:
        """Timer path: stop coverage and adoption from broker truth alone (R1, R5).

        It needs neither a trade print nor the scanner file, and it reads positions itself, so
        it also runs when the account refresh is refused. A position without a guard, a side
        flip or a finished lifecycle rebuilds the guards (restore + adoption) at once. The one
        pair per lane comes from Reg-T if still current, or from reads budgeted outside the exit
        reserve (R14), and also feeds the audit. ``forced`` (a fill event on the trade-update
        stream) rebuilds without waiting out the pause after an unresolved rebuild.
        """
        nonlocal cached_ledger_sig, guards, stop_coverage_actions
        snapshots, read_tags = _read_broker_snapshots(farm, now_dt.timestamp(), same_tick)
        audit_coverage(snapshots, now_dt, sess)
        actions = read_tags + ensure_native_protective_stops(
            farm, guards, session=sess, now_utc=now_dt, snapshots=snapshots
        )
        if sess == "RTH":
            reconciled_any = False
            for acct, (snap_positions, _snap_orders) in snapshots.items():
                lane = farm.lanes.get(acct)
                if lane is None:
                    continue
                for pos in snap_positions:
                    parsed = _parse_position_for_adoption(pos)
                    if parsed is None:
                        continue
                    sym, pos_side, _abs_qty, _entry_px, _curr_px = parsed
                    guard = guards.get(sym)
                    if (
                        guard is None
                        or guard.lane is not lane
                        or guard.side != pos_side
                        or guard.lifecycle_closed
                        or guard.triggered
                        or guard.deferred_breach_owner_pending
                        or not guard._synthetic_parent
                        or not guard.crossed_stop_cover_shortfall
                    ):
                        continue
                    broker_px = runner._positive_decimal(getattr(pos, "current_price", None))
                    if broker_px is None or not runner._at_or_through(
                        broker_px, guard.stop, long=pos_side == "LONG"
                    ):
                        continue
                    if not guard._reconcile_crossed_partial_stop_shortfall(
                        price=broker_px, session=sess
                    ):
                        continue
                    reconciled_any = True
                    if time.monotonic() - guard.last_exit_check < 1:
                        continue
                    if not guard.lane.rate_budget.try_consume(time.time(), is_exit=True):
                        continue
                    guard.last_exit_check = time.monotonic()
                    _, sched = engine.select_pooled_trailing_schedule(guard.natr)
                    prof = engine.get_session_protection_profile(sess, sched)
                    try:
                        guard._run_exit_ladder(
                            broker_px, sess, profile=prof, force_exit=False, now_utc=now_dt
                        )
                    except (APIError, OSError) as exc:
                        status_code = getattr(exc, "status_code", None)
                        guard._note_protection_fault(
                            f"EXIT_BROKER_ERROR_{status_code or 'IO'}", exc
                        )
            if reconciled_any:
                refreshed_snaps, _ = _read_broker_snapshots(farm, now_dt.timestamp())
                if refreshed_snaps:
                    audit_coverage(refreshed_snaps, now_dt, sess)

        def rebuild_keys(tags: list[str]) -> set[str]:
            return {
                tag.rsplit(":", 1)[0] for tag in tags if tag.rsplit(":", 1)[-1] in _REBUILD_ACTIONS
            }

        now_mono = time.monotonic()
        due = {
            key
            for key in rebuild_keys(actions)
            if forced or now_mono >= rebuild_hold_until.get(key, 0.0)
        }
        if due:
            with open_bounded_duckdb(
                manifest_dir / "paper_farm_runner.duckdb",
                lock_attempts=30,
                lock_retry_base_sec=0.1,
            ):
                positions = {
                    acct: {
                        str(pos.symbol): pos
                        for pos in lane.trading_client.get_all_positions() or ()
                    }
                    for acct, lane in farm.lanes.items()
                }
                guards = restore_guards(farm, positions, existing_guards=guards)
                adoption_skips.clear()
                adopt_unmanaged_broker_positions(
                    farm,
                    guards,
                    positions=positions,
                    session=sess,
                    movers_by_symbol=(
                        _merge_scanner_candidate_rows(cached_scan_doc, default_session=sess)
                        if cached_scan_doc is not None
                        else None
                    ),
                    calibration_trails=_get_calibration_trails(),
                    now_utc=now_dt,
                    skipped=adoption_skips,
                )
                actions = ensure_native_protective_stops(farm, guards, session=sess, now_utc=now_dt)
                _restore_reverse_queue(farm, pending_reverses, now_utc=now_dt)
            cached_ledger_sig = _ledger_sig()
            # What a rebuild could not resolve (an ineligible position, a fill still settling)
            # is looked at again after a pause, not on every tick.
            for key in rebuild_keys(actions) & due:
                rebuild_hold_until[key] = time.monotonic() + REBUILD_RETRY_HOLD_SECS
        stop_coverage_actions = actions

    def report(status: str, *, force: bool = False) -> None:
        nonlocal base_status, previous_status, previous_transition_sig, last_report
        nonlocal reported_reconcile_status, reported_stream_sync_status
        if status != "STOPPED":
            if status not in {"ENTRY_HELD", "DATA_STALE", "STREAM_SYNC_DEGRADED"}:
                base_status = status
            # Keep the underlying feed state current while a protection gap holds entries.
            if entry_hold["held"] and status in {"AWAITING_MARKET_DATA", "SUPERVISING"}:
                status = "ENTRY_HELD"
            if data_stale_symbols and status != "CLOSED":
                # A guard has had no confirmed price for GUARD_DATA_STALE_SECS (R2).
                status = "DATA_STALE"
            elif stream_sync_health["status"] == "FAILING" and status != "CLOSED":
                # Repeated failed market-data stream-sync sends (even with zero open guards).
                status = "STREAM_SYNC_DEGRADED"
        now_mono = time.monotonic()
        transition_sig = compute_execution_transition_signature(
            status=status,
            entry_fault=entry_hold["held"] is True,
            guards=guards,
            pending_reverses=pending_reverses,
            reentry_cooldowns=reentry_cooldowns,
            lanes=farm.lanes,
        )
        should_flush, event_type = should_flush_execution_report(
            transition_sig=transition_sig,
            previous_transition_sig=previous_transition_sig,
            elapsed_secs=now_mono - last_report,
            steady_state_interval_secs=min(
                STEADY_STATE_REPORT_INTERVAL_SECS, STATUS_HEARTBEAT_SECS
            ),
            force=force
            or status != previous_status
            or reconcile_health["status"] != reported_reconcile_status
            or stream_sync_health["status"] != reported_stream_sync_status,
        )
        if not should_flush:
            return
        now_report = datetime.now(UTC)
        curr_sess = current_session()
        active_positions = [guards[s].to_position_snapshot(curr_sess) for s in sorted(guards)]
        adopted_external_n = sum(1 for p in active_positions if p.get("adopted_external") is True)
        synthetic_offhours_n = sum(
            1
            for p in active_positions
            if str(p.get("execution_mechanism") or "").startswith("SYNTHETIC_")
        )
        peak_reverse_n = sum(1 for p in active_positions if p.get("peak_reverse_armed") is True)
        rapid_reentry_n = sum(1 for p in active_positions if p.get("rapid_reentry_ready") is True)
        reverse_candidates = [
            p["reverse_candidate"]
            for p in active_positions
            if isinstance(p.get("reverse_candidate"), dict)
        ]
        guard_sides = {s.strip().upper(): (g.side, g.lane.account) for s, g in guards.items()}
        seen_conflict_pairs: set[tuple[str, str]] = set()
        opposing_pair_conflicts: list[dict[str, str]] = []
        for s_key in sorted(guard_sides):
            g_side, _ = guard_sides[s_key]
            conflict = find_opposing_inverse_pair_conflict(s_key, g_side, guard_sides)
            if conflict is not None:
                pair_key = (
                    min(s_key, conflict["opposing_symbol"]),
                    max(s_key, conflict["opposing_symbol"]),
                )
                if pair_key not in seen_conflict_pairs:
                    seen_conflict_pairs.add(pair_key)
                    opposing_pair_conflicts.append(conflict)
        now_epoch = time.time()
        cutoff_60s = now_epoch - 60.0
        live_rpm_per_account: dict[str, dict[str, Any]] = {}
        dyn_cadence_by_acct: dict[str, float] = {}
        total_used_rpm_60s = 0
        total_alpaca_max_rpm = 0
        total_alpaca_exit_reserve_rpm = 0
        rpm_breakdown_totals = {
            "entries_60s": 0,
            "exits_60s": 0,
            "stop_ratchets_60s": 0,
            "entry_repegs_60s": 0,
            "nbbo_keepalive_polls_60s": 0,
        }
        for acct_name in sorted(farm.lanes):
            acct_lane = farm.lanes[acct_name]
            rb = acct_lane.rate_budget
            raw_ts = getattr(rb, "_timestamps", ())
            used_60s = sum(1 for ts in raw_ts if ts > cutoff_60s)
            lane_act = acct_lane.rpm_activity_counts(now_epoch)
            rpm_breakdown_totals["entries_60s"] += int(lane_act.get("entries", 0))
            rpm_breakdown_totals["exits_60s"] += int(lane_act.get("exits", 0))
            rpm_breakdown_totals["stop_ratchets_60s"] += int(lane_act.get("stop_ratchets", 0))
            rpm_breakdown_totals["entry_repegs_60s"] += int(lane_act.get("entry_repegs", 0))
            rpm_breakdown_totals["nbbo_keepalive_polls_60s"] += int(
                lane_act.get("nbbo_keepalive_polls", 0)
            )
            max_rpm_i = int(rb.max_rpm)
            exit_res_i = int(rb.exit_reserve_rpm)
            entry_cap_i = max(0, max_rpm_i - exit_res_i)
            total_used_rpm_60s += used_60s
            total_alpaca_max_rpm += max_rpm_i
            total_alpaca_exit_reserve_rpm += exit_res_i
            remaining_total_i = max(0, max_rpm_i - used_60s)
            dyn_cadence = _lane_trailing_modify_cadence_secs(
                acct_lane,
                fast_sell_armed=any(
                    g.lane.account == acct_name and g.fast_sell_armed for g in guards.values()
                ),
                remaining_rpm=remaining_total_i,
            )
            dyn_cadence_by_acct[acct_name] = dyn_cadence
            gov = resolve_effective_rpm_governor(acct_lane, now_s=now_epoch)
            live_rpm_per_account[acct_name] = {
                "lane_id": acct_lane.profile["lane_id"],
                "venue_profile": acct_lane.venue_profile,
                "used_rpm_60s": used_60s,
                "max_rpm": max_rpm_i,
                "effective_max_rpm": gov["effective_max_rpm"],
                "observed_broker_ratelimit_limit": gov["observed_broker_ratelimit_limit"],
                "observed_broker_ratelimit_remaining": gov["observed_broker_ratelimit_remaining"],
                "broker_ratelimit_observation": gov["broker_ratelimit_observation"],
                "tier1_ratelimit_report_only": (
                    _report_tier1_ratelimit(evidence_dir, now_report)
                    if is_live and gov["broker_ratelimit_observation"] is None
                    else None
                ),
                "last_trading_response": gov["last_trading_response"],
                "last_order_limit_mismatch": gov["last_order_limit_mismatch"],
                "recent_trading_errors": gov["recent_trading_errors"],
                "rate_limit_tier_mismatch": gov["rate_limit_tier_mismatch"],
                "rpm_governor_mode": gov["rpm_governor_mode"],
                "entry_repeg_interval_secs": gov["entry_repeg_interval_secs"],
                "early_window_nbbo_poll_symbols": gov["early_window_nbbo_poll_symbols"],
                "entry_modify_budget_rpm": entry_cap_i,
                "exit_reserve_rpm": exit_res_i,
                "remaining_total_rpm": remaining_total_i,
                "remaining_entry_rpm": max(0, entry_cap_i - used_60s),
                "dynamic_ratchet_cadence_secs": dyn_cadence,
                "utilization_pct": round((used_60s / max_rpm_i) * 100.0, 2) if max_rpm_i else 0.0,
                "counters": {k: int(v) for k, v in acct_lane.counters.items()},
            }
        exit_reserve_remaining = max(
            0,
            min(
                total_alpaca_exit_reserve_rpm,
                total_alpaca_max_rpm - total_used_rpm_60s,
            ),
        )
        rpm_activity_breakdown_60s = rpm_breakdown_totals | {
            "exit_reserve_rpm_remaining": exit_reserve_remaining
        }
        payload = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "status": status,
            "event_type": event_type,
            "report_interval_secs": STEADY_STATE_REPORT_INTERVAL_SECS,
            "active_session": curr_sess,
            # From the coordinator's environment and tier-3 opt-in, never constants.
            "paper_only": farm.environment == "PAPER",
            "live_execution_enabled": farm.autonomous_opt_in is True,
            "micro_live_1share_enabled": is_live and is_live_micro_1share_enabled(),
            "micro_live_1share_entries_total": sum(
                int(ln.counters.get("micro_live_1share_entries", 0)) for ln in farm.lanes.values()
            ),
            "dynamic_confidence_sizing_enabled": (
                is_live and is_live_dynamic_confidence_sizing_enabled()
            ),
            "auto_leverage_high_confidence_enabled": (
                is_live and is_live_auto_leverage_high_confidence_enabled()
            ),
            "pyramid_tranches_executed_total": sum(
                int(ln.counters.get("pyramid_tranches_executed", 0)) for ln in farm.lanes.values()
            ),
            "confidence_scaled_entries_total": sum(
                int(ln.counters.get("confidence_scaled_entries", 0))
                + int(ln.counters.get("confidence_scaled_live_entries", 0))
                for ln in farm.lanes.values()
            ),
            "disarmed_false_alarms_total": disarmed_false_alarms_total
            + sum(int(ln.counters.get("disarmed_false_alarms", 0)) for ln in farm.lanes.values()),
            "adverse_below_entry_cuts_total": sum(
                int(ln.counters.get("adverse_below_entry_cuts", 0)) for ln in farm.lanes.values()
            ),
            "managed_symbols": sorted(guards),
            "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
            "mtf_sync_buffer_summary": mtf_sync_buffer.snapshot_summary(),
            **(
                {
                    "paper_lane_assignments": {
                        "candidates": {
                            s: plan.model_dump(mode="json")
                            | {
                                "plan_only": (
                                    plan.account == IBKR_PAPER_ACCOUNT
                                    and not farm.ibkr.is_submitter_ready()
                                )
                            }
                            for s, plan in sorted(paper_candidates.items())
                            if s not in guards
                        },
                        "positions": {
                            p["symbol"]: p["strategy_assignment"] for p in active_positions
                        },
                    }
                }
                if not is_live
                else {}
            ),
            "tca_calibration_block_reason": tca_calibration_block_reason,
            "tick_admission_skips": dict(sorted(tick_admission_skips.items())),
            "external_farm_active_blocks_total": sum(
                int(ln.counters.get("external_farm_active_blocks", 0)) for ln in farm.lanes.values()
            ),
            "active_positions": active_positions,
            "active_positions_count": len(active_positions),
            "adopted_external_positions_count": adopted_external_n,
            "synthetic_offhours_trailed_count": synthetic_offhours_n,
            "peak_reverse_armed_count": peak_reverse_n,
            "rapid_reentry_ready_count": rapid_reentry_n,
            "reverse_candidates": reverse_candidates,
            "pending_reverse_queue": [p.to_dict() for _, p in sorted(pending_reverses.items())],
            "pending_reverse_count": len(pending_reverses),
            "reentry_cooldowns": {
                s: c.to_dict(now_utc=now_report) for s, c in sorted(reentry_cooldowns.items())
            },
            "hold_reason_detail": dict(sorted(hold_reason_detail.items())),
            "next_mover_rotation_queue": list(next_mover_rotation_queue),
            "auto_reverses_dispatched_total": sum(
                int(ln.counters.get("auto_reverses_dispatched", 0)) for ln in farm.lanes.values()
            ),
            "rapid_reentries_admitted_total": sum(
                int(ln.counters.get("rapid_reentries_admitted", 0)) for ln in farm.lanes.values()
            ),
            "gain_protect_exits_total": sum(
                int(ln.counters.get("gain_protect_exits", 0)) for ln in farm.lanes.values()
            ),
            "fast_sell_reentries_total": sum(
                int(ln.counters.get("fast_sell_reentries", 0)) for ln in farm.lanes.values()
            ),
            "dynamic_ratchet_cadence_secs": dyn_cadence_by_acct,
            "reentry_cooldown_blocks_total": sum(
                int(ln.counters.get("reentry_cooldown_blocks", 0)) for ln in farm.lanes.values()
            ),
            "entry_repegs_total": sum(
                int(ln.counters.get("entry_repegs", 0)) for ln in farm.lanes.values()
            ),
            "passive_entry_fills_total": sum(
                int(ln.counters.get("passive_entry_fills", 0)) for ln in farm.lanes.values()
            ),
            "adverse_selection_watch_symbols": sorted(adverse_watch_symbols),
            "rpm_activity_breakdown_60s": rpm_activity_breakdown_60s,
            "opposing_pair_conflicts": opposing_pair_conflicts,
            "rate_budget_live_rpm": {
                "window_secs": 60,
                "alpaca_used_rpm_60s": total_used_rpm_60s,
                "alpaca_max_rpm": total_alpaca_max_rpm,
                "alpaca_exit_reserve_rpm": total_alpaca_exit_reserve_rpm,
                "alpaca_utilization_pct": round(
                    (total_used_rpm_60s / total_alpaca_max_rpm) * 100.0, 2
                )
                if total_alpaca_max_rpm
                else 0.0,
                "per_account": live_rpm_per_account,
            },
            "account_equity_snapshots": {
                acct_name: {
                    "equity": str(acct_lane.start_equity),
                    "last_equity": str(acct_lane.broker_last_equity),
                    "synced_at_utc": acct_lane.broker_equity_synced_at_utc,
                    "source": "execution_supervisor_broker_refresh",
                }
                for acct_name, acct_lane in farm.lanes.items()
                if acct_lane.equity_verified_at is not None
                and acct_lane.start_equity > Decimal("0")
                and acct_lane.broker_last_equity is not None
                and acct_lane.broker_last_equity > Decimal("0")
                and acct_lane.broker_equity_synced_at_utc
            },
            "venue_order_handles": farm.venue_order_handles(session=curr_sess),
            "streams": ["sip", "boats"],
            "last_trade_utc": {feed.value: ts.isoformat() for feed, ts in last_feed_trade.items()},
            # True only while the protection check holds entries; it clears itself (R13).
            "entry_fault": entry_hold["held"] is True,
            "entry_hold": dict(entry_hold),
            "entry_rejected_total": dict(sorted(entry_rejections.items())),
            "supervision_faults": dict(supervision_faults),
            "reconcile_health": dict(reconcile_health),
            "stream_sync_health": dict(stream_sync_health),
            "protection_faults": {
                sym: {
                    "code": guard.protection_fault_code,
                    "consecutive": int(guard.protection_fault_count),
                    "alert": protection_fault_alerts(
                        guard.protection_fault_code, guard.protection_fault_count
                    ),
                }
                for sym, guard in sorted(guards.items())
                if guard.protection_fault_code
            },
            "clock_skew": dict(clock_state),
            "data_plane": {
                "rest_fallback_after_secs": GUARD_PRICE_REST_FALLBACK_SECS,
                "data_stale_after_secs": GUARD_DATA_STALE_SECS,
                "rest_polls": rest_polls,
                "data_stale_symbols": list(data_stale_symbols),
                "stream_faults": dict(sorted(stream_faults.items())),
                "streams_ended": sorted(streams_ended),
                "trade_update_streams": sorted(update_streams),
                "trade_update_fill_events": trade_update_fills,
            },
            "lossless_coverage": dict(coverage_summary),
            "stop_coverage": {
                "reconcile_secs": STOP_COVERAGE_RECONCILE_SECS,
                "last_actions": list(stop_coverage_actions),
                "reconcile_faults": stop_coverage_faults,
                "adoption_skipped": dict(sorted(adoption_skips.items())),
            },
        } | ({"entry_holds": dict(sorted(entry_holds.items()))} if is_live else {})
        _atomic_write_json(state_path, payload)
        terminal_feed_store.publish_terminal_feed_snapshot(
            mtf_sync_buffer.snapshot_symbol_clocks_and_closed_bars(
                as_of_utc=str(payload["generated_at_utc"]),
                subscribed_symbols=sorted(watching),
            ),
            manifest_dir=state_path.parent,
            as_of_utc=str(payload["generated_at_utc"]),
            session=curr_sess,
            status=status,
            subscribed_symbols=sorted(watching),
        )
        previous_status = status
        reported_reconcile_status = reconcile_health["status"]
        reported_stream_sync_status = stream_sync_health["status"]
        previous_transition_sig, last_report = transition_sig, now_mono
        valkey_pub.publish(build_valkey_execution_payload(payload))

    def abandon_reconcile_pass(exc: BaseException) -> None:
        """Drop what a refresh pass that raised had built and record the failure.

        The half-built candidates, holds and rotation queue are not published; the loop's
        heartbeat publishes the health.
        """
        nonlocal reconcile_first_failure_mono
        candidates.clear()
        ibkr_candidates.clear()
        paper_candidates.clear()
        entry_holds.clear()
        hold_reason_detail.clear()
        next_mover_rotation_queue.clear()
        now_mono = time.monotonic()
        failed_at = datetime.now(UTC).isoformat()
        if reconcile_first_failure_mono is None:
            reconcile_first_failure_mono = now_mono
            reconcile_health["first_failure_utc"] = failed_at
        if scan_generation and scan_generation != completed_generation:
            reconcile_failed_generations.add(scan_generation)
        reconcile_health["consecutive_failures"] += 1
        reconcile_health["failures_total"] += 1
        reconcile_health["failed_generations"] = len(reconcile_failed_generations)
        reconcile_health["last_failure_utc"] = failed_at
        reconcile_health["last_error_type"] = type(exc).__name__
        reconcile_health["last_error"] = " ".join(str(exc).split())[:RECONCILE_ERROR_TEXT_MAX_CHARS]
        reconcile_health["status"] = (
            "FAILING"
            if len(reconcile_failed_generations) >= RECONCILE_FAILING_AFTER_GENERATIONS
            or now_mono - reconcile_first_failure_mono >= RECONCILE_FAILING_AFTER_SECS
            else "RETRYING"
        )

    def note_reconcile_recovered() -> None:
        """Nothing is owed any more: a pass completed, or the failed tick was not a pass."""
        nonlocal reconcile_first_failure_mono
        reconcile_first_failure_mono = None
        reconcile_failed_generations.clear()
        reconcile_health["consecutive_failures"] = 0
        reconcile_health["failed_generations"] = 0
        reconcile_health["first_failure_utc"] = None
        reconcile_health["status"] = "OK"

    def note_reconcile_pass_completed() -> None:
        """A refresh pass ran to its end. Called just before the status that pass reports."""
        nonlocal completed_generation
        completed_generation = scan_generation
        reconcile_health["last_completed_pass_utc"] = datetime.now(UTC).isoformat()
        note_reconcile_recovered()

    def refresh() -> None:
        nonlocal cached_scan_doc, cached_scan_sig, cached_scan_ts
        nonlocal cached_tca_ok, cached_tca_sig, guards, scan_generation
        try:
            scan_st = scan_path.stat()
        except FileNotFoundError:
            cached_scan_sig = None
            cached_scan_doc = None
            cached_scan_ts = None
            raise
        scan_sig = (scan_st.st_mtime_ns, scan_st.st_size, scan_st.st_ino)
        if scan_sig != cached_scan_sig or cached_scan_doc is None or cached_scan_ts is None:
            doc = read_json_retry(scan_path)
            scan_ts = datetime.fromisoformat(doc["generated_at_utc"])
            cached_scan_sig = scan_sig
            cached_scan_doc = doc
            cached_scan_ts = scan_ts
        else:
            doc = cached_scan_doc
            scan_ts = cached_scan_ts
        now = datetime.now(UTC)
        cur_ledger_sig = _ledger_sig()
        ledger_changed = cached_ledger_sig is not None and cur_ledger_sig != cached_ledger_sig
        has_closing_guard = any(g.triggered or g.reverse_flatten for g in guards.values())
        if not 0 <= (now - scan_ts).total_seconds() < 90:
            if ledger_changed or has_closing_guard:
                cur_sess = current_session()
                _reconcile_live_guards(now, cur_sess)
            candidates.clear()
            ibkr_candidates.clear()
            paper_candidates.clear()
            entry_holds.clear()
            hold_reason_detail.clear()
            next_mover_rotation_queue.clear()
            # A stale scan is a state, not a failure: there is no generation left to reconcile.
            note_reconcile_recovered()
            report("STALE_SCAN")
            return
        tca_file_sig = _file_stat_sig(tca_path)
        if tca_file_sig is not None:
            tca_sig: tuple[object, ...] = ("file", tca_file_sig)
        else:
            tca_sig = ("ledgers", *cur_ledger_sig)
        if tca_sig != cached_tca_sig or cached_tca_ok is None:
            cached_tca_ok = _calibration_allows_entry()
            cached_tca_sig = tca_sig
        calibration_ok = cached_tca_ok
        if doc["generated_at_utc"] == scan_generation:
            if ledger_changed or has_closing_guard:
                cur_sess = current_session()
                rows_cached = _merge_scanner_candidate_rows(doc, default_session=cur_sess)
                _reconcile_live_guards(now, cur_sess, rows_cached)
                report("SUPERVISING")
            if not calibration_ok:
                candidates.clear()
                paper_candidates.clear()
                report("TCA_RECALIBRATION_REQUIRED")
            if completed_generation == scan_generation:
                # This generation's pass is done, so a tick that failed since (a lost race on
                # the scan file, a locked ledger) owes nothing. A generation whose own pass
                # raised stays failed until a later pass completes.
                note_reconcile_recovered()
            return
        nonlocal disarmed_false_alarms_total
        session = current_session()
        candidates.clear()
        ibkr_candidates.clear()
        paper_candidates.clear()
        entry_holds.clear()
        hold_reason_detail.clear()
        next_mover_rotation_queue.clear()
        mtf_watch_symbols.clear()
        raw_watch = doc.get("mtf_watch_symbols")
        if isinstance(raw_watch, Sequence) and not isinstance(raw_watch, (str, bytes)):
            for w_sym in raw_watch:
                s_u = str(w_sym or "").strip().upper()
                if s_u == "*":
                    mtf_watch_wildcard["enabled"] = True
                elif s_u:
                    mtf_watch_symbols.add(s_u)
        if doc.get("market_wide_ws_wildcard") is True:
            mtf_watch_wildcard["enabled"] = True
        for bucket_key in (
            "first_hint_unusual_volume_movers",
            "early_stage_ignition_movers",
            "full_market_top_movers",
        ):
            for b_row in doc.get(bucket_key) or ():
                if isinstance(b_row, Mapping):
                    b_sym = str(b_row.get("symbol") or "").strip().upper()
                    if b_sym:
                        mtf_watch_symbols.add(b_sym)
        # Serialize ledger reconciliation with the scheduled observation.
        rows = _merge_scanner_candidate_rows(doc, default_session=session)
        _reconcile_live_guards(now, session, rows, fresh_generation=True)
        scan_generation = doc["generated_at_utc"]
        attempts.clear()
        macro_regime = doc["macro_regime"]["regime"]
        # R7: a flip is reversible until the exit is sent, and on live it must persist.
        apply_regime_flip_policy(
            guards,
            market_regime=macro_regime,
            rows=rows,
            session=session,
            generation_utc=scan_ts,
        )
        for guard in guards.values():
            if (
                guard.reverse_flatten
                and guard.reverse_candidate is None
                and guard.regt_trim_target_qty != 0
            ):
                entry_ref = guard._reference_entry_price() or guard.initial
                row_px = rows.get(guard.symbol, {}).get("last_price")
                trig_px = (
                    Decimal(str(row_px))
                    if row_px not in (None, "", 0) and not isinstance(row_px, bool)
                    else entry_ref
                )
                if not trig_px.is_finite() or trig_px <= Decimal("0"):
                    trig_px = entry_ref
                guard._record_reverse_candidate(
                    trig_px,
                    session,
                    guard._trail_spec(session, entry_ref),
                    now_utc=now,
                )
        if not calibration_ok:
            note_reconcile_pass_completed()
            report("TCA_RECALIBRATION_REQUIRED")
            return
        open_sides_refresh = _collect_open_symbol_sides(farm, guards=guards)
        if not is_live and farm.ibkr.submitter is None and farm.ibkr.is_gateway_ready(now_utc=now):
            farm.ibkr.auto_attach_native_submitter()
        ibkr_ready = _resolve_ibkr_routing_ready(
            farm.ibkr, is_live=is_live, session=session, now_utc=now
        )
        if not is_live:
            rows = _paper_scanner_rows(
                doc,
                _get_calibration_trails(),
                rank_path=evidence_dir / "conviction_potential_universe.json",
            )
        latest_ws_rows.clear()
        latest_ws_rows.update(rows)
        raw_macro_refresh = doc.get("macro_regime")
        macro_doc_refresh: Mapping[str, Any] = (
            raw_macro_refresh if isinstance(raw_macro_refresh, Mapping) else {}
        )
        if mtf_sync_buffer.snapshot_summary().get("symbols_count", 0) > 0 and rows:
            try:
                mtf_signals = evaluate_live_mtf_early_second_signals(
                    mtf_sync_buffer,
                    symbols=list(rows.keys()),
                    as_of_ns=int(now.timestamp() * 1_000_000_000),
                    enforce_prewall=False,
                    macro_regime=(1 if macro_regime == 1 else (-1 if macro_regime == -1 else 0)),
                    crash_detected=bool(macro_doc_refresh.get("crash_detected", False)),
                    stress_vix_level=_macro_stress_vix(macro_doc_refresh),
                    equity_usd=(
                        next(iter(farm.lanes.values())).start_equity
                        if farm.lanes
                        else Decimal("100000")
                    ),
                    now_s=now.timestamp(),
                    sec_advisory_only=not is_live,
                )
            except Exception:  # noqa: BLE001
                LOG.debug("MTF live early-second evaluation skipped in refresh", exc_info=True)
                mtf_signals = {}
            for m_sym, m_bundle in mtf_signals.items():
                if m_sym not in rows:
                    continue
                cur_r = dict(rows[m_sym])
                raw_side_u = str(cur_r.get("side") or "").strip().upper()
                row_side: risk.Side | None = (
                    "SHORT"
                    if raw_side_u in {"SELL", "SHORT"}
                    else ("LONG" if raw_side_u in {"BUY", "LONG"} else None)
                )
                m_sig = m_bundle["signal"]
                if row_side is None or m_sig.symbol != m_sym or m_sig.side != row_side:
                    continue
                m_opp = m_bundle["opportunity"]
                m_dec = m_bundle["decision"]
                m_conv_sig = m_bundle["conviction_signal"]
                paper_conviction = (
                    m_conv_sig if not is_live and is_prewall_paper_only_signal(m_conv_sig) else None
                )
                is_obs_postwall_paper = (
                    not is_live
                    and paper_conviction is None
                    and getattr(m_conv_sig, "paper_only", False) is True
                    and getattr(m_conv_sig, "live_execution_enabled", True) is False
                )
                if cur_r.get("early_second_signal") is None:
                    cur_r["early_second_signal"] = m_sig
                if (
                    cur_r.get("opportunity") is None
                    # Confidence has no provenance: it only travels with the signal behind it.
                    and cur_r["early_second_signal"] is m_sig
                    and m_opp.symbol == m_sym
                    and m_opp.side == row_side
                ):
                    cur_r["opportunity"] = m_opp
                if (
                    cur_r.get("auto_leverage_decision") is None
                    and (is_live or paper_conviction is not None)
                    and isinstance(m_dec, conviction.MaxAutoLeverageDecision)
                    and m_dec.symbol == m_sym
                    and m_dec.side == row_side
                ):
                    cur_r["auto_leverage_decision"] = m_dec
                if cur_r.get("early_second_stage") is None:
                    cur_r["early_second_stage"] = m_bundle["early_second_stage"]
                if cur_r.get("mtf_sync_score") is None:
                    cur_r["mtf_sync_score"] = float(m_bundle["mtf_sync_score"])
                if cur_r.get("lossless_trailing_profile") is None:
                    cur_r["lossless_trailing_profile"] = m_bundle["lossless_trailing_profile"]
                if paper_conviction is not None and cur_r.get("conviction_signal") is None:
                    # Pre-wall FIT calibration signal (<= 2026-10-15) only.
                    cur_r["conviction_signal"] = paper_conviction
                elif is_obs_postwall_paper:
                    # Post-wall live paper MTF signal: tagged observational & excluded from FIT.
                    cur_r.setdefault("observational_postwall_conviction_signal", m_conv_sig)
                    cur_r["observational_postwall_paper"] = True
                    cur_r["excluded_from_fit"] = True
                rows[m_sym] = cur_r
        adverse_watch_map = _get_adverse_watch_map()
        adverse_watch_symbols.clear()
        adverse_watch_symbols.update(
            s for s, st in adverse_watch_map.items() if st.get("adverse_selection_watch")
        )
        mtf_sync_doc = _get_mtf_sync_doc(doc)

        def _mtf_priority_rank(r: Mapping[str, Any]) -> int:
            ctx = resolve_mtf_sync_context(r, mtf_sync=mtf_sync_doc, market_rows=rows)
            r_side = str(r.get("side") or "").strip().upper()
            if ctx["prioritize_longs"]:
                return 0 if r_side in ("BUY", "LONG") else 1
            if ctx["prioritize_shorts"]:
                return 0 if r_side in ("SELL", "SHORT") else 1
            return 0

        sources = (
            sorted(
                rows.values(),
                key=lambda r: (
                    _mtf_priority_rank(r),
                    r.get("extreme_mover_eligible") is not True,
                    -float(_row_rvol(r) or 0.0),
                ),
            )
            if is_live
            else sorted(
                rows.values(),
                key=lambda r: _paper_priority_sort_key(r, _mtf_priority_rank(r)),
            )
        )

        def _append_rotation(
            src_row: dict[str, Any],
            *,
            tgt_sym: str | None,
            tgt_side: str | None,
            tgt_acct: str | None,
            tgt_lane: str | None,
            reason: str,
            actionable: bool,
            has_lineage: bool = False,
        ) -> None:
            raw_sym = str(src_row.get("symbol") or "").strip().upper()
            cd_obj = reentry_cooldowns.get(tgt_sym or raw_sym) or reentry_cooldowns.get(raw_sym)
            cd_ready = cd_obj.is_ready(now) if cd_obj is not None else True
            cd_rem = cd_obj.cooldown_remaining_secs(now) if cd_obj is not None else 0.0
            eff_reason = reason
            eff_actionable = actionable
            if reason == "NONE" and cd_obj is not None and not cd_ready:
                eff_reason = "REENTRY_COOLDOWN_ACTIVE"
                eff_actionable = False
            elif reason == "NONE" and (tgt_sym or raw_sym) in guards:
                eff_reason = "ALREADY_OPEN_GUARD"
                eff_actionable = False
            raw_rvol = _row_rvol(src_row)
            next_mover_rotation_queue.append(
                {
                    "symbol": raw_sym,
                    "side": src_row.get("side"),
                    "session": src_row.get("session"),
                    "rvol_normalized": float(raw_rvol) if raw_rvol is not None else None,
                    "natr_pct": src_row.get("natr_pct"),
                    "peak_confirmed": src_row.get("peak_confirmed") is True,
                    "setup_archetype": src_row.get("setup_archetype"),
                    "potential_category": src_row.get("potential_category"),
                    "target_symbol": tgt_sym or raw_sym,
                    "target_side": tgt_side,
                    "target_account": tgt_acct,
                    "target_lane_id": tgt_lane,
                    "actionable_now": eff_actionable,
                    "hold_reason": eff_reason,
                    "reentry_eligible": cd_ready,
                    "cooldown_remaining_secs": cd_rem,
                }
            )
            if eff_reason != "NONE":
                hold_key = tgt_sym or raw_sym
                hold_reason_detail.setdefault(
                    hold_key,
                    {
                        "symbol": hold_key,
                        "source_symbol": raw_sym,
                        "reason": eff_reason,
                        "tier": ("TIER1_OWNER_LINEAGE" if has_lineage else "TIER3_AUTONOMOUS")
                        if is_live
                        else "PAPER",
                        "session": src_row.get("session"),
                        "macro_regime": macro_regime,
                        "target_account": tgt_acct,
                        "reentry_eligible": cd_ready,
                        "cooldown_remaining_secs": cd_rem,
                    },
                )

        for row in sources:
            if not row.get("extreme_mover_eligible"):
                _append_rotation(
                    row,
                    tgt_sym=None,
                    tgt_side=None,
                    tgt_acct=None,
                    tgt_lane=None,
                    reason="NOT_ELIGIBLE",
                    actionable=False,
                )
                continue
            if row["session"] != session:
                _append_rotation(
                    row,
                    tgt_sym=None,
                    tgt_side=None,
                    tgt_acct=None,
                    tgt_lane=None,
                    reason="SESSION_MISMATCH",
                    actionable=False,
                )
                continue
            row_sym_u = str(row.get("symbol") or "").strip().upper()
            row_adverse_watch = row_sym_u in adverse_watch_symbols or (
                row.get("adverse_selection_watch") is True
            )
            if row_adverse_watch and not has_causal_structural_trigger(row):
                _append_rotation(
                    row,
                    tgt_sym=None,
                    tgt_side=None,
                    tgt_acct=None,
                    tgt_lane=None,
                    reason="ADVERSE_SELECTION_WATCH_NO_STRUCTURAL_TRIGGER",
                    actionable=False,
                )
                continue
            decisive_row = evaluate_mtf_decisive_entry(
                dict(row, environment="LIVE" if is_live else "PAPER"),
                mtf_sync=mtf_sync_doc,
                market_rows=rows,
                manifest_dir=evidence_dir,
            )
            if not decisive_row["admitted"]:
                disarmed_false_alarms_total += 1
                _append_rotation(
                    row,
                    tgt_sym=row.get("symbol"),
                    tgt_side=row.get("side"),
                    tgt_acct=None,
                    tgt_lane=None,
                    reason="MTF_LOW_CONFIDENCE_DISARMED",
                    actionable=False,
                )
                continue
            plan = None
            if is_live:
                route = select_short_or_inverse_fallback(
                    row["symbol"],
                    market_regime=macro_regime,
                    borrow_meta=row,
                    session=session,
                    mtf_sync=mtf_sync_doc,
                    market_rows=rows,
                )
                if route is None:
                    mtf_blk = resolve_mtf_sync_context(
                        row, mtf_sync=mtf_sync_doc, market_rows=rows
                    )["block_countertrend_inverse"]
                    neutral_blk = macro_regime == 0 and not is_causal_neutral_admission(row)
                    _append_rotation(
                        row,
                        tgt_sym=None,
                        tgt_side=None,
                        tgt_acct=None,
                        tgt_lane=None,
                        reason=(
                            "MTF_GREEN_TAPE_INVERSE_BLOCKED"
                            if mtf_blk
                            else ("MACRO_REGIME_NEUTRAL" if neutral_blk else "NO_AVAILABLE_LANE")
                        ),
                        actionable=False,
                    )
                    continue
                sym, side, origin = route
            else:
                plan = farm.route_situations(
                    row,
                    rows,
                    session=session,
                    macro_regime=macro_regime,
                    ibkr_ready=ibkr_ready,
                    now_s=now.timestamp(),
                    adverse_watch_symbols=adverse_watch_symbols,
                    market_indicator_mtf_sync=mtf_sync_doc,
                )
                if isinstance(plan, RouteHold):
                    _append_rotation(
                        row,
                        tgt_sym=None,
                        tgt_side=None,
                        tgt_acct=None,
                        tgt_lane=None,
                        reason=plan.reason,
                        actionable=False,
                    )
                    continue
                if plan is None:
                    mtf_blk = resolve_mtf_sync_context(
                        row, mtf_sync=mtf_sync_doc, market_rows=rows
                    )["block_countertrend_inverse"]
                    neutral_blk = macro_regime == 0 and not is_causal_neutral_admission(row)
                    _append_rotation(
                        row,
                        tgt_sym=None,
                        tgt_side=None,
                        tgt_acct=None,
                        tgt_lane=None,
                        reason=(
                            "MTF_GREEN_TAPE_INVERSE_BLOCKED"
                            if mtf_blk
                            else ("MACRO_REGIME_NEUTRAL" if neutral_blk else "NO_AVAILABLE_LANE")
                        ),
                        actionable=False,
                    )
                    continue
                sym, side, origin = plan.symbol, plan.side, plan.origin
                if sym in adverse_watch_symbols and not has_causal_structural_trigger(row):
                    _append_rotation(
                        row,
                        tgt_sym=sym,
                        tgt_side=side,
                        tgt_acct=plan.account,
                        tgt_lane=plan.lane_id,
                        reason="ADVERSE_SELECTION_WATCH_NO_STRUCTURAL_TRIGGER",
                        actionable=False,
                    )
                    continue
            target = rows.get(sym)
            requested_side = (
                plan.auto_leverage.requested_side if plan and plan.auto_leverage else side
            )
            if target is None or not target.get("natr_pct"):
                _append_rotation(
                    row,
                    tgt_sym=sym,
                    tgt_side=side,
                    tgt_acct=plan.account if plan else None,
                    tgt_lane=plan.lane_id if plan else None,
                    reason="TARGET_QUOTE_OR_NATR_MISSING",
                    actionable=False,
                )
                continue
            if find_opposing_inverse_pair_conflict(sym, side, open_sides_refresh) is not None:
                _append_rotation(
                    row,
                    tgt_sym=sym,
                    tgt_side=side,
                    tgt_acct=plan.account if plan else None,
                    tgt_lane=plan.lane_id if plan else None,
                    reason="OPPOSING_INVERSE_PAIR_CONFLICT",
                    actionable=False,
                )
                continue
            if (
                (sym == row["symbol"] or (plan and plan.auto_leverage))
                and (requested_side == "LONG") != (row["side"] == "BUY")
                and row.get("peak_confirmed") is not True
            ):
                _append_rotation(
                    row,
                    tgt_sym=sym,
                    tgt_side=side,
                    tgt_acct=plan.account if plan else None,
                    tgt_lane=plan.lane_id if plan else None,
                    reason="DIRECTION_REGIME_MISMATCH",
                    actionable=False,
                )
                continue
            if plan is not None:
                if sym in paper_candidates:
                    continue
                paper_candidates[sym] = plan
                # Route IBKR :4002 candidates strictly to the native IBKR submitter (never Alpaca).
                if plan.account == IBKR_PAPER_ACCOUNT:
                    if not is_live and farm.ibkr.is_submitter_ready(now_utc=now):
                        ibkr_target = target | {
                            "_source_row": row,
                            "_macro_regime": macro_regime,
                            "_adverse_selection_watch": (
                                row_adverse_watch or sym in adverse_watch_symbols
                            ),
                            "_mtf_sync_doc": mtf_sync_doc,
                            "_decisive_decision": decisive_row,
                        }
                        ibkr_candidates.setdefault(sym, (plan, ibkr_target, side, origin))
                        _append_rotation(
                            row,
                            tgt_sym=sym,
                            tgt_side=side,
                            tgt_acct=plan.account,
                            tgt_lane=plan.lane_id,
                            reason="NONE",
                            actionable=True,
                        )
                    else:
                        ibkr_hold = (
                            farm.ibkr.submitter_block_reason(now_utc=now)
                            or "IBKR_SUBMITTER_UNARMED"
                        )
                        _append_rotation(
                            row,
                            tgt_sym=sym,
                            tgt_side=side,
                            tgt_acct=plan.account,
                            tgt_lane=plan.lane_id,
                            reason=ibkr_hold,
                            actionable=False,
                        )
                    continue
                lane = farm.lanes[plan.account]
                rot_fb_env: Literal["PAPER", "LIVE"] = "LIVE" if is_live else "PAPER"
                rot_fb_gate = evaluate_symbol_feedback_gate(
                    evidence_dir, sym, lane_account=lane.account, environment=rot_fb_env
                )
                if rot_fb_gate.get("allowed") is not True:
                    disarmed_false_alarms_total += 1
                    paper_candidates.pop(sym, None)
                    _append_rotation(
                        row,
                        tgt_sym=sym,
                        tgt_side=side,
                        tgt_acct=lane.account,
                        tgt_lane=lane.profile["lane_id"],
                        reason="COMPOUNDING_BLEED_QUARANTINE",
                        actionable=False,
                    )
                    continue
                target = target | {
                    "_source_row": row,
                    "_macro_regime": macro_regime,
                    "_adverse_selection_watch": (row_adverse_watch or sym in adverse_watch_symbols),
                    "_mtf_sync_doc": mtf_sync_doc,
                    "compounding_feedback_status": str(rot_fb_gate.get("status") or "NEUTRAL"),
                    "compounding_feedback_observational_would_block": bool(
                        rot_fb_gate.get("would_block", False)
                    ),
                }
                _append_rotation(
                    row,
                    tgt_sym=sym,
                    tgt_side=side,
                    tgt_acct=lane.account,
                    tgt_lane=lane.profile["lane_id"],
                    reason="NONE",
                    actionable=True,
                )
            else:
                lane = select_situation_lane(
                    farm.lanes,
                    origin=origin,
                    natr_pct=target.get("natr_pct"),
                    rvol_normalized=_row_rvol(target),
                )
                if lane is None:
                    _append_rotation(
                        row,
                        tgt_sym=sym,
                        tgt_side=side,
                        tgt_acct=None,
                        tgt_lane=None,
                        reason="NO_AVAILABLE_LANE",
                        actionable=False,
                    )
                    continue
                rot_live_gate = evaluate_symbol_feedback_gate(
                    evidence_dir,
                    sym,
                    lane_account=lane.account,
                    environment="LIVE" if is_live else "PAPER",
                )
                if rot_live_gate.get("allowed") is not True:
                    disarmed_false_alarms_total += 1
                    _append_rotation(
                        row,
                        tgt_sym=sym,
                        tgt_side=side,
                        tgt_acct=lane.account,
                        tgt_lane=lane.profile["lane_id"],
                        reason="COMPOUNDING_BLEED_QUARANTINE",
                        actionable=False,
                    )
                    continue
                dyn_live_active = is_live and is_live_dynamic_confidence_sizing_enabled()
                micro_live_active = (
                    is_live and not dyn_live_active and is_live_micro_1share_enabled()
                )
                check_intent: engine.VenueOrderIntent = (
                    "OPERATOR_CONFIRMED_ENTRY"
                    if (dyn_live_active or micro_live_active)
                    else "AUTONOMOUS_ENTRY"
                )
                check_origin = (
                    _format_confidence_scaled_live_origin(origin)
                    if dyn_live_active
                    else (_format_micro_live_origin(origin) if micro_live_active else origin)
                )
                held, _, _ = _live_entry_hold(
                    lane,
                    sym,
                    check_intent,
                    side=side,
                    origin=check_origin,
                    now_utc=now,
                )
                if held:
                    _append_rotation(
                        row,
                        tgt_sym=sym,
                        tgt_side=side,
                        tgt_acct=lane.account,
                        tgt_lane=lane.profile["lane_id"],
                        reason=entry_holds.get(sym, "HOLD_TIER_NOT_GRANTED"),
                        actionable=False,
                    )
                    continue
                _append_rotation(
                    row,
                    tgt_sym=sym,
                    tgt_side=side,
                    tgt_acct=lane.account,
                    tgt_lane=lane.profile["lane_id"],
                    reason="NONE",
                    actionable=True,
                )
            target = target | {"_decisive_decision": decisive_row, "_mtf_sync_doc": mtf_sync_doc}
            candidates.setdefault(sym, (lane, target, side, origin))
        raw_macro_doc = doc.get("macro_regime")
        macro_doc: Mapping[str, Any] = raw_macro_doc if isinstance(raw_macro_doc, Mapping) else {}
        macro_vix = _macro_stress_vix(macro_doc)
        for g_sym, guard in guards.items():
            guard.active_guards_hint = max(1, len(guards))
            row_meta = rows.get(g_sym)
            _sync_guard_pyramid_metadata(
                guard,
                macro_regime=macro_regime,
                stress_vix_level=macro_vix,
                crash_detected=bool(macro_doc.get("crash_detected", False)),
                row_meta=row_meta,
            )
            if (
                isinstance(row_meta, Mapping)
                and not guard.triggered
                and not guard.reverse_flatten
                and not guard.lifecycle_closed
            ):
                cur_px = _parse_positive_decimal(row_meta.get("last_price"))
                if cur_px is None and guard.peak_favorable_px > Decimal("0"):
                    cur_px = guard.peak_favorable_px
                if cur_px is not None:
                    guard.evaluate_live_climax_reconcile_from_row(
                        row_meta,
                        current_price=cur_px,
                        session=session,
                        now_utc=now,
                    )
        active_feed = resolve_session_market_feed(session, time.time_ns() + clock_offset_ns)
        last = last_feed_trade.get(active_feed)
        note_reconcile_pass_completed()
        report(
            "CLOSED"
            if session == "CLOSED"
            else "SUPERVISING"
            if last and (now - last).total_seconds() < 60
            else "AWAITING_MARKET_DATA"
        )

    def handle(trade: Any, feed: DataFeed) -> None:
        nonlocal disarmed_false_alarms_total
        session = current_session()
        expected_feed = resolve_session_market_feed(session, time.time_ns() + clock_offset_ns)
        if session == "CLOSED" or feed != expected_feed:
            return
        sym = trade.symbol
        if trade.price <= 0:
            return
        if sym in guards:
            # R2: a guard acts on any print that is not older than the last one it saw. No
            # wall clock decides here, so a skewed host clock cannot stop a protective exit.
            guard = guards[sym]
            now_et_dt = datetime.now(UTC) + timedelta(microseconds=clock_offset_ns // 1000)
            unprot_cnt = int(coverage_summary.get("unprotected_shares_count", 0))
            tick_accepted = drive_guard_price(
                guard,
                Decimal(str(trade.price)),
                session,
                trade_ts=trade.timestamp,
                now_utc=now_et_dt,
                unprotected_shares_count=unprot_cnt,
            )
            if tick_accepted:
                stamp = _as_utc(trade.timestamp)
                if stamp is not None:
                    last_feed_trade[feed] = max(stamp, last_feed_trade.get(feed, stamp))
            if (
                tick_accepted
                and Decimal(str(getattr(guard.parent, "filled_qty", None) or "0")) > Decimal("0")
                and not guard.triggered
                and not guard.reverse_flatten
                and guard.reverse_candidate is None
                and not guard.lifecycle_closed
                and not guard.protection_fault_code
                and guard.regt_trim_target_qty != 0
            ):
                reconcile_req = guard._build_extreme_volume_reconcile_input(
                    Decimal(str(trade.price)),
                    session,
                    unprotected_shares_count=unprot_cnt,
                )
                if reconcile_req is not None:
                    guard.maybe_trigger_extreme_volume_reconcile_reverse(
                        reconcile_req,
                        now_utc=now_et_dt,
                        drawdown_breaker=guard.lane.breaker,
                        rate_budget=guard.lane.rate_budget,
                        now_s=now_et_dt.timestamp(),
                    )
            if (
                session == "RTH"
                and not entry_hold["held"]
                and not clock_state["entries_blocked"]
                and not guard.triggered
                and not guard.reverse_flatten
                and not guard.lifecycle_closed
                and not guard.protection_fault_code
                and guard.regt_trim_target_qty is None
                and guard.lane.margin_snapshot is not None
                and guard.lock_tier >= 1
                and coverage_summary.get("unprotected_shares_count", 0) == 0
                and _minute_of_day_et(now_et_dt) < conviction.DEFAULT_EOD_REGT_TRIM_MINUTE_ET
                and time.monotonic() - guard.last_pyramid_mono >= STOP_REPLACE_MIN_INTERVAL_SECS
                and time.monotonic() - guard.last_stop_replace_mono
                >= STOP_REPLACE_MIN_INTERVAL_SECS
            ):
                minute_et = _minute_of_day_et(now_et_dt)
                pre_reason, _ = _pyramid_in_memory_preflight_reason(
                    guard.lane,
                    guard,
                    session=session,
                    minute_et=minute_et,
                    now_s=now_et_dt.timestamp(),
                    unprotected_shares_count=int(
                        coverage_summary.get("unprotected_shares_count", 0)
                    ),
                    entry_hold_held=bool(entry_hold["held"]),
                    check_spread=False,
                )
                if pre_reason is not None:
                    if pre_reason != "PYRAMID_COOLDOWN_ACTIVE":
                        guard.last_pyramid_mono = time.monotonic()
                else:
                    pyr_price = Decimal(str(trade.price))
                    pyr_spread = guard.spread_bps
                    get_quote = getattr(data, "get_stock_latest_quote", None)
                    if callable(get_quote):
                        try:
                            q_resp = get_quote(
                                StockLatestQuoteRequest(symbol_or_symbols=sym, feed=feed)
                            )
                            q_obj = q_resp.get(sym) if isinstance(q_resp, Mapping) else None
                            if q_obj is not None:
                                q_bid = Decimal(str(q_obj.bid_price))
                                q_ask = Decimal(str(q_obj.ask_price))
                                if Decimal("0") < q_bid <= q_ask:
                                    pyr_price = q_ask if guard.side == "LONG" else q_bid
                                    pyr_spread = (
                                        (q_ask - q_bid) * Decimal("20000") / (q_bid + q_ask)
                                    )
                        except Exception:  # noqa: BLE001
                            LOG.debug("Pyramid quote lookup fallback for %s", sym)
                    execute_house_money_pyramid_tranche(
                        guard.lane,
                        guard,
                        session=session,
                        now_utc=now_et_dt,
                        quote_price=pyr_price,
                        spread_bps=pyr_spread,
                        asset_cache=asset_policy_cache,
                        evidence_dir=evidence_dir,
                        manifest_dir=manifest_dir,
                        unprotected_shares_count=int(
                            coverage_summary.get("unprotected_shares_count", 0)
                        ),
                        entry_hold_held=bool(entry_hold["held"]),
                        entry_authority=guard.entry_authority,
                        macro_regime=guard.macro_regime,
                        conviction_score=guard.conviction_score,
                        realized_vol_annual=guard.realized_vol_annual,
                    )
            report("SUPERVISING")
            return
        # Entries only: LIVE keeps strict 0..5s wall-clock freshness; PAPER accepts fresh WS ticks.
        now_entry_check = datetime.now(UTC) + timedelta(microseconds=clock_offset_ns // 1000)
        if not is_entry_print_fresh(
            trade.timestamp,
            now_utc=now_entry_check,
            is_live=is_live,
            mtf_sync_buffer=mtf_sync_buffer,
            symbol=sym,
        ):
            if sym in candidates or sym in ibkr_candidates:
                _record_tick_skip("STALE_ENTRY_PRINT")
            return
        last_feed_trade[feed] = max(trade.timestamp, last_feed_trade.get(feed, trade.timestamp))
        if entry_hold["held"] or clock_state["entries_blocked"]:
            if sym in candidates or sym in ibkr_candidates:
                _record_tick_skip("ENTRY_HOLD_OR_CLOCK_BLOCKED")
            return
        halted_sym, halt_reason = mtf_sync_buffer.is_symbol_halted_or_cooling(sym)
        if halted_sym:
            if sym in candidates or sym in ibkr_candidates:
                _record_tick_skip(halt_reason or "TRADING_STATUS_HALTED")
            return
        if sym in pending_reverses:
            dispatched, _rev_reason = admit_pending_reverse_on_tick(
                farm=farm,
                manifest_dir=evidence_dir,
                data=data,
                trade=trade,
                feed=feed,
                session=session,
                guards=guards,
                pending_reverses=pending_reverses,
                reentry_cooldowns=reentry_cooldowns,
                unprotected_shares_count=int(coverage_summary.get("unprotected_shares_count", 0)),
            )
            if dispatched:
                report("ORDER_ACKNOWLEDGED")
            return
        if not is_live and sym in ibkr_candidates:
            if sym in attempts:
                _record_tick_skip("ALREADY_ATTEMPTED_GENERATION")
                return
            ibkr_plan, ibkr_row, ibkr_side, ibkr_origin = ibkr_candidates[sym]
            now = datetime.now(UTC)
            ibkr_bar_ok, ibkr_bar_close = resolve_entry_bar_freshness(
                ibkr_row,
                now_utc=now,
                is_live=False,
                mtf_sync_buffer=mtf_sync_buffer,
                symbol=sym,
            )
            if not ibkr_bar_ok or not ibkr_bar_close:
                _record_tick_skip("BAR_CLOSE_STALE_OR_MISSING")
                return
            if session != ibkr_row["session"] or not is_entry_print_fresh(
                trade.timestamp,
                now_utc=now,
                is_live=False,
                mtf_sync_buffer=mtf_sync_buffer,
                symbol=sym,
            ):
                _record_tick_skip("SESSION_MISMATCH_OR_TRADE_STALE")
                return
            if sym in farm.symbol_lock.snapshot():
                _record_tick_skip("SYMBOL_LOCKED")
                return
            if (
                find_opposing_inverse_pair_conflict(
                    sym, ibkr_side, _collect_open_symbol_sides(farm, guards=guards)
                )
                is not None
            ):
                _record_tick_skip("OPPOSING_INVERSE_PAIR_CONFLICT")
                return
            ext_active_ibkr, ext_owner_ibkr = _has_live_external_farm_owner(farm, now)
            if ext_active_ibkr:
                owner_acct = str((ext_owner_ibkr or {}).get("account") or "")
                if owner_acct in farm.lanes:
                    farm.lanes[owner_acct].counters["external_farm_active_blocks"] = (
                        farm.lanes[owner_acct].counters.get("external_farm_active_blocks", 0) + 1
                    )
                _record_tick_skip(
                    EXTERNAL_FARM_WRITER_LOCK_HELD
                    if (ext_owner_ibkr or {}).get("reason") == EXTERNAL_FARM_WRITER_LOCK_HELD
                    else "EXTERNAL_FARM_ACTIVE"
                )
                return
            quote = data.get_stock_latest_quote(
                StockLatestQuoteRequest(symbol_or_symbols=sym, feed=feed)
            )[sym]
            bid, ask = Decimal(str(quote.bid_price)), Decimal(str(quote.ask_price))
            if (
                not 0 < bid <= ask
                or not 0 <= (datetime.now(UTC) - quote.timestamp).total_seconds() <= 5
                or not quote_microstructure_allows_entry(bid, ask, session)
            ):
                _record_tick_skip("QUOTE_MICROSTRUCTURE_OR_STALE")
                return
            attempts.add(sym)
            ibkr_cid = (
                "noesis-ibkr-"
                + hashlib.sha256(f"{sym}:{ibkr_bar_close}:{ibkr_side}".encode()).hexdigest()[:24]
            )
            ibkr_res = farm.ibkr.submit_guarded_entry(
                symbol=sym,
                side=ibkr_side,
                ref_price=ask if ibkr_side == "LONG" else bid,
                natr_pct=Decimal(str(ibkr_row.get("natr_pct") or ibkr_plan.natr_pct)),
                session=session,
                origin=ibkr_origin,
                entry_plan=ibkr_plan,
                client_order_id=ibkr_cid,
                now_utc=now,
            )
            if ibkr_res.get("admitted") is True:
                report("ORDER_ACKNOWLEDGED")
            else:
                _record_tick_skip(str(ibkr_res.get("reason") or "IBKR_SUBMIT_REFUSED"))
            return
        if sym not in candidates:
            return
        if sym in attempts:
            _record_tick_skip("ALREADY_ATTEMPTED_GENERATION")
            return
        lane, row, side, origin = candidates[sym]
        now = datetime.now(UTC)
        row_bar_ok, effective_bar_close = resolve_entry_bar_freshness(
            row,
            now_utc=now,
            is_live=is_live,
            mtf_sync_buffer=mtf_sync_buffer,
            symbol=sym,
        )
        if not row_bar_ok or not effective_bar_close:
            _record_tick_skip("BAR_CLOSE_STALE_OR_MISSING")
            return
        if session != row["session"] or not is_entry_print_fresh(
            trade.timestamp,
            now_utc=now,
            is_live=is_live,
            mtf_sync_buffer=mtf_sync_buffer,
            symbol=sym,
        ):
            _record_tick_skip("SESSION_MISMATCH_OR_TRADE_STALE")
            return
        if sym in farm.symbol_lock.snapshot():
            _record_tick_skip("SYMBOL_LOCKED")
            return
        if (
            find_opposing_inverse_pair_conflict(
                sym, side, _collect_open_symbol_sides(farm, guards=guards)
            )
            is not None
        ):
            _record_tick_skip("OPPOSING_INVERSE_PAIR_CONFLICT")
            return
        sym_cooldown = reentry_cooldowns.get(sym)
        reentry_ok, reentry_reason = is_rapid_reentry_ready_for_lane(
            lane, sym_cooldown, side=side, now_utc=now
        )
        if reentry_reason == "REENTRY_COOLDOWN_ACTIVE":
            lane.counters["reentry_cooldown_blocks"] = (
                lane.counters.get("reentry_cooldown_blocks", 0) + 1
            )
            _record_tick_skip("REENTRY_COOLDOWN_ACTIVE")
            return
        if not reentry_ok:
            fallback = select_situation_lane(
                {
                    k: v
                    for k, v in farm.lanes.items()
                    if _lane_exit_reserve_intact(v, now.timestamp())
                },
                origin=origin,
                natr_pct=row.get("natr_pct"),
                rvol_normalized=_row_rvol(row),
                archetype=paper_candidates[sym].archetype if not is_live else "",
                conviction_stage=paper_candidates[sym].conviction_stage if not is_live else None,
                session=session,
                side=side,
                ibkr_ready=False,
            )
            if fallback is None:
                _record_tick_skip("REENTRY_LANE_UNAVAILABLE")
                return
            reentry_ok, reentry_reason = is_rapid_reentry_ready_for_lane(
                fallback, sym_cooldown, side=side, now_utc=now
            )
            if not reentry_ok:
                _record_tick_skip("REENTRY_LANE_UNAVAILABLE")
                return
            lane = fallback
        is_rapid_reentry = reentry_reason == "RAPID_REENTRY_READY"
        ext_active, ext_owner = _has_live_external_farm_owner(farm, now)
        if ext_active:
            owner_acct = str((ext_owner or {}).get("account") or "")
            if owner_acct in farm.lanes:
                farm.lanes[owner_acct].counters["external_farm_active_blocks"] = (
                    farm.lanes[owner_acct].counters.get("external_farm_active_blocks", 0) + 1
                )
            _record_tick_skip(
                EXTERNAL_FARM_WRITER_LOCK_HELD
                if (ext_owner or {}).get("reason") == EXTERNAL_FARM_WRITER_LOCK_HELD
                else "EXTERNAL_FARM_ACTIVE"
            )
            return  # A distinct live external farm owns execution; do not poison attempts.
        # Recheck all three account inventories immediately before admission.
        positions = refresh_accounts(farm, now, session, publish=False) or {}
        if (
            not is_live and not set(farm.required_accounts).issubset(positions)
        ) or sym in farm.symbol_lock.snapshot():
            _record_tick_skip("POSITIONS_INCOMPLETE_OR_LOCKED")
            return
        if (
            find_opposing_inverse_pair_conflict(
                sym,
                side,
                _collect_open_symbol_sides(farm, positions=positions, guards=guards),
            )
            is not None
        ):
            LOG.warning(
                "OpposingInversePairGuard blocked %s %s entry while opposing inverse leg is open",
                sym,
                side,
            )
            _record_tick_skip("OPPOSING_INVERSE_PAIR_POST_REFRESH")
            return
        if not lane.daily_breaker_allows_entry():
            fallback = select_situation_lane(
                farm.lanes,
                origin=origin,
                natr_pct=row.get("natr_pct"),
                rvol_normalized=_row_rvol(row),
                archetype=paper_candidates[sym].archetype if not is_live else "",
                conviction_stage=paper_candidates[sym].conviction_stage if not is_live else None,
                session=session,
                side=side,
                ibkr_ready=False,
            )
            if fallback is None:
                _record_tick_skip("BREAKER_TRIPPED_NO_FALLBACK")
                return
            lane = fallback
        broker = lane.trading_client
        if session == "RTH":
            cached_open = clock_state.get("is_open")
            cached_mono = float(clock_state.get("checked_mono") or 0.0)
            clock_cache_fresh = (
                not is_live
                and isinstance(cached_open, bool)
                and cached_mono > 0.0
                and (time.monotonic() - cached_mono) < CLOCK_SKEW_CHECK_SECS
            )
            rth_open = cached_open if clock_cache_fresh else bool(broker.get_clock().is_open)
            if not rth_open:
                _record_tick_skip("RTH_CLOCK_CLOSED")
                return
        asset_ok, asset, overnight, asset_skip_reason = resolve_cached_asset_entry_eligibility(
            broker,
            sym,
            side=side,
            session=session,
            cache=asset_meta_cache,
            account=lane.account,
            ttl_secs=0.0 if is_live else ASSET_CACHE_TTL_SECS,
        )
        if not asset_ok:
            _record_tick_skip(asset_skip_reason or "ASSET_UNTRADABLE_OR_NOT_OVERNIGHT")
            return
        quote = data.get_stock_latest_quote(
            StockLatestQuoteRequest(symbol_or_symbols=sym, feed=feed)
        )[sym]
        bid, ask = Decimal(str(quote.bid_price)), Decimal(str(quote.ask_price))
        if (
            not 0 < bid <= ask
            or not 0 <= (datetime.now(UTC) - quote.timestamp).total_seconds() <= 5
            or not quote_microstructure_allows_entry(bid, ask, session)
        ):
            _record_tick_skip("QUOTE_MICROSTRUCTURE_OR_STALE")
            return
        cid = (
            "noesis-"
            + hashlib.sha256(f"{sym}:{effective_bar_close}:{side}".encode()).hexdigest()[:32]
        )
        effective_origin = origin
        prior_same_closed = False
        latest_closed_dt: datetime | None = None
        latest_closed_cause: str | None = None
        prior_opp_closed = False
        same_session_prior_fires = 0
        et_day_start_utc = (
            datetime.now(ZoneInfo("America/New_York"))
            .replace(hour=0, minute=0, second=0, microsecond=0)
            .astimezone(UTC)
        )
        for other in farm.lanes.values():
            with open_bounded_duckdb(other.duckdb_path) as db:
                if ("paper_entry_decisions",) not in db.execute("SHOW TABLES").fetchall():
                    continue
                _ensure_entry_decisions_table(db)  # an older ledger gains close_cause
                if db.execute(
                    "SELECT 1 FROM paper_entry_decisions WHERE client_order_id=? OR "
                    "(symbol=? AND closed_at IS NULL)",
                    [cid, sym],
                ).fetchone():
                    return
                fire_row = db.execute(
                    "SELECT COUNT(*) FROM paper_entry_decisions "
                    "WHERE symbol=? AND decided_at>=? "
                    "AND (close_cause IS NULL OR NOT starts_with(close_cause, ?))",
                    [sym, et_day_start_utc, _ENTRY_REJECT_CAUSE_PREFIX],
                ).fetchone()
                if fire_row is not None:
                    same_session_prior_fires += int(fire_row[0] or 0)
                # An entry the broker refused never was a position: it makes the next
                # candidate neither a re-entry nor a reverse.
                now_cd = datetime.now(UTC)
                cd_qty = MICRO_LIVE_MAX_QTY if is_live and is_live_micro_1share_enabled() else None
                loser_secs = _lane_reentry_cooldown_secs(lane, exit_in_profit=False)
                winner_secs = _lane_reentry_cooldown_secs(
                    lane, exit_in_profit=True, qty=cd_qty, fast_sell_exit=False
                )
                fast_sell_secs = _lane_reentry_cooldown_secs(
                    lane, exit_in_profit=True, qty=cd_qty, fast_sell_exit=True
                )
                loser_cutoff = now_cd - timedelta(seconds=loser_secs)
                recent_closed_rows = db.execute(
                    "SELECT closed_at, decision_price, active_stop, close_cause, entry_qty "
                    "FROM paper_entry_decisions WHERE symbol=? AND side=? "
                    "AND closed_at>? "
                    "AND (close_cause IS NULL OR NOT starts_with(close_cause, ?))",
                    [sym, side, loser_cutoff, _ENTRY_REJECT_CAUSE_PREFIX],
                ).fetchall()
                for c_ts, c_dec_px, c_act_stop, c_cause, c_qty in recent_closed_rows:
                    if isinstance(c_ts, datetime):
                        c_dt = c_ts if c_ts.tzinfo is not None else c_ts.replace(tzinfo=UTC)
                    else:
                        c_dt = now_cd
                    row_in_profit = False
                    if c_cause != "ADVERSE_BELOW_ENTRY_CUT" and (
                        c_dec_px is not None and c_act_stop is not None
                    ):
                        try:
                            dec_d, stop_d = Decimal(str(c_dec_px)), Decimal(str(c_act_stop))
                            row_in_profit = stop_d > dec_d if side == "LONG" else stop_d < dec_d
                        except InvalidOperation:
                            row_in_profit = False
                    live_qty_ok = (
                        not is_live
                        or is_live_dynamic_confidence_sizing_enabled()
                        or (is_live_micro_1share_enabled() and _is_single_share_qty(c_qty))
                    )
                    row_cd_secs = (
                        fast_sell_secs
                        if (row_in_profit and live_qty_ok and c_cause == "FAST_SELL_GAIN_PROTECT")
                        else (winner_secs if (row_in_profit and live_qty_ok) else loser_secs)
                    )
                    if (now_cd - c_dt).total_seconds() < row_cd_secs:
                        lane.counters["reentry_cooldown_blocks"] = (
                            lane.counters.get("reentry_cooldown_blocks", 0) + 1
                        )
                        attempts.discard(sym)
                        return
                latest_row = db.execute(
                    "SELECT closed_at, close_cause FROM paper_entry_decisions "
                    "WHERE symbol=? AND side=? AND closed_at IS NOT NULL "
                    "AND (close_cause IS NULL OR NOT starts_with(close_cause, ?)) "
                    "ORDER BY closed_at DESC LIMIT 1",
                    [sym, side, _ENTRY_REJECT_CAUSE_PREFIX],
                ).fetchone()
                if latest_row is not None:
                    prior_same_closed = True
                    l_ts, l_cause = latest_row
                    l_dt = (
                        (l_ts if l_ts.tzinfo is not None else l_ts.replace(tzinfo=UTC))
                        if isinstance(l_ts, datetime)
                        else datetime.min.replace(tzinfo=UTC)
                    )
                    if latest_closed_dt is None or l_dt >= latest_closed_dt:
                        latest_closed_dt = l_dt
                        latest_closed_cause = l_cause
                if db.execute(
                    "SELECT 1 FROM paper_entry_decisions WHERE symbol=? AND side<>? "
                    "AND closed_at IS NOT NULL "
                    "AND (close_cause IS NULL OR NOT starts_with(close_cause, ?)) LIMIT 1",
                    [sym, side, _ENTRY_REJECT_CAUSE_PREFIX],
                ).fetchone():
                    prior_opp_closed = True
        prior_fast_sell_closed = latest_closed_cause == "FAST_SELL_GAIN_PROTECT"
        if prior_opp_closed and "REVERSE" not in effective_origin:
            effective_origin = f"{effective_origin}_AUTO_REVERSE"
        elif (is_rapid_reentry or prior_same_closed) and "REENTRY" not in effective_origin:
            effective_origin = f"{effective_origin}_REENTRY"
        if not is_live and should_veto_h130_same_session_fire(
            same_session_prior_fires,
            origin=effective_origin,
            is_climax_reverse=prior_opp_closed,
        ):
            _record_tick_skip("H130_SAME_SESSION_FIRE_CAP")
            return
        now_pre = datetime.now(UTC)
        pre_bar_ok, _ = resolve_entry_bar_freshness(
            row,
            now_utc=now_pre,
            is_live=is_live,
            mtf_sync_buffer=mtf_sync_buffer,
            symbol=sym,
        )
        if (
            current_session() != session
            or not _calibration_allows_entry()
            or not pre_bar_ok
            or (now_pre - quote.timestamp).total_seconds() > 5
        ):
            return
        # Live: a first-time scanner candidate is an autonomous (tier-3) entry gated by Key A
        # merit + Key B opt-in. When TIER0_LIVE_MICRO_1SHARE_ENABLED=true, scanner entries,
        # reverses, and 60s re-entries route via Tier-2 OPERATOR_CONFIRMED_ENTRY capped at qty=1.
        decisive = row.get("_decisive_decision") or evaluate_mtf_decisive_entry(
            dict(row.get("_source_row") or row)
            | dict(row)
            | {"environment": "LIVE" if is_live else "PAPER"},
            mtf_sync=row.get("_mtf_sync_doc"),
            side=side,
            manifest_dir=evidence_dir,
            lane_account=lane.account,
        )
        if not decisive["admitted"]:
            disarmed_false_alarms_total += 1
            return
        fb_env: Literal["PAPER", "LIVE"] = "LIVE" if is_live else "PAPER"
        fb_gate = evaluate_symbol_feedback_gate(
            evidence_dir, sym, lane_account=lane.account, environment=fb_env
        )
        if fb_gate.get("allowed") is not True:
            disarmed_false_alarms_total += 1
            entry_holds[sym] = "COMPOUNDING_BLEED_QUARANTINE"
            return

        lineage_candidate = prior_opp_closed or prior_same_closed
        dyn_live_active = is_live and is_live_dynamic_confidence_sizing_enabled()
        micro_live_active = is_live and not dyn_live_active and is_live_micro_1share_enabled()
        submit_conf_risk_pct: Decimal | None = None
        submit_conf_notional_pct: Decimal | None = None
        submit_quality_tier = str(decisive.get("symbol_quality_tier") or "") or None
        if dyn_live_active:
            if int(coverage_summary.get("unprotected_shares_count", 0)) != 0:
                return
            open_live_notional = _open_live_notional_usd(guards)
            dyn_res = resolve_dynamic_confidence_sizing(
                decisive,
                environment="LIVE",
                lane_profile=lane.profile,
                equity=lane.start_equity,
                current_open_notional_usd=open_live_notional,
                manifest_dir=evidence_dir,
                symbol=sym,
                lane_account=lane.account,
            )
            if not dyn_res["admitted"]:
                disarmed_false_alarms_total += 1
                return
            submit_origin = _format_confidence_scaled_live_origin(effective_origin)
            submit_intent: engine.VenueOrderIntent | None = "OPERATOR_CONFIRMED_ENTRY"
            submit_max_qty: int | None = MICRO_LIVE_MAX_QTY if dyn_res["force_qty_one"] else None
            submit_conf_risk_pct = dyn_res["risk_per_trade_pct"]
            submit_conf_notional_pct = dyn_res["max_notional_pct"]
        elif micro_live_active:
            submit_origin = _format_micro_live_origin(effective_origin)
            submit_intent = "OPERATOR_CONFIRMED_ENTRY"
            submit_max_qty = MICRO_LIVE_MAX_QTY
        else:
            submit_origin = effective_origin
            submit_intent = None if lineage_candidate else "AUTONOMOUS_ENTRY"
            submit_max_qty = None
        held_submit, resolved_authority, resolved_merit = _live_entry_hold(
            lane,
            sym,
            submit_intent,
            side=side,
            origin=submit_origin,
            now_utc=now,
        )
        if held_submit:
            return
        ladder_max_qty: int | None = None
        ladder_risk_fraction: Decimal | None = None
        if is_live and resolved_authority == "AUTONOMOUS":
            step_cap = entry_capital_steps.get(sym)
            if step_cap is None:
                entry_holds[sym] = "HOLD_LIVE_CAPITAL_STEP_INVALID"
                return
            ladder_max_qty = step_cap["max_qty"]
            ladder_risk_fraction = step_cap["risk_qty_fraction"]
        adv_watch_entry = bool(row.get("_adverse_selection_watch") or sym in adverse_watch_symbols)
        if adv_watch_entry and not has_causal_structural_trigger(row.get("_source_row") or row):
            return
        headroom_rpm = unused_entry_modify_rpm_headroom(lane)
        row_pps = _row_potential_priority_score(row)
        allow_repeg = True
        if not is_live:
            rpm_admit, allow_repeg, rpm_hold = evaluate_paper_rpm_admission(
                headroom_rpm,
                max_rpm=int(lane.rate_budget.max_rpm),
                potential_priority_score=row_pps,
                is_climax_reverse=prior_opp_closed,
            )
            if not rpm_admit:
                _record_tick_skip(rpm_hold or "RPM_RATCHET_BUFFER_PRESERVED")
                return
        quote_spread_bps = (ask - bid) * Decimal("20000") / (bid + ask)
        row_auto_buy_mode = str(row.get("auto_buy_mode") or "").strip().upper()
        is_priority_fast_fill = (
            not is_live
            and not adv_watch_entry
            and quote_spread_bps <= Decimal("18")
            and (
                (row_pps is not None and row_pps >= 75.0)
                or row_auto_buy_mode
                in {
                    "PAPER_MODE3_MTF_EXTREME_EARLY",
                    "PAPER_MODE4_CONSEC_CONCESSION_VOL_BUYIN",
                }
            )
        )
        use_passive_first = adv_watch_entry or (
            allow_repeg and headroom_rpm >= effective_passive_entry_repeg_min_headroom_rpm(lane)
        )
        passive_limit_d: Decimal | None = None
        hard_limit_d: Decimal | None = None
        if is_priority_fast_fill:
            ref_fast = ask if side == "LONG" else bid
            fast_collar = (
                PAPER_PRIORITY_FAST_FILL_COLLAR_PCT
                if session == "RTH"
                else engine.get_session_protection_profile(session).limit_collar_pct
            )
            passive_limit_d = engine.compute_collared_entry_limit_price(ref_fast, side, fast_collar)
            hard_limit_d = passive_limit_d
        elif use_passive_first:
            max_collar = (
                ADVERSE_WATCH_ENTRY_COLLAR_MAX_PCT
                if adv_watch_entry
                else PASSIVE_ENTRY_COLLAR_MAX_PCT
            )
            passive_limit_d, hard_limit_d, _ = compute_passive_first_entry_limit(
                bid,
                ask,
                side=side,
                session=session,
                max_collar_pct=max_collar,
            )
        entry_plan = None
        if (
            row.get("early_second_signal") is None
            and mtf_sync_buffer.snapshot_summary().get("symbols_count", 0) > 0
        ):
            try:
                live_mtf_map = evaluate_live_mtf_early_second_signals(
                    mtf_sync_buffer,
                    symbols=[sym],
                    as_of_ns=int(now.timestamp() * 1_000_000_000),
                    enforce_prewall=False,
                    macro_regime=(
                        1
                        if row.get("_macro_regime") == 1
                        else (-1 if row.get("_macro_regime") == -1 else 0)
                    ),
                    equity_usd=lane.start_equity,
                    ref_price_by_symbol={sym: ask if side == "LONG" else bid},
                    now_s=now.timestamp(),
                    sec_advisory_only=not is_live,
                )
            except Exception:  # noqa: BLE001
                LOG.debug("MTF live early-second evaluation skipped in handle for %s", sym)
                live_mtf_map = {}
            if sym in live_mtf_map:
                m_bundle = live_mtf_map[sym]
                m_sig = m_bundle["signal"]
                m_opp = m_bundle["opportunity"]
                m_dec = m_bundle["decision"]
                if m_sig.symbol == sym and m_sig.side == side:
                    row_upd: dict[str, Any] = dict(row)
                    row_upd["early_second_signal"] = m_sig
                    if m_opp.symbol == sym and m_opp.side == side:
                        row_upd["opportunity"] = m_opp
                    m_conv_sig = m_bundle["conviction_signal"]
                    paper_conviction = (
                        m_conv_sig
                        if not is_live and is_prewall_paper_only_signal(m_conv_sig)
                        else None
                    )
                    is_obs_postwall_paper = (
                        not is_live
                        and paper_conviction is None
                        and getattr(m_conv_sig, "paper_only", False) is True
                        and getattr(m_conv_sig, "live_execution_enabled", True) is False
                    )
                    if (
                        isinstance(m_dec, conviction.MaxAutoLeverageDecision)
                        and (is_live or paper_conviction is not None)
                        and m_dec.symbol == sym
                        and m_dec.side == side
                    ):
                        row_upd["auto_leverage_decision"] = m_dec
                    row_upd["early_second_stage"] = m_bundle["early_second_stage"]
                    row_upd["mtf_sync_score"] = float(m_bundle["mtf_sync_score"])
                    row_upd["lossless_trailing_profile"] = m_bundle["lossless_trailing_profile"]
                    if paper_conviction is not None and row_upd.get("conviction_signal") is None:
                        row_upd["conviction_signal"] = paper_conviction
                    elif is_obs_postwall_paper:
                        row_upd.setdefault("observational_postwall_conviction_signal", m_conv_sig)
                        row_upd["observational_postwall_paper"] = True
                        row_upd["excluded_from_fit"] = True
                    raw_src_row = row_upd.get("_source_row")
                    if isinstance(raw_src_row, Mapping):
                        src_upd: dict[str, Any] = dict(raw_src_row)
                        src_upd.setdefault("early_second_signal", m_sig)
                        if (
                            src_upd["early_second_signal"] is m_sig
                            and m_opp.symbol == sym
                            and m_opp.side == side
                        ):
                            src_upd.setdefault("opportunity", m_opp)
                        if (
                            paper_conviction is not None
                            and src_upd.get("conviction_signal") is None
                        ):
                            src_upd["conviction_signal"] = paper_conviction
                        elif is_obs_postwall_paper:
                            src_upd.setdefault(
                                "observational_postwall_conviction_signal", m_conv_sig
                            )
                            src_upd["observational_postwall_paper"] = True
                            src_upd["excluded_from_fit"] = True
                        row_upd["_source_row"] = src_upd
                    row = row_upd
        if not is_live:
            src_bar_ok, _ = resolve_entry_bar_freshness(
                row["_source_row"],
                now_utc=datetime.now(UTC),
                is_live=False,
                mtf_sync_buffer=mtf_sync_buffer,
                symbol=sym,
            )
            if not src_bar_ok:
                _record_tick_skip("SOURCE_BAR_STALE_OR_MISSING")
                return
            ibkr_ready = _resolve_ibkr_routing_ready(
                farm.ibkr, is_live=False, session=session, now_utc=now
            )
            entry_plan = farm.route_situations(
                row["_source_row"],
                {
                    sym: row
                    | {
                        "last_price": ask if side == "LONG" else bid,
                        "spread_bps": quote_spread_bps,
                    }
                },
                macro_regime=row["_macro_regime"],
                session=session,
                ibkr_ready=ibkr_ready,
                now_s=now.timestamp(),
                adverse_watch_symbols=adverse_watch_symbols,
                market_indicator_mtf_sync=row.get("_mtf_sync_doc"),
                entry_collar_override=(
                    ADVERSE_WATCH_ENTRY_COLLAR_MAX_PCT if adv_watch_entry else None
                ),
            )
            if isinstance(entry_plan, RouteHold):
                entry_holds[sym] = entry_plan.reason
                return
            if entry_plan is None or (entry_plan.account, entry_plan.symbol, entry_plan.side) != (
                lane.account,
                sym,
                side,
            ):
                return
            if fb_gate.get("policy_present") and fb_gate.get("observational_only") is not True:
                if not fb_gate.get("auto_leverage_allowed", True) and (
                    entry_plan.auto_leverage is not None
                    or entry_plan.opportunity_leverage is not None
                ):
                    entry_plan = entry_plan.model_copy(
                        update={"auto_leverage": None, "opportunity_leverage": None}
                    )
                fb_mult = Decimal(str(fb_gate.get("notional_multiplier", "1")))
                if (
                    fb_mult < Decimal("1")
                    and entry_plan.confidence_notional_pct is None
                    and submit_conf_notional_pct is None
                ):
                    submit_conf_notional_pct = _feedback_notional(
                        lane.profile["max_notional_pct"], fb_mult
                    )
                    if submit_conf_notional_pct <= 0:
                        entry_holds[sym] = "FEEDBACK_NOTIONAL_ZERO"
                        return
        # Mark symbol attempted strictly after all pre-submit gates and immediately before submit.
        attempts.add(sym)
        try:
            res = lane.submit_guarded_entry(
                symbol=sym,
                side=side,
                ref_price=ask if side == "LONG" else bid,
                arrival_price=(bid + ask) / 2,
                decision_price=Decimal(str(trade.price)),
                natr_pct=Decimal(str(row["natr_pct"])),
                session=session,
                origin=submit_origin,
                client_order_id=cid,
                overnight_tradable=overnight,
                annual_borrow_rate=(
                    Decimal(str(row["annual_borrow_rate"]))
                    if row.get("annual_borrow_rate") is not None
                    else None
                ),
                prior_close=(
                    Decimal(str(row["prior_close"]))
                    if row.get("prior_close") is not None and float(row["prior_close"]) > 0
                    else None
                ),
                entry_authority=resolved_authority,
                leg_merit=resolved_merit,
                max_qty=(
                    min(submit_max_qty, ladder_max_qty)
                    if submit_max_qty is not None and ladder_max_qty is not None
                    else (submit_max_qty if submit_max_qty is not None else ladder_max_qty)
                ),
                risk_qty_fraction=ladder_risk_fraction,
                entry_plan=entry_plan,
                entry_limit_override=passive_limit_d,
                asset_margin_policy=conviction.extract_asset_margin_policy(
                    asset, side=side, symbol=sym
                ),
                confidence_risk_pct=submit_conf_risk_pct,
                confidence_notional_pct=submit_conf_notional_pct,
                symbol_quality_tier=submit_quality_tier,
                now_s=now.timestamp(),
            )
        except APIError as exc:
            reject_code = _entry_refusal_http(exc)
            if reject_code is None:
                raise
            # The lane already closed this decision and released the symbol.
            entry_rejections[str(reject_code)] = entry_rejections.get(str(reject_code), 0) + 1
            return
        if res:
            if entry_plan is not None and entry_plan.confidence_notional_pct is not None:
                lane.counters["confidence_scaled_entries"] = (
                    lane.counters.get("confidence_scaled_entries", 0) + 1
                )
            if is_rapid_reentry or prior_same_closed:
                lane.counters["rapid_reentries_admitted"] = (
                    lane.counters.get("rapid_reentries_admitted", 0) + 1
                )
                if prior_fast_sell_closed or (
                    sym_cooldown is not None
                    and bool(getattr(sym_cooldown, "fast_sell_exit", False))
                ):
                    lane.counters["fast_sell_reentries"] = (
                        lane.counters.get("fast_sell_reentries", 0) + 1
                    )
                reentry_cooldowns.pop(sym, None)
            parent = broker.get_order_by_id(
                res["broker_order_id"], GetOrderByIdRequest(nested=True)
            )
            if passive_limit_d is not None and hard_limit_d is not None:
                p_status = _enum_text(getattr(parent, "status", ""))
                submitted_lim = Decimal(str(res["limit_price"]))
                if p_status == "filled":
                    if (
                        submitted_lim < hard_limit_d
                        if side == "LONG"
                        else submitted_lim > hard_limit_d
                    ):
                        lane.counters["passive_entry_fills"] = (
                            lane.counters.get("passive_entry_fills", 0) + 1
                        )
                elif p_status not in TERMINAL and (
                    is_priority_fast_fill
                    or (
                        submitted_lim < hard_limit_d
                        if side == "LONG"
                        else submitted_lim > hard_limit_d
                    )
                ):
                    now_submit_mono = time.monotonic()
                    pending_entry_repegs[sym] = PendingEntryRepeg(
                        lane=lane,
                        symbol=sym,
                        side=side,
                        client_order_id=cid,
                        broker_order_id=str(res["broker_order_id"]),
                        session=session,
                        initial_limit_price=submitted_lim,
                        current_limit_price=submitted_lim,
                        hard_limit_price=hard_limit_d,
                        qty=int(res["qty"]),
                        max_repegs=1 if is_priority_fast_fill else PASSIVE_ENTRY_REPEG_MAX_ATTEMPTS,
                        cadence_secs=(
                            PAPER_PRIORITY_FAST_FILL_REPEG_SECS
                            if is_priority_fast_fill
                            else float(
                                resolve_effective_rpm_governor(lane)["entry_repeg_interval_secs"]
                            )
                        ),
                        last_repeg_mono=now_submit_mono,
                        entry_origin=submit_origin,
                        symbol_quality_tier=submit_quality_tier,
                        submitted_mono=now_submit_mono,
                        ttl_secs=PAPER_PRIORITY_FAST_FILL_TTL_SECS
                        if is_priority_fast_fill
                        else None,
                        is_priority_fast_fill=is_priority_fast_fill,
                    )
            stop = Decimal(str(res["stop_price"]))
            cal_trails = _get_calibration_trails()
            entry_cal_trail = _parse_calibrated_min_trailing_pct(
                row.get("min_trailing_pct")
            ) or _parse_calibrated_min_trailing_pct(cal_trails.get(sym))
            raw_entry_sp = row.get("spread_bps")
            entry_spread_bps = (
                Decimal(str(raw_entry_sp))
                if raw_entry_sp not in (None, "")
                and not isinstance(raw_entry_sp, bool)
                and Decimal(str(raw_entry_sp)).is_finite()
                and Decimal(str(raw_entry_sp)) >= Decimal("0")
                else (Decimal("5") if session == "RTH" else Decimal("8"))
            )
            entry_arch = (
                str(
                    row.get("potential_category")
                    or row.get("setup_archetype")
                    or (
                        "PREMARKET_EARLY_IGNITION"
                        if session == "PRE_MARKET"
                        else "EARLY_EP_MOMENTUM_BURST"
                    )
                )
                .strip()
                .upper()
            )
            raw_auto_dec = row.get("auto_leverage_decision")
            resolved_auto_dec: conviction.MaxAutoLeverageDecision | None = (
                entry_plan.opportunity_leverage
                if (
                    entry_plan is not None
                    and entry_plan.opportunity_leverage is not None
                    and entry_plan.opportunity_leverage.symbol == sym
                    and entry_plan.opportunity_leverage.side == side
                )
                else (
                    raw_auto_dec
                    if (
                        isinstance(raw_auto_dec, conviction.MaxAutoLeverageDecision)
                        and raw_auto_dec.symbol == sym
                        and raw_auto_dec.side == side
                    )
                    else None
                )
            )
            guards[sym] = Guard(
                lane,
                cid,
                sym,
                side,
                stop,
                stop,
                Decimal(str(row["natr_pct"])),
                session,
                False,
                parent,
                archetype=entry_arch,
                strategy_assignment=entry_plan,
                spread_bps=entry_spread_bps,
                calibrated_min_trailing_pct=entry_cal_trail,
                entry_origin=submit_origin,
                entry_authority=resolved_authority,
                lossless_trailing_profile=str(
                    row.get("lossless_trailing_profile") or "4_TIER_LOSSLESS_PROGRESSIVE"
                ),
                early_second_stage=(
                    str(row["early_second_stage"]).strip()
                    if row.get("early_second_stage")
                    else None
                ),
                mtf_sync_score=(
                    Decimal(str(row["mtf_sync_score"]))
                    if row.get("mtf_sync_score") not in (None, "")
                    else None
                ),
                auto_leverage_decision=resolved_auto_dec,
            )
            macro_doc_entry = (
                cached_scan_doc.get("macro_regime")
                if isinstance(cached_scan_doc, Mapping)
                and isinstance(cached_scan_doc.get("macro_regime"), Mapping)
                else {}
            )
            _sync_guard_pyramid_metadata(
                guards[sym],
                macro_regime=(macro_doc_entry.get("regime") if macro_doc_entry else None),
                stress_vix_level=_macro_stress_vix(macro_doc_entry),
                crash_detected=(
                    bool(macro_doc_entry.get("crash_detected", False)) if macro_doc_entry else None
                ),
                row_meta=row,
            )
            guards[sym].fetch()
            if session == "RTH":
                guard = guards[sym]
                if not guard.child or (
                    Decimal(guard.child.stop_price) < stop
                    if side == "LONG"
                    else Decimal(guard.child.stop_price) > stop
                ):
                    if guard.parent.status.value not in TERMINAL | {"pending_cancel"}:
                        lane.broker_cancel(guard.parent.id)
                    raise RuntimeError("Broker did not confirm the requested OTO stop")
            report("ORDER_ACKNOWLEDGED")

    def _record_replacement_edge(account: str, old_id: str, new_id: str) -> bool:
        if not old_id or not new_id or old_id == new_id:
            return False
        acct_map = order_replacements.setdefault(account, {})
        acct_map.pop(old_id, None)
        acct_map[old_id] = new_id
        while len(acct_map) > _ORDER_REPLACEMENT_CACHE_LIMIT:
            acct_map.pop(next(iter(acct_map)))
        return True

    def _replacement_chain(account: str, start_id: str) -> dict[str, int]:
        if not start_id:
            return {}
        acct_map = order_replacements.get(account)
        if not acct_map:
            return {start_id: 0}
        visited: dict[str, int] = {}
        cur: str | None = start_id
        depth = 0
        while cur and cur not in visited:
            visited[cur] = depth
            depth += 1
            cur = acct_map.get(cur)
        return visited

    def _remember_unlinked_fill(ev: _QueuedTradeUpdate) -> None:
        if (
            not ev.order_id
            or ev.client_order_id.startswith(_HARNESS_STOP_PREFIX)
            or (ev.order_type not in _STOP_ORDER_TYPES and not ev.replaces)
        ):
            return
        acct_pending = pending_unlinked_fills.setdefault(ev.account, {})
        key = _fallback_fill_event_key(ev)
        existing = acct_pending.pop(key, None)
        if existing is not None:
            ev = replace(
                ev,
                replaces=ev.replaces or existing.replaces,
                replaced_by=ev.replaced_by or existing.replaced_by,
                order_qty=ev.order_qty if ev.order_qty is not None else existing.order_qty,
                order_filled_qty=(
                    ev.order_filled_qty
                    if ev.order_filled_qty is not None
                    else existing.order_filled_qty
                ),
                position_qty=(
                    ev.position_qty if ev.position_qty is not None else existing.position_qty
                ),
                execution_id=ev.execution_id or existing.execution_id,
                event_ts=ev.event_ts if ev.event_ts is not None else existing.event_ts,
            )
        acct_pending[key] = ev
        while len(acct_pending) > _PENDING_UNLINKED_FILL_CACHE_LIMIT:
            acct_pending.pop(next(iter(acct_pending)))

    def _event_pos_abs_and_remaining(
        ev: _QueuedTradeUpdate, long: bool
    ) -> tuple[Decimal | None, Decimal | None]:
        ev_pos_abs: Decimal | None = None
        if ev.position_qty is not None:
            same_side_or_flat = (
                ev.position_qty >= Decimal("0") if long else ev.position_qty <= Decimal("0")
            )
            ev_pos_abs = abs(ev.position_qty) if same_side_or_flat else Decimal("0")
        if ev.event == "fill":
            post_remaining: Decimal | None = Decimal("0")
        elif ev.order_qty is not None and ev.order_filled_qty is not None:
            post_remaining = max(Decimal("0"), ev.order_qty - ev.order_filled_qty)
        else:
            post_remaining = None
        return ev_pos_abs, post_remaining

    def hand_out_fill_events() -> None:
        """Link replacement chains and deliver fill events to matching guards (lock held)."""
        batch: list[_QueuedTradeUpdate] = []
        while True:
            try:
                batch.append(trade_update_events.get_nowait())
            except queue.Empty:
                break
        if not batch:
            return
        accounts_with_new_edges: set[str] = set()
        for ev in batch:
            if (
                ev.order_id
                and ev.replaced_by
                and _record_replacement_edge(ev.account, ev.order_id, ev.replaced_by)
            ):
                accounts_with_new_edges.add(ev.account)
            if (
                ev.order_id
                and ev.replaces
                and _record_replacement_edge(ev.account, ev.replaces, ev.order_id)
            ):
                accounts_with_new_edges.add(ev.account)
            if ev.order_id and ev.event in _STOP_LIFECYCLE_EVENTS:
                for guard in guards.values():
                    if guard.lifecycle_closed:
                        continue
                    if ev.account and ev.account != guard.lane.account:
                        continue
                    if ev.symbol and ev.symbol != guard.symbol:
                        continue
                    guard.record_stop_venue_event(
                        event=ev.event,
                        order_id=ev.order_id,
                        symbol=ev.symbol,
                        side=ev.side,
                        order_type=ev.order_type,
                        time_in_force=ev.time_in_force,
                        order_qty=ev.order_qty,
                        order_filled_qty=ev.order_filled_qty,
                        stop_price=ev.stop_price,
                        limit_price=ev.limit_price,
                        trail_percent=ev.trail_percent,
                        trail_price=ev.trail_price,
                        replaces=ev.replaces,
                        replaced_by=ev.replaced_by,
                        execution_id=ev.execution_id,
                    )
        fills = [ev for ev in batch if ev.event in ("fill", "partial_fill")]
        if not fills and not accounts_with_new_edges:
            return
        matched_in_chain_indices: set[int] = set()
        if fills:
            for guard in guards.values():
                if guard.lifecycle_closed:
                    continue
                acct = guard.lane.account
                long = guard.side == "LONG"
                entry_side = "buy" if long else "sell"
                exit_side = "sell" if long else "buy"
                child_id = str(getattr(guard.child, "id", "") or "")
                chain = _replacement_chain(acct, child_id)
                for idx, ev in enumerate(fills):
                    if ev.account and ev.account != acct:
                        continue
                    if ev.symbol and ev.symbol != guard.symbol:
                        continue
                    ev_pos_abs, post_remaining = _event_pos_abs_and_remaining(ev, long)
                    if guard._synthetic_parent and ev.side == entry_side:
                        cur = max(
                            Decimal(guard.parent.filled_qty or "0"),
                            guard.observed_position_qty or Decimal("0"),
                        )
                        if ev_pos_abs is not None:
                            if ev_pos_abs > cur:
                                guard.observed_position_qty = ev_pos_abs
                                guard.position_grew_since_fetch = True
                        else:
                            guard.position_grew_since_fetch = True
                            added = (
                                ev.order_filled_qty
                                if ev.order_filled_qty is not None and ev.order_filled_qty > 0
                                else ev.order_qty
                            )
                            if added is not None and added > 0:
                                guard.observed_position_qty = cur + added
                        continue
                    in_chain = bool(child_id and ev.order_id and ev.order_id in chain)
                    if (
                        not in_chain
                        and ev.order_id
                        and ev.side == exit_side
                        and guard._note_deferred_stop_exit_fill(
                            ev.order_id, ev.replaces, ev.event_ts, post_qty=ev_pos_abs
                        )
                    ):
                        # R16 P1-3 / R17: the ended deferred stop's (or its successor's) own late
                        # fill notice settles its fill; the guard now tracks another stop, so it
                        # is neither a foreign fill nor that stop's. A foreign fill (an owner's
                        # limit) settles nothing: its position is historical and its quantity
                        # cumulative (R17 P1-3, R19 P1-2).
                        continue
                    if in_chain:
                        matched_in_chain_indices.add(idx)
                        guard._record_child_fill_event(
                            child_id=child_id,
                            terminal=ev.event == "fill",
                            confirmed_chain=True,
                            post_qty=ev_pos_abs,
                            post_remaining=post_remaining,
                            source_order_id=ev.order_id,
                            replaces_order_id=ev.replaces,
                            execution_id=ev.execution_id,
                            event_ts=ev.event_ts,
                            order_filled_qty=ev.order_filled_qty,
                            chain_depth=chain[ev.order_id],
                        )
                        continue
                    fallback_stop_match = bool(
                        child_id
                        and guard._synthetic_parent
                        and guard.child is not None
                        and _enum_text(getattr(guard.child, "status", "")) in {"new", "accepted"}
                        and not _is_harness_stop(guard.child)
                        and ev.symbol == guard.symbol
                        and ev.side == exit_side
                        and ev.order_type in _STOP_ORDER_TYPES
                        and not ev.client_order_id.startswith(_HARNESS_STOP_PREFIX)
                    )
                    if not fallback_stop_match:
                        continue
                    if (
                        ev_pos_abs is not None
                        and ev_pos_abs.to_integral_value(rounding=ROUND_FLOOR) < 1
                    ):
                        continue
                    if guard._has_pending_child_fill_event() and (
                        guard.child_fill_event_confirmed_chain
                    ):
                        continue
                    fb_key = _fallback_fill_event_key(ev)
                    if fb_key in guard.seen_fallback_fill_keys:
                        if (
                            guard.child_fill_event_id == child_id
                            and guard.child_fill_event_source_id == ev.order_id
                            and guard.child_fill_event_post_qty is None
                            and ev_pos_abs is not None
                        ):
                            guard._record_child_fill_event(
                                child_id=child_id,
                                terminal=ev.event == "fill",
                                confirmed_chain=False,
                                post_qty=ev_pos_abs,
                                post_remaining=post_remaining,
                                source_order_id=ev.order_id,
                                replaces_order_id=ev.replaces,
                                execution_id=ev.execution_id,
                                event_ts=ev.event_ts,
                                order_filled_qty=ev.order_filled_qty,
                                chain_depth=-1,
                            )
                        continue
                    guard._record_seen_fallback_fill_key(fb_key)
                    guard._record_breach_candidate_source(
                        order_id=ev.order_id,
                        replaces=ev.replaces,
                        terminal=ev.event == "fill",
                        post_qty=ev_pos_abs,
                        post_remaining=post_remaining,
                    )
                    can_probe_clear = (
                        guard.fallback_fill_unresolved_reads
                        < _FALLBACK_FILL_MAX_UNRESOLVED_READS_PER_GUARD
                        and _rate_budget_has_capacity(
                            guard.lane.rate_budget,
                            time.time(),
                            is_exit=True,
                            slots=_scaled_exit_headroom_slots(
                                guard.lane.rate_budget,
                                _SPECULATIVE_FALLBACK_MIN_EXIT_HEADROOM_SLOTS,
                                min_slots=4,
                            )
                            + 1,
                        )
                    )
                    if not can_probe_clear:
                        # R8 P1-4 / P1-5 / R9 P1-4 / P1-6 / R10 P1-6 / R11 F5: Speculative
                        # clear-side cap or headroom floor reached. Spend zero clear-side reserve
                        # slots. Arm a bounded breach-time check only if this working child has
                        # not already been verified alive at breach OR materially unseen
                        # (order_id, replaces) replacement evidence arrived; replenish a paced
                        # reconciliation opportunity bounded by 24 speculative probes per rolling
                        # 60s window (_BREACH_SPECULATIVE_MAX_PROBES_PER_WINDOW /
                        # _BREACH_SPECULATIVE_REPLAY_WINDOW_SECS) while strictly preserving the
                        # separate final six exit-reserve slots.
                        already_verified = guard.breach_reconcile_verified_child_id == child_id
                        new_replacement = (
                            guard._record_breach_replacement_pair(ev.order_id, ev.replaces)
                            if ev.replaces
                            else False
                        )
                        if not already_verified or new_replacement:
                            if child_id != guard.breach_reconcile_checked_child_id:
                                guard.breach_reconcile_attempts = 0
                                guard.breach_reconcile_allowed_attempts = (
                                    _BREACH_UNRESOLVED_FILL_MAX_CHECKS
                                )
                            elif new_replacement:
                                # R11 F5: Replenish a paced reconciliation opportunity for each
                                # materially unseen replacement pair; replay burn is bounded by the
                                # rolling 60s window and strict 6-slot exit-reserve floor.
                                guard.breach_reconcile_allowed_attempts = max(
                                    guard.breach_reconcile_allowed_attempts,
                                    guard.breach_reconcile_attempts
                                    + _BREACH_UNRESOLVED_FILL_MAX_CHECKS,
                                )
                            guard.breach_reconcile_unlinked_child_id = child_id
                            guard._record_child_fill_lineage(child_id, ev.order_id, ev.replaces)
                        continue
                    guard._record_child_fill_event(
                        child_id=child_id,
                        terminal=ev.event == "fill",
                        confirmed_chain=False,
                        post_qty=ev_pos_abs,
                        post_remaining=post_remaining,
                        source_order_id=ev.order_id,
                        replaces_order_id=ev.replaces,
                        execution_id=ev.execution_id,
                        event_ts=ev.event_ts,
                        order_filled_qty=ev.order_filled_qty,
                        chain_depth=-1,
                    )
            for idx, ev in enumerate(fills):
                if idx not in matched_in_chain_indices:
                    _remember_unlinked_fill(ev)
        if accounts_with_new_edges:
            for guard in guards.values():
                if guard.lifecycle_closed:
                    continue
                acct = guard.lane.account
                if acct not in accounts_with_new_edges and "" not in accounts_with_new_edges:
                    continue
                if guard.child is None or _enum_text(getattr(guard.child, "status", "")) not in {
                    "new",
                    "accepted",
                }:
                    continue
                child_id = str(getattr(guard.child, "id", "") or "")
                if not child_id:
                    continue
                chain = _replacement_chain(acct, child_id)
                long = guard.side == "LONG"
                for pending_acct in (acct, "") if acct else ("",):
                    acct_pending = pending_unlinked_fills.get(pending_acct)
                    if not acct_pending:
                        continue
                    matched_keys: list[tuple[str, ...]] = []
                    for key, pending_ev in acct_pending.items():
                        if pending_ev.symbol and pending_ev.symbol != guard.symbol:
                            continue
                        if pending_ev.order_id and pending_ev.order_id in chain:
                            ev_pos_abs, post_remaining = _event_pos_abs_and_remaining(
                                pending_ev, long
                            )
                            guard._record_child_fill_event(
                                child_id=child_id,
                                terminal=pending_ev.event == "fill",
                                confirmed_chain=True,
                                post_qty=ev_pos_abs,
                                post_remaining=post_remaining,
                                source_order_id=pending_ev.order_id,
                                replaces_order_id=pending_ev.replaces,
                                execution_id=pending_ev.execution_id,
                                event_ts=pending_ev.event_ts,
                                order_filled_qty=pending_ev.order_filled_qty,
                                chain_depth=chain[pending_ev.order_id],
                            )
                            matched_keys.append(key)
                    for key in matched_keys:
                        acct_pending.pop(key, None)

    last_terminal_feed_emit_mono = 0.0
    terminal_feed_emit_lock = threading.Lock()

    def _emit_terminal_feed_update(sess_now: str, *, immediate: bool = False) -> None:
        nonlocal last_terminal_feed_emit_mono
        now_m = time.monotonic()
        with terminal_feed_emit_lock:
            if not should_emit_terminal_feed(
                now_m,
                last_terminal_feed_emit_mono,
                min_interval_secs=TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS,
                force=immediate,
            ):
                return
            last_terminal_feed_emit_mono = now_m
        try:
            pub_iso = datetime.now(UTC).isoformat()
            terminal_feed_store.publish_terminal_feed_snapshot(
                mtf_sync_buffer.snapshot_symbol_clocks_and_closed_bars(
                    as_of_utc=pub_iso,
                    subscribed_symbols=sorted(watching),
                ),
                manifest_dir=state_path.parent,
                as_of_utc=pub_iso,
                session=sess_now,
                status=previous_status or "SUPERVISING",
                subscribed_symbols=sorted(watching),
            )
        except Exception:
            LOG.debug("Best-effort terminal feed snapshot emit skipped", exc_info=True)

    def process(trade: Any, feed: DataFeed) -> None:
        nonlocal last_fault_log
        with lock:
            try:
                hand_out_fill_events()
                sess_now = current_session()
                if (
                    sess_now != "CLOSED"
                    and feed
                    == resolve_session_market_feed(sess_now, time.time_ns() + clock_offset_ns)
                    and getattr(trade, "price", 0) > 0
                ):
                    mtf_sync_buffer.on_trade(trade, feed=feed)
                    _emit_terminal_feed_update(sess_now, immediate=False)
                handle(trade, feed)
            except Exception:
                # R13: one failed entry attempt or print is that attempt's outcome. It is
                # counted and logged (at most once a second) and holds nothing farm-wide.
                supervision_faults["process"] += 1
                if time.monotonic() - last_fault_log >= 1.0:
                    last_fault_log = time.monotonic()
                    LOG.exception("Paper broker or protection error")

    def process_bar(bar: Any, feed: DataFeed) -> None:
        sess_now = current_session()
        if sess_now != "CLOSED" and feed == resolve_session_market_feed(
            sess_now, time.time_ns() + clock_offset_ns
        ):
            with lock:
                keep_syms = set(watching) | set(guards) | set(pending_reverses) | base_watch
                split_wc = bool(not is_live and mtf_watch_wildcard["enabled"])
            if not should_buffer_stream_bar(
                bar,
                active_symbols=keep_syms,
                split_wildcard_active=split_wc,
            ):
                return
            mtf_sync_buffer.on_bar(bar, interval="1m", feed=feed, is_updated=False)
            _emit_terminal_feed_update(sess_now, immediate=False)

    def process_updated_bar(bar: Any, feed: DataFeed) -> None:
        sess_now = current_session()
        if sess_now != "CLOSED" and feed == resolve_session_market_feed(
            sess_now, time.time_ns() + clock_offset_ns
        ):
            mtf_sync_buffer.on_bar(bar, interval="1m", feed=feed, is_updated=True)
            _emit_terminal_feed_update(sess_now, immediate=False)

    def process_quote(quote: Any, feed: DataFeed) -> None:
        sess_now = current_session()
        if sess_now != "CLOSED" and feed == resolve_session_market_feed(
            sess_now, time.time_ns() + clock_offset_ns
        ):
            mtf_sync_buffer.on_quote(quote, feed=feed)
            note_guard_nbbo(quote)
            _emit_terminal_feed_update(sess_now, immediate=False)

    def process_trading_status(status_ev: Any, feed: DataFeed) -> None:
        mtf_sync_buffer.on_trading_status(status_ev, feed=feed)

    def note_guard_nbbo(quote: Any) -> None:
        """Cache the stream NBBO on the symbol's guard for the early below-entry corroboration.

        Runs outside ``lock``: the guard takes the quote as one tuple assignment.
        """
        raw_sym = (
            quote.get("symbol") or quote.get("S")
            if isinstance(quote, Mapping)
            else getattr(quote, "symbol", None)
        )
        guard = guards.get(str(raw_sym or "").strip().upper())
        if guard is None or guard.lifecycle_closed:
            return
        if isinstance(quote, Mapping):
            bid = quote.get("bid_price", quote.get("bp"))
            ask = quote.get("ask_price", quote.get("ap"))
            q_ts = quote.get("timestamp") or quote.get("t")
        else:
            bid = getattr(quote, "bid_price", None)
            ask = getattr(quote, "ask_price", None)
            q_ts = getattr(quote, "timestamp", None)
        guard.note_nbbo_quote(bid, ask, quote_ts=q_ts)

    def callback(feed: DataFeed):
        async def on_trade(trade):
            await asyncio.to_thread(process, trade, feed)

        return on_trade

    def bar_callback(feed: DataFeed):
        async def on_bar(bar):
            await asyncio.to_thread(process_bar, bar, feed)

        return on_bar

    def updated_bar_callback(feed: DataFeed):
        async def on_updated_bar(bar):
            await asyncio.to_thread(process_updated_bar, bar, feed)

        return on_updated_bar

    def quote_callback(feed: DataFeed):
        async def on_quote(quote):
            await asyncio.to_thread(process_quote, quote, feed)

        return on_quote

    def status_callback(feed: DataFeed):
        async def on_status(status_ev):
            await asyncio.to_thread(process_trading_status, status_ev, feed)

        return on_status

    callbacks = {feed: callback(feed) for feed in streams}
    bar_callbacks = {feed: bar_callback(feed) for feed in streams}
    updated_bar_callbacks = {feed: updated_bar_callback(feed) for feed in streams}
    quote_callbacks = {feed: quote_callback(feed) for feed in streams}
    status_callbacks = {feed: status_callback(feed) for feed in streams}
    feed_watching: dict[DataFeed, set[str]] = {feed: set() for feed in streams}

    def sync_streams(
        target_desired: set[str],
        *,
        use_wildcard: bool,
        publish_on_change: bool = True,
    ) -> None:
        next_watching = set(watching)
        split_channels = bool(not is_live and use_wildcard)
        pre_deltas = _stream_feed_sync_deltas(
            streams,
            desired=target_desired,
            watching=next_watching,
            feed_watching=feed_watching,
            trade_callbacks=callbacks,
            bar_callbacks=None if split_channels else bar_callbacks,
            updated_bar_callbacks=updated_bar_callbacks,
            quote_callbacks=quote_callbacks,
            status_callbacks=None if split_channels else status_callbacks,
            wildcard=False if split_channels else use_wildcard,
        )
        needs_sync = any(add_set or rem_set for add_set, rem_set in pre_deltas.values())
        sync_errors: list[dict[str, Any]] = []
        applied_added, applied_removed = sync_market_data_streams(
            streams,
            desired=target_desired,
            watching=next_watching,
            trade_callbacks=callbacks,
            bar_callbacks=bar_callbacks,
            updated_bar_callbacks=updated_bar_callbacks,
            quote_callbacks=quote_callbacks,
            status_callbacks=status_callbacks,
            wildcard=use_wildcard,
            per_channel_split=split_channels,
            sync_errors=sync_errors,
            feed_watching=feed_watching,
        )
        if applied_added or applied_removed:
            with lock:
                watching.update(applied_added)
                watching.difference_update(applied_removed)
        if not is_live or applied_removed:
            with lock:
                keep_now = set(watching) | set(guards) | set(pending_reverses) | base_watch
            mtf_sync_buffer.evict_unsubscribed(keep_now)
        if sync_errors:
            first_err = sync_errors[0]
            now_iso = datetime.now(UTC).isoformat()
            post_deltas = _stream_feed_sync_deltas(
                streams,
                desired=target_desired,
                watching=next_watching,
                feed_watching=feed_watching,
                trade_callbacks=callbacks,
                bar_callbacks=None if split_channels else bar_callbacks,
                updated_bar_callbacks=updated_bar_callbacks,
                quote_callbacks=quote_callbacks,
                status_callbacks=None if split_channels else status_callbacks,
                wildcard=False if split_channels else use_wildcard,
            )
            pending_add_syms: set[str] = set()
            pending_remove_syms: set[str] = set()
            for add_set, rem_set in post_deltas.values():
                pending_add_syms.update(add_set)
                pending_remove_syms.update(rem_set)
            pending_add = len(pending_add_syms)
            pending_remove = len(pending_remove_syms)
            with lock:
                prev_sync_status = stream_sync_health["status"]
                supervision_faults["stream_sync"] += 1
                supervision_faults["stream_sync_consecutive"] += 1
                if stream_sync_health["first_failure_utc"] is None:
                    stream_sync_health["first_failure_utc"] = now_iso
                stream_sync_health["consecutive_failures"] = supervision_faults[
                    "stream_sync_consecutive"
                ]
                stream_sync_health["failures_total"] = supervision_faults["stream_sync"]
                stream_sync_health["failing_after_consecutive"] = (
                    STREAM_SYNC_FAILING_AFTER_CONSECUTIVE
                )
                stream_sync_health["last_failure_utc"] = now_iso
                stream_sync_health["last_error_type"] = first_err["error_type"]
                stream_sync_health["last_error"] = first_err["error"]
                stream_sync_health["last_operation"] = first_err["operation"]
                stream_sync_health["last_feed"] = first_err["feed"]
                stream_sync_health["pending_add_count"] = pending_add
                stream_sync_health["pending_remove_count"] = pending_remove
                stream_sync_health["status"] = (
                    "FAILING"
                    if stream_sync_health["consecutive_failures"]
                    >= STREAM_SYNC_FAILING_AFTER_CONSECUTIVE
                    else "RETRYING"
                )
                if stream_sync_health["status"] == "FAILING":
                    LOG.error(
                        "STREAM_SYNC_DEGRADED: %d consecutive failed market-data stream-sync "
                        "send ticks (total=%d, last=%s on %s: %s: %s, pending_add=%d, "
                        "pending_remove=%d)",
                        stream_sync_health["consecutive_failures"],
                        stream_sync_health["failures_total"],
                        first_err["operation"],
                        first_err["feed"],
                        first_err["error_type"],
                        first_err["error"],
                        pending_add,
                        pending_remove,
                    )
                if publish_on_change and stream_sync_health["status"] != prev_sync_status:
                    try:
                        report(base_status, force=True)
                    except Exception:
                        supervision_faults["report"] += 1
                        LOG.exception("Execution status publish after stream sync fault failed")
        elif needs_sync or stream_sync_health["status"] != "OK":
            now_iso = datetime.now(UTC).isoformat()
            with lock:
                prev_sync_status = stream_sync_health["status"]
                supervision_faults["stream_sync_consecutive"] = 0
                stream_sync_health["consecutive_failures"] = 0
                stream_sync_health["first_failure_utc"] = None
                stream_sync_health["pending_add_count"] = 0
                stream_sync_health["pending_remove_count"] = 0
                stream_sync_health["status"] = "OK"
                stream_sync_health["last_clean_sync_utc"] = now_iso
                if prev_sync_status != "OK":
                    LOG.info(
                        "Market-data stream sync recovered after %d total failure(s)",
                        stream_sync_health["failures_total"],
                    )
                    if publish_on_change:
                        try:
                            report(base_status, force=True)
                        except Exception:
                            supervision_faults["report"] += 1
                            LOG.exception(
                                "Execution status publish after stream sync recovery failed"
                            )

    def subscribe(symbols: set[str]) -> None:
        sync_streams(
            watching | symbols,
            use_wildcard=mtf_watch_wildcard["enabled"],
            publish_on_change=False,
        )

    async def on_trade_update(update: Any, *, account: str = "") -> None:
        """A fill on the account asks the loop to reconcile at once (adoption, stop cover).

        Fill and replacement snapshots go to the supervisor lock for chain-aware delivery.
        """
        nonlocal trade_update_fills
        event = _enum_text(getattr(update, "event", ""))
        order = getattr(update, "order", None)
        order_id = str(getattr(order, "id", None) or "")
        replaces = str(getattr(order, "replaces", None) or "")
        replaced_by = str(getattr(order, "replaced_by", None) or "")
        is_fill = event in ("fill", "partial_fill")
        has_replacement_link = bool((order_id and replaced_by) or (order_id and replaces))
        order_type = _order_type_text(order) if order is not None else ""
        if (
            not order_type
            and order is not None
            and runner._positive_decimal(getattr(order, "stop_price", None)) is not None
        ):
            order_type = "stop"
        is_stop_lifecycle = bool(
            order_id
            and event in _STOP_LIFECYCLE_EVENTS
            and (
                order_type in _STOP_ORDER_TYPES
                or order_type == _TRAILING_STOP_ORDER_TYPE
                or has_replacement_link
            )
        )
        if is_fill:
            trade_update_fills += 1
            reconcile_requested.set()
        if is_fill or has_replacement_link or is_stop_lifecycle:
            raw_ts = (
                getattr(update, "timestamp", None)
                or getattr(order, "filled_at", None)
                or getattr(order, "updated_at", None)
            )
            trade_update_events.put(
                _QueuedTradeUpdate(
                    account=account,
                    event=event,
                    order_id=order_id,
                    replaces=replaces,
                    replaced_by=replaced_by,
                    symbol=str(getattr(order, "symbol", None) or "").strip().upper(),
                    side=_enum_text(getattr(order, "side", "")),
                    order_type=order_type,
                    client_order_id=str(getattr(order, "client_order_id", None) or ""),
                    order_qty=runner._finite_decimal(getattr(order, "qty", None)),
                    order_filled_qty=runner._finite_decimal(getattr(order, "filled_qty", None)),
                    position_qty=runner._finite_decimal(getattr(update, "position_qty", None)),
                    execution_id=str(getattr(update, "execution_id", None) or ""),
                    event_ts=_parse_trade_update_ts(raw_ts),
                    time_in_force=_enum_text(getattr(order, "time_in_force", None)),
                    stop_price=runner._positive_decimal(getattr(order, "stop_price", None)),
                    limit_price=runner._positive_decimal(getattr(order, "limit_price", None)),
                    trail_percent=runner._positive_decimal(getattr(order, "trail_percent", None)),
                    trail_price=runner._positive_decimal(getattr(order, "trail_price", None)),
                    order_status=_enum_text(getattr(order, "status", "")),
                )
            )

    def _make_trade_update_handler(account: str) -> Any:
        async def _handle(update: Any) -> None:
            await on_trade_update(update, account=account)

        return _handle

    def run_stream(label: str, stream: Any) -> None:
        """Run one stream until it returns or the supervisor stops (R2).

        A ``run()`` that raises (a dropped socket) is restarted after a doubling pause, so it
        cannot end the supervisor. After ``STREAM_RESTART_MAX_CONSECUTIVE`` failures in a row
        the error is raised into this stream's future: the loop goes on with the others.
        """
        failures = 0
        while not halt.is_set():
            started = time.monotonic()
            try:
                stream.run()
                return
            except Exception:
                if halt.is_set():
                    return
                healthy = time.monotonic() - started >= STREAM_HEALTHY_RUN_SECS
                failures = 1 if healthy else failures + 1
                stream_faults[label] = stream_faults.get(label, 0) + 1
                LOG.exception("Stream %s failed (%d in a row)", label, failures)
                if failures >= STREAM_RESTART_MAX_CONSECUTIVE:
                    raise
                halt.wait(
                    min(
                        STREAM_RESTART_BACKOFF_MAX_SECS,
                        STREAM_RESTART_BACKOFF_BASE_SECS * float(2 ** (failures - 1)),
                    )
                )

    def poll_stale_guards(sess: str) -> None:
        """REST keepalive of the data plane (R2): NBBO quote + latest-trade fallback.

        Polls ``get_stock_latest_quote`` (causal protective mark: bid for LONG, ask for SHORT,
        midpoint fallback) with fallback to ``get_stock_latest_trade`` for guards whose price is
        older than ``GUARD_PRICE_REST_FALLBACK_SECS``. Market-data requests take nothing from the
        trading rate budget.
        """
        nonlocal rest_polls
        hand_out_fill_events()  # the guards this poll drives see no stream print
        get_latest_quote = getattr(data, "get_stock_latest_quote", None)
        get_latest_trade = getattr(data, "get_stock_latest_trade", None)
        if sess == "CLOSED" or (not callable(get_latest_quote) and not callable(get_latest_trade)):
            return
        now_mono = time.monotonic()
        stale = sorted(
            sym
            for sym, guard in guards.items()
            if not guard.lifecycle_closed
            and guard.price_age_secs(now_mono) > GUARD_PRICE_REST_FALLBACK_SECS
        )
        if not stale:
            return
        feed = resolve_session_market_feed(sess, time.time_ns() + clock_offset_ns)
        rest_polls += 1
        first_lane = next(iter(farm.lanes.values()), None)
        if first_lane is not None:
            first_lane.record_rpm_activity("nbbo_keepalive_polls")
        now_adj = datetime.now(UTC) + timedelta(microseconds=clock_offset_ns // 1000)
        fed_by_quote: set[str] = set()
        if callable(get_latest_quote):
            try:
                quotes = get_latest_quote(
                    StockLatestQuoteRequest(symbol_or_symbols=stale, feed=feed)
                )
            except Exception:
                if not callable(get_latest_trade):
                    raise
                LOG.warning(
                    "REST latest-quote keepalive failed; falling back to latest-trade",
                    exc_info=True,
                )
            else:
                if isinstance(quotes, Mapping):
                    for sym in stale:
                        quote = quotes.get(sym)
                        guard = guards.get(sym)
                        if quote is None or guard is None:
                            continue
                        guard.note_nbbo_quote(
                            getattr(quote, "bid_price", None),
                            getattr(quote, "ask_price", None),
                            quote_ts=getattr(quote, "timestamp", None),
                        )
                        mark = _select_causal_nbbo_mark(quote, guard.side)
                        if mark is None:
                            continue
                        fed_by_quote.add(sym)
                        drive_guard_price(
                            guard,
                            mark,
                            sess,
                            trade_ts=getattr(quote, "timestamp", None),
                            source="REST_QUOTE",
                            now_utc=now_adj,
                        )
        remaining = [sym for sym in stale if sym not in fed_by_quote]
        if not remaining or not callable(get_latest_trade):
            return
        latest = get_latest_trade(StockLatestTradeRequest(symbol_or_symbols=remaining, feed=feed))
        for sym in remaining:
            trade = latest.get(sym) if isinstance(latest, Mapping) else None
            guard = guards.get(sym)
            if trade is None or guard is None:
                continue
            raw_price = getattr(trade, "price", None)
            if raw_price in (None, ""):
                continue
            drive_guard_price(
                guard,
                Decimal(str(raw_price)),
                sess,
                trade_ts=getattr(trade, "timestamp", None),
                source="REST",
                now_utc=now_adj,
            )

    def refresh_data_stale(sess: str) -> None:
        """Flag guards without a confirmed price for ``GUARD_DATA_STALE_SECS`` in the status."""
        now_mono = time.monotonic()
        stale = (
            []
            if sess == "CLOSED"
            else sorted(
                sym
                for sym, guard in guards.items()
                if not guard.lifecycle_closed
                and guard.price_age_secs(now_mono) > GUARD_DATA_STALE_SECS
            )
        )
        if stale != data_stale_symbols:
            if stale:
                LOG.error("DATA_STALE: no confirmed price for %s", stale)
            data_stale_symbols[:] = stale
            report(base_status, force=True)

    with open_bounded_duckdb(manifest_dir / "paper_farm_execution.duckdb"):
        with lock:
            check_clock()
            init_now = datetime.now(UTC)
            init_sess = current_session()
            init_raw_snapshots: _BrokerPairs = {}
            init_lane_mutations = {
                acct: lane.broker_mutation_attempts for acct, lane in farm.lanes.items()
            }
            positions = refresh_accounts(
                farm,
                init_now,
                init_sess,
                publish=False,
                raw_snapshots=init_raw_snapshots,
            )
            init_cal_trails = _get_calibration_trails()
            guards = restore_guards(farm, positions)
            adopt_unmanaged_broker_positions(
                farm,
                guards,
                positions=positions,
                session=init_sess,
                calibration_trails=init_cal_trails,
                now_utc=init_now,
                skipped=adoption_skips,
            )
            stop_coverage_actions = ensure_native_protective_stops(
                farm, guards, session=init_sess, now_utc=init_now
            )
            _restore_reverse_queue(farm, pending_reverses, now_utc=init_now)
            for g_sym, guard in guards.items():
                parsed_cal = _parse_calibrated_min_trailing_pct(init_cal_trails.get(g_sym))
                if parsed_cal is not None:
                    guard.calibrated_min_trailing_pct = parsed_cal
                    ref_px = guard._filled_entry_price() or guard.initial
                    if ref_px > Decimal("0"):
                        guard.non_noise_min_trail_pct = guard._effective_non_noise_min_trail_pct(
                            init_sess, ref_px, guard._trail_spec(init_sess, ref_px)
                        )
            cached_ledger_sig = _ledger_sig()
            last_stop_coverage = time.monotonic()
            last_live_tca_sync = time.monotonic()
            if init_sess == "RTH":
                init_snapshots = _read_startup_coverage_snapshots(
                    farm,
                    init_now.timestamp(),
                    raw_snapshots=init_raw_snapshots,
                    lane_mutation_attempts=init_lane_mutations,
                )
                audit_coverage(init_snapshots, init_now, init_sess)
        subscribe(base_watch | set(guards) | set(pending_reverses))
        # Trade-update streams, when the coordinator has them: a fill event asks for a
        # reconcile at once. They are not part of what ends the loop, and without them the
        # timer reconcile below does the same work within STOP_COVERAGE_RECONCILE_SECS.
        try:
            update_streams.update(farm.trade_update_streams() or {})
        except Exception:
            LOG.exception("Trade-update streams unavailable; the timer reconcile covers adoption")
        for acct, update_stream in update_streams.items():
            update_stream.subscribe_trade_updates(_make_trade_update_handler(acct))
        report("AWAITING_MARKET_DATA")
        with ThreadPoolExecutor(max_workers=len(streams) + len(update_streams)) as pool:
            market_futures = {
                pool.submit(run_stream, f"market:{feed.value}", s): f"market:{feed.value}"
                for feed, s in streams.items()
            }
            for acct, update_stream in update_streams.items():
                pool.submit(run_stream, f"trade_updates:{acct}", update_stream)
            pending = set(market_futures)
            try:
                while pending:
                    finished = wait(pending, timeout=1, return_when=FIRST_COMPLETED).done
                    if finished:
                        # A market stream ended. The supervisor stops only when all of them
                        # have: one stream cannot end supervision of the others (R2).
                        pending -= finished
                        if pending:
                            pending -= concurrent_futures.wait(
                                pending, timeout=STREAM_END_GRACE_SECS
                            ).done
                        streams_ended[:] = sorted(
                            label for future, label in market_futures.items() if future.done()
                        )
                        if not pending:
                            break
                        LOG.error("Market stream(s) ended, supervising on: %s", streams_ended)
                    if stop is not None and stop.is_set():
                        break
                    with lock:
                        try:
                            refresh()
                        except (FileNotFoundError, duckdb.IOException) as exc:
                            # The scanner file is missing or a ledger is locked: expected now
                            # and then, so not a counted fault, but recorded all the same.
                            abandon_reconcile_pass(exc)
                        except Exception as exc:
                            # R13: a failed reconcile builds no candidates and does not hold
                            # entries. reconcile_health says how long it has been failing.
                            supervision_faults["reconcile"] += 1
                            LOG.exception("Paper reconciliation failed")
                            abandon_reconcile_pass(exc)
                        if (
                            reconcile_health["status"] != reported_reconcile_status
                            or stream_sync_health["status"] != reported_stream_sync_status
                            or time.monotonic() - last_report >= STATUS_HEARTBEAT_SECS
                        ):
                            # Whatever refresh did or failed to do, the status stays current
                            # and carries the reconcile health. Writing it must not end the loop.
                            try:
                                report(base_status)
                            except Exception:
                                supervision_faults["report"] += 1
                                LOG.exception("Execution status heartbeat failed")
                        if time.monotonic() - last_clock_check >= CLOCK_SKEW_CHECK_SECS:
                            check_clock()
                        # Stop coverage and adoption ride this loop's own tick: no trade print
                        # and no scanner file is needed, and a failure here is retried on the
                        # next tick. A fill event on a trade-update stream runs it at once.
                        forced = reconcile_requested.is_set()
                        if (
                            forced
                            or time.monotonic() - last_stop_coverage >= STOP_COVERAGE_RECONCILE_SECS
                        ):
                            reconcile_requested.clear()
                            last_stop_coverage = time.monotonic()
                            reconcile_now = datetime.now(UTC)
                            reconcile_sess = current_session()
                            regt_pairs: _BrokerPairs = {}
                            try:
                                trim_now_et = reconcile_now + timedelta(
                                    microseconds=clock_offset_ns // 1000
                                )
                                if (
                                    reconcile_sess == "RTH"
                                    and _minute_of_day_et(trim_now_et)
                                    >= conviction.DEFAULT_EOD_REGT_TRIM_MINUTE_ET
                                ):
                                    reconcile_eod_regt_trims(
                                        farm,
                                        guards,
                                        session=reconcile_sess,
                                        now_utc=trim_now_et,
                                        asset_cache=asset_policy_cache,
                                        coverage_pairs=regt_pairs,
                                    )
                            except Exception:
                                supervision_faults["reconcile"] += 1
                                LOG.exception("EOD Reg-T trim reconcile failed")
                            try:
                                # R14 P1-4: A fill event that forced this pass reaches its guard
                                # before coverage verification can relink the stop it names.
                                hand_out_fill_events()
                            except Exception:
                                supervision_faults["process"] += 1
                                LOG.exception("Fill-event handout before stop coverage failed")
                            try:
                                _reconcile_stop_coverage(
                                    reconcile_now,
                                    reconcile_sess,
                                    forced=forced,
                                    same_tick=regt_pairs,
                                )
                            except Exception:
                                stop_coverage_faults += 1
                                LOG.exception("Stop-coverage reconcile failed")
                        tick_sess = current_session()
                        if time.monotonic() - last_rest_poll >= GUARD_REST_POLL_SECS:
                            last_rest_poll = time.monotonic()
                            try:
                                poll_stale_guards(tick_sess)
                            except Exception:
                                supervision_faults["rest_poll"] += 1
                                LOG.exception("REST latest-trade fallback failed")
                        if time.monotonic() - last_report >= STATUS_HEARTBEAT_SECS:
                            try:
                                report(base_status)
                            except Exception:
                                supervision_faults["report"] += 1
                                LOG.exception("Post-reconcile execution status heartbeat failed")
                        if (
                            is_live
                            and not entry_hold["held"]
                            and (
                                trade_update_fills > last_tca_sync_fills
                                or time.monotonic() - last_live_tca_sync
                                >= LIVE_TCA_SYNC_INTERVAL_SECS
                            )
                        ):
                            last_live_tca_sync = time.monotonic()
                            last_tca_sync_fills = trade_update_fills
                            now_s_tca = time.time()
                            for live_lane in farm.lanes.values():
                                if live_lane.order_remaining_low or not _lane_exit_reserve_intact(
                                    live_lane, now_s_tca
                                ):
                                    continue
                                try:
                                    live_lane.sync_broker_fills_and_status(
                                        data_client=data,
                                        limit=100,
                                        publish_status=False,
                                        max_quote_lookups=8,
                                    )
                                except Exception:
                                    supervision_faults["reconcile"] += 1
                                    LOG.exception(
                                        "Live TCA fill sync failed for %s", live_lane.account
                                    )
                        if pending_entry_repegs and tick_sess != "CLOSED":
                            repeg_feed = resolve_session_market_feed(
                                tick_sess, time.time_ns() + clock_offset_ns
                            )
                            for rp_sym, repeg_item in list(pending_entry_repegs.items()):
                                try:
                                    rp_outcome = reconcile_pending_entry_repeg(
                                        repeg_item, data=data, feed=repeg_feed
                                    )
                                except Exception:
                                    supervision_faults["process"] += 1
                                    LOG.exception("Entry limit re-peg failed for %s", rp_sym)
                                    repeg_item.completed = True
                                    rp_outcome = "ERROR"
                                if repeg_item.completed:
                                    pending_entry_repegs.pop(rp_sym, None)
                                if rp_outcome == "TTL_CANCELED_UNFILLED":
                                    farm.symbol_lock.release(rp_sym, repeg_item.lane.account)
                                elif rp_outcome == "TTL_CANCELED_PARTIAL":
                                    # Retain CrossLaneSymbolLock; resize protective stop now.
                                    reconcile_requested.set()
                                if (
                                    rp_outcome in ("REPEGGED", "FILLED", "TTL_CANCELED_PARTIAL")
                                    and rp_sym in guards
                                ):
                                    guard_obj = guards[rp_sym]
                                    guard_obj.fetch()
                                    if (
                                        getattr(guard_obj.parent, "id", None)
                                        != repeg_item.broker_order_id
                                    ):
                                        guard_obj.parent = (
                                            repeg_item.lane.trading_client.get_order_by_id(
                                                repeg_item.broker_order_id,
                                                GetOrderByIdRequest(nested=True),
                                            )
                                        )
                                        guard_obj.fetch()
                        refresh_data_stale(tick_sess)
                        if not is_live:
                            desired = select_bounded_ws_symbols(
                                pinned_symbols=base_watch | set(guards) | set(pending_reverses),
                                candidate_rows=latest_ws_rows,
                                extra_symbols=(
                                    set(candidates) | set(ibkr_candidates) | mtf_watch_symbols
                                ),
                                max_symbols=WS_BOUNDED_CHANNEL_MAX_SYMBOLS,
                            )
                        else:
                            desired = (
                                base_watch
                                | set(guards)
                                | set(candidates)
                                | set(ibkr_candidates)
                                | set(pending_reverses)
                                | mtf_watch_symbols
                            )
                        use_wildcard = mtf_watch_wildcard["enabled"]
                    sync_streams(desired, use_wildcard=use_wildcard)
                if not pending:
                    for future in market_futures:
                        future.result()
            finally:
                halt.set()
                for stream in (*streams.values(), *update_streams.values()):
                    try:
                        stream.stop()
                    except Exception:
                        LOG.exception("Stream stop failed")
                report("STOPPED", force=True)
                if not is_live:
                    farm.ibkr.close()
                    farm._writer_lock = None
                if owned_valkey_pub:
                    valkey_pub.close()


def _load_staged_tv_preset(manifest_dir: Path, alert_id: str) -> tuple[dict[str, Any], Path]:
    """Locate a staged TV preset by alert_id without mutating staged files."""
    target_id = alert_id.strip().lower()
    if not target_id:
        raise ValueError("alert_id must be a non-empty hex identifier")
    candidates = (
        manifest_dir / "tv_sota_pack" / "staged_tv_presets.json",
        manifest_dir / "staged_tv_presets.json",
        manifest_dir / "tv_sota_pack" / "staged_scan_presets.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            continue
        if doc.get("semi_auto_confirmed") is True:
            raise PermissionError(
                f"Staged preset manifest {path.name} has semi_auto_confirmed=True"
            )
        for item in doc.get("presets") or ():
            if (
                isinstance(item, dict)
                and str(item.get("alert_id") or "").strip().lower() == target_id
            ):
                return dict(item), path
    raise ValueError(f"Staged TV alert_id not found: {alert_id!r}")


def _read_json_mapping(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return loaded if isinstance(loaded, Mapping) else None


def _load_mtf_sync_from_dir(manifest_dir: Path) -> tuple[dict[str, Any] | None, int | None]:
    """Load cached MTF market sync summary and integer macro regime from manifest_dir."""
    doc = _read_json_mapping(manifest_dir / "live_whole_market_movers_manifest.json")
    if doc is not None:
        raw_sync = doc.get("market_indicator_mtf_sync")
        raw_macro = doc.get("macro_regime")
        macro_val: int | None = None
        if isinstance(raw_macro, Mapping) and raw_macro.get("regime") is not None:
            try:
                macro_val = int(raw_macro["regime"])
            except (TypeError, ValueError):
                macro_val = None
        if isinstance(raw_sync, Mapping):
            return dict(raw_sync), macro_val
        if macro_val is not None:
            return None, macro_val
    mtf_doc = _read_json_mapping(manifest_dir / "multi_interval_sota_decision_manifest.json")
    if mtf_doc is not None and isinstance(mtf_doc.get("market_indicator_mtf_sync"), Mapping):
        return dict(mtf_doc["market_indicator_mtf_sync"]), None
    return None, None


def _lookup_mover_context(
    manifest_dir: Path, symbol: str
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[str, dict[str, Any]] | None]:
    """Read mover entry, market_indicator_mtf_sync, and market rows from manifest_dir."""
    doc = _read_json_mapping(manifest_dir / "live_whole_market_movers_manifest.json")
    sym_u = symbol.strip().upper()
    market_rows: dict[str, dict[str, Any]] | None = None
    entry_row: dict[str, Any] | None = None
    mtf_sync: dict[str, Any] | None = None
    if doc is not None:
        raw_sync = doc.get("market_indicator_mtf_sync")
        if isinstance(raw_sync, Mapping):
            mtf_sync = dict(raw_sync)
        merged = _merge_scanner_candidate_rows(doc)
        if merged:
            market_rows = merged
            entry_row = merged.get(sym_u)
    if mtf_sync is None:
        mtf_doc = _read_json_mapping(manifest_dir / "multi_interval_sota_decision_manifest.json")
        if mtf_doc is not None and isinstance(mtf_doc.get("market_indicator_mtf_sync"), Mapping):
            mtf_sync = dict(mtf_doc["market_indicator_mtf_sync"])
    return entry_row, mtf_sync, market_rows


def _lookup_mover_entry(manifest_dir: Path, symbol: str) -> dict[str, Any] | None:
    row, _, _ = _lookup_mover_context(manifest_dir, symbol)
    return row


def _read_unprotected_shares_count(manifest_dir: Path) -> int:
    doc = _read_json_mapping(manifest_dir / "lossless_coverage_manifest.json")
    if doc is None:
        return 0
    raw = doc.get("unprotected_shares_count", 0)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def _lookup_mover_prior_close(manifest_dir: Path, symbol: str) -> Decimal | None:
    row = _lookup_mover_entry(manifest_dir, symbol)
    if row is None:
        return None
    raw = row.get("prior_close")
    if raw is not None and not isinstance(raw, bool):
        val = Decimal(str(raw))
        if val.is_finite() and val > 0:
            return val
    return None


def _resolve_be_activation_excursion_and_floor(
    manifest_dir: Path | None,
    *,
    entry_px: Decimal,
    initial_stop: Decimal,
    side: risk.Side,
    session: str,
    default_be_trigger_pct: Decimal,
) -> tuple[Decimal, Decimal | None, bool]:
    """Return (effective_be_trigger_pct, session_be_stop_floor, policy_active)."""
    policy = load_compounding_feedback_policy(manifest_dir) if manifest_dir is not None else None
    if policy is None or entry_px <= Decimal("0"):
        return default_be_trigger_pct, None, False
    be_r_mult = resolve_be_activation_r_multiple(
        manifest_dir, default_r=Decimal("0.65"), policy_override=policy
    )
    be_bps = resolve_session_be_plus_fee_bps(
        manifest_dir, session, default_bps=Decimal("10"), policy_override=policy
    )
    be_pct = be_bps / Decimal("10000")
    risk_r = max(risk.tick_size_for(entry_px), abs(entry_px - initial_stop))
    req_excursion = max(be_r_mult * risk_r, Decimal("2.2") * be_pct * entry_px)
    eff_trigger = max(default_be_trigger_pct, req_excursion / entry_px)
    raw_floor = entry_px * ((Decimal("1") + be_pct) if side == "LONG" else (Decimal("1") - be_pct))
    be_floor = risk.quantize_rule_612(max(risk.TICK_SUB_DOLLAR, raw_floor), side=side, is_stop=True)
    return eff_trigger, be_floor, True


def _compute_r_lock_levels(
    entry_limit: Decimal,
    stop_price: Decimal,
    side: risk.Side,
    *,
    be_plus_fee_bps: Decimal | None = None,
) -> dict[str, float]:
    risk_r = max(risk.tick_size_for(entry_limit), abs(entry_limit - stop_price))
    sign = Decimal("1") if side == "LONG" else Decimal("-1")

    def _q_dec(px: Decimal) -> Decimal:
        return risk.quantize_rule_612(max(risk.TICK_SUB_DOLLAR, px), side=side, is_stop=True)

    eff_bps = Decimal("10") if be_plus_fee_bps is None else Decimal(str(be_plus_fee_bps))
    eff_bps = max(Decimal("10"), min(Decimal("35"), eff_bps))
    be_off = eff_bps / Decimal("10000")
    be_px = entry_limit * ((Decimal("1") + be_off) if side == "LONG" else (Decimal("1") - be_off))
    be_q = _q_dec(be_px)
    tick = risk.tick_size_for(entry_limit)
    lock1_q = _q_dec(entry_limit + sign * Decimal("0.45") * risk_r)
    if (side == "LONG" and lock1_q <= be_q) or (side == "SHORT" and lock1_q >= be_q):
        step = max(
            tick,
            (Decimal("0.10") * risk_r).quantize(
                tick, rounding=ROUND_CEILING if side == "LONG" else ROUND_FLOOR
            ),
        )
        lock1_q = _q_dec(be_q + sign * step)
        if (side == "LONG" and lock1_q <= be_q) or (side == "SHORT" and lock1_q >= be_q):
            lock1_q = max(risk.TICK_SUB_DOLLAR, be_q + sign * tick)
    lock2_q = _q_dec(entry_limit + sign * Decimal("1.35") * risk_r)
    if (side == "LONG" and lock2_q <= lock1_q) or (side == "SHORT" and lock2_q >= lock1_q):
        lock2_q = max(risk.TICK_SUB_DOLLAR, lock1_q + sign * tick)
    lock3_q = _q_dec(entry_limit + sign * Decimal("2.35") * risk_r)
    if (side == "LONG" and lock3_q <= lock2_q) or (side == "SHORT" and lock3_q >= lock2_q):
        lock3_q = max(risk.TICK_SUB_DOLLAR, lock2_q + sign * tick)
    return {
        "be_plus_fee": float(be_q),
        "lock_at_1r": float(lock1_q),
        "lock_at_2r": float(lock2_q),
        "lock_at_3r": float(lock3_q),
    }


def submit_confirmed_tv_preset_paper(
    manifest_dir: Path,
    *,
    alert_id: str,
    qty: int = 1,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    target_account: str | None = None,
) -> dict[str, Any]:
    """Fail-closed, operator-confirmed paper-only handoff of a staged TradingView preset."""
    verify_paper_environment()
    if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
        raise ValueError(f"qty must be a positive integer, got {qty!r}")
    normalized_account: str | None = None
    if target_account is not None:
        if isinstance(target_account, bool) or not isinstance(target_account, str):
            raise PermissionError(f"Refused invalid Alpaca paper target_account {target_account!r}")
        normalized_account = target_account.strip().upper()
        if normalized_account not in ALPACA_LANE_PROFILES:
            allowed = ", ".join(sorted(ALPACA_LANE_PROFILES))
            raise PermissionError(
                f"Refused non-paper or unknown Alpaca lane account {target_account!r}; "
                f"allowed paper lanes: {allowed}"
            )

    from tier0_sota.tv.bridge import refuse_live_endpoints, validate_tv_alert_payload

    raw_preset, staged_source = _load_staged_tv_preset(manifest_dir, alert_id)
    if raw_preset.get("semi_auto_confirmed") is not False:
        raise PermissionError("Staged TV preset must retain semi_auto_confirmed=False")
    refuse_live_endpoints(raw_preset)
    req_vp = str(raw_preset.get("venue_profile") or "").strip().upper()
    req_prof = engine.validate_venue_order_capability(req_vp) if req_vp else None

    now = now_utc or datetime.now(UTC)
    now_ns = int(now.timestamp() * 1_000_000_000)
    session = engine.classify_us_equity_session_et(now_ns)
    if session == "CLOSED":
        raise ValueError("Refused TV preset execution while XNYS 24/5 session is CLOSED")
    raw_side = str(raw_preset.get("side") or "").strip().upper()
    raw_sess = str(raw_preset.get("session") or "").strip().upper()
    if raw_side == "SELL" and (session == "OVERNIGHT" or raw_sess == "OVERNIGHT"):
        raise ValueError("ALPACA OVERNIGHT SELL unsupported: ROUTE_IBKR_OR_INVERSE_HEDGE_SOXS_SQQQ")
    if req_prof is not None and req_prof.broker != "ALPACA":
        raise ValueError(
            f"Alpaca paper TV handoff requires ALPACA paper venue profile, got {req_vp!r}"
        )

    validated = validate_tv_alert_payload(raw_preset, venue="ALPACA", live_intake=False)
    sym = str(validated["symbol"]).strip().upper()
    route_side: risk.Side = "LONG" if validated["side"] == "BUY" else "SHORT"
    natr_d = Decimal(str(validated["natr_pct"]))
    is_inverse = sym in _INVERSE_HEDGE_SYMBOLS
    if is_inverse and route_side == "LONG":
        origin = f"INVERSE_HEDGE_{sym}"
    elif route_side == "SHORT":
        origin = "DIRECT_SHORT_ETB"
    else:
        origin = "TV_HALF_AUTO_CONFIRMED"

    farm = PaperFarmCoordinator(manifest_dir)
    if not _cost_calibration_allows_runtime_entry(manifest_dir, environment="PAPER"):
        raise PermissionError("TCA_RECALIBRATION_REQUIRED: cost calibration blocks new paper entry")

    def _evaluate_and_maybe_submit() -> dict[str, Any]:
        positions = (
            refresh_accounts(farm, now, session, publish=False, record_fuse=not dry_run) or {}
        )
        owners = farm.symbol_lock.snapshot()
        if sym in owners:
            raise PermissionError(
                f"CrossLaneSymbolLock refused {sym}: already owned by {owners[sym]}"
            )
        open_sides = _collect_open_symbol_sides(farm, positions=positions)
        opposing_conflict = find_opposing_inverse_pair_conflict(sym, route_side, open_sides)
        if opposing_conflict is not None:
            raise PermissionError(
                f"OpposingInversePairGuard refused {sym} {route_side}: "
                f"{opposing_conflict['opposing_symbol']} {opposing_conflict['opposing_side']} "
                f"is still open on {opposing_conflict['opposing_owner']}; flatten-first required"
            )
        if normalized_account is not None:
            lane = farm.lanes.get(normalized_account)
            if lane is None or not lane.daily_breaker_allows_entry():
                raise PermissionError(
                    f"Requested Alpaca paper lane {normalized_account} unavailable "
                    "or daily drawdown breaker tripped"
                )
        else:
            lane = select_situation_lane(
                {
                    k: ln
                    for k, ln in farm.lanes.items()
                    if _lane_exit_reserve_intact(ln, now.timestamp())
                },
                origin=origin,
                natr_pct=natr_d,
                rvol_normalized=validated.get("rvol"),
                session=session,
                side=route_side,
                ibkr_ready=False,
            )
            if lane is None:
                raise PermissionError(
                    "All Alpaca paper lanes unavailable, breaker tripped or exit reserve exhausted"
                )
        lane.assert_integrity()
        if lane.environment != "PAPER":
            # This handoff is the paper one; a live lane has its own operator-confirmed path.
            raise PermissionError("Live execution disabled; paper_only=True enforced.")
        tv_fb_gate = evaluate_symbol_feedback_gate(manifest_dir, sym, lane_account=lane.account)
        if tv_fb_gate.get("allowed") is not True:
            raise PermissionError(f"COMPOUNDING_BLEED_QUARANTINE: {sym} refused on {lane.account}")

        broker = lane.trading_client
        if session == "RTH" and not broker.get_clock().is_open:
            raise ValueError("Broker reports RTH market clock is closed")
        asset = broker.get_asset(sym)
        attrs = getattr(asset, "attributes", None) or []
        overnight = "overnight_tradable" in attrs and "overnight_halted" not in attrs
        if not getattr(asset, "tradable", False):
            raise ValueError(f"Asset {sym} is not tradable on Alpaca Paper")
        if session == "OVERNIGHT" and not overnight:
            raise ValueError(f"Asset {sym} is not overnight_tradable on Alpaca BOATS")
        if route_side == "SHORT" and (
            lookup_alpaca_paper_borrow([sym], broker).get(sym, {}).get("easy_to_borrow") is not True
        ):
            raise ValueError(f"Short refused for non-ETB symbol {sym}")

        data = ExtremeMoverScanner.from_env().data_client
        if data is None:
            raise RuntimeError("Missing market data client")
        pre_quote_now = now_utc or datetime.now(UTC)
        feed = resolve_session_market_feed(session, int(pre_quote_now.timestamp() * 1_000_000_000))
        quote = data.get_stock_latest_quote(
            StockLatestQuoteRequest(symbol_or_symbols=sym, feed=feed)
        )[sym]
        quote_now = now_utc or datetime.now(UTC)
        bid, ask = Decimal(str(quote.bid_price)), Decimal(str(quote.ask_price))
        if not 0 <= (quote_now - quote.timestamp).total_seconds() <= 5:
            raise ValueError(f"Stale or future live quote for {sym}")
        if not quote_microstructure_allows_entry(bid, ask, session):
            raise ValueError(
                f"Quote microstructure rejected {sym} (bid={bid}, ask={ask}, session={session})"
            )

        sched_name, sp_map = engine.select_pooled_trailing_schedule(natr_d)
        prof = engine.get_session_protection_profile(session, sp_map)
        is_ext = session != "RTH"
        ref_price = ask if route_side == "LONG" else bid
        arrival_price = (bid + ask) / Decimal("2")
        entry_collar = prof.limit_collar_pct if is_ext else RTH_ENTRY_COLLAR_PCT
        entry_limit = engine.compute_collared_entry_limit_price(ref_price, route_side, entry_collar)
        stop_price = risk.compute_capped_stop_price(
            entry_limit, route_side, max_loss_pct=prof.initial_max_loss_pct
        )
        stop_limit_price = (
            engine.compute_collared_limit_price(stop_price, route_side, prof.limit_collar_pct)
            if is_ext
            else None
        )
        r_lock_levels = _compute_r_lock_levels(
            entry_limit,
            stop_price,
            route_side,
            be_plus_fee_bps=resolve_session_be_plus_fee_bps(manifest_dir, session),
        )
        protective_stop_mode = "COLLARED_STOP_LIMIT_SUPERVISED" if is_ext else "NATIVE_OTO_STOP"
        spread_bps_val = (
            ((ask - bid) / arrival_price) * Decimal("10000")
            if arrival_price > Decimal("0")
            else Decimal("5")
        )
        arch = (
            str(
                validated.get("setup_archetype")
                or (
                    "PREMARKET_EARLY_IGNITION"
                    if session == "PRE_MARKET"
                    else "EARLY_EP_MOMENTUM_BURST"
                )
            )
            .strip()
            .upper()
        )
        cal_trail = _parse_calibrated_min_trailing_pct(
            validated.get("min_trailing_pct")
        ) or _parse_calibrated_min_trailing_pct(
            _load_calibration_trails_from_dir(manifest_dir).get(sym)
        )
        trail_spec = engine.compute_non_noise_min_trail_spec(
            symbol=sym,
            entry_price=entry_limit,
            side=route_side,
            session=session,
            natr_pct=natr_d,
            spread_bps=spread_bps_val,
            archetype=arch,
            venue_profile=lane.venue_profile,
        )
        plan = resolve_lane_entry_plan(
            {lane.account: lane},
            symbol=sym,
            side=route_side,
            session=session,
            origin=origin,
            archetype=arch,
            conviction_stage=validated.get("conviction_stage"),
            symbol_lock=farm.symbol_lock,
            market_rows={
                sym: {
                    "last_price": ref_price,
                    "natr_pct": natr_d,
                    "spread_bps": spread_bps_val,
                    "min_trailing_pct": cal_trail,
                }
            },
            now_s=now.timestamp(),
            manifest_dir=manifest_dir,
        )
        if plan is None or qty > plan.qty:
            raise PermissionError(
                "Confirmed ticket exceeds paper lane risk or available entry budget"
            )
        plan = plan.model_copy(update={"qty": qty})
        eff_min_trail = plan.min_trailing_pct
        preview: dict[str, Any] = {
            "ok": True,
            "dry_run": True,
            "would_submit": True,
            "strategy_assignment": plan.model_dump(mode="json"),
            "auto_leverage": (
                plan.opportunity_leverage.model_dump(mode="json")
                if plan.opportunity_leverage is not None
                else (
                    plan.auto_leverage.model_dump(mode="json")
                    if plan.auto_leverage is not None
                    else None
                )
            ),
            "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
            "paper_only": farm.environment == "PAPER",
            "live_execution_enabled": farm.autonomous_opt_in is True,
            "semi_auto_confirmed_in_stage": False,
            "auto_adopted_by_engine": True,
            "staged_source": staged_source.name,
            "alert_id": str(validated["alert_id"]),
            "symbol": sym,
            "side": route_side,
            "qty": qty,
            "lane_account": lane.account,
            "lane_id": lane.profile["lane_id"],
            "venue_profile": lane.venue_profile,
            "order_handle_spec": lane.order_handle_spec(
                session=session, trailing_schedule=sched_name
            ),
            "session": session,
            "origin": origin,
            "order_type": prof.order_mode,
            "entry_order_type": "LIMIT_EXTENDED" if is_ext else "OTO_LIMIT",
            "protective_stop_mode": protective_stop_mode,
            "execution_mechanism": str(trail_spec["execution_mechanism"]),
            "broker_exit_order": str(trail_spec["broker_exit_order"]),
            "min_trailing_pct": float(eff_min_trail),
            "non_noise_min_trail_pct": float(eff_min_trail),
            "fast_sell_non_noise_reversal_pct": float(eff_min_trail),
            "fast_sell_non_noise_reverse_trigger": float(
                compute_fast_reverse_trigger(entry_limit, route_side, eff_min_trail)
            ),
            "session_order_presets": build_symbol_24x5_session_presets(
                symbol=sym,
                side=route_side,
                ref_price=entry_limit,
                natr_pct=natr_d,
                spread_bps=spread_bps_val,
                calibrated_min_trailing_pct=cal_trail,
                archetype=arch,
                alpaca_venue_profile=lane.venue_profile,
                alpaca_max_rpm=lane.rate_budget.max_rpm,
                be_plus_fee_bps_by_session={
                    s: resolve_session_be_plus_fee_bps(manifest_dir, s) for s in SESSIONS_24X5
                },
            ),
            "peak_climax_reverse_trigger_pct": float(trail_spec["peak_climax_reverse_trigger_pct"]),
            "auto_reverse_policy": str(trail_spec["auto_reverse_policy"]),
            "rapid_reentry_policy": trail_spec["rapid_reentry_policy"],
            "entry_limit": float(entry_limit),
            "stop_price": float(stop_price),
            "stop_limit_price": float(stop_limit_price) if stop_limit_price is not None else None,
            "collar_bps": float(prof.limit_collar_bps),
            "trailing_schedule": sched_name,
            "r_lock_levels": r_lock_levels,
        }
        if dry_run:
            return preview

        cid = f"noesis-tv-{validated['alert_id']}"
        for other in farm.lanes.values():
            if not other.duckdb_path.is_file():
                continue
            with open_bounded_duckdb(other.duckdb_path, read_only=True) as db:
                if ("paper_entry_decisions",) in db.execute(
                    "SHOW TABLES"
                ).fetchall() and db.execute(
                    "SELECT 1 FROM paper_entry_decisions WHERE client_order_id=? OR "
                    "(symbol=? AND (closed_at IS NULL OR closed_at>now()-INTERVAL '60 seconds'))",
                    [cid, sym],
                ).fetchone():
                    raise PermissionError(
                        f"Duplicate or cooldown-blocked TV paper entry for {sym} ({cid})"
                    )

        if not farm.symbol_lock.try_claim(sym, lane.account):
            raise PermissionError(f"CrossLaneSymbolLock refused concurrent claim for {sym}")
        with lane._budget_lock:
            allowed_rpm = lane.rate_budget.try_consume(now.timestamp(), is_exit=False)
        if not allowed_rpm:
            farm.symbol_lock.release(sym, lane.account)
            raise PermissionError(
                f"Rate budget exhausted on {lane.account} (exit reserve protected)"
            )

        annual_rate = Decimal(str(INVERSE_ETF_ANNUAL_EXPENSE_RATES.get(sym, 0.0)))
        prior_close = _lookup_mover_prior_close(manifest_dir, sym)
        if origin.startswith("INVERSE_HEDGE_") and prior_close is None:
            prior_close = Decimal(str(validated["trigger_price"]))

        req_kw: dict[str, Any] = {
            "symbol": sym,
            "qty": qty,
            "side": OrderSide.BUY if route_side == "LONG" else OrderSide.SELL,
            "limit_price": float(entry_limit),
            "time_in_force": TimeInForce.DAY if is_ext else TimeInForce.GTC,
            "extended_hours": is_ext,
            "client_order_id": cid,
        }
        if not is_ext:
            req_kw["order_class"] = OrderClass.OTO
            req_kw["stop_loss"] = StopLossRequest(stop_price=float(stop_price))
        request = LimitOrderRequest(**req_kw)

        taken_under_override = lane.is_under_paper_breaker_override
        if taken_under_override:
            LOG.warning(
                "PAPER daily drawdown breaker tripped (record-only); admitting confirmed TV "
                "preset %s %s on %s with taken_under_paper_breaker_override=True",
                sym,
                route_side,
                lane.account,
            )
        lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        with open_bounded_duckdb(lane.duckdb_path) as conn:
            _ensure_entry_decisions_table(conn)
            conn.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
                "annual_rate,prior_close,initial_stop,natr_pct,strategy_assignment,"
                "taken_under_paper_breaker_override) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    sym,
                    route_side,
                    arrival_price,
                    arrival_price,
                    session,
                    origin,
                    annual_rate,
                    prior_close,
                    stop_price,
                    natr_d,
                    plan.model_dump_json(),
                    taken_under_override,
                ),
            )
        order = lane.broker_submit(request, intent="OPERATOR_CONFIRMED_ENTRY", journaled_entry=True)
        if taken_under_override:
            lane.counters["paper_entries_under_breaker_record_only_total"] = (
                lane.counters.get("paper_entries_under_breaker_record_only_total", 0) + 1
            )
        now_iso = now.isoformat()
        broker_order_id = str(getattr(order, "id", ""))
        order_status = str(getattr(order, "status", "SUBMITTED"))

        if is_ext and stop_limit_price is not None:
            supervision = ExtendedHoursStopSupervision(
                ts_utc=now_iso,
                account=lane.account,
                lane_id=lane.profile["lane_id"],
                broker_order_id=broker_order_id,
                symbol=sym,
                side=route_side,
                qty=qty,
                session=session,
                protective_stop_mode="COLLARED_STOP_LIMIT_SUPERVISED",
                ref_price=ref_price,
                stop_price=stop_price,
                stop_limit_price=stop_limit_price,
                collar_bps=prof.limit_collar_bps,
                max_loss_pct=prof.initial_max_loss_pct,
                status="ARMED",
            )
            lane.supervised_stops[broker_order_id] = supervision
            persist_supervised_stop_duckdb(lane.duckdb_path, supervision)
        lane._record_order(
            (
                now_iso,
                lane.account,
                lane.profile["lane_id"],
                broker_order_id,
                sym,
                route_side,
                float(qty),
                "LIMIT_EXTENDED" if is_ext else "LIMIT",
                float(entry_limit),
                float(stop_price),
                session,
                order_status,
                0.0,
            )
        )
        return preview | {
            "dry_run": False,
            "would_submit": False,
            "submitted": True,
            "broker_order_id": broker_order_id,
            "client_order_id": cid,
            "broker_status": order_status,
            "submitted_at_utc": now_iso,
        }

    if dry_run:
        return _evaluate_and_maybe_submit()
    manifest_dir.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(
        manifest_dir / "paper_farm_runner.duckdb",
        lock_attempts=30,
        lock_retry_base_sec=0.1,
    ):
        return _evaluate_and_maybe_submit()


def submit_confirmed_tv_preset_live(
    shared_dir: Path,
    *,
    alert_id: str,
    live_manifest_dir: Path | None = None,
    qty: int = 1,
    dry_run: bool = False,
    now_utc: datetime | None = None,
    farm: PaperFarmCoordinator | None = None,
    data_client: Any | None = None,
) -> dict[str, Any]:
    """Tier 2 operator-confirmed TradingView preset handoff onto ``ALPACA_LIVE_PRO_LINE_1000``.

    Reads the staged ``semi_auto_confirmed=False`` ticket from ``shared_dir`` (never mutates
    ``shared_dir``), enforces ``runner.verify_live_environment()`` and Tier-2 venue capability
    (``ALPACA_LIVE_PRO_LINE_1000``, ``intent='OPERATOR_CONFIRMED_ENTRY'``), computes the exact
    4-session lossless trailing order preset (RTH ``STOP_MARKET`` via OTO vs ``PRE_MARKET`` /
    ``AFTER_HOURS`` 35bp / ``OVERNIGHT`` 50bp collared ``STOP_LIMIT`` with ``outside_rth=True``),
    and submits strictly through ``lane.broker_submit(..., intent='OPERATOR_CONFIRMED_ENTRY')``.
    """
    if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
        raise ValueError(f"Confirmed TV live order qty must be a positive integer, got {qty!r}")

    opt_in = _verified_live_tier3_opt_in()
    live_dir = live_manifest_dir if live_manifest_dir is not None else default_live_manifest_dir()
    evidence_dir = _live_evidence_dir(live_dir, shared_dir)

    from tier0_sota.tv.bridge import refuse_live_endpoints, validate_tv_alert_payload

    raw_preset, staged_source = _load_staged_tv_preset(evidence_dir, alert_id)
    if raw_preset.get("semi_auto_confirmed") is not False:
        raise PermissionError("Staged TV preset must retain semi_auto_confirmed=False")
    refuse_live_endpoints(raw_preset)
    req_vp = str(raw_preset.get("venue_profile") or "").strip().upper()
    if req_vp and req_vp != engine.LIVE_TIERED_VENUE_ID:
        # Reject unwired live venues and non-Alpaca profiles fail-closed.
        prof_check = engine.validate_venue_order_capability(
            req_vp, intent="OPERATOR_CONFIRMED_ENTRY"
        )
        if prof_check.broker != "ALPACA":
            raise ValueError(
                f"Alpaca live TV handoff requires ALPACA venue profile, got {req_vp!r}"
            )
    engine.validate_venue_order_capability(
        engine.LIVE_TIERED_VENUE_ID, intent="OPERATOR_CONFIRMED_ENTRY"
    )

    now = now_utc or datetime.now(UTC)
    now_ns = int(now.timestamp() * 1_000_000_000)
    session = engine.classify_us_equity_session_et(now_ns)
    if session == "CLOSED":
        raise ValueError("Refused TV live preset execution while XNYS 24/5 session is CLOSED")
    raw_side = str(raw_preset.get("side") or "").strip().upper()
    raw_sess = str(raw_preset.get("session") or "").strip().upper()
    if raw_side == "SELL" and (session == "OVERNIGHT" or raw_sess == "OVERNIGHT"):
        raise ValueError("ALPACA OVERNIGHT SELL unsupported: ROUTE_IBKR_OR_INVERSE_HEDGE_SOXS_SQQQ")

    validated = validate_tv_alert_payload(raw_preset, venue="ALPACA", live_intake=False)
    sym = str(validated["symbol"]).strip().upper()
    route_side: risk.Side = "LONG" if validated["side"] == "BUY" else "SHORT"
    natr_d = Decimal(str(validated["natr_pct"]))
    is_inverse = sym in _INVERSE_HEDGE_SYMBOLS
    if is_inverse and route_side == "LONG":
        origin = f"INVERSE_HEDGE_{sym}"
    elif route_side == "SHORT":
        origin = "DIRECT_SHORT_ETB"
    else:
        origin = "TV_HALF_AUTO_CONFIRMED_LIVE"

    if not cost_calibration_allows_entry(evidence_dir, environment="LIVE"):
        raise PermissionError(
            "TCA_RECALIBRATION_REQUIRED: published live cost calibration blocks Tier-2 live entry"
        )

    active_farm = (
        farm
        if farm is not None
        else build_live_venue_coordinator(live_dir, autonomous_opt_in=opt_in)
    )
    active_farm.assert_single_environment()
    if active_farm.environment != "LIVE" or len(active_farm.lanes) != 1:
        raise PermissionError("Refused Tier-2 live TV handoff: coordinator is not the live venue")
    (lane,) = active_farm.lanes.values()
    lane.assert_integrity()

    def _evaluate_and_maybe_submit() -> dict[str, Any]:
        positions = (
            refresh_accounts(active_farm, now, session, publish=False, record_fuse=not dry_run)
            or {}
        )
        hold_reason = lane.entry_hold_reason("OPERATOR_CONFIRMED_ENTRY")
        if hold_reason is not None:
            raise PermissionError(f"Refused Tier-2 live TV handoff: {hold_reason}")
        if not lane.breaker.allow_entry():
            raise PermissionError(
                f"Live lane {lane.account} daily drawdown breaker tripped; entry refused"
            )
        tv_live_fb_gate = evaluate_symbol_feedback_gate(
            evidence_dir, sym, lane_account=lane.account
        )
        if tv_live_fb_gate.get("allowed") is not True:
            raise PermissionError(f"COMPOUNDING_BLEED_QUARANTINE: {sym} refused on {lane.account}")
        owners = active_farm.symbol_lock.snapshot()
        if sym in owners:
            raise PermissionError(
                f"CrossLaneSymbolLock refused {sym}: already owned by {owners[sym]}"
            )
        open_sides = _collect_open_symbol_sides(active_farm, positions=positions)
        opposing_conflict = find_opposing_inverse_pair_conflict(sym, route_side, open_sides)
        if opposing_conflict is not None:
            raise PermissionError(
                f"OpposingInversePairGuard refused {sym} {route_side}: "
                f"{opposing_conflict['opposing_symbol']} {opposing_conflict['opposing_side']} "
                f"is still open on {opposing_conflict['opposing_owner']}; flatten-first required"
            )

        broker = lane.trading_client
        if session == "RTH" and not broker.get_clock().is_open:
            raise ValueError("Broker reports RTH market clock is closed")
        asset = broker.get_asset(sym)
        attrs = getattr(asset, "attributes", None) or []
        overnight = "overnight_tradable" in attrs and "overnight_halted" not in attrs
        if not getattr(asset, "tradable", False):
            raise ValueError(f"Asset {sym} is not tradable on Alpaca Live")
        if session == "OVERNIGHT" and not overnight:
            raise ValueError(f"Asset {sym} is not overnight_tradable on Alpaca BOATS")
        if route_side == "SHORT" and (
            lookup_alpaca_paper_borrow([sym], broker).get(sym, {}).get("easy_to_borrow") is not True
        ):
            raise ValueError(f"Short refused for non-ETB symbol {sym}")

        data = data_client if data_client is not None else getattr(active_farm, "data_client", None)
        if data is None:
            raise RuntimeError("Missing live market data client")
        pre_quote_now = now_utc or datetime.now(UTC)
        feed = resolve_session_market_feed(session, int(pre_quote_now.timestamp() * 1_000_000_000))
        quote = data.get_stock_latest_quote(
            StockLatestQuoteRequest(symbol_or_symbols=sym, feed=feed)
        )[sym]
        quote_now = now_utc or datetime.now(UTC)
        bid, ask = Decimal(str(quote.bid_price)), Decimal(str(quote.ask_price))
        if not 0 <= (quote_now - quote.timestamp).total_seconds() <= 5:
            raise ValueError(f"Stale or future live quote for {sym}")
        if not quote_microstructure_allows_entry(bid, ask, session):
            raise ValueError(
                f"Quote microstructure rejected {sym} (bid={bid}, ask={ask}, session={session})"
            )

        sched_name, sp_map = engine.select_pooled_trailing_schedule(natr_d)
        prof = engine.get_session_protection_profile(session, sp_map)
        is_ext = session != "RTH"
        ref_price = ask if route_side == "LONG" else bid
        arrival_price = (bid + ask) / Decimal("2")
        entry_collar = prof.limit_collar_pct if is_ext else RTH_ENTRY_COLLAR_PCT
        entry_limit = engine.compute_collared_entry_limit_price(ref_price, route_side, entry_collar)
        asset_margin_policy = conviction.extract_asset_margin_policy(
            asset, side=route_side, symbol=sym
        )
        margin_decision: conviction.MarginAffordabilityDecision | None = None
        if lane.margin_snapshot is not None:
            existing_pos = positions.get(lane.account, {}).get(sym)
            existing_sym_notional = (
                abs(Decimal(str(existing_pos.qty))) * entry_limit
                if existing_pos is not None and getattr(existing_pos, "qty", None) is not None
                else Decimal("0")
            )
            margin_decision = conviction.evaluate_broker_margin_affordability(
                snapshot=lane.margin_snapshot,
                asset_policy=asset_margin_policy,
                session=session,
                entry_price=entry_limit,
                requested_qty=qty,
                existing_symbol_notional_usd=existing_sym_notional,
                disallow_leveraged_etf_margin=True,
            )
            if not margin_decision.allowed:
                raise ValueError(
                    f"Broker margin affordability refused {sym} {route_side} "
                    f"(reason={margin_decision.reason}, "
                    f"effective_mmr={margin_decision.effective_mmr}, "
                    f"requested_qty={qty}, "
                    f"max_affordable_qty={margin_decision.max_affordable_qty})"
                )
        stop_price = risk.compute_capped_stop_price(
            entry_limit, route_side, max_loss_pct=prof.initial_max_loss_pct
        )
        stop_limit_price = (
            engine.compute_collared_limit_price(stop_price, route_side, prof.limit_collar_pct)
            if is_ext
            else None
        )
        r_lock_levels = _compute_r_lock_levels(
            entry_limit,
            stop_price,
            route_side,
            be_plus_fee_bps=resolve_session_be_plus_fee_bps(evidence_dir, session),
        )
        protective_stop_mode = "COLLARED_STOP_LIMIT_SUPERVISED" if is_ext else "NATIVE_OTO_STOP"
        spread_bps_val = (
            ((ask - bid) / arrival_price) * Decimal("10000")
            if arrival_price > Decimal("0")
            else Decimal("5")
        )
        arch = (
            str(
                validated.get("setup_archetype")
                or (
                    "PREMARKET_EARLY_IGNITION"
                    if session == "PRE_MARKET"
                    else "EARLY_EP_MOMENTUM_BURST"
                )
            )
            .strip()
            .upper()
        )
        cal_trail = _parse_calibrated_min_trailing_pct(
            validated.get("min_trailing_pct")
        ) or _parse_calibrated_min_trailing_pct(
            _load_calibration_trails_from_dir(evidence_dir).get(sym)
        )
        trail_spec = engine.compute_non_noise_min_trail_spec(
            symbol=sym,
            entry_price=entry_limit,
            side=route_side,
            session=session,
            natr_pct=natr_d,
            spread_bps=spread_bps_val,
            archetype=arch,
            venue_profile=lane.venue_profile,
        )
        eff_min_trail: Decimal = (
            compute_symbol_min_trailing_pct(
                price=entry_limit,
                natr_pct=natr_d,
                session=session,
                spread_bps=spread_bps_val,
                calibrated_min_trailing_pct=cal_trail,
                symbol=sym,
                side=route_side,
                archetype=arch,
                venue_profile=lane.venue_profile,
            )
            if cal_trail is not None
            else trail_spec["non_noise_min_trail_pct"]
        )
        margin_affordability_preview: dict[str, Any] = {
            "effective_mmr": float(asset_margin_policy.effective_mmr),
            "max_asset_notional_mult": float(asset_margin_policy.max_asset_notional_mult),
            "is_leveraged_or_inverse": asset_margin_policy.is_leveraged_or_inverse,
            "cash_only": asset_margin_policy.cash_only,
        }
        if margin_decision is not None:
            margin_affordability_preview.update(
                {
                    "max_affordable_qty": margin_decision.max_affordable_qty,
                    "effective_notional_mult_cap": float(
                        margin_decision.effective_notional_mult_cap
                    ),
                    "session_buying_power_usd": float(margin_decision.session_buying_power_usd),
                    "reason": margin_decision.reason,
                }
            )
        preview: dict[str, Any] = {
            "ok": True,
            "tier": "TIER_2_OPERATOR_CONFIRMED",
            "entry_authority": "OPERATOR_CONFIRMED",
            "dry_run": True,
            "would_submit": True,
            "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
            "environment": active_farm.environment,
            "paper_only": active_farm.environment == "PAPER",
            "live_execution_enabled": active_farm.autonomous_opt_in is True,
            "semi_auto_confirmed_in_stage": False,
            "auto_adopted_by_engine": True,
            "staged_source": staged_source.name,
            "alert_id": str(validated["alert_id"]),
            "symbol": sym,
            "side": route_side,
            "qty": qty,
            "lane_account": lane.account,
            "lane_id": lane.profile["lane_id"],
            "venue_profile": lane.venue_profile,
            "order_handle_spec": lane.order_handle_spec(
                session=session, trailing_schedule=sched_name
            ),
            "session": session,
            "origin": origin,
            "order_type": prof.order_mode,
            "outside_rth": bool(prof.outside_rth),
            "entry_order_type": "LIMIT_EXTENDED" if is_ext else "OTO_LIMIT",
            "protective_stop_mode": protective_stop_mode,
            "execution_mechanism": str(trail_spec["execution_mechanism"]),
            "broker_exit_order": str(trail_spec["broker_exit_order"]),
            "min_trailing_pct": float(eff_min_trail),
            "non_noise_min_trail_pct": float(eff_min_trail),
            "fast_sell_non_noise_reversal_pct": float(eff_min_trail),
            "fast_sell_non_noise_reverse_trigger": float(
                compute_fast_reverse_trigger(entry_limit, route_side, eff_min_trail)
            ),
            "session_order_presets": build_symbol_24x5_session_presets(
                symbol=sym,
                side=route_side,
                ref_price=entry_limit,
                natr_pct=natr_d,
                spread_bps=spread_bps_val,
                calibrated_min_trailing_pct=cal_trail,
                archetype=arch,
                alpaca_venue_profile=lane.venue_profile,
                alpaca_max_rpm=lane.rate_budget.max_rpm,
                be_plus_fee_bps_by_session={
                    s: resolve_session_be_plus_fee_bps(evidence_dir, s) for s in SESSIONS_24X5
                },
            ),
            "peak_climax_reverse_trigger_pct": float(trail_spec["peak_climax_reverse_trigger_pct"]),
            "auto_reverse_policy": str(trail_spec["auto_reverse_policy"]),
            "rapid_reentry_policy": trail_spec["rapid_reentry_policy"],
            "entry_limit": float(entry_limit),
            "stop_price": float(stop_price),
            "stop_limit_price": float(stop_limit_price) if stop_limit_price is not None else None,
            "collar_bps": float(prof.limit_collar_bps),
            "trailing_schedule": sched_name,
            "r_lock_levels": r_lock_levels,
            "margin_affordability": margin_affordability_preview,
        }
        if dry_run:
            return preview

        cid = f"noesis-tv-live-{validated['alert_id']}"
        if lane.duckdb_path.is_file():
            with open_bounded_duckdb(lane.duckdb_path, read_only=True) as db:
                if ("paper_entry_decisions",) in db.execute(
                    "SHOW TABLES"
                ).fetchall() and db.execute(
                    "SELECT 1 FROM paper_entry_decisions WHERE client_order_id=? OR "
                    "(symbol=? AND (closed_at IS NULL OR closed_at>now()-INTERVAL '60 seconds'))",
                    [cid, sym],
                ).fetchone():
                    raise PermissionError(
                        f"Duplicate or cooldown-blocked TV live entry for {sym} ({cid})"
                    )

        if not active_farm.symbol_lock.try_claim(sym, lane.account):
            raise PermissionError(f"CrossLaneSymbolLock refused concurrent claim for {sym}")
        with lane._budget_lock:
            allowed_rpm = lane.rate_budget.try_consume(now.timestamp(), is_exit=False)
        if not allowed_rpm:
            active_farm.symbol_lock.release(sym, lane.account)
            raise PermissionError(
                f"Rate budget exhausted on {lane.account} (exit reserve protected)"
            )

        annual_rate = Decimal(str(INVERSE_ETF_ANNUAL_EXPENSE_RATES.get(sym, 0.0)))
        prior_close = _lookup_mover_prior_close(evidence_dir, sym)
        if origin.startswith("INVERSE_HEDGE_") and prior_close is None:
            prior_close = Decimal(str(validated["trigger_price"]))

        req_kw: dict[str, Any] = {
            "symbol": sym,
            "qty": qty,
            "side": OrderSide.BUY if route_side == "LONG" else OrderSide.SELL,
            "limit_price": float(entry_limit),
            "time_in_force": TimeInForce.DAY if is_ext else TimeInForce.GTC,
            "extended_hours": is_ext,
            "client_order_id": cid,
        }
        if not is_ext:
            req_kw["order_class"] = OrderClass.OTO
            req_kw["stop_loss"] = StopLossRequest(stop_price=float(stop_price))
        request = LimitOrderRequest(**req_kw)

        lane.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        with open_bounded_duckdb(lane.duckdb_path) as conn:
            _ensure_entry_decisions_table(conn)
            conn.execute(
                "INSERT INTO paper_entry_decisions "
                "(client_order_id,symbol,side,decision_price,arrival_price,session,origin,"
                "annual_rate,prior_close,initial_stop,natr_pct,entry_authority) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cid,
                    sym,
                    route_side,
                    arrival_price,
                    arrival_price,
                    session,
                    origin,
                    annual_rate,
                    prior_close,
                    stop_price,
                    natr_d,
                    "OPERATOR_CONFIRMED",
                ),
            )
        order = lane.broker_submit(request, intent="OPERATOR_CONFIRMED_ENTRY", journaled_entry=True)
        now_iso = now.isoformat()
        broker_order_id = str(getattr(order, "id", ""))
        order_status = str(getattr(order, "status", "SUBMITTED"))

        if is_ext and stop_limit_price is not None:
            supervision = ExtendedHoursStopSupervision(
                ts_utc=now_iso,
                account=lane.account,
                lane_id=lane.profile["lane_id"],
                broker_order_id=broker_order_id,
                symbol=sym,
                side=route_side,
                qty=qty,
                session=session,
                protective_stop_mode="COLLARED_STOP_LIMIT_SUPERVISED",
                ref_price=ref_price,
                stop_price=stop_price,
                stop_limit_price=stop_limit_price,
                collar_bps=prof.limit_collar_bps,
                max_loss_pct=prof.initial_max_loss_pct,
                status="ARMED",
            )
            lane.supervised_stops[broker_order_id] = supervision
            persist_supervised_stop_duckdb(lane.duckdb_path, supervision)
        lane._record_order(
            (
                now_iso,
                lane.account,
                lane.profile["lane_id"],
                broker_order_id,
                sym,
                route_side,
                float(qty),
                "LIMIT_EXTENDED" if is_ext else "LIMIT",
                float(entry_limit),
                float(stop_price),
                session,
                order_status,
                0.0,
            )
        )
        return preview | {
            "dry_run": False,
            "would_submit": False,
            "submitted": True,
            "broker_order_id": broker_order_id,
            "client_order_id": cid,
            "broker_status": order_status,
            "submitted_at_utc": now_iso,
        }

    if dry_run:
        return _evaluate_and_maybe_submit()
    live_dir.mkdir(parents=True, exist_ok=True)
    with open_bounded_duckdb(
        live_dir / "paper_farm_runner.duckdb",
        lock_attempts=30,
        lock_retry_base_sec=0.1,
    ):
        return _evaluate_and_maybe_submit()
