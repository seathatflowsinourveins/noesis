"""Single-owner read-only terminal feed store & attributable 5-TF bar producer (Item 629A).

Owns atomic publication of the dedicated ext4 ``terminal_feed_state_manifest.json``
from ``LiveMTFSyncBuffer`` snapshots (zero duplicate writer on existing manifests)
and constructs attributable 1m/5m/15m/1h closed-bar slots + 1D ``prior_session_evidence``
strictly conforming to ``tier0_sota.live.ranking_contract.evaluate_bar_finality`` and
``evaluate_daily_bar_finality``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import os
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

from tier0_sota.live.ranking_contract import (
    BAR_STATE_CLOSED,
    BAR_STATE_FORMING,
    BAR_STATE_PENDING,
    BAR_STATE_UNAVAILABLE,
    DAILY_TIMEFRAME_SLOT,
    DEPENDS_ON_1M_UNAVAILABLE,
    INTRADAY_TIMEFRAME_SLOTS,
    SOURCE_BAR_CLOSE_INVALID,
    SOURCE_BAR_CLOSE_NOT_PUBLISHED,
    SOURCE_BAR_FORMING,
    SOURCE_PRIOR_CLOSE_FALLBACK_USED,
    SOURCE_PRIOR_SESSION_NOT_PUBLISHED,
    evaluate_bar_finality,
    evaluate_daily_bar_finality,
)

TERMINAL_FEED_MANIFEST_FILENAME: Final[str] = "terminal_feed_state_manifest.json"
TERMINAL_FEED_MANIFEST_SCHEMA: Final[str] = "tier0.terminal-feed-state.v1"
TERMINAL_FEED_VALKEY_CHANNEL: Final[str] = "noesis:terminal:feed_events"
_VALKEY_DEFAULT_HOST: Final[str] = "127.0.0.1"
_VALKEY_DEFAULT_PORT: Final[int] = 6379
_VALKEY_FORBIDDEN_PORTS: Final[frozenset[int]] = frozenset({4001, 7496})
_FEED_EVENT_LOCK = threading.Lock()
_FEED_EVENT_SUBSCRIBERS: set[Callable[[Path], None]] = set()
_DEST_REGISTRY_LOCK = threading.Lock()
_DEST_LOCKS: dict[Path, threading.Lock] = {}
_DEST_COMMITTED_STATE: dict[Path, tuple[tuple[int, int], tuple[int, int, int]]] = {}
_PUBLISH_SEQ_COUNTER: int = 0


def _next_publish_seq() -> int:
    global _PUBLISH_SEQ_COUNTER
    with _DEST_REGISTRY_LOCK:
        _PUBLISH_SEQ_COUNTER += 1
        return _PUBLISH_SEQ_COUNTER


def _get_destination_lock(path: Path) -> threading.Lock:
    resolved = path.resolve(strict=False)
    with _DEST_REGISTRY_LOCK:
        lock = _DEST_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _DEST_LOCKS[resolved] = lock
        return lock


def _stat_triple(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (int(st.st_mtime_ns), int(st.st_size), int(st.st_ino))


def subscribe_terminal_feed_events(callback: Callable[[Path], None]) -> Callable[[], None]:
    """Register an in-process callback invoked immediately on terminal feed publication."""
    with _FEED_EVENT_LOCK:
        _FEED_EVENT_SUBSCRIBERS.add(callback)

    def _unsubscribe() -> None:
        with _FEED_EVENT_LOCK:
            _FEED_EVENT_SUBSCRIBERS.discard(callback)

    return _unsubscribe


def notify_terminal_feed_updated(manifest_path: Path) -> None:
    """Wake all in-process subscribers immediately when ``manifest_path`` is updated."""
    resolved = manifest_path.resolve()
    with _FEED_EVENT_LOCK:
        callbacks = list(_FEED_EVENT_SUBSCRIBERS)
    for cb in callbacks:
        with contextlib.suppress(Exception):
            cb(resolved)


def _encode_resp2_publish(channel: str, payload: str) -> bytes:
    parts = (b"PUBLISH", channel.encode("utf-8"), payload.encode("utf-8"))
    chunks = [f"*{len(parts)}\r\n".encode("ascii")]
    for part in parts:
        chunks.append(f"${len(part)}\r\n".encode("ascii"))
        chunks.append(part + b"\r\n")
    return b"".join(chunks)


async def _publish_resp2_once(
    wire: bytes,
    *,
    host: str,
    port: int,
    timeout_s: float,
) -> bool:
    """Best-effort single RESP2 PUBLISH over stdlib asyncio TCP streams."""
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port), timeout=timeout_s
        )
        writer.write(wire)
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


def publish_terminal_feed_valkey_event(
    payload: Mapping[str, Any],
    *,
    host: str | None = None,
    port: int | None = None,
    channel: str = TERMINAL_FEED_VALKEY_CHANNEL,
    timeout_s: float = 0.05,
) -> bool:
    """Best-effort fail-open RESP2 PUBLISH to local Valkey (never raises if offline)."""
    eff_host = (host or os.environ.get("TIER0_VALKEY_HOST", _VALKEY_DEFAULT_HOST)).strip()
    if port is not None:
        eff_port = int(port)
    else:
        raw_port = os.environ.get("TIER0_VALKEY_PORT", str(_VALKEY_DEFAULT_PORT)).strip()
        try:
            eff_port = int(raw_port)
        except ValueError:
            eff_port = _VALKEY_DEFAULT_PORT
    if eff_port in _VALKEY_FORBIDDEN_PORTS or eff_port <= 0:
        return False
    body = json.dumps(payload, separators=(",", ":"), sort_keys=True)
    wire = _encode_resp2_publish(channel, body)
    try:
        return asyncio.run(
            _publish_resp2_once(wire, host=eff_host, port=eff_port, timeout_s=timeout_s)
        )
    except (OSError, RuntimeError, TimeoutError):
        return False


async def listen_valkey_terminal_feed_events(
    on_event: Callable[[str], None],
    *,
    host: str | None = None,
    port: int | None = None,
    channel: str = TERMINAL_FEED_VALKEY_CHANNEL,
    connect_timeout_s: float = 0.15,
) -> bool:
    """Subscribe to Valkey ``noesis:terminal:feed_events`` over stdlib asyncio TCP (fail-open).

    Returns ``False`` immediately if Valkey is unreachable so callers fall back cleanly
    to local file-stat + in-process event watching.
    """
    eff_host = (host or os.environ.get("TIER0_VALKEY_HOST", _VALKEY_DEFAULT_HOST)).strip()
    if port is not None:
        eff_port = int(port)
    else:
        raw_port = os.environ.get("TIER0_VALKEY_PORT", str(_VALKEY_DEFAULT_PORT)).strip()
        try:
            eff_port = int(raw_port)
        except ValueError:
            eff_port = _VALKEY_DEFAULT_PORT
    if eff_port in _VALKEY_FORBIDDEN_PORTS or eff_port <= 0:
        return False
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(eff_host, eff_port), timeout=connect_timeout_s
        )
        ch_bytes = channel.encode("utf-8")
        sub_cmd = (
            b"*2\r\n$9\r\nSUBSCRIBE\r\n$"
            + str(len(ch_bytes)).encode("ascii")
            + b"\r\n"
            + ch_bytes
            + b"\r\n"
        )
        writer.write(sub_cmd)
        await asyncio.wait_for(writer.drain(), timeout=connect_timeout_s)
        while True:
            line = await reader.readline()
            if not line:
                return False
            if line.startswith((b"message", b"{")) or b"noesis:terminal:feed_events" in line:
                on_event(line.decode("utf-8", errors="ignore").strip())
    except (OSError, TimeoutError):
        return False
    finally:
        if writer is not None:
            writer.close()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.05)


INTRADAY_INTERVAL_SECONDS: Final[dict[str, int]] = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "1h": 3600,
}
ALLOWED_DATA_FEEDS: Final[frozenset[str]] = frozenset({"sip", "iex", "boats", "otc"})
ALLOWED_INTRADAY_FINALITY_SOURCES: Final[frozenset[str]] = frozenset(
    {
        "alpaca_stream_closed_bar",
        "alpaca_historical_bars_closed",
        "alpaca_bars_closed",
    }
)
ALLOWED_DAILY_FINALITY_SOURCES: Final[frozenset[str]] = frozenset(
    {
        "alpaca_snapshot_previous_daily_bar",
        "alpaca_daily_bar_closed",
    }
)
TRADE_SYNTHESIZED_FINALITY_SOURCE: Final[str] = "trade_synthesized_unattested"
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
_MAX_SOURCE_REF_CHARS: Final[int] = 128
# Closed-bar emission caps per interval: 1m keeps 120 bars (two full hours) so a consumer can
# always roll up a CLOSED 1h from 1m; coarser intervals stay bounded.
DEFAULT_MAX_EMITTED_BARS_BY_INTERVAL: Final[dict[str, int]] = {
    "1m": 120,
    "5m": 48,
    "15m": 32,
    "1h": 30,
}
DEFAULT_MAX_EMITTED_BARS_FALLBACK: Final[int] = 30


@lru_cache(maxsize=1)
def _get_xnys_calendar() -> Any:
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS")


@lru_cache(maxsize=2048)
def _resolve_xnys_session_close_utc(session_date: date) -> datetime | None:
    """Return the authoritative XNYS regular/early-close UTC timestamp, or None on non-sessions."""
    cal = _get_xnys_calendar()
    try:
        if not (cal.first_session.date() <= session_date <= cal.last_session.date()):
            return None
        iso = session_date.isoformat()
        if not cal.is_session(iso):
            return None
        return cal.session_close(iso).to_pydatetime().astimezone(UTC)
    except Exception:
        return None


def resolve_terminal_manifest_dir(
    manifest_dir: Path | None = None,
    *,
    plane: str | None = None,
) -> Path:
    """Single canonical plane & storage resolver shared across REST, MCP, and the publisher.

    Resolution contract:
    - Explicit ``manifest_dir`` always wins.
    - When ``plane`` (or ``TIER0_TERMINAL_PLANE``) is explicitly ``"live"``:
      ``TIER0_LIVE_MANIFEST_DIR`` -> ``TIER0_DATA_ROOT/live/manifests``
      -> ``~/sota-data/live/manifests``.
    - Default (paper / standard) plane:
      ``TIER0_MANIFEST_DIR`` -> ``TIER0_DATA_ROOT/manifests``
      -> native ext4 ``~/sota-data/manifests``.
    """
    if manifest_dir is not None and str(manifest_dir).strip():
        return Path(manifest_dir)
    raw_plane = plane if plane is not None else os.environ.get("TIER0_TERMINAL_PLANE", "")
    eff_plane = raw_plane.strip().lower()
    if eff_plane == "live":
        env_live_dir = os.environ.get("TIER0_LIVE_MANIFEST_DIR", "").strip()
        if env_live_dir:
            return Path(env_live_dir)
        env_data_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
        if env_data_root:
            return Path(env_data_root) / "live" / "manifests"
        return Path.home() / "sota-data" / "live" / "manifests"
    env_manifest_dir = os.environ.get("TIER0_MANIFEST_DIR", "").strip()
    if env_manifest_dir:
        return Path(env_manifest_dir)
    env_data_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if env_data_root:
        return Path(env_data_root) / "manifests"
    return Path.home() / "sota-data" / "manifests"


def resolve_terminal_feed_manifest_path(
    manifest_dir: Path | None = None,
    *,
    plane: str | None = None,
) -> Path:
    """Resolve the dedicated ext4 terminal feed state manifest path via the unified contract."""
    return (
        resolve_terminal_manifest_dir(manifest_dir, plane=plane) / TERMINAL_FEED_MANIFEST_FILENAME
    )


def _assert_native_operational_terminal_path(
    target: Path,
    *,
    operation: str,
    mountinfo_path: Path | None = None,
) -> Path:
    """Fail closed unless ``target`` resolves to an allowed native operational filesystem."""
    if os.name == "nt":
        return target
    from tier0_sota.live.workflow_manifest import validate_operational_data_root_filesystem

    expanded = target.expanduser()
    parent_target = expanded.parent
    parent_report = validate_operational_data_root_filesystem(
        parent_target,
        mountinfo_path=mountinfo_path,
    )
    if not parent_report.get("ok"):
        reason = str(parent_report.get("reason") or "non_native_operational_filesystem")
        resolved = str(parent_report.get("resolved_path") or parent_target)
        raise PermissionError(
            f"Refused active terminal snapshot {operation} on non-native operational "
            f"filesystem parent ({reason}): {resolved}"
        )

    report = validate_operational_data_root_filesystem(
        expanded,
        mountinfo_path=mountinfo_path,
    )
    if not report.get("ok"):
        reason = str(report.get("reason") or "non_native_operational_filesystem")
        resolved = str(report.get("resolved_path") or expanded)
        raise PermissionError(
            f"Refused active terminal snapshot {operation} on non-native operational "
            f"filesystem ({reason}): {resolved}"
        )
    resolved_target = Path(str(report.get("resolved_path") or expanded.resolve(strict=False)))
    dest_parent_report = validate_operational_data_root_filesystem(
        resolved_target.parent,
        mountinfo_path=mountinfo_path,
    )
    if not dest_parent_report.get("ok"):
        reason = str(dest_parent_report.get("reason") or "non_native_operational_filesystem")
        resolved = str(dest_parent_report.get("resolved_path") or resolved_target.parent)
        raise PermissionError(
            f"Refused active terminal snapshot {operation} on non-native operational "
            f"filesystem destination parent ({reason}): {resolved}"
        )
    return resolved_target


def _atomic_write_json_ordered(
    path: Path,
    payload: Mapping[str, Any],
    *,
    write_seq: int | None = None,
    order_ts_ns: int | None = None,
) -> tuple[Path, bool]:
    """Atomically write JSON via an isolated temporary file with per-destination ordering.

    Returns ``(path, committed)`` where ``committed`` is ``False`` when a newer snapshot
    has already committed to ``path`` (preventing an older slow writer from overwriting it).
    """
    seq = int(write_seq) if write_seq is not None else _next_publish_seq()
    ts_key = int(order_ts_ns) if order_ts_ns is not None else 0
    version_key = (ts_key, seq)
    resolved = path.resolve(strict=False)
    resolved.parent.mkdir(parents=True, exist_ok=True)

    # Serialize and stage into a unique isolated temporary file BEFORE acquiring the commit lock.
    serialized = json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(resolved.parent),
            prefix=f".{resolved.name}.{os.getpid()}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())

        dest_lock = _get_destination_lock(resolved)
        with dest_lock:
            committed = _DEST_COMMITTED_STATE.get(resolved)
            cur_stat = _stat_triple(resolved)
            if committed is not None:
                last_ver, last_stat = committed
                if cur_stat is None or cur_stat != last_stat:
                    # Target was removed or replaced externally; reset tracked baseline.
                    _DEST_COMMITTED_STATE.pop(resolved, None)
                elif version_key < last_ver:
                    return resolved, False
            os.replace(tmp_path, resolved)
            tmp_path = None
            new_stat = _stat_triple(resolved)
            if new_stat is not None:
                _DEST_COMMITTED_STATE[resolved] = (version_key, new_stat)
            return resolved, True
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink()


def _atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
    *,
    write_seq: int | None = None,
    order_ts_ns: int | None = None,
) -> Path:
    written, _ = _atomic_write_json_ordered(
        path,
        payload,
        write_seq=write_seq,
        order_ts_ns=order_ts_ns,
    )
    return written


def _parse_utc_instant(raw: Any) -> datetime | None:
    if isinstance(raw, datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=UTC)
        return raw.astimezone(UTC)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            return None
        # Distinguish ns vs ms vs seconds
        if val >= 1e16:
            return datetime.fromtimestamp(val / 1_000_000_000.0, tz=UTC)
        if val >= 1e12:
            return datetime.fromtimestamp(val / 1_000.0, tz=UTC)
        return datetime.fromtimestamp(val, tz=UTC)
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    return None


def _parse_date(raw: Any) -> date | None:
    if isinstance(raw, datetime):
        return raw.astimezone(_NY_TZ).date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        text = raw.strip()[:10]
        if len(text) == 10:
            try:
                return date.fromisoformat(text)
            except ValueError:
                return None
    return None


def _safe_float(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _attr_or_key(obj: Any, key: str, short: str | None = None) -> Any:
    if isinstance(obj, Mapping):
        if key in obj:
            return obj.get(key)
        if short is not None and short in obj:
            return obj.get(short)
        return None
    val = getattr(obj, key, None)
    if val is None and short is not None:
        val = getattr(obj, short, None)
    return val


def _format_source_ref(source: str, symbol: str, interval: str, close_iso: str) -> str:
    ref = f"{source}:{symbol}:{interval}:{close_iso}"
    return ref[:_MAX_SOURCE_REF_CHARS]


def _normalize_feed_name(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(getattr(raw, "value", raw)).strip().lower()
    return text or None


def _resolve_max_emitted_bars(max_emitted_bars: int | Mapping[str, int] | None) -> dict[str, int]:
    """Resolve the per-interval closed-bar emission caps; reject non-positive caps."""
    caps = dict(DEFAULT_MAX_EMITTED_BARS_BY_INTERVAL)
    if max_emitted_bars is None:
        overrides: Mapping[str, int] = {}
    elif isinstance(max_emitted_bars, Mapping):
        overrides = max_emitted_bars
    else:
        overrides = dict.fromkeys(INTRADAY_TIMEFRAME_SLOTS, max_emitted_bars)
    for iv, cap in overrides.items():
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError(f"max_emitted_bars must be >= 1, got {cap!r} for {iv!r}")
        caps[str(iv)] = cap
    for iv in INTRADAY_TIMEFRAME_SLOTS:
        caps.setdefault(iv, DEFAULT_MAX_EMITTED_BARS_FALLBACK)
    return caps


def build_symbol_clocks_and_closed_bars_snapshot(
    *,
    bars: Mapping[tuple[str, str], Mapping[int, Mapping[str, Any]]],
    quotes: Mapping[str, Mapping[str, Any]],
    last_feed_event: Mapping[Any, datetime],
    last_trade_utc: Mapping[str, str],
    last_quote_utc: Mapping[str, str],
    last_bar_utc: Mapping[str, str],
    symbol_feed: Mapping[str, str],
    revising_slots: Mapping[tuple[str, str], Mapping[str, Any]],
    interval_ns_map: Mapping[str, int],
    as_of_utc: str | None = None,
    subscribed_symbols: Sequence[str] | None = None,
    revising_buckets: Mapping[tuple[str, str, int], Mapping[str, Any]] | None = None,
    provider_bars: Mapping[tuple[str, str], Mapping[int, Mapping[str, Any]]] | None = None,
    max_emitted_bars: int | Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Assemble per-symbol clocks, closed grid-aligned bars, and revision state from a buffer.

    ``max_emitted_bars`` caps the most recent closed bars emitted per ``(symbol, interval)``:
    ``None`` uses :data:`DEFAULT_MAX_EMITTED_BARS_BY_INTERVAL` (``1m`` keeps >= 120 bars so
    consumers can roll up a full closed ``1h``), an ``int`` applies one cap to every interval,
    and a mapping overrides per interval (unlisted intervals fall back to the default).
    """
    caps_by_iv = _resolve_max_emitted_bars(max_emitted_bars)
    cutoff_dt = _parse_utc_instant(as_of_utc) if as_of_utc is not None else None
    cutoff_ns = int(cutoff_dt.timestamp() * 1_000_000_000) if cutoff_dt is not None else None
    sub_set = {str(s).strip().upper() for s in (subscribed_symbols or ()) if str(s or "").strip()}
    rev_buckets_map = revising_buckets or {}
    closed_source_bars = provider_bars if provider_bars is not None else bars
    all_syms = sorted(
        {sym for sym, _ in bars}
        | {sym for sym, _ in closed_source_bars}
        | {sym for sym, _, _ in rev_buckets_map}
        | set(quotes)
        | set(last_trade_utc)
        | set(last_bar_utc)
        | set(last_quote_utc)
        | sub_set
    )
    symbols_out: dict[str, dict[str, Any]] = {}
    for sym in all_syms:
        closed_bars: dict[str, list[dict[str, Any]]] = {}
        revising_out: dict[str, dict[str, Any]] = {}
        revising_buckets_out: dict[str, list[dict[str, Any]]] = {}
        feeds_seen: set[str] = set()
        sym_feed_norm = _normalize_feed_name(symbol_feed.get(sym))
        for iv in INTRADAY_TIMEFRAME_SLOTS:
            iv_ns = int(interval_ns_map[iv])
            if provider_bars is not None:
                for prov_rec in bars.get((sym, iv), {}).values():
                    prov_feed = _normalize_feed_name(prov_rec.get("feed"))
                    if prov_feed is not None:
                        feeds_seen.add(prov_feed)
            buckets = closed_source_bars.get((sym, iv), {})
            iv_rev_list = sorted(
                (
                    dict(info)
                    for (r_sym, r_iv, _), info in rev_buckets_map.items()
                    if r_sym == sym and r_iv == iv
                ),
                key=lambda item: int(item.get("bucket_start_ns") or 0),
            )
            revising_bucket_starts = {
                int(item["bucket_start_ns"])
                for item in iv_rev_list
                if item.get("bucket_start_ns") is not None
            }
            iv_list: list[dict[str, Any]] = []
            for bucket_ns in sorted(buckets):
                close_ns = int(bucket_ns) + iv_ns
                if cutoff_ns is not None and close_ns > cutoff_ns:
                    continue
                rec = buckets[bucket_ns]
                bar_feed = _normalize_feed_name(rec.get("feed"))
                if bar_feed is not None:
                    feeds_seen.add(bar_feed)
                raw_fs = rec.get("finality_source")
                finality_source = (
                    str(raw_fs).strip()
                    if raw_fs is not None and str(raw_fs).strip()
                    else TRADE_SYNTHESIZED_FINALITY_SOURCE
                )
                # Never emit trade-synthesized, revising, or unallowlisted buckets as closed
                if (
                    bool(rec.get("is_trade_synthesized", False))
                    or bool(rec.get("is_updated", False))
                    or int(bucket_ns) in revising_bucket_starts
                    or finality_source not in ALLOWED_INTRADAY_FINALITY_SOURCES
                ):
                    continue
                vol_f = float(rec["volume"])
                vwap = float(rec["_pv"] / vol_f) if vol_f > 0.0 else None
                iv_list.append(
                    {
                        "symbol": sym,
                        "feed": bar_feed,
                        "bucket_start_ns": int(bucket_ns),
                        "bar_open_utc": datetime.fromtimestamp(
                            bucket_ns / 1_000_000_000, tz=UTC
                        ).isoformat(),
                        "bar_close_utc": datetime.fromtimestamp(
                            close_ns / 1_000_000_000, tz=UTC
                        ).isoformat(),
                        "open": float(rec["open"]),
                        "high": float(rec["high"]),
                        "low": float(rec["low"]),
                        "close": float(rec["close"]),
                        "volume": vol_f,
                        "vwap": vwap,
                        "trade_count": int(rec["trade_count"]),
                        "revision_count": int(rec.get("revision_count", 0)),
                        "is_updated": False,
                        "finality_source": finality_source,
                    }
                )
            if iv_list:
                iv_list.sort(key=lambda item: int(item["bucket_start_ns"]))
                closed_bars[iv] = iv_list[-caps_by_iv[iv] :]
            if iv_rev_list:
                revising_buckets_out[iv] = iv_rev_list
                latest_rev = iv_rev_list[-1]
                revising_out[iv] = {
                    **latest_rev,
                    "is_revising": True,
                    "revising_buckets": iv_rev_list,
                }
            else:
                rev_rec = revising_slots.get((sym, iv))
                if rev_rec is not None:
                    revising_out[iv] = dict(rev_rec)
                    rb = rev_rec.get("revising_buckets")
                    if isinstance(rb, Sequence) and not isinstance(rb, (str, bytes)):
                        revising_buckets_out[iv] = [dict(x) for x in rb if isinstance(x, Mapping)]
        if sym_feed_norm is not None:
            feeds_seen.add(sym_feed_norm)
        q = quotes.get(sym)
        symbols_out[sym] = {
            "symbol": sym,
            "subscribed": sym in sub_set,
            "feed": symbol_feed.get(sym),
            "feeds_seen": sorted(feeds_seen),
            "last_trade_utc": last_trade_utc.get(sym),
            "last_quote_utc": last_quote_utc.get(sym),
            "last_bar_utc": last_bar_utc.get(sym),
            "quote": dict(q) if q is not None else None,
            "closed_bars": closed_bars,
            "revising_slots": revising_out,
            "revising_buckets": revising_buckets_out,
        }
    return {
        "subscribed_symbols": sorted(sub_set),
        "feed_last_event_utc": {
            getattr(feed, "value", str(feed)): dt.isoformat()
            for feed, dt in last_feed_event.items()
        },
        "symbols": symbols_out,
    }


def publish_terminal_feed_snapshot(
    snapshot: Mapping[str, Any],
    *,
    manifest_dir: Path | None = None,
    output_path: Path | None = None,
    as_of_utc: str | None = None,
    session: str | None = None,
    status: str | None = None,
    subscribed_symbols: Sequence[str] | None = None,
    emit_valkey: bool | None = None,
    valkey_host: str | None = None,
    valkey_port: int | None = None,
    plane: str | None = None,
    publish_seq: int | None = None,
) -> Path:
    """Atomically publish the dedicated terminal feed state manifest from a buffer snapshot."""
    seq = int(publish_seq) if publish_seq is not None else _next_publish_seq()
    target = output_path or resolve_terminal_feed_manifest_path(manifest_dir, plane=plane)
    target = _assert_native_operational_terminal_path(target, operation="publish")
    pub_iso = as_of_utc or datetime.now(UTC).isoformat()
    pub_dt = _parse_utc_instant(pub_iso)
    pub_ts_ns = int(pub_dt.timestamp() * 1_000_000_000) if pub_dt is not None else 0
    sub_set = sorted(
        {
            str(s).strip().upper()
            for s in (subscribed_symbols or snapshot.get("subscribed_symbols") or [])
            if str(s).strip()
        }
    )
    raw_symbols = snapshot.get("symbols")
    symbols_out: dict[str, dict[str, Any]] = {}
    if isinstance(raw_symbols, Mapping):
        for raw_sym, rec in sorted(raw_symbols.items()):
            sym = str(raw_sym).strip().upper()
            if not sym or not isinstance(rec, Mapping):
                continue
            symbols_out[sym] = {
                "symbol": sym,
                "subscribed": bool(rec.get("subscribed", sym in sub_set)),
                "feed": rec.get("feed"),
                "feeds_seen": (
                    [str(f) for f in rec["feeds_seen"] if str(f).strip()]
                    if isinstance(rec.get("feeds_seen"), Sequence)
                    and not isinstance(rec.get("feeds_seen"), (str, bytes))
                    else ([] if not rec.get("feed") else [str(rec.get("feed"))])
                ),
                "last_trade_utc": rec.get("last_trade_utc"),
                "last_quote_utc": rec.get("last_quote_utc"),
                "last_bar_utc": rec.get("last_bar_utc"),
                "quote": dict(rec["quote"]) if isinstance(rec.get("quote"), Mapping) else None,
                "closed_bars": (
                    {
                        str(iv): [dict(b) for b in bars if isinstance(b, Mapping)]
                        for iv, bars in rec["closed_bars"].items()
                        if isinstance(bars, Sequence) and not isinstance(bars, (str, bytes))
                    }
                    if isinstance(rec.get("closed_bars"), Mapping)
                    else {}
                ),
                "revising_slots": (
                    {
                        str(iv): dict(info)
                        for iv, info in rec["revising_slots"].items()
                        if isinstance(info, Mapping)
                    }
                    if isinstance(rec.get("revising_slots"), Mapping)
                    else {}
                ),
                "revising_buckets": (
                    {
                        str(iv): [dict(x) for x in items if isinstance(x, Mapping)]
                        for iv, items in rec["revising_buckets"].items()
                        if isinstance(items, Sequence) and not isinstance(items, (str, bytes))
                    }
                    if isinstance(rec.get("revising_buckets"), Mapping)
                    else {}
                ),
            }
    payload: dict[str, Any] = {
        "schema_version": TERMINAL_FEED_MANIFEST_SCHEMA,
        "published_at_utc": pub_iso,
        "publish_seq": seq,
        "session": session,
        "status": status,
        "read_only": True,
        "live_execution_enabled": False,
        "subscribed_symbols": sub_set,
        "feed_last_event_utc": (
            dict(snapshot["feed_last_event_utc"])
            if isinstance(snapshot.get("feed_last_event_utc"), Mapping)
            else {}
        ),
        "symbols_count": len(symbols_out),
        "symbols": symbols_out,
    }
    written, committed = _atomic_write_json_ordered(
        target,
        payload,
        write_seq=seq,
        order_ts_ns=pub_ts_ns,
    )
    if not committed:
        return written
    notify_terminal_feed_updated(written)
    should_emit_valkey = (
        emit_valkey
        if emit_valkey is not None
        else (
            valkey_port is not None
            or (
                not os.environ.get("PYTEST_CURRENT_TEST")
                and os.environ.get("TIER0_VALKEY_ENABLED", "1").strip().lower()
                not in {"0", "false", "no", "off"}
            )
        )
    )
    if should_emit_valkey:
        publish_terminal_feed_valkey_event(
            {
                "event": "terminal_feed_updated",
                "manifest_path": str(written.resolve()),
                "published_at_utc": pub_iso,
                "session": session,
                "status": status,
                "symbols_count": len(symbols_out),
            },
            host=valkey_host,
            port=valkey_port,
        )
    return written


def load_terminal_feed_snapshot(
    manifest_dir: Path | None = None,
    *,
    path: Path | None = None,
) -> dict[str, Any] | None:
    """Read the dedicated terminal feed state manifest if present and valid JSON."""
    target = path or resolve_terminal_feed_manifest_path(manifest_dir)
    target = _assert_native_operational_terminal_path(target, operation="read")
    if not target.is_file():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _normalize_bar_record(
    bar: Any,
    *,
    interval_secs: int,
    as_of_dt: datetime,
    default_source: str | None,
    expected_symbol: str | None = None,
    require_explicit_finality: bool = False,
    default_feed: str | None = None,
) -> dict[str, Any] | None:
    """Normalize one bar object/dict into a strictly closed grid-aligned bar record or None."""
    # Strict case-insensitive symbol match when symbol is present on the bar
    raw_sym = _attr_or_key(bar, "symbol", "S")
    bar_sym = str(raw_sym).strip().upper() if raw_sym is not None and str(raw_sym).strip() else None
    if expected_symbol and bar_sym is not None and bar_sym != expected_symbol.strip().upper():
        return None

    # Explicit feed allowlist enforcement
    raw_feed = _normalize_feed_name(_attr_or_key(bar, "feed"))
    eff_feed = raw_feed if raw_feed is not None else _normalize_feed_name(default_feed)
    if eff_feed is not None and eff_feed not in ALLOWED_DATA_FEEDS:
        return None

    # Reject trade-synthesized, actively updating, or unallowlisted finality sources
    if bool(_attr_or_key(bar, "is_trade_synthesized")) or bool(_attr_or_key(bar, "is_updated")):
        return None
    raw_fs = _attr_or_key(bar, "finality_source")
    raw_fs_str = str(raw_fs).strip() if raw_fs is not None and str(raw_fs).strip() else None
    if require_explicit_finality and raw_fs_str is None:
        return None
    finality_source = (
        raw_fs_str
        if raw_fs_str is not None
        else (str(default_source).strip() if default_source else "")
    )
    if finality_source not in ALLOWED_INTRADAY_FINALITY_SOURCES:
        return None

    close_raw = _attr_or_key(bar, "bar_close_utc")
    open_raw = _attr_or_key(bar, "bar_open_utc")
    if open_raw is None:
        open_raw = (
            _attr_or_key(bar, "timestamp", "t")
            or _attr_or_key(bar, "timestamp_ns", "t_ns")
            or _attr_or_key(bar, "time")
        )
    open_dt = _parse_utc_instant(open_raw)
    close_dt = _parse_utc_instant(close_raw)
    if close_dt is None and open_dt is not None:
        close_dt = open_dt + timedelta(seconds=interval_secs)
    if open_dt is None and close_dt is not None:
        open_dt = close_dt - timedelta(seconds=interval_secs)
    if open_dt is None or close_dt is None:
        return None
    if close_dt.microsecond != 0 or int(close_dt.timestamp()) % interval_secs != 0:
        return None
    if close_dt > as_of_dt:
        return None
    cl = _safe_float(_attr_or_key(bar, "close", "c"))
    if cl is None or cl <= 0.0:
        return None
    op = _safe_float(_attr_or_key(bar, "open", "o"))
    hi = _safe_float(_attr_or_key(bar, "high", "h"))
    lo = _safe_float(_attr_or_key(bar, "low", "l"))
    vol = _safe_float(_attr_or_key(bar, "volume", "v"))
    vwap = _safe_float(_attr_or_key(bar, "vwap", "vw"))
    tc = _safe_float(_attr_or_key(bar, "trade_count", "n"))
    rev = _safe_float(_attr_or_key(bar, "revision_count"))
    eff_op = op if (op is not None and op > 0.0) else cl
    eff_hi = max(hi if (hi is not None and hi > 0.0) else cl, eff_op, cl)
    eff_lo = min(lo if (lo is not None and lo > 0.0) else cl, eff_op, cl)
    eff_vol = max(0.0, vol) if vol is not None else 0.0
    return {
        "symbol": expected_symbol.strip().upper() if expected_symbol else bar_sym,
        "feed": eff_feed,
        "bar_open_utc": open_dt.isoformat(),
        "bar_close_utc": close_dt.isoformat(),
        "open_s": int(open_dt.timestamp()),
        "close_s": int(close_dt.timestamp()),
        "open": eff_op,
        "high": eff_hi,
        "low": eff_lo,
        "close": cl,
        "volume": eff_vol,
        "vwap": vwap if (vwap is not None and vwap > 0.0) else None,
        "trade_count": max(0, int(tc)) if tc is not None else 0,
        "revision_count": max(0, int(rev)) if rev is not None else 0,
        "finality_source": finality_source,
    }


def _aggregate_1m_to_interval_checked(
    bars_1m: Sequence[Mapping[str, Any]],
    *,
    interval: str,
    as_of_dt: datetime,
    shortened_session_attestation: Mapping[int, int] | None = None,
) -> tuple[list[dict[str, Any]], set[int]]:
    """Aggregate contiguous single-feed 1m bars into closed higher-TF bars plus rejected opens."""
    iv_secs = INTRADAY_INTERVAL_SECONDS[interval]
    if interval == "1m":
        return [dict(b) for b in bars_1m], set()
    expected_slots = iv_secs // 60
    as_of_s = int(as_of_dt.timestamp())
    buckets: dict[int, dict[int, Mapping[str, Any]]] = {}
    for b in bars_1m:
        open_s = int(b["open_s"])
        bucket_open_s = (open_s // iv_secs) * iv_secs
        bucket_close_s = bucket_open_s + iv_secs
        if bucket_close_s > as_of_s:
            continue
        if (open_s - bucket_open_s) % 60 != 0 or open_s >= bucket_close_s:
            continue
        slot_map = buckets.setdefault(bucket_open_s, {})
        existing = slot_map.get(open_s)
        if existing is None or int(b.get("revision_count", 0)) >= int(
            existing.get("revision_count", 0)
        ):
            slot_map[open_s] = b

    out: list[dict[str, Any]] = []
    rejected_opens: set[int] = set()
    for bucket_open_s in sorted(buckets):
        slot_map = buckets[bucket_open_s]
        req_slots = expected_slots
        if (
            shortened_session_attestation is not None
            and bucket_open_s in shortened_session_attestation
        ):
            att_n = int(shortened_session_attestation[bucket_open_s])
            if 1 <= att_n <= expected_slots:
                req_slots = att_n
        expected_opens = {bucket_open_s + idx * 60 for idx in range(req_slots)}
        if len(slot_map) != req_slots or set(slot_map.keys()) != expected_opens:
            rejected_opens.add(bucket_open_s)
            continue

        members = [slot_map[k] for k in sorted(slot_map)]
        # Refuse blending mixed feeds (e.g., SIP + BOATS) or unallowlisted feeds into one bucket.
        distinct_feeds = {
            f for f in (_normalize_feed_name(m.get("feed")) for m in members) if f is not None
        }
        if any(f not in ALLOWED_DATA_FEEDS for f in distinct_feeds) or len(distinct_feeds) > 1:
            rejected_opens.add(bucket_open_s)
            continue

        # Refuse any member whose finality source is not explicitly allowlisted.
        if any(
            str(m.get("finality_source") or "").strip() not in ALLOWED_INTRADAY_FINALITY_SOURCES
            for m in members
        ):
            rejected_opens.add(bucket_open_s)
            continue

        bucket_close_s = bucket_open_s + iv_secs
        open_dt = datetime.fromtimestamp(bucket_open_s, tz=UTC)
        close_dt = datetime.fromtimestamp(bucket_close_s, tz=UTC)
        vol_sum = sum(float(m["volume"]) for m in members)
        pv_sum = 0.0
        for m in members:
            px = (
                float(m["vwap"])
                if m.get("vwap") is not None
                else (float(m["high"]) + float(m["low"]) + float(m["close"])) / 3.0
            )
            pv_sum += px * float(m["volume"])
        bucket_feed = next(iter(distinct_feeds)) if len(distinct_feeds) == 1 else None
        out.append(
            {
                "symbol": members[-1].get("symbol"),
                "feed": bucket_feed,
                "bar_open_utc": open_dt.isoformat(),
                "bar_close_utc": close_dt.isoformat(),
                "open_s": bucket_open_s,
                "close_s": bucket_close_s,
                "open": float(members[0]["open"]),
                "high": max(float(m["high"]) for m in members),
                "low": min(float(m["low"]) for m in members),
                "close": float(members[-1]["close"]),
                "volume": vol_sum,
                "vwap": (pv_sum / vol_sum) if vol_sum > 0.0 else None,
                "trade_count": sum(int(m.get("trade_count", 0)) for m in members),
                "revision_count": max(int(m.get("revision_count", 0)) for m in members),
                "constituent_1m_count": len(members),
                "finality_source": str(members[-1]["finality_source"]),
            }
        )
    return out, rejected_opens


def _aggregate_1m_to_interval(
    bars_1m: Sequence[Mapping[str, Any]],
    *,
    interval: str,
    as_of_dt: datetime,
    shortened_session_attestation: Mapping[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Aggregate strictly closed contiguous single-feed 1m bars into higher-TF bars."""
    aggregated, _ = _aggregate_1m_to_interval_checked(
        bars_1m,
        interval=interval,
        as_of_dt=as_of_dt,
        shortened_session_attestation=shortened_session_attestation,
    )
    return aggregated


def _compute_closed_bar_vote(closed_bars: Sequence[Mapping[str, Any]]) -> int:
    """Compute a deterministic directional vote (+1 / 0 / -1) strictly from closed bars."""
    if not closed_bars:
        return 0
    last = closed_bars[-1]
    last_close = float(last["close"])
    last_open = float(last["open"])
    if len(closed_bars) >= 3:
        ema = float(closed_bars[0]["close"])
        alpha = 2.0 / (min(5, len(closed_bars)) + 1.0)
        for item in closed_bars[1:]:
            ema = alpha * float(item["close"]) + (1.0 - alpha) * ema
        if last_close > ema and last_close >= last_open:
            return 1
        if last_close < ema and last_close <= last_open:
            return -1
        if last_close > ema:
            return 1
        if last_close < ema:
            return -1
    if last_close > last_open:
        return 1
    if last_close < last_open:
        return -1
    return 0


def _extract_revising_buckets_by_interval(
    feed_symbol_state: Mapping[str, Any],
) -> tuple[dict[str, list[tuple[int, int, int]]], dict[str, int]]:
    """Return (bucket_ranges_by_iv, legacy_slot_revising_rev_count) from feed_symbol_state."""
    ranges_by_iv: dict[str, list[tuple[int, int, int]]] = {
        iv: [] for iv in INTRADAY_TIMEFRAME_SLOTS
    }
    legacy_revising: dict[str, int] = {}

    def _add_entry(iv: str, entry: Mapping[str, Any]) -> bool:
        iv_secs = INTRADAY_INTERVAL_SECONDS[iv]
        rev_cnt = max(1, int(entry.get("revision_count") or 1))
        open_dt = _parse_utc_instant(entry.get("bar_open_utc") or entry.get("bucket_start_ns"))
        close_dt = _parse_utc_instant(entry.get("bar_close_utc"))
        if open_dt is None and close_dt is not None:
            open_dt = close_dt - timedelta(seconds=iv_secs)
        if close_dt is None and open_dt is not None:
            close_dt = open_dt + timedelta(seconds=iv_secs)
        if open_dt is None or close_dt is None:
            return False
        ranges_by_iv[iv].append((int(open_dt.timestamp()), int(close_dt.timestamp()), rev_cnt))
        return True

    raw_rb = feed_symbol_state.get("revising_buckets")
    if isinstance(raw_rb, Mapping):
        for iv in INTRADAY_TIMEFRAME_SLOTS:
            items = raw_rb.get(iv)
            if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
                for item in items:
                    if isinstance(item, Mapping) and item.get("is_revising", True) is not False:
                        _add_entry(iv, item)

    raw_rs = feed_symbol_state.get("revising_slots")
    if isinstance(raw_rs, Mapping):
        for iv in INTRADAY_TIMEFRAME_SLOTS:
            info = raw_rs.get(iv)
            if not isinstance(info, Mapping) or info.get("is_revising") is not True:
                continue
            nested = info.get("revising_buckets")
            added = False
            if isinstance(nested, Sequence) and not isinstance(nested, (str, bytes)):
                for item in nested:
                    if isinstance(item, Mapping):
                        added = _add_entry(iv, item) or added
            if not added:
                added = _add_entry(iv, info)
            if not added and not ranges_by_iv[iv]:
                legacy_revising[iv] = max(1, int(info.get("revision_count") or 1))

    return ranges_by_iv, legacy_revising


def build_attributable_mtf_bar_slots_for_symbol(
    *,
    symbol: str,
    scan_id: str,
    as_of_utc: str,
    bars_seq: Sequence[Any] | None = None,
    snap_meta_rec: Mapping[str, Any] | None = None,
    feed_symbol_state: Mapping[str, Any] | None = None,
    finality_source_intraday: str = "alpaca_historical_bars_closed",
    finality_source_daily: str = "alpaca_snapshot_previous_daily_bar",
    shortened_session_attestation: Mapping[str, Mapping[int, int]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Build attributable 1m/5m/15m/1h closed-bar slots + 1D prior_session_evidence for one symbol.

    Every slot is validated against ``ranking_contract.evaluate_bar_finality`` /
    ``evaluate_daily_bar_finality``. Missing, forming, revising, cross-symbol, mixed-feed,
    non-trading-day, or unattested data always stays honestly non-green.
    """
    sym = str(symbol or "").strip().upper()
    as_of_dt = _parse_utc_instant(as_of_utc)
    if not sym or as_of_dt is None:
        return {
            iv: {
                "interval": iv,
                "bar_state": BAR_STATE_UNAVAILABLE,
                "bar_complete": False,
                "reason": SOURCE_BAR_CLOSE_NOT_PUBLISHED,
            }
            for iv in INTRADAY_TIMEFRAME_SLOTS
        } | {
            DAILY_TIMEFRAME_SLOT: {
                "interval": DAILY_TIMEFRAME_SLOT,
                "prior_bar_state": BAR_STATE_UNAVAILABLE,
                "current_bar_state": BAR_STATE_UNAVAILABLE,
                "reason": DEPENDS_ON_1M_UNAVAILABLE,
            }
        }

    as_of_s = int(as_of_dt.timestamp())
    valid_intraday_default = (
        finality_source_intraday
        if finality_source_intraday in ALLOWED_INTRADAY_FINALITY_SOURCES
        else None
    )

    # Merge normalized closed 1m bars from REST bars_seq and WS feed_symbol_state.
    # Quant 400 contract: bare unattested bars never establish producer finality; every bar
    # must carry an explicit allowlisted finality_source from an attested producer.
    bars_1m_by_close: dict[int, dict[str, Any]] = {}
    if bars_seq and valid_intraday_default is not None:
        for b in bars_seq:
            norm = _normalize_bar_record(
                b,
                interval_secs=60,
                as_of_dt=as_of_dt,
                default_source=None,
                expected_symbol=sym,
                require_explicit_finality=True,
            )
            if norm is not None:
                bars_1m_by_close[int(norm["close_s"])] = norm

    feed_closed_by_iv: dict[str, list[dict[str, Any]]] = {}
    revising_ranges_by_iv: dict[str, list[tuple[int, int, int]]] = {
        iv: [] for iv in INTRADAY_TIMEFRAME_SLOTS
    }
    legacy_revising: dict[str, int] = {}

    if isinstance(feed_symbol_state, Mapping):
        fs_sym_raw = feed_symbol_state.get("symbol")
        fs_sym = (
            str(fs_sym_raw).strip().upper()
            if fs_sym_raw is not None and str(fs_sym_raw).strip()
            else None
        )
        fs_feed = _normalize_feed_name(feed_symbol_state.get("feed"))
        fs_feeds_seen = feed_symbol_state.get("feeds_seen")
        fs_feeds_seen_list = (
            [nf for nf in (_normalize_feed_name(f) for f in fs_feeds_seen) if nf is not None]
            if isinstance(fs_feeds_seen, Sequence) and not isinstance(fs_feeds_seen, (str, bytes))
            else []
        )
        feed_state_valid = (
            (fs_sym is None or fs_sym == sym)
            and (fs_feed is None or fs_feed in ALLOWED_DATA_FEEDS)
            and all(f in ALLOWED_DATA_FEEDS for f in fs_feeds_seen_list)
        )
        if feed_state_valid:
            revising_ranges_by_iv, legacy_revising = _extract_revising_buckets_by_interval(
                feed_symbol_state
            )
            default_bar_feed = fs_feed if len(set(fs_feeds_seen_list)) <= 1 else None
            raw_closed = feed_symbol_state.get("closed_bars")
            if isinstance(raw_closed, Mapping):
                for iv in INTRADAY_TIMEFRAME_SLOTS:
                    iv_secs = INTRADAY_INTERVAL_SECONDS[iv]
                    raw_list = raw_closed.get(iv)
                    if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
                        continue
                    norm_list: list[dict[str, Any]] = []
                    for item in raw_list:
                        norm = _normalize_bar_record(
                            item,
                            interval_secs=iv_secs,
                            as_of_dt=as_of_dt,
                            default_source=None,
                            expected_symbol=sym,
                            require_explicit_finality=True,
                            default_feed=default_bar_feed,
                        )
                        if norm is not None:
                            norm_list.append(norm)
                            if iv == "1m":
                                existing = bars_1m_by_close.get(int(norm["close_s"]))
                                if existing is None or int(norm["revision_count"]) >= int(
                                    existing["revision_count"]
                                ):
                                    bars_1m_by_close[int(norm["close_s"])] = norm
                    if norm_list:
                        feed_closed_by_iv[iv] = sorted(norm_list, key=lambda x: int(x["close_s"]))

    sorted_1m = [bars_1m_by_close[k] for k in sorted(bars_1m_by_close)]
    slots: dict[str, dict[str, Any]] = {}
    latest_1m_close_price: float | None = None
    latest_1m_close_iso: str | None = None

    rev_1m_ranges = revising_ranges_by_iv.get("1m", [])

    for iv in INTRADAY_TIMEFRAME_SLOTS:
        iv_secs = INTRADAY_INTERVAL_SECONDS[iv]
        if iv in legacy_revising:
            slots[iv] = {
                "interval": iv,
                "bar_state": BAR_STATE_FORMING,
                "bar_complete": False,
                "revision_count": legacy_revising[iv],
                "reason": SOURCE_BAR_FORMING,
            }
            continue

        # Bucket-scoped revision map: direct iv revisions + constituent 1m revisions enclosing iv.
        enclosing_revising_opens: dict[int, int] = {}
        for r_open_s, _r_close_s, r_cnt in revising_ranges_by_iv.get(iv, []):
            if r_open_s <= as_of_s:
                prev = enclosing_revising_opens.get(r_open_s, 0)
                enclosing_revising_opens[r_open_s] = max(prev, r_cnt)
        if iv != "1m":
            for r_open_s, _r_close_s, r_cnt in rev_1m_ranges:
                enclosing_open_s = (r_open_s // iv_secs) * iv_secs
                if enclosing_open_s + iv_secs <= as_of_s:
                    prev = enclosing_revising_opens.get(enclosing_open_s, 0)
                    enclosing_revising_opens[enclosing_open_s] = max(prev, r_cnt)

        iv_att = (
            shortened_session_attestation.get(iv)
            if isinstance(shortened_session_attestation, Mapping)
            else None
        )
        agg_list, rejected_opens = _aggregate_1m_to_interval_checked(
            sorted_1m,
            interval=iv,
            as_of_dt=as_of_dt,
            shortened_session_attestation=iv_att,
        )
        iv_bars_map: dict[int, dict[str, Any]] = {}
        for agg in agg_list:
            if int(agg["open_s"]) in enclosing_revising_opens:
                continue
            iv_bars_map[int(agg["close_s"])] = agg
        for direct in feed_closed_by_iv.get(iv, ()):
            if int(direct["open_s"]) in enclosing_revising_opens:
                continue
            existing = iv_bars_map.get(int(direct["close_s"]))
            if existing is None or int(direct["revision_count"]) >= int(existing["revision_count"]):
                iv_bars_map[int(direct["close_s"])] = direct

        closed_series = [iv_bars_map[k] for k in sorted(iv_bars_map)]
        latest_closed_open_s = int(closed_series[-1]["open_s"]) if closed_series else None
        latest_rev_open_s = max(enclosing_revising_opens) if enclosing_revising_opens else None

        # If the latest bucket for iv is revising (directly or via constituent 1m), slot is FORMING.
        if latest_rev_open_s is not None and (
            latest_closed_open_s is None or latest_rev_open_s >= latest_closed_open_s
        ):
            slots[iv] = {
                "interval": iv,
                "bar_state": BAR_STATE_FORMING,
                "bar_complete": False,
                "revision_count": enclosing_revising_opens[latest_rev_open_s],
                "reason": SOURCE_BAR_FORMING,
            }
            continue

        # If the latest completed higher-TF bucket failed completeness or mixed-feed validation,
        # refuse falling back to an earlier bucket and keep the slot UNAVAILABLE.
        latest_rejected_open_s = max(rejected_opens) if rejected_opens else None
        if latest_rejected_open_s is not None and (
            latest_closed_open_s is None or latest_rejected_open_s > latest_closed_open_s
        ):
            slots[iv] = {
                "interval": iv,
                "bar_state": BAR_STATE_UNAVAILABLE,
                "bar_complete": False,
                "reason": SOURCE_BAR_CLOSE_NOT_PUBLISHED,
            }
            continue

        if not closed_series:
            slots[iv] = {
                "interval": iv,
                "bar_state": BAR_STATE_UNAVAILABLE,
                "bar_complete": False,
                "reason": SOURCE_BAR_CLOSE_NOT_PUBLISHED,
            }
            continue

        latest = closed_series[-1]
        close_iso = str(latest["bar_close_utc"])
        vote = _compute_closed_bar_vote(closed_series)
        eff_source = str(latest["finality_source"])
        source_ref = _format_source_ref(eff_source, sym, iv, close_iso)
        slot_record: dict[str, Any] = {
            "interval": iv,
            "bar_state": BAR_STATE_CLOSED,
            "bar_complete": True,
            "bar_close_utc": close_iso,
            "source_bar_close_utc": close_iso,
            "vote": vote,
            "source_vote": vote,
            "source_ref": source_ref,
            "revision_count": int(latest.get("revision_count") or 0),
            "constituent_1m_count": latest.get("constituent_1m_count"),
            "producer_finality": {
                "attested": True,
                "finality_source": eff_source,
                "symbol": sym,
                "interval": iv,
                "bar_close_utc": close_iso,
                "scan_id": scan_id,
                "source_ref": source_ref,
            },
        }
        slots[iv] = slot_record
        if iv == "1m":
            latest_1m_close_price = float(latest["close"])
            latest_1m_close_iso = close_iso

    # Verify 1m through ranking_contract before deciding 1D.
    decided_1m = evaluate_bar_finality(
        slots["1m"],
        expected_symbol=sym,
        expected_interval="1m",
        expected_scan_id=scan_id,
        as_of_utc=as_of_utc,
    )

    # Build 1D slot from prior_session_evidence in snap_meta_rec.
    meta: Mapping[str, Any] = snap_meta_rec if isinstance(snap_meta_rec, Mapping) else {}
    meta_sym_raw = meta.get("symbol")
    meta_sym = (
        str(meta_sym_raw).strip().upper()
        if meta_sym_raw is not None and str(meta_sym_raw).strip()
        else None
    )
    meta_feed = _normalize_feed_name(meta.get("feed"))
    if (
        (meta_sym is not None and meta_sym != sym)
        or (meta_feed is not None and meta_feed not in ALLOWED_DATA_FEEDS)
        or finality_source_daily not in ALLOWED_DAILY_FINALITY_SOURCES
    ):
        meta = {}

    prior_fallback = bool(meta.get("prior_close_fallback_used", False))
    pdb_ts_raw = (
        meta.get("pdb_timestamp_utc")
        or meta.get("previous_daily_bar_timestamp_utc")
        or meta.get("prior_close_utc")
    )
    pdb_close_dt = _parse_utc_instant(pdb_ts_raw)
    explicit_pdb_date = _parse_date(meta.get("prior_session_date") or meta.get("pdb_session_date"))
    pdb_date = explicit_pdb_date
    if pdb_date is None and pdb_close_dt is not None:
        pdb_date = pdb_close_dt.astimezone(_NY_TZ).date()
    prev_close = _safe_float(meta.get("prev_close"))

    # Validate pdb_date against authoritative XNYS trading calendar (reject holidays/weekends).
    auth_close_dt = _resolve_xnys_session_close_utc(pdb_date) if pdb_date is not None else None
    date_mismatch = (
        explicit_pdb_date is not None
        and pdb_close_dt is not None
        and pdb_close_dt.astimezone(_NY_TZ).date() != explicit_pdb_date
    )

    if (
        pdb_date is None
        or pdb_close_dt is None
        or auth_close_dt is None
        or date_mismatch
        or prev_close is None
        or prev_close <= 0.0
    ):
        slots[DAILY_TIMEFRAME_SLOT] = {
            "interval": DAILY_TIMEFRAME_SLOT,
            "prior_bar_state": BAR_STATE_UNAVAILABLE,
            "current_bar_state": BAR_STATE_UNAVAILABLE,
            "reason": (
                DEPENDS_ON_1M_UNAVAILABLE
                if decided_1m.get("vote") is None
                else SOURCE_PRIOR_SESSION_NOT_PUBLISHED
            ),
        }
    elif auth_close_dt > as_of_dt or pdb_close_dt > as_of_dt:
        slots[DAILY_TIMEFRAME_SLOT] = {
            "interval": DAILY_TIMEFRAME_SLOT,
            "prior_bar_state": BAR_STATE_UNAVAILABLE,
            "current_bar_state": BAR_STATE_UNAVAILABLE,
            "vote": None,
            "reason": (
                DEPENDS_ON_1M_UNAVAILABLE
                if decided_1m.get("vote") is None
                else SOURCE_BAR_CLOSE_INVALID
            ),
        }
    else:
        from tier0_sota.engine import classify_us_equity_session_et, us_equity_session_bounds_et

        # Always stamp the authoritative XNYS session close (16:00 ET regular / 13:00 ET early).
        prior_close_iso = auth_close_dt.isoformat()
        source_ref_1d = _format_source_ref(finality_source_daily, sym, "1D", prior_close_iso)
        # Match the publisher's session clock. Only the evening leg of OVERNIGHT rolls
        # forward, and an already closed bar can be today's prior even before midnight.
        local = as_of_dt.astimezone(_NY_TZ)
        current_date = local.date()
        if (
            local.hour >= 20
            and classify_us_equity_session_et(as_of_s * 1_000_000_000) == "OVERNIGHT"
        ):
            current_date += timedelta(days=1)
        session = us_equity_session_bounds_et(current_date)
        current_session_date = None
        current_bar_state = BAR_STATE_UNAVAILABLE
        if session is not None and current_date > pdb_date:
            current_session_date = current_date.isoformat()
            current_bar_state = (
                BAR_STATE_PENDING if local < session.post_close else BAR_STATE_CLOSED
            )

        daily_vote: int | None = None
        if (
            decided_1m.get("vote") is not None
            and latest_1m_close_price is not None
            and not prior_fallback
        ):
            if latest_1m_close_price > prev_close:
                daily_vote = 1
            elif latest_1m_close_price < prev_close:
                daily_vote = -1
            else:
                daily_vote = 0
        daily_slot: dict[str, Any] = {
            "interval": DAILY_TIMEFRAME_SLOT,
            "prior_bar_state": BAR_STATE_CLOSED,
            "prior_session_date": pdb_date.isoformat(),
            "prior_close_utc": prior_close_iso,
            "prior_close_fallback_used": prior_fallback,
            "prior_session_evidence": {
                "prior_bar_state": BAR_STATE_CLOSED,
                "prior_session_date": pdb_date.isoformat(),
                "prior_close_utc": prior_close_iso,
                "prior_close": prev_close,
                "prior_close_fallback_used": prior_fallback,
                "split_adjusted": bool(meta.get("split_adjusted", False)),
                "split_factor": _safe_float(meta.get("split_factor")) or 1.0,
            },
            "current_bar_state": current_bar_state,
            "current_session_date": current_session_date,
            "current_session_1m_bar_close_utc": latest_1m_close_iso,
            "vote": daily_vote,
            "source_vote": daily_vote,
            "source_ref": source_ref_1d,
            "producer_finality": {
                "attested": True,
                "finality_source": finality_source_daily,
                "symbol": sym,
                "interval": DAILY_TIMEFRAME_SLOT,
                "prior_close_utc": prior_close_iso,
                "scan_id": scan_id,
                "source_ref": source_ref_1d,
            },
        }
        if prior_fallback:
            daily_slot["reason"] = SOURCE_PRIOR_CLOSE_FALLBACK_USED
        # Adopt the return value of evaluate_daily_bar_finality instead of discarding it.
        d1_eval = evaluate_daily_bar_finality(
            daily_slot,
            expected_symbol=sym,
            expected_scan_id=scan_id,
            as_of_utc=as_of_utc,
            one_minute_slot=decided_1m,
        )
        if d1_eval.get("prior_bar_state") != BAR_STATE_CLOSED:
            slots[DAILY_TIMEFRAME_SLOT] = {
                "interval": DAILY_TIMEFRAME_SLOT,
                "prior_bar_state": BAR_STATE_UNAVAILABLE,
                "prior_session_date": None,
                "prior_close_utc": None,
                "current_bar_state": str(d1_eval.get("current_bar_state") or BAR_STATE_UNAVAILABLE),
                "current_session_date": d1_eval.get("current_session_date"),
                "vote": None,
                "source_vote": None,
                "reason": d1_eval.get("reason") or SOURCE_PRIOR_SESSION_NOT_PUBLISHED,
            }
        else:
            daily_slot["prior_bar_state"] = d1_eval["prior_bar_state"]
            daily_slot["prior_session_date"] = d1_eval["prior_session_date"]
            daily_slot["prior_close_utc"] = d1_eval["prior_close_utc"]
            daily_slot["current_bar_state"] = d1_eval["current_bar_state"]
            daily_slot["current_session_date"] = d1_eval["current_session_date"]
            daily_slot["vote"] = d1_eval["vote"]
            daily_slot["source_vote"] = d1_eval["source_vote"]
            daily_slot["reason"] = d1_eval["reason"]
            slots[DAILY_TIMEFRAME_SLOT] = daily_slot

    return slots


def attach_attributable_mtf_bar_slots(
    candidates: Sequence[dict[str, Any]],
    *,
    snap_meta: Mapping[str, Mapping[str, Any]] | None,
    bars_map: Mapping[str, Sequence[Any]] | None,
    scan_id: str,
    as_of_utc: str,
    manifest_dir: Path | None = None,
    feed_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, int]:
    """Attach attributable 5-TF bar slots to ranked/watched candidates before grand ranking."""
    eff_feed = (
        feed_snapshot
        if feed_snapshot is not None
        else load_terminal_feed_snapshot(manifest_dir=manifest_dir)
    )
    raw_feed_symbols = eff_feed.get("symbols") if isinstance(eff_feed, Mapping) else None
    feed_symbols: Mapping[str, Any] = (
        raw_feed_symbols if isinstance(raw_feed_symbols, Mapping) else {}
    )
    snap_lookup = snap_meta if isinstance(snap_meta, Mapping) else {}
    bars_lookup = bars_map if isinstance(bars_map, Mapping) else {}
    cache_by_sym: dict[str, dict[str, dict[str, Any]]] = {}
    processed = 0
    fully_evidenced = 0

    for row in candidates:
        if not isinstance(row, dict):
            continue
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        # Preserve explicitly supplied slots from tests or upstream producers.
        if isinstance(row.get("mtf_bar_slots"), Mapping) or isinstance(
            row.get("bar_finality_slots"), Mapping
        ):
            continue
        slots = cache_by_sym.get(sym)
        if slots is None:
            raw_feed_state = feed_symbols.get(sym)
            valid_feed_state = raw_feed_state if isinstance(raw_feed_state, Mapping) else None
            if valid_feed_state is not None:
                fs_sym = str(valid_feed_state.get("symbol") or "").strip().upper()
                if fs_sym and fs_sym != sym:
                    valid_feed_state = None
            sym_bars = bars_lookup.get(sym)
            has_attested_bars = bool(
                sym_bars
                and any(
                    str(_attr_or_key(b, "finality_source") or "").strip()
                    in ALLOWED_INTRADAY_FINALITY_SOURCES
                    for b in sym_bars
                )
            )
            if valid_feed_state is None and not has_attested_bars:
                continue
            raw_snap_rec = snap_lookup.get(sym)
            valid_snap_rec = raw_snap_rec if isinstance(raw_snap_rec, Mapping) else None
            if valid_snap_rec is not None:
                sm_sym = str(valid_snap_rec.get("symbol") or "").strip().upper()
                if sm_sym and sm_sym != sym:
                    valid_snap_rec = None
            slots = build_attributable_mtf_bar_slots_for_symbol(
                symbol=sym,
                scan_id=scan_id,
                as_of_utc=as_of_utc,
                bars_seq=sym_bars,
                snap_meta_rec=valid_snap_rec,
                feed_symbol_state=valid_feed_state,
            )
            cache_by_sym[sym] = slots
            processed += 1
            intraday_ok = all(
                evaluate_bar_finality(
                    slots[iv],
                    expected_symbol=sym,
                    expected_interval=iv,
                    expected_scan_id=scan_id,
                    as_of_utc=as_of_utc,
                )["bar_complete"]
                is True
                for iv in INTRADAY_TIMEFRAME_SLOTS
            )
            d1_eval = evaluate_daily_bar_finality(
                slots[DAILY_TIMEFRAME_SLOT],
                expected_symbol=sym,
                expected_scan_id=scan_id,
                as_of_utc=as_of_utc,
                one_minute_slot=evaluate_bar_finality(
                    slots["1m"],
                    expected_symbol=sym,
                    expected_interval="1m",
                    expected_scan_id=scan_id,
                    as_of_utc=as_of_utc,
                ),
            )
            if intraday_ok and d1_eval.get("vote") is not None:
                fully_evidenced += 1
        row["mtf_bar_slots"] = slots

    return {
        "symbols_processed": processed,
        "fully_evidenced_5tf_count": fully_evidenced,
        "partial_or_unavailable_count": max(0, processed - fully_evidenced),
    }
