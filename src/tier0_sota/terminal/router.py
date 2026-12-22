"""Strictly read-only FastAPI + WebSocket data router for ``/api/terminal/*`` (Item 631).

Exposes ZERO HTTP write methods (0 POST/PUT/PATCH/DELETE in OpenAPI) and ZERO HTML/JS/CSS
static assets:
- ``GET /api/terminal/manifest`` — Pydantic v2 ``noesis.terminal-manifest.v1``.
- ``GET /api/terminal/generation`` — lightweight content-addressed generation envelope.
- ``GET /api/terminal/bars/{symbol}`` — 5-TF closed bars + slot finality for ``symbol``.
- ``GET /api/terminal/overlays/{symbol}`` — zero-lookahead server SSOT overlays.
- ``GET /api/terminal/radar`` — linked RVOL + PIT catalyst radar (optional benchmark mode).
- ``WS /ws/terminal`` — read-only live generation & symbol-focus push stream.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from tier0_sota.live.ranking_contract import MTF_TIMEFRAME_SLOTS
from tier0_sota.live.terminal_feed_store import (
    ALLOWED_DAILY_FINALITY_SOURCES,
    ALLOWED_DATA_FEEDS,
    INTRADAY_INTERVAL_SECONDS,
    TERMINAL_FEED_MANIFEST_FILENAME,
    _aggregate_1m_to_interval,
    _normalize_bar_record,
    _normalize_feed_name,
    listen_valkey_terminal_feed_events,
    load_terminal_feed_snapshot,
    subscribe_terminal_feed_events,
)
from tier0_sota.terminal.manifest import (
    MAX_ALLOWED_STALENESS_SEC,
    TerminalManifestV1,
    build_terminal_generation_manifest,
    resolve_terminal_manifest_dir,
)
from tier0_sota.terminal.overlays import (
    _normalize_bars,
    _parse_epoch_ns,
    build_symbol_overlays_bundle,
)
from tier0_sota.terminal.radar import build_linked_radar_rows, build_radar_benchmark_fixture


def _load_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _extract_bars_for_symbol(
    *,
    symbol: str,
    asof_utc: str,
    manifest_dir: Path,
    feed_snapshot: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Assemble closed 1m/5m/15m/1h/1D bars from local feed snapshot and local manifests."""
    sym = str(symbol).strip().upper()
    asof_ns = _parse_epoch_ns(asof_utc)
    eff_feed = (
        feed_snapshot
        if feed_snapshot is not None
        else load_terminal_feed_snapshot(manifest_dir=manifest_dir)
    )
    bars_by_tf: dict[str, list[dict[str, Any]]] = {tf: [] for tf in MTF_TIMEFRAME_SLOTS}
    if asof_ns is None:
        return bars_by_tf
    # Feed bars are on the whole-second grid. Avoid float rounding up to the next second.
    asof_dt = datetime.fromtimestamp(asof_ns // 1_000_000_000, tz=UTC)

    feed_sym: Mapping[str, Any] = {}
    if isinstance(eff_feed, Mapping) and isinstance(eff_feed.get("symbols"), Mapping):
        raw = eff_feed["symbols"].get(sym)
        if isinstance(raw, Mapping):
            feed_sym = raw

    raw_closed_obj = feed_sym.get("closed_bars")
    raw_closed: Mapping[str, Any] = raw_closed_obj if isinstance(raw_closed_obj, Mapping) else {}
    # Validate the published OHLCV before the feed adapter can fill defaults.
    # Use the same symbol, feed and finality requirements as attributable MTF slots.
    default_feed = _normalize_feed_name(feed_sym.get("feed"))
    seen = feed_sym.get("feeds_seen") or ()
    if not isinstance(seen, Sequence) or isinstance(seen, (str, bytes)):
        return bars_by_tf
    feeds = {_normalize_feed_name(f) for f in seen} - {None}
    if (
        any(str(feed_sym.get(k, sym) or "").strip().upper() != sym for k in ("symbol", "S"))
        or (default_feed is not None and default_feed not in ALLOWED_DATA_FEEDS)
        or not feeds.issubset(ALLOWED_DATA_FEEDS)
    ):
        return bars_by_tf
    if len(feeds) > 1:
        default_feed = None
    norm_1m: list[dict[str, Any]] = []
    for iv, iv_secs in INTRADAY_INTERVAL_SECONDS.items():
        by_open = {
            int(agg["open_s"]): agg
            for agg in _aggregate_1m_to_interval(norm_1m, interval=iv, as_of_dt=asof_dt)
        }
        raw_iv = raw_closed.get(iv)
        if isinstance(raw_iv, Sequence) and not isinstance(raw_iv, (str, bytes)):
            direct: dict[int, dict[str, Any]] = {}
            for item in raw_iv:
                if not isinstance(item, Mapping) or any(
                    str(item.get(key, sym) or "").strip().upper() != sym for key in ("symbol", "S")
                ):
                    continue
                closed = _normalize_bars([item], asof_ns=asof_ns, timeframe=iv)
                if not closed:
                    continue
                norm = _normalize_bar_record(
                    {**item, **closed[0]},
                    interval_secs=iv_secs,
                    as_of_dt=asof_dt,
                    default_source=None,
                    expected_symbol=sym,
                    require_explicit_finality=True,
                    default_feed=default_feed,
                )
                if norm is not None:
                    # Match _aggregate_1m_to_interval_checked on out-of-order revisions.
                    key = int(norm["open_s"])
                    if key not in direct or norm["revision_count"] >= direct[key]["revision_count"]:
                        direct[key] = norm
            by_open.update(direct)
        ordered = [by_open[k] for k in sorted(by_open)]
        if iv == "1m":
            norm_1m = ordered
        bars_by_tf[iv] = [
            {
                "time": int(b["open_s"]),
                "open_s": int(b["open_s"]),
                "close_s": int(b["close_s"]),
                "bar_open_utc": b["bar_open_utc"],
                "bar_close_utc": b["bar_close_utc"],
                "open": float(b["open"]),
                "high": float(b["high"]),
                "low": float(b["low"]),
                "close": float(b["close"]),
                "volume": float(b["volume"]),
                "vwap": b.get("vwap"),
            }
            for b in ordered
        ]

    # 1D closed bars if present in feed_sym.closed_bars["1D"]
    raw_1d = raw_closed.get("1D")
    if isinstance(raw_1d, Sequence) and not isinstance(raw_1d, (str, bytes)):
        bars_by_tf["1D"] = _normalize_bars(
            [
                item
                for item in raw_1d
                if isinstance(item, Mapping)
                and all(
                    str(item.get(key, sym) or "").strip().upper() == sym for key in ("symbol", "S")
                )
                and not item.get("is_updated")
                and not item.get("is_trade_synthesized")
                and (
                    "finality_source" not in item
                    or str(item["finality_source"]) in ALLOWED_DAILY_FINALITY_SOURCES
                )
                and (_normalize_feed_name(item.get("feed")) or default_feed)
                in (ALLOWED_DATA_FEEDS | {None})
            ],
            asof_ns=asof_ns,
            timeframe="1D",
        )

    return bars_by_tf


def _load_readonly_fills(manifest_dir: Path, symbol: str) -> list[dict[str, Any]]:
    sym = str(symbol).strip().upper()
    doc = _load_json_safe(manifest_dir / "nautilus_paper_fills.json")
    if isinstance(doc, Mapping):
        raw = doc.get("fills") or doc.get("rows") or []
    elif isinstance(doc, list):
        raw = doc
    else:
        raw = []
    return [
        dict(r)
        for r in raw
        if isinstance(r, Mapping) and str(r.get("symbol") or "").strip().upper() == sym
    ]


_WATCHED_MANIFEST_FILES: tuple[str, ...] = (
    TERMINAL_FEED_MANIFEST_FILENAME,
    "grand_market_ranking_manifest.json",
    "live_whole_market_movers_manifest.json",
    "live_watchlist_manifest.json",
    "finos_catalyst_schedule.json",
)


def _snapshot_manifest_dir_stat(mdir: Path) -> tuple[tuple[str, int, int, int], ...]:
    sig: list[tuple[str, int, int, int]] = []
    for fname in _WATCHED_MANIFEST_FILES:
        p = mdir / fname
        try:
            st = p.stat()
            sig.append((fname, st.st_mtime_ns, st.st_size, st.st_ino))
        except OSError:
            sig.append((fname, 0, 0, 0))
    return tuple(sig)


def _load_default_ranking_doc(mdir: Path) -> dict[str, Any] | None:
    for fname in (
        "grand_market_ranking_manifest.json",
        "live_whole_market_movers_manifest.json",
        "live_watchlist_manifest.json",
    ):
        doc = _load_json_safe(mdir / fname)
        if isinstance(doc, dict):
            return doc
    return None


def create_terminal_router(
    *,
    manifest_dir_provider: Callable[[], Path] | None = None,
    feed_snapshot_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    ranking_manifest_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    asof_utc_provider: Callable[[], str | None] | None = None,
    max_allowed_staleness_sec: int = MAX_ALLOWED_STALENESS_SEC,
    ws_poll_interval_sec: float = 0.025,
    ws_idle_reval_sec: float = 0.5,
    ws_valkey_enabled: bool | None = None,
) -> APIRouter:
    """Create the strictly read-only FastAPI router for ``/api/terminal/*`` and ``/ws/terminal``."""
    router = APIRouter(tags=["tier0-readonly-terminal-data"])

    def _get_manifest_dir() -> Path:
        if manifest_dir_provider is not None:
            return Path(manifest_dir_provider())
        return resolve_terminal_manifest_dir()

    def _resolve_ranking_doc(mdir: Path) -> Mapping[str, Any] | None:
        if ranking_manifest_provider is not None:
            return ranking_manifest_provider()
        return _load_default_ranking_doc(mdir)

    def _build_manifest(
        symbol: str | None = None,
        *,
        ranking_manifest: Mapping[str, Any] | None = None,
        feed_snapshot: Mapping[str, Any] | None = None,
    ) -> TerminalManifestV1:
        mdir = _get_manifest_dir()
        feed_snap = (
            feed_snapshot
            if feed_snapshot is not None
            else (feed_snapshot_provider() if feed_snapshot_provider is not None else None)
        )
        rank_doc = (
            ranking_manifest
            if ranking_manifest is not None
            else (ranking_manifest_provider() if ranking_manifest_provider is not None else None)
        )
        asof = asof_utc_provider() if asof_utc_provider is not None else None
        return build_terminal_generation_manifest(
            manifest_dir=mdir,
            focused_symbol=symbol,
            asof_utc=asof,
            feed_snapshot=feed_snap,
            ranking_manifest=rank_doc,
            max_allowed_staleness_sec=max_allowed_staleness_sec,
        )

    @router.get("/api/terminal/manifest")
    def get_terminal_manifest(
        symbol: str | None = Query(default=None, description="Optional focused ticker symbol"),
    ) -> JSONResponse:
        manifest = _build_manifest(symbol=symbol)
        return JSONResponse(content=manifest.model_dump())

    @router.get("/api/terminal/generation")
    def get_terminal_generation(
        symbol: str | None = Query(default=None, description="Optional focused ticker symbol"),
    ) -> JSONResponse:
        manifest = _build_manifest(symbol=symbol)
        return JSONResponse(
            content={
                "schema_version": manifest.schema_version,
                "terminal_id": manifest.terminal_id,
                "generation_hash": manifest.generation_hash,
                "asof_utc": manifest.asof_utc,
                "decision_scan_utc": manifest.decision_scan_utc,
                "scan_id": manifest.scan_id,
                "focused_symbol": manifest.focused_symbol,
                "feed_status": manifest.feed_status,
                "fully_evidenced_5tf": manifest.fully_evidenced_5tf,
                "focused_slot_finality": {
                    k: v.model_dump() for k, v in manifest.focused_slot_finality.items()
                },
                "safety": manifest.safety.model_dump(),
            }
        )

    @router.get("/api/terminal/bars/{symbol}")
    def get_terminal_bars(
        symbol: str,
        timeframe: str | None = Query(
            default=None, description="Optional single timeframe (1m/5m/15m/1h/1D)"
        ),
    ) -> JSONResponse:
        sym = symbol.strip().upper()
        manifest = _build_manifest(symbol=sym)
        mdir = _get_manifest_dir()
        feed_snap = feed_snapshot_provider() if feed_snapshot_provider is not None else None
        bars_by_tf = _extract_bars_for_symbol(
            symbol=sym,
            asof_utc=manifest.asof_utc,
            manifest_dir=mdir,
            feed_snapshot=feed_snap,
        )
        if timeframe is not None:
            tf = timeframe.strip()
            if tf not in MTF_TIMEFRAME_SLOTS:
                raise HTTPException(status_code=400, detail=f"Unsupported timeframe: {tf}")
            bars_out: dict[str, list[dict[str, Any]]] = {tf: bars_by_tf.get(tf, [])}
        else:
            bars_out = bars_by_tf

        return JSONResponse(
            content={
                "symbol": sym,
                "generation_hash": manifest.generation_hash,
                "asof_utc": manifest.asof_utc,
                "slot_finality": {
                    k: v.model_dump() for k, v in manifest.focused_slot_finality.items()
                },
                "bars": bars_out,
                "read_only": True,
            }
        )

    @router.get("/api/terminal/overlays/{symbol}")
    def get_terminal_overlays(
        symbol: str,
        timeframe: str = Query(default="1m", description="Chart timeframe (1m/5m/15m/1h/1D)"),
        catalyst_anchor_utc: str | None = Query(default=None),
        catalyst_knowable_at_utc: str | None = Query(default=None),
    ) -> JSONResponse:
        sym = symbol.strip().upper()
        tf = timeframe.strip()
        if tf not in MTF_TIMEFRAME_SLOTS:
            raise HTTPException(status_code=400, detail=f"Unsupported timeframe: {tf}")
        manifest = _build_manifest(symbol=sym)
        mdir = _get_manifest_dir()
        feed_snap = feed_snapshot_provider() if feed_snapshot_provider is not None else None
        bars_by_tf = _extract_bars_for_symbol(
            symbol=sym,
            asof_utc=manifest.asof_utc,
            manifest_dir=mdir,
            feed_snapshot=feed_snap,
        )
        fills = _load_readonly_fills(mdir, sym)
        bundle = build_symbol_overlays_bundle(
            symbol=sym,
            timeframe=tf,
            bars_by_tf=bars_by_tf,
            rth_asof_utc=manifest.asof_utc,
            catalyst_anchor_utc=catalyst_anchor_utc,
            catalyst_knowable_at_utc=catalyst_knowable_at_utc,
            fills=fills,
        )
        bundle["generation_hash"] = manifest.generation_hash
        bundle["asof_utc"] = manifest.asof_utc
        return JSONResponse(content=bundle)

    @router.get("/api/terminal/radar")
    def get_terminal_radar(
        symbol: str | None = Query(default=None, description="Optional focused ticker symbol"),
        benchmark_rows: int = Query(
            default=0,
            ge=0,
            le=50_000,
            description="When > 0, return deterministic Perspective benchmark rows (e.g. 10000)",
        ),
    ) -> JSONResponse:
        mdir = _get_manifest_dir()
        rank_doc = _resolve_ranking_doc(mdir)
        manifest = _build_manifest(symbol=symbol, ranking_manifest=rank_doc)
        if benchmark_rows > 0:
            return JSONResponse(
                content=build_radar_benchmark_fixture(
                    rows=benchmark_rows,
                    asof_utc=manifest.asof_utc,
                    generation_hash=manifest.generation_hash,
                )
            )
        return JSONResponse(
            content=build_linked_radar_rows(
                manifest=manifest,
                manifest_dir=mdir,
                ranking_manifest=rank_doc,
            )
        )

    @router.websocket("/ws/terminal")
    async def ws_terminal_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        focused_sym: str | None = websocket.query_params.get("symbol")
        send_lock = asyncio.Lock()
        wake_event = asyncio.Event()
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        seq = 0
        last_sent_sig: tuple[Any, ...] | None = None

        def _manifest_sig(
            manifest: TerminalManifestV1, stat_sig: tuple[tuple[str, int, int, int], ...]
        ) -> tuple[Any, ...]:
            return (
                manifest.generation_hash,
                manifest.focused_symbol,
                manifest.feed_status,
                manifest.ranking_status,
                tuple(
                    (k, v.status, v.bar_close_utc)
                    for k, v in sorted(manifest.focused_slot_finality.items())
                ),
                stat_sig,
            )

        async def _push_snapshot(*, force: bool = False, reason: str = "update") -> None:
            nonlocal seq, last_sent_sig
            mdir = _get_manifest_dir()
            stat_sig = _snapshot_manifest_dir_stat(mdir)
            manifest = _build_manifest(symbol=focused_sym)
            sig = _manifest_sig(manifest, stat_sig)
            if not force and sig == last_sent_sig:
                return
            async with send_lock:
                if not force and sig == last_sent_sig:
                    return
                seq += 1
                last_sent_sig = sig
                await websocket.send_json(
                    {
                        "type": "terminal_generation",
                        "generation_seq": seq,
                        "push_reason": reason,
                        "emitted_at_utc": datetime.now(UTC).isoformat(),
                        "generation_hash": manifest.generation_hash,
                        "asof_utc": manifest.asof_utc,
                        "feed_status": manifest.feed_status,
                        "ranking_status": manifest.ranking_status,
                        "manifest": manifest.model_dump(),
                    }
                )

        def _on_local_feed_event(changed_path: Path) -> None:
            with contextlib.suppress(Exception):
                mdir = _get_manifest_dir().resolve()
                if changed_path.parent == mdir or changed_path == (
                    mdir / TERMINAL_FEED_MANIFEST_FILENAME
                ):
                    loop.call_soon_threadsafe(wake_event.set)

        unsubscribe = subscribe_terminal_feed_events(_on_local_feed_event)

        async def _client_receiver() -> None:
            nonlocal focused_sym
            try:
                while not stop_event.is_set():
                    raw = await websocket.receive_text()
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        msg = {}
                    if not isinstance(msg, Mapping):
                        continue
                    action = str(msg.get("action") or msg.get("type") or "").strip().lower()
                    if action in {"focus", "set_symbol", "symbol_focus"} and msg.get("symbol"):
                        focused_sym = str(msg["symbol"]).strip().upper()
                        await _push_snapshot(force=True, reason="focus")
                    elif action in {"refresh", "resync"}:
                        await _push_snapshot(force=True, reason="resync")
                    elif action == "ping":
                        async with send_lock:
                            await websocket.send_json({"type": "pong", "read_only": True})
            except WebSocketDisconnect:
                stop_event.set()
                wake_event.set()

        async def _valkey_listener() -> None:
            eff_valkey = (
                ws_valkey_enabled
                if ws_valkey_enabled is not None
                else (
                    not os.environ.get("PYTEST_CURRENT_TEST")
                    and os.environ.get("TIER0_VALKEY_ENABLED", "1").strip().lower()
                    not in {"0", "false", "no", "off"}
                )
            )
            if not eff_valkey:
                return
            await listen_valkey_terminal_feed_events(lambda _msg: wake_event.set())

        async def _event_pusher() -> None:
            poll_s = max(0.005, float(ws_poll_interval_sec))
            idle_s = max(0.05, float(ws_idle_reval_sec))
            last_stat = _snapshot_manifest_dir_stat(_get_manifest_dir())
            last_idle_check = time.monotonic()
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(wake_event.wait(), timeout=poll_s)
                    wake_event.clear()
                    last_stat = _snapshot_manifest_dir_stat(_get_manifest_dir())
                    last_idle_check = time.monotonic()
                    await _push_snapshot(force=False, reason="event")
                except TimeoutError:
                    if stop_event.is_set():
                        break
                    mdir = _get_manifest_dir()
                    curr_stat = _snapshot_manifest_dir_stat(mdir)
                    now_m = time.monotonic()
                    if curr_stat != last_stat:
                        last_stat = curr_stat
                        last_idle_check = now_m
                        await _push_snapshot(force=False, reason="fs_event")
                    elif (now_m - last_idle_check) >= idle_s:
                        last_idle_check = now_m
                        await _push_snapshot(force=False, reason="idle_freshness")

        tasks: list[asyncio.Task[Any]] = []
        try:
            await _push_snapshot(force=True, reason="connect")
            tasks = [
                asyncio.create_task(_client_receiver()),
                asyncio.create_task(_event_pusher()),
                asyncio.create_task(_valkey_listener()),
            ]
            done, pending = await asyncio.wait(
                tasks[:2],
                return_when=asyncio.FIRST_COMPLETED,
            )
            stop_event.set()
            wake_event.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(
                    exc, (WebSocketDisconnect, asyncio.CancelledError)
                ):
                    raise exc
        except WebSocketDisconnect:
            return
        finally:
            stop_event.set()
            wake_event.set()
            unsubscribe()
            for task in tasks:
                if not task.done():
                    task.cancel()

    return router


def create_terminal_app(
    *,
    manifest_dir: Path | None = None,
    feed_snapshot_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    ranking_manifest_provider: Callable[[], Mapping[str, Any] | None] | None = None,
    asof_utc_provider: Callable[[], str | None] | None = None,
    max_allowed_staleness_sec: int = MAX_ALLOWED_STALENESS_SEC,
    ws_poll_interval_sec: float = 0.025,
    ws_idle_reval_sec: float = 0.5,
    ws_valkey_enabled: bool | None = None,
) -> FastAPI:
    """Create a standalone strictly read-only FastAPI data app hosting ``/api/terminal/*``."""
    app = FastAPI(
        title="Tier-0 SOTA Read-Only Terminal Data Backend",
        version="1.0.0",
        description=(
            "Strictly read-only 5-TF terminal data plane (0 HTTP write methods, "
            "0 custom HTML/JS/CSS assets, LIVE_EXECUTION_ENABLED=false)."
        ),
    )
    app.include_router(
        create_terminal_router(
            manifest_dir_provider=(lambda: manifest_dir) if manifest_dir is not None else None,
            feed_snapshot_provider=feed_snapshot_provider,
            ranking_manifest_provider=ranking_manifest_provider,
            asof_utc_provider=asof_utc_provider,
            max_allowed_staleness_sec=max_allowed_staleness_sec,
            ws_poll_interval_sec=ws_poll_interval_sec,
            ws_idle_reval_sec=ws_idle_reval_sec,
            ws_valkey_enabled=ws_valkey_enabled,
        )
    )
    return app
