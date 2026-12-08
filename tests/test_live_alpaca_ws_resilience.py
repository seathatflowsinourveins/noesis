"""Regression tests for Alpaca websocket subscribe/unsubscribe drop resilience (Item 695)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.live.stock import StockDataStream
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE
from websockets.exceptions import ConnectionClosedError

from tier0_sota.live import ALPACA_LANE_PROFILES, PaperFarmCoordinator, execution


def _ws_closed_error() -> ConnectionClosedError:
    return ConnectionClosedError(None, None)


def _retryable_exception_cases() -> list[tuple[str, Exception]]:
    return [
        ("ConnectionClosedError", _ws_closed_error()),
        ("OSError", OSError("broken websocket pipe")),
        ("AttributeError", AttributeError("'NoneType' object has no attribute 'send'")),
        ("RuntimeError", RuntimeError("cannot write to closing transport")),
    ]


class _StubDataStream:
    """Minimal synchronous StockDataStream stand-in supporting scripted faults."""

    def __init__(
        self,
        *,
        fail_subscribe: dict[str, list[Exception | None]] | None = None,
        fail_unsubscribe: dict[str, list[Exception | None]] | None = None,
        track_handlers: bool = False,
    ) -> None:
        self._fail_subscribe = {k: list(v) for k, v in (fail_subscribe or {}).items()}
        self._fail_unsubscribe = {k: list(v) for k, v in (fail_unsubscribe or {}).items()}
        self.subscribe_calls: list[tuple[str, tuple[str, ...]]] = []
        self.unsubscribe_calls: list[tuple[str, tuple[str, ...]]] = []
        self._track_handlers = track_handlers
        if track_handlers:
            self._handlers: dict[str, dict[str, Any]] = {
                "trades": {},
                "bars": {},
                "updatedBars": {},
                "quotes": {},
            }

    def _maybe_raise(self, table: dict[str, list[Exception | None]], method_name: str) -> None:
        queue = table.get(method_name)
        if queue:
            exc = queue.pop(0)
            if exc is not None:
                raise exc

    def _record_sub(
        self, method_name: str, channel: str, cb: Any, symbols: tuple[str, ...]
    ) -> None:
        self.subscribe_calls.append((method_name, symbols))
        self._maybe_raise(self._fail_subscribe, method_name)
        if self._track_handlers:
            for sym in symbols:
                self._handlers[channel][sym] = cb

    def _record_unsub(self, method_name: str, channel: str, symbols: tuple[str, ...]) -> None:
        self.unsubscribe_calls.append((method_name, symbols))
        self._maybe_raise(self._fail_unsubscribe, method_name)
        if self._track_handlers:
            for sym in symbols:
                self._handlers[channel].pop(sym, None)

    def subscribe_trades(self, cb: Any, *symbols: str) -> None:
        self._record_sub("subscribe_trades", "trades", cb, symbols)

    def subscribe_bars(self, cb: Any, *symbols: str) -> None:
        self._record_sub("subscribe_bars", "bars", cb, symbols)

    def subscribe_updated_bars(self, cb: Any, *symbols: str) -> None:
        self._record_sub("subscribe_updated_bars", "updatedBars", cb, symbols)

    def subscribe_quotes(self, cb: Any, *symbols: str) -> None:
        self._record_sub("subscribe_quotes", "quotes", cb, symbols)

    def unsubscribe_trades(self, *symbols: str) -> None:
        self._record_unsub("unsubscribe_trades", "trades", symbols)

    def unsubscribe_bars(self, *symbols: str) -> None:
        self._record_unsub("unsubscribe_bars", "bars", symbols)

    def unsubscribe_updated_bars(self, *symbols: str) -> None:
        self._record_unsub("unsubscribe_updated_bars", "updatedBars", symbols)

    def unsubscribe_quotes(self, *symbols: str) -> None:
        self._record_unsub("unsubscribe_quotes", "quotes", symbols)


async def _noop_cb(_msg: Any) -> None:
    return None


@pytest.mark.parametrize(("exc_name", "exc"), _retryable_exception_cases())
@pytest.mark.parametrize(
    "method_name",
    ["subscribe_trades", "subscribe_bars", "subscribe_updated_bars", "subscribe_quotes"],
)
def test_sync_market_data_streams_subscribe_failure_preserves_watching_and_retries(
    exc_name: str,
    exc: Exception,
    method_name: str,
) -> None:
    stream = _StubDataStream(fail_subscribe={method_name: [exc]})
    streams = {DataFeed.SIP: stream}
    callbacks = {DataFeed.SIP: _noop_cb}
    watching: set[str] = {"SPY"}
    sync_errors: list[dict[str, Any]] = []

    added, removed = execution.sync_market_data_streams(
        streams,
        desired={"SPY", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        bar_callbacks=callbacks,
        updated_bar_callbacks=callbacks,
        quote_callbacks=callbacks,
        sync_errors=sync_errors,
    )

    assert added == set()
    assert removed == set()
    assert watching == {"SPY"}
    assert len(sync_errors) == 1
    assert sync_errors[0]["feed"] == "sip"
    assert sync_errors[0]["operation"] == method_name
    assert sync_errors[0]["symbol_count"] == 1
    assert sync_errors[0]["error_type"] == exc_name

    # Next tick succeeds cleanly because `watching` preserved the pending delta.
    retry_errors: list[dict[str, Any]] = []
    added_retry, removed_retry = execution.sync_market_data_streams(
        streams,
        desired={"SPY", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        bar_callbacks=callbacks,
        updated_bar_callbacks=callbacks,
        quote_callbacks=callbacks,
        sync_errors=retry_errors,
    )

    assert added_retry == {"NVDA"}
    assert removed_retry == set()
    assert watching == {"SPY", "NVDA"}
    assert retry_errors == []


@pytest.mark.parametrize(("exc_name", "exc"), _retryable_exception_cases())
@pytest.mark.parametrize(
    "method_name",
    ["unsubscribe_trades", "unsubscribe_bars", "unsubscribe_updated_bars", "unsubscribe_quotes"],
)
def test_sync_market_data_streams_unsubscribe_failure_preserves_watching_and_retries(
    exc_name: str,
    exc: Exception,
    method_name: str,
) -> None:
    stream = _StubDataStream(fail_unsubscribe={method_name: [exc]}, track_handlers=True)
    streams = {DataFeed.SIP: stream}
    callbacks = {DataFeed.SIP: _noop_cb}
    watching: set[str] = set()

    # Initial subscribe populates `_handlers` across all 4 channels.
    added_init, _ = execution.sync_market_data_streams(
        streams,
        desired={"SPY", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        bar_callbacks=callbacks,
        updated_bar_callbacks=callbacks,
        quote_callbacks=callbacks,
    )
    assert added_init == {"SPY", "NVDA"}
    assert watching == {"SPY", "NVDA"}

    # Unsubscribe fails on `method_name` -> `NVDA` stays in `watching` for retry.
    sync_errors: list[dict[str, Any]] = []
    added, removed = execution.sync_market_data_streams(
        streams,
        desired={"SPY"},
        watching=watching,
        trade_callbacks=callbacks,
        bar_callbacks=callbacks,
        updated_bar_callbacks=callbacks,
        quote_callbacks=callbacks,
        sync_errors=sync_errors,
    )

    assert added == set()
    assert removed == set()
    assert watching == {"SPY", "NVDA"}
    assert len(sync_errors) == 1
    assert sync_errors[0]["feed"] == "sip"
    assert sync_errors[0]["operation"] == method_name
    assert sync_errors[0]["symbol_count"] == 1
    assert sync_errors[0]["error_type"] == exc_name

    # Retry succeeds and removes `NVDA` from `watching` without double-unsubscribing
    # channels that already dropped `NVDA` from `_handlers`.
    calls_before_retry = len(stream.unsubscribe_calls)
    retry_errors: list[dict[str, Any]] = []
    added_retry, removed_retry = execution.sync_market_data_streams(
        streams,
        desired={"SPY"},
        watching=watching,
        trade_callbacks=callbacks,
        bar_callbacks=callbacks,
        updated_bar_callbacks=callbacks,
        quote_callbacks=callbacks,
        sync_errors=retry_errors,
    )

    assert added_retry == set()
    assert removed_retry == {"NVDA"}
    assert watching == {"SPY"}
    assert retry_errors == []
    retried_methods = [m for m, _ in stream.unsubscribe_calls[calls_before_retry:]]
    assert method_name in retried_methods
    assert all("NVDA" not in ch_map for ch_map in stream._handlers.values())


def test_sync_market_data_streams_chunked_partial_failure_and_wildcard_retry() -> None:
    # Chunked subscribe: batch 1 ("AAPL", "AMZN") succeeds, batch 2 ("MSFT", "NVDA") fails.
    stream = _StubDataStream(fail_subscribe={"subscribe_trades": [None, _ws_closed_error()]})
    streams = {DataFeed.SIP: stream}
    callbacks = {DataFeed.SIP: _noop_cb}
    watching: set[str] = set()
    sync_errors: list[dict[str, Any]] = []

    added, removed = execution.sync_market_data_streams(
        streams,
        desired={"AAPL", "AMZN", "MSFT", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        chunk_size=2,
        sync_errors=sync_errors,
    )
    assert added == {"AAPL", "AMZN"}
    assert removed == set()
    assert watching == {"AAPL", "AMZN"}
    assert len(sync_errors) == 1

    # Retry only subscribes the remaining batch.
    retry_errors: list[dict[str, Any]] = []
    added2, _ = execution.sync_market_data_streams(
        streams,
        desired={"AAPL", "AMZN", "MSFT", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        chunk_size=2,
        sync_errors=retry_errors,
    )
    assert added2 == {"MSFT", "NVDA"}
    assert watching == {"AAPL", "AMZN", "MSFT", "NVDA"}
    assert retry_errors == []

    # Wildcard mode failure must NOT mark `*` as watching until all feeds succeed.
    wildcard_stream = _StubDataStream(fail_subscribe={"subscribe_trades": [_ws_closed_error()]})
    wildcard_watching: set[str] = set()
    wildcard_errors: list[dict[str, Any]] = []
    w_added, _ = execution.sync_market_data_streams(
        {DataFeed.SIP: wildcard_stream},
        desired={"SPY"},
        watching=wildcard_watching,
        trade_callbacks=callbacks,
        wildcard=True,
        sync_errors=wildcard_errors,
    )
    assert w_added == set()
    assert "*" not in wildcard_watching
    assert len(wildcard_errors) == 1

    w_added2, _ = execution.sync_market_data_streams(
        {DataFeed.SIP: wildcard_stream},
        desired={"SPY"},
        watching=wildcard_watching,
        trade_callbacks=callbacks,
        wildcard=True,
        sync_errors=[],
    )
    assert w_added2 == {"*"}
    assert "*" in wildcard_watching


@pytest.mark.parametrize(
    "bad_exc",
    [TypeError("bad signature"), KeyError("missing"), ValueError("invalid symbol")],
)
def test_sync_market_data_streams_does_not_mask_programmer_errors(bad_exc: Exception) -> None:
    sub_stream = _StubDataStream(fail_subscribe={"subscribe_trades": [bad_exc]})
    with pytest.raises(type(bad_exc)):
        execution.sync_market_data_streams(
            {DataFeed.SIP: sub_stream},
            desired={"NVDA"},
            watching=set(),
            trade_callbacks={DataFeed.SIP: _noop_cb},
        )

    unsub_stream = _StubDataStream(fail_unsubscribe={"unsubscribe_trades": [bad_exc]})
    with pytest.raises(type(bad_exc)):
        execution.sync_market_data_streams(
            {DataFeed.SIP: unsub_stream},
            desired=set(),
            watching={"NVDA"},
            trade_callbacks={DataFeed.SIP: _noop_cb},
        )


def _write_mover_manifest(path: Path, symbols: list[str]) -> None:
    now = datetime.now(UTC).isoformat()
    entries = [
        {
            "symbol": sym,
            **MOVER_ADMISSION_EVIDENCE,
            "extreme_mover_eligible": True,
            "side": "BUY",
            "session": "RTH",
            "bar_close_utc": now,
            "natr_pct": 0.012,
            "last_price": 100.0,
        }
        for sym in symbols
    ]
    path.write_text(
        json.dumps(
            {
                "generated_at_utc": now,
                "macro_regime": {"regime": 1},
                "entries": entries,
            }
        )
    )


class _ZeroGuardBroker:
    """Broker stub with zero positions and zero orders."""

    def __init__(self) -> None:
        self.identity = uuid4()

    def get_account(self) -> Any:
        return SimpleNamespace(
            id=self.identity,
            status=SimpleNamespace(value="ACTIVE"),
            account_blocked=False,
            trading_blocked=False,
            trade_suspended_by_user=False,
            equity="100000",
            last_equity="100000",
        )

    def get_all_positions(self) -> list[Any]:
        return []

    def get_orders(self, _request: Any = None) -> list[Any]:
        return []

    def get_clock(self) -> Any:
        return SimpleNamespace(is_open=True)

    def get_asset(self, _symbol: str) -> Any:
        return SimpleNamespace(tradable=True, attributes=[])


def _setup_run_execution_harness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    stream_cls: type[Any],
    on_wait_tick: Any,
    captured_statuses: list[dict[str, Any]],
) -> None:
    brokers = {acct: _ZeroGuardBroker() for acct in ALPACA_LANE_PROFILES}
    farm = PaperFarmCoordinator(tmp_path, alpaca_clients=brokers)

    class Quotes:
        def get_stock_latest_quote(self, _request: Any) -> dict[str, Any]:
            return {
                "NVDA": SimpleNamespace(
                    bid_price=100.0, ask_price=100.01, timestamp=datetime.now(UTC)
                )
            }

    orig_atomic_write = execution._atomic_write_json

    def recording_atomic_write(path: Path, payload: dict[str, Any]) -> None:
        if path.name == "paper_farm_execution_status.json":
            captured_statuses.append(json.loads(json.dumps(payload)))
        orig_atomic_write(path, payload)

    def fast_wait(fs: Any, timeout: float | None = None, return_when: Any = None) -> Any:
        _ = (timeout, return_when)
        on_wait_tick()
        done = {f for f in fs if f.done()}
        not_done = set(fs) - done
        return SimpleNamespace(done=done, not_done=not_done)

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _: farm)
    monkeypatch.setattr(execution, "StockDataStream", stream_cls)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=Quotes())
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _: "RTH")
    monkeypatch.setattr(execution, "_atomic_write_json", recording_atomic_write)
    monkeypatch.setattr(execution, "wait", fast_wait)


def test_run_execution_subscribe_failures_surface_degraded_with_zero_guards_and_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stop = threading.Event()
    threshold = execution.STREAM_SYNC_FAILING_AFTER_CONSECUTIVE
    fault_sequence: list[Exception] = [
        _ws_closed_error(),
        OSError("socket reset by peer"),
        AttributeError("'NoneType' object has no attribute 'send'"),
        RuntimeError("websocket transport closed"),
        _ws_closed_error(),
    ]
    assert len(fault_sequence) == threshold
    nvda_subscribe_attempts = {"sip": 0}

    class FlakySubscribeStream:
        def __init__(self, *_args: Any, feed: DataFeed) -> None:
            self.feed = feed

        def subscribe_trades(self, _cb: Any, *symbols: str) -> None:
            if self.feed == DataFeed.SIP and "NVDA" in symbols:
                idx = nvda_subscribe_attempts["sip"]
                nvda_subscribe_attempts["sip"] += 1
                if idx < len(fault_sequence):
                    raise fault_sequence[idx]

        def run(self) -> None:
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    manifest_path = tmp_path / "live_whole_market_movers_manifest.json"
    _write_mover_manifest(manifest_path, ["NVDA"])

    ticks = {"count": 0}

    def on_tick() -> None:
        ticks["count"] += 1
        # Allow threshold failing ticks + 1 recovery tick + 1 clean settle tick.
        if ticks["count"] > threshold + 2:
            stop.set()

    captured: list[dict[str, Any]] = []
    _setup_run_execution_harness(
        tmp_path,
        monkeypatch,
        stream_cls=FlakySubscribeStream,
        on_wait_tick=on_tick,
        captured_statuses=captured,
    )

    with caplog.at_level(logging.INFO, logger=execution.LOG.name):
        execution.run_execution(tmp_path, stop=stop)

    # NVDA was retried on every failing tick and succeeded on attempt `threshold + 1`.
    assert nvda_subscribe_attempts["sip"] == threshold + 1

    # Zero open guards throughout the run.
    assert all(snap["active_positions_count"] == 0 for snap in captured)
    assert all(snap["managed_symbols"] == [] for snap in captured)

    # 1. RETRYING phase surfaced before reaching threshold.
    retrying_snaps = [s for s in captured if s["stream_sync_health"]["status"] == "RETRYING"]
    assert retrying_snaps, "Expected at least one RETRYING status snapshot"
    assert retrying_snaps[0]["status"] == "AWAITING_MARKET_DATA"
    assert retrying_snaps[0]["supervision_faults"]["stream_sync"] >= 1
    assert retrying_snaps[0]["supervision_faults"]["stream_sync_consecutive"] >= 1
    assert retrying_snaps[0]["stream_sync_health"]["pending_add_count"] == 1
    assert retrying_snaps[0]["stream_sync_health"]["last_operation"] == "subscribe_trades"
    assert retrying_snaps[0]["stream_sync_health"]["last_feed"] == "sip"

    # 2. Bounded unrecovered-stream degraded status surfaced even with zero open guards.
    degraded_snaps = [s for s in captured if s["status"] == "STREAM_SYNC_DEGRADED"]
    assert degraded_snaps, "Expected STREAM_SYNC_DEGRADED status after sustained subscribe faults"
    degraded = degraded_snaps[0]
    assert degraded["active_positions_count"] == 0
    assert degraded["stream_sync_health"]["status"] == "FAILING"
    assert degraded["stream_sync_health"]["consecutive_failures"] == threshold
    assert degraded["supervision_faults"]["stream_sync_consecutive"] == threshold
    assert degraded["supervision_faults"]["stream_sync"] == threshold
    assert degraded["stream_sync_health"]["pending_add_count"] == 1

    # 3. Recovery clears consecutive counter and restores OK / AWAITING_MARKET_DATA.
    degraded_idx = captured.index(degraded)
    recovered_snaps = [
        s
        for s in captured[degraded_idx + 1 :]
        if s["status"] != "STOPPED" and s["stream_sync_health"]["status"] == "OK"
    ]
    assert recovered_snaps, "Expected recovery snapshot after stream subscribe succeeded"
    recovered = recovered_snaps[0]
    assert recovered["status"] == "AWAITING_MARKET_DATA"
    assert recovered["supervision_faults"]["stream_sync_consecutive"] == 0
    assert recovered["supervision_faults"]["stream_sync"] == threshold
    assert recovered["stream_sync_health"]["consecutive_failures"] == 0
    assert recovered["stream_sync_health"]["failures_total"] == threshold
    assert recovered["stream_sync_health"]["pending_add_count"] == 0
    assert recovered["stream_sync_health"]["last_clean_sync_utc"] is not None

    assert any("STREAM_SYNC_DEGRADED" in rec.getMessage() for rec in caplog.records)
    assert any("Market-data stream sync recovered" in rec.getMessage() for rec in caplog.records)


def test_run_execution_unsubscribe_failures_surface_degraded_with_zero_guards_and_recover(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stop = threading.Event()
    threshold = execution.STREAM_SYNC_FAILING_AFTER_CONSECUTIVE
    unsub_faults: list[Exception] = [
        _ws_closed_error(),
        OSError("connection reset during unsubscribe"),
        AttributeError("'NoneType' object has no attribute 'send'"),
        RuntimeError("websocket already closed"),
        _ws_closed_error(),
    ]
    assert len(unsub_faults) == threshold
    nvda_unsub_attempts = {"sip": 0}
    nvda_subscribed = {"sip": False}

    class FlakyUnsubscribeStream:
        def __init__(self, *_args: Any, feed: DataFeed) -> None:
            self.feed = feed

        def subscribe_trades(self, _cb: Any, *symbols: str) -> None:
            if self.feed == DataFeed.SIP and "NVDA" in symbols:
                nvda_subscribed["sip"] = True

        def unsubscribe_trades(self, *symbols: str) -> None:
            if self.feed == DataFeed.SIP and "NVDA" in symbols:
                idx = nvda_unsub_attempts["sip"]
                nvda_unsub_attempts["sip"] += 1
                if idx < len(unsub_faults):
                    raise unsub_faults[idx]

        def run(self) -> None:
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    manifest_path = tmp_path / "live_whole_market_movers_manifest.json"
    _write_mover_manifest(manifest_path, ["NVDA"])

    ticks = {"count": 0}

    def on_tick() -> None:
        ticks["count"] += 1
        # Tick 1 subscribes NVDA cleanly; before Tick 2 remove NVDA so unsubscribe runs.
        if ticks["count"] == 2:
            _write_mover_manifest(manifest_path, [])
        if ticks["count"] > threshold + 3:
            stop.set()

    captured: list[dict[str, Any]] = []
    _setup_run_execution_harness(
        tmp_path,
        monkeypatch,
        stream_cls=FlakyUnsubscribeStream,
        on_wait_tick=on_tick,
        captured_statuses=captured,
    )

    with caplog.at_level(logging.INFO, logger=execution.LOG.name):
        execution.run_execution(tmp_path, stop=stop)

    assert nvda_subscribed["sip"] is True
    assert nvda_unsub_attempts["sip"] == threshold + 1
    assert all(snap["active_positions_count"] == 0 for snap in captured)

    degraded_snaps = [s for s in captured if s["status"] == "STREAM_SYNC_DEGRADED"]
    assert degraded_snaps, "Expected STREAM_SYNC_DEGRADED after sustained unsubscribe faults"
    degraded = degraded_snaps[0]
    assert degraded["stream_sync_health"]["status"] == "FAILING"
    assert degraded["stream_sync_health"]["consecutive_failures"] == threshold
    assert degraded["stream_sync_health"]["last_operation"] == "unsubscribe_trades"
    assert degraded["stream_sync_health"]["pending_remove_count"] == 1
    assert degraded["supervision_faults"]["stream_sync_consecutive"] == threshold
    assert degraded["supervision_faults"]["stream_sync"] == threshold

    degraded_idx = captured.index(degraded)
    recovered_snaps = [
        s
        for s in captured[degraded_idx + 1 :]
        if s["status"] != "STOPPED" and s["stream_sync_health"]["status"] == "OK"
    ]
    assert recovered_snaps, "Expected recovery snapshot after stream unsubscribe succeeded"
    recovered = recovered_snaps[0]
    assert recovered["status"] == "AWAITING_MARKET_DATA"
    assert recovered["supervision_faults"]["stream_sync_consecutive"] == 0
    assert recovered["supervision_faults"]["stream_sync"] == threshold
    assert recovered["stream_sync_health"]["consecutive_failures"] == 0
    assert recovered["stream_sync_health"]["pending_remove_count"] == 0
    assert recovered["stream_sync_health"]["last_clean_sync_utc"] is not None

    assert any("STREAM_SYNC_DEGRADED" in rec.getMessage() for rec in caplog.records)


def test_run_execution_desired_contraction_clears_stream_sync_degraded_and_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """P2-1: Contracting desired symbols to empty clears sticky STREAM_SYNC_DEGRADED."""
    stop = threading.Event()
    threshold = execution.STREAM_SYNC_FAILING_AFTER_CONSECUTIVE
    nvda_attempts = {"sip": 0}

    class AlwaysFailingSubscribeStream:
        def __init__(self, *_args: Any, feed: DataFeed) -> None:
            self.feed = feed

        def subscribe_trades(self, _cb: Any, *symbols: str) -> None:
            if self.feed == DataFeed.SIP and "NVDA" in symbols:
                nvda_attempts["sip"] += 1
                raise _ws_closed_error()

        def run(self) -> None:
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    manifest_path = tmp_path / "live_whole_market_movers_manifest.json"
    _write_mover_manifest(manifest_path, ["NVDA"])

    ticks = {"count": 0}

    def on_tick() -> None:
        ticks["count"] += 1
        # After `threshold` failing ticks enter STREAM_SYNC_DEGRADED, drop NVDA from desired.
        if ticks["count"] == threshold + 1:
            _write_mover_manifest(manifest_path, [])
        if ticks["count"] > threshold + 2:
            stop.set()

    captured: list[dict[str, Any]] = []
    _setup_run_execution_harness(
        tmp_path,
        monkeypatch,
        stream_cls=AlwaysFailingSubscribeStream,
        on_wait_tick=on_tick,
        captured_statuses=captured,
    )

    with caplog.at_level(logging.INFO, logger=execution.LOG.name):
        execution.run_execution(tmp_path, stop=stop)

    assert nvda_attempts["sip"] == threshold
    degraded_snaps = [s for s in captured if s["status"] == "STREAM_SYNC_DEGRADED"]
    assert degraded_snaps, "Expected STREAM_SYNC_DEGRADED before desired-set contraction"
    degraded = degraded_snaps[0]
    assert degraded["stream_sync_health"]["status"] == "FAILING"
    assert degraded["stream_sync_health"]["pending_add_count"] == 1
    assert degraded["stream_sync_health"]["consecutive_failures"] == threshold

    degraded_idx = captured.index(degraded)
    cleared_snaps = [
        s
        for s in captured[degraded_idx + 1 :]
        if s["status"] != "STOPPED" and s["stream_sync_health"]["status"] == "OK"
    ]
    assert cleared_snaps, "Expected desired-set contraction to clear STREAM_SYNC_DEGRADED"
    cleared = cleared_snaps[0]
    assert cleared["status"] == "AWAITING_MARKET_DATA"
    assert cleared["stream_sync_health"]["consecutive_failures"] == 0
    assert cleared["stream_sync_health"]["pending_add_count"] == 0
    assert cleared["stream_sync_health"]["pending_remove_count"] == 0
    assert cleared["supervision_faults"]["stream_sync_consecutive"] == 0
    assert cleared["stream_sync_health"]["last_clean_sync_utc"] is not None
    assert any("Market-data stream sync recovered" in rec.getMessage() for rec in caplog.records)


def test_sync_market_data_streams_real_stock_data_stream_failed_subscribe_rolls_back_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-2: Real StockDataStream._subscribe mutates _handlers pre-send; rollback on WS error."""
    stream = StockDataStream("test-key", "test-secret", feed=DataFeed.SIP)
    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def _run_loop() -> None:
        asyncio.set_event_loop(loop)
        ready.set()
        loop.run_forever()

    loop_thread = threading.Thread(target=_run_loop, daemon=True)
    loop_thread.start()
    assert ready.wait(5)

    try:
        stream._loop = loop
        stream._running = True
        send_outcomes: list[Exception | None] = [
            _ws_closed_error(),  # Part A tick 1: trades subscribe send fails
            None,  # Part A tick 2: trades subscribe retry succeeds
            None,  # Part B tick 1: trades subscribe for MSFT succeeds
            _ws_closed_error(),  # Part B tick 1: bars subscribe for MSFT fails
            None,  # Part B tick 2: bars subscribe retry for MSFT succeeds
        ]
        send_calls = {"count": 0}

        async def _fake_send_subscribe_msg() -> None:
            send_calls["count"] += 1
            outcome = send_outcomes.pop(0) if send_outcomes else None
            if outcome is not None:
                raise outcome

        monkeypatch.setattr(stream, "_send_subscribe_msg", _fake_send_subscribe_msg)

        watching: set[str] = set()
        errors_1: list[dict[str, Any]] = []
        added_1, removed_1 = execution.sync_market_data_streams(
            {DataFeed.SIP: stream},
            desired={"NVDA"},
            watching=watching,
            trade_callbacks={DataFeed.SIP: _noop_cb},
            sync_errors=errors_1,
        )
        assert added_1 == set()
        assert removed_1 == set()
        assert watching == set()
        assert len(errors_1) == 1
        assert errors_1[0]["operation"] == "subscribe_trades"
        # Rollback removed the pre-send _handlers["trades"]["NVDA"] write.
        assert "NVDA" not in stream._handlers["trades"]

        # Retry succeeds and populates _handlers["trades"]["NVDA"].
        errors_2: list[dict[str, Any]] = []
        added_2, _ = execution.sync_market_data_streams(
            {DataFeed.SIP: stream},
            desired={"NVDA"},
            watching=watching,
            trade_callbacks={DataFeed.SIP: _noop_cb},
            sync_errors=errors_2,
        )
        assert added_2 == {"NVDA"}
        assert watching == {"NVDA"}
        assert errors_2 == []
        assert stream._handlers["trades"]["NVDA"] is _noop_cb

        # Part B: Multi-channel partial failure rolls back only the failed channel ("bars")
        # and retries only that missing channel on the next tick.
        stream._handlers["bars"]["NVDA"] = _noop_cb
        errors_3: list[dict[str, Any]] = []
        added_3, _ = execution.sync_market_data_streams(
            {DataFeed.SIP: stream},
            desired={"NVDA", "MSFT"},
            watching=watching,
            trade_callbacks={DataFeed.SIP: _noop_cb},
            bar_callbacks={DataFeed.SIP: _noop_cb},
            sync_errors=errors_3,
        )
        assert added_3 == set()
        assert watching == {"NVDA"}
        assert len(errors_3) == 1
        assert errors_3[0]["operation"] == "subscribe_bars"
        assert stream._handlers["trades"]["MSFT"] is _noop_cb
        assert "MSFT" not in stream._handlers["bars"]

        calls_before_retry = send_calls["count"]
        errors_4: list[dict[str, Any]] = []
        added_4, _ = execution.sync_market_data_streams(
            {DataFeed.SIP: stream},
            desired={"NVDA", "MSFT"},
            watching=watching,
            trade_callbacks={DataFeed.SIP: _noop_cb},
            bar_callbacks={DataFeed.SIP: _noop_cb},
            sync_errors=errors_4,
        )
        assert send_calls["count"] - calls_before_retry == 1
        assert added_4 == {"MSFT"}
        assert watching == {"NVDA", "MSFT"}
        assert errors_4 == []
        assert stream._handlers["bars"]["MSFT"] is _noop_cb
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=5)
        loop.close()


@pytest.mark.parametrize("track_handlers", [False, True])
def test_sync_market_data_streams_single_feed_failed_add_does_not_drop_deltas(
    track_handlers: bool,
) -> None:
    """P2-3 (single-feed): Failed subscribe batch never silently drops remaining adds/removes."""
    stream = _StubDataStream(
        fail_subscribe={"subscribe_trades": [None, None, _ws_closed_error()]},
        track_handlers=track_handlers,
    )
    streams = {DataFeed.SIP: stream}
    callbacks = {DataFeed.SIP: _noop_cb}
    watching: set[str] = set()
    feed_watching: dict[DataFeed, set[str]] = {DataFeed.SIP: set()}

    # Seed OLD cleanly (consumes first `None` in fail_subscribe).
    init_added, _ = execution.sync_market_data_streams(
        streams,
        desired={"OLD"},
        watching=watching,
        trade_callbacks=callbacks,
        feed_watching=feed_watching,
    )
    assert init_added == {"OLD"}
    assert watching == {"OLD"}

    # Tick 1: NEW1 succeeds (batch 1), NEW2 fails (batch 2), OLD remove deferred.
    errors_1: list[dict[str, Any]] = []
    added_1, removed_1 = execution.sync_market_data_streams(
        streams,
        desired={"NEW1", "NEW2"},
        watching=watching,
        trade_callbacks=callbacks,
        chunk_size=1,
        sync_errors=errors_1,
        feed_watching=feed_watching,
    )
    assert added_1 == {"NEW1"}
    assert removed_1 == set()
    assert watching == {"OLD", "NEW1"}
    assert len(errors_1) == 1

    pending = execution._stream_feed_sync_deltas(
        streams,
        desired={"NEW1", "NEW2"},
        watching=watching,
        feed_watching=feed_watching,
        trade_callbacks=callbacks,
    )
    assert pending[DataFeed.SIP] == ({"NEW2"}, {"OLD"})

    # Tick 2: Stream recovers and finishes both NEW2 subscribe and OLD unsubscribe.
    errors_2: list[dict[str, Any]] = []
    added_2, removed_2 = execution.sync_market_data_streams(
        streams,
        desired={"NEW1", "NEW2"},
        watching=watching,
        trade_callbacks=callbacks,
        chunk_size=1,
        sync_errors=errors_2,
        feed_watching=feed_watching,
    )
    assert added_2 == {"NEW2"}
    assert removed_2 == {"OLD"}
    assert watching == {"NEW1", "NEW2"}
    assert feed_watching[DataFeed.SIP] == {"NEW1", "NEW2"}
    assert errors_2 == []


@pytest.mark.parametrize("track_handlers", [False, True])
def test_sync_market_data_streams_cross_feed_failed_carryover_never_drops_symbol(
    track_handlers: bool,
) -> None:
    """P2-3 (cross-feed): Per-feed tracking prevents silent drop or orphan leak across feeds."""
    iex_stream = _StubDataStream(track_handlers=track_handlers)
    sip_stream = _StubDataStream(
        fail_subscribe={
            "subscribe_trades": [
                None,  # initial OLD subscribe
                None,  # tick 1 AAPL subscribe
                _ws_closed_error(),  # tick 1 NVDA subscribe fails on SIP while IEX succeeds
                None,  # tick 2 NVDA retry succeeds
                _ws_closed_error(),  # tick 3 TSLA subscribe fails on SIP while IEX succeeds
            ]
        },
        track_handlers=track_handlers,
    )
    streams = {DataFeed.IEX: iex_stream, DataFeed.SIP: sip_stream}
    callbacks = {DataFeed.IEX: _noop_cb, DataFeed.SIP: _noop_cb}
    watching: set[str] = set()
    feed_watching: dict[DataFeed, set[str]] = {DataFeed.IEX: set(), DataFeed.SIP: set()}

    init_added, _ = execution.sync_market_data_streams(
        streams,
        desired={"OLD"},
        watching=watching,
        trade_callbacks=callbacks,
        feed_watching=feed_watching,
    )
    assert init_added == {"OLD"}

    # Tick 1: IEX finishes AAPL + NVDA add and OLD remove; SIP fails on NVDA and defers OLD.
    errors_1: list[dict[str, Any]] = []
    added_1, removed_1 = execution.sync_market_data_streams(
        streams,
        desired={"AAPL", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        chunk_size=1,
        sync_errors=errors_1,
        feed_watching=feed_watching,
    )
    assert added_1 == {"AAPL"}
    assert removed_1 == set()
    assert watching == {"OLD", "AAPL"}
    assert len(errors_1) == 1
    assert errors_1[0]["feed"] == "sip"
    assert feed_watching[DataFeed.IEX] == {"AAPL", "NVDA"}
    assert feed_watching[DataFeed.SIP] == {"OLD", "AAPL"}

    post_1 = execution._stream_feed_sync_deltas(
        streams,
        desired={"AAPL", "NVDA"},
        watching=watching,
        feed_watching=feed_watching,
        trade_callbacks=callbacks,
    )
    assert post_1[DataFeed.IEX] == (set(), set())
    assert post_1[DataFeed.SIP] == ({"NVDA"}, {"OLD"})

    # Tick 2: SIP recovers; IEX receives zero redundant calls while SIP finishes NVDA + OLD.
    iex_sub_before = len(iex_stream.subscribe_calls)
    iex_unsub_before = len(iex_stream.unsubscribe_calls)
    errors_2: list[dict[str, Any]] = []
    added_2, removed_2 = execution.sync_market_data_streams(
        streams,
        desired={"AAPL", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        chunk_size=1,
        sync_errors=errors_2,
        feed_watching=feed_watching,
    )
    assert len(iex_stream.subscribe_calls) == iex_sub_before
    assert len(iex_stream.unsubscribe_calls) == iex_unsub_before
    assert added_2 == {"NVDA"}
    assert removed_2 == {"OLD"}
    assert watching == {"AAPL", "NVDA"}
    assert feed_watching[DataFeed.IEX] == {"AAPL", "NVDA"}
    assert feed_watching[DataFeed.SIP] == {"AAPL", "NVDA"}
    assert errors_2 == []

    # Tick 3 + 4: IEX adds TSLA while SIP fails on TSLA; desired contracts back to {AAPL, NVDA}.
    # IEX must cleanly unsubscribe TSLA instead of leaking an orphan subscription.
    errors_3: list[dict[str, Any]] = []
    added_3, _ = execution.sync_market_data_streams(
        streams,
        desired={"AAPL", "NVDA", "TSLA"},
        watching=watching,
        trade_callbacks=callbacks,
        sync_errors=errors_3,
        feed_watching=feed_watching,
    )
    assert added_3 == set()
    assert len(errors_3) == 1
    assert feed_watching[DataFeed.IEX] == {"AAPL", "NVDA", "TSLA"}
    assert feed_watching[DataFeed.SIP] == {"AAPL", "NVDA"}

    errors_4: list[dict[str, Any]] = []
    added_4, removed_4 = execution.sync_market_data_streams(
        streams,
        desired={"AAPL", "NVDA"},
        watching=watching,
        trade_callbacks=callbacks,
        sync_errors=errors_4,
        feed_watching=feed_watching,
    )
    assert added_4 == set()
    assert removed_4 == set()
    assert errors_4 == []
    assert feed_watching[DataFeed.IEX] == {"AAPL", "NVDA"}
    assert feed_watching[DataFeed.SIP] == {"AAPL", "NVDA"}
    assert ("unsubscribe_trades", ("TSLA",)) in iex_stream.unsubscribe_calls


def test_run_execution_cross_feed_partial_failure_stays_retrying_until_all_feeds_converge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P2-3 (run_execution): BOATS succeeding while SIP fails never reports OK prematurely."""
    stop = threading.Event()
    sub_attempts = {DataFeed.SIP: 0, DataFeed.BOATS: 0}

    class CrossFeedFlakyStream:
        def __init__(self, *_args: Any, feed: DataFeed) -> None:
            self.feed = feed

        def subscribe_trades(self, _cb: Any, *symbols: str) -> None:
            if "NVDA" in symbols:
                sub_attempts[self.feed] += 1
                if self.feed == DataFeed.SIP and sub_attempts[self.feed] <= 2:
                    raise _ws_closed_error()

        def run(self) -> None:
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    manifest_path = tmp_path / "live_whole_market_movers_manifest.json"
    _write_mover_manifest(manifest_path, ["NVDA"])

    ticks = {"count": 0}

    def on_tick() -> None:
        ticks["count"] += 1
        if ticks["count"] > 4:
            stop.set()

    captured: list[dict[str, Any]] = []
    _setup_run_execution_harness(
        tmp_path,
        monkeypatch,
        stream_cls=CrossFeedFlakyStream,
        on_wait_tick=on_tick,
        captured_statuses=captured,
    )

    execution.run_execution(tmp_path, stop=stop)

    # BOATS subscribed once and was never redundantly re-subscribed while SIP retried twice.
    assert sub_attempts[DataFeed.BOATS] == 1
    assert sub_attempts[DataFeed.SIP] == 3

    retrying_snaps = [s for s in captured if s["stream_sync_health"]["status"] == "RETRYING"]
    assert retrying_snaps, "Expected RETRYING while SIP still lacks NVDA despite BOATS succeeding"
    assert retrying_snaps[0]["stream_sync_health"]["pending_add_count"] == 1
    assert retrying_snaps[0]["stream_sync_health"]["last_feed"] == "sip"

    first_retrying_idx = captured.index(retrying_snaps[0])
    ok_after_retry = [
        s
        for s in captured[first_retrying_idx + 1 :]
        if s["status"] != "STOPPED" and s["stream_sync_health"]["status"] == "OK"
    ]
    assert ok_after_retry, "Expected OK only after SIP converged"
    assert ok_after_retry[0]["stream_sync_health"]["pending_add_count"] == 0
    assert ok_after_retry[0]["stream_sync_health"]["consecutive_failures"] == 0
    assert ok_after_retry[0]["stream_sync_health"]["failures_total"] == 2
