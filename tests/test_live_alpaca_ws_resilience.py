"""Regression tests for Alpaca websocket subscribe/unsubscribe drop resilience (Item 695)."""

from __future__ import annotations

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
