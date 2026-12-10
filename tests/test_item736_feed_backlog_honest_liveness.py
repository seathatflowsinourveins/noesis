"""Item 736: stream consumer backlog, honest feed liveness and event-time guard staleness.

Three parts, each driven through the supervisor's own loop on the broker simulator wherever the
behaviour lives inside ``run_execution``:

* A (throughput): no stream handler publishes the terminal feed snapshot, quotes and bars are
  handled on the stream's event loop without a thread hop, and the buffer readers build outside
  the buffer lock from a copy taken under it.
* B (honest liveness): every valid print stamps feed liveness in event time before the entry
  gate, one predicate decides SUPERVISING vs AWAITING_MARKET_DATA on every path, and the lag is
  published. Liveness is never stamped with receive time.
* C (guard staleness): a guard's price ages in event time, so a stream that runs late triggers
  the REST fallback and DATA_STALE instead of looking fresh.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import inspect
import os
import sys
import threading
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import polars as pl
import pytest
from alpaca.data.enums import DataFeed
from tests import test_live_tiers as tiers

from tier0_sota.live import execution, terminal_feed_store

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_STATUS = "paper_farm_execution_status.json"
_NOW = datetime(2026, 9, 15, 15, 0, tzinfo=UTC)


def _ago(seconds: float) -> datetime:
    return datetime.now(UTC) - timedelta(seconds=seconds)


def _status_docs(run: SimpleNamespace) -> list[dict[str, Any]]:
    return list(run.drive.docs.get(_STATUS, []))


def _statuses(run: SimpleNamespace) -> list[str]:
    return [str(doc["status"]) for doc in _status_docs(run)]


# ---------------------------------------------------------------------------------------------
# Part B: the predicate
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("age_secs", "expected"),
    [
        (0.0, "SUPERVISING"),
        (30.0, "SUPERVISING"),
        (59.999, "SUPERVISING"),
        (60.0, "AWAITING_MARKET_DATA"),
        (120.0, "AWAITING_MARKET_DATA"),
        (-1.0, "SUPERVISING"),
        (-1.001, "AWAITING_MARKET_DATA"),
        (-600.0, "AWAITING_MARKET_DATA"),
    ],
)
def test_classify_feed_status_is_bounded_on_both_sides_in_event_time(
    age_secs: float, expected: str
) -> None:
    assert execution.FEED_LIVENESS_MAX_AGE_SECS == 60.0
    assert execution.FEED_PRINT_FUTURE_TOLERANCE_SECS == 1.0
    stamp = _NOW - timedelta(seconds=age_secs)
    assert execution.classify_feed_status("RTH", stamp, _NOW) == expected
    # A naive stamp is read as UTC, the same way the guard reads exchange timestamps.
    assert execution.classify_feed_status("RTH", stamp.replace(tzinfo=None), _NOW) == expected


def test_classify_feed_status_without_a_print_or_with_a_closed_session() -> None:
    assert execution.classify_feed_status("RTH", None, _NOW) == "AWAITING_MARKET_DATA"
    assert execution.classify_feed_status("OVERNIGHT", None, _NOW) == "AWAITING_MARKET_DATA"
    assert execution.classify_feed_status("CLOSED", _NOW, _NOW) == "CLOSED"
    assert execution.classify_feed_status("CLOSED", None, _NOW) == "CLOSED"
    assert frozenset({"AWAITING_MARKET_DATA", "SUPERVISING"}) == execution.FEED_STATUSES


# ---------------------------------------------------------------------------------------------
# Part B: the entry window is unchanged (LIVE strictly 0..5 s)
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("age_secs", "fresh"),
    [(-0.1, False), (0.0, True), (2.5, True), (5.0, True), (5.01, False), (15.0, False)],
)
def test_live_entry_print_window_stays_zero_to_five_seconds(age_secs: float, fresh: bool) -> None:
    assert execution.ENTRY_PRINT_MAX_AGE_SECS == 5.0
    buffer = execution.LiveMTFSyncBuffer()
    stamp = _NOW - timedelta(seconds=age_secs)
    # A buffer that has just recorded the print must not widen LIVE's window either.
    buffer.on_trade(SimpleNamespace(symbol="NVDA", price=100.0, size=1, timestamp=stamp))
    for buf in (None, buffer):
        assert (
            execution.is_entry_print_fresh(
                stamp, now_utc=_NOW, is_live=True, mtf_sync_buffer=buf, symbol="NVDA"
            )
            is fresh
        )


def test_paper_entry_print_window_needs_the_buffer_past_five_seconds() -> None:
    def fresh(age_secs: float, *, recorded: bool) -> bool:
        stamp = _NOW - timedelta(seconds=age_secs)
        buffer = execution.LiveMTFSyncBuffer()
        if recorded:
            buffer.on_trade(SimpleNamespace(symbol="NVDA", price=100.0, size=1, timestamp=stamp))
        return execution.is_entry_print_fresh(
            stamp, now_utc=_NOW, is_live=False, mtf_sync_buffer=buffer, symbol="NVDA"
        )

    for recorded in (False, True):
        assert fresh(-1.0, recorded=recorded) is True
        assert fresh(5.0, recorded=recorded) is True
        assert fresh(-1.01, recorded=recorded) is False
        assert fresh(15.01, recorded=recorded) is False
    # Between 5 s and 15 s PAPER takes the print only when the buffer holds WS activity that
    # recent for the symbol, which the print itself supplies once the buffer has recorded it.
    assert fresh(15.0, recorded=True) is True
    assert fresh(15.0, recorded=False) is False
    assert fresh(5.01, recorded=False) is False


def test_live_supervisor_rejects_a_print_older_than_five_seconds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LIVE at ``handle()`` level: a 5.01 s print stamps liveness and is refused for entry."""

    def run_with_print_age(case: str, age_secs: float) -> SimpleNamespace:
        def run(stream: Any) -> None:
            drive = stream.drive
            assert drive.candidates_built.wait(15), "the supervisor never completed a refresh"
            if stream.feed is drive.feed:
                try:
                    for symbol in drive.prints:
                        trade = SimpleNamespace(
                            symbol=symbol, price=100.0, timestamp=_ago(age_secs)
                        )
                        asyncio.run(stream.callback(trade))
                finally:
                    drive.prints_delivered.set()
            assert drive.prints_delivered.wait(15), "the active feed never delivered its prints"

        monkeypatch.setattr(tiers._ScriptedTradeStream, "run", run)
        return tiers._drive_live_supervisor(
            tmp_path / case, opt_in=True, grant_at_candidate_build=True
        )

    fresh = run_with_print_age("fresh", 0.0)
    assert fresh.status["paper_only"] is False
    # Control: with a fresh print the candidate reaches the admission path.
    assert fresh.hold_site == "before submit"
    assert fresh.status["tick_admission_skips"].get("STALE_ENTRY_PRINT", 0) == 0

    late = run_with_print_age("late", 5.01)
    assert late.status["paper_only"] is False
    assert late.status["tick_admission_skips"]["STALE_ENTRY_PRINT"] == 1
    assert late.sim.calls("get_asset") == [] and late.hold_site != "before submit"
    assert late.sim.mutating_call_count == 0 and late.lane.counters["orders_submitted"] == 0
    # The same print still says the feed is alive: liveness is not entry admission.
    assert list(late.status["last_trade_utc"]) == [late.feed.value]
    assert 5.0 < late.status["feed_lag_secs"][late.feed.value] < 20.0


# ---------------------------------------------------------------------------------------------
# Part B: through the supervisor loop
# ---------------------------------------------------------------------------------------------


def _paper_run(
    root: Path,
    *,
    ticks: int,
    script: dict[int, Any],
    constants: dict[str, Any] | None = None,
) -> tuple[SimpleNamespace, dict[str, Any], str]:
    sims = tiers._paper_sims()
    scan_doc, symbol, _side = tiers._scan_with_one_mover("RTH", "LONG")
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
    run = tiers._run_p3_supervisor(
        root,
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=ticks,
        scan_doc=scan_doc,
        script=script,
        constants=constants,
    )
    return run, sims, symbol


def test_feed_liveness_is_stamped_before_the_entry_freshness_gate(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def late_candidate_print(ctx: SimpleNamespace) -> None:
        seen["stamp"] = _ago(30)
        ctx.sip.deliver(seen["symbol"], "100.00", seen["stamp"])

    sims = tiers._paper_sims()
    scan_doc, symbol, _side = tiers._scan_with_one_mover("RTH", "LONG")
    seen["symbol"] = symbol
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
    run = tiers._run_p3_supervisor(
        tmp_path,
        sims,
        session="RTH",
        cadence=3600.0,
        ticks=4,
        scan_doc=scan_doc,
        script={2: late_candidate_print},
        constants={"STATUS_HEARTBEAT_SECS": 0.0},
    )
    # A 30 s-old print is no entry print (PAPER takes at most 15 s): counted, nothing sent.
    assert tiers._entry_submits(sims, symbol) == []
    assert run.status["tick_admission_skips"] == {"STALE_ENTRY_PRINT": 1}
    # It is a print on the active feed all the same, 30 s old in event time: the feed is alive.
    assert run.status["last_trade_utc"] == {"sip": seen["stamp"].isoformat()}
    assert run.status["active_feed"] == "sip"
    assert 29.0 < run.status["feed_lag_secs"]["sip"] < 45.0
    statuses = _statuses(run)
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    assert "SUPERVISING" in statuses
    assert run.status["entry_fault"] is False and run.status["supervision_faults"]["process"] == 0


def test_stream_lagged_two_minutes_reports_awaiting_market_data(tmp_path: Path) -> None:
    """Prints received now but made 120 s ago are a backlog, never a live feed."""

    def lagged_prints(ctx: SimpleNamespace) -> None:
        for _ in range(5):
            ctx.sip.deliver("SPY", "500.00", _ago(120))

    run, _sims, _symbol = _paper_run(
        tmp_path,
        ticks=6,
        script=dict.fromkeys((2, 3, 4, 5), lagged_prints),
        constants={"STATUS_HEARTBEAT_SECS": 0.0},
    )
    statuses = _statuses(run)
    assert "SUPERVISING" not in statuses and "ORDER_ACKNOWLEDGED" not in statuses
    assert set(statuses) == {"AWAITING_MARKET_DATA", "STOPPED"}
    # The prints were taken and stamped in event time; the lag says how far behind they run.
    assert list(run.status["last_trade_utc"]) == ["sip"]
    assert run.status["active_feed"] == "sip"
    assert 119.0 < run.status["feed_lag_secs"]["sip"] < 135.0
    lags = [doc["feed_lag_secs"].get("sip") for doc in _status_docs(run)]
    assert all(lag is None or lag > 119.0 for lag in lags) and any(lags)


def test_future_stamped_print_does_not_stamp_or_pin_liveness(tmp_path: Path) -> None:
    seen: dict[str, Any] = {}

    def from_the_future(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC) + timedelta(minutes=10))

    def genuine(ctx: SimpleNamespace) -> None:
        seen["before"] = dict(ctx.drive.docs[_STATUS][-1]["last_trade_utc"])
        seen["stamp"] = datetime.now(UTC)
        ctx.sip.deliver("SPY", "500.00", seen["stamp"])

    run, _sims, _symbol = _paper_run(
        tmp_path,
        ticks=6,
        script={2: from_the_future, 4: genuine},
        constants={"STATUS_HEARTBEAT_SECS": 0.0},
    )
    statuses = _statuses(run)
    # While only the future-stamped print had been seen, nothing was stamped and nothing live.
    assert seen["before"] == {}
    first_live = statuses.index("SUPERVISING")
    assert all(doc["last_trade_utc"] == {} for doc in _status_docs(run)[:first_live])
    # One bad stamp did not hold the clock ten minutes ahead: the next real print stamps it.
    assert run.status["last_trade_utc"] == {"sip": seen["stamp"].isoformat()}
    assert 0.0 <= run.status["feed_lag_secs"]["sip"] < 15.0


def _touch_a_ledger(ctx: SimpleNamespace) -> None:
    """Change one account ledger's stat signature, as an observer write does."""
    for acct in ctx.farm.required_accounts:
        ledger = Path(ctx.farm.manifest_dir) / execution._duckdb_filename(acct)
        if ledger.is_file():
            stat = ledger.stat()
            os.utime(ledger, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
            return
    raise AssertionError("no account ledger exists to touch")


@pytest.mark.parametrize(("print_age_secs", "expect_supervising"), [(300.0, False), (1.0, True)])
def test_same_generation_ledger_change_reports_what_the_feed_says(
    tmp_path: Path, print_age_secs: float, expect_supervising: bool
) -> None:
    """A ledger write inside one scan generation used to report SUPERVISING unconditionally."""
    real_merge = execution._merge_scanner_candidate_rows
    merges: list[str] = []

    def counting_merge(*args: Any, **kwargs: Any) -> Any:
        merges.append("merge")
        return real_merge(*args, **kwargs)

    def one_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", _ago(print_age_secs))

    with mock.patch.object(execution, "_merge_scanner_candidate_rows", counting_merge):
        # The default 5 s heartbeat never fires in a run of milliseconds: after the first full
        # pass the only path that can report a feed state is the same-generation one.
        run, _sims, _symbol = _paper_run(
            tmp_path, ticks=5, script={2: one_print, 3: _touch_a_ledger}
        )
    # One full pass built the candidates, and the ledger change drove one same-generation pass.
    assert len(merges) == 2
    statuses = _statuses(run)
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    assert ("SUPERVISING" in statuses) is expect_supervising
    assert run.status["reconcile_health"]["status"] == "OK"
    assert run.status["supervision_faults"]["reconcile"] == 0


def test_heartbeat_follows_the_feed_without_a_new_scan_generation(tmp_path: Path) -> None:
    real_merge = execution._merge_scanner_candidate_rows
    merges: list[str] = []

    def counting_merge(*args: Any, **kwargs: Any) -> Any:
        merges.append("merge")
        return real_merge(*args, **kwargs)

    def fresh_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC))

    def let_the_print_age(_ctx: SimpleNamespace) -> None:
        time.sleep(0.6)

    with mock.patch.object(execution, "_merge_scanner_candidate_rows", counting_merge):
        run, _sims, _symbol = _paper_run(
            tmp_path,
            ticks=7,
            script={3: fresh_print, 5: let_the_print_age},
            constants={"STATUS_HEARTBEAT_SECS": 0.0, "FEED_LIVENESS_MAX_AGE_SECS": 0.5},
        )
    assert len(merges) == 1  # one scan generation, one full pass: the rest are heartbeats
    statuses = _statuses(run)
    live = statuses.index("SUPERVISING")
    # Recovery: AWAITING until the print, SUPERVISING on the heartbeat after it.
    assert live >= 1 and set(statuses[:live]) == {"AWAITING_MARKET_DATA"}
    # And honesty the other way: once the newest print is too old, the heartbeat says so.
    assert "AWAITING_MARKET_DATA" in statuses[live:]
    assert statuses[-2] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"


# ---------------------------------------------------------------------------------------------
# Part A: nothing heavy on the stream handler path
# ---------------------------------------------------------------------------------------------


class _FullStream(tiers._P3Stream):
    """A ``_P3Stream`` that also takes quote, bar, updated-bar and status subscriptions."""

    def __init__(self, drive: Any, drops: int, quits: bool = False) -> None:
        super().__init__(drive, drops, quits)
        self.quote_cb: Any = None
        self.bar_cb: Any = None
        self.updated_bar_cb: Any = None
        self.status_cb: Any = None
        self.bar_symbols: set[str] = set()

    def subscribe_quotes(self, callback: Any, *symbols: str) -> None:
        del symbols
        self.quote_cb = callback

    def subscribe_bars(self, callback: Any, *symbols: str) -> None:
        self.bar_cb = callback
        self.bar_symbols.update(symbols)

    def subscribe_updated_bars(self, callback: Any, *symbols: str) -> None:
        del symbols
        self.updated_bar_cb = callback

    def subscribe_trading_statuses(self, callback: Any, *symbols: str) -> None:
        del symbols
        self.status_cb = callback

    def unsubscribe_quotes(self, *symbols: str) -> None:
        del symbols

    def unsubscribe_bars(self, *symbols: str) -> None:
        del symbols

    def unsubscribe_updated_bars(self, *symbols: str) -> None:
        del symbols

    def unsubscribe_trading_statuses(self, *symbols: str) -> None:
        del symbols


def _quote(symbol: str = "SPY") -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol, bid_price=500.0, ask_price=500.02, timestamp=datetime.now(UTC)
    )


def _bar(symbol: str, minutes_ago: int = 1) -> SimpleNamespace:
    start = (datetime.now(UTC) - timedelta(minutes=minutes_ago)).replace(second=0, microsecond=0)
    return SimpleNamespace(
        symbol=symbol,
        open=500.0,
        high=500.5,
        low=499.5,
        close=500.2,
        volume=1000,
        vwap=500.1,
        trade_count=10,
        timestamp=start,
    )


def _caller_names() -> set[str]:
    names: set[str] = set()
    frame = sys._getframe(1)
    while frame is not None:
        names.add(frame.f_code.co_name)
        frame = frame.f_back
    return names


def _tick_publishes(publishes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in publishes if "publish_terminal_feed_if_changed" in r["callers"]]


def _run_with_full_streams(
    root: Path,
    *,
    ticks: int,
    script: dict[int, Any],
    publishes: list[dict[str, Any]],
    hops: list[str],
    scan_extra: dict[str, Any] | None = None,
    constants: dict[str, Any] | None = None,
) -> SimpleNamespace:
    """Run the PAPER supervisor on ``_FullStream`` streams, spying on publishes and thread hops.

    ``publishes`` gets one record per terminal snapshot publish (who called it, on which
    thread) and ``hops`` the name of every function handed to ``asyncio.to_thread``; a script
    step can read both while the run is in progress.
    """
    real_publish = terminal_feed_store.publish_terminal_feed_snapshot
    real_to_thread = asyncio.to_thread

    def spying_publish(*args: Any, **kwargs: Any) -> Any:
        publishes.append({"callers": _caller_names(), "thread": threading.get_ident()})
        return real_publish(*args, **kwargs)

    async def counting_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        hops.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    sims = tiers._paper_sims()
    scan_doc, symbol, _side = tiers._scan_with_one_mover("RTH", "LONG")
    scan_doc |= scan_extra or {}
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
    with (
        mock.patch.object(tiers, "_P3Stream", _FullStream),
        mock.patch.object(terminal_feed_store, "publish_terminal_feed_snapshot", spying_publish),
        mock.patch.object(asyncio, "to_thread", counting_to_thread),
    ):
        run = tiers._run_p3_supervisor(
            root,
            sims,
            session="RTH",
            cadence=3600.0,
            ticks=ticks,
            scan_doc=scan_doc,
            script=script,
            constants=constants,
        )
    return run


def test_no_stream_handler_publishes_the_snapshot_or_hops_a_thread_for_quotes_and_bars(
    tmp_path: Path,
) -> None:
    seen: dict[str, Any] = {}
    publishes: list[dict[str, Any]] = []
    hops: list[str] = []

    def flood(ctx: SimpleNamespace) -> None:
        sip = ctx.sip
        assert sip.quote_cb is not None and sip.bar_cb is not None
        assert sip.updated_bar_cb is not None and sip.status_cb is not None
        quotes = [_quote() for _ in range(5000)]
        bars = [_bar("SPY", minutes_ago=m) for m in range(1, 41)]
        status = SimpleNamespace(symbol="SPY", status_code="T", timestamp=datetime.now(UTC))

        async def deliver() -> None:
            for quote in quotes:
                await sip.quote_cb(quote)
            for bar in bars:
                await sip.bar_cb(bar)
                await sip.updated_bar_cb(bar)
            await sip.status_cb(status)

        seen["thread"] = threading.get_ident()
        seen["tick_publishes_before_flood"] = len(_tick_publishes(publishes))
        before = (len(publishes), len(hops))
        asyncio.run(deliver())
        seen["during_flood"] = (len(publishes) - before[0], len(hops) - before[1])
        # A trade still goes to a worker thread: that path takes the supervisor lock.
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC))
        seen["trade_hops"] = hops[before[1] :]

    run = _run_with_full_streams(
        tmp_path, ticks=6, script={3: flood}, publishes=publishes, hops=hops
    )

    # 5,000 quotes, 80 bars and a trading status went through the handlers: no snapshot was
    # published from any of them and none of them left the event loop for a worker thread.
    assert seen["during_flood"] == (0, 0)
    assert seen["trade_hops"] == ["process"] and set(hops) == {"process"}
    handler_names = {"process_quote", "process_bar", "process_updated_bar", "process", "handle"}
    assert all(not (record["callers"] & handler_names) for record in publishes)
    # The loop's tick publishes it instead, at most once a second, and only once the buffer
    # has changed: before the flood there was nothing to publish.
    assert seen["tick_publishes_before_flood"] == 0
    tick_publishes = _tick_publishes(publishes)
    assert 1 <= len(tick_publishes) <= 2
    assert all(record["thread"] == seen["thread"] for record in tick_publishes)
    # The handlers did their real work: the buffer took the quotes and bars.
    summary = run.status["mtf_sync_buffer_summary"]
    assert summary["quotes_count"] >= 1 and "1m" in summary["intervals_present"]
    assert run.status["supervision_faults"]["process"] == 0


def test_tick_publishes_only_after_the_buffer_changed(tmp_path: Path) -> None:
    seen: dict[str, int] = {}
    publishes: list[dict[str, Any]] = []

    def one_quote(ctx: SimpleNamespace) -> None:
        seen["tick_publishes_before"] = len(_tick_publishes(publishes))
        asyncio.run(ctx.sip.quote_cb(_quote()))

    run = _run_with_full_streams(
        tmp_path,
        ticks=8,
        script={4: one_quote},
        publishes=publishes,
        hops=[],
        constants={"TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS": 0.0},
    )
    # Three ticks ran before the quote with an unchanged buffer and published nothing; with the
    # throttle off, the one change is published exactly once and the idle ticks after it not.
    assert seen["tick_publishes_before"] == 0 and len(_tick_publishes(publishes)) == 1
    assert run.status["mtf_sync_buffer_summary"]["quotes_count"] == 1


def test_quote_handler_costs_less_than_the_thread_hop_it_used_to_pay(tmp_path: Path) -> None:
    """Per-message budget, relative to this machine: 20,000 quotes for less than a hop each."""
    seen: dict[str, float] = {}
    count = 20_000

    def measure(ctx: SimpleNamespace) -> None:
        quotes = [_quote() for _ in range(count)]

        async def through_the_handler() -> float:
            started = time.perf_counter()
            for quote in quotes:
                await ctx.sip.quote_cb(quote)
            return (time.perf_counter() - started) / count

        async def one_hop_each(hop_count: int = 2000) -> float:
            started = time.perf_counter()
            for _ in range(hop_count):
                await real_to_thread(_noop)
            return (time.perf_counter() - started) / hop_count

        seen["per_quote"] = asyncio.run(through_the_handler())
        seen["per_hop"] = asyncio.run(one_hop_each())

    real_to_thread = asyncio.to_thread
    hops: list[str] = []
    run = _run_with_full_streams(tmp_path, ticks=4, script={2: measure}, publishes=[], hops=hops)
    assert hops == []  # no quote left the event loop
    assert seen["per_quote"] < seen["per_hop"], seen
    assert run.status["mtf_sync_buffer_summary"]["quotes_count"] == 1


def _noop() -> None:
    return None


def test_bar_handler_reads_the_keep_set_without_the_supervisor_lock(tmp_path: Path) -> None:
    """PAPER split wildcard: a watched symbol's bar is kept, an unwatched one dropped, inline."""
    seen: dict[str, Any] = {}

    def bars(ctx: SimpleNamespace) -> None:
        async def deliver() -> None:
            await ctx.sip.bar_cb(_bar("SPY"))
            await ctx.sip.bar_cb(_bar("ZZZZ"))

        seen["bar_symbols"] = set(ctx.sip.bar_symbols)
        asyncio.run(deliver())

    hops: list[str] = []
    run = _run_with_full_streams(
        tmp_path,
        ticks=5,
        script={3: bars},
        publishes=[],
        hops=hops,
        scan_extra={"market_wide_ws_wildcard": True},
    )
    assert "*" in seen["bar_symbols"]  # the split wildcard was on when the bars arrived
    assert hops == []
    manifest = terminal_feed_store.load_terminal_feed_snapshot(run.manifest_dir)
    assert manifest is not None
    assert manifest["symbols"]["SPY"]["last_bar_utc"] is not None
    assert "ZZZZ" not in manifest["symbols"]


# ---------------------------------------------------------------------------------------------
# Part A: buffer readers copy under the lock and build outside it
# ---------------------------------------------------------------------------------------------


def _filled_buffer() -> tuple[execution.LiveMTFSyncBuffer, datetime]:
    """A buffer with trades, quotes, closed bars and a revising bar on three symbols."""
    buffer = execution.LiveMTFSyncBuffer()
    base = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    symbols = ("AAA", "BBB", "CCC")
    for i in range(900):
        sym = symbols[i % 3]
        stamp = base + timedelta(seconds=0.7 * i)
        if i % 4 == 0:
            buffer.on_quote(
                SimpleNamespace(
                    symbol=sym,
                    bid_price=10.0 + i * 0.001,
                    ask_price=10.02 + i * 0.001,
                    timestamp=stamp,
                ),
                feed=DataFeed.SIP,
            )
        buffer.on_trade(
            SimpleNamespace(
                symbol=sym,
                price=10.0 + (i % 17) * 0.01,
                size=1 + i % 5,
                timestamp=stamp,
                exchange="D" if i % 7 == 0 else "V",
                conditions=["F"] if i % 11 == 0 else ["@"],
            ),
            feed=DataFeed.SIP,
        )
    for minute in range(10):
        for n, sym in enumerate(symbols):
            bar = SimpleNamespace(
                symbol=sym,
                open=10.0 + n,
                high=10.5 + n,
                low=9.5 + n,
                close=10.2 + n,
                volume=1000 + minute,
                vwap=10.1 + n,
                trade_count=20 + minute,
                timestamp=base + timedelta(minutes=minute),
            )
            buffer.on_bar(bar, interval="1m", feed=DataFeed.SIP, is_updated=False)
    late = SimpleNamespace(
        symbol="AAA",
        open=10.0,
        high=10.9,
        low=9.4,
        close=10.3,
        volume=2000,
        vwap=10.2,
        trade_count=44,
        timestamp=base + timedelta(minutes=9),
    )
    buffer.on_bar(late, interval="1m", feed=DataFeed.SIP, is_updated=True)
    return buffer, base + timedelta(minutes=11)


def _reference_mtf_frame(
    buffer: execution.LiveMTFSyncBuffer,
    symbols: tuple[str, ...] | None,
    intervals: tuple[str, ...],
    *,
    include_orderflow: bool,
) -> pl.DataFrame:
    """The frame as it was built before Item 736: rows read straight from the live maps."""
    schema: dict[str, Any] = dict(execution.MTF_SYNC_SCHEMA)
    if include_orderflow:
        schema |= {
            "buy_volume": pl.Float64(),
            "sell_volume": pl.Float64(),
            "trf_volume": pl.Float64(),
            "iso_volume": pl.Float64(),
            "buy_vol_source": pl.Utf8(),
        }
    rows: list[dict[str, Any]] = []
    with buffer._lock:
        for sym, iv in set(buffer._bars) | set(buffer._provider_bars):
            if (symbols is not None and sym not in symbols) or iv not in intervals:
                continue
            iv_ns = execution.MTF_SYNC_INTERVAL_NS[iv]
            trade_buckets = buffer._bars.get((sym, iv), {})
            merged = dict(trade_buckets)
            merged.update(buffer._provider_bars.get((sym, iv), {}))
            for bucket_ns in sorted(merged):
                rec = merged[bucket_ns]
                vol = float(rec["volume"])
                row: dict[str, Any] = {
                    "symbol": sym,
                    "timestamp_ns": int(bucket_ns),
                    "t_close_ns": int(bucket_ns) + iv_ns,
                    "interval": iv,
                    "open": float(rec["open"]),
                    "high": float(rec["high"]),
                    "low": float(rec["low"]),
                    "close": float(rec["close"]),
                    "volume": int(round(vol)),
                    "vwap": float(rec["_pv"] / vol) if vol > 0.0 else float(rec["close"]),
                    "trade_count": int(rec["trade_count"]),
                    "session": str(rec["session"]),
                    "pit_split_adjusted": False,
                }
                if include_orderflow:
                    tb = trade_buckets.get(bucket_ns, rec)
                    lee_ready = int(tb.get("lee_ready_quote_trades", 0))
                    tick_rule = int(tb.get("tick_rule_trades", 0))
                    row |= {
                        "buy_volume": float(tb.get("buy_volume", 0.0)),
                        "sell_volume": float(tb.get("sell_volume", 0.0)),
                        "trf_volume": float(tb.get("trf_volume", 0.0)),
                        "iso_volume": float(tb.get("iso_volume", 0.0)),
                        "buy_vol_source": (
                            "LEE_READY_QUOTE"
                            if lee_ready > 0
                            else "TICK_RULE"
                            if tick_rule > 0
                            else "BAR_PROXY"
                        ),
                    }
                rows.append(row)
    return pl.DataFrame(rows, schema=schema).sort(["symbol", "interval", "timestamp_ns"])


@pytest.mark.parametrize("include_orderflow", [False, True])
@pytest.mark.parametrize(
    ("symbols", "intervals"),
    [
        (None, tuple(execution.MTF_SYNC_INTERVALS)),
        (("AAA", "CCC"), ("1s", "1m", "5m")),
        (("BBB",), ("1m",)),
    ],
)
def test_get_mtf_frame_equals_the_frame_built_under_the_lock(
    symbols: tuple[str, ...] | None, intervals: tuple[str, ...], include_orderflow: bool
) -> None:
    buffer, _as_of = _filled_buffer()
    expected = _reference_mtf_frame(buffer, symbols, intervals, include_orderflow=include_orderflow)
    frame = buffer.get_mtf_frame(
        symbols=symbols, intervals=intervals, include_orderflow=include_orderflow
    )
    assert frame.height == expected.height > 0
    assert frame.equals(expected)


def test_snapshot_equals_the_snapshot_built_under_the_lock() -> None:
    buffer, as_of = _filled_buffer()
    subscribed = ["AAA", "BBB", "QQQ"]
    with buffer._lock:
        expected = terminal_feed_store.build_symbol_clocks_and_closed_bars_snapshot(
            bars=buffer._bars,
            provider_bars=buffer._provider_bars,
            quotes=buffer._quotes,
            last_feed_event=buffer._last_feed_event,
            last_trade_utc=buffer._last_trade_utc,
            last_quote_utc=buffer._last_quote_utc,
            last_bar_utc=buffer._last_bar_utc,
            symbol_feed=buffer._symbol_feed,
            revising_slots=buffer._revising_slots,
            revising_buckets=buffer._revising_buckets,
            interval_ns_map=execution.MTF_SYNC_INTERVAL_NS,
            as_of_utc=as_of.isoformat(),
            subscribed_symbols=subscribed,
        )
    snapshot = buffer.snapshot_symbol_clocks_and_closed_bars(
        as_of_utc=as_of.isoformat(), subscribed_symbols=subscribed
    )
    assert snapshot == expected
    # Not a vacuous comparison: closed bars, a revising bar, quotes and feeds are all in it.
    assert len(snapshot["symbols"]["BBB"]["closed_bars"]["1m"]) == 10
    assert snapshot["symbols"]["AAA"]["revising_buckets"]["1m"]
    assert snapshot["symbols"]["CCC"]["quote"] is not None
    assert snapshot["symbols"]["AAA"]["feeds_seen"] == ["sip"]
    assert snapshot["symbols"]["QQQ"]["subscribed"] is True


def test_buffer_readers_build_outside_the_buffer_lock() -> None:
    buffer, as_of = _filled_buffer()
    real_build = terminal_feed_store.build_symbol_clocks_and_closed_bars_snapshot
    held_during: dict[str, list[bool]] = {"snapshot": [], "frame": []}

    def build(**kwargs: Any) -> Any:
        held_during["snapshot"].append(buffer._lock.locked())
        return real_build(**kwargs)

    def pre_wall(_ns: int) -> None:
        held_during["frame"].append(buffer._lock.locked())

    with mock.patch.object(
        terminal_feed_store, "build_symbol_clocks_and_closed_bars_snapshot", build
    ):
        buffer.snapshot_symbol_clocks_and_closed_bars(as_of_utc=as_of.isoformat())
    with mock.patch.object(execution.discovery, "assert_pre_wall_ns", pre_wall):
        frame = buffer.get_mtf_frame(symbols=("AAA",), intervals=("1m",), enforce_prewall=True)
    assert held_during["snapshot"] == [False]
    assert frame.height > 0 and len(held_during["frame"]) == 2 * frame.height
    assert not any(held_during["frame"])


def test_readers_never_see_a_half_updated_trade_bucket() -> None:
    """Every trade is one share at 100.00, so in any consistent row volume == trade_count."""
    buffer = execution.LiveMTFSyncBuffer()
    base = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    done = threading.Event()

    def writer() -> None:
        i = 0
        while not done.is_set():
            buffer.on_trade(
                SimpleNamespace(
                    symbol="AAA",
                    price=100.0,
                    size=1,
                    timestamp=base + timedelta(milliseconds=5 * i),
                ),
                feed=DataFeed.SIP,
            )
            i += 1

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    rows_checked = 0
    try:
        deadline = time.monotonic() + 0.6
        while time.monotonic() < deadline:
            frame = buffer.get_mtf_frame(include_orderflow=True)
            rows_checked += frame.height
            torn = frame.filter(
                (pl.col("volume") != pl.col("trade_count"))
                | ((pl.col("buy_volume") + pl.col("sell_volume")) != pl.col("volume"))
                | (pl.col("vwap") != 100.0)
            )
            assert torn.height == 0, torn
            snapshot = buffer.snapshot_symbol_clocks_and_closed_bars()
            assert snapshot["symbols"].get("AAA", {}).get("feeds_seen", ["sip"]) == ["sip"]
    finally:
        done.set()
        thread.join(5)
    assert rows_checked > 0 and buffer.mutation_seq() > 0


def test_buffer_mutation_counter_moves_on_every_kind_of_change() -> None:
    buffer = execution.LiveMTFSyncBuffer()
    stamp = datetime(2026, 9, 15, 14, 30, tzinfo=UTC)
    seen = [buffer.mutation_seq()]
    buffer.on_trade(SimpleNamespace(symbol="AAA", price=10.0, size=1, timestamp=stamp))
    seen.append(buffer.mutation_seq())
    buffer.on_quote(SimpleNamespace(symbol="AAA", bid_price=10.0, ask_price=10.1, timestamp=stamp))
    seen.append(buffer.mutation_seq())
    buffer.on_bar(SimpleNamespace(symbol="AAA", close=10.0, timestamp=stamp))
    seen.append(buffer.mutation_seq())
    buffer.on_trading_status(SimpleNamespace(symbol="AAA", status_code="H", timestamp=stamp))
    seen.append(buffer.mutation_seq())
    assert buffer.evict_unsubscribed({"BBB"}) == 1
    seen.append(buffer.mutation_seq())
    assert seen == sorted(set(seen)) and len(seen) == 6
    # Reads and rejected input do not move it.
    buffer.on_quote(SimpleNamespace(symbol="AAA", bid_price=0.0, ask_price=0.0, timestamp=stamp))
    buffer.get_mtf_frame()
    buffer.snapshot_symbol_clocks_and_closed_bars()
    assert buffer.evict_unsubscribed({"BBB"}) == 0
    assert buffer.mutation_seq() == seen[-1]


# ---------------------------------------------------------------------------------------------
# Part C: a guard's price ages in event time
# ---------------------------------------------------------------------------------------------


def _adopted_guard(root: Path) -> tuple[execution.Guard, Any]:
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    farm, _lane = tiers._live_farm(root, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    return guard, sim


def test_late_stream_print_ages_the_guard_price_in_event_time(tmp_path: Path) -> None:
    assert execution.GUARD_PRICE_REST_FALLBACK_SECS == 2.0
    assert execution.GUARD_DATA_STALE_SECS == 30.0
    guard, sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)

    def feed(price: str, stamp: datetime, source: Any = "STREAM") -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, source=source, now_utc=now
        )

    # 120 s late. R2 stands: it is the newest print the guard has seen, so the guard acts on
    # it. But its price is 120 s old the moment it is taken: past the REST fallback and
    # DATA_STALE.
    late_stamp = now - timedelta(seconds=120)
    assert feed("100.20", late_stamp) is True
    assert guard.last_trade_ts == late_stamp and guard.last_price_source == "STREAM"
    assert 119.0 < guard.last_price_lag_secs < 121.0
    assert guard.price_silence_secs() < 1.0  # by receipt it arrived just now
    assert guard.price_age_secs() > execution.GUARD_DATA_STALE_SECS
    assert guard.price_age_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS
    assert guard.stream_is_lagging() is True
    snapshot = guard.to_position_snapshot("PRE_MARKET")
    assert snapshot["data_stale"] is True and snapshot["price_age_secs"] > 119.0

    # A REST answer is current as of the request: it carries no lag and restarts the age.
    rest_stamp = now - timedelta(seconds=1)
    assert feed("100.30", rest_stamp, "REST") is True
    assert guard.last_price_lag_secs == 0.0 and guard.price_age_secs() < 1.0
    assert guard.last_trade_ts == rest_stamp
    assert guard.to_position_snapshot("PRE_MARKET")["data_stale"] is False
    # The same REST print again confirms that nothing newer traded, as before Item 736.
    assert feed("100.30", rest_stamp, "REST") is False
    assert guard.last_price_lag_secs == 0.0 and guard.price_age_secs() < 1.0

    # More of the late stream: older than what REST gave, so out of order and not taken. The
    # guard keeps the REST price; it is still known that the stream runs late.
    assert feed("90.00", now - timedelta(seconds=119)) is False
    assert guard.triggered is False and guard.last_trade_ts == rest_stamp
    assert guard.price_age_secs() < 1.0 and guard.stream_is_lagging() is True

    # The stream catches up: a print that is on time is taken, fresh, and the stream is no
    # longer running late.
    assert feed("100.35", now - timedelta(milliseconds=150)) is True
    assert guard.last_price_source == "STREAM" and guard.last_price_lag_secs < 1.0
    assert guard.price_age_secs() < 1.0 and guard.stream_is_lagging() is False
    assert guard.to_position_snapshot("PRE_MARKET")["data_stale"] is False

    # A stream print stamped ahead of the clock is not late.
    assert feed("100.40", now + timedelta(seconds=30)) is True
    assert guard.last_price_lag_secs == 0.0 and guard.stream_is_lagging() is False
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None


def test_starvation_window_stays_on_receipt_not_event_time(tmp_path: Path) -> None:
    """Event-time age must never widen which prints a guard takes (R2 is not loosened)."""
    guard, _sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)

    def feed(price: str, stamp: datetime) -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, now_utc=now
        )

    newest = now - timedelta(seconds=120)
    assert feed("100.10", newest) is True
    # In event time the price is far past the 2 s window, yet the guard heard a print just now:
    # it is not starving, and an older print stays out of order.
    assert guard.price_age_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS
    assert guard.price_silence_secs() < execution.GUARD_PRICE_REST_FALLBACK_SECS
    assert feed("90.00", newest - timedelta(seconds=1)) is False
    assert guard.triggered is False and guard.last_trade_ts == newest
    # Only real silence opens the window, exactly as before.
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    assert feed("100.05", newest - timedelta(seconds=1)) is True
    assert guard.last_trade_ts == newest - timedelta(seconds=1)


def test_late_print_newer_than_an_old_rest_quote_is_still_taken(tmp_path: Path) -> None:
    """Pinned limit of Part C: ordering is by exchange timestamp only, with no wall clock.

    When the REST quote's own timestamp is older than the late stream prints (an NBBO that has
    not moved for minutes), the late print is still the newest by exchange time and the guard
    takes it. What changes is that its price reads stale at once, so the status says DATA_STALE
    and the REST poll keeps running, instead of the guard looking fresh.
    """
    guard, _sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)
    quiet_quote = now - timedelta(seconds=300)
    assert execution.drive_guard_price(
        guard,
        Decimal("100.00"),
        "PRE_MARKET",
        trade_ts=quiet_quote,
        source="REST_QUOTE",
        now_utc=now,
    )
    assert guard.price_age_secs() < 1.0
    late = now - timedelta(seconds=120)
    assert execution.drive_guard_price(
        guard, Decimal("100.10"), "PRE_MARKET", trade_ts=late, now_utc=now
    )
    assert guard.last_trade_ts == late
    assert guard.price_age_secs() > execution.GUARD_DATA_STALE_SECS
    assert guard.stream_is_lagging() is True


def test_every_supervisor_call_passes_its_clock_to_drive_guard_price() -> None:
    """Event-time ageing needs the supervisor's clock: no call site may leave it out."""
    tree = ast.parse(Path(execution.__file__).read_text("utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "drive_guard_price"
    ]
    assert len(calls) >= 4
    for call in calls:
        assert "now_utc" in {kw.arg for kw in call.keywords}, f"line {call.lineno}"
    # Without a clock the print carries no lag (direct callers, as in the simulator tests).
    signature = inspect.signature(execution.drive_guard_price)
    assert signature.parameters["now_utc"].default is None


def _lagged_guard_run(
    root: Path, rest: Any, *, ticks: int = 7, lag_secs: float = 120.0
) -> tuple[SimpleNamespace, Any]:
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")

    def lagged_prints(ctx: SimpleNamespace) -> None:
        for _ in range(10):
            ctx.sip.deliver("NVDA", "100.00", _ago(lag_secs))

    run = tiers._run_p3_supervisor(
        root,
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=ticks,
        # The poll cadence is lifted so that each tick of this millisecond run may poll; the
        # 2 s fallback and 30 s stale thresholds are the shipped ones.
        constants={"GUARD_REST_POLL_SECS": 0.0},
        script=dict.fromkeys(range(2, ticks), lagged_prints),
    )
    return run, sim


def test_lagged_guard_prints_with_rest_down_report_data_stale(tmp_path: Path) -> None:
    down = tiers._LatestTrades()
    down.broken = True
    run, sim = _lagged_guard_run(tmp_path, down)
    statuses = _statuses(run)
    # Fifty prints arrived "just now", every one of them two minutes old.
    assert "SUPERVISING" not in statuses and "DATA_STALE" in statuses
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    stale_doc = next(doc for doc in _status_docs(run) if doc["status"] == "DATA_STALE")
    assert stale_doc["data_plane"]["data_stale_symbols"] == ["NVDA"]
    position = stale_doc["active_positions"][0]
    assert position["data_stale"] is True and position["price_age_secs"] > 119.0
    assert position["last_price_source"] == "STREAM"
    # The REST fallback was asked on the ticks after the first late print, and failed.
    assert run.status["data_plane"]["rest_polls"] >= 3
    assert run.status["supervision_faults"]["rest_poll"] >= 3
    assert len(down.requests) == run.status["data_plane"]["rest_polls"]
    # Once flagged it stays flagged: one transition into DATA_STALE, not one per print.
    entered = [i for i, s in enumerate(statuses) if s == "DATA_STALE" and statuses[i - 1] != s]
    assert len(entered) == 1 and statuses[-2] == "DATA_STALE"
    # The guard itself was not blinded or harmed: the position and its native stop stand.
    assert tiers._position_qty(sim, "NVDA") == 10 and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert run.status["supervision_faults"]["process"] == 0


def test_guard_print_late_inside_the_feed_window_reports_data_stale(tmp_path: Path) -> None:
    """45 s late: the feed predicate still says live, so only the guard's own age decides.

    Past ``GUARD_DATA_STALE_SECS`` and inside ``FEED_LIVENESS_MAX_AGE_SECS`` the feed counts as
    live. With REST down nothing but the guard's event-time price age stands between a stale
    guard and SUPERVISING.
    """
    lag_secs = 45.0
    assert execution.GUARD_DATA_STALE_SECS < lag_secs < execution.FEED_LIVENESS_MAX_AGE_SECS
    feed_says = execution.classify_feed_status("PRE_MARKET", _ago(lag_secs), datetime.now(UTC))
    assert feed_says == "SUPERVISING"
    down = tiers._LatestTrades()
    down.broken = True
    run, sim = _lagged_guard_run(tmp_path, down, lag_secs=lag_secs)
    statuses = _statuses(run)
    assert "SUPERVISING" not in statuses and "DATA_STALE" in statuses
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-2:] == ["DATA_STALE", "STOPPED"]
    stale_docs = [doc for doc in _status_docs(run) if doc["status"] == "DATA_STALE"]
    for doc in stale_docs:
        # The feed is inside its own window in every one of them: the guard's age decided.
        assert lag_secs - 1.0 < doc["feed_lag_secs"]["sip"] < execution.FEED_LIVENESS_MAX_AGE_SECS
        assert doc["data_plane"]["data_stale_symbols"] == ["NVDA"]
    position = stale_docs[0]["active_positions"][0]
    assert position["data_stale"] is True and position["last_price_source"] == "STREAM"
    assert lag_secs - 1.0 < position["price_age_secs"] < execution.FEED_LIVENESS_MAX_AGE_SECS
    assert run.status["data_plane"]["rest_polls"] >= 3
    assert tiers._position_qty(sim, "NVDA") == 10 and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert run.status["supervision_faults"]["process"] == 0


def test_lagged_guard_prints_with_rest_up_follow_rest_and_never_supervising(
    tmp_path: Path,
) -> None:
    rest = tiers._LatestTrades()
    rest_stamp = datetime.now(UTC)
    rest.latest["NVDA"] = SimpleNamespace(price=100.0, timestamp=rest_stamp)
    run, sim = _lagged_guard_run(tmp_path, rest)
    statuses = _statuses(run)
    guard = run.ctx.guards["NVDA"]
    # The first late print flags the guard at once; the tick's REST poll then confirms a current
    # price and the flag clears. After that the late prints are older than what REST gave, so
    # they are out of order and the guard follows REST, polled on every tick.
    assert guard.last_price_source == "REST" and guard.last_trade_ts == rest_stamp
    assert guard.stream_is_lagging() is True and guard.price_age_secs() < 5.0
    assert run.status["data_plane"]["rest_polls"] >= 4
    assert run.status["data_plane"]["data_stale_symbols"] == []
    # The feed is two minutes behind: whatever the guard does, the status is never SUPERVISING.
    assert "SUPERVISING" not in statuses
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    assert 119.0 < run.status["feed_lag_secs"]["sip"] < 135.0
    # Bounded reporting: fifty late prints raise the flag once and clear it once.
    entered = [i for i, s in enumerate(statuses) if s == "DATA_STALE" and statuses[i - 1] != s]
    assert len(entered) == 1
    assert statuses[entered[0] + 1] == "AWAITING_MARKET_DATA"
    assert len(statuses) <= 8, statuses
    assert tiers._position_qty(sim, "NVDA") == 10 and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert run.status["supervision_faults"]["process"] == 0
    assert run.status["supervision_faults"]["rest_poll"] == 0


def test_on_time_guard_prints_still_report_supervising(tmp_path: Path) -> None:
    """Control for the two runs above: the same loop with prints that are not late."""
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    rest = tiers._LatestTrades()

    def on_time(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("NVDA", "100.00", datetime.now(UTC))

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=5,
        constants={"GUARD_REST_POLL_SECS": 0.0},
        script=dict.fromkeys((2, 3, 4), on_time),
    )
    statuses = _statuses(run)
    assert "SUPERVISING" in statuses and "DATA_STALE" not in statuses
    assert rest.requests == [] and run.status["data_plane"]["rest_polls"] == 0
    assert run.ctx.guards["NVDA"].last_price_source == "STREAM"


# ---------------------------------------------------------------------------------------------
# Hard limits
# ---------------------------------------------------------------------------------------------


def test_risk_module_is_untouched() -> None:
    risk_path = Path(execution.risk.__file__)
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
