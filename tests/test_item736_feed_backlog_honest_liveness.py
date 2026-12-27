"""Item 736: stream consumer backlog, honest feed liveness and event-time guard staleness.

Three parts, each driven through the supervisor's own loop on the broker simulator wherever the
behaviour lives inside ``run_execution``:

* A (throughput): no stream handler publishes the terminal feed snapshot, quotes and bars are
  handled on the stream's event loop without a thread hop, and the buffer readers build outside
  the buffer lock from a copy taken under it.
* B (honest liveness): every valid print stamps feed liveness in event time before the entry
  gate, one predicate decides the feed state on every path, and the lag is published. Liveness
  is never stamped with receive time. A feed whose prints arrive later than the supervisor's
  entry print window reads FEED_LAGGING, never SUPERVISING, and every status other than
  SUPERVISING keeps the paper gate's blockers.
* C (guard staleness): a guard's price ages in event time, so a stream that runs late triggers
  the REST fallback and DATA_STALE instead of looking fresh.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import hashlib
import inspect
import json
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
from tests import test_item665_pr4_live_paper_telemetry_audit_pr6 as farm_fixture
from tests import test_live_tiers as tiers

from tier0_sota.live import execution, paper_farm, performance, terminal_feed_store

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


_MONO = 5_000.0  # an arbitrary origin for the monotonic clock in the virtual-time cases


def _mark(lag_secs: float = 0.0, *, handled_ago: float = 0.0) -> execution.FeedPrintMark:
    """A newest print that was ``lag_secs`` late when it was handled, ``handled_ago`` s ago."""
    return execution.FeedPrintMark(
        stamp=_NOW - timedelta(seconds=lag_secs + handled_ago),
        lag_secs=lag_secs,
        seen_mono=_MONO - handled_ago,
    )


def _feed_state(
    silence_secs: float = 0.0,
    *,
    lag_secs: float = 0.0,
    is_live: bool = False,
    session: str = "RTH",
) -> str:
    """The predicate ``silence_secs`` after a newest print that was ``lag_secs`` late."""
    return execution.classify_feed_status(
        session,
        _mark(lag_secs, handled_ago=silence_secs),
        now_mono=_MONO,
        max_lag_secs=execution.entry_print_max_age_secs(is_live=is_live),
    )


def _virtual_print(
    mark: execution.FeedPrintMark | None, *, at_secs: float, lag_secs: float
) -> execution.FeedPrintMark | None:
    """Hand the feed a print ``at_secs`` into a virtual run, stamped ``lag_secs`` before that."""
    arrival = _NOW + timedelta(seconds=at_secs)
    return execution.advance_feed_print(
        mark,
        arrival - timedelta(seconds=lag_secs),
        now_utc=arrival,
        now_mono=_MONO + at_secs,
    )


def _virtual_state(mark: execution.FeedPrintMark | None, *, at_secs: float, is_live: bool) -> str:
    return execution.classify_feed_status(
        "RTH",
        mark,
        now_mono=_MONO + at_secs,
        max_lag_secs=execution.entry_print_max_age_secs(is_live=is_live),
    )


@pytest.mark.parametrize(
    ("silence_secs", "expected"),
    [
        (0.0, "SUPERVISING"),
        (30.0, "SUPERVISING"),
        (59.999, "SUPERVISING"),
        (60.0, "AWAITING_MARKET_DATA"),
        (120.0, "AWAITING_MARKET_DATA"),
    ],
)
def test_feed_silence_test_is_sixty_seconds_since_a_print_last_advanced_it(
    silence_secs: float, expected: str
) -> None:
    """The silence test, for a newest print that arrived on time."""
    assert execution.FEED_SILENCE_MAX_SECS == 60.0
    assert execution.FEED_PRINT_FUTURE_TOLERANCE_SECS == 1.0
    for is_live in (True, False):
        assert _feed_state(silence_secs, is_live=is_live) == expected


def test_classify_feed_status_without_a_print_or_with_a_closed_session() -> None:
    for session in ("RTH", "OVERNIGHT"):
        state = execution.classify_feed_status(session, None, now_mono=_MONO, max_lag_secs=15.0)
        assert state == "AWAITING_MARKET_DATA"
    for mark in (_mark(), _mark(120.0), None):
        state = execution.classify_feed_status("CLOSED", mark, now_mono=_MONO, max_lag_secs=15.0)
        assert state == "CLOSED"
    assert (
        frozenset({"AWAITING_MARKET_DATA", "FEED_LAGGING", "SUPERVISING"})
        == execution.FEED_STATUSES
    )


@pytest.mark.parametrize(
    ("is_live", "lag_secs", "expected"),
    [
        (True, 0.0, "SUPERVISING"),
        (True, 4.9, "SUPERVISING"),
        (True, 5.0, "SUPERVISING"),
        (True, 5.1, "FEED_LAGGING"),
        (True, 14.9, "FEED_LAGGING"),
        (True, 147.0, "FEED_LAGGING"),
        (False, 5.1, "SUPERVISING"),
        (False, 14.9, "SUPERVISING"),
        (False, 15.0, "SUPERVISING"),
        (False, 15.1, "FEED_LAGGING"),
        (False, 59.9, "FEED_LAGGING"),
        (False, 147.0, "FEED_LAGGING"),
    ],
)
def test_feed_later_than_the_entry_window_is_not_supervising(
    is_live: bool, lag_secs: float, expected: str
) -> None:
    """LIVE reads late past 5.0 s and PAPER past 15.0 s: the entry print windows."""
    assert _feed_state(lag_secs=lag_secs, is_live=is_live) == expected
    # The lag is the print's, taken once. If nothing prints after it the answer stays the same
    # until the silence test takes over at 60 s.
    assert _feed_state(59.999, lag_secs=lag_secs, is_live=is_live) == expected
    assert _feed_state(60.0, lag_secs=lag_secs, is_live=is_live) == "AWAITING_MARKET_DATA"


def test_a_lag_that_is_not_a_number_counts_as_late() -> None:
    for is_live in (True, False):
        limit = execution.entry_print_max_age_secs(is_live=is_live)
        for lag_secs in (float("nan"), float("inf")):
            mark = execution.FeedPrintMark(stamp=_NOW, lag_secs=lag_secs, seen_mono=_MONO)
            state = execution.classify_feed_status("RTH", mark, now_mono=_MONO, max_lag_secs=limit)
            assert state == "FEED_LAGGING"


def test_feed_lag_limit_is_the_entry_print_window() -> None:
    """The lag limit and the entry gate read the same constants and agree at the edges."""
    assert execution.entry_print_max_age_secs(is_live=True) == 5.0
    assert execution.entry_print_max_age_secs(is_live=True) == execution.ENTRY_PRINT_MAX_AGE_SECS
    assert execution.entry_print_max_age_secs(is_live=False) == 15.0
    assert (
        execution.entry_print_max_age_secs(is_live=False)
        == execution.PAPER_WS_ENTRY_PRINT_MAX_AGE_SECS
    )
    for is_live, ages in ((True, (0.0, 4.9, 5.0, 5.1)), (False, (0.0, 14.9, 15.0, 15.1))):
        for age_secs in ages:
            stamp = _NOW - timedelta(seconds=age_secs)
            buffer = execution.LiveMTFSyncBuffer()
            buffer.on_trade(SimpleNamespace(symbol="NVDA", price=100.0, size=1, timestamp=stamp))
            admissible = execution.is_entry_print_fresh(
                stamp, now_utc=_NOW, is_live=is_live, mtf_sync_buffer=buffer, symbol="NVDA"
            )
            # A feed reads SUPERVISING exactly when its newest print was young enough to enter on.
            supervising = _feed_state(lag_secs=age_secs, is_live=is_live) == "SUPERVISING"
            assert supervising is admissible, (is_live, age_secs)


def test_only_a_print_that_advances_the_feed_records_its_lag_and_arrival() -> None:
    def advance(
        mark: execution.FeedPrintMark | None, stamp: datetime | None, *, at_secs: float
    ) -> execution.FeedPrintMark | None:
        return execution.advance_feed_print(
            mark,
            stamp,
            now_utc=_NOW + timedelta(seconds=at_secs),
            now_mono=_MONO + at_secs,
        )

    first = advance(None, _NOW - timedelta(seconds=0.2), at_secs=0.0)
    assert first == execution.FeedPrintMark(
        stamp=_NOW - timedelta(seconds=0.2), lag_secs=0.2, seen_mono=_MONO
    )
    # An older print that turns up out of sequence changes nothing: not the newest stamp, not
    # the lag (it would read 31.2 s late) and not the time the feed last advanced.
    assert advance(first, _NOW - timedelta(seconds=30), at_secs=1.0) is first
    # Nor does a print without a timestamp, or one stamped further ahead than the tolerance.
    assert advance(first, None, at_secs=1.0) is first
    assert advance(first, _NOW + timedelta(minutes=10), at_secs=1.0) is first
    assert advance(first, _NOW + timedelta(seconds=2.001), at_secs=1.0) is first
    # Inside the tolerance it counts, and a print stamped ahead of the clock is not late.
    ahead = advance(first, _NOW + timedelta(seconds=2.0), at_secs=1.0)
    assert ahead is not None and ahead.lag_secs == 0.0 and ahead.seen_mono == _MONO + 1.0
    # A newer print that arrives late records how late, and when it arrived.
    late = advance(first, _NOW + timedelta(seconds=1), at_secs=21.0)
    assert late == execution.FeedPrintMark(
        stamp=_NOW + timedelta(seconds=1), lag_secs=20.0, seen_mono=_MONO + 21.0
    )
    # A print of the same instant as the newest counts as well.
    again = advance(first, first.stamp, at_secs=3.0)
    assert again is not None and again is not first
    assert again.lag_secs == pytest.approx(3.2) and again.seen_mono == _MONO + 3.0
    # A naive timestamp is read as UTC, the same way the guard reads exchange timestamps.
    naive = advance(None, _NOW.replace(tzinfo=None), at_secs=0.0)
    assert naive is not None and naive.stamp == _NOW and naive.lag_secs == 0.0


@pytest.mark.parametrize("is_live", [True, False])
def test_quiet_tape_with_prompt_prints_ten_to_thirty_seconds_apart_stays_supervising(
    is_live: bool,
) -> None:
    """A quiet tape is not a late one: prints that come seldom but on time keep the feed live."""
    mark: execution.FeedPrintMark | None = None
    assert _virtual_state(mark, at_secs=0.0, is_live=is_live) == "AWAITING_MARKET_DATA"
    at_secs = 0.0
    for gap_secs, lag_secs in (
        (10.0, 0.05),
        (30.0, 0.3),
        (12.5, 0.02),
        (29.9, 0.9),
        (20.0, 0.1),
        (10.1, 0.4),
    ):
        mark = _virtual_print(mark, at_secs=at_secs, lag_secs=lag_secs)
        assert mark is not None and mark.lag_secs == pytest.approx(lag_secs)
        # Every second of the gap before the next print, well past either entry window.
        for second in range(int(gap_secs) + 1):
            state = _virtual_state(mark, at_secs=at_secs + second, is_live=is_live)
            assert state == "SUPERVISING", (gap_secs, second)
        at_secs += gap_secs
    # Only a full minute without a print is silence.
    assert _virtual_state(mark, at_secs=at_secs + 39.9, is_live=is_live) == "SUPERVISING"
    assert _virtual_state(mark, at_secs=at_secs + 50.0, is_live=is_live) == "AWAITING_MARKET_DATA"


@pytest.mark.parametrize(
    ("is_live", "late_secs", "on_time_secs"), [(True, 8.0, 4.0), (False, 20.0, 14.0)]
)
def test_late_prints_read_feed_lagging_until_one_arrives_on_time(
    is_live: bool, late_secs: float, on_time_secs: float
) -> None:
    mark: execution.FeedPrintMark | None = None
    # Prints keep coming, twice a second, each made ``late_secs`` before it arrives.
    for step in range(6):
        at_secs = 151.0 + step * 0.5
        mark = _virtual_print(mark, at_secs=at_secs, lag_secs=late_secs)
        assert mark is not None and mark.lag_secs == pytest.approx(late_secs)
        # Arriving is not being live: the feed is not silent, it is late.
        assert _virtual_state(mark, at_secs=at_secs, is_live=is_live) == "FEED_LAGGING"
    # The consumer catches up: one print inside the entry window and the feed is live again.
    mark = _virtual_print(mark, at_secs=154.0, lag_secs=on_time_secs)
    assert _virtual_state(mark, at_secs=154.0, is_live=is_live) == "SUPERVISING"
    # A stale print out of sequence after that does not make it late again.
    assert _virtual_print(mark, at_secs=154.5, lag_secs=147.0) is mark
    assert _virtual_state(mark, at_secs=154.5, is_live=is_live) == "SUPERVISING"


@pytest.mark.parametrize(("is_live", "late_secs"), [(True, 8.0), (False, 20.0)])
def test_thin_tape_one_late_print_reads_feed_lagging_until_the_next_print_or_silence(
    is_live: bool, late_secs: float
) -> None:
    """Pinned: on a thin tape the lag of the newest print stands until another print arrives.

    One print arrives late and then nothing prints. The feed reads FEED_LAGGING for the rest of
    the minute, then AWAITING_MARKET_DATA: the silence test takes over. It never reads
    SUPERVISING on the strength of a print that was late. The next print that arrives on time
    makes it SUPERVISING again.
    """
    mark = _virtual_print(None, at_secs=0.0, lag_secs=late_secs)
    assert mark is not None
    for second in range(60):
        assert _virtual_state(mark, at_secs=float(second), is_live=is_live) == "FEED_LAGGING"
    for second in (60, 61, 90, 600):
        state = _virtual_state(mark, at_secs=float(second), is_live=is_live)
        assert state == "AWAITING_MARKET_DATA", second
    on_time = _virtual_print(mark, at_secs=75.0, lag_secs=0.2)
    assert on_time is not None and on_time is not mark
    assert _virtual_state(on_time, at_secs=75.0, is_live=is_live) == "SUPERVISING"
    # And the other way round: one late print, newer than the last, is enough to say late.
    late_again = _virtual_print(on_time, at_secs=100.0, lag_secs=late_secs)
    assert late_again is not None and late_again.stamp > on_time.stamp
    assert _virtual_state(late_again, at_secs=100.0, is_live=is_live) == "FEED_LAGGING"
    assert _virtual_state(late_again, at_secs=130.0, is_live=is_live) == "FEED_LAGGING"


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
    # It is a print on the active feed all the same, and it stamps the feed in event time.
    assert run.status["last_trade_utc"] == {"sip": seen["stamp"].isoformat()}
    assert run.status["active_feed"] == "sip"
    assert 29.0 < run.status["feed_lag_secs"]["sip"] < 45.0
    statuses = _statuses(run)
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    # The feed is not silent, so it stops saying AWAITING_MARKET_DATA. It is late, by more than
    # an entry can be taken on, so it says FEED_LAGGING and never SUPERVISING.
    lagging = statuses.index("FEED_LAGGING")
    assert set(statuses[:lagging]) == {"AWAITING_MARKET_DATA"}
    assert set(statuses[lagging:-1]) == {"FEED_LAGGING"}
    assert run.status["entry_fault"] is False and run.status["supervision_faults"]["process"] == 0


def test_stream_lagged_two_minutes_reports_feed_lagging_never_supervising(
    tmp_path: Path,
) -> None:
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
    # The feed is not silent, so it is not AWAITING_MARKET_DATA once the prints come: it is late.
    lagging = statuses.index("FEED_LAGGING")
    assert set(statuses[:lagging]) == {"AWAITING_MARKET_DATA"}
    assert set(statuses[lagging:-1]) == {"FEED_LAGGING"} and statuses[-1] == "STOPPED"
    # The prints were taken and stamped in event time; the lag says how far behind they run.
    assert list(run.status["last_trade_utc"]) == ["sip"]
    assert run.status["active_feed"] == "sip"
    assert 119.0 < run.status["feed_lag_secs"]["sip"] < 135.0
    for doc in _status_docs(run)[lagging:-1]:
        assert doc["feed_lag_secs"]["sip"] > 119.0
        assert doc["feed_silence_secs"]["sip"] < 5.0  # they are arriving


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
            constants={"STATUS_HEARTBEAT_SECS": 0.0, "FEED_SILENCE_MAX_SECS": 0.5},
        )
    assert len(merges) == 1  # one scan generation, one full pass: the rest are heartbeats
    statuses = _statuses(run)
    live = statuses.index("SUPERVISING")
    # Recovery: AWAITING until the print, SUPERVISING on the heartbeat after it.
    assert live >= 1 and set(statuses[:live]) == {"AWAITING_MARKET_DATA"}
    # And honesty the other way: once nothing has printed for too long, the heartbeat says so.
    assert "AWAITING_MARKET_DATA" in statuses[live:]
    assert statuses[-2] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"


# ---------------------------------------------------------------------------------------------
# Part B: a feed later than the entry window is not SUPERVISING
# ---------------------------------------------------------------------------------------------


def _spy_prints(lag_secs: float, count: int = 3) -> Any:
    def deliver(ctx: SimpleNamespace) -> None:
        for _ in range(count):
            ctx.sip.deliver("SPY", "500.00", _ago(lag_secs))

    return deliver


@pytest.mark.parametrize(
    ("lag_secs", "expected", "never"),
    [(10.0, "SUPERVISING", "FEED_LAGGING"), (20.0, "FEED_LAGGING", "SUPERVISING")],
)
def test_paper_feed_state_follows_the_fifteen_second_entry_window(
    tmp_path: Path, lag_secs: float, expected: str, never: str
) -> None:
    run, _sims, _symbol = _paper_run(
        tmp_path,
        ticks=6,
        script=dict.fromkeys((2, 3, 4, 5), _spy_prints(lag_secs)),
        constants={"STATUS_HEARTBEAT_SECS": 0.0},
    )
    statuses = _statuses(run)
    assert run.status["paper_only"] is True and run.status["feed_lag_limit_secs"] == 15.0
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    first = statuses.index(expected)
    assert set(statuses[:first]) == {"AWAITING_MARKET_DATA"}
    assert set(statuses[first:-1]) == {expected} and never not in statuses
    assert "ORDER_ACKNOWLEDGED" not in statuses
    for doc in _status_docs(run)[first:-1]:
        # The lag is the newest print's lateness; the time since it came is a separate figure.
        assert lag_secs <= doc["feed_lag_secs"]["sip"] < lag_secs + 4.0
        assert 0.0 <= doc["feed_silence_secs"]["sip"] < 5.0
        assert doc["active_feed"] == "sip"


def test_recovered_lag_goes_back_to_supervising_at_the_next_heartbeat(tmp_path: Path) -> None:
    real_merge = execution._merge_scanner_candidate_rows
    merges: list[str] = []

    def counting_merge(*args: Any, **kwargs: Any) -> Any:
        merges.append("merge")
        return real_merge(*args, **kwargs)

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC))

    with mock.patch.object(execution, "_merge_scanner_candidate_rows", counting_merge):
        run, _sims, _symbol = _paper_run(
            tmp_path,
            ticks=8,
            script={3: _spy_prints(20.0), 4: _spy_prints(20.0), 5: on_time_print},
            constants={"STATUS_HEARTBEAT_SECS": 0.0},
        )
    assert len(merges) == 1  # one scan generation, one full pass: the rest are heartbeats
    statuses = _statuses(run)
    lagging, live = statuses.index("FEED_LAGGING"), statuses.index("SUPERVISING")
    assert set(statuses[:lagging]) == {"AWAITING_MARKET_DATA"}
    assert set(statuses[lagging:live]) == {"FEED_LAGGING"}
    # One on-time print and the next heartbeat says SUPERVISING, and it stays there.
    assert set(statuses[live:-1]) == {"SUPERVISING"} and statuses[-1] == "STOPPED"
    docs = _status_docs(run)
    assert all(doc["feed_lag_secs"]["sip"] > 15.0 for doc in docs[lagging:live])
    assert all(doc["feed_lag_secs"]["sip"] <= 15.0 for doc in docs[live:-1])


def test_quiet_tape_after_an_on_time_print_stays_supervising(tmp_path: Path) -> None:
    """Silence longer than the entry window is not lag: only late prints are."""

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC))

    def go_quiet(_ctx: SimpleNamespace) -> None:
        time.sleep(1.3)

    run, _sims, _symbol = _paper_run(
        tmp_path,
        ticks=7,
        script={3: on_time_print, 5: go_quiet},
        # The window is shortened to a second so that the run can outlast it.
        constants={"STATUS_HEARTBEAT_SECS": 0.0, "PAPER_WS_ENTRY_PRINT_MAX_AGE_SECS": 1.0},
    )
    statuses = _statuses(run)
    assert run.status["feed_lag_limit_secs"] == 1.0
    live = statuses.index("SUPERVISING")
    assert set(statuses[live:-1]) == {"SUPERVISING"} and "FEED_LAGGING" not in statuses
    last = _status_docs(run)[-2]
    # It is by now longer since the newest print than the window, and that print was not late.
    assert last["status"] == "SUPERVISING"
    assert last["feed_silence_secs"]["sip"] > 1.0 >= last["feed_lag_secs"]["sip"]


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
    during_publish: Any = None,
    session: str = "RTH",
    prepare_sims: Any = None,
) -> SimpleNamespace:
    """Run the PAPER supervisor on ``_FullStream`` streams, spying on publishes and thread hops.

    ``publishes`` gets one record per terminal snapshot publish (who called it, on which
    thread, with which status and session) and ``hops`` the name of every function handed to
    ``asyncio.to_thread``; a script step can read both while the run is in progress.
    ``during_publish`` runs inside each publish and adds what it returns to the record.
    ``prepare_sims`` gets the paper simulators before the supervisor starts.
    """
    real_publish = terminal_feed_store.publish_terminal_feed_snapshot
    real_to_thread = asyncio.to_thread

    def spying_publish(*args: Any, **kwargs: Any) -> Any:
        record = {
            "callers": _caller_names(),
            "thread": threading.get_ident(),
            "status": kwargs.get("status"),
            "session": kwargs.get("session"),
        }
        if during_publish is not None:
            record |= during_publish()
        publishes.append(record)
        return real_publish(*args, **kwargs)

    async def counting_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        hops.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    sims = tiers._paper_sims()
    scan_doc, symbol, _side = tiers._scan_with_one_mover("RTH", "LONG")
    scan_doc |= scan_extra or {}
    for sim in sims.values():
        sim.set_price(symbol, "100.00")
    if prepare_sims is not None:
        prepare_sims(sims)
    with (
        mock.patch.object(tiers, "_P3Stream", _FullStream),
        mock.patch.object(terminal_feed_store, "publish_terminal_feed_snapshot", spying_publish),
        mock.patch.object(asyncio, "to_thread", counting_to_thread),
    ):
        run = tiers._run_p3_supervisor(
            root,
            sims,
            session=session,
            cadence=3600.0,
            ticks=ticks,
            scan_doc=scan_doc,
            script=script,
            constants=constants,
        )
    return run


def _deliver_from_another_thread(
    ctx: SimpleNamespace, symbol: str, price: str, stamp: datetime, *, timeout: float = 3.0
) -> bool:
    """Deliver a print as the stream's worker thread would; True when it was handled in time.

    The trade handler needs the supervisor lock, so this cannot finish while the caller's
    thread holds it. A price of zero is a print the handler takes the lock for and then drops.
    """
    handled = threading.Event()

    def deliver() -> None:
        ctx.sip.deliver(symbol, price, stamp)
        handled.set()

    worker = threading.Thread(target=deliver)
    worker.start()
    in_time = handled.wait(timeout)
    worker.join(10.0)
    return in_time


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
    # The loop's tick publishes it instead, and nothing else does: at most once a second, and
    # only what has changed. Before the flood that was the status the supervisor started with.
    tick_publishes = _tick_publishes(publishes)
    assert publishes == tick_publishes
    assert all("report" not in record["callers"] for record in publishes)
    assert seen["tick_publishes_before_flood"] == 1
    assert publishes[0]["status"] == "AWAITING_MARKET_DATA"
    assert 2 <= len(tick_publishes) <= 3 and publishes[-1]["status"] == "STOPPED"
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
    # Three ticks ran before the quote with an unchanged buffer: the first published the status
    # the supervisor started with, the other two nothing. With the throttle off, the one change
    # of the buffer is published exactly once and the idle ticks after it not. The last publish
    # is the status at shutdown.
    assert publishes == _tick_publishes(publishes)
    assert seen["tick_publishes_before"] == 1
    assert [record["status"] for record in publishes] == [
        "AWAITING_MARKET_DATA",
        "AWAITING_MARKET_DATA",
        "STOPPED",
    ]
    assert run.status["mtf_sync_buffer_summary"]["quotes_count"] == 1


def test_terminal_feed_is_published_by_the_tick_alone_and_never_under_the_supervisor_lock(
    tmp_path: Path,
) -> None:
    """Status changes reach the terminal feed from the tick, once a tick, with the lock free.

    ``report`` runs with the supervisor lock held, on the tick and on the trade path. It used
    to build and publish the whole terminal snapshot there. The run below changes status several
    times, once of them on the trade path (an acknowledged entry). Every publish is made by the
    tick's publisher, and a print delivered from another thread is handled while each publish
    is in progress, which it could not be if the lock were held.
    """
    publishes: list[dict[str, Any]] = []
    box: dict[str, Any] = {"tick": 0, "pairs": []}
    seen: dict[str, Any] = {}
    manifest_dir = tmp_path / "manifests"

    def lock_probe() -> dict[str, Any]:
        handled = _deliver_from_another_thread(box["ctx"], "SPY", "0", datetime.now(UTC))
        return {"tick": box["tick"], "handled_during_publish": handled}

    def feed_status_now() -> str | None:
        feed = terminal_feed_store.load_terminal_feed_snapshot(manifest_dir)
        return None if feed is None else feed.get("status")

    def state_status_now() -> str:
        return str(json.loads((manifest_dir / _STATUS).read_text("utf-8"))["status"])

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC))

    def entry_print(ctx: SimpleNamespace) -> None:
        before = len(publishes)
        ctx.sip.deliver(seen["symbol"], "100.00", datetime.now(UTC))
        seen["published_during_entry"] = len(publishes) - before
        seen["state_after_entry"] = state_status_now()
        seen["feed_after_entry"] = feed_status_now()

    steps = {3: on_time_print, 5: entry_print}

    def at_tick(number: int) -> Any:
        def step(ctx: SimpleNamespace) -> None:
            box["ctx"] = ctx
            if number > 1:
                # The tick before this one has finished: what it left in the two files.
                box["pairs"].append((number - 1, state_status_now(), feed_status_now()))
            box["tick"] = number
            if number in steps:
                steps[number](ctx)

        return step

    _scan, seen["symbol"], _side = tiers._scan_with_one_mover("RTH", "LONG")
    ticks = 8
    run = _run_with_full_streams(
        tmp_path,
        ticks=ticks,
        script={number: at_tick(number) for number in range(1, ticks + 1)},
        publishes=publishes,
        hops=[],
        constants={"TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS": 0.0, "STATUS_HEARTBEAT_SECS": 0.0},
        during_publish=lock_probe,
    )
    statuses = _statuses(run)
    # The run did change status: the feed came up, an entry was acknowledged, it stopped.
    assert "SUPERVISING" in statuses and "ORDER_ACKNOWLEDGED" in statuses
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    # Every publish is the tick publisher's. None comes from report or from a stream handler.
    assert publishes and publishes == _tick_publishes(publishes)
    not_publishers = {"report", "handle", "process", "refresh", "refresh_data_stale"}
    assert all(not (record["callers"] & not_publishers) for record in publishes)
    # The supervisor lock was free during every one of them.
    assert all(record["handled_during_publish"] is True for record in publishes)
    # At most one publish in a tick; the last is the status at shutdown.
    in_loop = [record for record in publishes if record["status"] != "STOPPED"]
    per_tick = [sum(1 for r in in_loop if r["tick"] == n) for n in range(1, ticks + 1)]
    assert max(per_tick) == 1, per_tick
    assert publishes[-1]["status"] == "STOPPED" and len(publishes) == len(in_loop) + 1
    # The acknowledged entry wrote its status on the trade path, and published no snapshot.
    assert seen["state_after_entry"] == "ORDER_ACKNOWLEDGED"
    assert seen["published_during_entry"] == 0
    assert seen["feed_after_entry"] != "ORDER_ACKNOWLEDGED"
    # A status reaches the terminal feed on the tick it is flushed in, or on the next one.
    assert len(box["pairs"]) == ticks - 1
    for tick, state_status, feed_status in box["pairs"]:
        assert feed_status == state_status, (tick, state_status, feed_status)
    published = [record["status"] for record in publishes]
    assert published[0] == "AWAITING_MARKET_DATA" and "SUPERVISING" in published
    final_feed = terminal_feed_store.load_terminal_feed_snapshot(run.manifest_dir)
    assert final_feed is not None and final_feed["status"] == "STOPPED"
    assert run.status["supervision_faults"]["process"] == 0
    assert run.status["supervision_faults"]["report"] == 0


def test_closed_session_publishes_a_status_change_and_no_heartbeat(tmp_path: Path) -> None:
    """A closed session still gets its status into the terminal feed, once per change."""
    publishes: list[dict[str, Any]] = []
    run = _run_with_full_streams(
        tmp_path,
        ticks=8,
        script={},
        publishes=publishes,
        hops=[],
        constants={"TERMINAL_FEED_EMIT_MIN_INTERVAL_SECS": 0.0, "STATUS_HEARTBEAT_SECS": 0.0},
        session="CLOSED",
    )
    statuses = _statuses(run)
    assert "CLOSED" in statuses and statuses[-1] == "STOPPED"
    # The heartbeat wrote the status file on every tick; the terminal feed was written only
    # when the status changed, and the buffer of a closed session is not published.
    assert len(statuses) > len(publishes)
    published = [record["status"] for record in publishes]
    assert published == [s for i, s in enumerate(published) if i == 0 or s != published[i - 1]]
    assert "CLOSED" in published and published[-1] == "STOPPED"
    assert publishes == _tick_publishes(publishes)
    assert all(record["session"] == "CLOSED" for record in publishes)
    final_feed = terminal_feed_store.load_terminal_feed_snapshot(run.manifest_dir)
    assert final_feed is not None and final_feed["status"] == "STOPPED"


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


# What the consumer has to keep up with. The live arrival rate was never measured in messages:
# the Item 736 investigation measured the SIP socket in bytes, about 160-220 KB/s arriving. At
# 66-100 bytes a message that is roughly 1,600-3,300 messages a second, and the upper end is
# used here. It is an estimate, and so is the mix of the tape below.
#
# A rate in messages a second depends on the machine and on what else it is running, so the
# floor built on that estimate is asserted only where it is asked for: set
# ITEM736_REPLAY_ABSOLUTE_FLOOR=1 on a quiet machine. Everywhere else the replay is compared
# with a baseline measured in the same run (see the test).
_LIVE_ARRIVAL_MSGS_PER_SEC_ESTIMATE = 3_300
_REPLAY_FLOOR_MARGIN = 2.0
_REPLAY_ABSOLUTE_FLOOR_ENV = "ITEM736_REPLAY_ABSOLUTE_FLOOR"
_REPLAY_MESSAGES = 30_000
_REPLAY_GUARDED = "AMD"


def _replay_tape(count: int, guarded: str) -> list[tuple[str, Any]]:
    """``count`` messages in arrival order: 85% quotes, 14% trades, 1% bars, over 40 symbols.

    Four trades in fourteen are for ``guarded``, a symbol with an open position, so they drive
    its guard under the supervisor lock. The others go down the entry path and are not
    candidates. Every message is stamped as it would be on a feed that is on time. SPY is on
    the supervisor's own watch list; the buffer takes the other symbols too and prunes them
    at the next tick.
    """
    symbols = ["SPY"] + [f"SYM{index:02d}" for index in range(39)]
    now = datetime.now(UTC)
    tape: list[tuple[str, Any]] = []
    for index in range(count):
        symbol = symbols[index % len(symbols)]
        slot = index % 100
        stamp = now + timedelta(microseconds=index)
        if slot < 85:
            quote = SimpleNamespace(
                symbol=symbol, bid_price=100.0, ask_price=100.02, timestamp=stamp
            )
            tape.append(("quote", quote))
        elif slot < 99:
            on_guard = slot % 3 == 0
            trade = SimpleNamespace(
                symbol=guarded if on_guard else symbol,
                price=50.0 if on_guard else 100.0,
                timestamp=stamp,
            )
            tape.append(("trade", trade))
        else:
            tape.append(("bar", _bar(symbol)))
    return tape


def test_replay_of_a_mixed_tape_costs_less_than_the_thread_hops_its_quotes_used_to_pay(
    tmp_path: Path,
) -> None:
    """Offline replay through the stream callbacks: quotes, bars and trades, guarded ones too.

    The stream awaits each handler before it reads the next message, so the rate at which the
    callbacks take a tape one message after another is the rate the consumer keeps up with.

    That rate is judged against this machine, in this run: the whole tape, trades and bars
    included, must take less time than one bare thread hop for each of its quotes. The
    consumer used to pay such a hop for every quote, plus the handler's own work, so it could
    not pass this; with quotes and bars handled on the event loop the tape takes about half
    of that. Each round times the tape and then the hops, and the best round counts.

    The absolute floor (the estimated live arrival rate times a margin; see the constants
    above) is wall-clock time on one machine, so it is asserted only when
    ``ITEM736_REPLAY_ABSOLUTE_FLOOR=1`` asks for it. The measured rate is printed either way.

    The replay runs on the supervisor's own thread between two ticks. Trades hop to a worker
    thread and take the supervisor lock there, as live, but nothing else holds it meanwhile:
    the tick's own time under the lock is not modelled.
    """
    seen: dict[str, Any] = {"rates": [], "hop_ratios": []}
    publishes: list[dict[str, Any]] = []
    hops: list[str] = []
    real_to_thread = asyncio.to_thread

    def replay(ctx: SimpleNamespace) -> None:
        sip = ctx.sip
        assert _REPLAY_GUARDED in ctx.guards
        callbacks = {"quote": sip.quote_cb, "trade": sip.callback, "bar": sip.bar_cb}

        async def run_tape(tape: list[tuple[str, Any]]) -> float:
            started = time.perf_counter()
            for kind, message in tape:
                await callbacks[kind](message)
            return time.perf_counter() - started

        async def one_hop_each(hop_count: int = 2000) -> float:
            started = time.perf_counter()
            for _ in range(hop_count):
                await real_to_thread(_noop)
            return (time.perf_counter() - started) / hop_count

        published_before = len(publishes)
        for _ in range(3):
            tape = _replay_tape(_REPLAY_MESSAGES, _REPLAY_GUARDED)
            seen["trades"] = sum(1 for kind, _message in tape if kind == "trade")
            quotes = sum(1 for kind, _message in tape if kind == "quote")
            tape_secs = asyncio.run(run_tape(tape))
            seen["rates"].append(_REPLAY_MESSAGES / tape_secs)
            seen["hop_ratios"].append(tape_secs / (quotes * asyncio.run(one_hop_each())))
        seen["published_during_replay"] = len(publishes) - published_before
        guard = ctx.guards[_REPLAY_GUARDED]
        seen["guard"] = (guard.last_price, guard.last_price_source, guard.triggered)

    def open_guarded_position(sims: dict[str, Any]) -> None:
        first = next(iter(sims.values()))
        first.set_price(_REPLAY_GUARDED, "50.00")
        first.open_position(_REPLAY_GUARDED, 10, "50.00")

    run = _run_with_full_streams(
        tmp_path,
        ticks=4,
        script={2: replay},
        publishes=publishes,
        hops=hops,
        prepare_sims=open_guarded_position,
    )
    best = max(seen["rates"])
    hop_ratio = min(seen["hop_ratios"])
    floor = _LIVE_ARRIVAL_MSGS_PER_SEC_ESTIMATE * _REPLAY_FLOOR_MARGIN
    floor_asserted = os.environ.get(_REPLAY_ABSOLUTE_FLOOR_ENV) == "1"
    rates = " ".join(f"{rate:.0f}" for rate in seen["rates"])
    ratios = " ".join(f"{ratio:.3f}" for ratio in seen["hop_ratios"])
    print(
        f"ITEM736_REPLAY_MSGS_PER_SEC best={best:.0f} rounds={rates} floor={floor:.0f} "
        f"floor_asserted={int(floor_asserted)} quote_hop_ratio={hop_ratio:.3f} ratios={ratios}"
    )
    # Relative to this machine: the tape in less time than a thread hop for each of its quotes.
    assert hop_ratio < 1.0, seen["hop_ratios"]
    if floor_asserted:
        assert best >= floor, seen["rates"]
    # The tape went the way live messages go: only trades left the event loop, and no handler
    # published a snapshot.
    assert hops == ["process"] * (3 * seen["trades"])
    assert seen["published_during_replay"] == 0
    # The guarded trades reached the guard, under the lock, and did not disturb it.
    assert seen["guard"] == (Decimal("50.0"), "STREAM", False)
    summary = run.status["mtf_sync_buffer_summary"]
    assert summary["quotes_count"] >= 1 and "1m" in summary["intervals_present"]
    assert run.status["supervision_faults"]["process"] == 0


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


def _adopted_guard(
    root: Path, qty: int = 10, *, covered: bool = False
) -> tuple[execution.Guard, Any]:
    """A LIVE guard adopted for ``qty`` NVDA at 100 (a negative ``qty`` is a short).

    ``covered``: the stop-coverage pass has run, so the guard's protective stop rests.
    """
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", qty, "100.00")
    farm, _lane = tiers._live_farm(root, sim)
    guards: dict[str, execution.Guard] = {}
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, guards, session="PRE_MARKET")
    if covered:
        tiers._cover(farm, guards, "PRE_MARKET")
        assert tiers._stop_cover_qty(sim, "NVDA") == abs(qty)
    return guard, sim


def _began_ago(guard: execution.Guard, seconds: float) -> None:
    """Put the guard's first-print floor where it would be had the guard begun that long ago."""
    guard.first_print_floor_ts = datetime.now(UTC) - timedelta(
        seconds=seconds + execution.GUARD_DATA_STALE_SECS
    )


def test_late_stream_print_ages_the_guard_price_in_event_time(tmp_path: Path) -> None:
    assert execution.GUARD_PRICE_REST_FALLBACK_SECS == 2.0
    assert execution.GUARD_DATA_STALE_SECS == 30.0
    guard, sim = _adopted_guard(tmp_path)
    _began_ago(guard, 130.0)  # before the on-time print below was made
    now = datetime.now(UTC)

    def feed(price: str, stamp: datetime, source: Any = "STREAM", clock: datetime = now) -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, source=source, now_utc=clock
        )

    # The guard took a print on time, a little over two minutes ago, before the stream fell
    # behind. (A guard that has acted on no timestamp does not take a print from before its
    # first-print floor: see test_guard_with_no_price_refuses_a_stale_first_stream_print.)
    on_time_stamp = now - timedelta(seconds=125)
    assert feed("100.10", on_time_stamp, clock=on_time_stamp + timedelta(milliseconds=150))
    assert guard.last_trade_ts == on_time_stamp and guard.last_price_lag_secs < 1.0
    assert guard.stream_is_lagging() is False

    # The next print is 120 s late. R2 stands: it is newer than the last one the guard acted
    # on, so the guard acts on it. But its price is 120 s old the moment it is taken: past the
    # REST fallback and DATA_STALE.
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

    # A REST answer is current as of the request: applied at once it carries no age.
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


@pytest.mark.parametrize(
    ("qty", "late_price", "rest_price"), [(10, "90.00", "100.00"), (-10, "110.00", "100.00")]
)
def test_guard_with_no_price_refuses_a_stale_first_stream_print(
    tmp_path: Path, qty: int, late_price: str, rest_price: str
) -> None:
    """A new guard must not fire its exit on a print made before the stream fell behind.

    The guard has acted on no timestamp, so its first stream print is ordered against its
    first-print floor, 30 s before it began. That print is 147 s old and through the stop. It
    is not evaluated: no trigger, no price, no timestamp. The guard reads stale, the REST quote
    supplies its first price, and after that the late stream is out of order.
    """
    guard, sim = _adopted_guard(tmp_path, qty)
    long = qty > 0
    assert guard.side == ("LONG" if long else "SHORT")
    assert guard.last_trade_ts is None and guard.last_price is None
    now = datetime.now(UTC)
    first_stop = guard.stop
    late = Decimal(late_price)
    assert (late < first_stop) if long else (late > first_stop)  # taken, it would exit

    def feed(price: str, stamp: datetime, origin: Any = "STREAM") -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, source=origin, now_utc=now
        )

    for age_secs in (147.0, 146.0, 31.0):
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        assert feed(late_price, now - timedelta(seconds=age_secs)) is False
        assert guard.triggered is False and guard.reverse_flatten is False
        assert guard.last_trade_ts is None and guard.last_price is None
        assert guard.last_price_source == "" and guard.stop == first_stop
        assert sim.mutating_call_count == 0 and guard.protection_fault_code is None
        # Stale by the age of the print it was offered, and due a REST price on the next poll.
        assert age_secs - 1.0 < guard.last_price_lag_secs < age_secs + 1.0
        assert guard.price_age_secs() > execution.GUARD_DATA_STALE_SECS
        assert guard.price_age_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS
        assert guard.stream_is_lagging() is True
        snapshot = guard.to_position_snapshot("PRE_MARKET")
        assert snapshot["data_stale"] is True and snapshot["last_trade_utc"] is None

    # The REST quote is the first price. It is current, so nothing is stale any more.
    rest_stamp = now - timedelta(milliseconds=200)
    assert feed(rest_price, rest_stamp, "REST_QUOTE") is True
    assert guard.last_price == Decimal(rest_price) and guard.last_price_source == "REST_QUOTE"
    assert guard.last_trade_ts == rest_stamp and guard.triggered is False
    assert guard.last_price_lag_secs == 0.0 and guard.price_age_secs() < 1.0
    assert guard.to_position_snapshot("PRE_MARKET")["data_stale"] is False
    # More of the late stream is now out of order, whatever its price.
    guard.last_exit_check = 0.0
    assert feed(late_price, now - timedelta(seconds=145)) is False
    assert guard.triggered is False and guard.last_trade_ts == rest_stamp
    assert guard.last_price == Decimal(rest_price) and guard.last_price_source == "REST_QUOTE"
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None


@pytest.mark.parametrize("qty", [10, -10])
@pytest.mark.parametrize(
    ("after_floor_usecs", "taken"),
    [(0, True), (1, True), (29_000_000, True), (-1, False), (-117_000_000, False)],
)
def test_first_stream_print_is_ordered_against_the_first_print_floor(
    tmp_path: Path, qty: int, after_floor_usecs: int, taken: bool
) -> None:
    """An adopted guard: the floor is 30 s before the guard began, and it is an ordering.

    The same first print, through the stop. Stamped at the floor or after it, it is taken and
    triggers. Stamped a microsecond before, it is not evaluated.
    """
    assert execution.GUARD_DATA_STALE_SECS == 30.0
    stale = timedelta(seconds=execution.GUARD_DATA_STALE_SECS)
    before = datetime.now(UTC)
    guard, _sim = _adopted_guard(tmp_path, qty)
    now = datetime.now(UTC)
    # Worked out the first time it is asked for with a clock, and kept: 30 s before the guard
    # began. The adoption states no fill time, so that is the whole of it.
    assert guard.first_print_floor_ts is None and guard.last_trade_ts is None
    floor = guard.first_print_floor(now)
    assert before - stale <= floor <= now - stale and guard.first_print_floor_ts == floor
    assert guard.first_print_floor(now + timedelta(seconds=90)) == floor
    stamp = floor + timedelta(microseconds=after_floor_usecs)
    through_stop = Decimal("90.00") if qty > 0 else Decimal("110.00")
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    acted = execution.drive_guard_price(
        guard, through_stop, "PRE_MARKET", trade_ts=stamp, now_utc=now
    )
    assert acted is taken and guard.triggered is taken
    assert guard.last_trade_ts == (stamp if taken else None)
    assert guard.last_price == (through_stop if taken else None)
    assert guard.last_price_source == ("STREAM" if taken else "")
    assert guard.first_print_floor_ts == floor  # the rule reads the floor and never moves it


@pytest.mark.parametrize(
    ("host_behind_secs", "print_age_secs", "taken"),
    [(120.0, 147.0, False), (120.0, 29.0, True), (-120.0, 1.0, True), (-120.0, 31.0, False)],
)
def test_first_print_floor_is_on_the_supervisors_clock_not_the_hosts(
    tmp_path: Path, host_behind_secs: float, print_age_secs: float, taken: bool
) -> None:
    """When the guard began is read on the clock a print's lag is read on.

    The supervisor's clock is the host clock corrected by the measured broker offset. With a
    host that runs two minutes behind, a floor read off the host clock would lie two minutes
    too early, and a guard adopted in the middle of a backlog would take a 147 s-old print
    through its stop. With a host that runs two minutes ahead it would lie in the future and
    keep on-time prints out.
    """
    guard, sim = _adopted_guard(tmp_path)
    clock = datetime.now(UTC) + timedelta(seconds=host_behind_secs)
    stamp = clock - timedelta(seconds=print_age_secs)
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    acted = execution.drive_guard_price(
        guard, Decimal("90.00"), "PRE_MARKET", trade_ts=stamp, now_utc=clock
    )
    assert acted is taken and guard.triggered is taken
    assert guard.last_trade_ts == (stamp if taken else None)
    floor = guard.first_print_floor_ts
    stale = timedelta(seconds=execution.GUARD_DATA_STALE_SECS)
    assert floor is not None and clock - stale - timedelta(seconds=5) < floor <= clock - stale
    if not taken:
        assert guard.last_price is None and sim.mutating_call_count == 0


@pytest.mark.parametrize("qty", [10, -10])
def test_first_stream_print_after_the_floor_is_taken_however_late_it_arrives(
    tmp_path: Path, qty: int
) -> None:
    """The floor is an ordering, not an age limit: the reverse of the 30 s cutoff it replaced.

    The guard began two minutes ago and nothing has priced it (a quiet symbol, REST down). A
    print made after the floor arrives 45 s late. It is the newest price there is, so the
    guard takes it as a guard that holds a price takes a late print that is in order: it can
    trigger, and the price is 45 s old the moment it is taken, so the guard reads stale and
    the REST poll is asked. The 30 s cutoff refused this print.
    """
    guard, sim = _adopted_guard(tmp_path, qty, covered=True)
    _began_ago(guard, 120.0)
    now = datetime.now(UTC)
    late_secs = 45.0
    assert late_secs > execution.GUARD_DATA_STALE_SECS
    stamp = now - timedelta(seconds=late_secs)
    assert stamp > guard.first_print_floor(now)
    through_stop = _through_the_stop(sim, long=qty > 0)
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    assert execution.drive_guard_price(
        guard, through_stop, "PRE_MARKET", trade_ts=stamp, now_utc=now
    )
    assert guard.triggered is True and guard.trigger_cause == "STOP_BREACH"
    assert guard.last_trade_ts == stamp and guard.last_price == through_stop
    assert late_secs - 1.0 < guard.last_price_lag_secs < late_secs + 1.0
    assert guard.price_age_secs() > execution.GUARD_DATA_STALE_SECS
    assert guard.stream_is_lagging() is True
    assert guard.to_position_snapshot("PRE_MARKET")["data_stale"] is True


@pytest.mark.parametrize("qty", [10, -10])
def test_first_stream_print_from_before_the_entry_fill_is_refused(tmp_path: Path, qty: int) -> None:
    """An entry: the floor is the fill, however fresh the print.

    The 30 s cutoff took any first print younger than 30 s. A print made a tenth of a second
    before the fill and through the stop therefore fired the exit of a position that did not
    exist when it was made. It is on time, inside every window, and refused.
    """
    long = qty > 0
    guard, sim = _adopted_guard(tmp_path, qty)
    now = datetime.now(UTC)
    fill = now - timedelta(milliseconds=500)
    assert guard.first_print_floor(now) < fill - timedelta(seconds=29)  # before any fill time
    guard.parent.filled_at = fill  # as the broker's order states it for an entry
    assert guard.first_print_floor(now) == fill

    def feed(price: Decimal, stamp: datetime) -> bool:
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        return execution.drive_guard_price(guard, price, "PRE_MARKET", trade_ts=stamp, now_utc=now)

    through_stop = Decimal("90.00") if long else Decimal("110.00")
    assert (through_stop < guard.stop) if long else (through_stop > guard.stop)
    before_fill = fill - timedelta(milliseconds=100)
    assert feed(through_stop, before_fill) is False
    assert guard.triggered is False and guard.reverse_flatten is False
    assert guard.last_trade_ts is None and guard.last_price is None
    assert guard.last_price_source == "" and sim.mutating_call_count == 0
    # As old as the print it was offered: 0.6 s, so neither stale nor due a REST price for it.
    assert 0.5 < guard.last_price_lag_secs < 1.5 and guard.stream_is_lagging() is False
    # A print made at the fill is a price for this position, and so is every later one.
    at_entry = Decimal("100.05") if long else Decimal("99.95")
    assert feed(at_entry, fill) is True
    assert guard.last_trade_ts == fill and guard.last_price == at_entry
    assert guard.triggered is False and guard.last_price_source == "STREAM"
    # A partial fill: the broker states no fill time yet, and the first fill stands in for it.
    partial, _sim = _adopted_guard(tmp_path / "partial", qty)
    partial.parent.filled_at, partial.first_fill_utc = None, fill
    partial.last_exit_check = 0.0
    assert not execution.drive_guard_price(
        partial, through_stop, "PRE_MARKET", trade_ts=before_fill, now_utc=now
    )
    assert partial.triggered is False and partial.last_price is None


def test_first_print_floor_is_the_fill_time_only_when_that_can_be_ordered_by(
    tmp_path: Path,
) -> None:
    guard, _sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)
    began = guard.first_print_floor(now)
    assert guard.first_print_floor_ts == began
    recent = now - timedelta(seconds=3)
    just_ahead = now + timedelta(milliseconds=500)
    assert execution.FEED_PRINT_FUTURE_TOLERANCE_SECS == 1.0
    cases: list[tuple[Any, datetime | None, datetime]] = [
        (recent, None, recent),  # the fill time the broker states
        (None, recent, recent),  # a partial fill: the first fill seen
        (recent, now - timedelta(hours=1), recent),  # the broker's own time comes first
        (just_ahead, None, just_ahead),  # the broker's clock a little ahead: still the fill
        (now - timedelta(hours=2), None, began),  # an old fill on a restored guard
        (None, now - timedelta(hours=2), began),
        (recent.replace(tzinfo=None), None, began),  # naive: not a time to order by
        (now + timedelta(seconds=5), None, began),  # ahead of the clock: it would refuse all
        (recent.isoformat(), None, began),  # not a time at all
        (recent.isoformat(), recent, began),  # and no partial-fill time is read in its place
    ]
    for stated, first_fill, expected in cases:
        guard.parent.filled_at, guard.first_fill_utc = stated, first_fill
        assert guard.first_print_floor(now) == expected, (stated, first_fill)
    assert guard.first_print_floor_ts == began  # reading the floor never moves the field


@pytest.mark.parametrize("source", ["REST_QUOTE", "REST"])
@pytest.mark.parametrize("before_floor_secs", [0.0, 600.0])
def test_first_print_floor_is_not_a_timestamp_a_rest_answer_is_compared_with(
    tmp_path: Path, source: Any, before_floor_secs: float
) -> None:
    """The floor belongs to the first-print rule alone.

    Written to the guard as the last timestamp it acted on, the floor would make a REST answer
    stamped before it an older price (refused, or held back until the guard had starved), and
    a latest trade stamped at it a confirmation of a price the guard never took. A quiet
    symbol's last trade can be ten minutes old, and it is still that guard's first price.
    """
    guard, sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)
    floor = guard.first_print_floor(now)
    assert guard.last_trade_ts is None and guard.last_price is None
    stamp = floor - timedelta(seconds=before_floor_secs)
    assert execution.drive_guard_price(
        guard, Decimal("100.00"), "PRE_MARKET", trade_ts=stamp, source=source, now_utc=now
    )
    assert guard.last_price == Decimal("100.00") and guard.last_price_source == source
    assert guard.last_trade_ts == stamp and guard.triggered is False
    assert guard.price_age_secs() < 1.0 and sim.mutating_call_count == 0


def test_replaced_guard_keeps_the_first_print_floor_of_its_lifecycle(tmp_path: Path) -> None:
    """A guard object rebuilt for the same position did not begin when it was rebuilt."""
    old, _sim = _adopted_guard(tmp_path)
    _began_ago(old, 600.0)
    new = copy.copy(old)
    new.first_print_floor_ts = datetime.now(UTC)
    assert execution._merge_guard_runtime_state(new, old) is new
    assert new.first_print_floor_ts == old.first_print_floor_ts


def test_first_stream_print_without_a_clock_is_not_held_to_the_floor(tmp_path: Path) -> None:
    """A direct call that passes no clock keeps R2 as it was; every supervisor call passes one."""
    guard, _sim = _adopted_guard(tmp_path)
    old = datetime.now(UTC) - timedelta(seconds=147)
    assert old < guard.first_print_floor()
    assert execution.drive_guard_price(guard, Decimal("100.10"), "PRE_MARKET", trade_ts=old)
    assert guard.last_trade_ts == old and guard.last_price_lag_secs == 0.0
    assert guard.first_print_floor_ts is None  # asked without a clock, nothing is kept


def test_guard_priced_without_a_timestamp_still_refuses_a_stale_stream_print(
    tmp_path: Path,
) -> None:
    """The rule follows the missing timestamp, not the missing price.

    A REST answer that carries no timestamp prices the guard and gives it nothing to order a
    stream print against. A 147 s-old print through the stop is refused all the same. The
    price the guard holds is current, so it is not marked stale by the refused print's age.
    """
    guard, sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)
    assert execution.drive_guard_price(
        guard, Decimal("100.00"), "PRE_MARKET", trade_ts=None, source="REST_QUOTE", now_utc=now
    )
    assert guard.last_price == Decimal("100.00") and guard.last_trade_ts is None
    stop = guard.stop
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    assert not execution.drive_guard_price(
        guard, Decimal("90.00"), "PRE_MARKET", trade_ts=now - timedelta(seconds=147), now_utc=now
    )
    assert guard.triggered is False and guard.stop == stop
    assert guard.last_price == Decimal("100.00") and guard.last_price_source == "REST_QUOTE"
    assert guard.last_trade_ts is None and guard.last_price_lag_secs == 0.0
    assert guard.price_age_secs() < 1.0 and guard.stream_is_lagging() is True
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None


def test_rest_answer_is_aged_by_the_time_since_it_was_received(tmp_path: Path) -> None:
    """REST is asked with the supervisor lock released, so an answer can wait to be applied."""
    guard, _sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)

    def apply(price: str, stamp: datetime, source: Any, waited_secs: float) -> bool:
        return execution.drive_guard_price(
            guard,
            Decimal(price),
            "PRE_MARKET",
            trade_ts=stamp,
            source=source,
            now_utc=now,
            answered_mono=time.monotonic() - waited_secs,
        )

    assert apply("100.10", now - timedelta(seconds=2), "REST_QUOTE", 3.0) is True
    assert 3.0 <= guard.last_price_lag_secs < 4.0
    assert guard.price_age_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS  # due a poll again
    assert apply("100.20", now - timedelta(seconds=1), "REST", 0.0) is True
    assert guard.last_price_lag_secs < 0.5 and guard.price_age_secs() < 1.0
    # The same latest trade again only confirms the price, and that too is aged.
    assert apply("100.20", now - timedelta(seconds=1), "REST", 3.0) is False
    assert 3.0 <= guard.last_price_lag_secs < 4.0


@pytest.mark.parametrize(
    ("qty", "rest_price", "late_price", "source"),
    [
        (10, "110.00", "100.60", "REST_QUOTE"),
        (10, "110.00", "100.60", "REST"),
        (-10, "90.00", "99.40", "REST_QUOTE"),
        (-10, "90.00", "99.40", "REST"),
    ],
)
def test_late_stream_print_after_a_rest_price_cannot_trigger_the_guard(
    tmp_path: Path, qty: int, rest_price: str, late_price: str, source: Any
) -> None:
    """A protective exit must never fire on a stream print older than the price already held.

    REST moves the price the position's way and the stop with it. The next REST poll fails and
    more than the fallback window passes. Then a stream print made 147 s ago arrives, on the
    exit side of the new stop. The guard does not take it, does not trigger, and the newest
    timestamp it acted on does not move back.
    """
    guard, sim = _adopted_guard(tmp_path, qty)
    long = qty > 0
    assert guard.side == ("LONG" if long else "SHORT")
    now = datetime.now(UTC)
    first_stop = guard.stop

    def feed(price: str, stamp: datetime, origin: Any = "STREAM") -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, source=origin, now_utc=now
        )

    rest_stamp = now - timedelta(milliseconds=200)
    assert feed(rest_price, rest_stamp, source) is True
    moved_stop = guard.stop
    assert (moved_stop > first_stop) if long else (moved_stop < first_stop)
    assert guard.last_trade_ts == rest_stamp and guard.triggered is False
    late = Decimal(late_price)
    # Taken, the late print would be through the stop REST has just moved.
    assert (late < moved_stop) if long else (late > moved_stop)

    # The next REST poll fails: more than the fallback window with no price at all.
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    assert guard.price_silence_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    assert feed(late_price, now - timedelta(seconds=147)) is False
    assert guard.triggered is False and guard.reverse_flatten is False
    assert guard.last_trade_ts == rest_stamp
    assert guard.stop == moved_stop and guard.last_price == Decimal(rest_price)
    assert guard.last_price_source == source
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None
    # The guard knows the stream runs late and is due a REST price on the next poll.
    assert guard.stream_is_lagging() is True
    assert guard.price_age_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS

    # However long REST stays down, the late stream stays out: a minute, ten minutes.
    for more_silence in (60.0, 600.0):
        guard.last_price_mono -= more_silence
        assert feed(late_price, now - timedelta(seconds=146)) is False
        assert guard.triggered is False and guard.last_trade_ts == rest_stamp
        assert guard.stop == moved_stop
    assert sim.mutating_call_count == 0
    # A print newer than the REST answer is taken as always.
    assert feed(rest_price, now) is True
    assert guard.last_trade_ts == now and guard.triggered is False


def test_one_bad_timestamp_cannot_starve_the_guard(tmp_path: Path) -> None:
    """The one case where an older stream print is taken: the guard's own stamp is in the future."""
    guard, sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)

    def feed(price: str, stamp: datetime) -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, now_utc=now
        )

    bad = now + timedelta(minutes=10)
    assert feed("100.10", bad) is True and guard.last_trade_ts == bad
    # Every real print is now older than the guard's stamp. While the guard has a recent price
    # they stay out of order.
    assert feed("100.20", now) is False and guard.last_trade_ts == bad
    # Once it has had no price for the fallback window, the next print that is on time itself
    # is taken and replaces the bad stamp. A late one is not: through the stop or not, a print
    # made minutes ago does not get in on the strength of a wrong timestamp.
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    just_late = execution.GUARD_PRICE_REST_FALLBACK_SECS + 0.001
    for age_secs in (147.0, 31.0, just_late):
        assert feed("90.00", now - timedelta(seconds=age_secs)) is False
        assert guard.triggered is False and guard.last_trade_ts == bad
        assert guard.last_price == Decimal("100.10")
    on_time = now - timedelta(seconds=execution.GUARD_PRICE_REST_FALLBACK_SECS)
    assert feed("100.20", on_time) is True
    assert guard.last_trade_ts == on_time and guard.last_price == Decimal("100.20")
    assert feed("100.20", now) is True and guard.last_trade_ts == now
    # Ordering is back in force: with a sound stamp no silence lets an older print in.
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    assert feed("90.00", now - timedelta(seconds=147)) is False
    assert guard.triggered is False and guard.last_trade_ts == now

    # A stamp inside the tolerance is not a bad one: nothing older gets past it.
    near = now + timedelta(seconds=execution.FEED_PRINT_FUTURE_TOLERANCE_SECS)
    assert feed("100.30", near) is True and guard.last_trade_ts == near
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    assert feed("90.00", now) is False
    assert guard.triggered is False and guard.last_trade_ts == near
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None


@pytest.mark.parametrize(
    ("qty", "print_price"), [(10, "110.00"), (-10, "90.00")], ids=["long", "short"]
)
def test_rest_quote_that_waited_while_a_newer_print_was_taken_cannot_drive_the_guard(
    tmp_path: Path, qty: int, print_price: str
) -> None:
    """REST is asked with the lock released, and an answer can wait for a slow second request.

    The quote is answered at 100. While it waits, a newer stream print moves the price the
    position's way and the stop with it, past the quote's mark. Then the guard goes quiet for
    longer than the fallback window. When the answer is applied the guard has had no price for
    that window, but it was not without one when the answer was received: the older quote is
    refused, and nothing it would have done happens.
    """
    guard, sim = _adopted_guard(tmp_path, qty)
    long = qty > 0
    now = datetime.now(UTC)
    quote_mark = Decimal("100.00")

    def drive(price: Decimal, stamp: datetime, source: Any, **extra: Any) -> bool:
        return execution.drive_guard_price(
            guard, price, "PRE_MARKET", trade_ts=stamp, source=source, now_utc=now, **extra
        )

    quote_stamp = now - timedelta(milliseconds=300)
    answered_mono = time.monotonic()  # the quote is in hand; the latest-trade request runs on
    print_stamp = now - timedelta(milliseconds=100)
    assert drive(Decimal(print_price), print_stamp, "STREAM") is True
    moved_stop, peak = guard.stop, guard.peak_favorable_px
    # Applied, the quote's mark would be through the stop the print has just moved.
    assert (quote_mark < moved_stop) if long else (quote_mark > moved_stop)
    # The second request takes longer than the fallback window, and the guard sees no print.
    waited = execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    guard.last_price_mono -= waited
    answered_mono -= waited
    guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
    assert guard.price_silence_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS
    assert answered_mono < guard.last_price_mono

    assert drive(quote_mark, quote_stamp, "REST_QUOTE", answered_mono=answered_mono) is False
    assert guard.triggered is False and guard.reverse_flatten is False
    assert guard.stop == moved_stop and guard.peak_favorable_px == peak
    assert guard.last_price == Decimal(print_price) and guard.last_trade_ts == print_stamp
    assert guard.last_price_source == "STREAM"
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None

    # Control: the same quote received after the guard had gone quiet is the NBBO as of its
    # request. It is taken, and a mark through the stop does trigger.
    guard.last_exit_check = 0.0
    received_now = time.monotonic()
    assert drive(quote_mark, quote_stamp, "REST_QUOTE", answered_mono=received_now) is True
    assert guard.triggered is True and guard.last_trade_ts == print_stamp


@pytest.mark.parametrize(
    ("qty", "moved", "old_trade"),
    [(10, "110.00", "100.60"), (-10, "90.00", "99.40")],
    ids=["long", "short"],
)
def test_older_rest_latest_trade_is_never_evaluated_but_an_older_quote_still_is(
    tmp_path: Path, qty: int, moved: str, old_trade: str
) -> None:
    """A latest trade older than the price the guard holds is an older price, starving or not."""
    guard, sim = _adopted_guard(tmp_path, qty)
    long = qty > 0
    now = datetime.now(UTC)

    def feed(price: str, stamp: datetime, source: Any) -> bool:
        return execution.drive_guard_price(
            guard, Decimal(price), "PRE_MARKET", trade_ts=stamp, source=source, now_utc=now
        )

    quote_stamp = now - timedelta(milliseconds=200)
    assert feed(moved, quote_stamp, "REST_QUOTE") is True
    moved_stop = guard.stop
    assert (Decimal(old_trade) < moved_stop) if long else (Decimal(old_trade) > moved_stop)
    for silence_secs in (execution.GUARD_PRICE_REST_FALLBACK_SECS + 1, 60.0, 600.0):
        guard.last_price_mono -= silence_secs
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        held_mono = guard.last_price_mono
        # The last trade on the tape was made a minute before the quote the guard holds.
        assert feed(old_trade, now - timedelta(seconds=60), "REST") is False
        assert guard.triggered is False and guard.stop == moved_stop
        assert guard.last_price == Decimal(moved) and guard.last_trade_ts == quote_stamp
        assert guard.last_price_source == "REST_QUOTE"
        # Refused, not confirmed: the age of the held price keeps running.
        assert guard.last_price_mono == held_mono
        assert guard.price_age_secs() > execution.GUARD_PRICE_REST_FALLBACK_SECS
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None
    # The print the guard already has still confirms that nothing newer traded.
    assert feed(moved, quote_stamp, "REST") is False
    assert guard.price_age_secs() < 1.0 and guard.last_trade_ts == quote_stamp
    # An older-stamped quote is the NBBO as of its request: once the guard has had no price for
    # the fallback window it is taken, and it does not move the timestamp back.
    guard.last_price_mono -= execution.GUARD_PRICE_REST_FALLBACK_SECS + 1
    assert feed(moved, now - timedelta(seconds=300), "REST_QUOTE") is True
    assert guard.last_trade_ts == quote_stamp and guard.price_age_secs() < 1.0
    assert guard.triggered is False and sim.mutating_call_count == 0


def test_late_print_newer_than_an_old_rest_quote_is_still_taken(tmp_path: Path) -> None:
    """Pinned limit: ordering is by exchange timestamp, and a REST quote carries its own.

    When the REST quote's own timestamp is older than the late stream prints (an NBBO that has
    not moved for minutes), a late print is still the newest by exchange time and the guard
    takes it. Its price reads stale at once, so the status says DATA_STALE and the REST poll
    keeps running, instead of the guard looking fresh. The protective mark of such a quote is
    the bid for a long and the ask for a short, standing unchanged since before the print was
    made, so a regular print of that time could not have traded through it.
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
    root: Path,
    rest: Any,
    *,
    ticks: int = 7,
    lag_secs: float = 120.0,
    priced_on_time: bool = False,
) -> tuple[SimpleNamespace, Any]:
    """LIVE supervisor over an adopted NVDA long whose stream prints arrive ``lag_secs`` late.

    The guard has no price when the first late print arrives. With ``priced_on_time`` it took
    one print on time before the stream fell behind, so the late prints are in order for it.
    """
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")

    def on_time_print_before_the_lag(ctx: SimpleNamespace) -> None:
        taken = _ago(lag_secs + 60.0)
        _began_ago(ctx.guards["NVDA"], lag_secs + 65.0)  # the position is older than that print
        assert execution.drive_guard_price(
            ctx.guards["NVDA"],
            Decimal("100.00"),
            "PRE_MARKET",
            trade_ts=taken,
            now_utc=taken + timedelta(milliseconds=150),
        )

    def lagged_prints(ctx: SimpleNamespace) -> None:
        for _ in range(10):
            ctx.sip.deliver("NVDA", "100.00", _ago(lag_secs))

    script: dict[int, Any] = dict.fromkeys(range(2, ticks), lagged_prints)
    if priced_on_time:
        script[1] = on_time_print_before_the_lag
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
        script=script,
    )
    return run, sim


@pytest.mark.parametrize("priced_on_time", [False, True])
def test_lagged_guard_prints_with_rest_down_report_data_stale(
    tmp_path: Path, priced_on_time: bool
) -> None:
    down = tiers._LatestTrades()
    down.broken = True
    run, sim = _lagged_guard_run(tmp_path, down, priced_on_time=priced_on_time)
    statuses = _statuses(run)
    # Fifty prints arrived "just now", every one of them two minutes old.
    assert "SUPERVISING" not in statuses and "DATA_STALE" in statuses
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    stale_doc = next(doc for doc in _status_docs(run) if doc["status"] == "DATA_STALE")
    assert stale_doc["data_plane"]["data_stale_symbols"] == ["NVDA"]
    position = stale_doc["active_positions"][0]
    assert position["data_stale"] is True and position["price_age_secs"] > 119.0
    guard = run.ctx.guards["NVDA"]
    if priced_on_time:
        # In order for a guard that has a timestamp: taken, and stale from the moment it is.
        assert position["last_price_source"] == "STREAM"
        assert guard.last_price == Decimal("100.00") and guard.last_trade_ts is not None
    else:
        # A print two minutes old is no first price: the guard took nothing from the stream.
        assert position["last_price_source"] == "" and position["last_trade_utc"] is None
        assert guard.last_price is None and guard.last_trade_ts is None
    assert guard.triggered is False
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


def test_guard_print_late_inside_the_silence_window_reports_data_stale(tmp_path: Path) -> None:
    """45 s late with REST down: the guard's own event-time age raises DATA_STALE.

    The guard has a price from before the stream fell behind, so the late prints are in order
    and it takes them. The prints are arriving, so the feed is not silent: it reads
    FEED_LAGGING, and over that the status names the stale guard. Neither layer lets the
    status say SUPERVISING.
    """
    lag_secs = 45.0
    assert execution.GUARD_DATA_STALE_SECS < lag_secs < execution.FEED_SILENCE_MAX_SECS
    assert _feed_state(lag_secs=lag_secs, is_live=True) == "FEED_LAGGING"
    down = tiers._LatestTrades()
    down.broken = True
    run, sim = _lagged_guard_run(tmp_path, down, lag_secs=lag_secs, priced_on_time=True)
    statuses = _statuses(run)
    # DATA_STALE is published over the feed state, so a guard price aged by receipt (which
    # would leave FEED_LAGGING showing) fails here as well as one that reads SUPERVISING.
    assert set(statuses) == {"AWAITING_MARKET_DATA", "DATA_STALE", "STOPPED"}
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-2:] == ["DATA_STALE", "STOPPED"]
    stale_docs = [doc for doc in _status_docs(run) if doc["status"] == "DATA_STALE"]
    for doc in stale_docs:
        assert lag_secs - 1.0 < doc["feed_lag_secs"]["sip"] < lag_secs + 15.0
        assert doc["data_plane"]["data_stale_symbols"] == ["NVDA"]
    position = stale_docs[0]["active_positions"][0]
    assert position["data_stale"] is True and position["last_price_source"] == "STREAM"
    assert lag_secs - 1.0 < position["price_age_secs"] < lag_secs + 15.0
    assert run.status["data_plane"]["rest_polls"] >= 3
    assert tiers._position_qty(sim, "NVDA") == 10 and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert run.status["supervision_faults"]["process"] == 0


@pytest.mark.parametrize(
    ("lag_secs", "expected", "never"),
    [(3.0, "SUPERVISING", "FEED_LAGGING"), (8.0, "FEED_LAGGING", "SUPERVISING")],
)
def test_live_feed_state_follows_the_five_second_entry_window(
    tmp_path: Path, lag_secs: float, expected: str, never: str
) -> None:
    """LIVE, through guard prints: 8 s late is FEED_LAGGING where PAPER still supervises."""
    rest = tiers._LatestTrades()
    rest.latest["NVDA"] = SimpleNamespace(price=100.0, timestamp=datetime.now(UTC))
    run, sim = _lagged_guard_run(tmp_path, rest, lag_secs=lag_secs)
    statuses = _statuses(run)
    assert run.status["paper_only"] is False and run.status["feed_lag_limit_secs"] == 5.0
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    first = statuses.index(expected)
    assert set(statuses[:first]) == {"AWAITING_MARKET_DATA"}
    assert set(statuses[first:-1]) == {expected} and never not in statuses
    # The guard is not stale: REST confirms its price while the stream runs late.
    assert "DATA_STALE" not in statuses and run.status["data_plane"]["data_stale_symbols"] == []
    assert lag_secs <= run.status["feed_lag_secs"]["sip"] < lag_secs + 4.0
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
    # The guard has no price, and two-minute-old prints do not give it one: it is stale, and
    # the next tick says so before it does anything else. Its REST poll then supplies a current
    # price and the flag clears. After that the late prints are older than what REST gave, so
    # they are out of order and the guard follows REST, asked on every poll.
    assert guard.last_price_source == "REST" and guard.last_trade_ts == rest_stamp
    assert guard.stream_is_lagging() is True and guard.price_age_secs() < 5.0
    assert run.status["data_plane"]["rest_polls"] >= 4
    assert run.status["data_plane"]["data_stale_symbols"] == []
    # The feed is two minutes behind: whatever the guard does, the status is never SUPERVISING.
    assert set(statuses) == {"AWAITING_MARKET_DATA", "DATA_STALE", "FEED_LAGGING", "STOPPED"}
    assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
    assert 119.0 < run.status["feed_lag_secs"]["sip"] < 135.0
    # Bounded reporting: fifty late prints raise the flag once and clear it once, to the
    # feed's own state, which is late.
    entered = [i for i, s in enumerate(statuses) if s == "DATA_STALE" and statuses[i - 1] != s]
    assert len(entered) == 1
    assert set(statuses[: entered[0]]) == {"AWAITING_MARKET_DATA"}
    assert set(statuses[entered[0] + 1 : -1]) == {"FEED_LAGGING"}
    assert len(statuses) <= 8, statuses
    assert tiers._position_qty(sim, "NVDA") == 10 and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert run.status["supervision_faults"]["process"] == 0
    assert run.status["supervision_faults"]["rest_poll"] == 0


def test_on_time_guard_prints_still_report_supervising(tmp_path: Path) -> None:
    """Control for the runs above: the same loop with prints that are not late."""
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
    assert "FEED_LAGGING" not in statuses
    assert rest.requests == [] and run.status["data_plane"]["rest_polls"] == 0
    assert run.ctx.guards["NVDA"].last_price_source == "STREAM"


# ---------------------------------------------------------------------------------------------
# Part C through the loop: REST prices, then a late stream print
# ---------------------------------------------------------------------------------------------


class _ScriptedQuotes:
    """Market-data client stand-in with a scriptable NBBO per symbol and no latest trade.

    ``symbol_or_symbols`` is one symbol or a list of them, as on the real client.
    """

    def __init__(self) -> None:
        self.nbbo: dict[str, tuple[str, str]] = {}
        self.requests: list[Any] = []
        self.served: list[datetime] = []
        self.broken = False

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        self.requests.append(request)
        if self.broken:
            raise RuntimeError("market data REST is down")
        symbols = request.symbol_or_symbols
        wanted = [symbols] if isinstance(symbols, str) else list(symbols)
        stamp = datetime.now(UTC)
        self.served.append(stamp)
        return {
            symbol: SimpleNamespace(
                bid_price=float(self.nbbo[symbol][0]),
                ask_price=float(self.nbbo[symbol][1]),
                bid_size=1,
                ask_size=1,
                timestamp=stamp,
            )
            for symbol in wanted
            if symbol in self.nbbo
        }


def test_guard_keepalive_poll_is_answered_by_the_rest_quote(tmp_path: Path) -> None:
    """The poll asks for a list of symbols, and the quote answer drives the guard."""
    # The default market-data stand-in of the harness, which has quotes and no latest trade.
    run, sim = _lagged_guard_run(tmp_path, None)
    guard = run.ctx.guards["NVDA"]
    assert guard.last_price_source == "REST_QUOTE" and guard.last_price == Decimal("100.0")
    assert run.status["data_plane"]["rest_polls"] >= 4
    assert run.status["supervision_faults"]["rest_poll"] == 0
    assert run.status["data_plane"]["data_stale_symbols"] == []
    assert _statuses(run)[-2] == "FEED_LAGGING"  # the stream is late; the guard is not stale
    assert tiers._position_qty(sim, "NVDA") == 10

    # A scripted NBBO: the long guard is marked at the bid, and every request was a list.
    quotes = _ScriptedQuotes()
    quotes.nbbo["NVDA"] = ("103.00", "103.02")
    scripted, _sim = _lagged_guard_run(tmp_path / "scripted", quotes)
    marked = scripted.ctx.guards["NVDA"]
    assert marked.last_price_source == "REST_QUOTE" and marked.last_price == Decimal("103.0")
    assert marked.last_trade_ts == quotes.served[-1]
    assert quotes.requests and all(
        list(request.symbol_or_symbols) == ["NVDA"] for request in quotes.requests
    )
    assert all(not isinstance(request.symbol_or_symbols, str) for request in quotes.requests)
    assert scripted.status["supervision_faults"]["rest_poll"] == 0


@pytest.mark.parametrize("answered_by", ["quote", "trade"])
def test_late_stream_print_cannot_exit_a_guard_that_rest_has_moved(
    tmp_path: Path, answered_by: str
) -> None:
    """Through the supervisor loop: REST raises the price, REST fails, a 147 s-old print comes."""
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    rest: Any
    if answered_by == "quote":
        rest = _ScriptedQuotes()
        rest.nbbo["NVDA"] = ("110.00", "110.02")
    else:
        rest = tiers._LatestTrades()
        rest.latest["NVDA"] = SimpleNamespace(price=110.0, timestamp=datetime.now(UTC))
    seen: dict[str, Any] = {}

    def rest_goes_down(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["stop"], seen["stamp"] = guard.stop, guard.last_trade_ts
        seen["price"], seen["source"] = guard.last_price, guard.last_price_source
        seen["broker_calls"] = sim.mutating_call_count
        rest.broken = True

    def late_lower_print(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        seen.setdefault("silence", []).append(guard.price_silence_secs())
        ctx.sip.deliver("NVDA", "100.60", _ago(147))

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=8,
        # With the fallback window at zero any time without a price counts as "no price for
        # the fallback window": the gap a failed REST poll leaves.
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
        script={3: rest_goes_down, 4: late_lower_print, 5: late_lower_print, 6: late_lower_print},
    )
    guard = run.ctx.guards["NVDA"]
    # REST had moved the price to 110 and the stop with it, above the late print's 100.60.
    assert seen["price"] == Decimal("110.0") and seen["stop"] > Decimal("100.60")
    assert seen["source"] == ("REST_QUOTE" if answered_by == "quote" else "REST")
    assert all(silence > 0.0 for silence in seen["silence"])
    # Three late prints later nothing has moved: no trigger, no exit order, no step back.
    assert guard.triggered is False and guard.lifecycle_closed is False
    assert guard.last_trade_ts == seen["stamp"] and guard.stop == seen["stop"]
    assert guard.last_price == seen["price"] and guard.last_price_source == seen["source"]
    assert sim.mutating_call_count == seen["broker_calls"]
    assert tiers._position_qty(sim, "NVDA") == 10
    assert run.status["supervision_faults"]["process"] == 0
    # REST stayed down and was asked on every tick; the feed itself reads late.
    assert run.status["supervision_faults"]["rest_poll"] >= 3
    assert "SUPERVISING" not in _statuses(run)[_statuses(run).index("FEED_LAGGING") :]


@pytest.mark.parametrize("rest_up", [True, False])
@pytest.mark.parametrize(
    ("qty", "late_price", "nbbo"),
    [(10, "90.00", ("100.00", "100.02")), (-10, "110.00", ("99.98", "100.00"))],
)
def test_stale_first_stream_print_cannot_exit_a_new_guard(
    tmp_path: Path, qty: int, late_price: str, nbbo: tuple[str, str], rest_up: bool
) -> None:
    """Through the supervisor loop: a guard with no price gets 147 s-old prints through its stop.

    No trigger and no exit order. With REST up the quote supplies the first price and the guard
    follows it; with REST down the guard stays without a price and the status says DATA_STALE.
    """
    long = qty > 0
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", qty, "100.00")
    quotes = _ScriptedQuotes()
    quotes.nbbo["NVDA"] = nbbo
    quotes.broken = not rest_up
    seen: dict[str, Any] = {"after": []}

    def stale_print(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        if "stop" not in seen:
            # Nothing has priced this guard yet: no stream print and no REST answer.
            seen["stop"], seen["broker_calls"] = guard.stop, sim.mutating_call_count
            seen["before"] = (guard.last_price, guard.last_trade_ts, len(quotes.requests))
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        ctx.sip.deliver("NVDA", late_price, _ago(147))
        seen["after"].append((guard.triggered, guard.last_price_source, guard.last_price))

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=quotes,
        cadence=3600.0,
        ticks=7,
        constants={"GUARD_REST_POLL_SECS": 0.0},
        script=dict.fromkeys(range(2, 7), stale_print),
    )
    guard = run.ctx.guards["NVDA"]
    statuses = _statuses(run)
    assert guard.side == ("LONG" if long else "SHORT")
    assert seen["before"] == (None, None, 0)
    late = Decimal(late_price)
    assert (late < seen["stop"]) if long else (late > seen["stop"])  # taken, it would exit
    # The first stale print: refused, as older than the guard's first-print floor.
    assert seen["after"][0] == (False, "", None)
    # Five stale prints later: no trigger, no exit order, the position and its stop stand.
    assert len(seen["after"]) == 5 and not any(triggered for triggered, _, _ in seen["after"])
    assert guard.triggered is False and guard.lifecycle_closed is False
    assert guard.reverse_flatten is False and guard.stop == seen["stop"]
    assert sim.mutating_call_count == seen["broker_calls"]
    assert tiers._position_qty(sim, "NVDA") == qty
    assert tiers._stop_cover_qty(sim, "NVDA") == abs(qty)
    assert run.status["supervision_faults"]["process"] == 0
    assert "SUPERVISING" not in statuses and statuses[-1] == "STOPPED"
    assert quotes.requests and run.status["data_plane"]["rest_polls"] == len(quotes.requests)
    if rest_up:
        # REST_QUOTE drives the guard: the protective side of a current NBBO.
        mark = Decimal(nbbo[0] if long else nbbo[1])
        assert guard.last_price == mark and guard.last_price_source == "REST_QUOTE"
        assert guard.last_trade_ts == quotes.served[-1]
        assert [source for _, source, _ in seen["after"][1:]] == ["REST_QUOTE"] * 4
        assert run.status["supervision_faults"]["rest_poll"] == 0
        assert run.status["data_plane"]["data_stale_symbols"] == []
        # Stale until REST had answered, once, then the feed's own state: late.
        entered = [i for i, s in enumerate(statuses) if s == "DATA_STALE" and statuses[i - 1] != s]
        assert len(entered) == 1 and set(statuses[entered[0] + 1 : -1]) == {"FEED_LAGGING"}
    else:
        assert guard.last_price is None and guard.last_trade_ts is None
        assert guard.last_price_source == ""
        assert [source for _, source, _ in seen["after"]] == [""] * 5
        assert run.status["supervision_faults"]["rest_poll"] >= 3
        assert run.status["data_plane"]["data_stale_symbols"] == ["NVDA"]
        assert statuses[-2] == "DATA_STALE"
        position = _status_docs(run)[-2]["active_positions"][0]
        assert position["data_stale"] is True and position["price_age_secs"] > 146.0


# ---------------------------------------------------------------------------------------------
# Part C: the gap the REST poll leaves open while the supervisor lock is released
# ---------------------------------------------------------------------------------------------


class _GapQuotes(_ScriptedQuotes):
    """``_ScriptedQuotes`` with a latest trade for the symbols it has no quote for.

    The poll asks for the quotes first and then, for what they did not serve, for the latest
    trades. ``in_flight`` runs once, inside that second request: the quotes are answered and
    the supervisor lock is released, so whatever it does happens in the gap.

    ``quote_in_flight`` runs once inside the quote request itself, after the answer has been
    made up and before it is returned: an answer that is held on its way back.
    """

    def __init__(self) -> None:
        super().__init__()
        self.trades: dict[str, float] = {}
        self.trade_requests: list[Any] = []
        self.in_flight: Any = None
        self.quote_in_flight: Any = None

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        answer = super().get_stock_latest_quote(request)
        hook, self.quote_in_flight = self.quote_in_flight, None
        if hook is not None:
            hook()
        return answer

    def get_stock_latest_trade(self, request: Any) -> dict[str, Any]:
        self.trade_requests.append(request)
        hook, self.in_flight = self.in_flight, None
        if hook is not None:
            hook()
        symbols = request.symbol_or_symbols
        wanted = [symbols] if isinstance(symbols, str) else list(symbols)
        stamp = datetime.now(UTC)
        return {
            symbol: SimpleNamespace(price=self.trades[symbol], timestamp=stamp)
            for symbol in wanted
            if symbol in self.trades
        }


def _gap_run(
    root: Path,
    in_flight: Any,
    *,
    qty: int = 10,
    ticks: int = 5,
    advances: list[tuple[str, str]] | None = None,
) -> tuple[SimpleNamespace, Any, _GapQuotes, dict[str, Any]]:
    """LIVE supervisor over NVDA (quoted) and AMD (latest trade only), both polled every tick.

    ``in_flight(ctx, rest, seen)`` runs in the gap of the poll of tick 3. ``seen["after"]`` is
    the NVDA guard as that tick left it, read before tick 4. ``advances`` is a list the caller
    appends to from a spy; how long it was when tick 3 ended is ``seen["advances_after"]``.
    """
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", qty, "100.00")
    sim.open_position("AMD", 10, "50.00")
    rest = _GapQuotes()
    rest.nbbo["NVDA"] = ("100.00", "100.02") if qty > 0 else ("99.98", "100.00")
    rest.trades["AMD"] = 50.0
    seen: dict[str, Any] = {}

    def arm(ctx: SimpleNamespace) -> None:
        guard = seen["guard"] = ctx.guards["NVDA"]
        seen["before"] = (guard.last_price, guard.last_trade_ts, guard.stop)
        rest.in_flight = lambda: in_flight(ctx, rest, seen)

    def read_back(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["after"] = (guard.last_price, guard.last_trade_ts, guard.stop)
        seen["after_guard"] = guard
        seen["after_lag"] = guard.last_price_lag_secs
        seen["after_source"] = guard.last_price_source
        seen["advances_after"] = len(advances or ())

    run = tiers._run_p3_supervisor(
        root,
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=ticks,
        # Every guard is due a REST price on every tick of this millisecond run.
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
        script={3: arm, 4: read_back},
    )
    assert rest.in_flight is None and "after" in seen  # the gap was entered, once
    return run, sim, rest, seen


@pytest.mark.parametrize(
    ("qty", "print_price"), [(10, "110.00"), (-10, "90.00")], ids=["long", "short"]
)
def test_quote_overtaken_while_the_poll_was_in_flight_cannot_exit_the_guard(
    tmp_path: Path, qty: int, print_price: str
) -> None:
    """Through the loop: quote answered, a newer print in the gap, the second request held.

    The print moves the price the position's way and the stop past the quote's mark. The quote
    that was already in hand is then applied to a guard that has had no price for the fallback
    window. It must not fire the exit and must not move the stop or the peak.
    """
    long = qty > 0

    def newer_print_in_the_gap(ctx: SimpleNamespace, rest: _GapQuotes, seen: dict) -> None:
        guard = ctx.guards["NVDA"]
        seen["quote_stamp"] = rest.served[-1]  # this poll's quote is in hand
        seen["print_stamp"] = datetime.now(UTC)
        seen["handled"] = _deliver_from_another_thread(
            ctx, "NVDA", print_price, seen["print_stamp"]
        )
        seen["after_print"] = (guard.last_price, guard.last_trade_ts, guard.stop)
        seen["peak"] = guard.peak_favorable_px
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        # The market has moved: every later REST quote says so too.
        moved = Decimal(print_price)
        rest.nbbo["NVDA"] = (
            (str(moved), str(moved + Decimal("0.02")))
            if long
            else (str(moved - Decimal("0.02")), str(moved))
        )
        time.sleep(0.05)  # the latest-trade request is held, and the guard sees no print

    run, sim, _rest, seen = _gap_run(tmp_path, newer_print_in_the_gap, qty=qty)
    guard = run.ctx.guards["NVDA"]
    # The print was handled while the poll was in flight, after the quote had been answered.
    assert seen["handled"] is True and seen["quote_stamp"] < seen["print_stamp"]
    price, stamp, moved_stop = seen["after_print"]
    assert price == Decimal(print_price) and stamp == seen["print_stamp"]
    first_stop = seen["before"][2]
    assert (moved_stop > first_stop) if long else (moved_stop < first_stop)
    old_mark = Decimal("100.00")
    assert (old_mark < moved_stop) if long else (old_mark > moved_stop)  # applied, it would exit
    # The overtaken quote changed nothing: the guard stood as the print had left it.
    assert seen["after"] == seen["after_print"] and seen["after_source"] == "STREAM"
    assert guard.triggered is False and guard.reverse_flatten is False
    assert guard.stop == moved_stop and guard.peak_favorable_px == seen["peak"]
    assert _exit_orders(sim) == [] and tiers._position_qty(sim, "NVDA") == qty
    assert run.status["supervision_faults"]["rest_poll"] == 0
    assert run.status["supervision_faults"]["process"] == 0


@pytest.mark.parametrize(
    ("qty", "print_price"), [(10, "110.00"), (-10, "90.00")], ids=["long", "short"]
)
def test_quote_held_past_the_fallback_window_cannot_exit_a_guard_that_took_a_newer_print(
    tmp_path: Path, qty: int, print_price: str
) -> None:
    """Through the loop, with the fallback window as shipped: the quote request itself is slow.

    The answer is made up when the request arrives and is then held for longer than the
    window. Meanwhile a print moves the price the position's way and the stop past the quote's
    mark. When the answer comes back, the guard has had no price for more than the window,
    counted from that print: judged at the moment the answer was received it looks starved,
    and an older-stamped quote is what a starved guard takes. It took a price after the
    request was sent, so the quote must not fire the exit or move the stop or the peak.
    """
    long = qty > 0
    assert execution.GUARD_PRICE_REST_FALLBACK_SECS == 2.0
    hold_secs = execution.GUARD_PRICE_REST_FALLBACK_SECS + 0.2
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", qty, "100.00")
    rest = _GapQuotes()
    rest.nbbo["NVDA"] = ("100.00", "100.02") if long else ("99.98", "100.00")
    seen: dict[str, Any] = {}

    def first_price(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("NVDA", "100.00", datetime.now(UTC))

    def held_on_its_way_back(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["quote_stamp"] = rest.served[-1]  # this poll's answer is made up
        seen["print_stamp"] = datetime.now(UTC)
        seen["handled"] = _deliver_from_another_thread(
            ctx, "NVDA", print_price, seen["print_stamp"]
        )
        seen["taken_mono"] = guard.last_price_mono
        seen["after_print"] = (guard.last_price, guard.last_trade_ts, guard.stop)
        seen["peak"] = guard.peak_favorable_px
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        # The market has moved: every later REST quote says so too.
        moved = Decimal(print_price)
        rest.nbbo["NVDA"] = (
            (str(moved), str(moved + Decimal("0.02")))
            if long
            else (str(moved - Decimal("0.02")), str(moved))
        )
        time.sleep(hold_secs)
        seen["released_mono"] = time.monotonic()

    def arm(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["before"] = (guard.last_price, guard.last_trade_ts, guard.stop)
        guard.last_price_mono -= 3.0  # no price for three seconds: the poll asks for one
        seen["requests_before"] = len(rest.requests)
        rest.quote_in_flight = lambda: held_on_its_way_back(ctx)

    def read_back(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["after"] = (guard.last_price, guard.last_trade_ts, guard.stop)
        seen["after_source"] = guard.last_price_source

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=5,
        constants={"GUARD_REST_POLL_SECS": 0.0},  # the 2 s fallback window is the shipped one
        script={2: first_price, 3: arm, 4: read_back},
        deadline=30.0,
    )
    guard = run.ctx.guards["NVDA"]
    assert rest.quote_in_flight is None and "after" in seen  # the request was held, once
    assert seen["before"][0] == Decimal("100.00")
    # The print was handled while the request was out, after the answer had been made up.
    assert seen["handled"] is True and seen["quote_stamp"] < seen["print_stamp"]
    price, stamp, moved_stop = seen["after_print"]
    assert price == Decimal(print_price) and stamp == seen["print_stamp"]
    # What this test is about: the answer was received more than the fallback window after
    # the guard took that print.
    waited = seen["released_mono"] - seen["taken_mono"]
    assert waited > execution.GUARD_PRICE_REST_FALLBACK_SECS, waited
    first_stop = seen["before"][2]
    assert (moved_stop > first_stop) if long else (moved_stop < first_stop)
    old_mark = Decimal("100.00")
    assert (old_mark < moved_stop) if long else (old_mark > moved_stop)  # applied, it would exit
    # The held quote changed nothing: the guard stood as the print had left it.
    assert seen["after"] == seen["after_print"] and seen["after_source"] == "STREAM"
    assert guard.triggered is False and guard.reverse_flatten is False
    assert guard.stop == moved_stop and guard.peak_favorable_px == seen["peak"]
    assert _exit_orders(sim) == [] and tiers._position_qty(sim, "NVDA") == qty
    # The next poll's quote is stamped after the print and is taken as usual.
    assert len(rest.requests) >= seen["requests_before"] + 2
    assert guard.last_price_source == "REST_QUOTE"
    assert run.status["supervision_faults"]["rest_poll"] == 0
    assert run.status["supervision_faults"]["process"] == 0


@pytest.mark.parametrize("qty", [10, -10], ids=["long", "short"])
def test_older_stamped_quote_is_refused_by_a_guard_priced_after_the_request_was_sent(
    tmp_path: Path, qty: int
) -> None:
    """``sent_mono`` in ``drive_guard_price``: what it refuses and what it leaves alone."""
    long = qty > 0
    guard, sim = _adopted_guard(tmp_path, qty)
    now = datetime.now(UTC)
    moved = Decimal("110.00") if long else Decimal("90.00")
    quote_mark = Decimal("100.00")

    def quote(stamp: datetime, *, sent_mono: float | None, answered_mono: float) -> bool:
        guard.last_exit_check = 0.0  # no exit throttle stands in the way of a trigger
        return execution.drive_guard_price(
            guard,
            quote_mark,
            "PRE_MARKET",
            trade_ts=stamp,
            source="REST_QUOTE",
            now_utc=now,
            answered_mono=answered_mono,
            sent_mono=sent_mono,
        )

    print_stamp = now - timedelta(milliseconds=100)
    assert execution.drive_guard_price(
        guard, moved, "PRE_MARKET", trade_ts=print_stamp, now_utc=now
    )
    moved_stop = guard.stop
    assert (quote_mark < moved_stop) if long else (quote_mark > moved_stop)
    older = print_stamp - timedelta(milliseconds=200)
    # The print was taken three seconds ago, and the answer has just been received: the
    # guard has been without a price for longer than the fallback window.
    guard.last_price_mono -= 3.0
    taken_mono, received_mono = guard.last_price_mono, time.monotonic()
    assert received_mono - taken_mono > execution.GUARD_PRICE_REST_FALLBACK_SECS
    # Sent before the print was taken: refused, and nothing it would have done happens.
    assert quote(older, sent_mono=taken_mono - 0.5, answered_mono=received_mono) is False
    assert guard.triggered is False and guard.stop == moved_stop
    assert guard.last_price == moved and guard.last_trade_ts == print_stamp
    assert guard.last_price_mono == taken_mono and guard.last_price_source == "STREAM"
    assert sim.mutating_call_count == 0 and guard.protection_fault_code is None
    # A quote stamped after the print is newer by its own timestamp, whenever it was sent.
    newer = print_stamp + timedelta(milliseconds=50)
    assert quote(newer, sent_mono=taken_mono - 0.5, answered_mono=received_mono) is True
    assert guard.last_trade_ts == newer and guard.triggered is True


@pytest.mark.parametrize("sent_after_secs", [0.0, 0.5, None])
def test_older_stamped_quote_sent_after_the_last_price_is_still_taken_by_a_starved_guard(
    tmp_path: Path, sent_after_secs: float | None
) -> None:
    """Control: the request went out no earlier than the guard's last price was taken."""
    guard, _sim = _adopted_guard(tmp_path)
    now = datetime.now(UTC)
    print_stamp = now - timedelta(milliseconds=100)
    assert execution.drive_guard_price(
        guard, Decimal("100.00"), "PRE_MARKET", trade_ts=print_stamp, now_utc=now
    )
    guard.last_price_mono -= 3.0
    taken_mono = guard.last_price_mono
    assert execution.drive_guard_price(
        guard,
        Decimal("100.10"),
        "PRE_MARKET",
        trade_ts=print_stamp - timedelta(seconds=300),
        source="REST_QUOTE",
        now_utc=now,
        answered_mono=time.monotonic(),
        sent_mono=None if sent_after_secs is None else taken_mono + sent_after_secs,
    )
    assert guard.last_price == Decimal("100.10") and guard.last_price_source == "REST_QUOTE"
    assert guard.last_trade_ts == print_stamp  # an older stamp does not move it back


def test_rest_answer_is_dropped_when_the_session_changed_while_it_was_in_flight(
    tmp_path: Path,
) -> None:
    def session_changes(_ctx: SimpleNamespace, rest: _GapQuotes, _seen: dict) -> None:
        rest.nbbo["NVDA"] = ("101.00", "101.02")  # later polls quote a new price
        # The supervisor reads the session from the engine's classifier (the harness has it
        # patched for this run, and restores the real one afterwards).
        engine_module: Any = execution.engine
        engine_module.classify_us_equity_session_et = tiers._session_classifier("AFTER_HOURS")

    advances: list[tuple[str, str]] = []
    real_advance = execution.advance_guard_exit

    def spying_advance(guard: Any, session: str, **kwargs: Any) -> bool:
        advances.append((guard.symbol, session))
        return real_advance(guard, session, **kwargs)

    def session_changes_and_counts(ctx: SimpleNamespace, rest: _GapQuotes, seen: dict) -> None:
        seen["advances_at_gap"] = len(advances)
        session_changes(ctx, rest, seen)

    with mock.patch.object(execution, "advance_guard_exit", spying_advance):
        run, _sim, rest, seen = _gap_run(tmp_path, session_changes_and_counts, advances=advances)
    # The answer was collected for PRE_MARKET. Applied in AFTER_HOURS it drove no guard.
    assert seen["before"][0] == Decimal("100.00") and seen["after"] == seen["before"]
    # What the same tick did after the gap, it did in the session as it then was: an exit in
    # progress is driven with the session read after the lock was taken again, because the
    # order it sends depends on the session.
    same_tick = advances[seen["advances_at_gap"] : seen["advances_after"]]
    assert same_tick and {session for _symbol, session in same_tick} == {"AFTER_HOURS"}
    assert {session for _symbol, session in advances[: seen["advances_at_gap"]]} == {"PRE_MARKET"}
    # The next poll belongs to the new session and is applied as usual.
    assert run.ctx.guards["NVDA"].last_price == Decimal("101.00")
    assert len(rest.requests) >= 4 and run.status["supervision_faults"]["rest_poll"] == 0


def test_rest_answer_skips_a_guard_that_closed_while_it_was_in_flight(tmp_path: Path) -> None:
    def guard_closes(ctx: SimpleNamespace, rest: _GapQuotes, _seen: dict) -> None:
        rest.nbbo["NVDA"] = ("101.00", "101.02")
        ctx.guards["NVDA"].lifecycle_closed = True

    run, sim, _rest, seen = _gap_run(tmp_path, guard_closes)
    guard = run.ctx.guards["NVDA"]
    # Broker truth said flat while REST was asked: the answer does not touch that lifecycle,
    # then or later.
    assert seen["after"] == seen["before"] and guard.last_price == Decimal("100.00")
    assert guard.triggered is False and _exit_orders(sim) == []
    # The other guard of the same poll was driven from its latest trade.
    assert run.ctx.guards["AMD"].last_price == Decimal("50.0")
    assert run.ctx.guards["AMD"].last_price_source == "REST"
    assert run.status["supervision_faults"]["rest_poll"] == 0


def test_rest_answer_drives_the_guard_that_replaced_the_one_it_was_collected_for(
    tmp_path: Path,
) -> None:
    def guard_is_replaced(ctx: SimpleNamespace, rest: _GapQuotes, seen: dict) -> None:
        rest.nbbo["NVDA"] = ("101.00", "101.02")
        seen["old"] = ctx.guards["NVDA"]
        ctx.guards["NVDA"] = seen["new"] = copy.copy(seen["old"])

    run, _sim, _rest, seen = _gap_run(tmp_path, guard_is_replaced)
    # The guard is looked up again under the lock: the one in the book now is driven, and the
    # object the poll was collected for is left as it was.
    assert seen["old"] is not seen["new"] and run.ctx.guards["NVDA"] is seen["new"]
    assert seen["old"].last_price == Decimal("100.00")
    assert seen["new"].last_price == Decimal("101.00")
    assert seen["new"].last_price_source == "REST_QUOTE"
    assert run.status["supervision_faults"]["rest_poll"] == 0


def test_rest_answer_that_waited_is_applied_as_old_as_it_is(tmp_path: Path) -> None:
    waited_secs = 0.3

    def second_request_is_slow(_ctx: SimpleNamespace, _rest: _GapQuotes, _seen: dict) -> None:
        time.sleep(waited_secs)

    run, _sim, _rest, seen = _gap_run(tmp_path, second_request_is_slow)
    # NVDA's quote was in hand for 0.3 s before it was applied: the guard holds a price that
    # old, not a fresh one. AMD's latest trade came back last and is applied at once.
    assert seen["after_source"] == "REST_QUOTE"
    assert waited_secs <= seen["after_lag"] < waited_secs + 1.0
    assert run.status["supervision_faults"]["rest_poll"] == 0


# ---------------------------------------------------------------------------------------------
# Part B through the loop: arrival lag, and statuses the feed does not decide
# ---------------------------------------------------------------------------------------------


def test_feed_lag_is_read_when_the_print_arrives_not_after_it_waited_for_the_supervisor(
    tmp_path: Path,
) -> None:
    """LIVE: a print 4.0 s old that then waits 1.5 s for a worker thread is on time for the feed.

    The feed's lag is how late the print reached the supervisor. What the supervisor does with
    the print is decided later, against the clock as it is then: the guard records it as the
    5.5 s it was when handled, and an entry on it would be refused as older than 5 s.
    """
    age_secs, wait_secs = 4.0, 1.5
    assert age_secs < execution.ENTRY_PRINT_MAX_AGE_SECS < age_secs + wait_secs
    real_to_thread = asyncio.to_thread

    async def slow_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(wait_secs)  # the wait for a worker thread and the supervisor lock
        return await real_to_thread(func, *args, **kwargs)

    def print_that_waits(ctx: SimpleNamespace) -> None:
        with mock.patch.object(asyncio, "to_thread", slow_to_thread):
            ctx.sip.deliver("NVDA", "100.00", _ago(age_secs))

    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        cadence=3600.0,
        ticks=5,
        constants={"GUARD_REST_POLL_SECS": 3600.0},  # no REST answer in this run
        script={2: print_that_waits},
    )
    statuses = _statuses(run)
    assert run.status["paper_only"] is False and run.status["feed_lag_limit_secs"] == 5.0
    assert "SUPERVISING" in statuses and "FEED_LAGGING" not in statuses
    assert age_secs <= run.status["feed_lag_secs"]["sip"] < execution.ENTRY_PRINT_MAX_AGE_SECS
    # The guard took the print when it was handled, 1.5 s later, and holds it at that age.
    guard = run.ctx.guards["NVDA"]
    assert guard.last_price_source == "STREAM"
    assert age_secs + wait_secs <= guard.last_price_lag_secs < age_secs + wait_secs + 1.0
    assert not execution.is_entry_print_fresh(
        _ago(age_secs + wait_secs), now_utc=datetime.now(UTC), is_live=True
    )


def test_candidate_print_that_waited_for_the_supervisor_is_stale_for_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LIVE: the entry gate reads the clock when it decides, not when the print arrived.

    A candidate's print is 4.0 s old when it reaches the supervisor and then waits 1.5 s for a
    worker thread and the supervisor lock. The feed was on time (4 s late is inside the 5 s
    window), but the entry would be made on a print 5.5 s old: it is counted as
    ``STALE_ENTRY_PRINT`` and nothing is submitted.
    """
    real_to_thread = asyncio.to_thread

    def run_with_print(case: str, age_secs: float, wait_secs: float) -> SimpleNamespace:
        async def slow_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            await asyncio.sleep(wait_secs)  # the wait for a worker thread and the lock
            return await real_to_thread(func, *args, **kwargs)

        def run(stream: Any) -> None:
            drive = stream.drive
            assert drive.candidates_built.wait(15), "the supervisor never completed a refresh"
            if stream.feed is drive.feed:
                try:
                    for symbol in drive.prints:
                        trade = SimpleNamespace(
                            symbol=symbol, price=100.0, timestamp=_ago(age_secs)
                        )
                        with mock.patch.object(asyncio, "to_thread", slow_to_thread):
                            asyncio.run(stream.callback(trade))
                finally:
                    drive.prints_delivered.set()
            assert drive.prints_delivered.wait(15), "the active feed never delivered its prints"

        monkeypatch.setattr(tiers._ScriptedTradeStream, "run", run)
        return tiers._drive_live_supervisor(
            tmp_path / case, opt_in=True, grant_at_candidate_build=True
        )

    age_secs, wait_secs = 4.0, 1.5
    assert age_secs < execution.ENTRY_PRINT_MAX_AGE_SECS < age_secs + wait_secs
    # Control: a print that does not wait reaches the admission path.
    prompt = run_with_print("prompt", 3.0, 0.0)
    assert prompt.status["paper_only"] is False and prompt.hold_site == "before submit"
    assert prompt.status["tick_admission_skips"].get("STALE_ENTRY_PRINT", 0) == 0

    waited = run_with_print("waited", age_secs, wait_secs)
    assert waited.status["paper_only"] is False
    assert waited.status["tick_admission_skips"] == {"STALE_ENTRY_PRINT": 1}
    assert waited.hold_site != "before submit" and waited.sim.calls("get_asset") == []
    assert waited.sim.mutating_call_count == 0
    assert waited.lane.counters["orders_submitted"] == 0
    # The feed's own lag is the 4 s the print was late on arrival, inside the entry window:
    # it is the wait that made the print too old, and only the entry gate saw the wait.
    feed_lag = waited.status["feed_lag_secs"][waited.feed.value]
    assert age_secs <= feed_lag < execution.ENTRY_PRINT_MAX_AGE_SECS


@pytest.mark.parametrize(
    ("base_status", "asked_for"),
    [
        ("STALE_SCAN", "STALE_SCAN"),
        ("TCA_RECALIBRATION_REQUIRED", "TCA_RECALIBRATION_REQUIRED"),
        # A feed state is replayed as one, and report evaluates it against the feed again.
        ("SUPERVISING", "SUPERVISING"),
        ("FEED_LAGGING", "FEED_LAGGING"),
        ("AWAITING_MARKET_DATA", "AWAITING_MARKET_DATA"),
        # These two give way to the feed's state, as they did when the print itself reported.
        ("ORDER_ACKNOWLEDGED", "SUPERVISING"),
        ("CLOSED", "SUPERVISING"),
    ],
)
def test_status_asked_for_after_guard_prints(base_status: str, asked_for: str) -> None:
    assert execution.guard_print_flush_status(base_status) == asked_for
    # Whatever is asked for, report turns a feed state into the feed's own answer.
    assert (asked_for in execution.FEED_STATUSES) is (
        base_status not in {"STALE_SCAN", "TCA_RECALIBRATION_REQUIRED"}
    )


@pytest.mark.parametrize("held", ["STALE_SCAN", "TCA_RECALIBRATION_REQUIRED"])
def test_guard_prints_do_not_overwrite_a_status_the_feed_does_not_decide(
    tmp_path: Path, held: str
) -> None:
    """A guard taking on-time prints used to flip STALE_SCAN to SUPERVISING once a tick."""
    scan_doc, _symbol, _side = tiers._scan_with_one_mover("PRE_MARKET", "LONG")
    if held == "STALE_SCAN":
        scan_doc["generated_at_utc"] = _ago(300).isoformat()
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("AMD", 10, "50.00")

    def on_time_prints(ctx: SimpleNamespace) -> None:
        for _ in range(3):
            ctx.sip.deliver("AMD", "50.00", datetime.now(UTC))

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        cadence=3600.0,
        ticks=7,
        scan_doc=scan_doc,
        script=dict.fromkeys(range(2, 7), on_time_prints),
    )
    statuses = _statuses(run)
    assert held in statuses and statuses[-1] == "STOPPED"
    first = statuses.index(held)
    # From the pass that set it on, no guard print replaced it with the feed's state.
    assert set(statuses[first:-1]) == {held}, statuses
    # The prints did reach the guard, and the feed itself is on time.
    assert run.ctx.guards["AMD"].last_price_source == "STREAM"
    assert run.status["feed_lag_secs"]["sip"] < 2.0
    assert run.status["supervision_faults"]["process"] == 0


# ---------------------------------------------------------------------------------------------
# Part C: an exit in progress keeps moving when no price reaches the guard
# ---------------------------------------------------------------------------------------------


def _through_the_stop(sim: Any, *, long: bool) -> Decimal:
    """A price half a dollar through the stop that rests for NVDA."""
    (resting,) = tiers._resting_stops(sim, "NVDA")
    stop = Decimal(str(resting.stop_price))
    return stop - Decimal("0.50") if long else stop + Decimal("0.50")


def _exit_orders(sim: Any) -> list[dict[str, Any]]:
    """The exit orders the harness has sent (not the protective stops it attached)."""
    return [
        call.payload
        for call in sim.calls("submit_order")
        if str(call.payload.get("client_order_id") or "").startswith(execution._HARNESS_EXIT_PREFIX)
    ]


def test_advance_guard_exit_drives_the_ladder_at_the_held_price_without_confirming_it(
    tmp_path: Path,
) -> None:
    guard, sim = _adopted_guard(tmp_path, covered=True)
    now = datetime.now(UTC)
    # No exit in progress: nothing is driven, with or without a broker mark.
    calls_before = sim.mutating_call_count
    assert execution.advance_guard_exit(guard, "PRE_MARKET") is False
    assert execution.advance_guard_exit(guard, "PRE_MARKET", price=Decimal("90.00")) is False
    assert guard.last_price is None and guard.triggered is False
    assert sim.mutating_call_count == calls_before

    breach = _through_the_stop(sim, long=True)
    sim.set_price("NVDA", str(breach))
    assert execution.drive_guard_price(
        guard, breach, "PRE_MARKET", trade_ts=now, source="REST_QUOTE", now_utc=now
    )
    # Triggered, and the ladder's first step has cancelled the stop: nothing rests, nothing sold.
    assert guard.triggered is True and guard.trigger_cause == "STOP_BREACH"
    assert tiers._stop_cover_qty(sim, "NVDA") == 0 and tiers._position_qty(sim, "NVDA") == 10
    assert _exit_orders(sim) == []
    guard.last_price_mono -= 5.0  # the held price is five seconds old by now
    held = (guard.last_price, guard.last_price_mono, guard.last_price_lag_secs)
    stamp, source = guard.last_trade_ts, guard.last_price_source

    # The one-second pause between two runs of the ladder is the guard's own.
    assert execution.advance_guard_exit(guard, "PRE_MARKET") is True
    assert _exit_orders(sim) == []
    guard.last_exit_check = 0.0  # the pause has passed
    assert execution.advance_guard_exit(guard, "PRE_MARKET") is True
    (exit_order,) = _exit_orders(sim)
    assert exit_order["side"] == "sell" and Decimal(str(exit_order["qty"])) == 10
    assert exit_order["type"] == "limit" and exit_order["extended_hours"] is True
    assert Decimal(str(exit_order["limit_price"])) < breach
    # Driven at the held price, which the call did not confirm: its age kept running.
    assert (guard.last_price, guard.last_price_mono, guard.last_price_lag_secs) == held
    assert guard.last_trade_ts == stamp and guard.last_price_source == source
    assert guard.price_age_secs() > 5.0
    assert guard.heartbeat_age_secs() < 1.0 and guard.protection_fault_code is None


@pytest.mark.parametrize("qty", [10, -10])
def test_exit_in_progress_reaches_its_exit_order_with_rest_down_and_prints_refused(
    tmp_path: Path, qty: int
) -> None:
    """A triggered guard is never left with neither a stop nor an exit order.

    REST moves the price through the stop: the guard triggers and the ladder's first step
    cancels the resting stop. Then REST fails and the stream delivers only prints older than
    the price the guard holds, which it refuses. No price reaches the guard again. The
    supervisor's tick drives the ladder at the held price, and the exit order goes out on the
    next tick.
    """
    long = qty > 0
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", qty, "100.00")
    quotes = _ScriptedQuotes()
    quotes.nbbo["NVDA"] = ("100.00", "100.02")
    seen: dict[str, Any] = {"orders_by_tick": []}

    def price_goes_through_the_stop(_ctx: SimpleNamespace) -> None:
        breach = seen["breach"] = _through_the_stop(sim, long=long)
        sim.set_price("NVDA", str(breach))
        # The protective mark is the bid for a long and the ask for a short.
        quotes.nbbo["NVDA"] = (
            (str(breach), str(breach + Decimal("0.02")))
            if long
            else (str(breach - Decimal("0.02")), str(breach))
        )

    def rest_down_and_late_prints(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        if "triggered" not in seen:
            seen["triggered"], seen["cause"] = guard.triggered, guard.trigger_cause
            seen["held"] = (guard.last_price, guard.last_trade_ts, guard.last_price_mono)
            seen["cover_after_trigger"] = tiers._stop_cover_qty(sim, "NVDA")
            seen["position_after_trigger"] = tiers._position_qty(sim, "NVDA")
            quotes.broken = True
        seen["orders_by_tick"].append(len(_exit_orders(sim)))
        guard.last_exit_check = 0.0  # the one-second pause of the ladder has passed
        ctx.sip.deliver("NVDA", "100.00", _ago(147))  # older than the REST price: refused

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=quotes,
        cadence=3600.0,
        ticks=6,
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0},
        script={
            2: price_goes_through_the_stop,
            3: rest_down_and_late_prints,
            4: rest_down_and_late_prints,
            5: rest_down_and_late_prints,
        },
    )
    guard = run.ctx.guards["NVDA"]
    # The trigger came from REST, and its first step left nothing resting and nothing sent.
    assert seen["triggered"] is True and seen["cause"] == "STOP_BREACH"
    assert seen["cover_after_trigger"] == 0 and seen["position_after_trigger"] == qty
    # One tick later, with REST down and the print refused, the exit order was out.
    assert seen["orders_by_tick"] == [0, 1, 1], seen["orders_by_tick"]
    (exit_order,) = _exit_orders(sim)
    assert exit_order["type"] == "limit" and exit_order["extended_hours"] is True
    assert exit_order["side"] == ("sell" if long else "buy")
    assert Decimal(str(exit_order["qty"])) == 10
    limit = Decimal(str(exit_order["limit_price"]))
    assert (limit < seen["breach"]) if long else (limit > seen["breach"])
    assert sim.inspect_position("NVDA") is None and guard.lifecycle_closed is True
    # No price reached the guard after the trigger: the held one stood, unconfirmed.
    assert (guard.last_price, guard.last_trade_ts, guard.last_price_mono) == seen["held"]
    assert guard.last_price_source == "REST_QUOTE"
    assert run.status["supervision_faults"]["rest_poll"] >= 2
    assert run.status["supervision_faults"]["process"] == 0


@pytest.mark.parametrize("qty", [10, -10])
def test_exit_in_progress_with_no_price_starts_from_the_broker_mark(
    tmp_path: Path, qty: int
) -> None:
    """Restored in the middle of an exit: triggered, no price, REST down, the stream late.

    The guard holds no price to be driven at, and the first-print rule keeps the two-minute-old
    prints out. The stop-coverage pass reads the position anyway, and the broker's mark of it
    starts the exit.
    """
    long = qty > 0
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", qty, "100.00")
    down = _ScriptedQuotes()
    down.broken = True
    seen: dict[str, Any] = {}

    def exit_already_triggered(ctx: SimpleNamespace) -> None:
        guard = seen["guard"] = ctx.guards["NVDA"]
        guard.triggered, guard.trigger_cause = True, "STOP_BREACH"
        seen["before"] = (guard.last_price, guard.last_trade_ts)

    def late_prints(ctx: SimpleNamespace) -> None:
        seen["guard"].last_exit_check = 0.0  # the one-second pause of the ladder has passed
        ctx.sip.deliver("NVDA", "100.00", _ago(147))

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=down,
        cadence=0.0,  # the stop-coverage pass runs on every tick of this millisecond run
        ticks=6,
        constants={"GUARD_REST_POLL_SECS": 0.0},
        script={1: exit_already_triggered} | dict.fromkeys(range(2, 6), late_prints),
    )
    guard = seen["guard"]
    assert seen["before"] == (None, None)
    # Flat: the exit filled, and the next coverage pass retired the guard.
    assert sim.inspect_position("NVDA") is None and "NVDA" not in run.ctx.guards
    (exit_order,) = _exit_orders(sim)
    assert exit_order["side"] == ("sell" if long else "buy")
    assert Decimal(str(exit_order["qty"])) == 10 and exit_order["type"] == "limit"
    # Priced by the broker's mark alone: no stream print and no REST answer was taken.
    assert guard.last_price == Decimal("100.00") and guard.last_price_source == "BROKER_MARK"
    assert guard.last_trade_ts is None
    assert run.status["supervision_faults"]["rest_poll"] >= 1  # REST was down throughout
    assert run.status["supervision_faults"]["process"] == 0


def test_advance_guard_exit_drives_a_flatten_at_the_held_price(tmp_path: Path) -> None:
    """``reverse_flatten``: an exit the supervisor asked for, with no stop breach behind it."""
    guard, sim = _adopted_guard(tmp_path, covered=True)
    now = datetime.now(UTC)
    assert execution.drive_guard_price(
        guard, Decimal("100.00"), "PRE_MARKET", trade_ts=now, source="REST_QUOTE", now_utc=now
    )
    assert guard.triggered is False and tiers._stop_cover_qty(sim, "NVDA") == 10
    assert Decimal("100.00") > guard.stop  # the held price is not through the stop
    guard.reverse_flatten = True
    guard.last_price_mono -= 5.0  # the held price is five seconds old by now
    held = (guard.last_price, guard.last_price_mono, guard.last_price_lag_secs)
    stamp = guard.last_trade_ts

    guard.last_exit_check = 0.0  # the one-second pause of the ladder has passed
    assert execution.advance_guard_exit(guard, "PRE_MARKET") is True
    # The ladder's first step: the stop is cancelled, and nothing is sold yet.
    assert tiers._stop_cover_qty(sim, "NVDA") == 0 and _exit_orders(sim) == []
    assert tiers._position_qty(sim, "NVDA") == 10
    guard.last_exit_check = 0.0
    assert execution.advance_guard_exit(guard, "PRE_MARKET") is True
    (exit_order,) = _exit_orders(sim)
    assert exit_order["side"] == "sell" and Decimal(str(exit_order["qty"])) == 10
    assert exit_order["type"] == "limit" and exit_order["extended_hours"] is True
    # Priced from the price the guard holds: a collared limit just under 100.
    assert Decimal("99.00") < Decimal(str(exit_order["limit_price"])) < Decimal("100.00")
    # The held price was used and not confirmed: its age kept running, and it has no new source.
    assert (guard.last_price, guard.last_price_mono, guard.last_price_lag_secs) == held
    assert guard.last_trade_ts == stamp and guard.last_price_source == "REST_QUOTE"
    assert guard.price_age_secs() > 5.0 and guard.protection_fault_code is None


# The pyramid window and the end-of-day Reg-T trim read the wall clock's minute, whatever the
# session is patched to. An RTH run is pinned to the middle of the session.
_MIDDAY_ET = {"_minute_of_day_et": lambda _now: 11 * 60}


@pytest.mark.parametrize("qty", [10, -10], ids=["long", "short"])
def test_exit_in_progress_in_regular_hours_cancels_the_stop_and_then_sells_at_market(
    tmp_path: Path, qty: int
) -> None:
    """RTH: an exit in progress with REST down and every print refused ends in a market order.

    In regular hours the stop is a native stop order and the exit is a market order. The
    supervisor's tick alone carries the guard from one to the other: the tick after the trigger
    cancels the stop, and the next one sells.
    """
    long = qty > 0
    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", qty, "100.00")
    quotes = _ScriptedQuotes()
    quotes.nbbo["NVDA"] = ("100.00", "100.02")
    seen: dict[str, Any] = {"by_tick": []}

    def note(ctx: SimpleNamespace) -> None:
        guard = seen["guard"]
        seen["by_tick"].append((tiers._stop_cover_qty(sim, "NVDA"), len(_exit_orders(sim))))
        guard.last_exit_check = 0.0  # the one-second pause of the ladder has passed
        ctx.sip.deliver("NVDA", "100.00", _ago(147))  # older than the REST price: refused

    def exit_triggered_and_rest_down(ctx: SimpleNamespace) -> None:
        guard = seen["guard"] = ctx.guards["NVDA"]
        (resting,) = tiers._resting_stops(sim, "NVDA")
        seen["resting_type"] = str(getattr(resting.type, "value", resting.type))
        seen["held"] = (guard.last_price, guard.last_trade_ts, guard.last_price_mono)
        seen["source"] = guard.last_price_source
        guard.triggered, guard.trigger_cause = True, "STOP_BREACH"
        quotes.broken = True
        note(ctx)

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="RTH",
        data_client=quotes,
        cadence=3600.0,
        ticks=7,
        constants={"GUARD_PRICE_REST_FALLBACK_SECS": 0.0, "GUARD_REST_POLL_SECS": 0.0} | _MIDDAY_ET,
        script={3: exit_triggered_and_rest_down, 4: note, 5: note, 6: note},
    )
    guard = seen["guard"]
    # REST had priced the guard, and a native stop order rested for the whole position.
    assert seen["source"] == "REST_QUOTE" and seen["held"][0] is not None
    assert seen["resting_type"] == "stop"
    # Tick by tick: the stop rests, the stop is cancelled, the market order is out.
    assert seen["by_tick"][:3] == [(Decimal("10"), 0), (Decimal("0"), 0), (Decimal("0"), 1)]
    (exit_order,) = _exit_orders(sim)
    assert exit_order["type"] == "market" and "limit_price" not in exit_order
    assert exit_order["side"] == ("sell" if long else "buy")
    assert Decimal(str(exit_order["qty"])) == 10 and not exit_order.get("extended_hours")
    assert sim.inspect_position("NVDA") is None and guard.lifecycle_closed is True
    # No price reached the guard after the trigger: the held one stood, unconfirmed.
    assert (guard.last_price, guard.last_trade_ts, guard.last_price_mono) == seen["held"]
    assert guard.last_price_source == "REST_QUOTE"
    assert run.status["supervision_faults"]["rest_poll"] >= 2
    assert run.status["supervision_faults"]["process"] == 0


@pytest.mark.parametrize("caller", ["tick", "stop_coverage"])
def test_closed_session_sends_nothing_to_the_broker_for_an_exit_in_progress(
    tmp_path: Path, caller: str
) -> None:
    """Both callers of ``advance_guard_exit`` stand still while the session is CLOSED.

    ``tick``: the guard holds a price, has triggered and its stop is already cancelled, which
    the supervisor's tick drives on. ``stop_coverage``: the guard holds no price, which the
    stop-coverage pass starts from the broker's mark. The session closes with the exit in
    progress. While it is closed neither caller reaches the guard and the broker is sent
    nothing. When a session opens again the exit carries on from where it stood.
    """
    by_tick = caller == "tick"
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    quotes = _ScriptedQuotes()
    quotes.nbbo["NVDA"] = ("100.00", "100.02")
    quotes.broken = not by_tick  # the guard of the stop-coverage case never gets a price
    seen: dict[str, Any] = {"closed": []}
    advances: list[tuple[str, Decimal | None]] = []
    real_advance = execution.advance_guard_exit
    engine_module: Any = execution.engine

    def spying_advance(guard: Any, session: str, **kwargs: Any) -> bool:
        advances.append((session, kwargs.get("price")))
        return real_advance(guard, session, **kwargs)

    def price_goes_through_the_stop(_ctx: SimpleNamespace) -> None:
        breach = _through_the_stop(sim, long=True)
        quotes.nbbo["NVDA"] = (str(breach), str(breach + Decimal("0.02")))

    def session_closes(ctx: SimpleNamespace) -> None:
        guard = seen["guard"] = ctx.guards["NVDA"]
        if not by_tick:
            guard.triggered, guard.trigger_cause = True, "STOP_BREACH"
        quotes.broken = True
        seen["at_close"] = (guard.triggered, guard.last_price, tiers._stop_cover_qty(sim, "NVDA"))
        seen["calls_at_close"] = (sim.mutating_call_count, len(advances))
        engine_module.classify_us_equity_session_et = tiers._session_classifier("CLOSED")

    def while_closed(_ctx: SimpleNamespace) -> None:
        seen["guard"].last_exit_check = 0.0  # the one-second pause of the ladder has passed
        seen["closed"].append((sim.mutating_call_count, len(advances), len(_exit_orders(sim))))

    def session_opens(ctx: SimpleNamespace) -> None:
        while_closed(ctx)
        engine_module.classify_us_equity_session_et = tiers._session_classifier("PRE_MARKET")

    def pause_has_passed(_ctx: SimpleNamespace) -> None:
        seen["guard"].last_exit_check = 0.0

    script: dict[int, Any] = {3: session_closes, 4: while_closed, 5: while_closed}
    script |= {6: session_opens, 7: pause_has_passed, 8: pause_has_passed}
    if by_tick:
        script[2] = price_goes_through_the_stop
    with mock.patch.object(execution, "advance_guard_exit", spying_advance):
        run = tiers._run_p3_supervisor(
            tmp_path,
            sim,
            session="PRE_MARKET",
            data_client=quotes,
            # The stop-coverage pass runs on every tick of the case that is about it.
            cadence=3600.0 if by_tick else 0.0,
            ticks=10,
            constants={"GUARD_REST_POLL_SECS": 0.0}
            | ({"GUARD_PRICE_REST_FALLBACK_SECS": 0.0} if by_tick else {}),
            script=script,
        )
    guard = seen["guard"]
    triggered, price_at_close, cover_at_close = seen["at_close"]
    assert triggered is True
    if by_tick:
        # REST moved the price through the stop: triggered, and the stop is already cancelled.
        assert price_at_close is not None and cover_at_close == 0
    else:
        assert price_at_close is None and cover_at_close == 10
    # Three ticks of a closed session: no call reached the guard and the broker was sent
    # nothing, with an exit in progress and (by the tick) not even a stop resting.
    calls_at_close, advances_at_close = seen["calls_at_close"]
    assert seen["closed"] == [(calls_at_close, advances_at_close, 0)] * 3, seen["closed"]
    assert all(session != "CLOSED" for session, _price in advances)
    # The session opened again and the exit went on: the order is out and the position flat.
    resumed = advances[advances_at_close:]
    assert resumed and {session for session, _price in resumed} == {"PRE_MARKET"}
    assert (resumed[0][1] is None) is by_tick  # the tick passes no price; the pass, the mark
    (exit_order,) = _exit_orders(sim)
    assert exit_order["side"] == "sell" and Decimal(str(exit_order["qty"])) == 10
    assert sim.inspect_position("NVDA") is None
    assert guard.last_price_source == ("REST_QUOTE" if by_tick else "BROKER_MARK")
    assert run.status["supervision_faults"]["process"] == 0


# ---------------------------------------------------------------------------------------------
# The house-money add on the trade path: only a print the guard took, inside the entry window
# ---------------------------------------------------------------------------------------------


def _pyramid_lookups(quotes: Any) -> int:
    """Quote requests for one symbol (the add's own lookup); the guard poll asks for a list."""
    return sum(1 for request in quotes.requests if isinstance(request.symbol_or_symbols, str))


def _pyramid_run(
    root: Path, quotes: Any, steps: list[Any], *, qty: int = 10
) -> tuple[SimpleNamespace, list[dict[str, Any]], dict[str, Any]]:
    """LIVE RTH supervisor over NVDA with the add made eligible and its order recorded.

    The add's own eligibility rules and the order it sends are stood in for: the preflight
    says yes and the tranche is recorded in the returned list. What is under test is what
    lets a print reach them. ``steps`` run one before each tick from the third on, each with
    ``(ctx, guard, fire)``; ``fire(price, stamp)`` delivers one print with the add's pacing
    cleared (unless ``paced=True``) and returns what that print did: whether the guard took
    it, how many quote lookups it made and how many adds. The REST poll is off, so every
    request the market-data client sees is a lookup for the add.
    """
    adds: list[dict[str, Any]] = []
    seen: dict[str, Any] = {}

    def eligible(_lane: Any, _guard: Any, **_kwargs: Any) -> tuple[None, dict[str, Any]]:
        return None, {}

    def record_add(_lane: Any, guard: Any, **kwargs: Any) -> None:
        adds.append(kwargs | {"symbol": guard.symbol})

    def prepare(ctx: SimpleNamespace) -> None:
        guard = seen["guard"] = ctx.guards["NVDA"]
        guard.lock_tier = 1  # house money: the stop is at breakeven or better
        if guard.lane.margin_snapshot is None:
            guard.lane.margin_snapshot = SimpleNamespace()

    def step(index: int) -> Any:
        def run_step(ctx: SimpleNamespace) -> None:
            guard = seen["guard"]

            def fire(price: str, stamp: datetime, *, paced: bool = False) -> tuple[bool, int, int]:
                if not paced:
                    guard.last_pyramid_mono = guard.last_stop_replace_mono = 0.0
                before = (_pyramid_lookups(quotes), len(adds))
                ctx.sip.deliver("NVDA", price, stamp)
                return (
                    guard.last_trade_ts == stamp,
                    _pyramid_lookups(quotes) - before[0],
                    len(adds) - before[1],
                )

            steps[index](ctx, guard, fire)

        return run_step

    sim = tiers._live_sim(session="RTH")
    sim.set_price("NVDA", "100.00")
    sim.open_position("NVDA", qty, "100.00")
    with (
        mock.patch.object(execution, "_pyramid_in_memory_preflight_reason", eligible),
        mock.patch.object(execution, "execute_house_money_pyramid_tranche", record_add),
    ):
        run = tiers._run_p3_supervisor(
            root,
            sim,
            session="RTH",
            data_client=quotes,
            cadence=3600.0,
            ticks=len(steps) + 4,
            scan_doc=tiers._scan_with_movers("NVDA"),
            constants={"GUARD_REST_POLL_SECS": 3600.0} | _MIDDAY_ET,
            script={2: prepare} | {index + 3: step(index) for index in range(len(steps))},
        )
    assert run.status["paper_only"] is False and run.status["supervision_faults"]["process"] == 0
    assert len(quotes.requests) == _pyramid_lookups(quotes)  # the guard poll asked for nothing
    return run, adds, seen


@pytest.mark.parametrize("qty", [10, -10], ids=["long", "short"])
def test_house_money_add_is_driven_only_by_a_print_the_guard_took_inside_the_entry_window(
    tmp_path: Path, qty: int
) -> None:
    """A print the guard refuses drives nothing, and neither does one too old to enter on."""
    long = qty > 0
    assert execution.ENTRY_PRINT_MAX_AGE_SECS == 5.0
    assert execution.STOP_REPLACE_MIN_INTERVAL_SECS == 1.0
    quotes = _ScriptedQuotes()
    nbbo = quotes.nbbo["NVDA"] = ("100.00", "100.02") if long else ("99.98", "100.00")
    price = "100.01" if long else "99.99"
    did: dict[str, tuple[bool, int, int]] = {}

    def too_old_to_enter_on(_ctx: Any, _guard: Any, fire: Any) -> None:
        # In order, so the guard takes them: 9 s and 7 s old, outside the LIVE entry window.
        did["nine_seconds_old"] = fire(price, _ago(9.0))
        did["seven_seconds_old"] = fire(price, _ago(7.0))

    def on_time(_ctx: Any, _guard: Any, fire: Any) -> None:
        did["on_time"] = fire(price, datetime.now(UTC))

    def refused_by_the_guard(_ctx: Any, _guard: Any, fire: Any) -> None:
        # Three seconds old: inside the entry window by the clock, but older than the print
        # the guard has already taken.
        did["out_of_order"] = fire(price, _ago(3.0))

    def no_usable_quote(_ctx: Any, guard: Any, fire: Any) -> None:
        quotes.broken = True
        did["quote_down"] = fire(price, datetime.now(UTC))
        did["paced_after_quote_down"] = (guard.last_pyramid_mono > 0.0, 0, 0)
        # More prints inside the pause: the lookup is not made again for each of them.
        for index in range(3):
            did[f"paced_{index}"] = fire(price, datetime.now(UTC), paced=True)

    steps = [too_old_to_enter_on, on_time, refused_by_the_guard, no_usable_quote]
    _run, adds, seen = _pyramid_run(tmp_path, quotes, steps, qty=qty)
    assert seen["guard"].side == ("LONG" if long else "SHORT")
    # (the guard took it, quote lookups, adds)
    assert did["nine_seconds_old"] == (True, 0, 0)
    assert did["seven_seconds_old"] == (True, 0, 0)
    assert did["on_time"] == (True, 1, 1)
    assert did["out_of_order"] == (False, 0, 0)
    assert did["quote_down"] == (True, 1, 0)
    assert did["paced_after_quote_down"][0] is True
    assert [did[f"paced_{index}"] for index in range(3)] == [(True, 0, 0)] * 3
    # The one add: priced at the side of the NBBO it would pay, with the NBBO's own spread.
    (add,) = adds
    bid, ask = Decimal(nbbo[0]), Decimal(nbbo[1])
    assert add["symbol"] == "NVDA" and add["session"] == "RTH"
    assert add["quote_price"] == (ask if long else bid)
    assert add["spread_bps"] == (ask - bid) * Decimal("20000") / (bid + ask)


@pytest.mark.parametrize(
    "unusable",
    ["raises", "no_quote", "crossed", "no_bid", "not_a_number", "unbounded_ask"],
)
def test_house_money_add_is_skipped_when_there_is_no_usable_quote(
    tmp_path: Path, unusable: str
) -> None:
    """The add is priced from the NBBO alone; the trade price is never a stand-in for it."""
    quotes = _ScriptedQuotes()
    good = ("100.00", "100.02")
    if unusable == "raises":
        quotes.nbbo["NVDA"], quotes.broken = good, True
    elif unusable != "no_quote":
        quotes.nbbo["NVDA"] = {
            "crossed": ("100.02", "100.00"),
            "no_bid": ("0", "100.02"),
            "not_a_number": ("nan", "100.02"),
            "unbounded_ask": ("100.00", "inf"),
        }[unusable]
    did: dict[str, tuple[bool, int, int]] = {}

    def without_a_quote(_ctx: Any, guard: Any, fire: Any) -> None:
        did["without"] = fire("100.01", datetime.now(UTC))
        did["paced"] = (guard.last_pyramid_mono > 0.0, 0, 0)

    def with_a_quote(_ctx: Any, _guard: Any, fire: Any) -> None:
        quotes.nbbo["NVDA"], quotes.broken = good, False
        did["with"] = fire("100.01", datetime.now(UTC))

    _run, adds, _seen = _pyramid_run(tmp_path, quotes, [without_a_quote, with_a_quote])
    # The print was taken and the quote was asked for, once; there was no add, and the next
    # lookup waits as long as a blocked add does.
    assert did["without"] == (True, 1, 0) and did["paced"][0] is True
    # Control: the same print with a usable quote does add, at the ask.
    assert did["with"] == (True, 1, 1)
    (add,) = adds
    assert add["quote_price"] == Decimal("100.02")


def test_ratcheting_guard_prints_publish_nothing_on_the_trade_path(tmp_path: Path) -> None:
    """N prints that each move the stop: no state file, snapshot or Valkey message per print."""
    records: list[dict[str, Any]] = []
    seen: dict[str, Any] = {"stops": []}
    real_write = tiers._P3Drive.write_json
    real_snapshot = terminal_feed_store.publish_terminal_feed_snapshot
    real_valkey = execution.build_valkey_execution_payload

    def spying_write(self: Any, path: Path, payload: dict[str, Any]) -> None:
        if path.name == _STATUS:
            records.append({"kind": "status", "callers": _caller_names()})
        real_write(self, path, payload)

    def spying_snapshot(*args: Any, **kwargs: Any) -> Any:
        records.append({"kind": "snapshot", "callers": _caller_names()})
        return real_snapshot(*args, **kwargs)

    def spying_valkey(*args: Any, **kwargs: Any) -> Any:
        records.append({"kind": "valkey", "callers": _caller_names()})
        return real_valkey(*args, **kwargs)

    def ratcheting_prints(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        before = len(records)
        seen["stops"].append(guard.stop)
        for step in range(1, 13):
            guard.last_stop_replace_mono = 0.0  # lift the stop-replace cadence for this print
            ctx.sip.deliver("NVDA", str(Decimal("102") + step), datetime.now(UTC))
            seen["stops"].append(guard.stop)
        seen["published_during_burst"] = len(records) - before

    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")
    with (
        mock.patch.object(tiers._P3Drive, "write_json", spying_write),
        mock.patch.object(terminal_feed_store, "publish_terminal_feed_snapshot", spying_snapshot),
        mock.patch.object(execution, "build_valkey_execution_payload", spying_valkey),
    ):
        run = tiers._run_p3_supervisor(
            tmp_path,
            sim,
            session="PRE_MARKET",
            data_client=tiers._LatestTrades(),
            cadence=3600.0,
            ticks=6,
            script={3: ratcheting_prints},
        )
    stops = seen["stops"]
    # Twelve prints, twelve different stops: every message changed the published state.
    assert len(stops) == 13 and stops == sorted(set(stops))
    # Nothing was published while they were handled, and nothing ever from the trade path.
    assert seen["published_during_burst"] == 0
    trade_path = {"handle", "process"}
    assert [r["kind"] for r in records if r["callers"] & trade_path] == []
    assert {r["kind"] for r in records} == {"status", "snapshot", "valkey"}
    # The loop's next tick published the result: the last stop, the feed's state.
    docs = _status_docs(run)
    assert docs[-2]["status"] == "SUPERVISING"
    assert Decimal(str(docs[-2]["active_positions"][0]["active_stop"])) == stops[-1]
    assert run.ctx.guards["NVDA"].stop == stops[-1]
    assert run.status["supervision_faults"]["process"] == 0
    assert run.status["supervision_faults"]["report"] == 0


def test_guard_price_poll_asks_rest_without_the_supervisor_lock(tmp_path: Path) -> None:
    """A slow REST answer keeps no trade print waiting: the handler runs while REST is asked."""
    box: dict[str, Any] = {"handled_during_rest": []}

    class _SlowTrades(tiers._LatestTrades):
        def get_stock_latest_trade(self, request: Any) -> dict[str, Any]:
            ctx = box.get("ctx")
            if ctx is not None and not box["handled_during_rest"]:
                handled = threading.Event()

                def on_time_print() -> None:
                    box["stamp"] = datetime.now(UTC)
                    ctx.sip.deliver("NVDA", "100.20", box["stamp"])
                    handled.set()

                worker = threading.Thread(target=on_time_print)
                worker.start()
                # The trade handler needs the supervisor lock. If this request were made
                # under it, the print could not be handled until the request returned.
                box["handled_during_rest"].append(handled.wait(3.0))
                worker.join(10.0)
            return super().get_stock_latest_trade(request)

    rest = _SlowTrades()
    rest_stamp = datetime.now(UTC)
    rest.latest["NVDA"] = SimpleNamespace(price=100.0, timestamp=rest_stamp)
    sim = tiers._live_sim(session="PRE_MARKET")
    sim.open_position("NVDA", 10, "100.00")

    def late_print(ctx: SimpleNamespace) -> None:
        box["ctx"] = ctx
        ctx.sip.deliver("NVDA", "100.00", _ago(10))  # the stream runs late: REST is asked

    run = tiers._run_p3_supervisor(
        tmp_path,
        sim,
        session="PRE_MARKET",
        data_client=rest,
        cadence=3600.0,
        ticks=6,
        constants={"GUARD_REST_POLL_SECS": 0.0},
        script={3: late_print},
    )
    assert box["handled_during_rest"] == [True]
    guard = run.ctx.guards["NVDA"]
    # The print handled while REST was in flight is newer than the answer that came back, so
    # the guard, looked up again under the lock, keeps it and refuses the older answer.
    assert rest_stamp < box["stamp"]
    assert guard.last_trade_ts == box["stamp"] and guard.last_price_source == "STREAM"
    assert guard.last_price == Decimal("100.2")
    assert run.status["supervision_faults"]["rest_poll"] == 0
    assert run.status["supervision_faults"]["process"] == 0


# ---------------------------------------------------------------------------------------------
# The paper gate fails closed on every status that is not SUPERVISING
# ---------------------------------------------------------------------------------------------

_NOT_SUPERVISING = (
    "FEED_LAGGING",
    "AWAITING_MARKET_DATA",
    "DATA_STALE",
    "ENTRY_HELD",
    "STREAM_SYNC_DEGRADED",
    "STALE_SCAN",
    "TCA_RECALIBRATION_REQUIRED",
    "CLOSED",
    "STOPPED",
)


def _paper_gate(root: Path, status_doc: dict[str, Any]) -> dict[str, Any]:
    """The performance manifest the paper gate reads, built over ``status_doc``."""
    (root / _STATUS).write_text(json.dumps(status_doc), encoding="utf-8")
    aggregator = performance.PaperPerformanceAggregator(root)
    return aggregator.aggregate(accounts=tuple(paper_farm.ALPACA_LANE_PROFILES))


def test_every_status_but_supervising_keeps_the_paper_gate_blockers(tmp_path: Path) -> None:
    farm_fixture._seed_healthy_paper_farm(tmp_path)
    seeded = json.loads((tmp_path / _STATUS).read_text("utf-8"))
    assert seeded["status"] == "SUPERVISING"
    healthy = _paper_gate(tmp_path, seeded)
    assert healthy["paper_live_deployed"] is True
    assert healthy["paper_live_deployed_blockers"] == []
    # Every feed state the supervisor can publish, other than SUPERVISING, is in the list.
    assert execution.FEED_STATUSES - {"SUPERVISING"} <= set(_NOT_SUPERVISING)
    for status in _NOT_SUPERVISING:
        manifest = _paper_gate(tmp_path, seeded | {"status": status})
        blockers = manifest["paper_live_deployed_blockers"]
        assert manifest["paper_live_deployed"] is False, status
        assert f"SUPERVISOR:{status}" in blockers, (status, blockers)
        # No lane counts as verified under a supervisor that is not supervising.
        for account in paper_farm.ALPACA_LANE_PROFILES:
            assert any(b.startswith(f"{account}:worker_fills=") for b in blockers), status
    # And the gate clears again on SUPERVISING: the status alone held it.
    assert _paper_gate(tmp_path, seeded)["paper_live_deployed"] is True


def test_lagging_supervisor_status_document_blocks_the_paper_gate(tmp_path: Path) -> None:
    """The document a lagging supervisor really writes, read by the gate."""
    run, _sims, _symbol = _paper_run(
        tmp_path / "run",
        ticks=6,
        script=dict.fromkeys((2, 3, 4, 5), _spy_prints(20.0)),
        constants={"STATUS_HEARTBEAT_SECS": 0.0},
    )
    lagging = [doc for doc in _status_docs(run) if doc["status"] == "FEED_LAGGING"]
    assert lagging and lagging[-1]["entry_fault"] is False
    gate_dir = tmp_path / "gate"
    gate_dir.mkdir()
    farm_fixture._seed_healthy_paper_farm(gate_dir)
    manifest = _paper_gate(gate_dir, lagging[-1])
    blockers = manifest["paper_live_deployed_blockers"]
    assert manifest["paper_live_deployed"] is False
    assert "SUPERVISOR:FEED_LAGGING" in blockers
    for account in paper_farm.ALPACA_LANE_PROFILES:
        assert any(b.startswith(f"{account}:worker_fills=") for b in blockers), blockers
    # The same document saying SUPERVISING raises no supervisor blocker: the status decided.
    control = _paper_gate(gate_dir, lagging[-1] | {"status": "SUPERVISING"})
    assert not [b for b in control["paper_live_deployed_blockers"] if b.startswith("SUPERVISOR:")]


# ---------------------------------------------------------------------------------------------
# Hard limits
# ---------------------------------------------------------------------------------------------


def test_risk_module_is_untouched() -> None:
    risk_path = Path(execution.risk.__file__)
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
