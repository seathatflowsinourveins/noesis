"""Item 831: a quiet extended-hours book no longer holds PAPER entries.

Outside regular hours the exchange timestamp of a REST quote is the time the NBBO last changed.
On a quiet book it passes the 30 s cap of ``_synthetic_coverage_gap`` although REST confirms the
same NBBO every second or two, the position read ``DATA_STALE`` and every PAPER entry was held.

Three parts:

* The decision table on ``_synthetic_coverage_gap`` itself, one row per condition of the rule,
  with the boundaries of both ceilings. It includes the four mandatory tests of the finding.
* The same rule through the supervisor's own loop on the broker simulator: the feed state is
  classified at the audit and is never an earlier or published status, a live supervisor is
  unchanged, and the counts are published.
* A guarded quiet book under feed-wide silence, with REST up and with REST down.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest import mock
from zoneinfo import ZoneInfo

import pytest
from tests import test_item736_feed_backlog_honest_liveness as item736
from tests import test_live_tiers as tiers

from tier0_sota import engine
from tier0_sota.live import execution
from tier0_sota.live import paper_farm as pf

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
_NY = ZoneInfo("America/New_York")
_PA1 = tiers._PA1

# One instant in each session, on Thursday 10 December 2026 (a full trading day).
_AT = {
    "PRE_MARKET": datetime(2026, 12, 10, 5, 0, tzinfo=_NY).astimezone(UTC),
    "RTH": datetime(2026, 12, 10, 11, 0, tzinfo=_NY).astimezone(UTC),
    "AFTER_HOURS": datetime(2026, 12, 10, 17, 30, tzinfo=_NY).astimezone(UTC),
    "OVERNIGHT": datetime(2026, 12, 10, 22, 0, tzinfo=_NY).astimezone(UTC),
}
_SWITCH = datetime(2026, 12, 10, 20, 0, tzinfo=_NY).astimezone(UTC)  # the overnight open


def test_the_instants_of_the_table_are_in_the_sessions_they_are_named_for() -> None:
    for session, when in _AT.items():
        assert engine.classify_us_equity_session_et(int(when.timestamp() * 1e9)) == session
    assert engine.classify_us_equity_session_et(int(_SWITCH.timestamp() * 1e9)) == "OVERNIGHT"
    before = _SWITCH - timedelta(seconds=1)
    assert engine.classify_us_equity_session_et(int(before.timestamp() * 1e9)) == "AFTER_HOURS"


def test_the_ceilings_and_bounds_are_the_ruled_ones() -> None:
    assert execution.QUIET_BOOK_MAX_AGE_EXT_SECS == 180.0
    assert execution.QUIET_BOOK_MAX_AGE_OVERNIGHT_SECS == 300.0
    assert execution.QUIET_BOOK_PRICE_AGE_MAX_SECS == 5.0
    # The relaxed path never accepts an older confirmation than the rule it stands beside.
    assert execution.QUIET_BOOK_PRICE_AGE_MAX_SECS <= execution.SYNTHETIC_PRICE_AGE_MAX_SECS
    # One missed beat of the supervisor's status heartbeat.
    assert execution.QUIET_BOOK_HEARTBEAT_MAX_SECS == 2.0 * execution.STATUS_HEARTBEAT_SECS == 10.0
    # 20:00:00 ET, the overnight open of the session classifier, for ninety seconds.
    assert execution.OVERNIGHT_FEED_SWITCH_ET_HM == engine._OVERNIGHT_OPEN_HM == 20 * 60
    assert execution.OVERNIGHT_FEED_SWITCH_GRACE_SECS == 90.0
    assert execution._QUIET_BOOK_CEILING_SECS == {
        "PRE_MARKET": 180.0,
        "AFTER_HOURS": 180.0,
        "OVERNIGHT": 300.0,
    }
    # The ceilings are above the cap they replace, so the relaxed path only ever adds cover.
    assert min(execution._QUIET_BOOK_CEILING_SECS.values()) > execution.GUARD_DATA_STALE_SECS


# ---------------------------------------------------------------------------------------------
# The decision table
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def guards(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """One adopted NVDA long on a PAPER lane and one on the LIVE lane."""
    root = tmp_path_factory.mktemp("item831")
    sims = tiers._paper_sims("PRE_MARKET")
    sims[_PA1].open_position("NVDA", 10, "100.00")
    paper_farm = pf.PaperFarmCoordinator(root / "paper", alpaca_clients=sims)
    (paper,) = execution.adopt_unmanaged_broker_positions(paper_farm, {}, session="PRE_MARKET")
    live_sim = tiers._live_sim(session="PRE_MARKET")
    live_sim.open_position("NVDA", 10, "100.00")
    live_farm, _lane = tiers._live_farm(root / "live", live_sim)
    (live,) = execution.adopt_unmanaged_broker_positions(live_farm, {}, session="PRE_MARKET")
    assert execution._is_paper_only_lane(paper.lane) and paper.lane.environment == "PAPER"
    assert not execution._is_paper_only_lane(live.lane) and live.lane.environment == "LIVE"
    return SimpleNamespace(paper=paper, live=live)


@dataclass(frozen=True)
class _Book:
    """One guarded position as the coverage audit finds it. The defaults are the quiet book.

    A REST quote stamped ``quote_age`` seconds ago prices the guard and REST confirmed it
    ``price_age`` seconds ago. ``stream_quote_after``: how many seconds after that quote the
    newest stream quote is stamped (``None``: the stream has shown none). ``taken_after``: the
    guard has since acted on a print stamped that many seconds after the quote. ``late_mark``:
    the newest stream print for the symbol was that late, and was seen that long ago.
    ``feed_state`` ``None``: the audit passes nothing at all.
    """

    session: str = "AFTER_HOURS"
    quote_age: float = 60.0
    price_age: float = 1.0
    source: str = "REST_QUOTE"
    two_sided: bool = True
    quote_stamped: bool = True
    stream_quote_after: float | None = 0.0
    taken_after: float = 0.0
    feed_state: str | None = "SUPERVISING"
    heartbeat_age: float = 1.0
    late_mark: tuple[float, float] | None = None
    live: bool = False
    now: datetime | None = None
    fault: str | None = None


def _audit(guards: SimpleNamespace, book: _Book) -> tuple[str, list[str], str]:
    """``(reason, counted verdicts, reason without the rule)`` for ``book``."""
    guard = guards.live if book.live else guards.paper
    now = book.now or _AT[book.session]
    now_mono = time.monotonic()
    quote_ts = now - timedelta(seconds=book.quote_age)
    guard.last_trade_ts = quote_ts + timedelta(seconds=book.taken_after)
    guard.last_price = Decimal("100.00")
    guard.last_price_mono = now_mono - book.price_age
    guard.last_price_lag_secs = 0.0
    guard.last_price_source = book.source
    guard.last_heartbeat_mono = now_mono
    guard.rest_quote_ts = quote_ts if book.quote_stamped and book.source == "REST_QUOTE" else None
    guard.rest_quote_two_sided = book.two_sided
    guard.stream_quote_ts = (
        None
        if book.stream_quote_after is None
        else quote_ts + timedelta(seconds=book.stream_quote_after)
    )
    lag_secs, seen_ago = book.late_mark or (0.0, 0.0)
    guard.stream_lag_secs = lag_secs
    guard.stream_lag_mono = now_mono - seen_ago if book.late_mark else 0.0
    guard.protection_fault_code = book.fault
    quiet_book = (
        None
        if book.feed_state is None
        else execution.QuietBookPass(
            feed_state=book.feed_state, supervisor_heartbeat_age_secs=book.heartbeat_age
        )
    )
    tradable = SimpleNamespace(tradable=True, attributes=("overnight_tradable",))
    with (
        mock.patch.object(execution, "_consume_read_slot", lambda *_args: True),
        mock.patch.object(guard.lane.trading_client, "get_asset", lambda _symbol: tradable),
    ):
        reason = execution._synthetic_coverage_gap(guard, book.session, now, now_mono, quiet_book)
        without = execution._synthetic_coverage_gap(guard, book.session, now, now_mono)
    return reason, ([] if quiet_book is None else quiet_book.verdicts), without


_COVERED = ("", ["RELAXED"])


def _withheld(why: str) -> tuple[str, list[str]]:
    return "DATA_STALE", [f"WITHHELD:{why}"]


def test_mandatory_1_quiet_quote_that_rest_confirms_is_covered(guards: SimpleNamespace) -> None:
    """Quote 60 s old, price age 1 s, the stream agrees, the feed is SUPERVISING: covered."""
    reason, verdicts, without = _audit(guards, _Book(quote_age=60.0, price_age=1.0))
    assert (reason, verdicts) == _COVERED
    # What every caller got before, and still gets without the audit's feed state.
    assert without == "DATA_STALE"
    # The stream need not have shown a quote at all.
    assert _audit(guards, _Book(stream_quote_after=None))[:2] == _COVERED


def test_mandatory_2_newer_stream_quote_is_data_stale(guards: SimpleNamespace) -> None:
    """The stream has a quote stamped after the one REST confirms: the cap stands."""
    assert _audit(guards, _Book(stream_quote_after=0.0))[:2] == _COVERED
    assert _audit(guards, _Book(stream_quote_after=-5.0))[:2] == _COVERED  # an older one
    newer = _audit(guards, _Book(stream_quote_after=0.001))
    assert newer[:2] == _withheld("STREAM_QUOTE_NEWER")
    assert _audit(guards, _Book(stream_quote_after=30.0))[:2] == _withheld("STREAM_QUOTE_NEWER")


@pytest.mark.parametrize("feed_state", ["AWAITING_MARKET_DATA", "FEED_LAGGING"])
def test_mandatory_3_feed_silent_or_lagging_is_data_stale(
    guards: SimpleNamespace, feed_state: str
) -> None:
    """The classifier says the active feed is silent, or late: the cap stands."""
    assert _audit(guards, _Book(feed_state="SUPERVISING"))[:2] == _COVERED
    assert _audit(guards, _Book(feed_state=feed_state))[:2] == _withheld(f"FEED_STATE:{feed_state}")


def test_mandatory_4_session_mismatch_or_past_the_ceiling_is_data_stale(
    guards: SimpleNamespace,
) -> None:
    """A quote from another session, or one past the hard ceiling: the cap stands."""
    # Seventy seconds into AFTER_HOURS: a quote stamped fifty seconds ago is of this session,
    # one stamped eighty seconds ago was made in regular hours.
    close = datetime(2026, 12, 10, 16, 0, tzinfo=_NY).astimezone(UTC)
    now = close + timedelta(seconds=70)
    assert _audit(guards, _Book(now=now, quote_age=50.0))[:2] == _COVERED
    assert _audit(guards, _Book(now=now, quote_age=80.0))[:2] == _withheld("QUOTE_OUTSIDE_SESSION")
    # The ceiling of the session, to the half second on both sides.
    assert _audit(guards, _Book(quote_age=179.5))[:2] == _COVERED
    assert _audit(guards, _Book(quote_age=180.5))[:2] == _withheld("PAST_CEILING")


_TABLE = [
    # ---- the ceilings: 180 s before the open and after the close, 300 s overnight ----
    pytest.param(_Book(session="AFTER_HOURS", quote_age=30.5), _COVERED, id="ah-just-past-cap"),
    pytest.param(_Book(session="AFTER_HOURS", quote_age=180.0), _COVERED, id="ah-180.0"),
    pytest.param(
        _Book(session="AFTER_HOURS", quote_age=180.5), _withheld("PAST_CEILING"), id="ah-180.5"
    ),
    pytest.param(_Book(session="PRE_MARKET", quote_age=180.0), _COVERED, id="pre-180.0"),
    pytest.param(
        _Book(session="PRE_MARKET", quote_age=180.5), _withheld("PAST_CEILING"), id="pre-180.5"
    ),
    pytest.param(
        _Book(session="PRE_MARKET", quote_age=299.5),
        _withheld("PAST_CEILING"),
        id="pre-never-the-overnight-ceiling",
    ),
    pytest.param(
        _Book(session="AFTER_HOURS", quote_age=299.5),
        _withheld("PAST_CEILING"),
        id="ah-never-the-overnight-ceiling",
    ),
    pytest.param(_Book(session="OVERNIGHT", quote_age=180.5), _COVERED, id="overnight-180.5"),
    pytest.param(_Book(session="OVERNIGHT", quote_age=300.0), _COVERED, id="overnight-300.0"),
    pytest.param(
        _Book(session="OVERNIGHT", quote_age=300.5),
        _withheld("PAST_CEILING"),
        id="overnight-300.5",
    ),
    pytest.param(
        # Stamped at the same minute of the session before: a span that long meets a switch.
        _Book(quote_age=86_400.0),
        _withheld("FEED_SWITCH_WINDOW"),
        id="a-day-old-quote-of-the-same-session",
    ),
    # ---- never on a live lane, never in regular hours ----
    pytest.param(_Book(live=True), ("DATA_STALE", []), id="live-lane"),
    pytest.param(
        _Book(live=True, session="OVERNIGHT"), ("DATA_STALE", []), id="live-lane-overnight"
    ),
    pytest.param(_Book(session="RTH"), ("DATA_STALE", []), id="regular-hours"),
    # ---- the audit passes nothing: every other caller keeps the cap ----
    pytest.param(_Book(feed_state=None), ("DATA_STALE", []), id="no-feed-state-passed"),
    # ---- the last price source is the REST quote ----
    pytest.param(
        _Book(source="REST"), _withheld("SOURCE_NOT_REST_QUOTE"), id="source-rest-latest-trade"
    ),
    pytest.param(
        _Book(source="STREAM"), _withheld("SOURCE_NOT_REST_QUOTE"), id="source-stream-print"
    ),
    pytest.param(
        _Book(source="BROKER_MARK"), _withheld("SOURCE_NOT_REST_QUOTE"), id="source-broker-mark"
    ),
    # ---- REST confirmed the price within 5.0 s (not counted: the cap was not alone) ----
    pytest.param(_Book(price_age=4.5), _COVERED, id="confirmed-4.5s-ago"),
    pytest.param(_Book(price_age=5.5), ("DATA_STALE", []), id="confirmed-5.5s-ago"),
    pytest.param(_Book(price_age=29.0), ("DATA_STALE", []), id="confirmed-29s-ago"),
    # ---- a valid NBBO with both sides ----
    pytest.param(_Book(two_sided=False), _withheld("NBBO_NOT_TWO_SIDED"), id="one-sided-quote"),
    pytest.param(
        _Book(quote_stamped=False), _withheld("NBBO_NOT_TWO_SIDED"), id="quote-without-a-stamp"
    ),
    # ---- nothing newer than the quote ----
    pytest.param(
        _Book(quote_age=100.0, taken_after=40.0),
        _withheld("NEWER_PRINT_THAN_QUOTE"),
        id="a-print-stamped-after-the-quote-was-taken",
    ),
    pytest.param(
        _Book(stream_quote_after=12.0), _withheld("STREAM_QUOTE_NEWER"), id="newer-stream-quote"
    ),
    # ---- the feed state is an allow-list ----
    pytest.param(_Book(feed_state="CLOSED"), _withheld("FEED_STATE:CLOSED"), id="feed-closed"),
    pytest.param(
        _Book(feed_state="SOMETHING_NEW"), _withheld("FEED_STATE:UNLISTED"), id="feed-unlisted"
    ),
    pytest.param(_Book(feed_state=""), _withheld("FEED_STATE:UNLISTED"), id="feed-empty"),
    pytest.param(
        _Book(feed_state="ORDER_ACKNOWLEDGED"),
        _withheld("FEED_STATE:UNLISTED"),
        id="feed-a-status-the-gate-reads-as-supervising",
    ),
    pytest.param(
        _Book(feed_state="supervising"), _withheld("FEED_STATE:UNLISTED"), id="feed-wrong-case"
    ),
    # ---- the guard's own stream is marked late; the mark clears by age, without a print ----
    pytest.param(
        _Book(late_mark=(3.0, 10.0)), _withheld("GUARD_STREAM_LATE"), id="own-stream-late-10s-ago"
    ),
    pytest.param(
        _Book(late_mark=(120.0, 29.0)), _withheld("GUARD_STREAM_LATE"), id="own-stream-late-29s-ago"
    ),
    pytest.param(_Book(late_mark=(120.0, 31.0)), _COVERED, id="own-stream-late-mark-aged-out"),
    pytest.param(_Book(late_mark=(1.5, 1.0)), _COVERED, id="own-stream-print-not-late"),
    # ---- the supervisor's heartbeat is fresh ----
    pytest.param(_Book(heartbeat_age=10.0), _COVERED, id="heartbeat-10.0"),
    pytest.param(
        _Book(heartbeat_age=10.5), _withheld("SUPERVISOR_HEARTBEAT_STALE"), id="heartbeat-10.5"
    ),
    pytest.param(
        _Book(heartbeat_age=float("nan")),
        _withheld("SUPERVISOR_HEARTBEAT_STALE"),
        id="heartbeat-not-a-number",
    ),
    pytest.param(
        _Book(heartbeat_age=-1.0), _withheld("SUPERVISOR_HEARTBEAT_STALE"), id="heartbeat-negative"
    ),
    # ---- never across 20:00:00 to 20:01:30 ET ----
    pytest.param(
        _Book(session="OVERNIGHT", now=_SWITCH + timedelta(seconds=60), quote_age=40.0),
        _withheld("FEED_SWITCH_WINDOW"),
        id="switch-read-and-stamped-inside",
    ),
    pytest.param(
        _Book(session="OVERNIGHT", now=_SWITCH + timedelta(seconds=130), quote_age=50.0),
        _withheld("FEED_SWITCH_WINDOW"),
        id="switch-stamped-inside-read-after",
    ),
    pytest.param(
        _Book(session="OVERNIGHT", now=_SWITCH + timedelta(seconds=130), quote_age=40.0),
        _withheld("FEED_SWITCH_WINDOW"),
        id="switch-stamped-at-20:01:30",
    ),
    pytest.param(
        _Book(session="OVERNIGHT", now=_SWITCH + timedelta(seconds=130), quote_age=39.5),
        _COVERED,
        id="switch-stamped-half-a-second-after",
    ),
    pytest.param(
        _Book(session="OVERNIGHT", now=_SWITCH + timedelta(seconds=390), quote_age=299.5),
        _COVERED,
        id="switch-clear-with-the-overnight-ceiling",
    ),
]


@pytest.mark.parametrize(("book", "expected"), _TABLE)
def test_decision_table(
    guards: SimpleNamespace, book: _Book, expected: tuple[str, list[str]]
) -> None:
    reason, verdicts, without = _audit(guards, book)
    assert (reason, verdicts) == expected
    # Without the audit's feed state the function answers as it did before the rule.
    assert without == "DATA_STALE"


def test_a_relaxed_price_still_meets_every_later_check(guards: SimpleNamespace) -> None:
    """Relaxed is not covered: the checks after the freshness test are the same either way."""
    assert _audit(guards, _Book(fault="EXIT_LADDER_EXHAUSTED"))[0] == "EXIT_LADDER_EXHAUSTED"
    # The overnight asset read: with an asset that is tradable overnight the book is covered.
    assert _audit(guards, _Book(session="OVERNIGHT"))[:2] == _COVERED
    guard = guards.paper  # as that audit left it; now the simulator's own asset is read
    now, now_mono = _AT["OVERNIGHT"], time.monotonic()
    guard.last_price_mono = guard.last_heartbeat_mono = now_mono
    quiet_book = execution.QuietBookPass("SUPERVISING", 1.0)
    with mock.patch.object(execution, "_consume_read_slot", lambda *_args: True):
        reason = execution._synthetic_coverage_gap(guard, "OVERNIGHT", now, now_mono, quiet_book)
    # The simulator's NVDA is not flagged overnight-tradable, and the relaxation does not hide it.
    assert quiet_book.verdicts == ["RELAXED"] and reason == "ASSET_NOT_OVERNIGHT_TRADABLE"
    # A quote stamped ahead of the clock is refused as it always was.
    assert _audit(guards, _Book(quote_age=-2.0))[0] == "DATA_STALE"


def test_a_price_inside_the_cap_never_asks_the_rule(guards: SimpleNamespace) -> None:
    """Inside the 30 s cap nothing changes and nothing is counted, whatever the feed says."""
    for feed_state in ("SUPERVISING", "FEED_LAGGING", "AWAITING_MARKET_DATA"):
        reason, verdicts, without = _audit(guards, _Book(quote_age=29.5, feed_state=feed_state))
        assert (reason, verdicts, without) == ("", [], "")
    with mock.patch.object(execution, "quiet_book_verdict", side_effect=AssertionError("asked")):
        assert _audit(guards, _Book(quote_age=29.5))[0] == ""
        assert _audit(guards, _Book(quote_age=29.5, live=True))[0] == ""
        assert _audit(guards, _Book(quote_age=29.5, session="RTH"))[0] == ""


@pytest.mark.parametrize(
    ("stamp_offset", "now_offset", "touches"),
    [
        (-10.0, -1.0, False),  # both before 20:00:00
        (-10.0, 0.0, True),  # read at 20:00:00
        (0.0, 45.0, True),
        (45.0, 200.0, True),  # stamped inside, read after
        (90.0, 200.0, True),  # stamped at 20:01:30
        (90.001, 200.0, False),
        (-10.0, 200.0, True),  # the whole window lies inside the span
        (-86_500.0, -86_390.0, True),  # the window of the evening before
        (3_600.0, 3_700.0, False),
        (-90_000.0, -10.0, True),  # a span of more than a day always meets one
    ],
)
def test_feed_switch_window_is_closed_at_both_ends(
    stamp_offset: float, now_offset: float, touches: bool
) -> None:
    stamp = _SWITCH + timedelta(seconds=stamp_offset)
    now = _SWITCH + timedelta(seconds=now_offset)
    assert execution._touches_overnight_feed_switch(stamp, now) is touches


def test_feed_switch_window_follows_new_york_time_across_daylight_saving() -> None:
    summer = datetime(2026, 7, 9, 20, 0, 30, tzinfo=_NY).astimezone(UTC)
    assert summer.hour == 0  # 00:00:30 UTC in July, 01:00:30 UTC in December
    assert execution._touches_overnight_feed_switch(summer - timedelta(seconds=10), summer)
    winter_hour_in_summer = summer + timedelta(hours=1)
    assert not execution._touches_overnight_feed_switch(
        winter_hour_in_summer - timedelta(seconds=10), winter_hour_in_summer
    )


def test_tally_counts_a_pass_once_per_outcome() -> None:
    counts: dict[str, dict[str, Any]] = {}
    execution.tally_quiet_book_pass(counts, "PRE_MARKET", [])
    assert counts == {}
    execution.tally_quiet_book_pass(counts, "PRE_MARKET", ["RELAXED"])
    execution.tally_quiet_book_pass(
        counts,
        "PRE_MARKET",
        ["RELAXED", "RELAXED", "WITHHELD:STREAM_QUOTE_NEWER", "WITHHELD:STREAM_QUOTE_NEWER"],
    )
    execution.tally_quiet_book_pass(counts, "OVERNIGHT", ["WITHHELD:FEED_STATE:FEED_LAGGING"])
    execution.tally_quiet_book_pass(counts, "OVERNIGHT", ["WITHHELD:PAST_CEILING"])
    assert counts == {
        "PRE_MARKET": {"stale_cap": 2, "relaxed": 2, "withheld": {"STREAM_QUOTE_NEWER": 1}},
        "OVERNIGHT": {
            "stale_cap": 2,
            "relaxed": 0,
            "withheld": {"FEED_STATE:FEED_LAGGING": 1, "PAST_CEILING": 1},
        },
    }


# ---------------------------------------------------------------------------------------------
# The record the rule reads: written by the REST answer and by the quote stream
# ---------------------------------------------------------------------------------------------


def _fresh_guard(root: Path, *, live: bool = False) -> execution.Guard:
    if live:
        guard, _sim = item736._adopted_guard(root)
        return guard
    sims = tiers._paper_sims("PRE_MARKET")
    sims[_PA1].open_position("NVDA", 10, "100.00")
    farm = pf.PaperFarmCoordinator(root, alpaca_clients=sims)
    (guard,) = execution.adopt_unmanaged_broker_positions(farm, {}, session="PRE_MARKET")
    return guard


def test_a_taken_rest_quote_is_recorded_with_its_stamp_and_sides(tmp_path: Path) -> None:
    guard = _fresh_guard(tmp_path)
    assert guard.rest_quote_ts is None and guard.rest_quote_two_sided is False
    quote_ts = item736._ago(60.0)

    def take(
        stamp: datetime,
        *,
        two_sided: bool,
        source: Literal["STREAM", "REST", "REST_QUOTE"] = "REST_QUOTE",
    ) -> bool:
        guard.last_price_mono -= 3.0  # no price for three seconds: an older quote is taken
        return execution.drive_guard_price(
            guard,
            Decimal("100.00"),
            "PRE_MARKET",
            trade_ts=stamp,
            source=source,
            now_utc=datetime.now(UTC),
            quote_two_sided=two_sided,
        )

    assert take(quote_ts, two_sided=True)
    assert (guard.rest_quote_ts, guard.rest_quote_two_sided) == (quote_ts, True)
    assert guard.last_trade_ts == quote_ts
    # The same quote again, now with one side only: the record follows the last one taken.
    assert take(quote_ts, two_sided=False)
    assert (guard.rest_quote_ts, guard.rest_quote_two_sided) == (quote_ts, False)
    # A stream print stamped after the quote, then the unchanged quote again: the quote prices
    # the guard, and its stamp is no longer the newest the guard has acted on.
    print_ts = item736._ago(20.0)
    assert take(print_ts, two_sided=False, source="STREAM")
    assert guard.last_price_source == "STREAM" and guard.rest_quote_ts == quote_ts
    assert take(quote_ts, two_sided=True)
    assert guard.last_price_source == "REST_QUOTE"
    assert guard.last_trade_ts == print_ts and guard.rest_quote_ts == quote_ts
    with mock.patch.object(
        execution.engine, "classify_us_equity_session_et", lambda _ns: "PRE_MARKET"
    ):
        verdict = execution.quiet_book_verdict(
            guard,
            "PRE_MARKET",
            datetime.now(UTC),
            time.monotonic(),
            execution.QuietBookPass("SUPERVISING", 1.0),
        )
    assert verdict == "WITHHELD:NEWER_PRINT_THAN_QUOTE"
    # A call that does not say so is not two-sided.
    guard.last_price_mono -= 3.0
    assert execution.drive_guard_price(
        guard, Decimal("100.00"), "PRE_MARKET", trade_ts=item736._ago(1.0), source="REST_QUOTE"
    )
    assert guard.rest_quote_two_sided is False


def test_stream_quote_stamp_keeps_the_newest_one_seen(tmp_path: Path) -> None:
    guard = _fresh_guard(tmp_path)
    assert guard.stream_quote_ts is None
    first, second = item736._ago(30.0), item736._ago(10.0)
    guard.note_stream_quote_stamp(first)
    assert guard.stream_quote_ts == first
    guard.note_stream_quote_stamp(second)
    guard.note_stream_quote_stamp(first)  # an older one changes nothing
    guard.note_stream_quote_stamp(None)
    guard.note_stream_quote_stamp("2026-12-10T22:00:00Z")  # not a datetime: not a stamp
    assert guard.stream_quote_ts == second
    naive = datetime.now(UTC).replace(tzinfo=None)
    guard.note_stream_quote_stamp(naive)
    assert guard.stream_quote_ts == naive.replace(tzinfo=UTC)


def test_a_rebuilt_guard_keeps_the_quiet_book_record() -> None:
    """A rebuild must not turn "the stream has something newer" back into "nothing"."""
    carried = [
        line.strip()
        for line in inspect.getsource(execution).splitlines()
        if line.strip().startswith("guard.") and "= prev." in line
    ]
    for name in ("rest_quote_ts", "rest_quote_two_sided", "stream_quote_ts"):
        assert f"guard.{name} = prev.{name}" in carried
    assert "guard.stream_lag_mono = prev.stream_lag_mono" in carried


# ---------------------------------------------------------------------------------------------
# Through the supervisor's own loop
# ---------------------------------------------------------------------------------------------


class _QuietQuotes:
    """Market-data stand-in for a quiet book: the same NBBO, last changed at ``stamp``."""

    def __init__(self, quote_age_secs: float = 60.0) -> None:
        self.stamp = datetime.now(UTC) - timedelta(seconds=quote_age_secs)
        self.bid: float | None = 100.0
        self.ask: float | None = 100.02
        self.broken = False
        self.requests = 0
        self.answers = 0

    def get_stock_latest_quote(self, request: Any) -> dict[str, Any]:
        self.requests += 1
        if self.broken:
            raise RuntimeError("market data REST is down")
        self.answers += 1
        symbols = request.symbol_or_symbols
        wanted = [symbols] if isinstance(symbols, str) else list(symbols)
        quote = SimpleNamespace(bid_price=self.bid, ask_price=self.ask, timestamp=self.stamp)
        return dict.fromkeys(wanted, quote)


def _seconds_pass(ctx: SimpleNamespace, seconds: float) -> None:
    """Age the NVDA guard's price by ``seconds``, as if the run had waited that long."""
    guard = ctx.guards["NVDA"]
    guard.supervised_since_mono -= seconds
    if guard.last_price_mono:
        guard.last_price_mono -= seconds


def _starve(ctx: SimpleNamespace) -> None:
    """Three seconds without a price: past the 2 s fallback, so this tick's poll asks REST."""
    _seconds_pass(ctx, 3.0)


def _stream_quote(
    ctx: SimpleNamespace, stamp: datetime, *, bid: float = 100.05, ask: float = 100.07
) -> None:
    """One NBBO quote for NVDA on the market stream, stamped ``stamp``."""
    quote = SimpleNamespace(symbol="NVDA", bid_price=bid, ask_price=ask, timestamp=stamp)
    asyncio.run(ctx.sip.quote_cb(quote))


def _away_from_the_wall_clock() -> int:
    """A minute of the day twelve hours from now in New York, for the feed-switch window.

    The loop runs on the wall clock, and a run at eight in the evening New York time would
    otherwise meet the real window. The window itself is pinned in the table above.
    """
    now_et = datetime.now(_NY)
    return (now_et.hour * 60 + now_et.minute + 720) % 1440


def _quiet_run(
    root: Path,
    quotes: _QuietQuotes,
    script: dict[int, Any],
    *,
    ticks: int,
    live: bool = False,
    constants: dict[str, Any] | None = None,
) -> tuple[SimpleNamespace, Any]:
    """The supervisor over one NVDA long on a quiet PRE_MARKET book; the audit runs every tick."""
    if live:
        brokers: Any = tiers._live_sim(session="PRE_MARKET")
        holder = brokers
    else:
        brokers = tiers._paper_sims("PRE_MARKET")
        holder = brokers[_PA1]
    holder.open_position("NVDA", 10, "100.00")
    with mock.patch.object(tiers, "_P3Stream", item736._FullStream):
        run = tiers._run_p3_supervisor(
            root,
            brokers,
            session="PRE_MARKET",
            data_client=quotes,
            cadence=0.0,
            ticks=ticks,
            script=script,
            # The poll cadence is lifted so that each tick of this millisecond run may poll.
            constants={
                "GUARD_REST_POLL_SECS": 0.0,
                "OVERNIGHT_FEED_SWITCH_ET_HM": _away_from_the_wall_clock(),
            }
            | (constants or {}),
        )
    return run, holder


def _docs(run: SimpleNamespace) -> list[dict[str, Any]]:
    return list(run.drive.docs.get(tiers._EXECUTION_STATUS, []))


def _reasons(run: SimpleNamespace) -> list[str | None]:
    """The unprotected reason of NVDA in every coverage manifest the run wrote."""
    return [
        row["unprotected_reason"]
        for doc in run.drive.docs.get(tiers._COVERAGE_MANIFEST, [])
        for row in doc["share_protection_table"]
        if row["symbol"] == "NVDA"
    ]


def test_quiet_book_clears_the_hold_while_the_published_status_is_not_supervising(
    tmp_path: Path,
) -> None:
    """The latch case, end to end, and the unsafe direction after it.

    The hold is on (the guard had no price yet), so the published status is ENTRY_HELD and the
    status underneath is still AWAITING_MARKET_DATA. REST then prices the guard from a quote
    that last changed a minute ago and one on-time print arrives. The audit classifies the feed
    itself, finds SUPERVISING and clears the hold. A rule that read either status would never
    clear it.

    Then the unsafe direction: SUPERVISING is the last status published and nothing publishes
    again before the next audit, but the feed's newest print is now late. The audit withholds
    the relaxation and the hold is back.
    """
    assert execution.entry_print_max_age_secs(is_live=False) == 15.0
    quotes = _QuietQuotes(quote_age_secs=60.0)
    seen: dict[str, Any] = {}

    def on_time_print(ctx: SimpleNamespace) -> None:
        seen["held_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]
        # 14 s old on arrival: inside PAPER's 15 s window, so the feed reads SUPERVISING.
        seen["print_ts"] = datetime.now(UTC) - timedelta(seconds=14.0)
        ctx.sip.deliver("SPY", "500.00", seen["print_ts"])

    def same_feed_now_late(ctx: SimpleNamespace) -> None:
        seen["relaxed_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]
        time.sleep(1.5)
        # A print with the same exchange timestamp, by now 15.5 s old on arrival: it is the
        # feed's newest print, and the feed reads FEED_LAGGING.
        ctx.sip.deliver("SPY", "500.00", seen["print_ts"])

    def after_the_late_print(ctx: SimpleNamespace) -> None:
        seen["late_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]

    run, holder = _quiet_run(
        tmp_path,
        quotes,
        {2: _starve, 3: on_time_print, 5: same_feed_now_late, 6: after_the_late_print},
        ticks=7,
    )
    guard = run.ctx.guards["NVDA"]
    # REST priced the guard from the quiet quote, and recorded which quote that was.
    assert guard.last_price_source == "REST_QUOTE" and guard.last_trade_ts == quotes.stamp
    assert (guard.rest_quote_ts, guard.rest_quote_two_sided) == (quotes.stamp, True)
    assert guard.stream_quote_ts is None
    # Published ENTRY_HELD, AWAITING_MARKET_DATA underneath, when the print arrived.
    held = seen["held_doc"]
    assert held["status"] == "ENTRY_HELD" and held["entry_hold"]["held"] is True
    assert held["entry_hold"]["status_before"] == "AWAITING_MARKET_DATA"
    # The audit after the print cleared it: the feed state came from the classifier.
    relaxed = seen["relaxed_doc"]
    assert relaxed["status"] == "SUPERVISING" and relaxed["entry_fault"] is False
    assert relaxed["entry_hold"]["held"] is False and relaxed["entry_hold"]["holds_total"] == 1
    assert relaxed["quiet_book_passes"]["PRE_MARKET"]["relaxed"] >= 1
    assert relaxed["quiet_book_passes"]["PRE_MARKET"]["withheld"] == {}
    # The unsafe direction: SUPERVISING was the last word published when the audit withheld.
    late = seen["late_doc"]
    assert late["status"] == "ENTRY_HELD" and late["entry_hold"]["held"] is True
    assert late["entry_hold"]["status_before"] == "SUPERVISING"
    assert late["entry_hold"]["holds_total"] == 2
    statuses = [doc["status"] for doc in _docs(run)]
    supervising = statuses.index("SUPERVISING")
    second_hold = statuses.index("ENTRY_HELD", supervising)
    assert set(statuses[supervising:second_hold]) == {"SUPERVISING"}
    assert late["feed_lag_secs"]["sip"] > 15.0
    # The counts of the run: relaxed at the audits in between, then withheld for the feed.
    passes = run.status["quiet_book_passes"]["PRE_MARKET"]
    assert passes["relaxed"] >= 2
    assert set(passes["withheld"]) == {"FEED_STATE:FEED_LAGGING"}
    assert passes["stale_cap"] == passes["relaxed"] + passes["withheld"]["FEED_STATE:FEED_LAGGING"]
    assert "DATA_STALE" in _reasons(run) and None in _reasons(run)
    # Nothing else moved: the position and its resting stop stand, and nothing faulted.
    assert tiers._position_qty(holder, "NVDA") == 10 and tiers._stop_cover_qty(holder, "NVDA") == 10
    assert run.status["supervision_faults"]["coverage_audit"] == 0
    assert run.status["supervision_faults"]["rest_poll"] == 0


def test_live_supervisor_keeps_the_cap_on_the_same_quiet_book(tmp_path: Path) -> None:
    """The same book and the same feed on the live lane: held as before, and nothing counted.

    Run twice, once with a stream quote for the symbol. The new record is written on a live
    lane as on any other, and the statuses, the hold and the coverage reasons are the same.
    """

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC) - timedelta(seconds=0.2))

    outcomes = []
    for with_stream_quote in (False, True):
        quotes = _QuietQuotes(quote_age_secs=60.0)

        def stream_agrees(ctx: SimpleNamespace, stamp: datetime = quotes.stamp) -> None:
            _stream_quote(ctx, stamp)

        script: dict[int, Any] = {2: _starve, 3: on_time_print}
        if with_stream_quote:
            script[4] = stream_agrees
        run, holder = _quiet_run(
            tmp_path / f"stream-{with_stream_quote}", quotes, script, ticks=6, live=True
        )
        guard = run.ctx.guards["NVDA"]
        assert guard.lane.environment == "LIVE"
        assert guard.last_price_source == "REST_QUOTE"
        assert (guard.rest_quote_ts, guard.rest_quote_two_sided) == (quotes.stamp, True)
        assert guard.stream_quote_ts == (quotes.stamp if with_stream_quote else None)
        statuses = [doc["status"] for doc in _docs(run)]
        # Held from the first audit to the end: no audit found the quiet quote fresh.
        assert statuses[0] == "AWAITING_MARKET_DATA" and statuses[-1] == "STOPPED"
        held_from = statuses.index("ENTRY_HELD")
        assert set(statuses[:held_from]) == {"AWAITING_MARKET_DATA"}
        assert set(statuses[held_from:-1]) == {"ENTRY_HELD"}
        assert run.status["entry_hold"]["held"] is True
        assert run.status["entry_hold"]["holds_total"] == 1
        assert "quiet_book_passes" not in run.status
        reasons = _reasons(run)
        assert reasons[-1] == "DATA_STALE" and None not in reasons
        assert tiers._stop_cover_qty(holder, "NVDA") == 10
        # Asked directly, with everything the PAPER audit would pass: the lane alone refuses.
        with mock.patch.object(
            execution.engine, "classify_us_equity_session_et", lambda _ns: "PRE_MARKET"
        ):
            now_mono = time.monotonic()
            guard.last_price_mono = guard.last_heartbeat_mono = now_mono
            assert (
                execution._synthetic_coverage_gap(
                    guard,
                    "PRE_MARKET",
                    datetime.now(UTC),
                    now_mono,
                    execution.QuietBookPass("SUPERVISING", 1.0),
                )
                == "DATA_STALE"
            )
        outcomes.append((statuses, sorted(set(reasons), key=str)))
    assert outcomes[0] == outcomes[1]


def test_one_sided_rest_quote_prices_the_guard_and_is_not_relaxed(tmp_path: Path) -> None:
    quotes = _QuietQuotes(quote_age_secs=60.0)
    quotes.ask = None  # the long guard is still marked at the bid

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC) - timedelta(seconds=0.2))

    run, _holder = _quiet_run(tmp_path, quotes, {2: _starve, 3: on_time_print}, ticks=5)
    guard = run.ctx.guards["NVDA"]
    assert guard.last_price_source == "REST_QUOTE" and guard.last_price == Decimal("100.0")
    assert (guard.rest_quote_ts, guard.rest_quote_two_sided) == (quotes.stamp, False)
    assert run.status["entry_hold"]["held"] is True
    passes = run.status["quiet_book_passes"]["PRE_MARKET"]
    assert passes["relaxed"] == 0 and set(passes["withheld"]) == {"NBBO_NOT_TWO_SIDED"}


@pytest.mark.parametrize(
    ("bid", "ask"),
    [(100.05, 100.07), (100.07, 100.05), (100.05, 0.0)],
    ids=["valid", "crossed", "one-sided"],
)
def test_nbbo_change_seen_on_the_stream_first_holds_until_rest_shows_it(
    tmp_path: Path, bid: float, ask: float
) -> None:
    """What the rule costs when a quiet spell ends: one hold until REST catches up.

    The book has been quiet for a minute and is relaxed. The NBBO then changes and the quote
    stream shows it before the next REST poll does. For the audits in between the stream has
    something newer than the quote REST confirmed, so the cap stands and entries are held.
    The hold clears at the first audit after REST answers with the new quote. A stream quote
    that is crossed or has one side counts as newer all the same.
    """
    quotes = _QuietQuotes(quote_age_secs=60.0)
    seen: dict[str, Any] = {}

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC) - timedelta(seconds=0.2))

    def nbbo_changes_on_the_stream(ctx: SimpleNamespace) -> None:
        seen["relaxed_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]
        seen["changed_at"] = datetime.now(UTC) - timedelta(seconds=0.1)
        _stream_quote(ctx, seen["changed_at"], bid=bid, ask=ask)

    def rest_shows_it(ctx: SimpleNamespace) -> None:
        seen["held_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]
        quotes.stamp = seen["changed_at"]
        _starve(ctx)

    run, _holder = _quiet_run(
        tmp_path,
        quotes,
        {2: _starve, 3: on_time_print, 5: nbbo_changes_on_the_stream, 6: rest_shows_it},
        ticks=8,
    )
    assert seen["relaxed_doc"]["entry_hold"]["held"] is False
    held = seen["held_doc"]
    assert held["status"] == "ENTRY_HELD" and held["entry_hold"]["holds_total"] == 2
    guard = run.ctx.guards["NVDA"]
    assert guard.stream_quote_ts == seen["changed_at"] == guard.rest_quote_ts
    assert run.status["entry_hold"]["held"] is False
    assert run.status["entry_hold"]["holds_total"] == 2
    passes = run.status["quiet_book_passes"]["PRE_MARKET"]
    assert passes["relaxed"] >= 2 and set(passes["withheld"]) == {"STREAM_QUOTE_NEWER"}


def test_supervisor_heartbeat_age_is_read_at_the_audit(tmp_path: Path) -> None:
    """The audit passes the age of the status the supervisor last wrote, as it is then.

    The bound is shortened to one second so that this run can outlast it: two seconds without
    a status write and the next audit withholds. Raising the hold writes the status, so the
    heartbeat is fresh again at the audit after it.
    """
    quotes = _QuietQuotes(quote_age_secs=60.0)
    seen: dict[str, Any] = {}

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC) - timedelta(seconds=0.2))

    def no_status_for_two_seconds(ctx: SimpleNamespace) -> None:
        seen["relaxed_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]
        time.sleep(2.0)

    run, _holder = _quiet_run(
        tmp_path,
        quotes,
        {2: _starve, 3: on_time_print, 5: no_status_for_two_seconds},
        ticks=7,
        constants={"QUIET_BOOK_HEARTBEAT_MAX_SECS": 1.0},
    )
    assert seen["relaxed_doc"]["entry_hold"]["held"] is False
    assert seen["relaxed_doc"]["quiet_book_passes"]["PRE_MARKET"]["relaxed"] >= 1
    passes = run.status["quiet_book_passes"]["PRE_MARKET"]
    assert set(passes["withheld"]) == {"SUPERVISOR_HEARTBEAT_STALE"}
    assert run.status["entry_hold"]["holds_total"] >= 2


# ---------------------------------------------------------------------------------------------
# Feed-wide silence over a guarded quiet book: what prices the guard, and how old it is
# ---------------------------------------------------------------------------------------------


def _silent_feed_run(root: Path, *, rest_up: bool) -> tuple[SimpleNamespace, _QuietQuotes, dict]:
    quotes = _QuietQuotes(quote_age_secs=60.0)
    seen: dict[str, Any] = {}

    def on_time_print(ctx: SimpleNamespace) -> None:
        ctx.sip.deliver("SPY", "500.00", datetime.now(UTC) - timedelta(seconds=0.2))

    def the_feed_goes_silent(ctx: SimpleNamespace) -> None:
        seen["relaxed_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]
        seen["answers_before"] = quotes.answers
        seen["requests_before"] = quotes.requests
        time.sleep(1.5)  # past the silence window of this run; nothing prints again
        quotes.broken = not rest_up
        # REST is asked again on this tick. With REST up the price is by now four seconds old,
        # which is still a confirmed one; with REST down seven and a half, which is not.
        _seconds_pass(ctx, 2.5 if rest_up else 6.0)

    def later(ctx: SimpleNamespace) -> None:
        guard = ctx.guards["NVDA"]
        seen["price_age_secs"] = guard.price_age_secs()
        seen["source"] = guard.last_price_source
        seen["silent_doc"] = ctx.drive.docs[tiers._EXECUTION_STATUS][-1]

    run, _holder = _quiet_run(
        root,
        quotes,
        {2: _starve, 3: on_time_print, 5: the_feed_goes_silent, 7: later},
        ticks=8,
        # The silence window is shortened to one second so that the run can outlast it.
        constants={"FEED_SILENCE_MAX_SECS": 1.0},
    )
    return run, quotes, seen


def test_silent_feed_with_rest_up_keeps_the_guard_priced_and_withholds_for_silence_alone(
    tmp_path: Path,
) -> None:
    """Feed silent past the silence window, REST answering: REST prices the guard.

    Its price age stays under the 5 s limit, and the one condition that does not hold is the
    feed state, so entries are held for the silence alone.
    """
    run, quotes, seen = _silent_feed_run(tmp_path, rest_up=True)
    assert seen["relaxed_doc"]["entry_hold"]["held"] is False
    # REST was asked after the feed went silent, answered, and the answer priced the guard.
    assert quotes.answers > seen["answers_before"]
    assert seen["source"] == "REST_QUOTE"
    assert seen["price_age_secs"] < execution.QUIET_BOOK_PRICE_AGE_MAX_SECS
    guard = run.ctx.guards["NVDA"]
    assert (guard.rest_quote_ts, guard.rest_quote_two_sided) == (quotes.stamp, True)
    silent = seen["silent_doc"]
    assert silent["status"] == "ENTRY_HELD" and silent["entry_hold"]["held"] is True
    assert silent["feed_silence_secs"]["sip"] > 1.0
    assert silent["data_plane"]["data_stale_symbols"] == []
    passes = run.status["quiet_book_passes"]["PRE_MARKET"]
    assert passes["relaxed"] >= 1
    assert set(passes["withheld"]) == {"FEED_STATE:AWAITING_MARKET_DATA"}
    assert _reasons(run)[-1] == "DATA_STALE"
    assert run.status["supervision_faults"]["rest_poll"] == 0


def test_silent_feed_with_rest_down_leaves_the_guard_unpriced_and_stale(tmp_path: Path) -> None:
    """Feed silent and REST down: nothing prices the guard and its price age runs on.

    The last source stays the REST quote taken before the outage. Past 5 s the price is no
    longer confirmed, so the hold does not rest on the feed state and the cap is not what
    holds alone: nothing is added to the quiet-book counts for these audits.
    """
    run, quotes, seen = _silent_feed_run(tmp_path, rest_up=False)
    assert seen["relaxed_doc"]["entry_hold"]["held"] is False
    before = seen["relaxed_doc"]["quiet_book_passes"]["PRE_MARKET"]
    # REST was asked and did not answer.
    assert quotes.requests > seen["requests_before"] and quotes.answers == seen["answers_before"]
    assert run.status["supervision_faults"]["rest_poll"] >= 1
    assert seen["source"] == "REST_QUOTE"
    assert seen["price_age_secs"] > execution.SYNTHETIC_PRICE_AGE_MAX_SECS
    silent = seen["silent_doc"]
    assert silent["status"] == "ENTRY_HELD" and silent["entry_hold"]["held"] is True
    assert silent["feed_silence_secs"]["sip"] > 1.0
    passes = run.status["quiet_book_passes"]["PRE_MARKET"]
    assert before["relaxed"] >= 1
    # Nothing but the silence itself could have been counted, and only on an audit that still
    # found the price confirmed; none of the audits after the outage is.
    assert set(passes["withheld"]) <= {"FEED_STATE:AWAITING_MARKET_DATA"}
    assert sum(passes["withheld"].values()) <= 1
    assert _reasons(run)[-1] == "DATA_STALE"


def test_risk_module_is_untouched() -> None:
    risk_path = Path(execution.risk.__file__)
    assert hashlib.sha256(risk_path.read_bytes()).hexdigest() == EXPECTED_RISK_SHA256
