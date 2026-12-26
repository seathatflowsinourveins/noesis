"""Offline counterexamples to inferring executions or complete tapes from snapshots."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.models import BarSet, Quote, Trade
from tests.movers_support import candidate, minute, scanner, terminal

from tier0_sota.openbb_backend import movers, observations
from tier0_sota.openbb_backend.observations import (
    NA,
    Observation,
    coverage,
    exact_minutes,
    first_observations,
)

NOW = datetime(2026, 12, 14, 2, 3, tzinfo=UTC)  # 21:03 ET
SIP = DataFeed.SIP
BOATS = DataFeed.BOATS


def trade(ident: int, stamp: datetime, price: float, condition: str = "T") -> Observation:
    event = Trade(
        "GLIM", {"t": stamp, "i": ident, "x": "Q", "p": price, "s": 10, "z": "C", "c": [condition]}
    )
    return Observation(event, SIP, stamp, stamp)


def test_e28697_four_events_at_2103() -> None:
    late = replace(trade(1, NOW, 80), executed=NOW - timedelta(minutes=16), feed=BOATS)
    fresh = trade(2, NOW + timedelta(seconds=1), 12)
    fields = first_observations([late, fresh, late, fresh])
    assert late.source_delay_s == 960 and late.executed != late.received
    assert fields["first_observed_print_source"] == "boats"
    assert fields["first_eligible_print_source"] == "sip"
    assert not {"outcomes", "seconds_moves"}.intersection(vars(observations))


@pytest.mark.parametrize(
    "condition,minute,daily", [("U", False, False), ("T", True, False), ("@", True, True)]
)
def test_e28899_late_2054_print(condition: str, minute: bool, daily: bool) -> None:
    now = NOW + timedelta(minutes=1)
    end = trade(2, now, 12, condition)
    late = replace(end, executed=now - timedelta(minutes=10))
    assert isinstance(late.event, Trade)
    assert late.received == now and late.source_delay_s == 600 and late.event.size == 10
    assert late.price_eligible() is minute and late.price_eligible(daily=True) is daily


def test_e28935_nanosecond_ids_and_replays() -> None:
    # Equal Python timestamps must not let a replay displace the first eligible receipt.
    records = [
        Trade(
            "RAYZ",
            {
                "t": f"2026-12-14T02:03:00.00000000{i}Z",
                "i": i,
                "p": 10,
                "s": 12,
                "x": "Q",
                "z": "C",
                "c": ["I" if i == 1 else "T"],
            },
        )
        for i in (1, 2)
    ]
    assert records[0].timestamp == records[1].timestamp and records[0].id != records[1].id
    odd, eligible = [Observation(event, SIP, NOW, NOW) for event in records]
    replay = replace(eligible, received=NOW + timedelta(seconds=1))
    fields = first_observations([odd, replay, eligible])
    assert fields["first_eligible_print_utc"] == NOW.isoformat()


def test_e28935_original_and_updated_outcomes() -> None:
    bars = [minute("GLIM", i, 10, now=NOW) for i in range(2)]
    record = {"symbol": "GLIM", "closed_bars": {"1m": bars}}
    assert exact_minutes(record, SIP, NOW, None)["minute_outcome"] == "ORIGINAL"
    bars.append(bars[0] | {"is_updated": True, "revision_count": 1})
    revised = exact_minutes(record, SIP, NOW, None)
    assert revised["minute_outcome"] == "REVISED" and revised["move_1m_pct"] == NA


@pytest.mark.parametrize(
    "capped,more", [(True, True), (True, False), (False, True), (False, False)]
)
def test_e28935_capped_page(capped: bool, more: bool) -> None:
    raw = {"t": NOW, "o": 10, "c": 10, "h": 12, "l": 8, "v": 3, "n": 1, "vw": 10}
    page = BarSet({"RAYZ": [raw, raw]})
    requested = {"RAYZ", "GLIM"}
    assert coverage(requested, set(page.data), capped=capped, continuation=more) == "PARTIAL"
    loaded = set(BarSet({"RAYZ": [raw], "GLIM": [raw]}).data)
    assert coverage(requested, loaded, capped=capped, continuation=more) == (
        "PARTIAL" if capped or more else "WATCHED ONLY"
    )


@pytest.mark.parametrize("feed", [SIP, BOATS, DataFeed.OVERNIGHT, DataFeed.DELAYED_SIP])
def test_e28935_sip_ats_and_delayed_separate(feed: DataFeed) -> None:
    start = replace(trade(1, NOW - timedelta(seconds=5), 10), feed=feed)
    assert start.price_eligible() is (feed == SIP)


def test_e28846_halt_and_duplicate() -> None:
    stamp = NOW.isoformat()
    item = candidate("GLIM", stamp)
    scan = scanner([item, item], stamp)
    feed = terminal(["GLIM"], stamp, session="OVERNIGHT")
    feed["symbols"]["GLIM"]["halted"] = True
    (row,) = movers.project(
        scan,
        feed,
        movers.validate_scan(scan),
        NOW,
        movers.current_feed(NOW),
        {"GLIM": "stock"},
        "invented",
    )
    assert row["loaded"] == 1 and row["ranked"] == 0
    assert row["drop_reason"] == "halted" and row["rank"] == NA


def test_971_distinct_first_print_eligible_price_and_valid_quote() -> None:
    odd = trade(1, NOW, 10, "I")
    eligible = trade(2, NOW + timedelta(seconds=1), 11, "T")
    quote_time = NOW + timedelta(seconds=2)
    raw = {"t": quote_time, "bp": 10, "ap": 11, "bs": 5, "as": 3}
    valid = Observation(Quote("GLIM", raw), SIP, quote_time, quote_quality="EXECUTION_QUALITY")
    indicative = replace(valid, feed=DataFeed.OVERNIGHT, quote_quality="INDICATIVE")
    crossed = replace(valid, event=Quote("GLIM", raw | {"bp": 12}))
    one_sided = replace(valid, event=Quote("GLIM", raw | {"as": 0}))
    partial = first_observations([odd, crossed, one_sided, indicative])
    assert partial["first_observed_print_utc"] == NOW.isoformat()
    assert partial["first_eligible_print_utc"] == partial["first_valid_quote_utc"] == "UNKNOWN"
    assert partial["quote_quality"] == "indicative only"
    fields = first_observations([valid, eligible, odd])
    assert fields["first_observed_print_utc"] == odd.received.isoformat()
    assert fields["first_eligible_print_utc"] == eligible.received.isoformat()
    assert fields["first_valid_quote_utc"] == quote_time.isoformat()
    assert fields["first_valid_quote_source"] == "sip" and "delivered_utc" not in fields
    assert (
        first_observations([replace(valid, quote_quality="UNKNOWN")])["first_valid_quote_utc"]
        == "UNKNOWN"
    )
    for feed in (BOATS, DataFeed.OVERNIGHT, DataFeed.DELAYED_SIP):
        assert (
            first_observations([replace(eligible, feed=feed)])["first_eligible_print_utc"]
            == "UNKNOWN"
        )
