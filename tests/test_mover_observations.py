"""Offline counterexamples to inferring executions or complete tapes from snapshots."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from alpaca.data.enums import DataFeed
from alpaca.data.models import (
    Bar,
    BarSet,
    Quote,
    Trade,
    TradeCancel,
    TradeCorrection,
    TradingStatus,
)

from tier0_sota.openbb_backend.observations import (
    Observation,
    coverage,
    first_observations,
    outcomes,
    seconds_moves,
)

NOW = datetime(2026, 12, 14, 2, 3, tzinfo=UTC)  # 21:03 ET
SIP = DataFeed.SIP
BOATS = DataFeed.BOATS


def trade(ident: int, stamp: datetime, price: float, condition: str = "T") -> Observation:
    event = Trade(
        "GLIM", {"t": stamp, "i": ident, "x": "Q", "p": price, "s": 10, "z": "C", "c": [condition]}
    )
    return Observation(event, SIP, stamp, stamp)


def correction(ident: int) -> Observation:
    return Observation(
        TradeCorrection(
            "GLIM",
            {
                "t": NOW,
                "x": "Q",
                "oi": ident,
                "op": 10,
                "os": 10,
                "oc": ["T"],
                "ci": ident + 50,
                "cp": 11,
                "cs": 9,
                "cc": ["T"],
                "z": "C",
            },
        ),
        SIP,
        NOW,
    )


def cancel(ident: int) -> Observation:
    return Observation(
        TradeCancel(
            "GLIM",
            {
                "t": NOW,
                "x": "Q",
                "i": ident,
                "p": 11,
                "s": 9,
                "a": "C",
                "z": "C",
            },
        ),
        SIP,
        NOW,
    )


def test_e28697_four_events_at_2103() -> None:
    late = replace(trade(1, NOW, 80), executed=NOW - timedelta(minutes=16), feed=BOATS)
    fresh = trade(2, NOW, 12)
    prior = trade(3, NOW - timedelta(seconds=5), 10)
    batch = [late, fresh, correction(1), cancel(51)]
    assert len(outcomes(batch)) == 4
    assert late.source_delay_s == 960 and late.executed != late.received
    assert batch[2].lineage == late.lineage and batch[3].lineage[-1] == 51
    assert batch[2].source_delay_s is None
    assert seconds_moves([prior, *batch], SIP, NOW) == {"GLIM": 20}
    assert seconds_moves(batch, SIP, NOW) == {}
    assert seconds_moves([prior, late, correction(1), cancel(51)], SIP, NOW) == {}
    assert seconds_moves([prior, fresh, correction(2)], SIP, NOW) == {}
    assert seconds_moves([prior, fresh, cancel(2)], SIP, NOW) == {}


@pytest.mark.parametrize(
    "condition,minute,daily", [("U", False, False), ("T", True, False), ("@", True, True)]
)
def test_e28899_late_2054_print(condition: str, minute: bool, daily: bool) -> None:
    now = NOW + timedelta(minutes=1)
    start = trade(1, now - timedelta(seconds=5), 10)
    end = trade(2, now, 12, condition)
    late = replace(end, executed=now - timedelta(minutes=10))
    assert isinstance(late.event, Trade)
    assert late.received == now and late.source_delay_s == 600 and late.event.size == 10
    assert late.price_eligible() is minute and late.price_eligible(daily=True) is daily
    assert seconds_moves([start, late], SIP, now) == {}
    assert seconds_moves([start, replace(end, executed=None)], SIP, now) == {}
    assert seconds_moves([start, end], SIP, now) == ({"GLIM": 20} if minute else {})
    assert seconds_moves([start, end, replace(end, feed=BOATS)], SIP, now) == {}


def test_e28935_nanosecond_ids_and_replays() -> None:
    records = [
        Trade(
            "RAYZ",
            {
                "t": f"2026-12-14T02:03:00.00000000{i}Z",
                "i": i,
                "p": 10,
                "s": 12,
                "x": "Q",
                "c": ["T"],
            },
        )
        for i in (1, 2)
    ]
    assert records[0].timestamp == records[1].timestamp and records[0].id != records[1].id
    a, b = [Observation(t, SIP, NOW) for t in records]
    assert outcomes([a, b, replace(a, received=NOW + timedelta(seconds=1))]) == [a, b]
    assert len(outcomes([a, a])) == 1
    assert not seconds_moves([a, b], SIP, NOW)


def test_e28935_original_and_updated_outcomes() -> None:
    raw = {"t": NOW, "o": 10, "c": 10, "h": 12, "l": 8, "v": 3, "n": 1, "vw": 10}
    original = Observation(Bar("GLIM", raw), SIP, NOW)
    revised = Observation(Bar("GLIM", raw | {"c": 12}), SIP, NOW + timedelta(seconds=1), revision=1)
    before = trade(3, NOW, 10)
    fix = correction(3)
    withdrawal = cancel(53)
    changes = [original, revised, before, fix, withdrawal]
    assert outcomes(changes * 2) == changes
    assert original.lineage == revised.lineage and original.event != revised.event
    assert original.revision == 0 and revised.revision == 1
    assert before.lineage == fix.lineage
    assert isinstance(fix.event, TradeCorrection)
    assert fix.event.corrected_id == withdrawal.lineage[-1]
    assert outcomes([before]) == [before]
    assert outcomes([]) == []
    assert not seconds_moves(changes, SIP, NOW)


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
    end = replace(trade(2, NOW, 9), feed=feed)
    assert seconds_moves([start, end], SIP, NOW) == ({"GLIM": -10} if feed == SIP else {})
    assert seconds_moves([start, end], BOATS, NOW) == {}
    assert start.price_eligible() is (feed == SIP)
    assert seconds_moves([start, end], DataFeed.OVERNIGHT, NOW) == {}
    assert seconds_moves([start, replace(end, feed=DataFeed.OVERNIGHT)], BOATS, NOW) == {}


def test_e28846_halt_and_duplicate() -> None:
    start = trade(1, NOW - timedelta(seconds=5), 10)
    end = trade(2, NOW, 9)
    status = TradingStatus(
        "GLIM", {"t": NOW, "sc": "H", "sm": "Halt", "rc": "T1", "rm": "invented", "z": "C"}
    )
    assert seconds_moves([start, end, end], SIP, NOW) == {"GLIM": -10}
    assert seconds_moves([start, end, Observation(status, SIP, NOW)], SIP, NOW) == {}
    assert seconds_moves([start, replace(start, received=NOW)], SIP, NOW) == {}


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
