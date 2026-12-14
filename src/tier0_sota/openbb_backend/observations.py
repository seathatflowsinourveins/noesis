"""Market observations for the read-only grid. No stream client or subscription.

A provider submission timestamp isn't proof of execution time. The terminal snapshot
contains closed bars and trade clocks, but no individual executions or sale conditions.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from alpaca.data.enums import DataFeed
from alpaca.data.models import Bar, Quote, Trade, TradeCancel, TradeCorrection, TradingStatus

from tier0_sota.live.terminal_feed_store import ALLOWED_INTRADAY_FINALITY_SOURCES
from tier0_sota.terminal.manifest import evaluate_feed_clock_freshness, parse_utc_instant_strict

NA = "UNAVAILABLE"


def number(value: Any) -> float | None:
    if type(value) in (int, float) and math.isfinite(value):
        return float(value)
    return None


def move(last: Any, reference: Any) -> float | str:
    price, base = number(last), number(reference)
    if price is None or base is None or price <= 0 or base <= 0:
        return NA
    result = (price / base - 1) * 100
    return round(result, 4) if math.isfinite(result) else NA


@dataclass(frozen=True)
class Observation:
    """Preserve independent clocks, feed and original/revised outcomes in receipt order."""

    event: Trade | TradeCancel | TradeCorrection | TradingStatus | Bar | Quote
    feed: DataFeed
    received: datetime
    executed: datetime | None = None
    revision: int = 0
    quote_quality: str = "UNKNOWN"

    @property
    def source_delay_s(self) -> float | None:
        if self.executed is None:
            return None
        return (self.received - self.executed).total_seconds()

    @property
    def lineage(self) -> tuple[Any, ...]:
        event = self.event
        match event:
            case TradeCorrection():
                key = event.original_id
            case Trade() | TradeCancel():
                key = event.id
            case _:
                key = event.timestamp
        return event.symbol, getattr(event, "exchange", None), key

    def price_eligible(self, *, daily: bool = False) -> bool:
        """Conservative subset of Alpaca's stock bar conditions. U contributes volume only."""
        event = self.event
        if (
            self.feed != DataFeed.SIP
            or not isinstance(event, Trade)
            or event.tape not in {"A", "B", "C"}
        ):
            return False
        conditions = event.conditions
        if not conditions:
            return False
        allowed = {"@", " "} if daily else {"@", " ", "T"}
        if event.tape == "C":
            allowed.add("B")
        return set(conditions) <= allowed


def first_observations(events: Sequence[Observation]) -> dict[str, str]:
    """Label one symbol's supplied receipts. Neither a snapshot nor a bar proves a first."""
    fields = {
        f"first_{kind}_{key}": "UNKNOWN"
        for kind in ("observed_print", "eligible_print", "valid_quote")
        for key in ("utc", "source")
    }
    fields["quote_quality"] = "UNKNOWN"

    def record(kind: str, obs: Observation) -> None:
        if fields[f"first_{kind}_utc"] == "UNKNOWN":
            fields[f"first_{kind}_utc"] = obs.received.isoformat()
            fields[f"first_{kind}_source"] = obs.feed.value

    for obs in sorted(events, key=lambda entry: entry.received):
        event = obs.event
        if isinstance(event, Trade):
            record("observed_print", obs)
            if obs.price_eligible() and obs.executed is not None and obs.executed <= obs.received:
                record("eligible_print", obs)
        elif isinstance(event, Quote):
            if obs.quote_quality == "INDICATIVE" and fields["quote_quality"] == "UNKNOWN":
                fields["quote_quality"] = "indicative only"
            if (
                obs.quote_quality == "EXECUTION_QUALITY"
                and obs.feed == DataFeed.SIP
                and 0 < event.bid_price <= event.ask_price
                and event.ask_size > 0
                and event.bid_size > 0
            ):
                record("valid_quote", obs)
                fields["quote_quality"] = "EXECUTION_QUALITY"
    return fields


def outcomes(events: Sequence[Observation]) -> list[Observation]:
    """Deduplicate identical receipts without collapsing IDs at datetime precision."""
    result: list[Observation] = []
    seen: set[tuple[Any, ...]] = set()
    for obs in events:
        event = obs.event
        identity = (obs.feed, obs.revision, type(event), event.model_dump_json())
        if identity not in seen:
            result.append(obs)
            seen.add(identity)
    return result


def seconds_moves(events: Sequence[Observation], feed: DataFeed, now: datetime) -> dict[str, float]:
    """Five-second velocity requires two distinct executions on the same current feed.

    The manifest has no trade tape. Never infer these from scan or publication times.
    A correction, cancel or ambiguous cross-feed match withdraws the original.
    """
    if feed not in (DataFeed.SIP, DataFeed.BOATS):
        return {}
    unique = outcomes(events)
    counts = Counter(
        obs.lineage
        for obs in unique
        if isinstance(obs.event, (Trade, TradeCancel, TradeCorrection))
    )
    prices: dict[str, dict[datetime, float]] = {}
    halted: set[str] = set()
    for obs in unique:
        event = obs.event
        if isinstance(event, TradingStatus) and event.status_code in {"H", "P", "Q", "M", "D"}:
            halted.add(event.symbol)
        if (
            obs.feed != feed
            or not isinstance(event, Trade)
            or event.id is None
            or event.exchange is None
            or obs.executed is None
            or obs.revision
            or counts[obs.lineage] != 1
            or not obs.price_eligible()
            or not obs.executed <= obs.received <= now
            or evaluate_feed_clock_freshness(obs.executed, now)[0] != "CURRENT"
        ):
            continue
        prices.setdefault(event.symbol, {})[obs.executed] = event.price
    start = now - timedelta(seconds=5)
    return {
        symbol: delta
        for symbol, series in prices.items()
        if symbol not in halted
        and isinstance(delta := move(series.get(now), series.get(start)), float)
    }


def exact_minutes(
    record: Mapping[str, Any], feed: DataFeed, now: datetime, window_start: datetime | None
) -> dict[str, float | str]:
    """Require a full run of consecutive, provider-closed, non-revising 1m observations."""
    end = now.replace(second=0, microsecond=0)
    closed = record.get("closed_bars", {}).get("1m", [])
    revising = record.get("revising_buckets", {}).get("1m", [])
    blocked = {r["bucket_start_ns"] for r in revising}
    blocked.update(
        bar["bucket_start_ns"]
        for bar in closed
        if bar.get("symbol") == record["symbol"]
        and bar.get("feed") == feed.value
        and (bar.get("is_updated") or (number(bar.get("revision_count")) or 0) > 0)
    )
    prices: dict[datetime, float | None] = {}
    for raw in closed:
        if (
            raw.get("symbol") != record["symbol"]
            or raw.get("feed") != feed.value
            or raw.get("finality_source") not in ALLOWED_INTRADAY_FINALITY_SOURCES
            or raw.get("is_updated") is not False
            or raw.get("is_trade_synthesized")
            or raw.get("bucket_start_ns") in blocked
        ):
            continue
        stamp = parse_utc_instant_strict(raw.get("bar_open_utc"))
        close = parse_utc_instant_strict(raw.get("bar_close_utc"))
        if (
            not stamp
            or not close
            or (window_start and stamp < window_start)
            or stamp.second
            or stamp.microsecond
            or close != stamp + timedelta(minutes=1)
            or close > end
            or raw.get("bucket_start_ns") != int(stamp.timestamp()) * 1_000_000_000
        ):
            continue
        bar = Bar(
            record["symbol"],
            {
                "t": stamp,
                "o": raw["open"],
                "h": raw["high"],
                "l": raw["low"],
                "c": raw["close"],
                "v": raw["volume"],
                "n": raw.get("trade_count"),
                "vw": raw.get("vwap"),
            },
        )
        if close in prices or not (bar.trade_count and bar.trade_count > 0 and bar.volume > 0):
            prices[close] = None
        else:
            prices[close] = number(bar.close)
    result: dict[str, float | str] = {"minute_end_utc": end.isoformat() if prices.get(end) else NA}
    for minutes in (1, 5, 15):
        window = [prices.get(end - timedelta(minutes=i)) for i in range(minutes + 1)]
        result[f"move_{minutes}m_pct"] = move(window[0], window[-1]) if all(window) else NA
    pair = {int((end - timedelta(minutes=i)).timestamp()) * 10**9 for i in (1, 2)}
    result["minute_outcome"] = (
        "REVISED" if pair & blocked else "MISSING" if result["move_1m_pct"] == NA else "ORIGINAL"
    )
    return result


def coverage(queried: set[str], loaded: set[str], *, continuation: bool, capped: bool) -> str:
    """A watched subset can prove its own coverage only with explicit pagination evidence."""
    if not queried or capped or continuation or not queried <= loaded:
        return "PARTIAL"
    return "WATCHED ONLY"


def denominators(queried: int, loaded: int, eligible: int, ranked: int) -> dict[str, int]:
    if not 0 <= ranked <= eligible <= loaded <= queried:
        raise ValueError("invalid watched denominators")
    return {"queried": queried, "loaded": loaded, "eligible": eligible, "ranked": ranked}
