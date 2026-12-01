"""Pinned two-minute AAPL SIP replay for the offline Nautilus sandbox pilot."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise

import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.common import Clock
from nautilus_trader.live import ClientCache, DataClientConfig, InstrumentProvider, SubscribeBars
from nautilus_trader.live.clients import DataClientFactory, MarketDataClient

from tier0_sota.discovery import df_to_equity_and_bars, get_xnys_calendar
from tier0_sota.provenance import compute_canonical_sha256

# Pre-wall lake, alpaca-sip/raw/bars-1min/2026-10-05, AAPL 09:34–09:36 ET.
# t_ns is the start of each bar. The repo wrangler publishes at the close.
RECORDED_BARS = b"""symbol,t_ns,o,h,l,c,v
AAPL,1791207240000000000,335.3,336.21,335.28,336.0736,242887
AAPL,1791207300000000000,336.11,336.11,335.0,335.05,180755
"""
FEED_SHA256 = "ecfeef4208f70e16bd476a073d526c4b705ef3d481553ea4e2189d9254ce09bc"


@dataclass(frozen=True)
class RecordedFeed:
    instrument: nm.Equity
    bar_type: nm.BarType
    bars: tuple[nm.Bar, ...]
    digest: str
    trading_date: str

    @property
    def price_chronology(self) -> dict[str, object]:
        timestamps = [bar.ts_event for bar in self.bars]
        return {
            "first_ts_ns": timestamps[0],
            "last_ts_ns": timestamps[-1],
            "timestamps_ns": timestamps,
            "timestamps_sha256": compute_canonical_sha256(timestamps),
            "strictly_increasing": True,
        }

    @classmethod
    def load(cls) -> RecordedFeed:
        digest = hashlib.sha256(RECORDED_BARS).hexdigest()
        if digest != FEED_SHA256:
            raise ValueError("Recorded AAPL fixture SHA-256 mismatch")
        rows = pl.read_csv(RECORDED_BARS)
        symbol = rows["symbol"].unique().item()
        instrument, bar_type, bars, _ = df_to_equity_and_bars(rows, symbol)
        if not bars or any(a.ts_event >= b.ts_event for a, b in pairwise(bars)):
            raise ValueError("Recorded bar close times must increase strictly")
        calendar = get_xnys_calendar()
        sessions = {
            calendar.minute_to_session(
                datetime.fromtimestamp(bar.ts_event // 10**9, UTC), direction="none"
            ).date()
            for bar in bars
        }
        if len(sessions) != 1:
            raise ValueError("Recorded bars must belong to one exchange session")
        return cls(instrument, bar_type, tuple(bars), digest, sessions.pop().isoformat())


class ReplayConfig(DataClientConfig):
    """Per-node playback barrier between entry and the recorded stop crossing."""

    def __init__(self, *, feed: RecordedFeed) -> None:
        self.feed = feed
        self.stop_accepted = asyncio.Event()


class RecordedBarClient(MarketDataClient):
    def __init__(self, *, name: str, config: ReplayConfig, cache: ClientCache, clock: Clock):
        provider = InstrumentProvider()
        provider.add(config.feed.instrument)
        super().__init__(
            name=name,
            config=config,
            cache=cache,
            clock=clock,
            venue=config.feed.instrument.id.venue,
            instrument_provider=provider,
        )
        self.replay = config
        self.feed_clock = Clock.new_test()

    async def _connect(self) -> None:
        if self.instrument_provider is None:
            raise RuntimeError("Missing recorded instrument provider")
        for instrument in self.instrument_provider.list_all():
            self._handle_instrument(instrument)

    async def _subscribe_bars(self, command: SubscribeBars) -> None:
        if command.bar_types != [self.replay.feed.bar_type]:
            raise ValueError(f"Unknown recorded bar subscription: {command.bar_types}")
        for index, bar in enumerate(self.replay.feed.bars):
            if index == 1:
                # Do not dispatch the crossing until the exchange has acknowledged the stop.
                await self.replay.stop_accepted.wait()
            if bar.ts_event <= self.feed_clock.timestamp_ns():
                raise ValueError("Recorded feed clock must advance on each bar")
            self.feed_clock.set_time(bar.ts_event)
            self._handle_data(bar)

    async def _disconnect(self) -> None:
        # The upstream client runtime owns and cancels outstanding subscription tasks.
        pass


class RecordedBarFactory(DataClientFactory):
    @staticmethod
    def create(*, name: str, config: DataClientConfig, cache: ClientCache, clock: Clock):
        if not isinstance(config, ReplayConfig):
            raise TypeError("Expected offline ReplayConfig")
        return RecordedBarClient(name=name, config=config, cache=cache, clock=clock)
