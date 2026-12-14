"""Invented inputs matching the scanner and terminal publishers. No host data."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from tier0_sota.live.ranking_contract import WHOLE_MARKET_MOVERS_SCHEMA, build_scan_id
from tier0_sota.live.terminal_feed_store import TERMINAL_FEED_MANIFEST_SCHEMA
from tier0_sota.openbb_backend import display_store, movers

DIGEST = "c" * 64
NOW = datetime(2026, 12, 14, 2, 3, 5, tzinfo=UTC)
type Row = dict[str, Any]


def isolate(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    """Keep legacy WebSocket race tests independent of the host's trading session."""
    monkeypatch.setattr(display_store, "DISPLAY_ROOT", root / "noesis-openbb")
    monkeypatch.delenv("NOESIS_OPENBB_NASDAQTRADED_SHA256", raising=False)
    monkeypatch.setattr(
        movers, "current_feed", lambda _: {"session": "RTH", "feed_source": "alpaca_sip"}
    )


def scanner(rows: list[Row], stamp: str, feed: str = "sip") -> Row:
    return {
        "schema_version": WHOLE_MARKET_MOVERS_SCHEMA,
        "generated_at_utc": stamp,
        "market_data_feed": feed,
        "scan_code_digest": DIGEST,
        "feed_sources": [f"alpaca_{feed}"],
        "full_market_sweep_summary": {"enabled": True, "universe_scanned": 11},
        "entries": [],
        "full_market_top_movers": [r | {"scan_code_digest": DIGEST} for r in rows],
        **{pool: [] for pool in movers.ALERT_SETS},
    }


def terminal(symbols: list[str], stamp: str, feed: str = "sip", session: str = "RTH") -> Row:
    return {
        "schema_version": TERMINAL_FEED_MANIFEST_SCHEMA,
        "read_only": True,
        "live_execution_enabled": False,
        "published_at_utc": stamp,
        "session": session,
        "status": "SUPERVISING",
        "subscribed_symbols": symbols,
        "feed_last_event_utc": {feed: stamp},
        "symbols": {
            symbol: {
                "symbol": symbol,
                "feed": feed,
                "subscribed": True,
                "last_trade_utc": stamp,
                "last_quote_utc": stamp,
                "last_bar_utc": stamp,
            }
            for symbol in symbols
        },
    }


def candidate(symbol: str, stamp: str, price: float = 11.0, prior: float = 10.0) -> Row:
    close = "2026-12-11T21:00:00+00:00"
    return {
        "symbol": symbol,
        "last_price": price,
        "prior_close": prior,
        "stage": "EARLY_STAGE_WATCH",
        "scan_code_digest": DIGEST,
        "mtf_bar_slots": {
            "1D": {
                "prior_session_evidence": {
                    "prior_bar_state": "CLOSED",
                    "prior_close_utc": close,
                    "prior_close": prior,
                    "prior_session_date": "2026-12-11",
                    "split_factor": 1.0,
                    "split_adjusted": False,
                    "prior_close_fallback_used": False,
                },
                "producer_finality": {
                    "symbol": symbol,
                    "interval": "1D",
                    "attested": True,
                    "scan_id": build_scan_id(stamp, DIGEST),
                    "prior_close_utc": close,
                    "source_ref": "invented",
                    "finality_source": "alpaca_snapshot_previous_daily_bar",
                },
            }
        },
    }


def minute(symbol: str, offset: int, close: float, *, now: datetime = NOW) -> Row:
    end = now.replace(second=0, microsecond=0) - timedelta(minutes=offset)
    start = end - timedelta(minutes=1)
    return {
        "symbol": symbol,
        "feed": "sip",
        "bar_open_utc": start.isoformat(),
        "bar_close_utc": end.isoformat(),
        "bucket_start_ns": int(start.timestamp()) * 10**9,
        "is_updated": False,
        "finality_source": "alpaca_stream_closed_bar",
        "open": close,
        "high": close,
        "low": close,
        "close": close,
        "trade_count": 2,
        "volume": 10,
        "vwap": close,
    }
