"""Governed local TradingView publication from a single scanner snapshot."""

import re
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from tier0_sota.live.stage_manifest import (
    compare_scan_and_release_digests,
    resolve_running_code_digest,
)
from tier0_sota.tv.tickets import OVERNIGHT_24X5_LEADERS, _opt_float, resolve_tv_exchange_symbol

HEADINGS = (
    "###01_MACRO_REGIME_BREADTH",
    "###02_CRASH_DEFENSIVE_HEDGES",
    "###03_LIVE_MOVERS_TOP15",
    "###04_DARKPOOL_UNUSUAL_VOL",
    "###05_BIDIRECTIONAL_PAIRS",
    "###06_OVERNIGHT_24X5_LEADERS",
)
MACRO = ("AMEX:SPY", "NASDAQ:QQQ", "AMEX:IWM", "AMEX:RSP", "NASDAQ:SOXX", "CBOE:VIX", "NASDAQ:TLT")
HEDGES = ("AMEX:SOXS", "NASDAQ:SQQQ", "AMEX:SPXS", "AMEX:SDOW")
PAIRS = ("AMEX:SOXL", "AMEX:SOXS", "NASDAQ:TQQQ", "NASDAQ:SQQQ", "AMEX:UPRO", "AMEX:SPXS")
TV_SYMBOL = re.compile(r"[A-Z0-9_]+:[A-Z0-9][A-Z0-9.!_-]*")


def _utc_instant(value: object) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|\+00:00)", value
    ):
        raise ValueError("expected UTC timestamp at microsecond precision or coarser")
    return datetime.fromisoformat(value)


def verified_embedded_ranking(scan: Mapping[str, Any]) -> Mapping[str, Any]:
    """Verify the embedded scanner pair's identity and return the original ranking."""
    ranking = scan.get("grand_market_ranking")
    if (
        scan.get("schema_version") != "tier0.whole-market-movers.v2"
        or not isinstance(ranking, Mapping)
        or ranking.get("schema_version") != "tier0.grand-market-ranking.v1"
    ):
        raise ValueError("expected movers snapshot containing its own ranking")
    if _utc_instant(scan.get("generated_at_utc")) != _utc_instant(ranking.get("generated_at_utc")):
        raise ValueError("embedded ranking belongs to a different scan instant")
    comparison = compare_scan_and_release_digests(scan)
    if not comparison.ok or comparison.scan_code_digest != resolve_running_code_digest():
        raise ValueError("scan digest does not match verified running release")
    return ranking


@dataclass(frozen=True)
class MembershipProjection:
    """Ordered local and cloud sections, with one-based local section numbers."""

    local: tuple[tuple[str, ...], ...]
    projected: tuple[tuple[str, ...], ...]
    memberships: dict[str, tuple[int, ...]]
    disarmed_excluded: int
    unresolved_exchange: int


def project_memberships(
    sections: Sequence[Sequence[str]], *, disarmed: Set[str]
) -> MembershipProjection:
    """Project resolved display symbols in governed order, applying scanner exclusions."""
    if len(sections) != 6:
        raise ValueError("expected six governed sections")
    local = []
    projected = []
    memberships: dict[str, list[int]] = {}
    excluded = unresolved = 0
    for number, section in enumerate(sections, start=1):
        members = []
        first = []
        for symbol in dict.fromkeys(section):
            ticker = symbol.rsplit(":", 1)[-1]
            if ticker in disarmed or symbol in disarmed:
                excluded += 1
                continue
            if len(symbol) > 40 or not TV_SYMBOL.fullmatch(symbol):
                unresolved += 1
                continue
            if number == 3 and len(members) == 15:
                continue
            members.append(symbol)
            if symbol not in memberships:
                memberships[symbol] = []
                first.append(symbol)
            memberships[symbol].append(number)
        local.append(tuple(members))
        projected.append(tuple(first))
    return MembershipProjection(
        tuple(local),
        tuple(projected),
        {s: tuple(numbers) for s, numbers in memberships.items()},
        excluded,
        unresolved,
    )


def darkpool_unusual_volume(row: Mapping[str, Any]) -> bool:
    """Mirror the display predicate in tickets.render_tv_watchlist (lines 3685–3707)."""
    relative = row.get("rvol")
    if relative is None:
        relative = row.get("rvol_normalized")
    return (
        (_opt_float(row.get("darkpool_trf_ratio"), min_val=0) or 0) >= 0.35
        or row.get("unusual_volume_buildup") is True
        or str(row.get("watch_tier") or "").strip().upper() == "UV_DARKPOOL_BUILDUP"
        or (_opt_float(relative, min_val=0) or 0) >= 2.0
        or (_opt_float(row.get("hidden_volume_ratio"), min_val=0) or 0) >= 1.15
    )


def build_sections(
    meta_rows: Sequence[Mapping[str, Any]],
    darkpool_symbols: Sequence[str],
    *,
    disarmed: Set[str],
    source_available: bool,
) -> MembershipProjection:
    """Use ranked Meta-Trend rows and same-scan, identity-checked section four candidates."""
    eligible = sorted(
        (row for row in meta_rows if source_available and row["eligible"] is True),
        key=lambda row: (row["grand_rank"] is None, row["grand_rank"]),
    )
    live = tuple(row["tv_symbol"] or row["symbol"] for row in eligible)
    overnight = tuple(resolve_tv_exchange_symbol(sym) for sym in OVERNIGHT_24X5_LEADERS)
    return project_memberships(
        (MACRO, HEDGES, live, darkpool_symbols if source_available else (), PAIRS, overnight),
        disarmed=disarmed,
    )


def render_watchlist(projection: MembershipProjection) -> bytes:
    lines = [
        line
        for header, members in zip(HEADINGS, projection.local, strict=True)
        for line in (header, *members)
    ]
    return ("\n".join(lines) + "\n").encode("ascii")
