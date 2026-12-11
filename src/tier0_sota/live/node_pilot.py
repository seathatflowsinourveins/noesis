"""Run the recorded entry and protective stop on a backtest and an offline sandbox node."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

import polars as pl
from nautilus_trader import model as nm
from nautilus_trader.adapters.sandbox import (
    SandboxExecutionClientConfig,
    SandboxExecutionClientFactory,
)
from nautilus_trader.backtest import BacktestEngine, BacktestEngineConfig
from nautilus_trader.common import Cache, Environment, LoggerConfig, LogLevel
from nautilus_trader.live import LiveNode, NodeState
from nautilus_trader.trading import Strategy

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import risk, sizing
from tier0_sota.engine import build_sota_venue_config
from tier0_sota.live import scanner, stage_manifest
from tier0_sota.live.compounding_feedback import atomic_write_json, atomic_write_text
from tier0_sota.live.node_data import RecordedBarFactory, RecordedFeed, ReplayConfig
from tier0_sota.provenance import compute_canonical_sha256

DEFAULT_RECEIPT_DIR = disc.DEFAULT_DATA_ROOT / "manifests" / "node_pilot"
DEFAULT_SIP_LAKE_ROOT = disc.DEFAULT_MARKET_DATA_ROOT / "alpaca-sip" / "raw" / "bars-1min"
PREWALL_CUTOFF_DATE: date = conv.PREWALL_CUTOFF_DATE
PREWALL_CUTOFF_ISO: str = conv.PREWALL_CUTOFF_ISO
PREWALL_CUTOFF_UTC_NS: int = conv.PREWALL_CUTOFF_UTC_NS
SIM_E2E_REPLAY_SCHEMA_VERSION = "tier0.sim-e2e-lake-bar-replay.v1"
_REQUIRED_BAR_COLUMNS: tuple[str, ...] = ("symbol", "t_ns", "o", "h", "l", "c", "v")
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_NY_TZ = ZoneInfo("America/New_York")
_LOGGING = LoggerConfig(stdout_level=LogLevel.ERROR)
_DATA_ID = nm.ClientId("RECORDED")


def _sandbox_settings() -> SandboxExecutionClientConfig:
    # Four bps per side is engine.build_sandbox_live_node's maker/taker schedule.
    venue = build_sota_venue_config(cost_bps_per_side=Decimal("4"))
    return SandboxExecutionClientConfig(
        venue=nm.Venue(venue.name),
        starting_balances=[nm.Money.from_str(x) for x in venue.starting_balances],
        base_currency=venue.base_currency,
        oms_type=venue.oms_type,
        account_type=venue.account_type,
        fee_model=venue.fee_model,
        support_contingent_orders=venue.support_contingent_orders,
        use_reduce_only=venue.use_reduce_only,
    )


def client_settings(config: SandboxExecutionClientConfig) -> dict[str, object]:
    return {
        "venue": str(config.venue),
        "oms_type": str(config.oms_type),
        "account_type": str(config.account_type),
        "use_reduce_only": config.use_reduce_only,
        "support_contingent_orders": config.support_contingent_orders,
        "base_currency": str(config.base_currency),
        "starting_balances": [str(money) for money in config.starting_balances],
        "fee_model": str(config.fee_model),
    }


class PilotStrategy(Strategy):
    """Buy the recorded up bar, protect at its low and exit on the crossing."""

    def __init__(self, config: RecordedFeed | ReplayConfig) -> None:
        super().__init__()
        self.feed = config.feed if isinstance(config, ReplayConfig) else config
        self.replay = config if isinstance(config, ReplayConfig) else None
        self.stop_id: nm.ClientOrderId | None = None

    def on_start(self) -> None:
        self.subscribe_bars(self.feed.bar_type)

    def on_bar(self, bar: nm.Bar) -> None:
        if bar.ts_event == self.feed.bars[0].ts_event and bar.close.raw > bar.open.raw:
            self.submit_order(
                self.order_factory.market(
                    self.feed.instrument.id, nm.OrderSide.BUY, nm.Quantity.from_int(1)
                )
            )

    def on_position_opened(self, event: nm.PositionOpened) -> None:
        order = self.order_factory.stop_market(
            event.instrument_id,
            nm.OrderSide.SELL,
            event.quantity,
            self.feed.bars[0].low,
            trigger_type=nm.TriggerType.LAST_PRICE,
        )
        self.stop_id = order.client_order_id
        self.submit_order(order)

    def on_order_accepted(self, event: nm.OrderAccepted) -> None:
        if self.replay is not None and event.client_order_id == self.stop_id:
            self.replay.stop_accepted.set()

    def on_position_closed(self, event: nm.PositionClosed) -> None:
        if self.replay is not None:
            self.shutdown_system("Recorded position closed")


def build_sandbox_pilot_node(
    data_cfg: RecordedFeed,
    *,
    settings: SandboxExecutionClientConfig | None = None,
) -> LiveNode:
    replay = ReplayConfig(feed=data_cfg)
    settings = settings or _sandbox_settings()
    node = (
        LiveNode.builder("node-pilot", nm.TraderId("PILOT-001"), Environment.SANDBOX)
        .with_logging(_LOGGING)
        .with_reconciliation(False)
        .with_timeout_connection(3)
        .with_timeout_portfolio(3)
        .with_timeout_disconnection_secs(2)
        .with_delay_post_stop_secs(0)
        .with_delay_shutdown_secs(0)
        .add_data_client(str(_DATA_ID), RecordedBarFactory, replay)
        .add_simulated_exec_client(str(settings.venue), SandboxExecutionClientFactory(), settings)
        .build()
    )
    node.add_strategy(PilotStrategy(replay))
    return node


def _trace(cache: Cache) -> dict[str, Any]:
    positions = cache.positions()
    if len(positions) != 1 or not positions[0].is_closed:
        raise ValueError(f"Expected one complete recorded position, got {positions}")
    position = positions[0]
    fills = []
    transitions = []
    for event in position.events():
        order = cache.order(event.client_order_id)
        if order is None:
            raise ValueError(f"Missing cached order for fill {event.trade_id}")
        stop = getattr(order, "trigger_price", None)
        fills.append(
            {
                "side": str(event.order_side),
                "quantity": str(event.last_qty),
                "order_type": str(event.order_type),
                "stop_price": str(stop) if stop else None,
                "fill_price": str(event.last_px),
            }
        )
        if stop:
            transitions.extend(
                {
                    "position_id": str(position.id),
                    "order_id": str(event.client_order_id),
                    "event": type(change).__name__,
                    "ts_event_ns": change.ts_event,
                    "stop_price": str(stop),
                    "quantity": str(order.quantity),
                }
                for change in order.events()
            )
    if [f["side"] for f in fills] != ["BUY", "SELL"] or len(cache.orders()) != len(fills):
        raise ValueError("Expected exactly the recorded entry and protective exit")
    accepted = [t["ts_event_ns"] for t in transitions if t["event"] == "OrderAccepted"]
    if len(accepted) != 1 or not position.ts_opened <= accepted[0] <= position.ts_closed:
        raise ValueError("Missing or out-of-sequence protective acceptance")
    return {
        "fills": fills,
        "protective_transitions": transitions,
        "position_intervals": [
            {
                "position_id": str(position.id),
                "opened_ns": position.ts_opened,
                "closed_ns": position.ts_closed,
                "quantity": str(position.peak_qty),
                "stop_accepted_ns": accepted[0],
            }
        ],
    }


def backtest_reference(feed: RecordedFeed) -> list[dict[str, Any]]:
    config = build_sota_venue_config(cost_bps_per_side=Decimal("4"))
    engine = BacktestEngine(BacktestEngineConfig(logging=_LOGGING, run_analysis=False))
    try:
        engine.add_venue(
            nm.Venue(config.name),
            config.oms_type,
            config.account_type,
            [nm.Money.from_str(s) for s in config.starting_balances],
            base_currency=config.base_currency,
            fee_model=config.fee_model,
            use_reduce_only=config.use_reduce_only,
            support_contingent_orders=config.support_contingent_orders,
        )
        engine.add_instrument(feed.instrument)
        engine.add_data(feed.bars, client_id=_DATA_ID)
        engine.add_strategy(PilotStrategy(feed))
        engine.run()
        return _trace(engine.cache)["fills"]
    finally:
        engine.dispose()


async def run_sandbox(feed: RecordedFeed) -> dict[str, Any]:
    settings = _sandbox_settings()
    node = build_sandbox_pilot_node(feed, settings=settings)
    cache, handle = node.cache, node.handle()
    try:
        async with asyncio.timeout(12):
            await node.run_async()
        if handle.state != NodeState.STOPPED:
            raise RuntimeError(f"Sandbox stopped in {handle.state}")
        observed = cache.bars(feed.bar_type) or []  # Nautilus cache is newest first.
        if tuple(reversed(observed)) != feed.bars:
            raise ValueError("Sandbox bar history differs from the pinned feed")
        return {**_trace(cache), "client_settings": client_settings(settings)}
    finally:
        node.dispose()


def write_session(receipt_dir: Path = DEFAULT_RECEIPT_DIR) -> Path:
    feed = RecordedFeed.load()
    expected = backtest_reference(feed)
    actual = asyncio.run(run_sandbox(feed))
    if expected != actual["fills"]:
        raise ValueError(f"Sandbox fills {actual['fills']} differ from reference {expected}")
    settings = actual["client_settings"]
    run_id = str(uuid4())
    path = receipt_dir / f"{run_id}.json"
    atomic_write_json(
        path,
        {
            "schema_version": "tier0.node-pilot-receipt.v1",
            "sandbox_only": True,
            "live_activation_evidence": False,
            "run_id": run_id,
            "trading_date": feed.trading_date,
            "feed_digest": feed.digest,
            "price_chronology": feed.price_chronology,
            "client_settings": settings,
            "client_settings_digest": compute_canonical_sha256(settings),
            "expected_fills": expected,
            "actual_fills": actual["fills"],
            "actual_protective_transitions": actual["protective_transitions"],
            "measured_position_intervals": actual["position_intervals"],
        },
        allow_nan=False,
        fsync=True,
    )
    return path


def _cutoff_utc_ns(cutoff_date: date) -> int:
    return (
        int(
            datetime(
                cutoff_date.year,
                cutoff_date.month,
                cutoff_date.day,
                23,
                59,
                59,
                tzinfo=UTC,
            ).timestamp()
        )
        * 1_000_000_000
        + 999_999_999
    )


def _validate_prewall_cutoff_iso(prewall_cutoff_iso: str) -> tuple[date, int]:
    try:
        cutoff_date = date.fromisoformat(str(prewall_cutoff_iso).strip())
    except ValueError as exc:
        raise ValueError(f"Invalid prewall_cutoff_iso: {prewall_cutoff_iso!r}") from exc
    if cutoff_date > PREWALL_CUTOFF_DATE:
        raise ValueError(
            f"Post-wall cutoff refused: {cutoff_date.isoformat()} > {PREWALL_CUTOFF_ISO}"
        )
    return cutoff_date, _cutoff_utc_ns(cutoff_date)


REPLAY_TIME_PROVENANCE_ERROR = "lake_bar_replay time provenance inconsistent"


def _utc_iso_from_ns(ts_ns: int) -> str:
    """UTC ISO string for a bar clock, the single source of every recorded ``*_utc`` twin."""
    return datetime.fromtimestamp(int(ts_ns) / 1_000_000_000, UTC).isoformat()


def validate_replay_time_provenance(
    replay: Mapping[str, Any],
    *,
    prewall_cutoff_date: str,
) -> None:
    """Fail closed unless every observed replay endpoint agrees across all its recorded forms.

    Cross-checks each numeric endpoint against its UTC twin, the global last open against the
    per-symbol map, the partition date against the recorded opens, the playback decision clock
    against the per-symbol bar closes, and every sized candidate against its symbol's last bar.
    Raises ``ValueError`` naming the first disagreement. A receipt whose every form was rewritten
    consistently is out of reach here: detecting that needs the bars behind ``bars_sha256``.
    """

    def _fail(reason: str) -> ValueError:
        return ValueError(f"{REPLAY_TIME_PROVENANCE_ERROR}: {reason}")

    def _strict_int(value: Any) -> int | None:
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    bp = replay.get("bar_provenance")
    if not isinstance(bp, Mapping):
        raise _fail("bar_provenance missing")
    try:
        cutoff_day, cutoff_ns = _validate_prewall_cutoff_iso(str(prewall_cutoff_date))
    except ValueError as exc:
        raise _fail("prewall_cutoff_date invalid") from exc
    if (
        bp.get("prewall_cutoff_date") != cutoff_day.isoformat()
        or _strict_int(bp.get("prewall_cutoff_utc_ns")) != cutoff_ns
    ):
        raise _fail("prewall_cutoff_utc_ns disagrees with prewall_cutoff_date")

    first_ns = _strict_int(bp.get("first_bar_open_ns"))
    last_ns = _strict_int(bp.get("last_bar_open_ns"))
    if first_ns is None or last_ns is None or first_ns <= 0 or last_ns < first_ns:
        raise _fail("first_bar_open_ns/last_bar_open_ns are not an ordered integer span")
    if last_ns + disc.BAR_DURATION_NS > cutoff_ns:
        raise _fail("last bar close postdates prewall_cutoff_utc_ns")

    # Numeric vs UTC twins of the global span.
    if bp.get("max_bar_open_utc") != _utc_iso_from_ns(last_ns):
        raise _fail("max_bar_open_utc disagrees with last_bar_open_ns")
    if bp.get("first_bar_open_utc") != _utc_iso_from_ns(first_ns):
        raise _fail("first_bar_open_utc disagrees with first_bar_open_ns")

    # Global last open vs the per-symbol map (which must cover exactly the recorded symbols).
    raw_syms = bp.get("symbols")
    by_sym_raw = bp.get("last_bar_open_ns_by_symbol")
    if (
        not isinstance(raw_syms, list)
        or not raw_syms
        or not all(isinstance(s, str) and s and s == s.strip().upper() for s in raw_syms)
        or len(set(raw_syms)) != len(raw_syms)
        or not isinstance(by_sym_raw, Mapping)
        or set(by_sym_raw) != set(raw_syms)
    ):
        raise _fail("last_bar_open_ns_by_symbol disagrees with symbols")
    by_sym: dict[str, int] = {}
    for sym_key, raw_open in by_sym_raw.items():
        sym_open = _strict_int(raw_open)
        if sym_open is None or sym_open < first_ns:
            raise _fail("last_bar_open_ns disagrees with last_bar_open_ns_by_symbol")
        by_sym[str(sym_key)] = sym_open
    if max(by_sym.values()) != last_ns:
        raise _fail("last_bar_open_ns disagrees with last_bar_open_ns_by_symbol")

    # Partition date vs the Eastern date of the recorded opens (real lake tier only).
    part_raw = bp.get("partition_date")
    if part_raw is not None or bp.get("provenance_tier") == "REAL_PREWALL_SIP_LAKE":
        try:
            part_day = date.fromisoformat(str(part_raw))
        except ValueError as exc:
            raise _fail("partition_date disagrees with recorded bar opens") from exc
        observed_days = {
            datetime.fromtimestamp(ts_val // 1_000_000_000, UTC).astimezone(_NY_TZ).date()
            for ts_val in (first_ns, last_ns, *by_sym.values())
        }
        if observed_days != {part_day} or part_day > cutoff_day:
            raise _fail("partition_date disagrees with recorded bar opens")

    # Playback decision clock vs the earliest per-symbol bar close.
    pb = replay.get("playback_lookup_provenance")
    if not isinstance(pb, Mapping):
        raise _fail("playback_lookup_provenance missing")
    pb_ns = _strict_int(pb.get("as_of_ns"))
    expected_pb_ns = min(min(by_sym.values()) + disc.BAR_DURATION_NS, cutoff_ns)
    if pb_ns is None or pb_ns != expected_pb_ns:
        raise _fail("playback decision disagrees with per-symbol bar close times")
    if pb.get("as_of_utc") != _utc_dt_floor_us(pb_ns).isoformat():
        raise _fail("playback as_of_utc disagrees with as_of_ns")

    # Every sized candidate (lead and non-lead) vs its own symbol's last bar.
    cands = replay.get("sized_candidates")
    if not isinstance(cands, list) or not cands:
        raise _fail("sized_candidates missing")
    seen_syms: set[str] = set()
    for cand in cands:
        if not isinstance(cand, Mapping):
            raise _fail("sized candidate clock disagrees with per-symbol last open")
        c_sym = str(cand.get("symbol") or "")
        c_open = _strict_int(cand.get("last_bar_open_ns"))
        c_as_of = _strict_int(cand.get("as_of_ns"))
        if (
            c_sym not in by_sym
            or c_sym in seen_syms
            or c_open is None
            or c_as_of is None
            or c_open != by_sym[c_sym]
            or c_as_of != c_open + disc.BAR_DURATION_NS
            or c_as_of > cutoff_ns
            or cand.get("as_of_utc") != _utc_iso_from_ns(c_as_of)
        ):
            raise _fail("sized candidate clock disagrees with per-symbol last open")
        seen_syms.add(c_sym)


PROVENANCE_TIER_REAL_LAKE = "REAL_PREWALL_SIP_LAKE"
PROVENANCE_TIER_FIXTURE = "DETERMINISTIC_CI_FIXTURE"
LAKE_CERTIFICATION_ERROR = "lake replay certification inconsistent"
REPLAY_CODE_DIGEST_ERROR = "replay code digest inconsistent"
REPLAY_CODE_DIGEST_UNAVAILABLE = "replay code digest unavailable"
_LAKE_BAR_SOURCE = "sip_parquet_lake"
_FIXTURE_BAR_SOURCES: tuple[str, ...] = ("deterministic_prewall_fixture", "fixture_bars")
_ALL_ZERO_CODE_DIGEST = "0" * 64


def _is_sorted_unique_symbol_list(value: Any) -> bool:
    """True for a non-empty list of non-empty strings in strictly increasing order."""
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(sym, str) and bool(sym) for sym in value)
        and all(left < right for left, right in pairwise(value))
    )


def _lake_evidence_supports_certification(bar_provenance: Mapping[str, Any]) -> bool:
    """Every clause holds for what ``load_prewall_lake_bars`` records on a fully covered load."""
    partition_date = bar_provenance.get("partition_date")
    if not isinstance(partition_date, str) or _DATE_DIR_RE.fullmatch(partition_date) is None:
        return False
    try:
        date.fromisoformat(partition_date)
    except ValueError:
        return False
    partition_path = bar_provenance.get("partition_path")
    if not isinstance(partition_path, str) or not partition_path.endswith(f"/{partition_date}"):
        return False
    file_digests = bar_provenance.get("parquet_files_sha256")
    if (
        not isinstance(file_digests, Mapping)
        or not file_digests
        or not all(
            isinstance(name, str) and bool(name) and stage_manifest.is_valid_sha256_hex(digest)
            for name, digest in file_digests.items()
        )
    ):
        return False
    requested = bar_provenance.get("requested_symbols")
    if not _is_sorted_unique_symbol_list(requested):
        return False
    covered = bar_provenance.get("covered_symbols")
    observed = bar_provenance.get("symbols")
    missing = bar_provenance.get("missing_symbols")
    return (
        isinstance(covered, list)
        and isinstance(observed, list)
        and covered == requested
        and observed == requested
        and isinstance(missing, list)
        and not missing
    )


def derive_lake_replay_certification(bar_provenance: Mapping[str, Any]) -> tuple[str, bool]:
    """The one certification rule: ``(provenance_tier, lake_replay_certified)`` from the evidence.

    The replay writer and the receipt reader both go through this function, so neither can state
    a tier or a flag the evidence in ``bar_provenance`` does not carry.

    * A ``source`` of ``deterministic_prewall_fixture``, ``fixture_bars`` or none is the fixture
      tier and is never certified, whatever any other field says.
    * Only a ``source`` of ``sip_parquet_lake`` is the real tier. It is certified only when
      ``partition_date`` is a ``YYYY-MM-DD`` date, ``partition_path`` ends with that date,
      ``parquet_files_sha256`` is a non-empty mapping of 64-character lowercase hex digests,
      ``requested_symbols`` is a non-empty, sorted, unique list, ``covered_symbols`` equals
      ``symbols`` equals ``requested_symbols`` and ``missing_symbols`` is empty. A missing or
      mistyped field fails its clause; it never raises anything but ``ValueError``.
    * Any other ``source`` is refused with ``ValueError``.

    "Certified" therefore means a consistent, digest-recorded parquet load from the recorded
    partition. It does not say which lake root was read: only the root's directory name is kept.
    """
    source = bar_provenance.get("source")
    if source is None or any(source == name for name in _FIXTURE_BAR_SOURCES):
        return PROVENANCE_TIER_FIXTURE, False
    if source != _LAKE_BAR_SOURCE:
        raise ValueError(
            f"{LAKE_CERTIFICATION_ERROR}: unknown bar_provenance.source {repr(source)[:80]}"
        )
    return PROVENANCE_TIER_REAL_LAKE, _lake_evidence_supports_certification(bar_provenance)


def validate_lake_replay_certification(
    replay: Mapping[str, Any],
    *,
    receipt_tier: Any,
    receipt_certified: Any,
) -> None:
    """Fail closed unless the receipt, the replay and ``bar_provenance`` all carry the derived pair.

    ``bar_provenance`` must name the replayed ``symbols``, and ``provenance_tier`` and
    ``lake_replay_certified`` must be present at all three layers, equal to what
    :func:`derive_lake_replay_certification` derives from the evidence, with the flag a real
    ``bool`` at each layer. A missing key is a disagreement. Runs for every verdict and raises
    only ``ValueError``.

    This attests that a receipt is internally consistent and records the writer's measurements.
    It does not re-hash parquet files, does not identify which lake root was read, and cannot
    detect a receipt whose JSON was rewritten consistently with its digests recomputed: the
    digests are unkeyed.
    """

    def _fail(reason: str) -> ValueError:
        return ValueError(f"{LAKE_CERTIFICATION_ERROR}: {reason}")

    bar_provenance = replay.get("bar_provenance")
    if not isinstance(bar_provenance, Mapping):
        raise _fail("bar_provenance missing")
    if not _is_sorted_unique_symbol_list(bar_provenance.get("symbols")):
        raise _fail("bar_provenance.symbols is not a sorted list of the replayed symbols")
    tier, certified = derive_lake_replay_certification(bar_provenance)
    for layer, layer_tier in (
        ("receipt", receipt_tier),
        ("lake_bar_replay", replay.get("provenance_tier")),
        ("bar_provenance", bar_provenance.get("provenance_tier")),
    ):
        if not isinstance(layer_tier, str) or layer_tier != tier:
            raise _fail(f"{layer}.provenance_tier is not the tier its evidence derives ({tier})")
    for layer, layer_flag in (
        ("receipt", receipt_certified),
        ("lake_bar_replay", replay.get("lake_replay_certified")),
        ("bar_provenance", bar_provenance.get("lake_replay_certified")),
    ):
        if not isinstance(layer_flag, bool) or layer_flag is not certified:
            raise _fail(
                f"{layer}.lake_replay_certified is not the boolean its evidence derives "
                f"({certified})"
            )


def _legacy_placeholder_code_digest() -> str:
    """The value the removed fallback recorded when source hashing failed: never a measurement."""
    return compute_canonical_sha256(
        {
            "scanner_file": Path(scanner.__file__).name,
            "sizing_version": sizing.SIZER_VERSION,
            "tier_map_version": sizing.TIER_MAP_VERSION,
        }
    )


def _known_unmeasured_code_digests() -> dict[str, str]:
    return {
        _ALL_ZERO_CODE_DIGEST: "all-zero",
        _legacy_placeholder_code_digest(): "the removed fallback placeholder",
    }


def replay_code_digests_match(scan_code_digest: Any, release_code_digest: Any) -> bool:
    """True only when both digests are valid 64-character lowercase hex and equal."""
    return (
        stage_manifest.is_valid_sha256_hex(scan_code_digest)
        and stage_manifest.is_valid_sha256_hex(release_code_digest)
        and scan_code_digest == release_code_digest
    )


def validate_replay_code_digests(replay: Mapping[str, Any], *, require_match: bool) -> None:
    """Fail closed unless ``scan_release_digest_match`` is what the two recorded digests derive.

    The flag must be a real ``bool`` equal to :func:`replay_code_digests_match` for every
    verdict; a missing flag is a disagreement. A digest that is a known non-measurement (all
    zero, or the placeholder the removed fallback recorded) is refused. ``require_match`` is set
    for a PASS or certified receipt, which needs the match to be true. Raises only ``ValueError``.

    ``scan_code_digest`` and ``release_code_digest`` are one measurement of the running source
    tree recorded twice, not a comparison with a separately published release. Read-back cannot
    re-measure that tree; it only refuses a record that contradicts itself.
    """

    def _fail(reason: str) -> ValueError:
        return ValueError(f"{REPLAY_CODE_DIGEST_ERROR}: {reason}")

    scan_digest = replay.get("scan_code_digest")
    release_digest = replay.get("release_code_digest")
    flag = replay.get("scan_release_digest_match")
    derived = replay_code_digests_match(scan_digest, release_digest)
    if not isinstance(flag, bool) or flag is not derived:
        raise _fail(
            "scan_release_digest_match is missing or disagrees with "
            "scan_code_digest/release_code_digest"
        )
    unmeasured = _known_unmeasured_code_digests()
    for field, value in (
        ("scan_code_digest", scan_digest),
        ("release_code_digest", release_digest),
    ):
        if isinstance(value, str) and value in unmeasured:
            raise _fail(f"{field} is a known non-measurement ({unmeasured[value]})")
    if require_match and not derived:
        raise _fail("a PASS or certified receipt needs two equal, measured code digests")


def discard_previous_receipt(output_path: Path) -> None:
    """Remove an earlier receipt and its ``.sha256`` so a run that aborts leaves neither behind.

    A run owns its output path from its first statement: whatever an earlier run published
    there can never be read back as the result of this one.
    """
    out = Path(output_path)
    out.unlink(missing_ok=True)
    out.with_name(f"{out.name}.sha256").unlink(missing_ok=True)


def enforce_prewall_bars(
    bars: pl.DataFrame,
    *,
    prewall_cutoff_iso: str = PREWALL_CUTOFF_ISO,
) -> dict[str, Any]:
    """Fail-closed pre-wall bar wall check (<= 2026-10-15) and canonical digest."""
    cutoff_date, cutoff_ns = _validate_prewall_cutoff_iso(prewall_cutoff_iso)
    if bars.is_empty():
        raise ValueError("Pre-wall replay bars must be non-empty")
    missing = [col for col in _REQUIRED_BAR_COLUMNS if col not in bars.columns]
    if missing:
        raise ValueError(f"Pre-wall replay bars missing required columns: {missing}")

    for col in _REQUIRED_BAR_COLUMNS:
        if bars[col].null_count() > 0:
            raise ValueError(f"Pre-wall replay bars contain nulls in column {col!r}")

    ordered = bars.select(list(_REQUIRED_BAR_COLUMNS)).sort(["symbol", "t_ns"])
    min_ts_raw = ordered["t_ns"].min()
    max_ts_raw = ordered["t_ns"].max()
    if not isinstance(min_ts_raw, int) or not isinstance(max_ts_raw, int):
        raise ValueError(
            f"Non-integer bar timestamps refused: min={min_ts_raw!r}, max={max_ts_raw!r}"
        )
    min_ts = min_ts_raw
    max_ts = max_ts_raw
    max_close_ts = max_ts + disc.BAR_DURATION_NS
    if min_ts <= 0:
        raise ValueError(f"Non-positive bar timestamp refused: {min_ts}")
    if max_ts > cutoff_ns or max_close_ts > cutoff_ns:
        max_iso = datetime.fromtimestamp(max_close_ts / 1_000_000_000, UTC).isoformat()
        raise ValueError(
            f"Post-wall bar timestamp refused: close={max_iso} ({max_close_ts}) > "
            f"{cutoff_date.isoformat()} ({cutoff_ns})"
        )

    for ts_val in (min_ts, max_ts):
        et_date = datetime.fromtimestamp(ts_val / 1_000_000_000, UTC).astimezone(_NY_TZ).date()
        if et_date > cutoff_date:
            raise ValueError(
                f"Post-wall ET bar date refused: {et_date.isoformat()} > {cutoff_date.isoformat()}"
            )
        close_et = (
            datetime.fromtimestamp((ts_val + disc.BAR_DURATION_NS) / 1_000_000_000, UTC)
            .astimezone(_NY_TZ)
            .date()
        )
        if close_et > cutoff_date:
            raise ValueError(
                f"Post-wall ET bar close date refused: {close_et.isoformat()} > "
                f"{cutoff_date.isoformat()}"
            )

    ohlc_ok = ordered.select(
        pl.all_horizontal(
            [
                pl.col(k).cast(pl.Float64).is_finite() & (pl.col(k).cast(pl.Float64) > 0.0)
                for k in ("o", "h", "l", "c")
            ]
        ).all()
        & (ordered["h"].cast(pl.Float64) >= ordered["l"].cast(pl.Float64)).all()
        & (ordered["v"].cast(pl.Float64).is_finite() & (ordered["v"].cast(pl.Float64) >= 0.0)).all()
    ).item()
    if not ohlc_ok:
        raise ValueError("Pre-wall replay bars contain invalid OHLCV values")

    canonical_rows = [
        [
            str(sym).strip().upper(),
            int(t_ns),
            round(float(o), 6),
            round(float(h), 6),
            round(float(lo), 6),
            round(float(c), 6),
            round(float(v), 6),
        ]
        for sym, t_ns, o, h, lo, c, v in ordered.iter_rows()
    ]
    symbols = sorted({row[0] for row in canonical_rows})
    last_bar_open_ns_by_symbol: dict[str, int] = {}
    for row in canonical_rows:
        sym_r = str(row[0])
        ts_r = int(row[1])
        prev_ts = last_bar_open_ns_by_symbol.get(sym_r)
        if prev_ts is None or ts_r > prev_ts:
            last_bar_open_ns_by_symbol[sym_r] = ts_r
    return {
        "prewall_cutoff_date": cutoff_date.isoformat(),
        "prewall_cutoff_utc_ns": cutoff_ns,
        "bars_count": len(canonical_rows),
        "symbols": symbols,
        "first_bar_open_ns": min_ts,
        "last_bar_open_ns": max_ts,
        "last_bar_open_ns_by_symbol": dict(sorted(last_bar_open_ns_by_symbol.items())),
        "first_bar_open_utc": _utc_iso_from_ns(min_ts),
        "max_bar_open_utc": _utc_iso_from_ns(max_ts),
        "zero_postwall_data": True,
        "bars_sha256": compute_canonical_sha256(canonical_rows),
    }


def build_deterministic_prewall_fixture_bars(
    symbols: Sequence[str] = ("NVDA", "AAPL"),
) -> pl.DataFrame:
    """Deterministic strictly pre-wall (2026-10-14..2026-10-15) 1m bars for offline/CI replay."""
    clean_syms = [str(s).strip().upper() for s in symbols if str(s).strip()]
    if not clean_syms:
        clean_syms = ["NVDA", "AAPL"]
    rows: list[dict[str, Any]] = []
    for sym_idx, sym in enumerate(clean_syms):
        base_px = 125.0 + sym_idx * 45.0
        rth_d1 = datetime.fromisoformat("2026-10-14T09:30:00-04:00")
        for idx in range(120):
            ts_ns = int(rth_d1.timestamp() + idx * 60) * 1_000_000_000
            px = base_px + idx * 0.004
            rows.append(
                {
                    "symbol": sym,
                    "t_ns": ts_ns,
                    "o": round(px, 4),
                    "h": round(px + 0.14, 4),
                    "l": round(px - 0.12, 4),
                    "c": round(px + 0.02, 4),
                    "v": 20_000.0,
                }
            )
        pm_d2 = datetime.fromisoformat("2026-10-15T08:00:00-04:00")
        for idx in range(90):
            ts_ns = int(pm_d2.timestamp() + idx * 60) * 1_000_000_000
            if idx < 45:
                px = base_px + 0.50 + idx * 0.01
                vol = 18_000.0
                c_off = 0.02
            elif idx == 45:
                px = base_px + 1.00
                vol = 240_000.0
                c_off = 0.45
            else:
                px = base_px + 1.45 + (idx - 46) * 0.015
                vol = 48_000.0
                c_off = 0.03
            rows.append(
                {
                    "symbol": sym,
                    "t_ns": ts_ns,
                    "o": round(px, 4),
                    "h": round(px + max(0.20, c_off + 0.12), 4),
                    "l": round(px - 0.10, 4),
                    "c": round(px + c_off, 4),
                    "v": vol,
                }
            )
        rth_d2 = datetime.fromisoformat("2026-10-15T09:30:00-04:00")
        for idx in range(90):
            ts_ns = int(rth_d2.timestamp() + idx * 60) * 1_000_000_000
            if idx < 45:
                px = base_px + 2.20 + idx * 0.02
                vol = 45_000.0
                c_off = 0.03
            elif idx == 45:
                px = base_px + 3.10
                vol = 580_000.0
                c_off = 0.65
            else:
                px = base_px + 3.75 + (idx - 46) * 0.01
                vol = 140_000.0
                c_off = 0.02
            rows.append(
                {
                    "symbol": sym,
                    "t_ns": ts_ns,
                    "o": round(px, 4),
                    "h": round(px + max(0.22, c_off + 0.14), 4),
                    "l": round(px - 0.10, 4),
                    "c": round(px + c_off, 4),
                    "v": vol,
                }
            )
    return pl.DataFrame(rows)


def load_prewall_lake_bars(
    *,
    symbols: Sequence[str] = ("NVDA", "AAPL"),
    lake_root: Path | None = None,
    trading_date: str | None = None,
    fixture_bars: pl.DataFrame | None = None,
    prewall_cutoff_iso: str = PREWALL_CUTOFF_ISO,
    require_real_lake: bool = False,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Load strictly pre-wall 1m bars from read-only SIP parquet or deterministic fixture."""
    cutoff_date, _ = _validate_prewall_cutoff_iso(prewall_cutoff_iso)
    clean_syms = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not clean_syms:
        raise ValueError("symbols must be non-empty")

    if fixture_bars is not None:
        if require_real_lake:
            raise ValueError("require_real_lake=True refuses synthetic fixture_bars input")
        prov = enforce_prewall_bars(fixture_bars, prewall_cutoff_iso=prewall_cutoff_iso)
        covered = list(prov["symbols"])
        missing = sorted(set(clean_syms) - set(covered))
        ordered = fixture_bars.select(list(_REQUIRED_BAR_COLUMNS)).sort(["symbol", "t_ns"])
        return ordered, {
            "source": "fixture_bars",
            "provenance_tier": "DETERMINISTIC_CI_FIXTURE",
            "lake_replay_certified": False,
            "partition_date": None,
            "partition_path": None,
            "requested_symbols": clean_syms,
            "covered_symbols": covered,
            "missing_symbols": missing,
            **prov,
        }

    if trading_date is not None:
        req_day = date.fromisoformat(trading_date)
        if req_day > cutoff_date:
            raise ValueError(
                f"Post-wall trading_date refused: {req_day.isoformat()} > {cutoff_date.isoformat()}"
            )

    eff_root = DEFAULT_SIP_LAKE_ROOT if lake_root is None else Path(lake_root)
    if eff_root.is_dir():
        candidates: list[Path] = []
        if trading_date is not None:
            part_dir = eff_root / trading_date
            if not part_dir.is_dir() or part_dir.is_symlink():
                raise FileNotFoundError(f"Pre-wall SIP partition missing or invalid: {part_dir}")
            candidates = [part_dir]
        else:
            for child in eff_root.iterdir():
                if (
                    _DATE_DIR_RE.fullmatch(child.name)
                    and child.is_dir()
                    and not child.is_symlink()
                    and date.fromisoformat(child.name) <= cutoff_date
                ):
                    candidates.append(child)
            candidates.sort(key=lambda p: p.name, reverse=True)

        for part_dir in candidates:
            pq_files = sorted(part_dir.glob("*.parquet"))
            if not pq_files:
                continue
            frames: list[pl.DataFrame] = []
            file_hashes: dict[str, str] = {}
            for pq_path in pq_files:
                if not pq_path.is_file() or pq_path.is_symlink():
                    raise ValueError(f"Non-regular or symlink parquet refused: {pq_path}")
                raw_bytes = pq_path.read_bytes()
                sub = pl.read_parquet(
                    raw_bytes,
                    columns=list(_REQUIRED_BAR_COLUMNS),
                    parallel="none",
                ).filter(pl.col("symbol").is_in(clean_syms))
                if not sub.is_empty():
                    file_hashes[pq_path.name] = hashlib.sha256(raw_bytes).hexdigest()
                    frames.append(sub)
            if frames:
                combined = pl.concat(frames).sort(["symbol", "t_ns"])
                _, cutoff_ns = _validate_prewall_cutoff_iso(prewall_cutoff_iso)
                raw_max_open = combined["t_ns"].max()
                if not isinstance(raw_max_open, int):
                    raise ValueError(f"Non-integer bar open timestamp in {part_dir.name}")
                if raw_max_open > cutoff_ns:
                    raise ValueError(
                        f"Post-wall bar open timestamp in partition {part_dir.name}: "
                        f"{raw_max_open} > {cutoff_ns}"
                    )
                part_day = date.fromisoformat(part_dir.name)
                if trading_date is not None and part_dir.name != trading_date:
                    raise ValueError(
                        f"Requested trading_date {trading_date} disagrees with "
                        f"partition {part_dir.name}"
                    )
                sym_spans = (
                    combined.group_by("symbol")
                    .agg(
                        pl.col("t_ns").min().alias("min_t_ns"),
                        pl.col("t_ns").max().alias("max_t_ns"),
                    )
                    .sort("symbol")
                )
                for span in sym_spans.iter_rows(named=True):
                    min_t = span["min_t_ns"]
                    max_t = span["max_t_ns"]
                    if not isinstance(min_t, int) or not isinstance(max_t, int):
                        raise ValueError(
                            f"Non-integer bar open timestamp for {span['symbol']} "
                            f"in {part_dir.name}"
                        )
                    min_et_day = (
                        datetime.fromtimestamp(min_t / 1_000_000_000, tz=UTC)
                        .astimezone(_NY_TZ)
                        .date()
                    )
                    max_et_day = (
                        datetime.fromtimestamp(max_t / 1_000_000_000, tz=UTC)
                        .astimezone(_NY_TZ)
                        .date()
                    )
                    if min_et_day != part_day or max_et_day != part_day:
                        raise ValueError(
                            f"SIP partition date mismatch for {span['symbol']} in {part_dir.name}: "
                            f"observed ET dates {min_et_day.isoformat()}..{max_et_day.isoformat()}"
                        )
                if part_dir.name == cutoff_date.isoformat():
                    # Exclude only the 19:59 ET bar whose close lands at 00:00:00Z next day.
                    combined = combined.filter((pl.col("t_ns") + disc.BAR_DURATION_NS) <= cutoff_ns)
                prov = enforce_prewall_bars(combined, prewall_cutoff_iso=prewall_cutoff_iso)
                covered = list(prov["symbols"])
                missing = sorted(set(clean_syms) - set(covered))
                return combined, {
                    "source": "sip_parquet_lake",
                    "provenance_tier": "REAL_PREWALL_SIP_LAKE",
                    "lake_replay_certified": bool(file_hashes and not missing),
                    "partition_date": part_dir.name,
                    "partition_path": f"{eff_root.name}/{part_dir.name}",
                    "requested_symbols": clean_syms,
                    "covered_symbols": covered,
                    "missing_symbols": missing,
                    "parquet_files_sha256": file_hashes,
                    **prov,
                }
        if trading_date is not None:
            raise ValueError(f"No bars found for symbols={clean_syms} in partition {trading_date}")

    if require_real_lake:
        raise FileNotFoundError(
            f"Real pre-wall SIP parquet lake required but unavailable at {eff_root}"
        )

    fallback_df = build_deterministic_prewall_fixture_bars(clean_syms)
    prov = enforce_prewall_bars(fallback_df, prewall_cutoff_iso=prewall_cutoff_iso)
    covered = list(prov["symbols"])
    return fallback_df.sort(["symbol", "t_ns"]), {
        "source": "deterministic_prewall_fixture",
        "provenance_tier": "DETERMINISTIC_CI_FIXTURE",
        "lake_replay_certified": False,
        "partition_date": None,
        "partition_path": None,
        "requested_symbols": clean_syms,
        "covered_symbols": covered,
        "missing_symbols": sorted(set(clean_syms) - set(covered)),
        **prov,
    }


def resolve_replay_code_root() -> Path:
    """The code root ``stage_manifest`` measures for this process, or ``RuntimeError``."""
    try:
        return stage_manifest.resolve_running_code_root()
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"{REPLAY_CODE_DIGEST_UNAVAILABLE}: code root resolution failed "
            f"({type(exc).__name__}: {exc})"
        ) from exc


def _resolve_replay_code_digest() -> str:
    """Measure the running source tree and bind it to the modules that ran, or raise.

    The digest is ``stage_manifest.resolve_running_code_digest`` over the root that
    ``stage_manifest.resolve_running_code_root`` resolves (checkout, frozen release or installed
    package). It is returned only when this module's own file and every loaded ``tier0_sota``
    module resolve inside the measured tree, so a process that imported another checkout cannot
    record this tree's digest. Any failure raises
    ``RuntimeError("replay code digest unavailable: ...")`` naming the measurement that failed;
    there is no fallback value. The binding is by path: bytes edited between import and this
    call are out of its reach.
    """
    code_root = resolve_replay_code_root()
    try:
        digest = stage_manifest.resolve_running_code_digest(code_root)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"{REPLAY_CODE_DIGEST_UNAVAILABLE}: source digest measurement failed "
            f"({type(exc).__name__}: {exc})"
        ) from exc
    if not stage_manifest.is_valid_sha256_hex(digest) or digest in _known_unmeasured_code_digests():
        raise RuntimeError(
            f"{REPLAY_CODE_DIGEST_UNAVAILABLE}: source digest measurement returned no usable digest"
        )

    src_dir = code_root / "src"
    measured_tree = src_dir if src_dir.is_dir() else code_root

    def _inside_measured_tree(origin: Any) -> bool:
        if not isinstance(origin, str) or not origin:
            return False
        try:
            return Path(origin).resolve().is_relative_to(measured_tree)
        except (OSError, ValueError):
            return False

    if not _inside_measured_tree(__file__):
        raise RuntimeError(
            f"{REPLAY_CODE_DIGEST_UNAVAILABLE}: module binding failed: node_pilot ran from "
            f"{__file__}, outside the measured tree {measured_tree}"
        )
    loaded = sorted(
        (
            (name, module)
            for name, module in tuple(sys.modules.items())
            if name == "tier0_sota" or name.startswith("tier0_sota.")
        ),
        key=lambda item: item[0],
    )
    for name, module in loaded:
        if module is None:
            continue
        module_file = getattr(module, "__file__", None)
        # A namespace package has no file; its search path entries stand in for it.
        origins: list[Any] = (
            [module_file] if module_file is not None else list(getattr(module, "__path__", []))
        )
        if not origins or not all(_inside_measured_tree(origin) for origin in origins):
            raise RuntimeError(
                f"{REPLAY_CODE_DIGEST_UNAVAILABLE}: module binding failed: {name} loaded from "
                f"{origins or 'no file'}, outside the measured tree {measured_tree}"
            )
    return digest


def _build_sizer_entry_prices(
    *,
    side: risk.Side,
    session: str,
    close_price: Decimal,
    spread_bps: Decimal,
) -> sizing.EntryPrices:
    half_spread = max(
        Decimal("0.01"),
        (close_price * spread_bps / Decimal("20000")).quantize(Decimal("0.01")),
    )
    bid = risk.quantize_rule_612(max(Decimal("1.00"), close_price - half_spread), side="LONG")
    ask = risk.quantize_rule_612(close_price + half_spread, side="SHORT")
    if bid > ask:
        bid = ask
    profile = eng.get_session_protection_profile(session)
    collar_bps = Decimal(str(profile.limit_collar_bps))
    session_collar_pct = collar_bps / Decimal("10000")
    rth_collar_pct = Decimal(
        str(eng.get_session_protection_profile("RTH").limit_collar_bps)
    ) / Decimal("10000")
    stop_cap_pct = Decimal(str(profile.initial_max_loss_pct)).quantize(Decimal("0.0001"))
    ref = ask if side == "LONG" else bid
    hard = eng.compute_collared_entry_limit_price(ref, side, session_collar_pct)
    first = hard
    stop_candidates = [
        risk.compute_capped_stop_price(px, side, max_loss_pct=stop_cap_pct)
        for px in (first, ref, hard)
    ]
    stop = max(stop_candidates) if side == "LONG" else min(stop_candidates)
    exit_bound = eng.compute_collared_limit_price(
        stop, side, Decimal("3") * sizing.MAX_SUPERVISED_COLLAR
    )
    return sizing.EntryPrices(
        side=side,
        session=session,
        ref=ref,
        bid=bid,
        ask=ask,
        first_limit=first,
        hard_limit=hard,
        rth_collar_pct=rth_collar_pct,
        session_collar_pct=session_collar_pct,
        passive_max_collar_pct=None,
        price_increment=None,
        stop_cap_pct=stop_cap_pct,
        desired_stop=None,
        stop=stop,
        exit_bound=exit_bound,
        collapsed=False,
    )


def _derive_scanner_rows_from_prewall_bars(bars: pl.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grouped = bars.sort(["symbol", "t_ns"]).partition_by("symbol", as_dict=True)
    for (sym_raw,), grp in grouped.items():
        sym = str(sym_raw).strip().upper()
        pb = disc.evaluate_symbol_mtf_volume_playback(grp, symbol=sym)
        first_open = float(grp["o"][0])
        last_close = float(grp["c"][-1])
        last_ts_ns = int(grp["t_ns"][-1])
        change_pct = ((last_close - first_open) / first_open * 100.0) if first_open > 0 else 0.0
        if abs(change_pct) < 0.01:
            change_pct = 0.01 if last_close >= first_open else -0.01
        side = "BUY" if change_pct >= 0.0 else "SELL"

        vols = [float(v) for v in grp["v"].to_list()]
        closes = [float(c) for c in grp["c"].to_list()]
        highs = [float(h) for h in grp["h"].to_list()]
        lows = [float(lo) for lo in grp["l"].to_list()]
        dollar_vol = sum(c * v for c, v in zip(closes, vols, strict=True))
        mean_v = (sum(vols) / len(vols)) if vols else 1.0
        peak_v = max(vols) if vols else 1.0
        recent_n = min(15, len(vols))
        recent_v = sum(vols[-recent_n:]) / max(1, recent_n)
        prior_vols = vols[:-recent_n] if len(vols) > recent_n else vols
        prior_v = (sum(prior_vols) / len(prior_vols)) if prior_vols else mean_v
        var_v = sum((v - mean_v) ** 2 for v in vols) / max(1, len(vols)) if len(vols) > 1 else 0.0
        std_v = math.sqrt(var_v) if var_v > 0 else max(1.0, mean_v * 0.25)
        bar_vol_ratio = max(1.0, peak_v / max(1.0, mean_v))
        vol_buildup_ratio = max(1.0, recent_v / max(1.0, prior_v))
        vol_zscore = max(0.5, (peak_v - mean_v) / max(1.0, std_v))
        rvol_norm = max(1.0, min(12.0, bar_vol_ratio * 0.6 + vol_buildup_ratio * 0.4))
        ranges_pct = [(h - lo) / c for h, lo, c in zip(highs, lows, closes, strict=True) if c > 0]
        natr_pct = max(0.005, min(0.08, (sum(ranges_pct) / max(1, len(ranges_pct))) * 6.0))
        det_session = eng.classify_us_equity_session_et(last_ts_ns)
        eff_session = "RTH" if det_session == "CLOSED" else det_session
        last_close_ns = last_ts_ns + disc.BAR_DURATION_NS

        rows.append(
            {
                "symbol": sym,
                "side": side,
                "session": eff_session,
                "price": round(last_close, 4),
                "last_bar_open_ns": last_ts_ns,
                "last_bar_close_ns": last_close_ns,
                "daily_change_pct": round(change_pct, 4),
                "dollar_vol": round(dollar_vol, 2),
                "spread_bps": 4.0,
                "natr_pct": round(natr_pct, 6),
                "rvol_normalized": round(rvol_norm, 4),
                "vol_buildup_ratio": round(vol_buildup_ratio, 4),
                "bar_vol_ratio": round(bar_vol_ratio, 4),
                "vol_zscore": round(vol_zscore, 4),
                "macro_regime": 1,
                "stress_vix_level": 16.0,
                "research_conviction_score": 85.0,
                "mtf_summary": {
                    "mtf_alignment_score": 82.0,
                    "intervals_available_count": max(1, int(pb["intervals_available_count"])),
                },
                "playback_ignition_events": int(pb["n_ignition_events"]),
                "playback_reconcile_events": int(pb["n_reconcile_events"]),
            }
        )
    return rows


_EPOCH_UTC = datetime(1970, 1, 1, tzinfo=UTC)
# The ONLY timestamp grammar the point-in-time gate accepts: extended ISO-8601 date-time with a
# ``T``/space separator, ``HH:MM`` or ``HH:MM:SS``, an optional ``.``/``,`` decimal fraction of
# the seconds, and a mandatory ``Z`` or ``+HH:MM``/``+HHMM`` designator. Every other form is
# rejected (``None``) instead of being routed through a lossy or reinterpreting fallback parser.
_ISO_UTC_NS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[Tt ](\d{2}:\d{2})(?::(\d{2})(?:[.,](\d+))?)?"
    r"(Z|z|[+-]\d{2}:?\d{2})$"
)


def _parse_iso_utc_ns(raw: Any) -> int | None:
    """Parse a timezone-aware ISO-8601 timestamp into exact integer UTC nanoseconds.

    Never truncates or rounds: both decimal separators are read digit-for-digit, more than nine
    fractional digits are accepted only when the sub-nanosecond tail is all zeros, and any form
    outside ``_ISO_UTC_NS_RE`` returns ``None`` so callers fail closed.
    """
    if raw is None or not isinstance(raw, str):
        return None
    match = _ISO_UTC_NS_RE.match(raw.strip())
    if match is None:
        return None
    date_part, hm_part, sec_part, frac_digits, tz_part = match.groups()
    tz_norm = "+00:00" if tz_part in {"Z", "z"} else tz_part
    if ":" not in tz_norm:
        tz_norm = f"{tz_norm[:3]}:{tz_norm[3:]}"
    try:
        dt = datetime.fromisoformat(f"{date_part}T{hm_part}:{sec_part or '00'}{tz_norm}")
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None or dt.microsecond != 0:
        return None
    sub_ns = 0
    if frac_digits:
        if len(frac_digits) > 9:
            # Fail closed if sub-nanosecond precision has any non-zero trailing digits.
            if frac_digits[9:].strip("0"):
                return None
            frac_digits = frac_digits[:9]
        sub_ns = int(frac_digits.ljust(9, "0"))
    delta = dt.astimezone(UTC) - _EPOCH_UTC
    return (delta.days * 86_400 + delta.seconds) * 1_000_000_000 + sub_ns


def _utc_dt_floor_us(ts_ns: int) -> datetime:
    """Integer-only UTC datetime for ``ts_ns`` floored to microseconds (never rounds forward)."""
    return _EPOCH_UTC + timedelta(microseconds=int(ts_ns) // 1_000)


def _resolve_point_in_time_playback_lookup(
    *,
    as_of_ns: int,
    cutoff_ns: int,
    playback_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    playback_manifest_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Build a strictly point-in-time playback lookup; never read ambient mutable manifests."""
    ceiling_ns = min(int(as_of_ns), int(cutoff_ns))
    as_of_dt = _utc_dt_floor_us(ceiling_ns)
    filtered: dict[str, dict[str, Any]] = {}
    excluded_future = 0
    playback_gate: dict[str, Any] | None = None
    mode = "POINT_IN_TIME_EMPTY"
    # Diagnostic for fail-closed rejections: ``<scope>.<field>`` of every present timestamp the
    # exact parser refused (unsupported form or sub-nanosecond precision). Values are not echoed.
    unparseable_fields: set[str] = set()

    _pit_timestamp_keys: tuple[str, ...] = (
        "generated_at_utc",
        "as_of_utc",
        "manifest_generated_at_utc",
        "playback_generated_at_utc",
        "published_at_utc",
        "end_utc",
        "max_observed_bar_close_utc",
        "max_bar_close_utc",
        "last_included_close_utc",
        "manifest_max_observed_bar_close_utc",
    )
    _close_timestamp_keys: tuple[str, ...] = (
        "max_observed_bar_close_utc",
        "max_bar_close_utc",
        "last_included_close_utc",
        "manifest_max_observed_bar_close_utc",
    )

    def _all_present_timestamps_within_ceiling(mapping: Mapping[str, Any], scope: str) -> bool:
        within = True
        for ts_key in _pit_timestamp_keys:
            raw_val = mapping.get(ts_key)
            if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
                continue
            parsed_ns = _parse_iso_utc_ns(raw_val)
            if parsed_ns is None:
                unparseable_fields.add(f"{scope}.{ts_key}")
                within = False
            elif parsed_ns > ceiling_ns:
                within = False
        return within

    def _entry_is_causally_valid(
        entry: Mapping[str, Any],
        scope: str,
        *,
        manifest_close_dt: datetime | None = None,
    ) -> bool:
        if not _all_present_timestamps_within_ceiling(entry, scope):
            return False
        return bool(
            scanner._is_playback_profile_available_as_of(
                entry,
                as_of_dt,
                manifest_close_dt=manifest_close_dt,
                require_provenance=True,
            )
        )

    if playback_by_symbol is not None:
        mode = "POINT_IN_TIME_EXPLICIT"
        for raw_sym, raw_prof in playback_by_symbol.items():
            sym = str(raw_sym).strip().upper()
            if not sym or not isinstance(raw_prof, Mapping):
                continue
            if not _entry_is_causally_valid(raw_prof, sym):
                excluded_future += 1
                continue
            filtered[sym] = dict(raw_prof)
    elif playback_manifest_path is not None:
        mode = "POINT_IN_TIME_MANIFEST"
        p = Path(playback_manifest_path)
        if not p.is_file():
            raise FileNotFoundError(f"Playback manifest missing: {p}")
        # R4 F3: Capture raw bytes ONCE and never re-read the mutable path (eliminates TOCTOU).
        raw_bytes = p.read_bytes()
        doc = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(doc, Mapping):
            raise ValueError(f"Invalid playback manifest payload: {p}")

        # F8 + F4 + R3-5 + R4-F3: Validate captured doc, then pass immutable bytes to scanner.
        raw_native = doc.get("per_symbol_profiles")
        if isinstance(raw_native, Mapping):
            if not _all_present_timestamps_within_ceiling(doc, "<manifest>"):
                excluded_future += len(raw_native)
            else:
                native_close_dt: datetime | None = None
                for close_k in _close_timestamp_keys:
                    raw_c = doc.get(close_k)
                    if raw_c is None or (isinstance(raw_c, str) and not raw_c.strip()):
                        continue
                    parsed_c = _parse_iso_utc_ns(raw_c)
                    if parsed_c is not None:
                        c_dt = _utc_dt_floor_us(parsed_c)
                        if native_close_dt is None or c_dt > native_close_dt:
                            native_close_dt = c_dt
                raw_allowed_syms: set[str] = set()
                for raw_sym, raw_prof in raw_native.items():
                    sym = str(raw_sym).strip().upper()
                    if (
                        sym
                        and isinstance(raw_prof, Mapping)
                        and _all_present_timestamps_within_ceiling(raw_prof, sym)
                    ):
                        raw_allowed_syms.add(sym)
                if raw_allowed_syms:
                    with tempfile.TemporaryDirectory(prefix="tier0_pb_manifest_") as tmp_dir:
                        snap_path = Path(tmp_dir) / scanner.DEFAULT_PERSYMBOL_MTF_PLAYBACK_FILENAME
                        snap_path.write_bytes(raw_bytes)
                        loaded, native_gate = scanner._load_persymbol_mtf_playback_gated(
                            Path(tmp_dir), as_of_utc=as_of_dt
                        )
                    # The record names the manifest that was asked for, not the snapshot copy.
                    playback_gate = native_gate | {"manifest_path": str(p)}
                    for sym_k, prof_v in loaded.items():
                        sym = str(sym_k).strip().upper()
                        if (
                            sym in raw_allowed_syms
                            and isinstance(prof_v, Mapping)
                            and _entry_is_causally_valid(
                                prof_v, sym, manifest_close_dt=native_close_dt
                            )
                        ):
                            filtered[sym] = dict(prof_v)
                # A file the scanner's fit gate refused is not a future profile: the gate
                # record below carries its reason instead.
                if (
                    playback_gate is None
                    or playback_gate["status"] != scanner.PLAYBACK_GATE_REFUSED
                ):
                    excluded_future += max(0, len(raw_native) - len(filtered))
        else:
            raw_map = doc.get("symbols") or doc.get("per_symbol") or doc.get("profiles") or {}
            if isinstance(raw_map, Mapping):
                top_pub_ok = _all_present_timestamps_within_ceiling(doc, "<manifest>")
                top_pub_ns: int | None = None
                for pub_k in (
                    "generated_at_utc",
                    "as_of_utc",
                    "manifest_generated_at_utc",
                    "playback_generated_at_utc",
                    "published_at_utc",
                    "end_utc",
                ):
                    raw_val = doc.get(pub_k)
                    if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
                        continue
                    parsed_ns = _parse_iso_utc_ns(raw_val)
                    if parsed_ns is None or parsed_ns > ceiling_ns:
                        top_pub_ok = False
                        break
                    top_pub_ns = parsed_ns if top_pub_ns is None else max(top_pub_ns, parsed_ns)

                manifest_close_dt: datetime | None = None
                for close_k in _close_timestamp_keys:
                    raw_c = doc.get(close_k)
                    if raw_c is None or (isinstance(raw_c, str) and not raw_c.strip()):
                        continue
                    parsed_c = _parse_iso_utc_ns(raw_c)
                    if parsed_c is None or parsed_c > ceiling_ns:
                        top_pub_ok = False
                        break
                    c_dt = _utc_dt_floor_us(parsed_c)
                    if manifest_close_dt is None or c_dt > manifest_close_dt:
                        manifest_close_dt = c_dt

                if not top_pub_ok or top_pub_ns is None:
                    excluded_future += len(raw_map)
                else:
                    for raw_sym, raw_prof in raw_map.items():
                        sym = str(raw_sym).strip().upper()
                        if not sym or not isinstance(raw_prof, Mapping):
                            continue
                        if not _entry_is_causally_valid(
                            raw_prof, sym, manifest_close_dt=manifest_close_dt
                        ):
                            excluded_future += 1
                            continue
                        filtered[sym] = dict(raw_prof)

    prov = {
        "mode": mode,
        "as_of_ns": ceiling_ns,
        "as_of_utc": as_of_dt.isoformat(),
        "symbols_loaded": sorted(filtered),
        "future_profiles_excluded_count": excluded_future,
        "unparseable_timestamp_fields": sorted(unparseable_fields),
        "lookup_sha256": compute_canonical_sha256(filtered),
        # Item 834: the scanner's fit gate on a native manifest; None when no file was loaded.
        "playback_gate": playback_gate,
    }
    return filtered, prov


def replay_production_scan_and_sizer(
    bars: pl.DataFrame,
    *,
    equity: Decimal = Decimal("100000"),
    sessions: Sequence[str] = ("RTH", "PRE_MARKET"),
    stage: Literal["E2E", "AUTOMATIC_SIZING"] = "E2E",
    prewall_cutoff_iso: str = PREWALL_CUTOFF_ISO,
    bar_source: Mapping[str, Any] | None = None,
    playback_by_symbol: Mapping[str, Mapping[str, Any]] | None = None,
    playback_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Run production scanner + sizing.size_entry with session scale on pre-wall bars."""
    bar_prov = enforce_prewall_bars(bars, prewall_cutoff_iso=prewall_cutoff_iso)
    cutoff_ns = int(bar_prov["prewall_cutoff_utc_ns"])
    scanner_rows = _derive_scanner_rows_from_prewall_bars(bars)
    decision_ceiling_ns = min(int(r["last_bar_close_ns"]) for r in scanner_rows)
    pb_lookup, pb_prov = _resolve_point_in_time_playback_lookup(
        as_of_ns=decision_ceiling_ns,
        cutoff_ns=cutoff_ns,
        playback_by_symbol=playback_by_symbol,
        playback_manifest_path=playback_manifest_path,
    )
    first_hint, anomalies, scan_meta = scanner.compute_first_hint_unusual_volume_movers(
        scanner_rows,
        playback_by_symbol=pb_lookup,
        playback_gate=pb_prov.get("playback_gate"),
        top_n=max(1, len(scanner_rows)),
    )
    if not first_hint:
        raise RuntimeError(
            "Production scanner returned zero first-hint candidates on pre-wall bars"
        )

    row_by_sym = {str(r["symbol"]).upper(): r for r in scanner_rows}
    code_digest = _resolve_replay_code_digest()
    cal_digest = compute_canonical_sha256(
        {
            "prewall_cutoff_date": bar_prov["prewall_cutoff_date"],
            "bars_sha256": bar_prov["bars_sha256"],
        }
    )

    sized_candidates: list[dict[str, Any]] = []
    for hit in first_hint:
        sym = str(hit["symbol"]).upper()
        src_row = row_by_sym[sym]
        side: risk.Side = "SHORT" if str(hit.get("side") or "BUY").upper() == "SELL" else "LONG"
        as_of_ns = int(src_row["last_bar_close_ns"])
        if as_of_ns > cutoff_ns:
            raise ValueError(f"Post-wall candidate timestamp refused: {as_of_ns} > {cutoff_ns}")
        close_px = Decimal(str(src_row["price"]))
        spread_bps = Decimal(str(src_row["spread_bps"]))

        per_session: dict[str, dict[str, Any]] = {}
        for sess in sessions:
            sess_norm = str(sess).strip().upper()
            prof = eng.get_session_protection_profile(sess_norm)
            sess_scale = Decimal(str(prof.max_notional_scale))
            ep = _build_sizer_entry_prices(
                side=side,
                session=sess_norm,
                close_price=close_px,
                spread_bps=spread_bps,
            )
            ident = sizing.Identity(sym, side, sess_norm)
            clocks = sizing.SourceClocks(
                quote_as_of_ns=as_of_ns,
                equity_verified_at_ns=as_of_ns,
                margin_snapshot_at_ns=None,
                exposure_read_at_ns=None,
                protection_generated_at_ns=None,
                calibration_fit_end_ns=as_of_ns,
                catalyst_received_ns=None,
                scan_as_of_ns=as_of_ns,
                policy_read_at_ns=None,
                slots_read_at_ns=None,
            )
            raw_inputs = sizing.SizingInputs(
                decision_id=f"sim-e2e-{sym}-{sess_norm}",
                kind="ENTRY",
                as_of_ns=as_of_ns,
                account="SIM_PREWALL",
                lane="SIM",
                stage=stage,
                cell_readiness="READY",
                time_in_force="GTC" if sess_norm == "RTH" else "DAY",
                contingent_leg=sess_norm == "RTH",
                repeg_enabled=False,
                policy_generation="sim-e2e-prewall-v1",
                signal=ident,
                quote=ident,
                opportunity=ident,
                proxy_of=None,
                liquidity_class=None,
                prices=ep,
                calibrated_prices=ep,
                quote_as_of_ns=as_of_ns,
                equity=equity,
                equity_verified_at_ns=as_of_ns,
                equity_source="SIM_ACCOUNT",
                open_gross_notional=Decimal("0"),
                exposure_verified=True,
                margin_status="SIM_NOT_CALLED",
                margin=None,
                clock_source="SIM_BAR",
                clock_offset_ns=None,
                prewall_ns=cutoff_ns,
                wall_status="PRE_WALL",
                source_clocks=clocks,
                sizing_policy_digest="",
                readiness_policy_digest=None,
                plan_qty_cap=None,
                ladder_fraction=None,
                offhours_qty_cap=None,
                calibration_status="ACCEPTED_ROW",
                calibration_sha256=cal_digest,
                expected_calibration_sha256=cal_digest,
                calibrated_stop=sizing.CalibratedStop(ident, "symbol", ep.stop_cap_pct),
                entry_stop_mode="SESSION_CAP",
                negative_evidence=False,
                protection=sizing.SIM_PROTECTION,
                risk_per_trade_pct=Decimal("0.0050"),
                max_notional_pct=Decimal("0.1500"),
                max_portfolio_notional_pct=Decimal("0.6000"),
                sleeve_weight=Decimal("1"),
                confidence_weight=Decimal("1"),
                cell_notional_cap_pct=Decimal("0.1500"),
                qty_cap=None,
                tier_map_version=sizing.TIER_MAP_VERSION,
                session_scale=sess_scale,
                derate=Decimal("1"),
                policy_status="OK",
                policy_required=False,
                catalyst_status="NONE",
                entry_slots_left=20,
                slots_required=1,
                scan_code_digest=code_digest,
                release_code_digest=code_digest,
                digest_mode="REQUIRED",
                confidence_scaled=False,
                symbol_quality_tier=sizing.T1,
                confidence_tier=sizing.S,
                historical_edge_tier="PROVEN_POSITIVE_EDGE",
                is_flagship_liquid=True,
            )
            pol_digest = sizing.sizing_policy_digest(raw_inputs)
            sealed_inputs = replace(
                raw_inputs,
                sizing_policy_digest=pol_digest,
                readiness_policy_digest=pol_digest,
            )
            decision = sizing.size_entry(sealed_inputs)
            if decision.status == "HOLD" or decision.qty <= 0 or decision.shadow_qty is None:
                raise RuntimeError(
                    f"sizing.size_entry held on pre-wall bar {sym}/{sess_norm}: "
                    f"code={decision.hold_code} reason={decision.hold_reason}"
                )
            req_ident = sizing.request_identity(decision)
            if req_ident is None or not sizing.replay_matches(
                req_ident, sealed_inputs, current_policy_digest=pol_digest
            ):
                raise RuntimeError(f"sizing.replay_matches failed for {sym}/{sess_norm}")

            stage_capped_qty = min(1, decision.qty) if stage == "E2E" else decision.qty
            per_session[sess_norm] = {
                "session": sess_norm,
                "session_scale": float(sess_scale),
                "status": decision.status,
                "qty": int(decision.qty),
                "shadow_qty": int(decision.shadow_qty),
                "shadow_qty_calibrated": (
                    int(decision.shadow_qty_calibrated)
                    if decision.shadow_qty_calibrated is not None
                    else None
                ),
                "stage_capped_qty": int(stage_capped_qty),
                "binding_leg": decision.binding_leg,
                "risk_pct_used": str(decision.risk_pct_used),
                "notional_pct_used": str(decision.notional_pct_used),
                "initial_stop": str(decision.initial_stop),
                "hard_limit": str(ep.hard_limit),
                "inputs_sha256": decision.inputs_sha256,
                "sizing_policy_digest": pol_digest,
                "replay_matches": True,
            }

        sized_candidates.append(
            {
                "symbol": sym,
                "side": side,
                "scanner_score": float(hit.get("first_hint_score") or hit.get("score") or 0.0),
                "scanner_action_gate": str(hit.get("action_gate") or hit.get("watch_tier") or ""),
                "scanner_rvol": float(src_row["rvol_normalized"]),
                "last_close": float(close_px),
                "last_bar_open_ns": int(src_row["last_bar_open_ns"]),
                "as_of_ns": as_of_ns,
                "as_of_utc": _utc_iso_from_ns(as_of_ns),
                "sessions": per_session,
            }
        )

    session_scale_verified = (
        all(
            "RTH" in c["sessions"]
            and "PRE_MARKET" in c["sessions"]
            and Decimal(c["sessions"]["PRE_MARKET"]["risk_pct_used"])
            < Decimal(c["sessions"]["RTH"]["risk_pct_used"])
            and c["sessions"]["PRE_MARKET"]["qty"] < c["sessions"]["RTH"]["qty"]
            for c in sized_candidates
        )
        if ("RTH" in sessions and "PRE_MARKET" in sessions)
        else True
    )

    # Observed endpoints are derived from the replayed bars only. Caller-supplied source metadata
    # may add fields (tier, partition, parquet digests) but can never restate an observed fact
    # differently: any overlapping key that disagrees is refused instead of being recorded.
    source_meta = dict(bar_source or {})
    for obs_key, obs_val in bar_prov.items():
        if obs_key in source_meta and source_meta[obs_key] != obs_val:
            raise ValueError(f"bar_source disagrees with replayed bars on {obs_key!r}")
    merged_prov = {**source_meta, **bar_prov}
    # The tier and the certified flag are derived from the merged evidence by the same rule the
    # receipt reader applies. A caller-supplied value may repeat the derived one but can neither
    # promote nor demote it, and the derived pair is what bar_provenance records.
    provenance_tier, lake_replay_certified = derive_lake_replay_certification(merged_prov)
    if "provenance_tier" in source_meta and source_meta["provenance_tier"] != provenance_tier:
        raise ValueError("bar_source provenance_tier contradicts its lake evidence")
    if (
        "lake_replay_certified" in source_meta
        and source_meta["lake_replay_certified"] is not lake_replay_certified
    ):
        raise ValueError("bar_source lake_replay_certified contradicts its lake evidence")
    merged_prov["provenance_tier"] = provenance_tier
    merged_prov["lake_replay_certified"] = lake_replay_certified
    summary_core: dict[str, Any] = {
        "schema_version": SIM_E2E_REPLAY_SCHEMA_VERSION,
        "prewall_cutoff_date": bar_prov["prewall_cutoff_date"],
        "sandbox_only": True,
        "live_execution_enabled": False,
        "provenance_tier": provenance_tier,
        "lake_replay_certified": lake_replay_certified,
        "sessions_sized": [str(s).strip().upper() for s in sessions],
        "bar_provenance": merged_prov,
        "playback_lookup_provenance": pb_prov,
        "scanner_function": "tier0_sota.live.scanner.compute_first_hint_unusual_volume_movers",
        "sizer_function": "tier0_sota.sizing.size_entry",
        "scan_code_digest": code_digest,
        "release_code_digest": code_digest,
        # One measurement of the running tree recorded twice, not a release comparison.
        "scan_release_digest_match": replay_code_digests_match(code_digest, code_digest),
        "scanner_candidates_count": len(first_hint),
        "scanner_anomalies_count": len(anomalies),
        "scanner_meta_keys": sorted(str(k) for k in scan_meta),
        "stage": stage,
        "session_scale_verified": session_scale_verified,
        "sized_candidates": sized_candidates,
    }
    summary_core["replay_sha256"] = compute_canonical_sha256(summary_core)
    return summary_core


def write_prewall_replay_receipt(
    output_path: Path,
    *,
    symbols: Sequence[str] = ("NVDA", "AAPL"),
    lake_root: Path | None = None,
    trading_date: str | None = None,
    fixture_bars: pl.DataFrame | None = None,
    stage: Literal["E2E", "AUTOMATIC_SIZING"] = "E2E",
    prewall_cutoff_iso: str = PREWALL_CUTOFF_ISO,
) -> tuple[Path, dict[str, Any]]:
    """Run strictly pre-wall lake-bar replay and atomically write JSON + .sha256 receipt.

    The output path is cleared first, so a run that aborts (for example on an unavailable code
    digest) leaves no receipt there from an earlier run. Nothing reads this replay-only receipt
    back: ``validate_lake_replay_certification`` and ``validate_replay_code_digests`` are the
    read-back rules for a consumer that does.
    """
    out = Path(output_path)
    discard_previous_receipt(out)
    bars, source_meta = load_prewall_lake_bars(
        symbols=symbols,
        lake_root=lake_root,
        trading_date=trading_date,
        fixture_bars=fixture_bars,
        prewall_cutoff_iso=prewall_cutoff_iso,
    )
    receipt = replay_production_scan_and_sizer(
        bars,
        stage=stage,
        prewall_cutoff_iso=prewall_cutoff_iso,
        bar_source=source_meta,
    )
    atomic_write_json(out, receipt, allow_nan=False, fsync=True)
    file_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    atomic_write_text(out.with_name(f"{out.name}.sha256"), f"{file_sha}  {out.name}\n")
    return out, {**receipt, "file_sha256": file_sha}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "prewall-replay"), default="pilot")
    parser.add_argument("--receipt-dir", type=Path, default=DEFAULT_RECEIPT_DIR)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--lake-root", type=Path, default=None)
    parser.add_argument("--trading-date", type=str, default=None)
    parser.add_argument("--symbols", type=str, default="NVDA,AAPL")
    args = parser.parse_args()
    if args.mode == "prewall-replay":
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
        target = args.output_path or (args.receipt_dir / "sim_e2e_prewall_replay_receipt.json")
        out_path, _ = write_prewall_replay_receipt(
            target,
            symbols=syms,
            lake_root=args.lake_root,
            trading_date=args.trading_date,
        )
        print(out_path)
    else:
        print(write_session(args.receipt_dir))
