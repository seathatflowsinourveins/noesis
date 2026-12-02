#!/usr/bin/env python3
"""Add enrichment columns to a verified Table-2 FIT export, keyed on `event_id`.

Input: one Table-2 playback-event Parquet written by
`scripts/build_persymbol_mtf_playback_manifest.py --events-parquet` (with its sidecar), and
the pre-wall 1m bar lake. Output: one Parquet holding `event_id` plus the added columns, one
row per input event, and a receipt naming every dataset read and the latest timestamp read
from it. No event is created, dropped or re-timed, and no exporter column is rewritten.

Only day partitions dated at or before the latest event date are opened, and that date must
be at or before the FIT end (2026-10-01). Run from the repository root with
`PYTHONPATH=src:.`. Neither the scanner, a manifest directory nor a broker is contacted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

import tier0_sota
from tier0_sota import discovery as disc
from tier0_sota.decision_quality_calibration import FIT_DAY, FIT_NS, MINUTE, NY, WALL
from tier0_sota.provenance import detect_git_provenance
from tier0_sota.table2_event_enrichment import (
    ENRICHMENT_SCHEMA,
    MIN_PRIOR_SESSIONS,
    NATR_SESSIONS,
    PitContext,
    enrich_symbol_day,
    unenriched,
)

REPO = Path(__file__).resolve().parents[1]
BARS = Path("prewall-lake/alpaca-sip/raw/bars-1min")
SHORT_VOLUME = Path("prewall-lake/public-tables/short_volume.parquet")
HISTORY_SESSIONS = 25  # sessions kept behind each trade date for the point-in-time table
DAY_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
# The exporter columns enrichment may read. None of them is an outcome.
INPUT_COLUMNS = (
    "event_id", "symbol", "event_kind", "direction", "session", "trade_date",
    "signal_bar_close_ns", "label_end_ns", "entry_price", "stop_frac", "dvol_20d_pit",
)  # fmt: skip


def _ns(day: date, hour: int) -> int:
    return int(datetime(day.year, day.month, day.day, hour, tzinfo=NY).timestamp()) * 10**9


class Lake:
    """The only reader of market data here. It records what it returned for the receipt."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.receipt: dict[str, dict[str, Any]] = {}

    def _note(self, dataset: Path, *, rows: int, stamp: str, files: int) -> None:
        entry = self.receipt.setdefault(
            str(self.root / dataset), {"rows_read": 0, "files_read": 0, "max_timestamp_read": ""}
        )
        entry["rows_read"] += rows
        entry["files_read"] += files
        entry["max_timestamp_read"] = max(entry["max_timestamp_read"], stamp)

    def days(self, last: date) -> list[date]:
        """Partition dates at or before `last`, from directory names alone."""
        if last > FIT_DAY:
            raise ValueError("bar partition after the FIT end is never listed")
        with os.scandir(self.root / BARS) as entries:
            names = [e.name for e in entries if DAY_DIR.match(e.name)]
        return sorted(d for d in map(date.fromisoformat, names) if d <= last)

    def bars(self, day: date, symbols: list[str]) -> pl.DataFrame | None:
        if day > FIT_DAY:
            raise ValueError("bar partition after the FIT end is never opened")
        folder = self.root / BARS / day.isoformat()
        if not folder.is_dir():
            return None
        files = sorted(folder.glob("*.parquet"))
        frame = (
            pl.read_parquet(files, columns=["symbol", "t_ns", "o", "h", "l", "c", "v"])
            .with_columns(pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase())
            .filter(pl.col("symbol").is_in(symbols))
            .filter(pl.col("t_ns") + MINUTE <= FIT_NS)
            .filter((pl.col("t_ns") >= _ns(day, 4)) & (pl.col("t_ns") < _ns(day, 20)))
        )
        if frame.height:
            last_close = int(frame.select(pl.col("t_ns").max()).item()) + MINUTE
            stamp = datetime.fromtimestamp(last_close // 10**9, NY).isoformat()
            self._note(BARS, rows=frame.height, stamp=stamp, files=len(files))
        return frame

    def off_exchange_volume(self, first: date, last: date) -> pl.DataFrame:
        """FINRA daily facility-reported (TRF/ADF) share volume per symbol and trade day."""
        if last > FIT_DAY:
            raise ValueError("FINRA day after the FIT end is never read")
        frame = (
            pl.scan_parquet(self.root / SHORT_VOLUME)
            .filter(pl.col("day").is_between(pl.lit(first.isoformat()), pl.lit(last.isoformat())))
            .select("day", "symbol", pl.col("total_volume").alias("trf_volume"))
            .collect()
        )
        if frame.height:
            self._note(SHORT_VOLUME, rows=frame.height, stamp=str(frame["day"].max()), files=1)
        return frame


def _daily(bars: pl.DataFrame, day: date) -> pl.DataFrame:
    c = pl.col
    return (
        bars.sort("symbol", "t_ns")
        .group_by("symbol", maintain_order=True)
        .agg(
            c("c").last().alias("close"),
            c("h").max().alias("high"),
            c("l").min().alias("low"),
            c("v").sum().alias("vol"),
        )
        .with_columns(pl.lit(day).alias("day"))
    )


def _pit_table(history: pl.DataFrame) -> pl.DataFrame:
    """Per symbol, what the sessions strictly before the trade date say."""
    c = pl.col
    prev = c("close").shift(1).over("symbol")
    true_range = pl.max_horizontal(
        c("high") - c("low"), (c("high") - prev).abs(), (c("low") - prev).abs()
    )
    return (
        history.sort("symbol", "day")
        .with_columns((true_range / c("close")).alias("natr_d"))
        .group_by("symbol", maintain_order=True)
        .agg(
            c("close").last().alias("prior_close"),
            c("day").last().alias("last_day"),
            c("vol").last().alias("last_vol"),
            c("vol").tail(MIN_PRIOR_SESSIONS).mean().alias("mean_20d_vol"),
            c("natr_d").tail(NATR_SESSIONS).mean().alias("natr_daily_pit"),
            pl.len().alias("prior_sessions"),
        )
        .filter(
            (c("prior_sessions") >= MIN_PRIOR_SESSIONS)
            & (c("mean_20d_vol") > 0)
            & (c("natr_daily_pit") > 0)
        )
    )


def build_enrichment(
    lake: Lake, events: pl.DataFrame, *, code_commit: str
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Enrich every event of a Table-2 export. The result has exactly the input's event ids."""
    if events.height == 0 or events["event_id"].n_unique() != events.height:
        raise ValueError("expected unique, nonempty events")
    first, last = events["trade_date"].min(), events["trade_date"].max()
    if not isinstance(first, date) or not isinstance(last, date) or last > FIT_DAY:
        raise ValueError("events must be dated at or before the FIT end")
    if int(events.select(pl.col("label_end_ns").max()).item()) > FIT_NS:
        raise ValueError("an event label ends after the FIT cutoff")
    inputs = events.select(INPUT_COLUMNS)
    symbols = sorted(inputs["symbol"].unique().to_list())
    by_day = {key[0]: part for key, part in inputs.partition_by("trade_date", as_dict=True).items()}
    days = lake.days(last)
    start = next((i for i, d in enumerate(days) if d >= first), len(days))
    days = days[max(0, start - HISTORY_SESSIONS - 1) :]
    calendar = disc.get_xnys_calendar()
    trf = lake.off_exchange_volume(days[0], last) if days else pl.DataFrame()
    history = pl.DataFrame()
    previous: dict[str, pl.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    stats = dict(days_read=0, event_days=0, symbol_days=0)
    for day in days:
        bars = lake.bars(day, symbols)
        if bars is None or bars.height == 0:
            previous = {}
            continue
        stats["days_read"] += 1
        parts = {str(k[0]): part for k, part in bars.partition_by("symbol", as_dict=True).items()}
        todays = by_day.pop(day, None)
        if todays is not None:
            stats["event_days"] += 1
            stamp = str(day)
            prior = (
                calendar.previous_session(stamp)
                if calendar.is_session(stamp)
                else calendar.date_to_session(stamp, direction="previous")
            ).date()
            pit = _pit_table(history) if history.height else pl.DataFrame()
            if pit.height and trf.height:
                off = trf.filter(pl.col("day") == prior.isoformat()).select("symbol", "trf_volume")
                pit = pit.join(off, on="symbol", how="left").with_columns(
                    pl.when(pl.col("last_day") == prior)
                    .then(pl.col("trf_volume") / pl.col("last_vol"))
                    .alias("trf_ratio")
                )
            context = {row["symbol"]: row for row in pit.iter_rows(named=True)}
            groups = todays.partition_by("symbol", as_dict=True, maintain_order=True)
            for key, group in sorted(groups.items()):
                symbol, known = str(key[0]), context.get(str(key[0]))
                found = group.to_dicts()
                if symbol not in parts or known is None:
                    status = "NO_BARS" if symbol not in parts else "THIN_HISTORY"
                    rows.extend(unenriched(e["event_id"], status, code_commit) for e in found)
                    continue
                ratio = known.get("trf_ratio")
                seen = ratio is not None and 0.0 <= ratio <= 1.0
                frame = parts[symbol]
                if symbol in previous:
                    frame = pl.concat([previous[symbol], frame])
                stats["symbol_days"] += 1
                rows.extend(
                    enrich_symbol_day(
                        found,
                        frame,
                        ctx=PitContext(
                            symbol=symbol,
                            trade_date=day,
                            prior_close=float(known["prior_close"]),
                            mean_20d_vol=float(known["mean_20d_vol"]),
                            natr_daily_pit=float(known["natr_daily_pit"]),
                            prior_sessions=int(known["prior_sessions"]),
                            trf_ratio=float(ratio) if seen else None,
                            trf_session=prior.isoformat() if seen else None,
                            # FINRA posts a session's file that evening; T+1 pre-market open.
                            trf_available_ns=_ns(day, 4) if seen else None,
                        ),
                        code_commit=code_commit,
                    )
                )
        history = pl.concat([history, _daily(bars, day)]) if history.height else _daily(bars, day)
        floor = sorted(history["day"].unique().to_list())[-HISTORY_SESSIONS:][0]
        history = history.filter(pl.col("day") >= floor)
        previous = parts
    for left in by_day.values():  # event dates with no bar partition at all
        rows.extend(unenriched(e, "NO_BARS", code_commit) for e in left["event_id"].to_list())
    frame = pl.DataFrame(rows, schema=ENRICHMENT_SCHEMA).sort("event_id")
    if frame["event_id"].to_list() != sorted(events["event_id"].to_list()):
        raise RuntimeError("enrichment must return exactly the input event ids")
    return frame, stats


def crosscheck(events: pl.DataFrame, enrichment: pl.DataFrame) -> dict[str, Any]:
    """Compare the replay's label path with the exporter's own outcomes. Read after the fact."""
    c = pl.col
    joined = events.join(enrichment, on="event_id", how="inner").filter(
        c("enrichment_status") == "OK"
    )
    ignition = joined.filter(c("event_kind") == "IGNITION")
    reversal = joined.filter(c("event_kind") == "REVERSAL")
    diff = ignition.select((c("replay_mfe_r") - c("mfe_r")).abs().max()).item()
    agree = reversal.select(((c("replay_mfe_r") >= 1.0) == c("reversal_hit")).mean()).item()
    return dict(
        enrichment_status_counts=dict(
            sorted(enrichment.group_by("enrichment_status").len().iter_rows())
        ),
        ok_by_kind_direction=sorted(joined.group_by("event_kind", "direction").len().iter_rows()),
        ignition_replay_mfe_r_max_abs_diff=diff,
        reversal_hit_agreement=agree,
        reversal_climax_bar_located=int(reversal.filter(c("climax_idx").is_not_null()).height),
        reversal_ok_rows=reversal.height,
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    from scripts.build_persymbol_mtf_playback_manifest import read_verified_table2_export

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events-parquet", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path, help="parent of prewall-lake")
    args = parser.parse_args()
    source = Path(tier0_sota.__file__).resolve()
    if not source.is_relative_to(REPO):
        parser.error(f"tier0_sota resolves to {source}, outside {REPO}; set PYTHONPATH=src:.")
    if pl.thread_pool_size() != 1:
        parser.error("POLARS_MAX_THREADS must be 1")
    dest = args.output_dir.resolve()
    scratch = Path("/tmp").resolve()  # noqa: S108 - explicit scratch boundary
    if dest == scratch or not dest.is_relative_to(scratch):
        parser.error("use a dedicated directory under /tmp")
    events, sidecar = read_verified_table2_export(args.events_parquet)
    if sidecar["window"] != "FIT" or sidecar["fit_end_date"] != FIT_DAY.isoformat():
        parser.error("the Table-2 export is not a FIT export")
    commit, dirty = detect_git_provenance(REPO)
    lake = Lake(args.data_root.resolve())
    frame, stats = build_enrichment(lake, events, code_commit=commit)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = dest / "table2_event_enrichment.parquet"
    frame.write_parquet(out, compression="zstd", statistics=True)
    receipt = dict(
        schema_version="tier0.table2-event-enrichment-receipt.v1",
        source_under_test=str(source),
        git_sha=commit,
        git_dirty=dirty,
        fit_cutoff_ns=FIT_NS,
        wall_date=WALL,
        events_parquet=str(args.events_parquet.resolve()),
        events_parquet_sha256=_sha256(args.events_parquet.resolve()),
        events_rows=events.height,
        events_first_trade_date=str(events["trade_date"].min()),
        events_last_trade_date=str(events["trade_date"].max()),
        events_latest_label_end_ns=int(events.select(pl.col("label_end_ns").max()).item()),
        # What the exporter says it read; it refuses any bar closing after its cutoff.
        exporter_sidecar={
            key: sidecar.get(key)
            for key in (
                "code_commit",
                "cutoff_date",
                "cutoff_close_utc_ns",
                "window",
                "wall_date",
                "pit_liquidity_source",
                "symbol_count",
                "row_count",
                "null_counts",
            )
        },  # fmt: skip
        enrichment_parquet=str(out),
        enrichment_parquet_sha256=_sha256(out),
        enrichment_rows=frame.height,
        added_columns=[name for name in ENRICHMENT_SCHEMA if name != "event_id"],
        datasets=lake.receipt,
        broker_calls=0,
        **stats,
        **crosscheck(events, frame),
    )
    (dest / "table2_event_enrichment.receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n"
    )
    print(json.dumps(receipt, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TIER0_DUCKDB_THREADS", "1")
    sys.exit(main())
