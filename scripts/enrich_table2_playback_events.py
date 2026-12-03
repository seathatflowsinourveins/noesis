#!/usr/bin/env python3
"""Add enrichment columns to a verified Table-2 FIT export, keyed on `event_id`.

Input: one Table-2 playback-event Parquet written by
`scripts/build_persymbol_mtf_playback_manifest.py --events-parquet` (with its sidecar), and
the pre-wall 1m bar lake. Output: one Parquet holding `event_id` plus the added columns, one
row per input event, and a receipt naming every dataset read and the latest timestamp read
from it. No event is created, dropped or re-timed, and no exporter column is rewritten.

The export is refused unless its sidecar and its Parquet footer both say FIT and the footer's
clock statistics end inside FIT; that is decided before a row of it is decoded. Row clocks are
then checked on a clock-only projection, before the exporter's verifier decodes anything else,
and the exporter's outcome columns are read last. All of it is read from one open file under
the exporter's shared lock and kept in memory: after the lock is released the export's path
is not opened, read or hashed again, and the receipt names the generation that was read.

Only day partitions dated at or before the latest event date are opened, and that date must
be at or before the FIT end (2026-10-01). Each partition's bar clocks are read first, alone:
a partition holding a bar of another New York day, or a bar closing after the FIT cutoff, is
rejected whole before any price or volume column is read, and the receipt counts it. The
FINRA short-volume table is one file that also holds later days: it is read only through a
scan whose day bound is a predicate inside the scan, never unfiltered, and the receipt
records that predicate and the largest day returned.

Outcomes are booked adverse first inside a bar. A second file, the favorable-first
sensitivity, holds the same events under the opposite booking; nothing is calibrated from it.
Run from the repository root with `PYTHONPATH=src:.`. Neither the scanner, a manifest
directory nor a broker is contacted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from contextlib import ExitStack
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, NamedTuple

import polars as pl
import pyarrow.parquet as pq

import tier0_sota
from tier0_sota import discovery as disc
from tier0_sota.decision_quality_calibration import FIT_DAY, FIT_NS, MINUTE, NY, WALL
from tier0_sota.provenance import detect_git_provenance
from tier0_sota.table2_event_enrichment import (
    ENRICHMENT_SCHEMA,
    MIN_PRIOR_SESSIONS,
    NATR_SESSIONS,
    PitContext,
    enrich_symbol_day_both_bookings,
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
# The exporter columns that place a row in time. They are checked before any other is read.
CLOCK_COLUMNS = (
    "window", "trade_date", "signal_bar_close_ns", "label_end_ns", "wall_date", "fit_end_date",
)  # fmt: skip
# The exporter's own outcomes. Read last, and only for the after-the-fact cross-check.
OUTCOME_COLUMNS = ("event_id", "mfe_r", "reversal_hit")


def _ns(day: date, hour: int) -> int:
    return int(datetime(day.year, day.month, day.day, hour, tzinfo=NY).timestamp()) * 10**9


def _refuse_unless_fit(stated: Any) -> None:
    """A sidecar or footer seal must say FIT with a cutoff at or before the FIT end."""
    close = stated.get("cutoff_close_utc_ns") if isinstance(stated, dict) else None
    if (
        not isinstance(stated, dict)
        or stated.get("window") != "FIT"
        or not isinstance(close, int)
        or isinstance(close, bool)
        or close > FIT_NS
        or date.fromisoformat(str(stated.get("cutoff_date"))) > FIT_DAY
    ):
        raise ValueError("the Table-2 export is not a FIT export")


def _refuse_late_footer_clocks(footer: pq.FileMetaData) -> None:
    """The footer's own row-group statistics must end every clock inside FIT. No row is read."""
    limits = {"trade_date": FIT_DAY, "signal_bar_close_ns": FIT_NS, "label_end_ns": FIT_NS}
    names = footer.schema.names
    if not set(limits) <= set(names):
        raise ValueError("the Table-2 export has no clock columns")
    for index in range(footer.num_row_groups):
        group = footer.row_group(index)
        for name, limit in limits.items():
            found = group.column(names.index(name)).statistics
            if found is None or not found.has_min_max:
                raise ValueError("the Table-2 export does not state its clock statistics")
            if found.max > limit:
                raise ValueError("the Table-2 export states a clock after the FIT cutoff")


def rows_outside_fit(
    clocks: pl.DataFrame, *, cutoff_ns: int = FIT_NS, cutoff_day: date = FIT_DAY
) -> int:
    """Rows of a clock-only projection that do not sit inside FIT. A null clock is outside.

    `cutoff_ns` and `cutoff_day` are the cutoff the export itself declares, when that is
    earlier than the FIT end: a row past its own export's cutoff is outside too.
    """
    c = pl.col
    inside = (
        (c("window") == "FIT")
        & (c("trade_date") <= min(cutoff_day, FIT_DAY))
        & (c("signal_bar_close_ns") < c("label_end_ns"))
        & (c("label_end_ns") <= min(cutoff_ns, FIT_NS))
        & (c("wall_date") == date.fromisoformat(WALL))
        & (c("fit_end_date") == FIT_DAY)
    )
    return clocks.height - int(clocks.select(inside.fill_null(False).sum()).item())


class FitExport(NamedTuple):
    """One verified FIT generation, taken whole while its shared lock was held."""

    events: pl.DataFrame  # the input columns
    outcomes: pl.DataFrame  # the exporter's own outcomes, for the after-the-fact cross-check
    sidecar: dict[str, Any]  # as the exporter's verifier returned it, digest included
    clock_check: dict[str, int]
    path: str  # where it was read: a name for the receipt, never opened again


def read_fit_export(path: Path) -> FitExport:
    """Inputs, the exporter's outcomes, the verified sidecar and the clock count of a FIT export.

    All of it happens under the exporter's shared generation lock, on one open file, in this
    order. The sidecar and the Parquet footer must both say FIT, and the footer's clock
    statistics must end inside FIT, before a row is decoded. Then every row clock is checked
    on a clock-only projection: no null, the signal before its label end, the sealed dates,
    and nothing past the cutoff the export declares. Only then does the exporter's verifier
    run, which decodes every column and accepts a PREWALL export. It must have verified the
    very file whose clocks were checked. The input columns are read after that, and the
    exporter's outcome columns last.

    Everything a caller needs is returned in memory. The lock is not held past this call, so
    a caller must not go back to the path: another generation may be published there.
    """
    from scripts import build_persymbol_mtf_playback_manifest as exporter

    resolved = path.resolve()
    with exporter._table2_export_lock(resolved, exclusive=False), resolved.open("rb") as held:
        opened = os.fstat(held.fileno())
        pinned = f"/proc/self/fd/{held.fileno()}"  # every read below is of this open file
        sidecar = exporter.table2_events_sidecar_path(resolved)
        stated = json.loads(sidecar.read_text(encoding="utf-8"))
        _refuse_unless_fit(stated)
        footer = pq.read_metadata(pinned)
        seal = json.loads((footer.metadata or {}).get(exporter._TABLE2_SEAL_KEY, b"null"))
        _refuse_unless_fit(seal)
        _refuse_late_footer_clocks(footer)
        clocks = pl.read_parquet(pinned, columns=list(CLOCK_COLUMNS))
        outside = rows_outside_fit(
            clocks,
            cutoff_ns=min(stated["cutoff_close_utc_ns"], seal["cutoff_close_utc_ns"]),
            cutoff_day=min(date.fromisoformat(d["cutoff_date"]) for d in (stated, seal)),
        )
        checked = dict(rows_checked=clocks.height, rows_outside_fit=outside)
        if outside:
            raise ValueError(f"{outside} Table-2 rows carry a clock outside FIT")
        with exporter.open_verified_table2_export(resolved) as (verified, payload):
            _refuse_unless_fit(payload)
            if payload.get("fit_end_date") != FIT_DAY.isoformat():
                raise ValueError("the Table-2 export is not a FIT export")
            now = os.stat(verified)
            if (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns) != (
                opened.st_dev,
                opened.st_ino,
                opened.st_size,
                opened.st_mtime_ns,
            ):
                raise ValueError("the Table-2 export changed between its clock check and its seal")
            inputs = pl.read_parquet(pinned, columns=list(INPUT_COLUMNS))
            outcomes = pl.read_parquet(pinned, columns=list(OUTCOME_COLUMNS))
    return FitExport(inputs, outcomes, payload, checked, str(resolved))


class Lake:
    """The only reader of market data here. It records what it returned for the receipt."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.receipt: dict[str, dict[str, Any]] = {}
        self.rejected: set[date] = set()  # partitions refused on their clocks

    def _entry(self, dataset: Path) -> dict[str, Any]:
        return self.receipt.setdefault(
            str(self.root / dataset), {"rows_read": 0, "files_read": 0, "max_timestamp_read": ""}
        )

    def _note(self, dataset: Path, *, rows: int, stamp: str, files: int) -> None:
        entry = self._entry(dataset)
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

    def clocks_hold(self, day: date, files: list[str]) -> bool:
        """Whether a partition holds only bars of its own New York day that close inside FIT.

        Only `t_ns` is read. A partition that fails is rejected whole and counted in the
        receipt; none of its price or volume columns is ever read. `files` name the
        partition's files as `bars` holds them open.
        """
        check = self._entry(BARS).setdefault(
            "partition_clock_check",
            dict(partitions_checked=0, partitions_rejected=0, rows_checked=0)
            | dict(rows_outside_their_day=0, rows_after_fit=0, latest_bar_close_accepted="")
            | dict(rejected=[]),
        )
        opens = pl.read_parquet(files, columns=["t_ns"])
        t, first, after = pl.col("t_ns"), _ns(day, 0), _ns(day + timedelta(days=1), 0)
        rows, elsewhere, late, last_open = opens.select(
            pl.len().alias("rows"),
            (~t.is_between(first, after, closed="left")).fill_null(True).sum().alias("elsewhere"),
            (t + MINUTE > FIT_NS).sum().alias("late"),
            t.max().alias("last_open"),
        ).row(0)
        check["partitions_checked"] += 1
        check["rows_checked"] += rows
        check["rows_outside_their_day"] += elsewhere
        check["rows_after_fit"] += late
        if elsewhere or late:
            check["partitions_rejected"] += 1
            check["rejected"].append(
                dict(partition=day.isoformat(), rows=rows)
                | dict(rows_outside_its_day=elsewhere, rows_after_fit=late)
            )
            return False
        if rows:
            close = datetime.fromtimestamp((last_open + MINUTE) // 10**9, NY).isoformat()
            check["latest_bar_close_accepted"] = max(check["latest_bar_close_accepted"], close)
        return True

    def bars(self, day: date, symbols: list[str]) -> pl.DataFrame | None:
        """One day's bars for `symbols`, or None for a missing or a rejected partition."""
        if day > FIT_DAY:
            raise ValueError("bar partition after the FIT end is never opened")
        folder = self.root / BARS / day.isoformat()
        if not folder.is_dir():
            return None
        files = sorted(folder.glob("*.parquet"))
        with ExitStack() as stack:
            # Each file is opened once. The clock check and the price read both go through
            # these open files, so the bars that are priced are the bars that were checked,
            # whatever the paths name by then.
            held = [stack.enter_context(file.open("rb")) for file in files]
            pinned = [f"/proc/self/fd/{handle.fileno()}" for handle in held]
            if not self.clocks_hold(day, pinned):
                self.rejected.add(day)
                return None
            frame = (
                pl.read_parquet(pinned, columns=["symbol", "t_ns", "o", "h", "l", "c", "v"])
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

    def off_exchange_volume(self, first: date, last: date, symbols: list[str]) -> pl.DataFrame:
        """FINRA daily facility-reported (TRF/ADF) share volume per symbol and trade day.

        The table is a single file that also holds days after the FIT end. The day bound and
        the symbol set are predicates inside the scan, so no later row is returned. The file
        is never read, sliced or sampled unfiltered.
        """
        if last > FIT_DAY:
            raise ValueError("FINRA day after the FIT end is never read")
        lo, hi = first.isoformat(), last.isoformat()
        frame = (
            pl.scan_parquet(self.root / SHORT_VOLUME)
            .filter(pl.col("day").is_between(pl.lit(lo), pl.lit(hi)))
            .filter(pl.col("symbol").is_in(symbols))
            .select("day", "symbol", pl.col("total_volume").alias("trf_volume"))
            .collect()
        )
        stamp = str(frame["day"].max()) if frame.height else ""
        self._note(SHORT_VOLUME, rows=frame.height, stamp=stamp, files=1)
        self.receipt[str(self.root / SHORT_VOLUME)] |= dict(
            scan_filter=f"day BETWEEN '{lo}' AND '{hi}' AND symbol IN (<{len(symbols)} symbols>)",
            filter_inside_scan=True,
            largest_day_returned=stamp,
        )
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
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Enrich every event of a Table-2 export, booked adverse first and favorable first.

    Both results have exactly the input's event ids. The first labels outcomes; the second
    is the same-bar booking sensitivity and is used for nothing else.
    """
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
    trf = lake.off_exchange_volume(days[0], last, symbols) if days else pl.DataFrame()
    history = pl.DataFrame()
    previous: dict[str, pl.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    opposite: list[dict[str, Any]] = []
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
                    for booked in (rows, opposite):
                        booked.extend(unenriched(e["event_id"], status, code_commit) for e in found)
                    continue
                ratio = known.get("trf_ratio")
                seen = ratio is not None and 0.0 <= ratio <= 1.0
                frame = parts[symbol]
                if symbol in previous:
                    frame = pl.concat([previous[symbol], frame])
                stats["symbol_days"] += 1
                first_booking, second_booking = enrich_symbol_day_both_bookings(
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
                rows.extend(first_booking)
                opposite.extend(second_booking)
        history = pl.concat([history, _daily(bars, day)]) if history.height else _daily(bars, day)
        floor = sorted(history["day"].unique().to_list())[-HISTORY_SESSIONS:][0]
        history = history.filter(pl.col("day") >= floor)
        previous = parts
    for day, left in by_day.items():  # event dates with no usable bar partition
        status = "PARTITION_REJECTED" if day in lake.rejected else "NO_BARS"
        for booked in (rows, opposite):
            booked.extend(unenriched(e, status, code_commit) for e in left["event_id"].to_list())
    expected = sorted(events["event_id"].to_list())
    frames = []
    for booked in (rows, opposite):
        frame = pl.DataFrame(booked, schema=ENRICHMENT_SCHEMA).sort("event_id")
        if frame["event_id"].to_list() != expected:
            raise RuntimeError("enrichment must return exactly the input event ids")
        frames.append(frame)
    return frames[0], frames[1], stats


def same_bar_dependence(events: pl.DataFrame, enrichment: pl.DataFrame) -> list[dict[str, Any]]:
    """Per session and direction: enriched events whose outcomes depend on the booking rule."""
    c = pl.col
    return (
        events.select("event_id", "session", "direction")
        .join(enrichment.filter(c("enrichment_status") == "OK"), on="event_id", how="inner")
        .group_by("session", "direction")
        .agg(
            pl.len().alias("events"),
            c("same_bar_rule_dependent").sum().alias("rule_dependent"),
            c("same_bar_rule_dependent").mean().alias("rule_dependent_share"),
            c("exit_depends_on_booking").sum().alias("exit_dependent"),
            c("exit_depends_on_booking").mean().alias("exit_dependent_share"),
            c("label_hit_depends_on_booking").sum().alias("label_hit_dependent"),
            c("label_hit_depends_on_booking").mean().alias("label_hit_dependent_share"),
        )
        .sort("session", "direction")
        .to_dicts()
    )


def crosscheck(
    events: pl.DataFrame, outcomes: pl.DataFrame, enrichment: pl.DataFrame
) -> dict[str, Any]:
    """Compare the replay's label path with the exporter's own outcomes. Read after the fact."""
    c = pl.col
    joined = (
        events.select("event_id", "event_kind", "direction")
        .join(outcomes, on="event_id", how="inner")
        .join(enrichment, on="event_id", how="inner")
        .filter(c("enrichment_status") == "OK")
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
        # Enriched decisions with no bar opening at exactly the two-minute control clock.
        ok_rows=joined.height,
        ok_rows_without_control=int(joined.filter(c("delayed_entry_ns").is_null()).height),
    )


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def code_files_sha256() -> dict[str, str]:
    """SHA-256 of every repository file this process loaded as a module, by repository path.

    This names the code that ran by its content. A commit hash alone does not: the checkout
    may hold uncommitted changes, and a local commit may not survive being regrouped.
    """
    loaded = {
        Path(file).resolve()
        for module in list(sys.modules.values())
        if (file := getattr(module, "__file__", None)) and file.endswith(".py")
    }
    return {
        str(file.relative_to(REPO)): _sha256(file)
        for file in sorted(loaded)
        if file.is_relative_to(REPO) and file.is_file()
    }


def main() -> int:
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
    try:
        export = read_fit_export(args.events_parquet)
    except ValueError as refused:
        parser.error(str(refused))
    # The export's lock is released. From here on the run works from what was read under it
    # and never goes back to the path, where another generation may be published meanwhile.
    events, outcomes, sidecar = export.events, export.outcomes, export.sidecar
    commit, dirty = detect_git_provenance(REPO)
    lake = Lake(args.data_root.resolve())
    frame, opposite, stats = build_enrichment(lake, events, code_commit=commit)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = dest / "table2_event_enrichment.parquet"
    frame.write_parquet(out, compression="zstd", statistics=True)
    sensitivity = dest / "table2_event_enrichment.favorable_first_sensitivity.parquet"
    opposite.write_parquet(sensitivity, compression="zstd", statistics=True)
    receipt = dict(
        schema_version="tier0.table2-event-enrichment-receipt.v1",
        source_under_test=str(source),
        # The commit checked out when this ran. With `git_dirty` the code is that commit plus
        # uncommitted changes; `code_files_sha256` names the files that were loaded either way.
        git_sha=commit,
        git_dirty=dirty,
        code_files_sha256=code_files_sha256(),
        fit_cutoff_ns=FIT_NS,
        wall_date=WALL,
        events_parquet=export.path,
        # The digest the exporter's verifier matched against the bytes, under the lock.
        events_parquet_sha256=sidecar["events_parquet_sha256"],
        events_rows=events.height,
        events_first_trade_date=str(events["trade_date"].min()),
        events_last_trade_date=str(events["trade_date"].max()),
        events_latest_label_end_ns=int(events.select(pl.col("label_end_ns").max()).item()),
        # Counted on a clock-only projection before any other column was read. The reader
        # refuses the whole export on one row outside FIT.
        events_clock_check=export.clock_check,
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
                "generation_id",
                "events_parquet_bytes",
            )
        },  # fmt: skip
        enrichment_parquet=str(out),
        enrichment_parquet_sha256=_sha256(out),
        enrichment_rows=frame.height,
        same_bar_booking="ADVERSE_FIRST",
        same_bar_booking_rule=(
            "Inside one 1-minute bar the adverse extreme is booked before the favorable one: "
            "a bar that touches both the stop and a favorable level counts as stopped. This "
            "is the exporter's own label convention. The opposite booking is a sensitivity "
            "only; nothing is calibrated from it and no ranking of sessions follows from "
            "these labels."
        ),
        same_bar_dependence_by_session_direction=same_bar_dependence(events, frame),
        favorable_first_sensitivity_parquet=str(sensitivity),
        favorable_first_sensitivity_parquet_sha256=_sha256(sensitivity),
        added_columns=[name for name in ENRICHMENT_SCHEMA if name != "event_id"],
        datasets=lake.receipt,
        broker_calls=0,
        **stats,
        **crosscheck(events, outcomes, frame),
    )
    (dest / "table2_event_enrichment.receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n"
    )
    print(json.dumps(receipt, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TIER0_DUCKDB_THREADS", "1")
    sys.exit(main())
