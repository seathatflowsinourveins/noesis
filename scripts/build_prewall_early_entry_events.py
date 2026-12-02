#!/usr/bin/env python3
"""Replay early-entry decisions over the pre-wall 1m bar lake and export enriched FIT events.

Reads only day partitions dated at or before the FIT end (2026-10-01) and only bars that
close at or before 2026-10-01 20:00 America/New_York. Writes one Parquet file in the
Table-2 event shape plus a receipt naming every dataset read and the latest timestamp read
from it. Neither the scanner, a manifest directory nor a broker is contacted.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

import tier0_sota
from tier0_sota import discovery as disc
from tier0_sota.decision_quality_calibration import FIT_DAY, FIT_NS, MINUTE, NY, WALL
from tier0_sota.early_entry_replay import (
    MIN_DVOL_20D,
    MIN_PRICE,
    MIN_PRIOR_SESSIONS,
    WARMUP_BARS,
    PitContext,
    replay_symbol_day,
)

REPO = Path(__file__).resolve().parents[1]
BARS = Path("alpaca-sip/raw/bars-1min")
SHORT_VOLUME = Path("public-tables/short_volume.parquet")
HISTORY_SESSIONS = 25  # sessions kept behind each trade date for the point-in-time table
NATR_SESSIONS = 14
SYMBOL = re.compile(r"^[A-Z][A-Z0-9.\-]{0,14}$")
EVENT_SCHEMA: dict[str, Any] = {
    "event_id": pl.String, "symbol": pl.String, "event_kind": pl.String,
    "direction": pl.String, "session": pl.String, "liq_cohort": pl.String,
    "quality_tier": pl.String, "trade_date": pl.Date, "signal_bar_close_ns": pl.Int64,
    "label_end_ns": pl.Int64, "entry_price": pl.Float64, "stop_frac": pl.Float64,
    "natr_pit": pl.Float64, "dvol_20d_pit": pl.Float64, "hit_1r": pl.Boolean,
    "mfe_r": pl.Float64, "feature_asof_ns": pl.Int64, "trf_available_ns": pl.Int64,
    "trf_session": pl.String, "trf_ratio": pl.Float64, "volume_buildup_ratio": pl.Float64,
    "bar_vol_ratio": pl.Float64, "mtf_1m": pl.String, "mtf_5m": pl.String,
    "mtf_15m": pl.String, "mtf_1h": pl.String, "mtf_1d": pl.String,
    "delayed_entry_ns": pl.Int64, "delayed_entry_price": pl.Float64,
    "exit_price": pl.Float64, "exit_cause": pl.String, "lead_bars": pl.Int64,
    "wick_fraction": pl.Float64, "extension_natr": pl.Float64, "climax_idx": pl.Int64,
    "brk_idx": pl.Int64, "entry_idx": pl.Int64, "prior_exit_ns": pl.Int64,
    "cooldown_bars": pl.Int64, "realized_r": pl.Float64, "mae_r": pl.Float64,
    "gain_protect_triggered": pl.Boolean, "gain_protect_saved_bps": pl.Float64,
    "adverse_cut_saved_bps": pl.Float64, "fast_sell": pl.Boolean,
    "adverse_flip": pl.Boolean, "decisive_score": pl.Float64, "disarmed": pl.Boolean,
    "stop_first": pl.Boolean, "trail_required_pct": pl.String,
    "ema_vwap_break_bars": pl.Int64, "adverse_cut_r": pl.String,
    "fast_sell_trigger_r": pl.String, "gain_arm_r": pl.String, "gain_lock_r": pl.String,
    "code_commit": pl.String, "window": pl.String, "wall_date": pl.Date,
    "fit_end_date": pl.Date, "label_truncated_at_wall": pl.Boolean,
}  # fmt: skip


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

    def bars(self, day: date) -> pl.DataFrame | None:
        if day > FIT_DAY:
            raise ValueError("bar partition after the FIT end is never opened")
        folder = self.root / BARS / day.isoformat()
        if not folder.is_dir():
            return None
        files = sorted(folder.glob("*.parquet"))
        frame = (
            pl.read_parquet(files, columns=["symbol", "t_ns", "o", "h", "l", "c", "v"])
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
            (c("v") * c("c")).sum().alias("dvol"),
        )
        .with_columns(pl.lit(day).alias("day"))
    )


def _pit_table(history: pl.DataFrame, prior: date) -> pl.DataFrame:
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
            c("dvol").tail(MIN_PRIOR_SESSIONS).mean().alias("dvol_20d_pit"),
            c("vol").tail(MIN_PRIOR_SESSIONS).mean().alias("mean_20d_vol"),
            c("natr_d").tail(NATR_SESSIONS).mean().alias("natr_pit"),
            pl.len().alias("prior_sessions"),
        )
        .filter(
            (c("last_day") == prior)
            & (c("prior_sessions") >= MIN_PRIOR_SESSIONS)
            & (c("prior_close") >= MIN_PRICE)
            & (c("dvol_20d_pit") >= MIN_DVOL_20D)
            & (c("natr_pit") > 0)
        )
    )


def _candidates(bars: pl.DataFrame, day: date) -> list[str]:
    """Symbols with at least one bar that can pass a trigger. A superset; never a decision.

    `bars` carries `mean_20d_vol`. Thresholds sit a little under the replay's own so that
    float noise cannot drop a symbol the replay would have kept.
    """
    c = pl.col
    ts = (
        pl.from_epoch("t_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
    )
    close_m = ts.dt.hour().cast(pl.Int32) * 60 + ts.dt.minute().cast(pl.Int32) + 1
    rth_close = disc.xnys_rth_close_minute_et(day)
    sess = (
        pl.when(close_m <= 570)
        .then(pl.lit("PRE_MARKET"))
        .when(close_m <= rth_close)
        .then(pl.lit("RTH"))
        .otherwise(pl.lit("AFTER_HOURS"))
    )
    framed = bars.sort("symbol", "t_ns").with_columns(close_m.alias("close_m"), sess.alias("sess"))
    base = c("v").shift(1).rolling_mean(20, min_samples=1).over("symbol")
    expected = disc.tod_expected_volume_fraction_expr(c("close_m"), c("sess"), rth_close_m=960)
    hit = (
        framed.with_columns(base.alias("base"))
        .with_columns(
            (c("v").rolling_sum(5, min_samples=1).over("symbol", "sess") / 5.0 / c("base")).alias(
                "buildup"
            ),
            (c("v").cum_sum().over("symbol") / c("mean_20d_vol") / expected).alias("tod"),
            ((c("c") / c("o").first().over("symbol") - 1.0) * 100.0).abs().alias("move"),
            pl.int_range(0, pl.len()).over("symbol").alias("row"),
        )
        .filter(c("row") >= WARMUP_BARS)
        .filter((c("buildup") >= 1.75) & (c("tod") >= 2.45) & c("move").is_between(1.45, 8.05))
    )
    return sorted(hit["symbol"].unique().to_list())


def build_events(
    lake: Lake, *, start: date, end: date, code_commit: str, prefilter: bool = True
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Replay every eligible symbol-day. `prefilter=False` replays all of them, as a check."""
    if not start <= end <= FIT_DAY:
        raise ValueError("replay window must end at or before the FIT end")
    calendar = disc.get_xnys_calendar()
    sessions = [s.date() for s in calendar.sessions_in_range(str(start), str(end))]
    lead = calendar.sessions_window(str(sessions[0]), -(HISTORY_SESSIONS + 1))
    warmup = [s.date() for s in lead][:-1]
    trf = lake.off_exchange_volume(warmup[0], sessions[-1])
    history = pl.DataFrame()
    events: list[dict[str, Any]] = []
    stats = dict(days=0, missing_days=0, symbol_days=0, skipped_symbols=0)
    for day in [*warmup, *sessions]:
        bars = lake.bars(day)
        if bars is None or bars.height == 0:
            stats["missing_days"] += 1
            continue
        if day in sessions and history.height:
            prior = calendar.previous_session(str(day)).date()
            pit = _pit_table(history, prior)
            off = trf.filter(pl.col("day") == prior.isoformat()).select("symbol", "trf_volume")
            pit = pit.join(off, on="symbol", how="left").with_columns(
                (pl.col("trf_volume") / pl.col("last_vol")).alias("trf_ratio")
            )
            eligible = bars.join(pit.select("symbol", "mean_20d_vol"), on="symbol", how="inner")
            keep = _candidates(eligible, day) if prefilter else sorted(pit["symbol"].to_list())
            stats["skipped_symbols"] += sum(not SYMBOL.match(s) for s in keep)
            keep = [s for s in keep if SYMBOL.match(s)]
            context = {row["symbol"]: row for row in pit.iter_rows(named=True)}
            parts = (
                eligible.drop("mean_20d_vol")
                .filter(pl.col("symbol").is_in(keep))
                .partition_by("symbol", as_dict=True)
            )
            for (symbol,), frame in sorted(parts.items()):
                row = context[symbol]
                ratio = row["trf_ratio"]
                known = ratio is not None and 0.0 <= ratio <= 1.0
                events.extend(
                    replay_symbol_day(
                        frame,
                        ctx=PitContext(
                            symbol=str(symbol),
                            trade_date=day,
                            prior_close=float(row["prior_close"]),
                            dvol_20d_pit=float(row["dvol_20d_pit"]),
                            mean_20d_vol=float(row["mean_20d_vol"]),
                            natr_pit=float(row["natr_pit"]),
                            prior_sessions=int(row["prior_sessions"]),
                            trf_ratio=float(ratio) if known else None,
                            trf_session=prior.isoformat() if known else None,
                            # FINRA posts a session's file that evening; T+1 pre-market open.
                            trf_available_ns=_ns(day, 4) if known else None,
                        ),
                        code_commit=code_commit,
                    )
                )
            stats["days"] += 1
            stats["symbol_days"] += len(keep)
        history = pl.concat([history, _daily(bars, day)]) if history.height else _daily(bars, day)
        floor = sorted(history["day"].unique().to_list())[-HISTORY_SESSIONS:][0]
        history = history.filter(pl.col("day") >= floor)
    frame = pl.DataFrame(
        [{k: e.get(k) for k in EVENT_SCHEMA} for e in events], schema=EVENT_SCHEMA
    ).sort("trade_date", "symbol", "signal_bar_close_ns", "event_kind", "direction", "event_id")
    return frame, stats


def _git(*args: str) -> str:
    return subprocess.run(  # noqa: S603 - fixed argv, no shell
        ["git", *args],  # noqa: S607 - git resolved from PATH like the other repo scripts
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", default=FIT_DAY, type=date.fromisoformat)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=disc.DEFAULT_MARKET_DATA_ROOT)
    parser.add_argument("--no-prefilter", action="store_true", help="replay every symbol-day")
    args = parser.parse_args()
    source = Path(tier0_sota.__file__).resolve()
    if not source.is_relative_to(REPO):
        parser.error(f"tier0_sota resolves to {source}, outside {REPO}; set PYTHONPATH=src")
    if pl.thread_pool_size() != 1:
        parser.error("POLARS_MAX_THREADS must be 1")
    dest = args.output_dir.resolve()
    scratch = Path("/tmp").resolve()  # noqa: S108 - explicit scratch boundary
    if dest == scratch or not dest.is_relative_to(scratch):
        parser.error("use a dedicated directory under /tmp")
    commit, dirty = _git("rev-parse", "HEAD"), bool(_git("status", "--porcelain"))
    lake = Lake(args.data_root.resolve())
    frame, stats = build_events(
        lake,
        start=args.start,
        end=args.end,
        code_commit=commit,
        prefilter=not args.no_prefilter,
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    out = dest / "prewall_early_entry_events.parquet"
    frame.write_parquet(out, compression="zstd", statistics=True)
    latest = int(frame.select(pl.col("label_end_ns").max()).item()) if frame.height else 0
    receipt = dict(
        schema_version="tier0.prewall-early-entry-events-receipt.v1",
        source_under_test=str(source),
        git_sha=commit,
        git_dirty=dirty,
        window_start=args.start.isoformat(),
        window_end=args.end.isoformat(),
        fit_cutoff_ns=FIT_NS,
        wall_date=WALL,
        latest_label_end_ns=latest,
        latest_label_end_inside_fit=latest <= FIT_NS,
        datasets=lake.receipt,
        prefilter=not args.no_prefilter,
        events=frame.height,
        events_by_kind_direction=sorted(
            frame.group_by("event_kind", "direction").len().iter_rows()
        ),
        broker_calls=0,
        **stats,
    )
    (dest / "prewall_early_entry_events.receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n"
    )
    print(json.dumps(receipt, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TIER0_DUCKDB_THREADS", "1")
    sys.exit(main())
