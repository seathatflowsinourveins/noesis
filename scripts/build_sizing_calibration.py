"""Build ADR-0046 sizing evidence from dated, read-only Alpaca SIP minute parquet."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tier0_sota import calibration as cal  # noqa: E402
from tier0_sota import engine  # noqa: E402
from tier0_sota.discovery import BAR_DURATION_NS  # noqa: E402
from tier0_sota.provenance import detect_git_provenance  # noqa: E402
from tier0_sota.release_digest import _source_files  # noqa: E402

MIN_TRADES = 1_000
MIN_SHARES = 1_000_000
RULE_PARAMETERS = {
    "min_trades": MIN_TRADES,
    "min_shares": MIN_SHARES,
    "LONG": "close > open",
    "SHORT": "close < open",
}
ARCHIVES = ("bars-1min-2020-2021", "bars-1min-bear-2022-2023", "bars-1min")
COLUMNS = ["symbol", "t_ns", "o", "h", "l", "c", "v", "n"]
type Event = tuple[str, str, str, str]
type Record = dict[str, Any]


def generator_code_digest(root: Path = ROOT) -> str:
    """SHA-256 over sha256sum records, in the release manifest's C-locale path order."""
    paths = [*_source_files(root / "src"), root / "scripts/build_sizing_calibration.py"]
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: os.fsencode(p.as_posix())):
        name = os.fsencode(path.relative_to(root).as_posix())
        cal.require(b"\n" not in name, "newline in source path")
        escaped = name.replace(b"\\", b"\\\\").replace(b"\r", b"\\r")
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest().encode()
        prefix = b"\\" if escaped != name else b""
        digest.update(prefix + checksum + b"  " + escaped + b"\n")
    return digest.hexdigest()


def source_partitions(raw: Path, last: date) -> list[Path]:
    cal.require(last < cal.HOLDOUT_FIRST_TRADE_DATE, "holdout source refused")
    days = []
    for archive in ARCHIVES:
        root = raw / archive
        if root.exists():
            cal.require(root.resolve() == raw.resolve() / archive, "redirected archive")
            for p in root.iterdir():
                if (
                    re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.name)
                    and date.fromisoformat(p.name) <= last
                ):
                    cal.require(p.is_dir() and not p.is_symlink(), "invalid day partition")
                    days.append(p)
    days.sort(key=lambda p: p.name)
    cal.require(
        bool(days) and len({p.name for p in days}) == len(days),
        "empty lake or overlapping day partitions",
    )
    return days


def et(ns: int) -> datetime:
    return datetime.fromtimestamp(ns // cal.NS, UTC).astimezone(cal.NY)


def read_partition(path: Path, expected: Record | None) -> tuple[pl.DataFrame, Record]:
    """Hash and decode the same bytes, including chunks with zero qualifying signals."""
    frames = []
    files = {}
    for file in sorted(path.glob("*.parquet")):
        cal.require(file.is_file() and not file.is_symlink(), "redirected parquet")
        data = file.read_bytes()
        files[file.name] = hashlib.sha256(data).hexdigest()
        if expected is not None:
            cal.require(
                expected["files"].get(file.name) == files[file.name],
                f"source SHA-256 mismatch: {file}",
            )
        frames.append(pl.read_parquet(data, columns=COLUMNS, parallel="none"))
    cal.require(bool(frames), f"empty partition: {path}")
    frame = pl.concat(frames)
    lo, hi, off_grid = frame.select(
        pl.col("t_ns").min(),
        pl.col("t_ns").max().alias("max"),
        (pl.col("t_ns") % BAR_DURATION_NS != 0).any().alias("off_grid"),
    ).row(0)
    cal.require(
        not off_grid
        and frame["t_ns"].null_count() == 0
        and et(lo).date().isoformat() == path.name == et(hi).date().isoformat(),
        f"source clock disagrees with partition: {path}",
    )
    part = path.relative_to(path.parents[1]).as_posix()
    # Direct cadence witness for one instrument (sparse instruments may skip minutes).
    first_chunk = frames[0]
    witness = first_chunk["symbol"][0]
    deltas = first_chunk.filter(pl.col("symbol") == witness)["t_ns"].unique().sort().diff()
    receipt = {
        "source_partition": part,
        "files": files,
        "bars": frame.height,
        "cadence_witness_symbol": witness,
        "minimum_observed_step_ns": deltas.min(),
        "first_open_et": et(lo).isoformat(),
        "last_open_et": et(hi).isoformat(),
        "first_close_et": et(lo + BAR_DURATION_NS).isoformat(),
        "last_close_et": et(hi + BAR_DURATION_NS).isoformat(),
    }
    if expected is not None:
        cal.require(expected == receipt, f"partition inventory mismatch: {part}")
    return frame.with_columns(
        (pl.col("t_ns") + BAR_DURATION_NS).alias("close_ns"), pl.lit(part).alias("partition")
    ), receipt


def trade_days(paths: list[Path], last: date, inventory: list[Record]) -> Iterator[pl.DataFrame]:
    """Join the evening and morning of one overnight window, even across two partitions."""
    evening: pl.DataFrame | None = None
    evening_day: date | None = None
    for path in paths:
        day = date.fromisoformat(path.name)
        cal.require(day <= last < cal.HOLDOUT_FIRST_TRADE_DATE, "out-of-window partition")
        bars, info = read_partition(path, None)
        inventory.append(info)
        boundary = int(datetime.combine(day, time(20), cal.NY).timestamp()) * cal.NS
        today = bars.filter(pl.col("close_ns") <= boundary)
        if evening is not None:
            if day == evening_day:
                today = pl.concat([evening, today])
            else:
                yield evening
        if today.height:
            yield today
        evening_day = day + timedelta(days=1)
        evening = None
        if evening_day <= last:
            after = bars.filter(pl.col("close_ns") > boundary)
            evening = after if after.height else None
    if evening is not None:
        yield evening


def qualifying_bars(bars: pl.DataFrame) -> pl.DataFrame:
    c = pl.col
    return bars.filter((c("n") >= MIN_TRADES) & (c("v") >= MIN_SHARES) & (c("c") != c("o")))


def sample(
    key: Event, at: int, ref: float, worst: float, worst_at: int, end: int, partition: str
) -> Record:
    symbol, side, session, day = key
    ref_price, worst_price = Decimal(str(ref)), Decimal(str(worst))
    return {
        "event_id": cal.event_id(*key),
        "symbol": symbol,
        "side": side,
        "session": session,
        "trade_date": day,
        "signal_bar_close_ns": at,
        "ref_price": str(ref_price),
        "worst_price": str(worst_price),
        "worst_bar_close_ns": worst_at,
        "label_end_ns": end,
        "adverse_excursion_pct": str(cal.excursion(side, ref_price, worst_price)),
        "source_partition": partition,
    }


def checked_bars(bars: pl.DataFrame) -> pl.DataFrame:
    # Identical observations from overlapping shards count once. Conflicting observations
    # make the first signal and its extremum ambiguous.
    bars = bars.unique()
    cal.require(bars.unique(["symbol", "t_ns"]).height == bars.height, "conflicting minute bars")
    cal.require(
        bars.select(
            pl.all_horizontal(pl.col(k).is_finite() & (pl.col(k) > 0) for k in ("o", "h", "l", "c"))
            .fill_null(False)
            .all()
        ).item(),
        "invalid OHLC price",
    )
    return bars.sort("close_ns")


def generate_events(bars: pl.DataFrame) -> tuple[list[Record], set[Event]]:
    """Batch construction: earliest qualifying row, then an extremum of a strict suffix."""
    signals = qualifying_bars(bars)
    selected = checked_bars(
        bars.filter(pl.col("symbol").is_in(signals["symbol"].unique().implode()))
    )
    groups = selected.partition_by("symbol", as_dict=True)
    seen: set[Event] = set()
    samples, excluded = [], set()
    for b in qualifying_bars(selected).iter_rows(named=True):
        at, ref, symbol = b["close_ns"], b["c"], b["symbol"]
        if engine.classify_us_equity_session_et(at - 1) == "CLOSED":
            continue
        session, day, end = cal.session_window(at)
        side = "LONG" if ref > b["o"] else "SHORT"
        key = (symbol, side, session, day.isoformat())
        if key in seen:
            continue
        seen.add(key)
        forward = groups[(symbol,)].filter(pl.col("close_ns").is_between(at, end, closed="right"))
        if forward.is_empty():
            excluded.add(key)
            continue
        prices = forward["l" if side == "LONG" else "h"]
        idx = prices.arg_min() if side == "LONG" else prices.arg_max()
        if idx is None:
            raise ValueError("missing forward extremum")
        price = prices[idx]
        worse = price < ref if side == "LONG" else price > ref
        samples.append(
            sample(
                key,
                at,
                ref,
                price if worse else ref,
                forward["close_ns"][idx] if worse else at,
                end,
                b["partition"],
            )
        )
    return samples, excluded


def replay_partition(bars: pl.DataFrame, last: date, active: dict[Event, Record]) -> None:
    """Independent chronological state machine. Update existing positions before new signals."""
    # Prune only symbols that cannot pass one of the two size thresholds anywhere today.
    possible = (
        bars.group_by("symbol")
        .agg(pl.col("n").max(), pl.col("v").max())
        .filter((pl.col("n") >= MIN_TRADES) & (pl.col("v") >= MIN_SHARES))
    )
    current = {(k[0], k[1]): state for k, state in active.items()}
    symbols = set(possible["symbol"]) | {k[0] for k in current}
    ordered = checked_bars(bars.filter(pl.col("symbol").is_in(symbols)))
    for sym, at, op, hi, lo, close, volume, trades, part in ordered.select(
        "symbol", "close_ns", "o", "h", "l", "c", "v", "n", "partition"
    ).iter_rows():
        for direction, price in (("LONG", lo), ("SHORT", hi)):
            state = current.get((sym, direction))
            if state is not None and at <= state["end"]:
                state["forward"] = True
                if (direction == "LONG" and price < state["worst"]) or (
                    direction == "SHORT" and price > state["worst"]
                ):
                    state.update(worst=price, worst_at=at)
        if trades < MIN_TRADES or volume < MIN_SHARES or op == close:
            continue
        if engine.classify_us_equity_session_et(at - 1) == "CLOSED":
            continue
        session, day, end = cal.session_window(at)
        if day > last:
            continue
        side = "SHORT" if close < op else "LONG"
        key = (sym, side, session, day.isoformat())
        if key not in active:
            state = dict(
                at=at, ref=close, worst=close, worst_at=at, end=end, part=part, forward=False
            )
            active[key] = current[(sym, side)] = state


def replay_verify(
    raw: Path, last: date, inventory: list[Record], samples: list[Record], excluded: set[Event]
) -> Record:
    unseen = {s["event_id"]: s for s in samples}
    remaining = excluded.copy()
    mismatches = len(samples) - len(unseen)
    active: dict[Event, Record] = {}
    paths = source_partitions(raw, last)
    for path, recorded in zip(paths, inventory, strict=True):
        bars, _ = read_partition(path, recorded)
        replay_partition(bars, last, active)
        end_of_day = (
            int(
                datetime.combine(
                    date.fromisoformat(path.name) + timedelta(days=1), time.min, cal.NY
                ).timestamp()
            )
            * cal.NS
        )
        for key, s in list(active.items()):
            if s["end"] > end_of_day and path != paths[-1]:
                continue  # Carry the evening signal through midnight into the next partition.
            del active[key]
            if s["forward"]:
                actual = sample(
                    key, s["at"], s["ref"], s["worst"], s["worst_at"], s["end"], s["part"]
                )
                mismatches += unseen.pop(actual["event_id"], None) != actual
            else:
                mismatches += key not in remaining
                remaining.discard(key)
    mismatches += len(unseen) + len(remaining)
    cal.require(mismatches == 0, f"chronological replay mismatches: {mismatches}")
    return {"replay_verified": True, "mismatches": mismatches}


def document(samples: list[Record], first: date, last: date, digest: str, generated: str) -> Record:
    groups: dict[cal.RowKey, list[Record]] = defaultdict(list)
    for s in samples:
        cal.require(s["symbol"] in cal.SYMBOL_CLASS_MAP_V1, f"unmapped lake symbol: {s['symbol']}")
        for key in cal.row_keys(s):
            groups[key].append(s)
    doc = {
        "schema_version": cal.SIZING_CALIBRATION_SCHEMA_VERSION,
        "generated_at_utc": generated,
        "method": dict(cal.METHOD),
        "source_window": {
            "first_trade_date": first.isoformat(),
            "last_trade_date": last.isoformat(),
        },
        "generator_code_digest": digest,
        "source_samples_sha256": cal.samples_digest(samples),
        "symbol_class_map_version": cal.SYMBOL_CLASS_MAP_VERSION,
        "symbol_class_map_sha256": cal.symbol_class_map_digest(),
        "rows": [cal.make_row(k, group) for k, group in sorted(groups.items())],
    }
    doc["payload_sha256"] = cal.payload_digest(doc)
    return doc


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Publish complete immutable bytes without exposing a partial file to concurrent readers.
    with TemporaryDirectory(dir=path.parent) as tmp:
        p = Path(tmp) / "document"
        p.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        p.replace(path)


def write_artifact(folder: Path, doc: Record, samples: list[Record]) -> Path:
    path = folder / f"sizing_calibration_{doc['payload_sha256']}.json"
    write_json(path.with_suffix(".samples.json"), sorted(samples, key=lambda s: s["event_id"]))
    write_json(path, doc)
    return path


def timestamp_evidence(inventory: list[Record]) -> Record:
    """Compare observed labels with the exchange endpoints and same-symbol minute cadence."""
    witnesses = []
    for partition in inventory:
        day = date.fromisoformat(Path(partition["source_partition"]).name)
        bounds = engine.us_equity_session_bounds_et(day)
        if (
            bounds is not None
            and bounds.source == "upstream"
            and partition["minimum_observed_step_ns"] == BAR_DURATION_NS
            and datetime.fromisoformat(partition["first_open_et"]) == bounds.pre_open
            and datetime.fromisoformat(partition["last_close_et"]) == bounds.post_close
        ):
            witnesses.append(partition["source_partition"])
    return {
        "field": "t_ns",
        "semantics": "bar_open_utc_ns",
        "duration_ns": BAR_DURATION_NS,
        "close": "t_ns + 60000000000",
        "verified_minute_alignment": True,
        "exchange_endpoint_and_cadence_matches": len(witnesses),
        "first_matching_partition": witnesses[0] if witnesses else None,
        "witness_criterion": (
            "First stored label equals pre-market open, last stored label plus one minute "
            "equals post-market close, and adjacent bars of one symbol are one minute apart."
        ),
        "upstream": "https://docs.alpaca.markets/us/docs/market-data-faq#how-are-bars-aggregated",
    }


def build(data_root: Path, last: date, output: Path, *, dry_run: bool) -> Path:
    raw = data_root / "prewall-lake/alpaca-sip/raw"
    paths = source_partitions(raw, last)
    inventory: list[Record] = []
    samples = []
    excluded = set()
    digest = generator_code_digest()
    git_sha, git_dirty = detect_git_provenance(ROOT)
    cal.require(re.fullmatch(r"[0-9a-f]{40}", git_sha) is not None, "unknown generator revision")
    for bars in trade_days(paths, last, inventory):
        events, no_forward = generate_events(bars)
        samples.extend(events)
        excluded.update(no_forward)
    replay = replay_verify(raw, last, inventory, samples, excluded)
    cal.require(digest == generator_code_digest(), "generator changed during run")
    now = datetime.now(UTC)
    doc = document(samples, date.fromisoformat(paths[0].name), last, digest, now.isoformat())
    frozen = data_root / "manifests/historical_extreme_mover_calibration_manifest.json"
    sessions = None
    if frozen.is_file():
        manifest = json.loads(frozen.read_bytes())["sessions"]
        sessions = {k: manifest[k] for k in ("holdout_start", "holdout_end")}
        cal.require(
            sessions
            == {
                "holdout_start": cal.HOLDOUT_FIRST_TRADE_DATE.isoformat(),
                "holdout_end": cal.HOLDOUT_LAST_TRADE_DATE.isoformat(),
            },
            "host holdout mismatch",
        )
    with TemporaryDirectory() as tmp:
        path = write_artifact(Path(tmp), doc, samples)
        status = cal.startup_check(
            path.parent,
            doc["payload_sha256"],
            expected_generator_code_digest=digest,
            release_root=ROOT,
        )
        cal.require(status["status"] == "ACCEPTED", f"consumer refusal: {status['reason']}")
        if not dry_run:
            return write_artifact(output, doc, samples)
    excluded_counts: Counter[cal.RowKey] = Counter()
    for symbol, side, session, _day in excluded:
        excluded_counts.update(cal.row_keys({"symbol": symbol, "side": side, "session": session}))
    summaries = {}
    eligible: Counter[str] = Counter()
    index = {s["event_id"]: s for s in samples}
    for row in doc["rows"]:
        kind, identity = row["key_kind"], row["key"]
        key = (kind, identity[kind], identity["side"], identity["session"])
        reason = cal.eligibility(row, [index[i] for i in row["event_ids"]])
        eligible[kind] += int(reason == "eligible")
        summaries["/".join(key)] = {
            "n_cal": row["n_cal"],
            "n_sessions": row["n_sessions"],
            "distance_pct": row["distance_pct"],
            "reason": reason,
            "excluded_no_forward_bar": excluded_counts.pop(key, 0),
        }
    for key, n in excluded_counts.items():
        summaries["/".join(key)] = {
            "n_cal": 0,
            "n_sessions": 0,
            "reason": "insufficient events",
            "distance_pct": None,
            "excluded_no_forward_bar": n,
        }
    summary = (
        "Eligible rows found. Per-lane consumer evidence remains due for 2d."
        if status["accepted_rows_count"]
        else "2d stays open. PR-G proceeds on FLOOR."
    )
    receipt = {
        "qualifying_rule_id": cal.QUALIFYING_RULE_ID,
        "parameters": RULE_PARAMETERS,
        "outcome_window": cal.OUTCOME_WINDOW,
        "source_window": doc["source_window"],
        "sessions": sessions,
        "research_manifest": frozen.name if sessions else None,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "generator_code_digest": digest,
        "payload_sha256": doc["payload_sha256"],
        "source_samples_sha256": doc["source_samples_sha256"],
        "symbol_class_map_version": doc["symbol_class_map_version"],
        "symbol_class_map_sha256": doc["symbol_class_map_sha256"],
        "generated_at_utc": doc["generated_at_utc"],
        "consumer": status,
        "bar_timestamp": timestamp_evidence(inventory),
        "source_root": raw.relative_to(data_root).as_posix(),
        "source_partitions": inventory,
        **replay,
        "distinct_events": len(samples),
        "excluded_no_forward_bar": len(excluded),
        "rows": summaries,
        "eligible_symbol_rows": eligible["symbol"],
        "eligible_class_rows": eligible["class"],
        "clause_2d": summary,
    }
    receipt_path = output / f"dry-run-{now:%Y%m%dT%H%M%SZ}.json"
    write_json(receipt_path, receipt)
    return receipt_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-last-trade-date", required=True, type=date.fromisoformat)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    data = Path(os.environ["TIER0_DATA_ROOT"])
    if not args.dry_run and args.output_dir is None:
        parser.error("--output-dir required for artifact generation")
    output = args.output_dir or ROOT / "docs/evidence/sizing-calibration"
    print(build(data, args.source_last_trade_date, output, dry_run=args.dry_run))


if __name__ == "__main__":
    main()
