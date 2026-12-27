#!/usr/bin/env python3
"""Build offline decision-quality and 24/5 preset manifests from a single local FIT export.

The events are a Table-2 export of `scripts/build_persymbol_mtf_playback_manifest.py`.
`--enrichment-parquet` joins the decision-time columns of
`scripts/enrich_table2_playback_events.py` on `event_id` and requires its v2 `--receipt-json`;
a plain export is supported without imputing any absent column. Historical TABLE2 rows carry
no managed exits (`MANAGED_EXIT_UNAVAILABLE`). Use a dedicated /tmp output directory; neither
the scanner nor the broker is contacted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, NamedTuple

import duckdb

import tier0_sota
from tier0_sota.decision_quality_calibration import (
    ASSUMED_PATH_COLUMNS,
    FIT_DAY,
    FIT_NS,
    MINUTE,
    NY,
    WALL,
    Event,
    Presets,
    Scorecard,
    build,
    publish,
    verify,
)

REPO = Path(__file__).resolve().parents[1]
SCHEMAS = REPO / "schemas"
BATCH = 4096
MAX_ROWS = 250_000
RECEIPT_SCHEMA = "tier0.table2-event-enrichment-receipt.v2"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
CLOCKS = (
    "signal_bar_close_ns",
    "label_end_ns",
    "feature_asof_ns",
    "trf_available_ns",
    "delayed_entry_ns",
)
ENRICHMENT_CLOCKS = ("feature_asof_ns", "trf_available_ns", "delayed_entry_ns")
STATUSES = (
    "OK",
    "THIN_HISTORY",
    "NO_BARS",
    "PARTITION_REJECTED",
    "NO_SIGNAL_BAR",
    "ENTRY_PRICE_MISMATCH",
    "SESSION_CLOSED",
    "NO_FORWARD_WINDOW",
)
EXPORT_COLUMNS = (
    "event_id",
    "symbol",
    "event_kind",
    "direction",
    "session",
    "trade_date",
    "signal_bar_close_ns",
    "label_end_ns",
    "entry_price",
    "stop_frac",
    "hit_1r",
    "hit_2r",
    "survived",
    "mfe_r",
    "reversal_hit",
    "label_truncated_at_wall",
    "natr_pit",
    "dvol_20d_pit",
    "dvol_definition",
    "liq_cohort",
    "code_commit",
    "wall_date",
    "fit_end_date",
    "window",
)
ENRICHMENT_COLUMNS = (
    "event_id",
    "enrichment_status",
    "feature_asof_ns",
    "quality_tier",
    "natr_daily_pit",
    "trf_available_ns",
    "trf_session",
    "trf_ratio",
    "volume_buildup_ratio",
    "bar_vol_ratio",
    "mtf_1m",
    "mtf_5m",
    "mtf_15m",
    "mtf_1h",
    "mtf_1d",
    "decisive_score",
    "disarmed",
    "wick_fraction",
    "extension_natr",
    "climax_idx",
    "brk_idx",
    "entry_idx",
    "delayed_entry_ns",
    "delayed_entry_price",
    "enrichment_code_commit",
)
ENRICHMENT_VALUE_COLUMNS = tuple(
    c
    for c in ENRICHMENT_COLUMNS
    if c not in ("event_id", "enrichment_status", "enrichment_code_commit")
)
SYMBOL_PATTERN = Event.model_json_schema()["properties"]["symbol"]["pattern"]
SEAL_COLS = ("trade_date", "window", "wall_date", "fit_end_date", "label_truncated_at_wall")


def _explicit_parquet(path: Path) -> Path:
    path = path.resolve(strict=True)
    if path.suffix != ".parquet" or not path.is_file() or any(c in str(path) for c in "*?[]"):
        raise ValueError("expected one explicit local Parquet file, not a glob")
    return path


def _stable(fd: Any) -> tuple[int, int, int]:
    now = os.fstat(fd.fileno())  # atime may move under a read; these three may not
    return now.st_size, now.st_mtime_ns, now.st_ctime_ns


def _validate_receipt_shape(receipt: Any) -> tuple[str, str]:
    if not isinstance(receipt, Mapping):
        raise ValueError("the enrichment receipt must be a JSON object")
    if receipt.get("schema_version") != RECEIPT_SCHEMA:
        raise ValueError("malformed enrichment receipt: unexpected schema_version")
    ev_sha = receipt.get("events_parquet_sha256")
    en_sha = receipt.get("enrichment_parquet_sha256")
    if (
        not isinstance(ev_sha, str)
        or not HEX64.fullmatch(ev_sha)
        or not isinstance(en_sha, str)
        or not HEX64.fullmatch(en_sha)
    ):
        raise ValueError("malformed enrichment receipt: invalid SHA-256 digests")
    return ev_sha, en_sha


class Joined(NamedTuple):
    """What `read_joined` hands on: the usable rows and what it counted on the way."""

    rows: list[dict[str, Any]]
    left_out: dict[str, int]  # rows not scored, by reason
    guards: dict[str, int]  # refusals counted before any value was read; each is 0 here
    inputs_sha256: dict[str, str]  # of the very bytes that were read


def read_joined(
    path: Path, enrichment: Path | None = None, *, receipt: Mapping[str, Any] | None = None
) -> Joined:
    """Rows of one Table-2 FIT export, joined with its enrichment on `event_id` when given.

    Read order:
    1. Receipt shape and pairing (before any file is opened): a joined read requires a v2
       enrichment receipt; a receipt without an enrichment file is refused.
    2. Open and hold file descriptors, hash raw bytes, and verify file stamps did not move.
    3. Compare both SHA-256 digests unsliced against the receipt before the first DESCRIBE.
    4. Footer-only refusals: retired assumed-path column names, closed export/enrichment
       column sets, exact `{event_id}` overlap, and expected column types.
    5. Coverage counts decoding `event_id` only.
    6. Clock-and-status pass projecting only clocks and `enrichment_status`: enforces `seal`,
       status vocabulary, OK feature clock, and skipped rows carrying no enrichment clock.
    7. Sealed dates and file stamp re-check.
    8. If any non-OK row was seen, verify no skipped row carries any enrichment value.
    9. Required `Event` columns, total reason counts, and bounded projection.
    """
    from tier0_sota.decision_quality_calibration import seal

    if enrichment is not None and receipt is None:
        raise ValueError("a joined enrichment read requires a verified enrichment receipt")
    if enrichment is None and receipt is not None:
        raise ValueError("an enrichment receipt names two files; give both")
    expected_digests: list[str] | None = None
    if receipt is not None:
        expected_digests = list(_validate_receipt_shape(receipt))

    paths = [_explicit_parquet(p) for p in (path, enrichment) if p is not None]
    with ExitStack() as stack:
        fds = [stack.enter_context(p.open("rb")) for p in paths]
        db = stack.enter_context(
            duckdb.connect(
                ":memory:",
                config={
                    "threads": "1",
                    "memory_limit": "1GB",
                    "autoload_known_extensions": "false",
                    "autoinstall_known_extensions": "false",
                },
            )
        )
        # Pin the inodes across the raw-byte digest, clock pass and bounded projection.
        # Darwin fd(4) duplicates the open descriptor. Never reopen the caller's path.
        fd_root = "/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"
        names = [f"{fd_root}/{fd.fileno()}" for fd in fds]
        stamps = [_stable(fd) for fd in fds]
        # Raw bytes only: a digest decodes no column.
        digests = [hashlib.file_digest(fd, "sha256").hexdigest() for fd in fds]
        # file_digest leaves the stream position unspecified. Darwin fd(4) shares it.
        # DuckDB uses positional reads for the Parquet scan. Keep the original inode.
        for fd in fds:
            fd.seek(0)
        if stamps != [_stable(fd) for fd in fds]:
            raise ValueError("FIT input changed while it was hashed")
        if expected_digests is not None and digests != expected_digests:
            raise ValueError("the inputs are not the files the enrichment receipt names")
        kinds = ("events_parquet_sha256", "enrichment_parquet_sha256")
        inputs = dict(zip(kinds[: len(digests)], digests, strict=True))

        def one(query: str, parameters: Sequence[Any]) -> tuple[Any, ...]:
            found = db.execute(query, list(parameters)).fetchone()
            if found is None:
                raise ValueError("FIT input query returned no row")
            return found

        def describe(name: str) -> dict[str, str]:
            rows = db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [name]).fetchall()
            return {column: typ for column, typ, *_ in rows}

        # Footer-only refusals before any data page is decoded.
        schema = describe(names[0])
        retired_export = sorted(set(schema) & set(ASSUMED_PATH_COLUMNS))
        if retired_export:
            raise ValueError(
                f"retired assumed-path columns in Table-2 input: {', '.join(retired_export)}"
            )
        extra_export = sorted(set(schema) - set(EXPORT_COLUMNS))
        if extra_export:
            raise ValueError(
                f"unexpected columns outside Table-2 export schema: {', '.join(extra_export)}"
            )
        source = "read_parquet(?)"
        if enrichment is not None:
            added = describe(names[1])
            retired_union = sorted((set(schema) | set(added)) & set(ASSUMED_PATH_COLUMNS))
            if retired_union:
                raise ValueError(
                    f"retired assumed-path columns in Table-2 input: {', '.join(retired_union)}"
                )
            extra_enrichment = sorted(set(added) - set(ENRICHMENT_COLUMNS))
            if extra_enrichment:
                raise ValueError(
                    f"unexpected columns outside enrichment schema: {', '.join(extra_enrichment)}"
                )
            if set(schema) & set(added) != {"event_id"} or "enrichment_status" not in added:
                raise ValueError("enrichment may share only event_id with the Table-2 export")
            schema |= added
        expected = {
            "signal_bar_close_ns": "BIGINT",
            "label_end_ns": "BIGINT",
            "trade_date": "DATE",
            "window": "VARCHAR",
            "wall_date": "DATE",
            "fit_end_date": "DATE",
            "label_truncated_at_wall": "BOOLEAN",
        }
        expected.update({col: "BIGINT" for col in CLOCKS if col in schema})
        if "enrichment_status" in schema:
            expected["enrichment_status"] = "VARCHAR"
        if any(schema.get(col) != typ for col, typ in expected.items()):
            raise ValueError("invalid Table-2 FIT seal column types")

        if enrichment is not None:
            source = "read_parquet(?) AS e JOIN read_parquet(?) AS x USING (event_id)"
            counts = one(
                "SELECT (SELECT count(*) FROM read_parquet(?)),"
                " (SELECT count(DISTINCT event_id) FROM read_parquet(?)),"
                " (SELECT count(*) FROM read_parquet(?)),"
                " (SELECT count(DISTINCT event_id) FROM read_parquet(?)),"
                " (SELECT count(*) FROM read_parquet(?) AS e"
                " JOIN read_parquet(?) AS x USING (event_id))",
                [names[0], names[0], names[1], names[1], *names],
            )
            if len(set(counts)) != 1:
                raise ValueError("enrichment must cover exactly the export's event ids")

        # Clock-and-status pass projecting only clocks and status (zero value columns).
        scored_by_status = "enrichment_status" in schema
        clocks = [c for c in CLOCKS if c in schema]
        projected = clocks + ["enrichment_status"] * scored_by_status
        cursor = db.execute(
            f"SELECT {', '.join(f'"{c}"' for c in projected)} FROM {source}",  # noqa: S608 - model-defined projection names
            names,
        )

        def refusal(row: dict[str, Any]) -> str | None:
            try:
                seal([row])
            except ValueError as why:
                return str(why)
            if scored_by_status:
                st = row["enrichment_status"]
                if st is None or st not in STATUSES:
                    return "enrichment status outside its vocabulary"
                if st == "OK" and row.get("feature_asof_ns") is None:
                    return "enriched row without its feature clock"
                if st != "OK" and any(row.get(c) is not None for c in ENRICHMENT_CLOCKS):
                    return "skipped row carrying an enrichment clock"
            return None

        count, refused = 0, Counter[str]()
        saw_non_ok = False
        while batch := cursor.fetchmany(BATCH):
            count += len(batch)
            for values in batch:
                row = dict(zip(projected, values, strict=True))
                if scored_by_status and row["enrichment_status"] != "OK":
                    saw_non_ok = True
                why = refusal(row)
                if why is not None:
                    refused[why] += 1
        if count == 0:
            raise ValueError("empty FIT export")
        guards: dict[str, int] = dict(
            rows_checked=count,
            rows_refused_on_a_clock=sum(refused.values()),
        )
        if refused:
            listed = "; ".join(f"{why} ({n} rows)" for why, n in sorted(refused.items()))
            raise ValueError(f"FIT clock and status rules refuse the input: {listed}")

        # Sealed dates of every export row.
        (guards["rows_outside_fit"],) = one(
            'SELECT count(*) FROM read_parquet(?) WHERE "trade_date" IS NULL'
            ' OR "trade_date" > ? OR "window" IS DISTINCT FROM \'FIT\''
            ' OR "wall_date" IS DISTINCT FROM ? OR "fit_end_date" IS DISTINCT FROM ?'
            ' OR "label_truncated_at_wall" IS DISTINCT FROM FALSE',
            [names[0], FIT_DAY, date.fromisoformat(WALL), FIT_DAY],
        )
        if guards["rows_outside_fit"]:
            raise ValueError(
                f"non-FIT Table-2 row; outcome projection not permitted "
                f"({guards['rows_outside_fit']} rows)"
            )
        if stamps != [_stable(fd) for fd in fds]:
            raise ValueError("FIT input changed during clock scan")

        # Verified skipped rows may carry no enrichment value.
        guards["skipped_rows_carrying_a_value"] = 0
        if saw_non_ok and enrichment is not None:
            val_cols = [c for c in ENRICHMENT_VALUE_COLUMNS if c in schema]
            if val_cols:
                any_val = " OR ".join(f'"{c}" IS NOT NULL' for c in val_cols)
                (guards["skipped_rows_carrying_a_value"],) = one(
                    f"SELECT count(*) FROM read_parquet(?) "  # noqa: S608 - closed column literal
                    f"WHERE \"enrichment_status\" IS DISTINCT FROM 'OK' AND ({any_val})",
                    [names[1]],
                )
            if guards["skipped_rows_carrying_a_value"]:
                raise ValueError(
                    f"{guards['skipped_rows_carrying_a_value']} skipped rows carrying a value"
                )

        columns = [
            c for c, field in Event.model_fields.items() if c in schema or field.is_required()
        ]
        if any(c not in schema for c in columns):
            raise ValueError("missing required Table-2 event columns")
        status = '"enrichment_status"' if scored_by_status else "'OK'"
        reason = (
            f'CASE WHEN "session" IS NULL OR "symbol" IS NULL THEN \'NULL_IDENTITY\' '
            f"WHEN \"session\" = 'CLOSED' THEN 'SESSION_CLOSED' "
            f"WHEN NOT regexp_full_match(\"symbol\", '{SYMBOL_PATTERN}') THEN 'UNSUPPORTED_SYMBOL' "
            f"WHEN {status} <> 'OK' THEN {status} ELSE 'SCORED' END"
        )
        grouped = {
            str(why): int(n)
            for why, n in db.execute(
                f"SELECT {reason} AS why, count(*) FROM {source} GROUP BY 1",  # noqa: S608 - fixed text
                names,
            ).fetchall()
        }
        if grouped.get("NULL_IDENTITY", 0):
            raise ValueError("FIT export carries a null session or symbol")
        kept = grouped.pop("SCORED", 0)
        skipped = grouped
        if kept > MAX_ROWS:
            raise ValueError("FIT input exceeds bounded decision budget")
        cursor = db.execute(
            f"SELECT {', '.join(f'"{c}"' for c in columns)} FROM {source} "  # noqa: S608 - model-defined projection names
            f"WHERE {reason} = 'SCORED'",
            names,
        )
        out = []
        while batch := cursor.fetchmany(BATCH):
            out.extend(dict(zip(columns, row, strict=True)) for row in batch)
            if len(out) > kept:
                raise ValueError("FIT export changed during projection")
        if len(out) != kept or stamps != [_stable(fd) for fd in fds]:
            raise ValueError("FIT input changed during outcome projection")
        return Joined(out, skipped, guards, inputs)


def synthetic_events(samples: int = 48) -> list[dict[str, Any]]:
    rows = []
    base = int(datetime(2026, 9, 30, 12, tzinfo=NY).timestamp()) * 10**9
    trf = int(datetime(2026, 9, 29, 20, tzinfo=NY).timestamp()) * 10**9
    for direction in ("LONG", "SHORT"):
        sign = 1 if direction == "LONG" else -1
        for session, kind in (
            ("PRE_MARKET", "IGNITION"),
            ("RTH", "IGNITION"),
            ("AFTER_HOURS", "REVERSAL"),
            ("OVERNIGHT", "REENTRY"),
        ):
            for i in range(samples):
                ts = base + i * 4 * MINUTE
                rows.append(
                    dict(
                        event_id=f"{direction}:{session}:{i}",
                        symbol="SYNTH",
                        event_kind=kind,
                        direction=direction,
                        session=session,
                        liq_cohort="SYNTHETIC",
                        quality_tier="TIER_2_MID_INSTITUTIONAL_LIQUID",
                        signal_bar_close_ns=ts,
                        label_end_ns=ts + 3 * MINUTE,
                        entry_price=100.0,
                        natr_daily_pit=0.02,
                        hit_1r=None if kind == "REVERSAL" else i % 3 != 0,
                        reversal_hit=i % 3 != 0 if kind == "REVERSAL" else None,
                        mfe_r=None if kind == "REVERSAL" else 1.8,
                        replay_mfe_r=1.8,
                        feature_asof_ns=ts,
                        trf_available_ns=trf,
                        trf_session="2026-09-29",
                        trf_ratio=0.36,
                        volume_buildup_ratio=2.8,
                        mtf_1m=direction,
                        mtf_5m=direction,
                        mtf_15m=direction,
                        mtf_1h=direction,
                        mtf_1d=direction,
                        bar_vol_ratio=4.0,
                        decisive_score=60.0 if i % 5 == 0 else 80.0,
                        delayed_entry_ns=ts + 2 * MINUTE,
                        delayed_entry_price=100 + sign * (0.15 + (i % 7) * 0.015),
                        exit_price=100 + sign * (0.45 if i % 3 else -0.25),
                        exit_ns=ts + 3 * MINUTE,
                        lead_bars=i % 5 + 1,
                        wick_fraction=0.45,
                        extension_natr=2.5,
                        climax_idx=3,
                        brk_idx=5,
                        entry_idx=5,
                        prior_exit_ns=ts - 2 * MINUTE,
                        cooldown_bars=2,
                        realized_r=0.6 if i % 3 else -0.2,
                        mae_r=0.3,
                        gain_protect_triggered=i % 3 != 0,
                        gain_protect_saved_bps=8.0 if i % 3 else 0.0,
                        adverse_cut_saved_bps=4.0 if i % 3 == 0 else 0.0,
                        fast_sell=i % 4 == 0,
                        adverse_flip=i % 3 == 0,
                        disarmed=i % 5 == 0,
                        stop_first=i % 3 == 0,
                        spread_bps="5",
                        trail_required_pct="0.0070",
                        ema_vwap_break_bars=2,
                        adverse_cut_r="0.30",
                        fast_sell_trigger_r="0.45",
                        gain_arm_r="1.00",
                        gain_lock_r="0.45",
                    )
                )
    return rows


CAVEAT = (
    "Managed exits are unavailable on historical Table-2 rows (MANAGED_EXIT_UNAVAILABLE) until "
    "verified native engine fills exist in a separate preregistered study. Hit-rate fields, "
    "the empirical-Bayes prior and risk monitoring use the exporter's adverse-first one-minute "
    "+1R labels, carry no per-row ambiguity mark, and supply no promotion evidence. These rows "
    "are shadow-only and support no ranking of sessions."
)

PAIR_COUNTS = (
    "control_pairs",
    "control_at_exit",
    "control_after_exit",
    "control_without_managed_exit",
    "triggered_without_control",
    "control_refused",
)


def checked(score: Scorecard, joined: Joined | None) -> dict[str, Any]:
    """What was counted on the way to these numbers: guards, input digests, control pairs."""
    pairs = {name: sum(getattr(s.metrics, name) for s in score.slices) for name in PAIR_COUNTS}
    return dict(
        guard_counts=None
        if joined is None
        else joined.guards | {"control_pairs_refused_by_the_predicate": pairs["control_refused"]},
        inputs_sha256=None if joined is None else joined.inputs_sha256,
        triggered=sum(s.triggered for s in score.slices),
        control_pair_counts=pairs,
    )


def evidence(
    score: Scorecard,
    presets: Presets,
    receipt: dict[str, Any] | None,
    joined: Joined | None = None,
) -> dict[str, Any]:
    """Per-tier cells and situation presets; the per-symbol detail stays in the manifests."""
    calibrated = [p for p in presets.presets if p.status == "CALIBRATED_SHADOW"]
    return dict(
        caveat=CAVEAT,
        schema_version="tier0.prewall-early-entry-evidence.v2",
        generated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        source=score.source,
        window=score.window,
        fit_cutoff_ns=score.fit_cutoff_ns,
        wall_date=score.wall_date,
        holdout_outcome_reads=score.holdout_outcome_reads,
        broker_calls=score.broker_calls,
        promotion_eligible=score.promotion_eligible,
        n_trials_total=score.n_trials_total,
        receipt=receipt,
        decisions=sum(s.samples for s in score.slices),
        rows_left_out_by_reason={} if joined is None else joined.left_out,
        **checked(score, joined),
        symbol_slices=len(score.slices),
        symbol_slices_by_status=dict(Counter(s.metrics.status for s in score.slices)),
        symbol_presets=len(presets.presets),
        symbol_presets_calibrated=len(calibrated),
        situations_by_status=dict(Counter(s.status for s in presets.situations)),
        cohorts=[c.model_dump(mode="json") for c in score.cohorts],
        situations=[s.model_dump(mode="json") for s in presets.situations if s.samples],
        sessions_without_prewall_bars=sorted(
            {s.session for s in presets.situations if s.status == "NOT_VALIDATED_NO_PREWALL_BARS"}
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--synthetic-smoke", action="store_true")
    inputs.add_argument("--events-parquet", type=Path)
    parser.add_argument("--enrichment-parquet", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--n-trials-total", type=int, default=1)
    parser.add_argument("--receipt-json", type=Path)
    parser.add_argument("--evidence-json", type=Path)
    args = parser.parse_args()
    source = Path(tier0_sota.__file__).resolve()
    if not source.is_relative_to(REPO):
        parser.error(f"tier0_sota resolves to {source}, outside {REPO}; set PYTHONPATH=src")
    if os.environ.get("TIER0_DUCKDB_THREADS", "1") != "1":
        parser.error("TIER0_DUCKDB_THREADS must be 1")
    if args.synthetic_smoke and (
        args.receipt_json is not None or args.enrichment_parquet is not None
    ):
        parser.error("--synthetic-smoke accepts neither --enrichment-parquet nor --receipt-json")
    dest = args.output_dir.resolve()
    root = Path("/tmp").resolve()  # noqa: S108 - explicit scratch boundary
    protected = [
        Path(p).resolve()
        for name in ("TIER0_DATA_ROOT", "TIER0_MANIFEST_DIR")
        if (p := os.environ.get(name))
    ]
    if (
        dest == root
        or not dest.is_relative_to(root)
        or any(dest.is_relative_to(p) or p.is_relative_to(dest) for p in protected)
    ):
        parser.error("use a dedicated directory under /tmp, outside scanner roots")
    receipt = None
    if args.receipt_json is not None:
        loaded = json.loads(args.receipt_json.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError("the enrichment receipt must be a JSON object")
        receipt = loaded
    joined = None
    if not args.synthetic_smoke:
        joined = read_joined(args.events_parquet, args.enrichment_parquet, receipt=receipt)
    rows = synthetic_events() if joined is None else joined.rows
    skipped = {} if joined is None else joined.left_out
    manifests = build(
        rows,
        source="SYNTHETIC" if args.synthetic_smoke else "TABLE2",
        n_trials_total=args.n_trials_total,
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, manifest in zip(
        ("decision_quality_scorecard.json", "lossless_24x5_preset_calibration.json"),
        manifests,
        strict=True,
    ):
        path = dest / name
        digest = publish(path, manifest, schema_dir=SCHEMAS)
        if verify(path, schema_dir=SCHEMAS, expected_schema=manifest.schema_version) != manifest:
            raise ValueError("manifest readback does not match source")
        print(f"{name}: schema errors=0 SHA-256={digest}")
    if args.evidence_json is not None:
        summary = evidence(manifests[0], manifests[1], receipt, joined)
        args.evidence_json.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(f"evidence: {args.evidence_json}")
    print(f"rows used={len(rows)} left out={json.dumps(skipped, sort_keys=True)}")
    print(
        f"FIT cutoff={FIT_NS} holdout outcome reads={manifests[0].holdout_outcome_reads} "
        f"broker calls={manifests[0].broker_calls}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
