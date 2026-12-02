#!/usr/bin/env python3
"""Build offline decision-quality and 24/5 preset manifests from a single local FIT export.

The events are a Table-2 export of `scripts/build_persymbol_mtf_playback_manifest.py`.
`--enrichment-parquet` joins the columns of `scripts/enrich_table2_playback_events.py` on
`event_id`; a plain export is supported without imputing any absent outcome. Use a dedicated
/tmp output directory; neither the scanner nor the broker is contacted.
`--evidence-json` also writes the compact per-tier evidence that is kept in the repository.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from contextlib import ExitStack
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

import tier0_sota
from tier0_sota.decision_quality_calibration import (
    FIT_DAY,
    FIT_NS,
    MANAGED_OUTCOMES,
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
CLOCKS = (
    "signal_bar_close_ns",
    "label_end_ns",
    "feature_asof_ns",
    "trf_available_ns",
    "prior_exit_ns",
    "delayed_entry_ns",
    "exit_ns",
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


def read_joined(
    path: Path, enrichment: Path | None = None
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Rows of one Table-2 FIT export, joined with its enrichment on `event_id` when given.

    The enrichment may share only `event_id` with the export and must cover exactly its
    event ids, so the join can neither add, drop nor overwrite anything the exporter wrote.
    Returns the usable rows and a count of the rows left out, by reason: a `CLOSED` session
    has no session preset, a symbol outside the event model's pattern has no slice, and an
    event the enrichment could not complete carries its reason in `enrichment_status`.
    """
    from tier0_sota.decision_quality_calibration import seal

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
        # Pin the inodes across the clock-only pass and the bounded outcome projection.
        names = [f"/proc/self/fd/{fd.fileno()}" for fd in fds]
        stamps = [_stable(fd) for fd in fds]

        def describe(name: str) -> dict[str, str]:
            rows = db.execute("DESCRIBE SELECT * FROM read_parquet(?)", [name]).fetchall()
            return {column: typ for column, typ, *_ in rows}

        schema = describe(names[0])
        source = "read_parquet(?)"
        if enrichment is not None:
            added = describe(names[1])
            if set(schema) & set(added) != {"event_id"} or "enrichment_status" not in added:
                raise ValueError("enrichment may share only event_id with the Table-2 export")
            source = "read_parquet(?) AS e JOIN read_parquet(?) AS x USING (event_id)"
            counts = db.execute(
                "SELECT (SELECT count(*) FROM read_parquet(?)),"
                " (SELECT count(*) FROM read_parquet(?)),"
                " (SELECT count(DISTINCT event_id) FROM read_parquet(?)),"
                " (SELECT count(*) FROM read_parquet(?) AS e"
                " JOIN read_parquet(?) AS x USING (event_id))",
                [names[0], names[1], names[1], *names],
            ).fetchone()
            if counts is None or len(set(counts)) != 1:
                raise ValueError("enrichment must cover exactly the export's event ids")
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
        if any(schema.get(col) != typ for col, typ in expected.items()):
            raise ValueError("invalid Table-2 FIT seal column types")
        clocks = [c for c in CLOCKS if c in schema] + list(SEAL_COLS)
        # Whether a row carries a managed outcome, read as null or not: never its value.
        managed = " OR ".join(f'"{c}" IS NOT NULL' for c in MANAGED_OUTCOMES if c in schema)
        cursor = db.execute(
            f"SELECT {', '.join(f'"{c}"' for c in clocks)}, {managed or 'FALSE'} FROM {source}",  # noqa: S608 - model-defined projection names
            names,
        )
        count = 0
        while batch := cursor.fetchmany(BATCH):
            count += len(batch)
            rows = [dict(zip(clocks, row, strict=False)) for row in batch]
            seal(rows)
            for row, (*_, has_managed_outcome) in zip(rows, batch, strict=True):
                if has_managed_outcome and row.get("exit_ns") is None:
                    raise ValueError("managed outcome without its exit clock")
                if (
                    not isinstance(row["trade_date"], date)
                    or row["trade_date"] > FIT_DAY
                    or row["window"] != "FIT"
                    or row["wall_date"] != date.fromisoformat(WALL)
                    or row["fit_end_date"] != FIT_DAY
                    or row["label_truncated_at_wall"] is not False
                ):
                    raise ValueError("non-FIT Table-2 row; outcome projection not permitted")
        if count == 0:
            raise ValueError("empty FIT export")
        columns = [
            c for c, field in Event.model_fields.items() if c in schema or field.is_required()
        ]
        if any(c not in schema for c in columns):
            raise ValueError("missing required Table-2 event columns")
        if stamps != [_stable(fd) for fd in fds]:
            raise ValueError("FIT input changed during clock scan")
        status = '"enrichment_status"' if "enrichment_status" in schema else "'OK'"
        reason = (
            f"CASE WHEN \"session\" = 'CLOSED' THEN 'SESSION_CLOSED' "
            f"WHEN NOT regexp_full_match(\"symbol\", '{SYMBOL_PATTERN}') THEN 'UNSUPPORTED_SYMBOL' "
            f"WHEN {status} <> 'OK' THEN {status} END"
        )
        skipped = {
            str(why): int(n)
            for why, n in db.execute(
                f"SELECT {reason} AS why, count(*) FROM {source} GROUP BY 1",  # noqa: S608 - fixed text
                names,
            ).fetchall()
            if why is not None
        }
        kept = count - sum(skipped.values())
        if kept > MAX_ROWS:
            raise ValueError("FIT input exceeds bounded decision budget")
        cursor = db.execute(
            f"SELECT {', '.join(f'"{c}"' for c in columns)} FROM {source} WHERE {reason} IS NULL",  # noqa: S608 - model-defined projection names
            names,
        )
        out = []
        while batch := cursor.fetchmany(BATCH):
            out.extend(dict(zip(columns, row, strict=True)) for row in batch)
            if len(out) > kept:
                raise ValueError("FIT export changed during projection")
        if len(out) != kept or stamps != [_stable(fd) for fd in fds]:
            raise ValueError("FIT input changed during outcome projection")
        return out, skipped


def read_events(path: Path) -> list[dict[str, Any]]:
    """Rows of a plain Table-2 FIT export with no enrichment."""
    return read_joined(path)[0]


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


SAME_BAR_CAVEAT = (
    "Outcome labels come from 1-minute bars, which cannot order a stop and a favorable level "
    "touched in the same minute. They are booked adverse first. These rows are shadow-only "
    "and support no ranking of sessions."
)


def same_bar_booking(enrichment: Path | None) -> str:
    """The booking an enrichment file was built under; adverse first when it does not say."""
    if enrichment is None:
        return "ADVERSE_FIRST"
    with duckdb.connect(":memory:", config={"threads": "1"}) as db:
        names = db.execute(
            "SELECT DISTINCT same_bar_booking FROM read_parquet(?)"
            " WHERE same_bar_booking IS NOT NULL",
            [str(enrichment.resolve(strict=True))],
        ).fetchall()
    if len(names) > 1 or (names and names[0][0] not in ("ADVERSE_FIRST", "FAVORABLE_FIRST")):
        raise ValueError("enrichment mixes or misnames its same-bar booking")
    return str(names[0][0]) if names else "ADVERSE_FIRST"


def sensitivity_evidence(
    score: Scorecard, receipt: dict[str, Any] | None, skipped: dict[str, int]
) -> dict[str, Any]:
    """Headline cells under the opposite booking. No preset, leverage or prior is carried."""
    keep = ("kind", "direction", "session", "quality_tier", "samples", "symbols", "triggered")
    numbers = ("candidate_mean_bps_2x", "metrics", "falsification")
    return dict(
        schema_version="tier0.prewall-early-entry-booking-sensitivity.v1",
        generated_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        same_bar_booking="FAVORABLE_FIRST",
        sensitivity_only=True,
        note=(
            "Opposite same-bar booking: the favorable extreme of a bar counts before its "
            "adverse extreme. A sensitivity to the labelling rule, nothing else. Nothing is "
            "calibrated or chosen from these numbers. Hit-rate fields still use the "
            "exporter's adverse-first labels, which this run cannot rebook."
        ),
        caveat=SAME_BAR_CAVEAT,
        source=score.source,
        window=score.window,
        n_trials_total=score.n_trials_total,
        receipt=receipt,
        decisions=sum(s.samples for s in score.slices),
        rows_left_out_by_reason=skipped,
        cohorts=[c.model_dump(mode="json", include={*keep, *numbers}) for c in score.cohorts],
    )


def evidence(
    score: Scorecard,
    presets: Presets,
    receipt: dict[str, Any] | None,
    skipped: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Per-tier cells and situation presets; the per-symbol detail stays in the manifests."""
    calibrated = [p for p in presets.presets if p.status == "CALIBRATED_SHADOW"]
    return dict(
        same_bar_booking="ADVERSE_FIRST",
        caveat=SAME_BAR_CAVEAT,
        schema_version="tier0.prewall-early-entry-evidence.v1",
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
        rows_left_out_by_reason=skipped or {},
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
    if args.synthetic_smoke:
        rows, skipped, booking = synthetic_events(), {}, "ADVERSE_FIRST"
    else:
        booking = same_bar_booking(args.enrichment_parquet)
        if booking != "ADVERSE_FIRST" and args.evidence_json is None:
            parser.error("a favorable-first sensitivity run needs --evidence-json; nothing else")
        rows, skipped = read_joined(args.events_parquet, args.enrichment_parquet)
    manifests = build(
        rows,
        source="SYNTHETIC" if args.synthetic_smoke else "TABLE2",
        n_trials_total=args.n_trials_total,
    )
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = json.loads(args.receipt_json.read_text()) if args.receipt_json else None
    if booking != "ADVERSE_FIRST":
        # Sensitivity only: no scorecard or preset manifest is published from this booking.
        summary = sensitivity_evidence(manifests[0], receipt, skipped)
        args.evidence_json.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(f"sensitivity evidence ({booking}): {args.evidence_json}; no manifest published")
        print(f"rows used={len(rows)} left out={json.dumps(skipped, sort_keys=True)}")
        return 0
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
        summary = evidence(manifests[0], manifests[1], receipt, skipped)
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
