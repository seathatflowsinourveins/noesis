#!/usr/bin/env python3
"""Build offline decision-quality and 24/5 preset manifests from a single local FIT export.

Optional enrichment columns use Event's names and strict types. Plain Table-2
exports are supported without imputing any absent outcomes. Use a dedicated
/tmp output directory; neither the scanner nor the broker is contacted.
`--evidence-json` also writes the compact per-tier evidence that is kept in the repository.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb

import tier0_sota
from tier0_sota.decision_quality_calibration import (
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
CLOCKS = (
    "signal_bar_close_ns",
    "label_end_ns",
    "feature_asof_ns",
    "trf_available_ns",
    "prior_exit_ns",
    "delayed_entry_ns",
)
SEAL_COLS = ("trade_date", "window", "wall_date", "fit_end_date", "label_truncated_at_wall")


def read_events(path: Path) -> list[dict[str, Any]]:
    from tier0_sota.decision_quality_calibration import seal

    path = path.resolve(strict=True)
    if path.suffix != ".parquet" or not path.is_file() or any(c in str(path) for c in "*?[]"):
        raise ValueError("expected one explicit local Parquet file, not a glob")
    with (
        path.open("rb") as fd,
        duckdb.connect(
            ":memory:",
            config={
                "threads": "1",
                "memory_limit": "256MB",
                "autoload_known_extensions": "false",
                "autoinstall_known_extensions": "false",
            },
        ) as db,
    ):
        # Pin the inode across the clock-only pass and bounded outcome projection.
        filename = f"/proc/self/fd/{fd.fileno()}"
        stamp = os.fstat(fd.fileno())
        schema = {
            name: typ
            for name, typ, *_ in db.execute(
                "DESCRIBE SELECT * FROM read_parquet(?)", [filename]
            ).fetchall()
        }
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
        cursor = db.execute(
            f"SELECT {', '.join(f'"{c}"' for c in clocks)} FROM read_parquet(?)",  # noqa: S608 - model-defined projection names
            [filename],
        )
        count = 0
        while batch := cursor.fetchmany(BATCH):
            count += len(batch)
            if count > MAX_ROWS:
                raise ValueError("FIT input exceeds bounded decision budget")
            rows = [dict(zip(clocks, row, strict=True)) for row in batch]
            seal(rows)
            for row in rows:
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
        if stamp != os.fstat(fd.fileno()):
            # Compare stable state fields below; reads can change atime.
            now = os.fstat(fd.fileno())
            if (stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns) != (
                now.st_size,
                now.st_mtime_ns,
                now.st_ctime_ns,
            ):
                raise ValueError("FIT input changed during clock scan")
        cursor = db.execute(
            f"SELECT {', '.join(f'"{c}"' for c in columns)} FROM read_parquet(?)",  # noqa: S608 - model-defined projection names
            [filename],
        )
        out = []
        while batch := cursor.fetchmany(BATCH):
            out.extend(dict(zip(columns, row, strict=True)) for row in batch)
            if len(out) > count:
                raise ValueError("FIT export changed during projection")
        now = os.fstat(fd.fileno())
        if len(out) != count or (stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns) != (
            now.st_size,
            now.st_mtime_ns,
            now.st_ctime_ns,
        ):
            raise ValueError("FIT input changed during outcome projection")
        return out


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
                        natr_pit=0.02,
                        hit_1r=i % 3 != 0,
                        mfe_r=1.8,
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


def evidence(score: Scorecard, presets: Presets, receipt: dict[str, Any] | None) -> dict[str, Any]:
    """Per-tier cells and situation presets; the per-symbol detail stays in the manifests."""
    calibrated = [p for p in presets.presets if p.status == "CALIBRATED_SHADOW"]
    return dict(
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
    manifests = build(
        synthetic_events() if args.synthetic_smoke else read_events(args.events_parquet),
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
        receipt = json.loads(args.receipt_json.read_text()) if args.receipt_json else None
        summary = evidence(manifests[0], manifests[1], receipt)
        args.evidence_json.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(f"evidence: {args.evidence_json}")
    print(f"FIT cutoff={FIT_NS} holdout outcome reads=0 broker calls=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
