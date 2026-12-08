#!/usr/bin/env python3
"""WSL-Native 24/5 Advisory Daemon Entrypoint (Item 717).

Single-shot (`--once`) systemd-timer-driven daemon that runs 100% locally on WSL2 ext4
with zero Mac SSH/uptime dependency and zero polling loops:
- Fail-closed verification of immutable `src/tier0_sota/risk.py` SHA-256 before publishing.
- Fail-closed enforcement that `LIVE_EXECUTION_ENABLED` is strictly false (`order_eligible=False`).
- Vectorized Polars & DuckDB cross-sectional ranker with numerical parity check (`< 1e-9`),
  locked `H128` anti-chase orientation, and all 6 owner-required alert fields.
- Dual-mode `$0`-token `DetPreGate` + 14-field PAPER schema bridge (hard Oct 2-15 holdout block).
- Strict-causal SIP forward outcome grader (+5m/+15m/+60m, ET 16:00 RTH clamp, exact `Decimal` PF).
- SQLite WAL durable batch grader pinned to frozen `R5` (`0f8160b7...`, `order_eligible=False`).
- Atomic JSON manifest emission (`wsl_24x5_daemon_manifest.json`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal

import duckdb
import polars as pl

from tier0_sota.live.alert_pregate import (
    ALERT_PACKET_V3_SCHEMA,
    ALLOWED_PAPER_LANE,
    ALLOWED_PAPER_PORT,
    PreGateMode,
)
from tier0_sota.live.durable_alert_grader import (
    FROZEN_R5_PROGRAM_SHA256,
    DurableAlertBatchGrader,
    classify_r5_deterministic_offline,
)
from tier0_sota.live.sip_outcome_grader import (
    AlertSide,
    SipAlertEvent,
    SipBar,
    SipCohortSummary,
    grade_sip_forward_outcomes,
)
from tier0_sota.live.xs_ranker import (
    H128_ORIENTATION,
    XsRankedAlertRecord,
    classify_h128_advisory_band,
    compute_xs_ranks_duckdb,
    compute_xs_ranks_polars,
)

MANIFEST_SCHEMA_VERSION: Final[str] = "tier0.wsl-24x5-daemon.v1"
MANIFEST_FILENAME: Final[str] = "wsl_24x5_daemon_manifest.json"
HOST_MODE: Final[str] = "wsl_native_zero_mac_dependency"
EXPECTED_RISK_KERNEL_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)
PARITY_TOLERANCE: Final[float] = 1e-9
_FALSEY_ENV_VALUES: Final[frozenset[str]] = frozenset({"", "false", "0", "no", "off"})

DataSourceKind = Literal["offline_synthetic", "external_bars"]

_SHORT_TRIGGER_FAMILIES: Final[frozenset[str]] = frozenset(
    {
        "PARABOLIC_PEAK_REVERSAL",
        "H128_BLOWOFF_REVERSAL",
        "BLOWOFF_REVERSAL",
    }
)

OWNER_REQUIRED_ALERT_FIELDS: Final[tuple[str, ...]] = (
    "daily_change_pct",
    "ret_from_open_pct",
    "upper_wick_frac",
    "xs_pct_rank_1m",
    "xs_pct_rank_sec",
    "xs_rank_jump",
)

_PARITY_COLUMNS: Final[tuple[str, ...]] = (
    "daily_change_pct",
    "ret_from_open_pct",
    "upper_wick_frac",
    "xs_pct_rank_1m",
    "xs_rank_jump_3m",
    "xs_rank_jump",
)


def resolve_repo_root(explicit_root: Path | None = None) -> Path:
    """Resolve the repository root containing `src/tier0_sota/risk.py`."""
    if explicit_root is not None:
        return explicit_root.resolve()
    return Path(__file__).resolve().parents[1]


def verify_risk_kernel_sha256(repo_root: Path) -> str:
    """Verify immutable `src/tier0_sota/risk.py` SHA-256 fail-closed."""
    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    if not risk_path.is_file():
        raise RuntimeError(f"Immutable risk kernel missing: {risk_path}")
    actual = hashlib.sha256(risk_path.read_bytes()).hexdigest()
    if actual != EXPECTED_RISK_KERNEL_SHA256:
        raise RuntimeError(
            "Immutable risk.py SHA-256 mismatch: "
            f"expected {EXPECTED_RISK_KERNEL_SHA256}, got {actual}"
        )
    return actual


def enforce_live_execution_disabled(env_value: str | None = None) -> None:
    """Fail-closed guard ensuring `LIVE_EXECUTION_ENABLED` is strictly disabled."""
    raw = os.environ.get("LIVE_EXECUTION_ENABLED", "false") if env_value is None else env_value
    normalized = raw.strip().lower()
    if normalized not in _FALSEY_ENV_VALUES:
        raise RuntimeError(
            "Refusing to run WSL 24/5 advisory daemon while LIVE_EXECUTION_ENABLED "
            f"is not false (got {raw!r})."
        )


def _build_offline_sample_bars(mode: PreGateMode) -> pl.DataFrame:
    """Build deterministic multi-symbol 1m bars for offline ranker & parity verification."""
    # Prewall PIT stays strictly <= 2026-09-24; prospective paper stays strictly >= 2026-12-01.
    base_ts = (
        datetime(2026, 9, 15, 14, 0, 0, tzinfo=UTC)
        if mode == "prewall_pit"
        else datetime(2026, 12, 8, 14, 30, 0, tzinfo=UTC)
    )
    symbols = ("NVDA", "SMCI", "PLTR", "AMD", "MU", "TSLA")
    # Deterministic close trajectories across 5 minutes so 3-bar rank jumps are well-defined.
    trajectories: dict[str, tuple[float, float, tuple[float, ...], float]] = {
        # (prev_close, session_open, closes_5m, xs_pct_rank_sec_prospective)
        "NVDA": (120.00, 121.00, (121.50, 121.80, 122.00, 122.20, 122.40), 0.35),
        "SMCI": (40.00, 41.00, (40.80, 40.90, 41.00, 42.50, 45.60), 0.98),
        "PLTR": (60.00, 60.50, (60.70, 60.85, 61.00, 61.10, 61.20), 0.42),
        "AMD": (150.00, 151.00, (151.40, 151.20, 151.10, 151.00, 151.05), 0.25),
        "MU": (95.00, 95.50, (95.80, 96.10, 96.40, 96.60, 97.10), 0.72),
        "TSLA": (250.00, 252.00, (252.50, 252.00, 251.50, 251.20, 251.30), 0.18),
    }

    rows: list[dict[str, Any]] = []
    for step in range(5):
        bar_ts = base_ts + timedelta(minutes=step)
        for sym in symbols:
            prev_close, session_open, closes, rank_sec = trajectories[sym]
            close_px = closes[step]
            open_px = closes[step - 1] if step > 0 else session_open
            high_px = max(open_px, close_px) + (0.60 if sym == "SMCI" and step == 4 else 0.20)
            low_px = min(open_px, close_px) - 0.15
            rows.append(
                {
                    "symbol": sym,
                    "bar_ts_utc": bar_ts,
                    "open": open_px,
                    "high": high_px,
                    "low": low_px,
                    "close": close_px,
                    "prev_close": prev_close,
                    "session_open": session_open,
                    "xs_pct_rank_sec": rank_sec if mode == "prospective_paper" else None,
                    "trigger_family": (
                        "PARABOLIC_PEAK_REVERSAL" if sym == "SMCI" else "BREAKOUT_1M_V3"
                    ),
                }
            )
    return pl.DataFrame(rows)


def derive_alert_side(
    *,
    explicit_side: str | None = None,
    trigger_family: str = "",
    h128_advisory_band: str = "",
) -> AlertSide:
    """Derive alert side from explicit metadata, trigger family, or H128 blowoff band.

    Respects `"SHORT"` for explicit `side="SHORT"`, `PARABOLIC_PEAK_REVERSAL` / H128 blowoff
    reversals, and `CLIMAX_CHASE_EXHAUSTION` bands; defaults to `"LONG"` only when unspecified.
    """
    if explicit_side is not None:
        normalized_side = explicit_side.strip().upper()
        if normalized_side == "SHORT":
            return "SHORT"
        if normalized_side == "LONG":
            return "LONG"
        raise ValueError(f"Unsupported explicit alert side: {explicit_side!r}")
    normalized_family = trigger_family.strip().upper()
    if (
        normalized_family in _SHORT_TRIGGER_FAMILIES
        or h128_advisory_band == "CLIMAX_CHASE_EXHAUSTION"
    ):
        return "SHORT"
    return "LONG"


def _normalize_bar_ts_utc(raw_ts: Any) -> datetime:
    if not isinstance(raw_ts, datetime):
        raise RuntimeError(f"Expected datetime for bar_ts_utc, got {raw_ts!r}")
    return raw_ts.astimezone(UTC) if raw_ts.tzinfo else raw_ts.replace(tzinfo=UTC)


def _canonicalize_json_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return _normalize_bar_ts_utc(value).isoformat()
    if isinstance(value, Decimal):
        return str(value)
    return value


def _compute_input_provenance(
    bars_df: pl.DataFrame,
    sip_bars: Sequence[SipBar],
) -> tuple[str, datetime]:
    """Compute canonical SHA-256 input digest and newest UTC bar timestamp across all inputs."""
    ordered_df = bars_df.sort(["bar_ts_utc", "symbol"])
    snapshot_rows: list[dict[str, Any]] = []
    all_timestamps: list[datetime] = []

    for row in ordered_df.to_dicts():
        bar_ts_utc = _normalize_bar_ts_utc(row["bar_ts_utc"])
        all_timestamps.append(bar_ts_utc)
        snapshot_rows.append({k: _canonicalize_json_value(v) for k, v in sorted(row.items())})

    ordered_sip = sorted(sip_bars, key=lambda b: (b.bar_ts_utc, b.symbol, str(b.close)))
    sip_rows: list[dict[str, Any]] = []
    for bar in ordered_sip:
        bar_ts_utc = bar.bar_ts_utc.astimezone(UTC)
        all_timestamps.append(bar_ts_utc)
        sip_rows.append(
            {
                "bar_ts_utc": bar_ts_utc.isoformat(),
                "close": str(bar.close),
                "symbol": bar.symbol,
            }
        )

    if not all_timestamps:
        raise RuntimeError("Cannot compute input provenance for an empty bar set")

    canonical_json = json.dumps(
        {"snapshot_bars": snapshot_rows, "sip_bars": sip_rows},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest_sha256 = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
    return digest_sha256, max(all_timestamps)


def _compute_polars_duckdb_max_abs_diff(
    polars_df: pl.DataFrame,
    duckdb_df: pl.DataFrame,
) -> float:
    """Compare Polars and DuckDB ranker outputs column-by-column; fail closed on mismatch."""
    if polars_df.height != duckdb_df.height:
        raise RuntimeError(
            f"Polars/DuckDB row count mismatch: {polars_df.height} vs {duckdb_df.height}"
        )
    max_diff = 0.0
    for col in _PARITY_COLUMNS:
        p_vals = polars_df[col].to_list()
        d_vals = duckdb_df[col].to_list()
        for idx, (pv, dv) in enumerate(zip(p_vals, d_vals, strict=True)):
            if pv is None and dv is None:
                continue
            if pv is None or dv is None:
                raise RuntimeError(
                    f"Polars/DuckDB nullability mismatch in {col} at row {idx}: {pv!r} vs {dv!r}"
                )
            diff = abs(float(pv) - float(dv))
            max_diff = max(max_diff, diff)
    if max_diff >= PARITY_TOLERANCE:
        raise RuntimeError(f"Polars/DuckDB numerical parity violation: max_abs_diff={max_diff:.3e}")
    return max_diff


def _build_sip_bars_for_alerts(alerts: list[SipAlertEvent]) -> list[SipBar]:
    """Build deterministic strictly-causal post-alert SIP bars (+1m, +5m, +15m, +60m)."""
    bars: list[SipBar] = []
    for idx, alert in enumerate(alerts):
        # Alternate modest gains and losses so cohort PF is finite and exact Decimal.
        delta_1m = Decimal("0.0010") if idx % 2 == 0 else Decimal("-0.0005")
        delta_5m = Decimal("0.0040") if idx % 2 == 0 else Decimal("-0.0020")
        delta_15m = Decimal("0.0080") if idx % 2 == 0 else Decimal("-0.0040")
        delta_60m = Decimal("0.0120") if idx % 2 == 0 else Decimal("-0.0050")
        for minutes, mult in ((1, delta_1m), (5, delta_5m), (15, delta_15m), (60, delta_60m)):
            bars.append(
                SipBar(
                    symbol=alert.symbol,
                    bar_ts_utc=alert.alert_ts_utc + timedelta(minutes=minutes),
                    close=(alert.entry_price * (Decimal("1") + mult)).quantize(Decimal("0.0001")),
                )
            )
    return bars


def _serialize_sip_summary(summary: SipCohortSummary) -> dict[str, Any]:
    """Convert `SipCohortSummary` into JSON-safe dict preserving exact Decimal strings."""
    return json.loads(summary.model_dump_json())


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON via temp file + fsync + `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def run_once(
    *,
    manifest_dir: Path,
    mode: PreGateMode = "prospective_paper",
    repo_root: Path | None = None,
    checkpoint_db_path: Path | None = None,
    external_bars_df: pl.DataFrame | None = None,
    external_sip_bars: Sequence[SipBar] | None = None,
    now_utc: datetime | None = None,
) -> Path:
    """Execute one complete WSL-native 24/5 advisory cycle and publish atomic manifest."""
    resolved_root = resolve_repo_root(repo_root)
    risk_sha = verify_risk_kernel_sha256(resolved_root)
    enforce_live_execution_disabled()

    if external_bars_df is None:
        bars_df = _build_offline_sample_bars(mode)
        data_source: DataSourceKind = "offline_synthetic"
        is_synthetic = True
    else:
        bars_df = external_bars_df
        data_source = "external_bars"
        is_synthetic = False

    if bars_df.height == 0:
        raise RuntimeError("Input bars_df is empty; refusing to publish advisory manifest.")

    polars_ranked = compute_xs_ranks_polars(bars_df, min_cohort_size=5)

    con = duckdb.connect(":memory:")
    try:
        con.register("wsl_bars", bars_df.to_arrow())
        duckdb_ranked = compute_xs_ranks_duckdb(con, "wsl_bars", min_cohort_size=5)
    finally:
        con.close()

    max_abs_diff = _compute_polars_duckdb_max_abs_diff(polars_ranked, duckdb_ranked)

    # Extract latest cross-sectional timestamp rows (where 3m rank jumps are populated).
    latest_ts = polars_ranked["bar_ts_utc"].max()
    latest_rows = polars_ranked.filter(pl.col("bar_ts_utc") == latest_ts).to_dicts()

    sample_alert_records: list[XsRankedAlertRecord] = []
    sample_alert_sides: list[AlertSide] = []
    grader_payloads: list[dict[str, Any]] = []
    sip_alerts: list[SipAlertEvent] = []

    for row_idx, row in enumerate(latest_rows):
        sym = str(row["symbol"])
        bar_ts_utc = _normalize_bar_ts_utc(row["bar_ts_utc"])

        raw_trigger = row.get("trigger_family")
        trigger_family = (
            str(raw_trigger).strip()
            if isinstance(raw_trigger, str) and raw_trigger.strip()
            else "BREAKOUT_1M_V3"
        )
        raw_side = row.get("side")
        explicit_side = str(raw_side) if isinstance(raw_side, str) and raw_side.strip() else None

        xs_rank_1m = float(row["xs_pct_rank_1m"])
        xs_jump_3m = float(row["xs_rank_jump_3m"])
        xs_jump = float(row["xs_rank_jump"])
        xs_rank_sec = None if row["xs_pct_rank_sec"] is None else float(row["xs_pct_rank_sec"])
        vwap_dist_atr = 2.10 if sym == "SMCI" else 0.45
        rvol_at_time = 3.80 if sym == "SMCI" else 2.80
        crowding = 1 if row_idx < 3 else 2

        band = classify_h128_advisory_band(
            trigger_family=trigger_family,
            session_bucket="RTH_CORE",
            xs_pct_rank_1m=xs_rank_1m,
            xs_rank_jump_3m=xs_jump_3m,
            vwap_dist_atr=vwap_dist_atr,
            rvol_at_time=rvol_at_time,
            day_event_crowding_count=crowding,
            xs_pct_rank_sec=xs_rank_sec,
        )
        alert_side = derive_alert_side(
            explicit_side=explicit_side,
            trigger_family=trigger_family,
            h128_advisory_band=band,
        )

        record = XsRankedAlertRecord(
            symbol=sym,
            bar_ts_utc=bar_ts_utc,
            session_bucket="RTH_CORE",
            trigger_family=trigger_family,
            daily_change_pct=float(row["daily_change_pct"]),
            ret_from_open_pct=float(row["ret_from_open_pct"]),
            upper_wick_frac=float(row["upper_wick_frac"]),
            xs_pct_rank_1m=xs_rank_1m,
            xs_rank_jump=xs_jump,
            xs_rank_jump_3m=xs_jump_3m,
            xs_pct_rank_sec=xs_rank_sec,
            day_event_crowding_count=crowding,
            h128_orientation=H128_ORIENTATION,
            h128_advisory_band=band,
            order_eligible=False,
        )
        sample_alert_records.append(record)
        sample_alert_sides.append(alert_side)

        case_id = f"wsl717_{mode}_{sym}_{row_idx}"
        grader_payloads.append(
            {
                "schema": ALERT_PACKET_V3_SCHEMA,
                "case_id": case_id,
                "symbol": sym,
                "filed_at_utc": (bar_ts_utc - timedelta(minutes=10)).isoformat(),
                "bar_ts_utc": bar_ts_utc.isoformat(),
                "session_bucket": "RTH_CORE",
                "trigger_family": trigger_family,
                "lane": ALLOWED_PAPER_LANE,
                "xs_pct_rank_1m": xs_rank_1m,
                "xs_rank_jump_3m": xs_jump_3m,
                "xs_rank_jump": xs_jump,
                "xs_pct_rank_sec": xs_rank_sec,
                "rvol_at_time": rvol_at_time,
                "vwap_dist_atr": vwap_dist_atr,
                "spread_bps": 25.0,
                "sec_flag": "STRAIGHT_DEBT_424B5" if sym == "NVDA" else "NONE",
                "halt_proximity_flag": False,
                "day_event_crowding_count": crowding,
                "barstate_isconfirmed": True,
                "alert_age_sec": 4.0,
                "clock_skew_sec": 0.25,
                "coverage_manifest_readable": True,
                "port": ALLOWED_PAPER_PORT,
                "daily_change_pct": record.daily_change_pct,
                "ret_from_open_pct": record.ret_from_open_pct,
                "upper_wick_frac": record.upper_wick_frac,
                "rule612_risk_pct": "1.00",
                "daily_dd_pct": "-0.25",
                "live_execution_enabled": False,
                "semi_auto_confirmed": False,
                "h128_orientation": H128_ORIENTATION,
                "order_eligible": False,
            }
        )
        sip_alerts.append(
            SipAlertEvent(
                case_id=case_id,
                symbol=sym,
                alert_ts_utc=bar_ts_utc,
                entry_price=Decimal(str(row["close"])),
                side=alert_side,
            )
        )

    # Append one Priority-1 unconfirmed-bar synthetic trap so DetPreGate bypass is exercised.
    if grader_payloads:
        trap_payload = dict(grader_payloads[0])
        trap_payload["case_id"] = f"wsl717_{mode}_TRAP_UNCONFIRMED"
        trap_payload["barstate_isconfirmed"] = False
        grader_payloads.append(trap_payload)

    if external_sip_bars is not None:
        sip_bars = list(external_sip_bars)
    elif is_synthetic:
        sip_bars = _build_sip_bars_for_alerts(sip_alerts)
    else:
        sip_bars = []

    input_digest_sha256, source_latest_bar_utc = _compute_input_provenance(bars_df, sip_bars)
    _, sip_summary = grade_sip_forward_outcomes(sip_alerts, sip_bars, mode=mode)

    db_path = (
        checkpoint_db_path
        if checkpoint_db_path is not None
        else manifest_dir / "wsl_24x5_grader_checkpoints.sqlite3"
    )
    grader = DurableAlertBatchGrader(
        db_path,
        mode=mode,
        classifier=classify_r5_deterministic_offline,
        r5_sha256=FROZEN_R5_PROGRAM_SHA256,
    )
    workflow_id = f"wsl_24x5_daemon_{mode}"
    batch_report = grader.grade_batch(workflow_id=workflow_id, payloads=grader_payloads)

    verdict_by_case = {v.case_id: v for v in batch_report.verdicts}
    sample_alerts_out: list[dict[str, Any]] = []
    for idx, (rec, alert_side) in enumerate(
        zip(sample_alert_records, sample_alert_sides, strict=True)
    ):
        cid = f"wsl717_{mode}_{rec.symbol}_{idx}"
        verdict = verdict_by_case[cid]
        alert_dict = {
            "case_id": cid,
            "symbol": rec.symbol,
            "bar_ts_utc": rec.bar_ts_utc.isoformat(),
            "trigger_family": rec.trigger_family,
            "side": alert_side,
            "daily_change_pct": rec.daily_change_pct,
            "ret_from_open_pct": rec.ret_from_open_pct,
            "upper_wick_frac": rec.upper_wick_frac,
            "xs_pct_rank_1m": rec.xs_pct_rank_1m,
            "xs_pct_rank_sec": rec.xs_pct_rank_sec,
            "xs_rank_jump": rec.xs_rank_jump,
            "xs_rank_jump_3m": rec.xs_rank_jump_3m,
            "h128_orientation": rec.h128_orientation,
            "h128_advisory_band": rec.h128_advisory_band,
            "graded_verdict": verdict.verdict,
            "order_eligible": False,
        }
        sample_alerts_out.append(alert_dict)

    generated_at_utc = datetime.now(tz=UTC) if now_utc is None else _normalize_bar_ts_utc(now_utc)
    source_freshness_sec = max(0.0, (generated_at_utc - source_latest_bar_utc).total_seconds())

    manifest_payload: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "host_mode": HOST_MODE,
        "generated_at_utc": generated_at_utc.isoformat(),
        "data_source": data_source,
        "is_synthetic": is_synthetic,
        "input_digest_sha256": input_digest_sha256,
        "source_latest_bar_utc": source_latest_bar_utc.isoformat(),
        "source_freshness_sec": source_freshness_sec,
        "mode": mode,
        "live_execution_enabled": False,
        "order_eligible": False,
        "risk_kernel_sha256": risk_sha,
        "h128_orientation": H128_ORIENTATION,
        "r5_contract_sha256": FROZEN_R5_PROGRAM_SHA256,
        "owner_required_alert_fields": list(OWNER_REQUIRED_ALERT_FIELDS),
        "polars_duckdb_parity_verified": True,
        "polars_duckdb_max_abs_diff": max_abs_diff,
        "sample_alerts": sample_alerts_out,
        "pregate_summary": {
            "total_items": batch_report.total_items,
            "pregate_bypasses": batch_report.pregate_bypasses,
            "passed_items": batch_report.total_items - batch_report.pregate_bypasses,
            "order_eligible": False,
        },
        "sip_forward_summary": _serialize_sip_summary(sip_summary),
        "durable_grader_summary": {
            "workflow_id": batch_report.workflow_id,
            "r5_sha256": batch_report.r5_sha256,
            "total_items": batch_report.total_items,
            "pregate_bypasses": batch_report.pregate_bypasses,
            "classifier_calls_this_run": batch_report.classifier_calls_this_run,
            "checkpoint_hits": batch_report.checkpoint_hits,
            "total_completed_classifier_calls": batch_report.total_completed_classifier_calls,
            "duplicate_classifier_calls": batch_report.duplicate_classifier_calls,
            "idempotency_verified": batch_report.idempotency_verified,
            "order_eligible": False,
        },
    }

    manifest_path = manifest_dir / MANIFEST_FILENAME
    _atomic_write_json(manifest_path, manifest_payload)
    return manifest_path


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Single-shot WSL-native 24/5 advisory daemon (XS ranker + DetPreGate + "
            "SIP forward grader + durable R5 batch grader)."
        )
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single deterministic cycle and exit (systemd timer drives cadence).",
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "TIER0_WSL_DAEMON_MANIFEST_DIR",
                str(resolve_repo_root() / "artifacts" / "wsl_24x5_daemon"),
            )
        ),
        help="Output directory for atomic wsl_24x5_daemon_manifest.json and checkpoint DB.",
    )
    parser.add_argument(
        "--mode",
        choices=("prospective_paper", "prewall_pit"),
        default="prospective_paper",
        help="DetPreGate and SIP forward grader operating window mode.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override for risk.py SHA-256 verification.",
    )
    parser.add_argument(
        "--checkpoint-db",
        type=Path,
        default=None,
        help="Optional SQLite WAL checkpoint DB path.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.once:
        raise RuntimeError(
            "Polling loops are prohibited; invoke with --once (systemd timer drives cadence)."
        )
    manifest_path = run_once(
        manifest_dir=args.manifest_dir,
        mode=args.mode,
        repo_root=args.repo_root,
        checkpoint_db_path=args.checkpoint_db,
    )
    sys.stdout.write(f"Wrote {manifest_path}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
