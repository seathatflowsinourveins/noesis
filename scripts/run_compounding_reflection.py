"""Dual-Flywheel compounding self-reflection & cross-leg empirical PBO optimization loop."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import math
import os
import sys
import tempfile
import urllib.parse
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evals.pit_seal import assert_no_sealed_holdout_evidence  # noqa: E402

from tier0_sota.discovery import (  # noqa: E402
    BAR_DURATION_NS,
    DISCOVERY_WALL_ISO,
    DISCOVERY_WALL_UTC_NS,
    FIT_END_CLOSE_UTC_NS,
    FIT_END_DATE,
    FIT_END_ISO,
    PreWallViolationError,
    assert_pre_wall_date,
    generate_upstream_reversal_signals,
    parse_iso_date,
    validate_causal_bars,
)
from tier0_sota.engine import (  # noqa: E402
    POOLED_TRAILING_SCHEDULES,
    TCA_CALIBRATED_COST_BPS_1X,
    TCA_CALIBRATED_COST_BPS_2X,
    run_nautilus_signal_backtest,
)
from tier0_sota.provenance import (  # noqa: E402
    DEFAULT_TRIAL_LEDGER_FILENAME,
    SplitConfigV1,
    append_trial_ledger_entry,
    build_provenance_bundle,
    compute_dataset_digest,
    log_mlflow_run_provenance,
    read_trial_ledger_cumulative_k,
)
from tier0_sota.research import (  # noqa: E402
    MIN_CPCV_SAMPLES,
    compute_skfolio_portfolio_weights,
    evaluate_hftbacktest_multi_order_markout,
    evaluate_six_gate_falsification,
)

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
COHORT_PREFERRED_SYMBOLS: tuple[str, ...] = (
    "NVDA",
    "SMCI",
    "PLTR",
    "META",
    "MU",
    "AMD",
    "TSLA",
    "ASTS",
    "ROKU",
    "SOXL",
    "TQQQ",
    "AVGO",
    "COIN",
)
_LAST_LAKE_COHORT_CACHE: dict[tuple[str, tuple[str, ...]], list[dict[str, Any]]] = {}

STRATEGY_PROFILES: dict[str, dict[str, Any]] = {
    "core_24x5_compound": {
        "reentry_cooldown_secs": 60,
        "auto_reverse": True,
        "auto_reentry": True,
        "enable_24x5_trailing": True,
        "enable_native_5m_bars": True,
        "fixed_qty": 10,
    },
    "fast_reentry_cooldown_0": {
        "reentry_cooldown_secs": 0,
        "auto_reverse": True,
        "auto_reentry": True,
        "enable_24x5_trailing": True,
        "enable_native_5m_bars": True,
        "fixed_qty": 12,
    },
    "baseline_no_reverse": {
        "reentry_cooldown_secs": 240,
        "auto_reverse": False,
        "auto_reentry": True,
        "enable_24x5_trailing": False,
        "enable_native_5m_bars": True,
        "fixed_qty": 10,
    },
}


def _default_data_root() -> Path:
    default_root = r"Z:\sota-data" if os.name == "nt" else str(Path.home() / "sota-data")
    return Path(os.environ.get("TIER0_DATA_ROOT", "").strip() or default_root)


def _resolve_state_root() -> Path:
    env_state = os.environ.get("TIER0_STATE_ROOT", "").strip()
    if env_state:
        return Path(env_state)
    return Path.home() / "tier0-sota-state"


def _default_optuna_db(manifest_dir: Path, custom_manifest_dir: bool) -> Path:
    state_mlflow = _resolve_state_root() / "mlflow"
    if not custom_manifest_dir:
        with contextlib.suppress(OSError):
            state_mlflow.mkdir(parents=True, exist_ok=True)
        if state_mlflow.is_dir() and os.access(state_mlflow, os.W_OK):
            return state_mlflow / "optuna.db"
    return manifest_dir / "state" / "optuna.db"


def _resolve_optuna_storage_url(
    manifest_dir: Path,
    custom_manifest_dir: bool,
    optuna_db: Path | None = None,
) -> tuple[str, str]:
    """Resolve unified Optuna storage URL (`TIER0_OPTUNA_STORAGE_URL` -> state mlflow/optuna.db)."""
    if optuna_db is not None:
        optuna_db.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{optuna_db.as_posix()}", str(optuna_db)
    if not custom_manifest_dir:
        env_url = (
            os.environ.get("TIER0_OPTUNA_STORAGE_URL", "").strip()
            or os.environ.get("TIER0_OPTUNA_STORAGE", "").strip()
        )
        if env_url:
            return env_url, env_url
    db_path = _default_optuna_db(manifest_dir, custom_manifest_dir)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{db_path.as_posix()}", str(db_path)


def _default_inspect_log_dir(manifest_dir: Path, custom_manifest_dir: bool) -> Path:
    state_inspect = _resolve_state_root() / "inspect-logs"
    if not custom_manifest_dir and state_inspect.is_dir() and os.access(state_inspect, os.W_OK):
        return state_inspect
    return manifest_dir / "state" / "inspect-logs"


def _prewall_et_ns(year: int, month: int, day: int, hour: int, minute: int) -> int:
    dt = datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("America/New_York"))
    return int(dt.timestamp() * 1_000_000_000)


def assert_reflection_fit_date(value: date | str) -> date:
    """Enforce strict FIT PIT cutoff (<= 2026-10-01); reject Oct 2-15 sealed holdout fail-closed."""
    d = assert_pre_wall_date(parse_iso_date(value))
    if d > FIT_END_DATE:
        raise PreWallViolationError(
            f"Reflection FIT PIT violation: date {d.isoformat()} exceeds FIT cutoff "
            f"{FIT_END_ISO} (Oct 2-15 sealed holdout is strictly off-limits)"
        )
    return d


def assert_reflection_fit_frame(
    frame: pl.DataFrame,
    *,
    ts_col: str = "t_close_ns",
    context: str = "reflection_input",
) -> pl.DataFrame:
    """Fail closed if any bar/quote/trade timestamp exceeds FIT_END_CLOSE_UTC_NS (2026-10-01)."""
    if frame.height == 0:
        return frame
    cols_to_check = [c for c in (ts_col, "t_ns") if c in frame.columns]
    if not cols_to_check:
        raise PreWallViolationError(
            f"Reflection FIT PIT violation ({context}): missing timestamp column {ts_col!r}"
        )
    for col in cols_to_check:
        if not frame[col].dtype.is_integer() or frame[col].null_count() or (frame[col] <= 0).any():
            raise PreWallViolationError(f"Missing or invalid timestamp in {context}")
        max_val = frame[col].max()
        if isinstance(max_val, (int, float)) and int(max_val) >= FIT_END_CLOSE_UTC_NS:
            raise PreWallViolationError(
                f"Reflection FIT PIT violation ({context}): {col}={int(max_val)} exceeds "
                f"FIT cutoff {FIT_END_ISO} ({FIT_END_CLOSE_UTC_NS})"
            )
    return frame


def _build_offline_prewall_dataset(
    n_bars: int = 560,
) -> tuple[pl.DataFrame, dict[int, int], pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Build deterministic FIT pre-wall (2026-10-01 <= FIT cutoff) dataset for offline CI tests."""
    t0 = _prewall_et_ns(2026, 10, 1, 9, 30)
    closes: list[float] = []
    price = 100.0
    for i in range(n_bars):
        # Asymmetric multi-cycle swings yielding >=16 independent LONG & >=16 SHORT trades
        step = 0.72 * math.sin(i * math.pi / 7.0) + 0.14 * math.cos(i * math.pi / 11.0)
        price = max(25.0, price + step)
        closes.append(round(price, 4))

    rows: list[dict[str, Any]] = []
    signals_by_ts: dict[int, int] = {}
    for i, close in enumerate(closes):
        t_ns = t0 + i * BAR_DURATION_NS
        open_p = closes[i - 1] if i > 0 else close
        rows.append(
            {
                "symbol": "NVDA",
                "t_ns": t_ns,
                "t_close_ns": t_ns + BAR_DURATION_NS,
                "o": float(open_p),
                "h": float(max(open_p, close) * 1.0018),
                "l": float(min(open_p, close) * 0.9982),
                "c": float(close),
                "v": 25_000.0,
            }
        )
        if i >= 2 and i % 14 == 2:
            signals_by_ts[t_ns + BAR_DURATION_NS] = 1
        elif i >= 9 and i % 14 == 9:
            signals_by_ts[t_ns + BAR_DURATION_NS] = -1

    bars_df = pl.DataFrame(rows)
    n_q = 40
    quotes_df = pl.DataFrame(
        {
            "t_ns": [t0 + i * 1_000_000_000 for i in range(n_q)],
            "bp": [100.00 + (0.02 if i > 15 else 0.0) for i in range(n_q)],
            "bs": [500.0] * n_q,
            "ap": [100.02 + (0.02 if i > 15 else 0.0) for i in range(n_q)],
            "as": [500.0] * n_q,
        }
    )
    trades_df = pl.DataFrame(
        {
            "t_ns": [t0 + i * 2_000_000_000 + 500_000_000 for i in range(15)],
            "p": [100.00] * 15,
            "s": [600.0] * 15,
        }
    )
    meta = {
        "data_source": "offline_deterministic_fixture",
        "symbol": "NVDA",
        "days_loaded": ["2026-10-01"],
        "bars_count": bars_df.height,
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "fit_pit_cutoff_iso": FIT_END_ISO,
    }
    return bars_df, signals_by_ts, quotes_df, trades_df, meta


def _fit_scan(
    path: Path,
    *,
    before_ns: int,
    undated: dict[Path, int] | None,
    symbols: list[str] | None = None,
) -> pl.LazyFrame:
    scan = pl.scan_parquet(path)
    if symbols is not None:
        scan = scan.filter(pl.col("symbol").is_in(symbols))
    ts = pl.col("t_ns").cast(pl.Int64, strict=False)
    # Count only invalid timestamps. Never materialize a later observation, and
    # count each L1 file once even when both the cohort and replay consume it.
    if undated is not None and path not in undated:
        undated[path] = scan.filter(ts.is_null() | (ts <= 0)).select(pl.len()).collect().item()
    return scan.filter(ts.is_between(0, before_ns, closed="none")).with_columns(ts)


def _fit_l1_pair(
    q_path: Path, t_path: Path, *, undated: dict[Path, int] | None = None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    quotes = (
        _fit_scan(q_path, before_ns=FIT_END_CLOSE_UTC_NS, undated=undated)
        .select(["t_ns", "bp", "bs", "ap", "as"])
        .head(5000)
        .collect()
    )
    trades = (
        _fit_scan(t_path, before_ns=FIT_END_CLOSE_UTC_NS, undated=undated)
        .select(["t_ns", "p", "s"])
        .head(2000)
        .collect()
    )
    return quotes, trades


def _load_lake_prewall_cohort(
    lake_root: Path,
    *,
    preferred_symbols: tuple[str, ...] = COHORT_PREFERRED_SYMBOLS,
    max_days: int = 12,
    max_symbols: int = 6,
    undated: dict[Path, int] | None = None,
) -> list[dict[str, Any]]:
    """Load up to `max_symbols` strictly FIT pre-wall (`<= 2026-10-01`) cohort slices."""
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    if not bars_root.is_dir():
        return []
    valid_days: list[str] = []
    rejected_post_fit_days: list[str] = []
    for sub in sorted(bars_root.iterdir()):
        if not sub.is_dir():
            continue
        try:
            d = assert_reflection_fit_date(sub.name)
            valid_days.append(d.isoformat())
        except PreWallViolationError:
            rejected_post_fit_days.append(sub.name)
            continue
        except ValueError:
            continue
    if not valid_days:
        if rejected_post_fit_days:
            raise PreWallViolationError(
                f"Reflection FIT PIT violation: lake contains only post-{FIT_END_ISO} "
                f"directories ({rejected_post_fit_days[:5]})"
            )
        return []

    chosen_days = valid_days[-max_days:]
    l1_candidates: list[tuple[str, pl.DataFrame, pl.DataFrame, str]] = []
    target_pool = max(max_symbols * 2, max_symbols + 2)
    for cand in preferred_symbols:
        if len(l1_candidates) >= target_pool:
            break
        q_dir = lake_root / "published-orb" / "quotes" / cand
        t_dir = lake_root / "published-orb" / "trades" / cand
        if not (q_dir.is_dir() and t_dir.is_dir()):
            continue
        common_l1 = sorted(
            {p.name for p in q_dir.glob("*.parquet")} & {p.name for p in t_dir.glob("*.parquet")}
        )
        if not common_l1:
            continue
        for fname in reversed(common_l1):
            try:
                assert_reflection_fit_date(fname[:10])
            except ValueError:
                continue
            q_cand, t_cand = _fit_l1_pair(q_dir / fname, t_dir / fname, undated=undated)
            assert_reflection_fit_frame(q_cand, ts_col="t_ns", context=f"quotes:{cand}:{fname}")
            assert_reflection_fit_frame(t_cand, ts_col="t_ns", context=f"trades:{cand}:{fname}")
            if q_cand.height >= 10 and t_cand.height >= 5:
                l1_candidates.append((cand, q_cand, t_cand, fname))
                break

    if not l1_candidates:
        return []

    l1_syms = [item[0] for item in l1_candidates]
    day_frames: list[pl.DataFrame] = []
    for day_iso in chosen_days:
        assert_reflection_fit_date(day_iso)
        try:
            day_df = validate_causal_bars(
                _fit_scan(
                    bars_root / day_iso / "*.parquet",
                    symbols=l1_syms,
                    before_ns=FIT_END_CLOSE_UTC_NS - BAR_DURATION_NS,
                    undated=undated,
                ).collect()
            )
        except FileNotFoundError:
            continue
        if day_df.height > 0:
            assert_reflection_fit_frame(day_df, ts_col="t_close_ns", context=f"bars:{day_iso}")
            day_frames.append(day_df)
    if not day_frames:
        return []

    all_bars = assert_reflection_fit_frame(
        pl.concat(day_frames, how="vertical_relaxed"),
        ts_col="t_close_ns",
        context="cohort_all_bars",
    )
    cohort: list[dict[str, Any]] = []
    for cand, q_cand, t_cand, l1_fname in l1_candidates:
        if len(cohort) >= max_symbols:
            break
        sym_bars = (
            all_bars.filter(pl.col("symbol") == cand).sort("t_ns").unique("t_ns", keep="first")
        )
        if sym_bars.height >= 200:
            cohort.append(
                {
                    "symbol": cand,
                    "bars_df": sym_bars,
                    "quotes_df": q_cand,
                    "trades_df": t_cand,
                    "l1_file": l1_fname,
                    "days_loaded": chosen_days,
                    "bars_count": sym_bars.height,
                }
            )
    return cohort


def _load_lake_prewall_dataset(
    lake_root: Path,
    *,
    preferred_symbols: tuple[str, ...] = COHORT_PREFERRED_SYMBOLS,
    max_days: int = 12,
    max_symbols: int = 6,
    undated: dict[Path, int] | None = None,
) -> tuple[pl.DataFrame, dict[int, int], pl.DataFrame, pl.DataFrame, dict[str, Any]] | None:
    """Load real multi-symbol pre-wall Parquet 1-min bars and matched real L1 quotes/trades."""
    cohort = _load_lake_prewall_cohort(
        lake_root,
        preferred_symbols=preferred_symbols,
        max_days=max_days,
        max_symbols=max_symbols,
        undated=undated,
    )
    if not cohort:
        return None

    cohort_syms = tuple(str(entry["symbol"]) for entry in cohort)
    _LAST_LAKE_COHORT_CACHE[(str(lake_root.resolve()), cohort_syms)] = cohort

    primary = cohort[0]
    bars_df = primary["bars_df"].sort("t_ns")
    quotes_df = primary["quotes_df"]
    trades_df = primary["trades_df"]
    chosen_days = list(primary["days_loaded"])

    signals_by_ts = generate_upstream_reversal_signals(
        bars_df,
        require_peak_confirmation=False,
        z_threshold=1.1,
    )

    meta = {
        "data_source": "prewall_lake_parquet",
        "symbol": str(primary["symbol"]),
        "days_loaded": chosen_days,
        "bars_count": bars_df.height,
        "l1_source": "published_orb_real_l1",
        "l1_file": str(primary["l1_file"]),
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "fit_pit_cutoff_iso": FIT_END_ISO,
        "lake_root": str(lake_root),
        "cohort_symbols": list(cohort_syms),
        "cohort_size": len(cohort),
        "cohort": [
            {
                "symbol": str(entry["symbol"]),
                "bars_count": int(entry["bars_count"]),
                "l1_file": str(entry["l1_file"]),
                "quotes_count": int(entry["quotes_df"].height),
                "trades_count": int(entry["trades_df"].height),
            }
            for entry in cohort
        ],
    }
    return bars_df, signals_by_ts, quotes_df, trades_df, meta


def _build_offline_ab_cohort(n_bars: int = 240) -> list[dict[str, Any]]:
    """Deterministic multi-symbol FIT pre-wall (2026-10-01 <= FIT cutoff) cohort for offline CI."""
    t0 = _prewall_et_ns(2026, 10, 1, 9, 30)
    specs = (
        ("NVDA", 120.0, 0.0042, 0),
        ("SMCI", 45.0, 0.0055, 5),
        ("AMD", 150.0, 0.0038, 10),
    )
    cohort: list[dict[str, Any]] = []
    for sym, base_px, amp, phase in specs:
        rows: list[dict[str, Any]] = []
        px = base_px
        for i in range(n_bars):
            t_ns = t0 + i * BAR_DURATION_NS
            cycle_pos = (i + phase) % 45
            if i < 45:
                step = 0.04 * math.sin(i * 0.6)
                vol = 20_000.0
            elif cycle_pos < 15:
                step = px * amp * (0.45 + 0.15 * math.sin(i * 0.4))
                vol = 52_000.0 if cycle_pos in (1, 2, 3, 6, 10) else 26_000.0
            elif cycle_pos < 30:
                step = -px * amp * (0.40 + 0.15 * math.cos(i * 0.4))
                vol = 50_000.0 if cycle_pos in (16, 17, 18, 22, 26) else 24_000.0
            else:
                step = (1.0 if i % 2 == 0 else -1.0) * px * 0.0012
                vol = 12_000.0
            open_p = px
            px = max(10.0, round(px + step, 4))
            hi = round(max(open_p, px) * 1.0014, 4)
            lo = round(min(open_p, px) * 0.9986, 4)
            rows.append(
                {
                    "symbol": sym,
                    "t_ns": t_ns,
                    "t_close_ns": t_ns + BAR_DURATION_NS,
                    "o": float(open_p),
                    "h": float(hi),
                    "l": float(lo),
                    "c": float(px),
                    "v": float(vol),
                }
            )
        cohort.append(
            {
                "symbol": sym,
                "bars_df": pl.DataFrame(rows),
                "days_loaded": ["2026-10-01"],
                "bars_count": n_bars,
            }
        )
    return cohort


def generate_sota_closed_loop_v2_signals(bars_df: pl.DataFrame) -> dict[int, int]:
    """Strictly causal (`t_close_ns <= FIT_END_CLOSE_UTC_NS`, `<= 2026-10-01`) MTF signals."""
    df = assert_reflection_fit_frame(
        validate_causal_bars(bars_df.sort("t_ns")),
        ts_col="t_close_ns",
        context="sota_closed_loop_v2_signals",
    )
    if df.height <= 40:
        return {}

    t_ns_arr = df["t_ns"].to_numpy().astype(np.int64)
    t_close_arr = df["t_close_ns"].to_numpy().astype(np.int64)
    opens = df["o"].to_numpy().astype(float)
    closes = df["c"].to_numpy().astype(float)
    vols = df["v"].to_numpy().astype(float)

    df_feat = df.with_columns(
        pl.from_epoch("t_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
        .dt.date()
        .alias("_ny_day"),
        pl.col("v")
        .cast(pl.Float64)
        .rolling_mean(20, min_samples=1)
        .clip(lower_bound=1.0)
        .alias("_vol_ma20"),
    ).with_columns(
        (
            (pl.col("c").cast(pl.Float64) * pl.col("v").cast(pl.Float64)).cum_sum().over("_ny_day")
            / pl.col("v")
            .cast(pl.Float64)
            .clip(lower_bound=0.0)
            .cum_sum()
            .over("_ny_day")
            .clip(lower_bound=1e-9)
        ).alias("_vwap")
    )
    vol_ma20 = df_feat["_vol_ma20"].to_numpy().astype(float)
    vwap_arr = df_feat["_vwap"].to_numpy().astype(float)

    def _completed_mtf_arrays(bucket_ns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_df = (
            df.with_columns(((pl.col("t_ns") // bucket_ns) * bucket_ns).alias("_bk"))
            .group_by("_bk", maintain_order=True)
            .agg(
                pl.col("o").first().alias("_o"),
                pl.col("c").last().alias("_c"),
            )
            .sort("_bk")
            .with_columns((pl.col("_bk") + bucket_ns).alias("_bk_close"))
        )
        return (
            b_df["_bk_close"].to_numpy().astype(np.int64),
            b_df["_o"].to_numpy().astype(float),
            b_df["_c"].to_numpy().astype(float),
        )

    b5_close, b5_open, b5_c = _completed_mtf_arrays(5 * 60_000_000_000)
    b15_close, b15_open, b15_c = _completed_mtf_arrays(15 * 60_000_000_000)
    peak_sigs = generate_upstream_reversal_signals(
        df,
        require_peak_confirmation=True,
        z_threshold=1.5,
        resample_5min_triggers=True,
    )

    signals: dict[int, int] = {}
    last_sig_idx = -100
    last_sig_dir = 0
    for idx in range(40, df.height):
        tc = int(t_close_arr[idx])
        if tc > DISCOVERY_WALL_UTC_NS or int(t_ns_arr[idx]) > DISCOVERY_WALL_UTC_NS:
            break
        k5 = int(np.searchsorted(b5_close, tc, side="right")) - 1
        k15 = int(np.searchsorted(b15_close, tc, side="right")) - 1
        if k5 < 1 or k15 < 1:
            continue

        mtf_long = (
            b5_c[k5] > b5_open[k5] and b5_c[k5] >= b5_c[k5 - 1] and b15_c[k15] >= b15_open[k15]
        )
        mtf_short = (
            b5_c[k5] < b5_open[k5] and b5_c[k5] <= b5_c[k5 - 1] and b15_c[k15] <= b15_open[k15]
        )
        vol_ignited = vols[idx] >= 1.6 * vol_ma20[idx]
        peak_dir = int(peak_sigs.get(tc, 0))

        cand = 0
        if vol_ignited and mtf_long and closes[idx] > opens[idx] and closes[idx] > vwap_arr[idx]:
            cand = 1
        elif vol_ignited and mtf_short and closes[idx] < opens[idx] and closes[idx] < vwap_arr[idx]:
            cand = -1
        elif peak_dir == 1 and mtf_long and vols[idx] >= vol_ma20[idx]:
            cand = 1
        elif peak_dir == -1 and mtf_short and vols[idx] >= vol_ma20[idx]:
            cand = -1

        if cand != 0 and ((idx - last_sig_idx) >= 5 or cand != last_sig_dir):
            signals[tc] = cand
            last_sig_idx = idx
            last_sig_dir = cand
    return signals


def _summarize_ab_arm(
    arm_name: str,
    cohort: Sequence[Mapping[str, Any]],
    *,
    signal_fn: Any,
    backtest_kwargs: Mapping[str, Any],
    cost_bps_per_side: Decimal,
) -> dict[str, Any]:
    all_rets: list[float] = []
    oos_rets: list[float] = []
    sym_returns_pct: list[float] = []
    per_symbol: dict[str, dict[str, Any]] = {}
    evaluated_syms: list[str] = []

    for entry in cohort:
        sym = str(entry["symbol"])
        sym_bars: pl.DataFrame = entry["bars_df"]
        sigs = signal_fn(sym_bars)
        bt = run_nautilus_signal_backtest(
            sym_bars,
            sigs,
            allow_observational_postwall_replay=False,
            cost_bps_per_side=cost_bps_per_side,
            **dict(backtest_kwargs),
        )
        rets = [float(r) for r in bt.trade_returns]
        split_i = max(1, len(rets) // 2)
        sym_oos = rets[split_i:] if len(rets) >= 2 else rets
        all_rets.extend(rets)
        oos_rets.extend(sym_oos)
        if rets:
            sym_returns_pct.append(float(bt.total_return_pct))
        evaluated_syms.append(sym)
        sym_wins = sum(1 for r in rets if r > 0.0)
        per_symbol[sym] = {
            "n_trades": len(rets),
            "total_return_pct": round(float(bt.total_return_pct), 4) if rets else None,
            "mean_bps": round(float(np.mean(rets)) * 1e4, 4) if rets else None,
            "oos_mean_bps": round(float(np.mean(sym_oos)) * 1e4, 4) if sym_oos else None,
            "win_rate": round(sym_wins / len(rets), 4) if rets else None,
            "stops_attached": int(bt.stops_attached),
            "trailing_ratchets": int(bt.trailing_ratchets),
        }

    wins = [r for r in all_rets if r > 0.0]
    losses = [r for r in all_rets if r < 0.0]
    gross_win = float(sum(wins))
    gross_loss = abs(float(sum(losses)))
    pf = round(gross_win / gross_loss, 4) if gross_loss > 1e-12 else None
    mean_bps = round(float(np.mean(all_rets)) * 1e4, 4) if all_rets else None
    oos_mean_bps = round(float(np.mean(oos_rets)) * 1e4, 4) if oos_rets else None
    win_rate = round(len(wins) / len(all_rets), 4) if all_rets else None
    mean_ret_pct = round(float(np.mean(sym_returns_pct)), 4) if sym_returns_pct else None
    return {
        "arm": arm_name,
        "symbols": evaluated_syms,
        "n_symbols": len(evaluated_syms),
        "n_trades": len(all_rets),
        "mean_return_bps": mean_bps,
        "oos_mean_bps": oos_mean_bps,
        "expectancy_bps": mean_bps,
        "total_return_pct": mean_ret_pct,
        "win_rate": win_rate,
        "profit_factor": pf,
        "cost_bps_per_side": float(cost_bps_per_side),
        "per_symbol": per_symbol,
    }


def run_prewall_ab_benchmark(
    cohort: Sequence[Mapping[str, Any]],
    *,
    cost_bps_1x: Decimal,
    enable_sim_modules: bool,
) -> dict[str, Any]:
    """Run paired strictly causal pre-wall A/B benchmark through NautilusTrader v2."""
    baseline_res = _summarize_ab_arm(
        "baseline",
        cohort,
        signal_fn=lambda df: generate_upstream_reversal_signals(
            df, require_peak_confirmation=False, z_threshold=1.1
        ),
        backtest_kwargs={
            "auto_reverse": False,
            "auto_reentry": True,
            "reentry_cooldown_secs": 240,
            "enable_24x5_trailing": False,
            "enable_native_5m_bars": True,
            "fixed_qty": 10,
            "enable_default_sim_modules": enable_sim_modules,
        },
        cost_bps_per_side=cost_bps_1x,
    )
    sota_res = _summarize_ab_arm(
        "sota_closed_loop_v2",
        cohort,
        signal_fn=generate_sota_closed_loop_v2_signals,
        backtest_kwargs={
            "auto_reverse": True,
            "auto_reentry": True,
            "reentry_cooldown_secs": 60,
            "enable_24x5_trailing": True,
            "session_protection_24x5": POOLED_TRAILING_SCHEDULES["wide_natr_adaptive"],
            "r_lock_preset": "breathing_compound",
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": Decimal("1.5"),
            "calibrated_min_trailing_pct": Decimal("0.0050"),
            "enable_native_5m_bars": True,
            "fixed_qty": 10,
            "enable_default_sim_modules": enable_sim_modules,
        },
        cost_bps_per_side=cost_bps_1x,
    )

    def delta(metric: str) -> float | None:
        left, right = sota_res[metric], baseline_res[metric]
        return None if left is None or right is None else round(left - right, 4)

    delta_oos = delta("oos_mean_bps")
    delta_pf = delta("profit_factor")
    return {
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "fit_pit_cutoff_iso": FIT_END_ISO,
        "strict_causal_pit": True,
        "zero_lookahead": True,
        "cohort_symbols": list(sota_res["symbols"]),
        "cohort_size": int(sota_res["n_symbols"]),
        "baseline": baseline_res,
        "sota_closed_loop_v2": sota_res,
        "delta_mean_bps": delta("mean_return_bps"),
        "delta_oos_bps": delta_oos,
        "delta_profit_factor": delta_pf,
        "delta_total_return_pct": delta("total_return_pct"),
        "sota_beats_baseline": (delta_oos > 0.0 and delta_pf >= 0.0)
        if delta_oos is not None and delta_pf is not None
        else None,
    }


def _load_lake_multi_l1_slices(
    lake_root: Path,
    *,
    preferred_symbols: tuple[str, ...],
    max_slices: int = 24,
    undated: dict[Path, int] | None = None,
) -> list[tuple[str, pl.DataFrame, pl.DataFrame]]:
    """Load up to `max_slices` strictly pre-wall (`<= 2026-10-15`) published-orb L1 slices."""
    slices: list[tuple[str, pl.DataFrame, pl.DataFrame]] = []
    q_base = lake_root / "published-orb" / "quotes"
    t_base = lake_root / "published-orb" / "trades"
    if not (q_base.is_dir() and t_base.is_dir()):
        return slices
    seen_syms = list(preferred_symbols)
    extra_syms = sorted(
        p.name for p in q_base.iterdir() if p.is_dir() and p.name not in set(seen_syms)
    )
    for cand in (*seen_syms, *extra_syms):
        if len(slices) >= max_slices:
            break
        q_dir = q_base / cand
        t_dir = t_base / cand
        if not (q_dir.is_dir() and t_dir.is_dir()):
            continue
        common_l1 = sorted(
            {p.name for p in q_dir.glob("*.parquet")} & {p.name for p in t_dir.glob("*.parquet")}
        )
        per_sym = 0
        for fname in reversed(common_l1):
            if len(slices) >= max_slices or per_sym >= 3:
                break
            try:
                assert_reflection_fit_date(fname[:10])
            except ValueError:
                continue
            q_cand, t_cand = _fit_l1_pair(q_dir / fname, t_dir / fname, undated=undated)
            assert_reflection_fit_frame(q_cand, ts_col="t_ns", context=f"l1_quotes:{cand}:{fname}")
            assert_reflection_fit_frame(t_cand, ts_col="t_ns", context=f"l1_trades:{cand}:{fname}")
            if q_cand.height >= 10 and t_cand.height >= 5:
                slices.append((cand, q_cand, t_cand))
                per_sym += 1
    return slices


def _http_request(
    method: str,
    url: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 2.5,
) -> tuple[int, bytes]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported URL scheme or host: {url}")
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        resp = conn.getresponse()
        return int(resp.status), resp.read()
    finally:
        conn.close()


def _http_reachable(url: str, timeout: float = 2.0) -> bool:
    try:
        status, _ = _http_request("GET", url, timeout=timeout)
        return 200 <= status < 400
    except (http.client.HTTPException, TimeoutError, ValueError, OSError):
        return False


def _push_xerj_lesson(xerj_url: str, payload: dict[str, Any]) -> dict[str, Any]:
    doc_id = (
        f"reflection-{str(payload.get('timestamp_utc', ''))[:10]}"
        f"-{payload.get('best_profile') or 'none'}"
    )
    safe_id = urllib.parse.quote(doc_id, safe="-_.")
    endpoint = f"{xerj_url.rstrip('/')}/tier0-compounding-lessons/_doc/{safe_id}"
    try:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        _, raw = _http_request(
            "PUT",
            endpoint,
            body=body,
            headers={"Content-Type": "application/json"},
            timeout=3.0,
        )
        res = json.loads(raw.decode("utf-8"))
        return {
            "pushed": True,
            "index": "tier0-compounding-lessons",
            "id": res.get("_id", doc_id),
        }
    except (
        http.client.HTTPException,
        json.JSONDecodeError,
        TimeoutError,
        ValueError,
        OSError,
    ) as exc:
        return {"pushed": False, "error": type(exc).__name__}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as cleanup:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, mode="w", encoding="utf-8", delete=False
        ) as stream:
            tmp = Path(stream.name)
            cleanup.callback(tmp.unlink, missing_ok=True)
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(tmp, path)


def _split_signals_by_leg(signals_by_ts: dict[int, int]) -> dict[str, dict[int, int]]:
    return {
        "LONG": {ts: 1 for ts, sig in signals_by_ts.items() if sig > 0},
        "SHORT": {ts: -1 for ts, sig in signals_by_ts.items() if sig < 0},
        "COMBINED": dict(signals_by_ts),
    }


def _read_json_optional(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _summarize_starred_frontier(starred_doc: dict[str, Any]) -> dict[str, Any]:
    def _sub_dict(doc: dict[str, Any], key: str) -> dict[str, Any]:
        val = doc.get(key)
        return val if isinstance(val, dict) else {}

    starred_summary_block = _sub_dict(starred_doc, "summary")
    starred_versions = _sub_dict(starred_doc, "versions")
    starred_engines = _sub_dict(starred_doc, "engines") or _sub_dict(starred_doc, "capabilities")
    verified = sum(
        (v.get("status") == "VERIFIED_PASS" if isinstance(v, dict) else v is True)
        for v in starred_engines.values()
    )
    starred_all_ok = (
        starred_summary_block.get(
            "all_engines_pass",
            starred_doc.get(
                "all_ok",
                starred_doc.get("ok", bool(starred_engines) and verified == len(starred_engines)),
            ),
        )
        is True
    )
    return {
        "present": bool(starred_doc),
        "schema_version": starred_doc.get("schema_version"),
        "generated_at_utc": starred_doc.get("generated_at_utc"),
        "all_engines_ok": starred_all_ok,
        "engines_verified_pass": starred_summary_block.get("engines_verified_pass", verified),
        "engines_total": starred_summary_block.get("engines_total", len(starred_engines)),
        "graduated_packages": list(
            starred_doc.get("graduated_packages") or sorted(starred_versions)
        ),
    }


def _collect_tv_compounding_summary(
    target_manifest_dir: Path, paper_doc: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Use only the checked generation, even when paper has an older snapshot."""
    from tier0_sota.tv.tickets import read_ticket_pack

    state, docs = read_ticket_pack(target_manifest_dir / "tv_sota_pack")
    comp = docs.get("tv_compounding_manifest", {})
    movers = _read_json_optional(target_manifest_dir / "live_whole_market_movers_manifest.json")
    entries = movers.get("entries")
    macro = movers.get("macro_regime") or comp.get("macro_regime")
    shas = comp.get("pine_shas")
    counts = {
        key: comp[key] if type(comp.get(key)) is int else None
        for key in (
            "tickets_count",
            "ready_tickets_count",
            "standby_presets_count",
            "staged_presets_total",
            "duckdb_audit_rows",
            "darkpool_trf_covered_count",
        )
    }
    for key in ("unusual_vol_count", "darkpool_hits_count"):
        active, standby = comp.get(key), comp.get(f"standby_{key}")
        counts[key] = active + standby if type(active) is int and type(standby) is int else None
    counts["pine_scripts_hashed"] = len(shas) if isinstance(shas, dict) else None
    return {
        **state,
        **counts,
        "reason": state["reason"] or ("MISSING_TV_FIGURES" if None in counts.values() else None),
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "qty": 1,
        "active_session": comp.get("active_session"),
        "scanner_ranked_count": len(entries) if isinstance(entries, list) else None,
        "scanner_extreme_eligible_count": sum(
            isinstance(e, dict) and e.get("extreme_mover_eligible") is True for e in entries
        )
        if isinstance(entries, list)
        else None,
        "macro_regime": macro.get("regime") if isinstance(macro, dict) else None,
        "macro_regime_label": macro.get("regime_label") if isinstance(macro, dict) else None,
        "pine_shas": shas if isinstance(shas, dict) else {},
    }


def _compounding_verdict(
    sim_delta_oos: float | None,
    sota_oos_bps: float | None,
    paper_cf: Mapping[str, Any],
    live_cf: Mapping[str, Any],
) -> tuple[str, dict[str, str]]:
    avoided = []
    counterfactual_status = {}
    for name, arm in (("paper", paper_cf), ("live", live_cf)):
        pnl, saved = arm.get("baseline_pnl_usd"), arm.get("avoided_bleed_usd")
        if pnl is None or saved is None:
            counterfactual_status[name] = "UNKNOWN"
        else:
            avoided.append(saved)
            counterfactual_status[name] = "BLEEDING" if pnl < 0 and saved <= 0 else "NOT_BLEEDING"

    compounding_verdict: Literal["IMPROVING", "PLATEAU", "REGRESSING", "UNKNOWN"]
    if sim_delta_oos is None or sota_oos_bps is None:
        compounding_verdict = "UNKNOWN"
    elif sim_delta_oos < -1.0 or (
        sota_oos_bps < 0.0 and "BLEEDING" in counterfactual_status.values() and max(avoided) <= 0.0
    ):
        compounding_verdict = "REGRESSING"
    elif sim_delta_oos > 0.5 and (sota_oos_bps > 0.0 or any(v > 0.0 for v in avoided)):
        compounding_verdict = "IMPROVING"
    else:
        compounding_verdict = "PLATEAU"
    return compounding_verdict, counterfactual_status


def _summarize_six_gate_report(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "verdict": report["verdict"],
        "promoted": bool(report["promoted"]),
        "gates": dict(report["gates"]),
        "n_trials_total": int(report["n_trials_total"]),
        "total_return_pct_1x": round(float(report["bt_1x"].total_return_pct), 6),
        "total_return_pct_2x": round(float(report["bt_2x"].total_return_pct), 6),
        "falsification_1x": report["falsification_1x"],
        "falsification_2x": report["falsification_2x"],
        "l1_markout": report["l1_markout"],
    }


def _read_reflection_trial_count(path: Path) -> int:
    """Validate the ledger before using provenance's tolerant cumulative count."""
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        if path.is_symlink():
            raise
        return 0

    totals = {"K_counted_at_freeze", "cumulative_K_after"}
    increments = {"trials_evaluated", "n_trials_added"}
    with stream:
        before = os.fstat(stream.fileno())
        if not before.st_size:
            raise ValueError(f"Empty trial ledger {path}")
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            error = f"Invalid trial ledger {path} at line {line}"
            try:
                row = json.loads(raw.decode("utf-8"))
            except ValueError as exc:
                raise ValueError(error) from exc
            # Appending after an unterminated record would corrupt both records.
            if not isinstance(row, dict) or not raw.endswith(b"\n"):
                raise ValueError(error)
            for key in (totals | increments) & row.keys():
                if type(row[key]) is not int or row[key] < 0:
                    raise ValueError(error)
            for key in ("counted_in_K", "is_trial"):
                if key in row and not isinstance(row[key], bool):
                    raise ValueError(error)
            if "counted_in_K" not in row and totals.isdisjoint(row):
                raise ValueError(error)
            if row.get("counted_in_K") and increments.isdisjoint(row):
                raise ValueError(error)

        count = read_trial_ledger_cumulative_k(path, floor_k=0)
        after = path.stat()
        if (
            not os.path.samestat(before, after)
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_size != after.st_size
        ):
            raise ValueError(f"Trial ledger changed while reading {path}")
        return count


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def assess_performance_health(manifest_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Derive fail-closed health status & required upstream remediations from telemetry."""
    assert_no_sealed_holdout_evidence(
        manifest_snapshot,
        allow_postwall_live=False,
        allow_policy_cutoff_mentions=True,
        context="assess_performance_health.manifest_snapshot",
    )
    perf_src: dict[str, Any] = {}
    if isinstance(manifest_snapshot.get("performance_metrics"), dict):
        perf_src = manifest_snapshot["performance_metrics"]
    elif isinstance(manifest_snapshot.get("paper_farm"), dict):
        pf_block = manifest_snapshot["paper_farm"]
        summary_block = pf_block.get("summary")
        perf_src = summary_block if isinstance(summary_block, dict) else pf_block

    if perf_src.get("roundtrips") == 0:
        perf_src = {}
    perf_metrics: dict[str, float | None] = {
        "realized_pnl_usd": _opt_float(perf_src.get("realized_pnl_usd")),
        "profit_factor": _opt_float(perf_src.get("profit_factor")),
        "expectancy_usd": _opt_float(perf_src.get("expectancy_usd")),
        "win_rate": _opt_float(perf_src.get("win_rate")),
        "avg_win_usd": _opt_float(perf_src.get("avg_win_usd")),
        "avg_loss_usd": _opt_float(perf_src.get("avg_loss_usd")),
    }

    live_src: dict[str, Any] = {}
    if isinstance(manifest_snapshot.get("live_performance_metrics"), dict):
        live_src = manifest_snapshot["live_performance_metrics"]
    elif isinstance(manifest_snapshot.get("paper_farm"), dict) and isinstance(
        manifest_snapshot["paper_farm"].get("live_1share_performance"), dict
    ):
        live_src = manifest_snapshot["paper_farm"]["live_1share_performance"]
    if live_src.get("roundtrips") == 0:
        live_src = {}
    live_pf = _opt_float(live_src.get("profit_factor"))
    live_exp = _opt_float(live_src.get("expectancy_usd"))

    raw_sim_ab = manifest_snapshot.get("sim_ab_benchmark")
    sim_ab: dict[str, Any] = raw_sim_ab if isinstance(raw_sim_ab, dict) else {}
    raw_sota = sim_ab.get("sota_closed_loop_v2")
    sota_arm: dict[str, Any] = raw_sota if isinstance(raw_sota, dict) else {}
    sim_oos_bps = _opt_float(sota_arm.get("oos_mean_bps"))
    if sim_oos_bps is None:
        sim_oos_bps = _opt_float(manifest_snapshot.get("sim_oos_bps"))

    if sota_arm.get("n_trades") == 0:
        sim_oos_bps = None

    quarantined = [
        str(s).strip().upper()
        for s in (manifest_snapshot.get("quarantined_symbols") or ())
        if str(s).strip()
    ]

    reasons: list[str] = []
    remediations: list[str] = []
    pf = perf_metrics["profit_factor"]
    exp = perf_metrics["expectancy_usd"]
    pnl = perf_metrics["realized_pnl_usd"]

    if pf is not None and pf < 1.0:
        reasons.append(f"profit_factor={pf:.4f} < 1.0")
        remediations.append(
            "Enforce COMPOUNDING_BLEED_QUARANTINE and 0.35x step-down on negative-PF symbols/lanes."
        )
    if exp is not None and exp < 0.0:
        reasons.append(f"expectancy_usd={exp:.2f} < 0")
        remediations.append(
            "Sync session-calibrated BE+fee floors (tca_calibration_manifest.json) and "
            "require T1 breathing R-activation."
        )
    if pnl is not None and pnl < 0.0:
        reasons.append(f"realized_pnl_usd={pnl:.2f} < 0")
    if live_pf is not None and live_pf < 1.0:
        reasons.append(f"live_profit_factor={live_pf:.4f} < 1.0")
        remediations.append(
            "Block live 1-share entries for quarantined negative-expectancy symbols."
        )
    if live_exp is not None and live_exp < 0.0:
        reasons.append(f"live_expectancy_usd={live_exp:.2f} < 0")
    if sim_oos_bps is not None and sim_oos_bps < 0.0:
        reasons.append(f"sim_oos_bps={sim_oos_bps:.4f} < 0")
        remediations.append(
            "Require causal MTF (5m/15m) + volume-ignition (>=1.6x) confirmation and "
            "wide_natr_adaptive breathing trailing in pre-wall sim."
        )
    if quarantined:
        remediations.append(
            f"Maintain active quarantine on bleeding symbols: {', '.join(quarantined)}."
        )

    remediation_required = bool(
        (pf is not None and pf < 1.0)
        or (exp is not None and exp < 0.0)
        or (live_pf is not None and live_pf < 1.0)
        or (live_exp is not None and live_exp < 0.0)
        or (sim_oos_bps is not None and sim_oos_bps < 0.0)
    )
    severe_paper = (pf is not None and pf < 0.65) and (exp is not None and exp < 0.0)
    severe_sim_and_paper = (sim_oos_bps is not None and sim_oos_bps < 0.0) and (
        (pf is not None and pf < 1.0) or (exp is not None and exp < 0.0)
    )
    severe_sim_delta = (
        isinstance(sim_ab.get("delta_oos_bps"), (int, float))
        and float(sim_ab["delta_oos_bps"]) < -1.0
        and (sim_oos_bps is not None and sim_oos_bps < 0.0)
    )

    status: Literal["HEALTHY", "REMEDIATION_REQUIRED", "REGRESSING", "UNKNOWN"]
    if severe_sim_and_paper or severe_paper or severe_sim_delta:
        status = "REGRESSING"
    elif remediation_required:
        status = "REMEDIATION_REQUIRED"
    elif all(value is None for value in (pf, exp, live_pf, live_exp, sim_oos_bps)):
        status = "UNKNOWN"
    else:
        status = "HEALTHY"

    return {
        "performance_health_status": status,
        "remediation_required": None if status == "UNKNOWN" else remediation_required,
        "remediation_reasons": reasons,
        "required_upstream_remediations": list(dict.fromkeys(remediations)),
        "performance_metrics": perf_metrics,
        "sim_oos_bps": sim_oos_bps,
        "quarantined_symbols": quarantined,
    }


def run_compounding_reflection(
    *,
    offline: bool = False,
    mode: Literal["lake", "offline"] | None = None,
    manifest_dir: Path | None = None,
    optuna_db: Path | None = None,
    inspect_log_dir: Path | None = None,
    mlflow_uri: str | None = None,
    xerj_url: str | None = None,
    lake_root: Path | None = None,
    ledger_path: Path | None = None,
    write_ledger: bool | None = None,
) -> dict[str, Any]:
    """Run Flywheel A (prewall-lake + cross-leg empirical PBO + Clarabel) & Flywheel B."""
    resolved_mode: Literal["lake", "offline"] = "offline" if offline else (mode or "lake")
    is_offline = resolved_mode == "offline"
    if not is_offline and write_ledger is False:
        raise ValueError("Lake reflection requires trial ledger accounting")

    data_root = _default_data_root()
    default_manifest_dir = (data_root / "manifests").resolve()
    input_manifest_dir = manifest_dir if manifest_dir is not None else default_manifest_dir
    # The cockpit consumes the lake summary. Offline artifacts stay isolated from paper.
    target_manifest_dir = (
        data_root / "reflection" / "offline"
        if is_offline and manifest_dir is None
        else input_manifest_dir
    )
    resolved_ledger_path = ledger_path or input_manifest_dir / DEFAULT_TRIAL_LEDGER_FILENAME
    effective_write_ledger = not is_offline if write_ledger is None else write_ledger
    if is_offline:
        shared_state = _resolve_state_root().resolve()
        if (
            effective_write_ledger
            and resolved_ledger_path.resolve()
            == (default_manifest_dir / DEFAULT_TRIAL_LEDGER_FILENAME).resolve()
        ):
            raise ValueError("Offline reflection cannot append to the ledger in shared manifests")
        for path in (
            target_manifest_dir,
            optuna_db or target_manifest_dir / "state" / "optuna.db",
            inspect_log_dir or target_manifest_dir / "state" / "inspect-logs",
            resolved_ledger_path if effective_write_ledger else None,
        ):
            if path is not None and path.resolve().is_relative_to(default_manifest_dir):
                raise ValueError("Offline reflection cannot write to shared manifests")
            if path is not None and path.resolve().is_relative_to(shared_state):
                raise ValueError("Offline reflection cannot write to shared state")

    # Keep this descriptor open until publication. Never unlink the inode while locked.
    with contextlib.ExitStack() as stack:
        if not is_offline:
            import fcntl

            path = resolved_ledger_path.resolve()
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.with_name(path.name + ".reflection.lock").open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another lake reflection already running for {path}") from exc
        return _run_reflection(
            resolved_mode=resolved_mode,
            input_manifest_dir=input_manifest_dir,
            target_manifest_dir=target_manifest_dir,
            publish_policy=manifest_dir is not None,
            data_root=data_root,
            optuna_db=optuna_db,
            inspect_log_dir=inspect_log_dir,
            mlflow_uri=mlflow_uri,
            xerj_url=xerj_url,
            lake_root=lake_root,
            resolved_ledger_path=resolved_ledger_path,
            effective_write_ledger=effective_write_ledger,
        )


def _run_reflection(
    *,
    resolved_mode: Literal["lake", "offline"],
    input_manifest_dir: Path,
    target_manifest_dir: Path,
    publish_policy: bool,
    data_root: Path,
    optuna_db: Path | None,
    inspect_log_dir: Path | None,
    mlflow_uri: str | None,
    xerj_url: str | None,
    lake_root: Path | None,
    resolved_ledger_path: Path,
    effective_write_ledger: bool,
) -> dict[str, Any]:
    compounding_run_id = str(uuid.uuid4())
    default_manifest_dir = (data_root / "manifests").resolve()
    is_offline = resolved_mode == "offline"
    prior_ledger_k = _read_reflection_trial_count(resolved_ledger_path)
    target_manifest_dir.mkdir(parents=True, exist_ok=True)
    # Only treat manifest_dir as isolated when it differs from canonical <data_root>/manifests
    custom_dir = target_manifest_dir.resolve() != default_manifest_dir

    storage_url, resolved_optuna_storage_path = _resolve_optuna_storage_url(
        target_manifest_dir, custom_dir, optuna_db
    )
    resolved_inspect_dir = (
        inspect_log_dir
        if inspect_log_dir is not None
        else _default_inspect_log_dir(target_manifest_dir, custom_dir)
    )
    resolved_inspect_dir.mkdir(parents=True, exist_ok=True)

    resolved_lake = lake_root if lake_root is not None else (data_root / "prewall-lake")
    l1_slices: list[tuple[str, pl.DataFrame, pl.DataFrame]] = []
    ab_cohort: list[dict[str, Any]] = []
    undated: dict[Path, int] = {}
    if resolved_mode == "offline":
        bars_df, signals_by_ts, quotes_df, trades_df, data_meta = _build_offline_prewall_dataset()
        ab_cohort = _build_offline_ab_cohort()
    else:
        loaded_lake = _load_lake_prewall_dataset(resolved_lake, undated=undated)
        if loaded_lake is None:
            raise FileNotFoundError(
                f"Pre-wall lake dataset unavailable at {resolved_lake}; "
                "refused silent offline fixture fallback (pass --offline explicitly)."
            )
        bars_df, signals_by_ts, quotes_df, trades_df, data_meta = loaded_lake
        cohort_syms = tuple(str(s) for s in (data_meta.get("cohort_symbols") or ()))
        cached_cohort = _LAST_LAKE_COHORT_CACHE.get((str(resolved_lake.resolve()), cohort_syms))
        if cached_cohort:
            ab_cohort = cached_cohort
        else:
            ab_cohort = [
                {
                    "symbol": str(data_meta["symbol"]),
                    "bars_df": bars_df,
                    "days_loaded": list(data_meta.get("days_loaded") or ()),
                    "bars_count": bars_df.height,
                }
            ]
        l1_slices = _load_lake_multi_l1_slices(
            resolved_lake,
            preferred_symbols=COHORT_PREFERRED_SYMBOLS,
            max_slices=24,
            undated=undated,
        )
        data_meta["l1_slices_loaded"] = len(l1_slices)

    dataset_digest = compute_dataset_digest(
        frame=bars_df,
        metadata=data_meta,
        extra_parts=(resolved_mode, str(data_meta.get("symbol", ""))),
    )
    data_meta["dataset_digest"] = dataset_digest
    days_loaded = list(data_meta.get("days_loaded") or ())
    split_window_label = (
        f"{days_loaded[0]}..{days_loaded[-1]}"
        if len(days_loaded) >= 2
        else (str(days_loaded[0]) if days_loaded else DISCOVERY_WALL_ISO)
    )

    sym = str(data_meta["symbol"])
    if l1_slices:
        hft_markout_buy = evaluate_hftbacktest_multi_order_markout(
            slices=l1_slices,
            side="BUY",
            include_prob_queue_sensitivity=True,
        )
        hft_markout_sell = evaluate_hftbacktest_multi_order_markout(
            slices=l1_slices,
            side="SELL",
            include_prob_queue_sensitivity=True,
        )
    else:
        hft_markout_buy = evaluate_hftbacktest_multi_order_markout(
            quotes_df=quotes_df,
            trades_df=trades_df,
            symbol=sym,
            side="BUY",
            include_prob_queue_sensitivity=True,
        )
        hft_markout_sell = evaluate_hftbacktest_multi_order_markout(
            quotes_df=quotes_df,
            trades_df=trades_df,
            symbol=sym,
            side="SELL",
            include_prob_queue_sensitivity=True,
        )
    hft_markout: dict[str, Any] = {
        **hft_markout_buy,
        "by_side": {"BUY": hft_markout_buy, "SELL": hft_markout_sell},
    }
    hft_markout_by_side: dict[str, dict[str, Any]] = {
        "BUY": hft_markout_buy,
        "SELL": hft_markout_sell,
    }

    leg_signals = _split_signals_by_leg(signals_by_ts)
    profile_names = list(STRATEGY_PROFILES.keys())

    sim_cost_1x = TCA_CALIBRATED_COST_BPS_1X if not is_offline else Decimal("4.0")
    sim_cost_2x = TCA_CALIBRATED_COST_BPS_2X if not is_offline else Decimal("8.0")
    enable_sim_modules = not is_offline
    cost_table: dict[str, Any] = {
        "cost_bps_1x_per_side": float(sim_cost_1x),
        "cost_bps_2x_per_side": float(sim_cost_2x),
        "enable_default_sim_modules": enable_sim_modules,
        "mode": resolved_mode,
    }

    # Pre-collect empirical per-profile return matrices for every leg so PBO is 100% empirical
    trial_returns_by_leg: dict[str, list[np.ndarray]] = {"LONG": [], "SHORT": [], "COMBINED": []}
    profile_combined_returns: dict[str, np.ndarray] = {}
    cached_bt_1x: dict[tuple[str, str], Any] = {}
    cached_bt_2x_combined: dict[str, Any] = {}
    cached_six_gate_combined: dict[str, dict[str, Any]] = {}

    for pname in profile_names:
        cfg = {**STRATEGY_PROFILES[pname], "enable_default_sim_modules": enable_sim_modules}
        bt_comb = run_nautilus_signal_backtest(
            bars_df, leg_signals["COMBINED"], cost_bps_per_side=sim_cost_1x, **cfg
        )
        cached_bt_1x[(pname, "COMBINED")] = bt_comb
        comb_arr = np.asarray(bt_comb.trade_returns, dtype=float)
        profile_combined_returns[pname] = comb_arr
        trial_returns_by_leg["COMBINED"].append(comb_arr)

        single_leg_cfg = {**cfg, "auto_reverse": False}
        for leg in ("LONG", "SHORT"):
            bt_leg = run_nautilus_signal_backtest(
                bars_df, leg_signals[leg], cost_bps_per_side=sim_cost_1x, **single_leg_cfg
            )
            cached_bt_1x[(pname, leg)] = bt_leg
            trial_returns_by_leg[leg].append(np.asarray(bt_leg.trade_returns, dtype=float))

    optuna_study_name = f"tier0_sota_trailing_robustness_v2_{resolved_mode}_{dataset_digest[:8]}"
    # Every profile has now been backtested. Count those trials before scoring any
    # gates, including the Optuna objective. Other studies can append during backtests.
    initial_ledger_k = prior_ledger_k
    if effective_write_ledger:
        ledger_res = append_trial_ledger_entry(
            resolved_ledger_path,
            study_id=optuna_study_name,
            hypothesis_id="DUAL_FLYWHEEL_COMPOUNDING_REFLECTION",
            trials_evaluated=len(profile_names),
            prior_k=initial_ledger_k,
            compounding_run_id=compounding_run_id,
            objective_kind="RETURN",
            registered_hypothesis=False,
            prewall_cutoff_iso=DISCOVERY_WALL_ISO,
        )
        prior_ledger_k = ledger_res["record"]["prior_cumulative_K"]
        if not ledger_res["appended"] or prior_ledger_k < initial_ledger_k:
            raise RuntimeError("Invalid trial ledger append result")
    prelim_trials = prior_ledger_k + len(profile_names)
    provenance_bundle = build_provenance_bundle(
        study_id=optuna_study_name,
        fill_model=(
            "UsEquitiesMicrostructureFillModel" if not is_offline else "DefaultFillModelOffline"
        ),
        latency_model=(
            "StaticLatencyModel(alpaca_sip_calibrated)" if not is_offline else "ZeroLatencyOffline"
        ),
        cost_table=cost_table,
        seed=0,
        claim_ceiling=(
            "OFFLINE_FIXTURE_CI_ONLY" if is_offline else "PREWALL_REFLECTION_PAPER_ONLY"
        ),
        n_trials_cumulative=prelim_trials,
        dataset_frame=bars_df,
        dataset_metadata=data_meta,
        dataset_digest=dataset_digest,
        data_root=None if custom_dir else data_root,
        split_config=SplitConfigV1(
            prewall_cutoff=DISCOVERY_WALL_ISO,
            cpcv_min_samples=MIN_CPCV_SAMPLES,
            holdout_window=split_window_label,
        ),
        compounding_run_id=compounding_run_id,
        optuna_study_name=optuna_study_name,
    )

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = optuna.storages.RDBStorage(url=storage_url)
    study = optuna.create_study(
        study_name=optuna_study_name,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
    )
    study.set_user_attr("git_commit", provenance_bundle.manifest.git_commit)
    study.set_user_attr("data_digest", dataset_digest)
    study.set_user_attr("mode", resolved_mode)
    study.set_user_attr("split_window", split_window_label)
    study.set_user_attr("compounding_run_id", compounding_run_id)

    profile_results: dict[str, dict[str, Any]] = {}
    try:
        for profile_name in profile_names:
            study.enqueue_trial({"profile": profile_name})

        def _objective(trial: optuna.Trial) -> float:
            profile_name = str(trial.suggest_categorical("profile", profile_names))
            cfg = {
                **STRATEGY_PROFILES[profile_name],
                "enable_default_sim_modules": enable_sim_modules,
            }
            six_gate = evaluate_six_gate_falsification(
                bars_df=bars_df,
                signals_by_ts=leg_signals["COMBINED"],
                n_trials_total=prelim_trials,
                cost_bps_1x=sim_cost_1x,
                cost_bps_2x=sim_cost_2x,
                l1_quotes_df=quotes_df,
                l1_trades_df=trades_df,
                l1_side="BUY",
                backtest_kwargs=cfg,
                trial_returns=trial_returns_by_leg["COMBINED"],
                precomputed_bt_1x=cached_bt_1x.get((profile_name, "COMBINED")),
                precomputed_l1_markout=hft_markout_by_side["BUY"],
            )
            cached_bt_2x_combined[profile_name] = six_gate["bt_2x"]
            cached_six_gate_combined[profile_name] = six_gate
            bt_res = six_gate["bt_1x"]
            f1 = six_gate["falsification_1x"]
            mean_bps = float(f1.get("mean_bps", 0.0))
            dsr = float(f1.get("dsr", 0.0))
            pbo_val = f1.get("pbo")
            pbo_penalty = float(pbo_val) if isinstance(pbo_val, (int, float)) else 0.5
            score = round(
                bt_res.total_return_pct
                + 0.05 * mean_bps
                + (0.25 * dsr if bt_res.stops_attached > 0 else -1.0)
                - 0.25 * pbo_penalty,
                6,
            )
            trial.set_user_attr("bars_processed", bt_res.bars_processed)
            trial.set_user_attr("fills_total", bt_res.fills_total)
            trial.set_user_attr("stops_attached", bt_res.stops_attached)
            trial.set_user_attr("trailing_ratchets", bt_res.trailing_ratchets)
            trial.set_user_attr("auto_reverses", bt_res.auto_reverses)
            trial.set_user_attr("auto_reentries", bt_res.auto_reentries)
            trial.set_user_attr("total_return_pct", bt_res.total_return_pct)
            trial.set_user_attr("verdict", six_gate["verdict"])
            trial.set_user_attr("empirical_pbo", pbo_val)
            trial.set_user_attr("compounding_run_id", compounding_run_id)
            trial.set_user_attr("data_digest", dataset_digest)
            profile_results[profile_name] = {
                "total_return_pct": bt_res.total_return_pct,
                "fills_total": bt_res.fills_total,
                "stops_attached": bt_res.stops_attached,
                "trailing_ratchets": bt_res.trailing_ratchets,
                "auto_reverses": bt_res.auto_reverses,
                "auto_reentries": bt_res.auto_reentries,
                "n_trades": len(bt_res.trade_returns),
                "min_cpcv_samples": MIN_CPCV_SAMPLES,
                "falsification": f1,
                "six_gate": _summarize_six_gate_report(six_gate),
                "objective_score": score,
            }
            return score

        study.optimize(_objective, n_trials=len(profile_names))
        # Older trials still count, but only this run's can win: a stored score may rest on another
        # formula or on fewer trials.
        this_run = optuna.create_study(direction="maximize")
        this_run.add_trials(
            t for t in study.trials if t.user_attrs.get("compounding_run_id") == compounding_run_id
        )
        best_trial = this_run.best_trial
        trials_total = len(study.trials)
        best_profile = str(best_trial.params.get("profile") or profile_names[0])
        best_value = best_trial.value
    finally:
        storage.engine.dispose()

    # Independent cross-leg 6-gate falsification (LONG, SHORT, COMBINED) with cumulative K
    effective_trials = max(trials_total, prelim_trials)
    provenance_bundle.manifest.n_trials_cumulative = int(effective_trials)
    best_cfg = {
        **STRATEGY_PROFILES.get(best_profile, STRATEGY_PROFILES[profile_names[0]]),
        "enable_default_sim_modules": enable_sim_modules,
    }
    cross_leg_falsification: dict[str, dict[str, Any]] = {}
    for leg in ("LONG", "SHORT", "COMBINED"):
        if (
            leg == "COMBINED"
            and effective_trials == prelim_trials
            and best_profile in cached_six_gate_combined
        ):
            cross_leg_falsification[leg] = _summarize_six_gate_report(
                cached_six_gate_combined[best_profile]
            )
            continue
        leg_cfg = best_cfg if leg == "COMBINED" else {**best_cfg, "auto_reverse": False}
        l1_side: Literal["BUY", "SELL"] = "SELL" if leg == "SHORT" else "BUY"
        leg_rep = evaluate_six_gate_falsification(
            bars_df=bars_df,
            signals_by_ts=leg_signals[leg],
            n_trials_total=effective_trials,
            cost_bps_1x=sim_cost_1x,
            cost_bps_2x=sim_cost_2x,
            l1_quotes_df=quotes_df,
            l1_trades_df=trades_df,
            l1_side=l1_side,
            backtest_kwargs=leg_cfg,
            trial_returns=trial_returns_by_leg[leg],
            precomputed_bt_1x=cached_bt_1x.get((best_profile, leg)),
            precomputed_bt_2x=(
                cached_bt_2x_combined.get(best_profile) if leg == "COMBINED" else None
            ),
            precomputed_l1_markout=hft_markout_by_side[l1_side],
        )
        cross_leg_falsification[leg] = _summarize_six_gate_report(leg_rep)

    # Strictly out-of-sample upstream skfolio + Clarabel.rs portfolio sleeve weights
    eligible_sleeves = {
        name: arr for name, arr in profile_combined_returns.items() if arr.size >= 6
    }
    skfolio_portfolio: dict[str, Any]
    if len(eligible_sleeves) >= 2:
        min_len = min(arr.size for arr in eligible_sleeves.values())
        sleeve_names = sorted(eligible_sleeves.keys())
        ret_mat = np.column_stack([eligible_sleeves[n][:min_len] for n in sleeve_names])
        split_idx = max(3, min(min_len - 2, int(min_len * 0.60)))
        fitted = compute_skfolio_portfolio_weights(
            ret_mat[:split_idx], asset_names=sleeve_names, method="mean_risk_clarabel"
        )
        w_vec = np.asarray([fitted["weights"][n] for n in sleeve_names], dtype=float)
        oos_slice = ret_mat[split_idx:]
        oos_rets = oos_slice @ w_vec
        skfolio_portfolio = {
            **fitted,
            "oos_strictly_out_of_sample": True,
            "in_sample_observations": int(split_idx),
            "oos_observations": int(oos_slice.shape[0]),
            "oos_mean_bps": round(float(np.mean(oos_rets)) * 1e4, 4),
        }
    else:
        skfolio_portfolio = {"solver": "clarabel", "skipped": "insufficient_sleeve_returns"}

    sim_ab_benchmark = run_prewall_ab_benchmark(
        ab_cohort,
        cost_bps_1x=sim_cost_1x,
        enable_sim_modules=enable_sim_modules,
    )

    from evals.tier0_inspect_eval import tier0_safety_eval, verify_inspect_safety_suite
    from inspect_ai import eval as inspect_eval

    inspect_logs = inspect_eval(
        tier0_safety_eval(),
        model="mockllm/model",
        log_dir=resolved_inspect_dir.as_posix(),
        display="none",
    )
    inspect_accuracy = None
    inspect_log_file = ""
    inspect_checks: dict[str, str] = {}
    if inspect_logs:
        first_log = inspect_logs[0]
        inspect_log_file = str(getattr(first_log, "location", ""))
        if first_log.results and first_log.results.scores:
            metrics = first_log.results.scores[0].metrics
            metric_obj = metrics.get("mean") or metrics.get("accuracy")
            if metric_obj is not None:
                inspect_accuracy = float(metric_obj.value)
        for sample in getattr(first_log, "samples", None) or []:
            sample_id = getattr(sample, "id", None)
            output = getattr(sample, "output", None)
            completion = getattr(output, "completion", None) if output is not None else None
            if sample_id is not None and completion is not None:
                inspect_checks[str(sample_id)] = str(completion)

    if inspect_checks:
        inspect_suite: dict[str, Any] = {
            "ok": all(v == "PASS" for v in inspect_checks.values()),
            "checks": inspect_checks,
            "samples_count": len(inspect_checks),
        }
    else:
        inspect_suite = verify_inspect_safety_suite()

    paper_manifest_path = input_manifest_dir / "paper_farm_live_performance_manifest.json"
    paper_doc: dict[str, Any] = {}
    if paper_manifest_path.is_file():
        paper_doc = json.loads(paper_manifest_path.read_text(encoding="utf-8"))
        summary = paper_doc.get("summary") or {}
        per_lane = paper_doc.get("per_lane") or {}
        combined_equity_usd = (
            summary.get("combined_equity_usd", paper_doc.get("combined_equity_usd"))
            if isinstance(summary, dict)
            else paper_doc.get("combined_equity_usd")
        )
        accounts_count = (
            len(per_lane)
            if isinstance(per_lane, dict) and per_lane
            else len(paper_doc.get("accounts", {}))
        )
        paper_summary: dict[str, Any] = {
            "present": True,
            "paper_only": paper_doc.get("paper_only"),
            "live_execution_enabled": paper_doc.get("live_execution_enabled"),
            "combined_equity_usd": combined_equity_usd,
            "accounts_count": accounts_count,
        }
    else:
        paper_summary = {"present": False, "paper_only": None, "live_execution_enabled": None}
    tv_half_auto_summary = _collect_tv_compounding_summary(input_manifest_dir, paper_doc)
    starred_doc = _read_json_optional(
        input_manifest_dir / "starred_frontier_landscape_manifest.json"
    )
    l15_doc = _read_json_optional(input_manifest_dir / "l15_supply_chain_and_formal_audit.json")

    def _sub_dict(doc: dict[str, Any], key: str) -> dict[str, Any]:
        val = doc.get(key)
        return val if isinstance(val, dict) else {}

    l15_am = _sub_dict(l15_doc, "alertmanager")
    alertmanager_9093_healthy = (
        bool(l15_doc.get("alertmanager_9093_healthy", l15_am.get("healthy_9093", False)))
        if is_offline
        else _http_reachable("http://127.0.0.1:19093/-/healthy")
    )
    starred_frontier_summary = _summarize_starred_frontier(starred_doc)
    starred_all_ok = starred_frontier_summary["all_engines_ok"]
    l15_ch = _sub_dict(l15_doc, "crosshair")
    l15_z3 = _sub_dict(l15_doc, "z3_formal_proofs")
    l15_audit_summary: dict[str, Any] = {
        "present": bool(l15_doc),
        "schema_version": l15_doc.get("schema_version"),
        "generated_at_utc": l15_doc.get("generated_at_utc"),
        "overall_ok": bool(l15_doc.get("overall_ok", False)),
        "z3_all_unsat": bool(l15_z3.get("all_unsat", False)),
        "crosshair_ok": bool(l15_ch.get("ok", False)) and (l15_ch.get("symbolic_verified") is True),
        "alertmanager_9093_healthy": alertmanager_9093_healthy,
    }

    from tier0_sota.live.compounding_feedback import build_compounding_feedback_policy

    feedback_policy = build_compounding_feedback_policy(
        input_manifest_dir, write_manifest=publish_policy
    )
    tca_parity_doc = _read_json_optional(
        input_manifest_dir / "tca_parity_reconciliation_manifest.json"
    )
    tca_parity_summary: dict[str, Any] = {
        "present": bool(tca_parity_doc),
        "observational_postwall_only": True,
        "parity_within_2x_envelope": tca_parity_doc.get("parity_within_2x_envelope"),
        "realized_notional_weighted_is_bps": tca_parity_doc.get(
            "realized_notional_weighted_is_bps"
        ),
        "realized_mean_execution_bps": tca_parity_doc.get("realized_mean_execution_bps"),
        "realized_mean_delay_bps": tca_parity_doc.get("realized_mean_delay_bps"),
        "realized_mean_markout_60s_bps": tca_parity_doc.get("realized_mean_markout_60s_bps"),
        "calibration_manifest_synced": bool(tca_parity_doc.get("calibration_manifest_synced")),
    }
    paper_cf: dict[str, Any] = {
        **dict(feedback_policy.get("paper_counterfactual") or {}),
        "observational_postwall_only": True,
    }
    live_cf: dict[str, Any] = {
        **dict(feedback_policy.get("live_counterfactual") or {}),
        "observational_postwall_only": True,
    }
    for cohort in (paper_cf, live_cf):
        for group in ("baseline", "filtered"):
            if cohort.get(f"{group}_roundtrips") == 0:
                for field in ("pf", "expectancy_usd", "pnl_usd"):
                    cohort[f"{group}_{field}"] = None
        if cohort.get("baseline_roundtrips") == 0:
            cohort["avoided_bleed_usd"] = None
    quarantined_symbols = list(feedback_policy.get("quarantined_symbols") or ())
    stepped_down_symbols = list(feedback_policy.get("stepped_down_symbols") or ())
    promoted_winners = list(
        feedback_policy.get("promoted_symbols") or feedback_policy.get("promoted_winners") or ()
    )

    sim_delta_oos = sim_ab_benchmark["delta_oos_bps"]
    sota_oos_bps = sim_ab_benchmark["sota_closed_loop_v2"]["oos_mean_bps"]
    compounding_verdict, counterfactual_status = _compounding_verdict(
        sim_delta_oos, sota_oos_bps, paper_cf, live_cf
    )

    compounding_improvement_scoreboard: dict[str, Any] = {
        "schema_version": "tier0.compounding-improvement-scoreboard.v1",
        "prewall_sim_isolated": True,
        "observational_postwall_only": True,
        "sim_ab_benchmark": sim_ab_benchmark,
        "paper_counterfactual": paper_cf,
        "live_counterfactual": live_cf,
        "tca_parity_summary": tca_parity_summary,
        "quarantined_symbols": quarantined_symbols,
        "stepped_down_symbols": stepped_down_symbols,
        "promoted_winners": promoted_winners,
        "counterfactual_status": counterfactual_status,
        "compounding_verdict": compounding_verdict,
    }

    paper_perf_summary = _sub_dict(paper_doc, "summary")
    live_perf_summary = _sub_dict(paper_doc, "live_1share_performance")
    performance_metrics = {
        "roundtrips": paper_perf_summary.get("roundtrips"),
        "realized_pnl_usd": paper_perf_summary.get("realized_pnl_usd"),
        "profit_factor": paper_perf_summary.get("profit_factor"),
        "expectancy_usd": paper_perf_summary.get("expectancy_usd"),
        "win_rate": paper_perf_summary.get("win_rate"),
        "avg_win_usd": paper_perf_summary.get("avg_win_usd"),
        "avg_loss_usd": paper_perf_summary.get("avg_loss_usd"),
    }
    live_performance_metrics = {
        "roundtrips": live_perf_summary.get("roundtrips"),
        "realized_pnl_usd": live_perf_summary.get("realized_pnl_usd"),
        "profit_factor": live_perf_summary.get("profit_factor"),
        "expectancy_usd": live_perf_summary.get("expectancy_usd"),
        "win_rate": live_perf_summary.get("win_rate"),
        "avg_win_usd": live_perf_summary.get("avg_win_usd"),
        "avg_loss_usd": live_perf_summary.get("avg_loss_usd"),
    }

    performance_health = assess_performance_health(
        {
            "optuna": {
                "best_profile": best_profile,
                "best_value": best_value,
                "cross_leg": cross_leg_falsification,
            },
            "sim_ab_benchmark": sim_ab_benchmark,
            "performance_metrics": performance_metrics,
            "live_performance_metrics": live_performance_metrics,
            "quarantined_symbols": quarantined_symbols,
            "paper_farm": {
                **paper_summary,
                "summary": paper_perf_summary,
                "live_1share_performance": live_perf_summary,
                "tv_half_auto": tv_half_auto_summary,
            },
            "inspect": {
                "accuracy": inspect_accuracy,
                "samples_count": inspect_suite.get("samples_count"),
            },
        }
    )

    resolved_mlflow_uri = (
        mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI", "").strip() or "http://127.0.0.1:15000"
    )
    best_bt_comb = cached_bt_1x.get((best_profile, "COMBINED"))
    best_trade_rets = (
        list(getattr(best_bt_comb, "trade_returns", ()) or ()) if best_bt_comb is not None else []
    )
    trades_df = pl.DataFrame(
        {
            "trade_idx": list(range(len(best_trade_rets))),
            "profile": [best_profile] * len(best_trade_rets),
            "trade_return": [float(r) for r in best_trade_rets],
        }
    )
    eq_vals: list[float] = []
    eq = 1.0
    for r in best_trade_rets:
        eq *= 1.0 + float(r)
        eq_vals.append(round(eq, 8))
    equity_curve_df = pl.DataFrame(
        {
            "step": list(range(len(eq_vals))),
            "equity_multiplier": eq_vals,
        }
    )

    mlflow_status: dict[str, Any] = {"uri": resolved_mlflow_uri, "logged": False}
    if not is_offline and _http_reachable(f"{resolved_mlflow_uri.rstrip('/')}/health"):
        import mlflow

        mlflow.set_tracking_uri(resolved_mlflow_uri)
        mlflow.set_experiment("tier0-sota-compounding-reflection")
        with mlflow.start_run(run_name="dual-flywheel-reflection") as run:
            mlflow.log_params(
                {
                    "best_profile": str(best_profile),
                    "data_source": str(data_meta["data_source"]),
                    "pooled_schedules": ",".join(sorted(POOLED_TRAILING_SCHEDULES.keys())),
                    "inspect_samples": int(inspect_suite["samples_count"]),
                    "skfolio_solver": str(skfolio_portfolio.get("solver", "clarabel")),
                    "tv_active_session": tv_half_auto_summary["active_session"] or "UNKNOWN",
                    "tv_pack_reason": tv_half_auto_summary["reason"] or "",
                }
            )
            metrics_to_log: dict[str, float] = {
                **({"optuna_best_value": float(best_value)} if best_value is not None else {}),
                **({"inspect_accuracy": inspect_accuracy} if inspect_accuracy is not None else {}),
                "hft_events_replayed": float(hft_markout.get("events_replayed", 0)),
                "n_trials_cumulative": float(effective_trials),
            }
            for leg in ("LONG", "SHORT", "COMBINED"):
                f1_leg = cross_leg_falsification[leg]["falsification_1x"]
                for metric in ("dsr", "hac_t", "spa_p"):
                    if f1_leg.get(metric) is not None:
                        metrics_to_log[f"leg_{leg.lower()}_{metric}"] = float(f1_leg[metric])
                if isinstance(f1_leg.get("pbo"), (int, float)):
                    metrics_to_log[f"leg_{leg.lower()}_empirical_pbo"] = float(f1_leg["pbo"])
            for s_name, w_val in (skfolio_portfolio.get("weights") or {}).items():
                metrics_to_log[f"sleeve_weight_{s_name}"] = float(w_val)
            if isinstance(skfolio_portfolio.get("oos_mean_bps"), (int, float)):
                metrics_to_log["skfolio_oos_mean_bps"] = float(skfolio_portfolio["oos_mean_bps"])
            for key in (
                "tickets_count",
                "ready_tickets_count",
                "standby_presets_count",
                "staged_presets_total",
                "duckdb_audit_rows",
                "unusual_vol_count",
                "darkpool_hits_count",
                "darkpool_trf_covered_count",
                "scanner_ranked_count",
            ):
                if (count := tv_half_auto_summary[key]) is not None:
                    metric = key if key == "scanner_ranked_count" else f"tv_half_auto_{key}"
                    metrics_to_log[metric] = float(count)
            metrics_to_log["alertmanager_9093_healthy"] = 1.0 if alertmanager_9093_healthy else 0.0
            metrics_to_log["l15_formal_audit_ok"] = (
                1.0 if l15_audit_summary.get("overall_ok") else 0.0
            )
            metrics_to_log["starred_frontier_engines_ok"] = 1.0 if starred_all_ok else 0.0
            for name, value in (
                ("sim_ab_delta_oos_bps", sim_delta_oos),
                ("sim_ab_sota_oos_bps", sota_oos_bps),
                ("sim_ab_baseline_oos_bps", sim_ab_benchmark["baseline"]["oos_mean_bps"]),
            ):
                if value is not None:
                    metrics_to_log[name] = float(value)
            mlflow.log_metrics(metrics_to_log)
            provenance_bundle.manifest.mlflow_run_id = str(run.info.run_id)
            prov_mlflow = log_mlflow_run_provenance(
                provenance_bundle,
                dataset_frame=bars_df,
                dataset_name=f"reflection_{resolved_mode}_{sym}",
                dataset_context=f"reflection_{resolved_mode}",
                dossier={
                    "study_id": optuna_study_name,
                    "compounding_run_id": compounding_run_id,
                    "best_profile": best_profile,
                    "best_value": best_value,
                    "cross_leg_falsification": cross_leg_falsification,
                },
                cost_table=cost_table,
                trades_df=trades_df,
                equity_curve_df=equity_curve_df,
            )
            mlflow_status = {
                "uri": resolved_mlflow_uri,
                "logged": True,
                "experiment": "tier0-sota-compounding-reflection",
                "run_id": run.info.run_id,
                "dataset_input_logged": prov_mlflow["dataset_input_logged"],
                "artifacts_logged": prov_mlflow["artifacts_logged"],
            }

    risk_digest = hashlib.sha256(
        (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    ).hexdigest()

    resolved_xerj_url = (
        xerj_url or os.environ.get("TIER0_XERJ_URL", "").strip() or "http://127.0.0.1:19200"
    )
    lesson_payload = {
        "compounding_run_id": compounding_run_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "data_source": data_meta["data_source"],
        "dataset_digest": dataset_digest,
        "best_profile": best_profile,
        "best_value": best_value,
        "n_trials_cumulative": effective_trials,
        "cross_leg_pbo": {
            leg: cross_leg_falsification[leg]["falsification_1x"].get("pbo")
            for leg in ("LONG", "SHORT", "COMBINED")
        },
        "inspect_accuracy": inspect_accuracy,
        "risk_sha256_match": risk_digest == EXPECTED_RISK_SHA256,
        "tv_half_auto": {
            "reason": tv_half_auto_summary["reason"],
            "active_session": tv_half_auto_summary.get("active_session"),
            "tickets_count": tv_half_auto_summary.get("tickets_count"),
            "ready_tickets_count": tv_half_auto_summary.get("ready_tickets_count"),
            "standby_presets_count": tv_half_auto_summary.get("standby_presets_count"),
            "staged_presets_total": tv_half_auto_summary.get("staged_presets_total"),
            "duckdb_audit_rows": tv_half_auto_summary.get("duckdb_audit_rows"),
            "unusual_vol_count": tv_half_auto_summary.get("unusual_vol_count"),
            "darkpool_hits_count": tv_half_auto_summary.get("darkpool_hits_count"),
            "darkpool_trf_covered_count": tv_half_auto_summary.get("darkpool_trf_covered_count"),
            "semi_auto_confirmed": False,
        },
    }
    xerj_status: dict[str, Any] = {"url": resolved_xerj_url, "pushed": False}
    if not is_offline and _http_reachable(resolved_xerj_url):
        xerj_status = {
            "url": resolved_xerj_url,
            **_push_xerj_lesson(resolved_xerj_url, lesson_payload),
        }
        if xerj_status.get("id"):
            provenance_bundle.manifest.xerj_doc_id = str(xerj_status["id"])

    ledger_accounting: dict[str, Any] = {
        "ledger_path": str(resolved_ledger_path),
        "prior_cumulative_k": prior_ledger_k,
        "trials_added_this_run": len(profile_names),
        "cumulative_trials_total": effective_trials,
        "ledger_appended": effective_write_ledger,
        "initial_cumulative_k": initial_ledger_k,
    }
    if not is_offline:
        counts = {"bars": 0, "quotes": 0, "trades": 0}
        for source, count in undated.items():
            kind = source.parent.parent.name
            counts[kind if kind in ("quotes", "trades") else "bars"] += count
        data_meta["undated_rows"] = counts
    prov_dict = provenance_bundle.manifest.model_dump(mode="json")
    manifest: dict[str, Any] = {
        "schema_version": "tier0.compounding-self-reflection-manifest.v2",
        "compounding_run_id": compounding_run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "mode": resolved_mode,
        "offline": is_offline,
        "data_source": data_meta["data_source"],
        "dataset_provenance": data_meta,
        "provenance": prov_dict,
        "trial_ledger": ledger_accounting,
        "safety": {
            "risk_kernel_sha256": risk_digest,
            "risk_sha256_match": risk_digest == EXPECTED_RISK_SHA256,
            "paper_only": True,
            "live_execution_enabled": False,
        },
        "hftbacktest_l1": hft_markout,
        "optuna": {
            "study_name": optuna_study_name,
            "storage_url": storage_url,
            "storage_path": resolved_optuna_storage_path,
            "trials_total": trials_total,
            "best_profile": best_profile,
            "best_value": best_value,
            "user_attrs": {
                "git_commit": provenance_bundle.manifest.git_commit,
                "data_digest": dataset_digest,
                "mode": resolved_mode,
                "split_window": split_window_label,
                "compounding_run_id": compounding_run_id,
            },
            "profiles": profile_results,
        },
        "cross_leg_falsification": cross_leg_falsification,
        "sim_ab_benchmark": sim_ab_benchmark,
        "compounding_improvement_scoreboard": compounding_improvement_scoreboard,
        "skfolio_portfolio": skfolio_portfolio,
        "inspect": {
            "suite_ok": bool(inspect_suite.get("ok", False)),
            "samples_count": int(inspect_suite.get("samples_count", 0)),
            "checks": inspect_suite.get("checks", {}),
            "accuracy": inspect_accuracy,
            "log_dir": str(resolved_inspect_dir),
            "log_file": inspect_log_file,
        },
        "performance_health": performance_health,
        "mlflow": mlflow_status,
        "paper_farm": paper_summary,
        "tv_half_auto": tv_half_auto_summary,
        "alertmanager_9093_healthy": alertmanager_9093_healthy,
        "starred_frontier_landscape": starred_frontier_summary,
        "l15_formal_supply_chain_audit": l15_audit_summary,
        "xerj": xerj_status,
    }

    manifest_path = target_manifest_dir / "compounding_self_reflection_manifest.json"
    _write_json_atomic(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `just reflect` and automated post-session reflection."""
    parser = argparse.ArgumentParser(
        description="Run Dual-Flywheel Tier-0 compounding self-reflection and strategy evaluation."
    )
    parser.add_argument(
        "--mode",
        choices=("lake", "offline"),
        default=None,
        help="Dataset mode: real prewall-lake Parquet (`lake`) or deterministic CI (`offline`).",
    )
    parser.add_argument(
        "--offline", action="store_true", help="Alias for --mode offline (skips network portals)."
    )
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=None,
        help="Read inputs and publish the summary and feedback policy in this directory",
    )
    parser.add_argument("--optuna-db", type=Path, default=None, help="Optuna SQLite storage path")
    parser.add_argument(
        "--inspect-log-dir", type=Path, default=None, help="Inspect AI log directory"
    )
    args = parser.parse_args(argv)

    result = run_compounding_reflection(
        offline=args.offline,
        mode=args.mode,
        manifest_dir=args.manifest_dir,
        optuna_db=args.optuna_db,
        inspect_log_dir=args.inspect_log_dir,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
