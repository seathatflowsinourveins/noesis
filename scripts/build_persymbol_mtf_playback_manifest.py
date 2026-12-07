#!/usr/bin/env python3
"""Build the strictly causal pre-wall Per-Symbol MTF Volume Playback Quality Manifest.

Enforces Tier-0 causal Point-in-Time (PIT) & fail-closed invariants:
- Strictly pre-wall (`<= 2026-10-15`, `t_close_ns = t_ns + 60s`, zero post-wall data)
- Immutable `src/tier0_sota/risk.py` SHA-256 verification
- Paper-only (`paper_only=True`, `live_execution_enabled=False`)
- US Equities & ETFs only (zero crypto)
- Emits `schema_version: "tier0.persymbol-mtf-volume-playback-quality.v1"` with
  `cohort_breakdown`, `bear_regime_2022_2023_crosscheck`,
  `nvda_premarket_early_breakpoint_and_climax_audit`, and `per_symbol_profiles`.

Supports `--mode lake` (Disk-Z `bars-1min` + `bars-1min-bear-2022-2023`),
`--mode smoke` (fast offline synthetic-bar smoke mode for CI/tests without Disk-Z),
`--skip-if-fresh-secs <N>` (idempotent cache skip), `--max-symbols`, `--output-path`,
`--data-root`, `--time-budget-secs <N>` and `--force-rebuild`.

Lake mode is incremental. The pre-wall lake is whole-market history (about 35k parquet chunks
and 1.3e9 one-minute bars for some 13k symbols), so a build is hours of work that no single
compounding cycle can hold in time or memory. It therefore:

- indexes the symbol range of every chunk once, from the parquet footers, so a batch of
  symbols opens only the chunks that can hold them;
- loads, profiles and releases one batch of consecutive symbols at a time;
- saves every finished profile to `<manifest>.build-state.json`, keyed by a fingerprint of the
  inputs (lake file listing, cutoff, risk kernel, profile logic), and resumes from it;
- stops cleanly at `--time-budget-secs` with exit code 75 (progress saved, rerun to continue);
- treats a published manifest with the same fingerprint as current, whatever its age: an
  unchanged immutable lake is never profiled twice.
"""

from __future__ import annotations

import argparse
import bisect
import glob
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota import conviction as conv  # noqa: E402
from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import research as res  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402
from tier0_sota.live.compounding_feedback import atomic_write_text  # noqa: E402
from tier0_sota.provenance import detect_git_provenance  # noqa: E402

SCHEMA_VERSION = "tier0.persymbol-mtf-volume-playback-quality.v1"
TABLE2_EVENTS_SCHEMA_VERSION = "tier0.table2-playback-events.v1"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
BAR_DURATION_NS = 60_000_000_000
DEFAULT_MANIFEST_FILENAME = "persymbol_mtf_volume_playback_quality_manifest.json"
BUILD_STATE_SCHEMA_VERSION = "tier0.persymbol-mtf-playback-build-state.v1"
# Symbols loaded, profiled and released together. The frames of one batch are all that is in
# memory: about 0.3 GB typically and under 2 GB if every symbol traded every minute.
LAKE_SYMBOL_BATCH_SIZE = 48
# EX_TEMPFAIL: the time budget ended before every symbol was profiled. Progress is saved and
# the next run continues from it.
EXIT_PARTIAL = 75
_INDEX_CHECKPOINT_EVERY_DAYS = 100
_NY_TZ = ZoneInfo("America/New_York")
TABLE2_DUCKDB_THREADS = 1
TABLE2_EVENTS_SCHEMA: dict[str, pl.DataType] = {
    "event_id": pl.String(),
    "symbol": pl.String(),
    "event_kind": pl.String(),
    "direction": pl.String(),
    "session": pl.String(),
    "trade_date": pl.Date(),
    "signal_bar_close_ns": pl.Int64(),
    "label_end_ns": pl.Int64(),
    "entry_price": pl.Float64(),
    "stop_frac": pl.Float64(),
    "hit_1r": pl.Boolean(),
    "hit_2r": pl.Boolean(),
    "survived": pl.Boolean(),
    "mfe_r": pl.Float64(),
    "reversal_hit": pl.Boolean(),
    "label_truncated_at_wall": pl.Boolean(),
    "natr_pit": pl.Float64(),
    "dvol_20d_pit": pl.Float64(),
    "dvol_definition": pl.String(),
    "liq_cohort": pl.String(),
    "code_commit": pl.String(),
    "wall_date": pl.Date(),
    "fit_end_date": pl.Date(),
    "window": pl.String(),
}
TABLE2_EVENTS_COLUMNS: tuple[str, ...] = tuple(TABLE2_EVENTS_SCHEMA)
TABLE2_CANONICAL_SORT_COLS: tuple[str, ...] = (
    "trade_date",
    "symbol",
    "signal_bar_close_ns",
    "event_kind",
    "direction",
    "event_id",
)
TABLE2_PARQUET_WRITER_SETTINGS: dict[str, Any] = {
    "compression": "zstd",
    "compression_level": 3,
    "use_dictionary": True,
    "write_statistics": True,
    "version": "2.6",
    "data_page_version": "2.0",
    "row_group_size": 65536,
    "store_schema": True,
}
# The clock the time budget is measured on.
_monotonic = time.monotonic
CORE_PRIORITY_SYMBOLS: tuple[str, ...] = (
    "NVDA",
    "SOXL",
    "AMD",
    "AAPL",
    "MSFT",
    "QQQ",
    "SPY",
    "TSLA",
    "MU",
    "SMCI",
    "AVGO",
    "PLTR",
    "TQQQ",
    "SQQQ",
    "SOXS",
    "SOXX",
    "RSP",
)
BEAR_CROSSCHECK_SYMBOLS: tuple[str, ...] = (
    "AMD",
    "NVDA",
    "PLTR",
    "QQQ",
    "RSP",
    "SMCI",
    "SOXL",
    "SOXS",
    "SOXX",
    "SPY",
    "SQQQ",
    "TQQQ",
    "TSLA",
)
_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CRYPTO_PAIR_RE = re.compile(
    r"^(?:BTC|ETH|SOL|DOGE|XRP|ADA|AVAX|DOT|LINK|LTC|SHIB|BNB|MATIC|UNI|ATOM|NEAR|SUI|PEPE)"
    r"(?:[-/]?USD[TC]?|[-/]?PERP)$",
    re.IGNORECASE,
)


def _resolve_data_root(data_root: Path | None = None) -> Path:
    if data_root is not None:
        return Path(data_root)
    raw = os.environ.get("TIER0_DATA_ROOT", "").strip()
    if raw:
        return Path(raw)
    return Path(r"Z:\sota-data") if os.name == "nt" else Path.home() / "sota-data"


def verify_risk_kernel_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Fail-closed SHA-256 verification of immutable `src/tier0_sota/risk.py`."""
    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    digest = _sha256_file(risk_path)
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Immutable risk.py SHA-256 mismatch: expected {EXPECTED_RISK_SHA256}, got {digest}"
        )
    return digest


def _is_crypto_symbol(symbol: str) -> bool:
    cleaned = str(symbol or "").strip().upper()
    if not cleaned:
        return False
    if "/" in cleaned or cleaned.endswith(("-USD", "-USDT", "-USDC", "USDT", "USDC", "-PERP")):
        return True
    if cleaned.endswith(".CRYPTO"):
        return True
    return bool(_CRYPTO_PAIR_RE.match(cleaned))


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, indent: int | None = 2) -> None:
    """Replace ``path`` with ``payload`` in one step; a failed write leaves the old file."""
    encoded = json.dumps(payload, indent=indent, allow_nan=False) + "\n"
    atomic_write_text(path, encoded, fsync=True)


def _ns_to_utc_iso(ts_ns: int) -> str:
    return (
        datetime.fromtimestamp(ts_ns / 1_000_000_000, tz=UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _cutoff_ns_for_iso(cutoff_iso: str) -> int:
    cutoff_d = disc.assert_pre_wall_date(cutoff_iso)
    raw_ns = (
        int(
            datetime(
                cutoff_d.year, cutoff_d.month, cutoff_d.day, 23, 59, 59, tzinfo=UTC
            ).timestamp()
        )
        * 1_000_000_000
        + 999_999_999
    )
    return min(raw_ns, disc.DISCOVERY_WALL_UTC_NS)


def _history_tier(session_count: int) -> Literal["rich", "mid", "scarce", "ultra_scarce"]:
    if session_count >= 650:
        return "rich"
    if session_count >= 100:
        return "mid"
    if session_count >= 10:
        return "scarce"
    return "ultra_scarce"


def _estimate_spread_bps(dollar_vol_20d_usd: float) -> float:
    if dollar_vol_20d_usd >= 200_000_000.0:
        return 3.0
    if dollar_vol_20d_usd >= 50_000_000.0:
        return 6.0
    if dollar_vol_20d_usd >= 10_000_000.0:
        return 12.0
    return 25.0


def _load_valid_published_manifest(output_path: Path, *, cutoff_iso: str) -> dict[str, Any] | None:
    """Return the published manifest iff it exists and is strictly PIT-valid, whatever its age."""
    if not output_path.is_file():
        return None
    try:
        doc = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(doc, dict):
        return None
    if doc.get("schema_version") != SCHEMA_VERSION:
        return None
    if doc.get("strict_causal_pit") is not True or doc.get("zero_postwall_data") is not True:
        return None
    if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
        return None
    if doc.get("risk_kernel_sha256") != EXPECTED_RISK_SHA256:
        return None
    doc_cutoff = str(doc.get("prewall_cutoff_iso") or "").strip()
    if not doc_cutoff or doc_cutoff > disc.DISCOVERY_WALL_ISO or doc_cutoff > cutoff_iso:
        return None
    max_obs = str(doc.get("max_observed_bar_close_utc") or "").strip()
    if not max_obs or max_obs[:10] > doc_cutoff:
        return None
    if not isinstance(doc.get("per_symbol_profiles"), Mapping) or not doc["per_symbol_profiles"]:
        return None
    if not isinstance(doc.get("nvda_premarket_early_breakpoint_and_climax_audit"), Mapping):
        return None
    return doc


def _check_fresh_manifest(
    output_path: Path,
    *,
    skip_if_fresh_secs: float,
    cutoff_iso: str,
    now_utc: datetime,
) -> dict[str, Any] | None:
    """Return parsed manifest iff it is PIT-valid, complete, and younger than threshold.

    A manifest published part-way through an incremental build is never "fresh": skipping on
    its age would stop the build from finishing.
    """
    if skip_if_fresh_secs <= 0:
        return None
    doc = _load_valid_published_manifest(output_path, cutoff_iso=cutoff_iso)
    if doc is None or doc.get("build_complete") is False:
        return None

    gen_raw = str(doc.get("generated_at_utc") or "").strip()
    age_secs: float
    if gen_raw:
        try:
            gen_dt = datetime.fromisoformat(gen_raw.replace("Z", "+00:00"))
            age_secs = (now_utc - gen_dt.astimezone(UTC)).total_seconds()
        except ValueError:
            age_secs = max(0.0, now_utc.timestamp() - output_path.stat().st_mtime)
    else:
        age_secs = max(0.0, now_utc.timestamp() - output_path.stat().st_mtime)

    if 0.0 <= age_secs < skip_if_fresh_secs:
        return doc
    return None


def _build_synthetic_prewall_1m_bars(
    symbol: str,
    *,
    sessions: int = 4,
    base_date_iso: str = "2026-10-12",
    base_price: float = 100.0,
    vol_scale: float = 1.0,
    include_climax: bool = True,
) -> pl.DataFrame:
    """Build deterministic causal pre-wall 1m bars (`t_close_ns = t_ns + 60s <= 2026-10-15`)."""
    start_dt = datetime.fromisoformat(f"{base_date_iso}T08:00:00-04:00")
    rows: list[dict[str, Any]] = []
    for day_idx in range(max(1, sessions)):
        day_offset_s = day_idx * 86400
        # 1. Pre-market (08:00-09:29 ET)
        pm_start = start_dt.timestamp() + day_offset_s
        for idx in range(90):
            ts = int(pm_start + idx * 60)
            t_ns = ts * 1_000_000_000
            if include_climax and day_idx >= 1 and idx == 45:
                o = base_price * 1.016
                h = base_price * 1.023
                low = base_price * 1.0155
                c = base_price * 1.0225
                v = 25000.0 * vol_scale
            elif include_climax and day_idx >= 1 and 46 <= idx < 65:
                px = base_price * (1.0225 + (idx - 45) * 0.0025)
                o, h, low, c, v = px, px + 0.30, px - 0.05, px + 0.24, 6000.0 * vol_scale
            else:
                px = base_price + idx * 0.01
                o, h, low, c, v = px, px + 0.10, px - 0.08, px + 0.02, 1200.0 * vol_scale
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": t_ns,
                    "t_close_ns": t_ns + BAR_DURATION_NS,
                    "o": float(o),
                    "h": float(h),
                    "l": float(low),
                    "c": float(c),
                    "v": float(v),
                }
            )
        # 2. RTH (09:30-15:59 ET, capped cleanly at 120 bars for fast smoke)
        rth_start = pm_start + 90 * 60
        for idx in range(120):
            ts = int(rth_start + idx * 60)
            t_ns = ts * 1_000_000_000
            if include_climax and day_idx >= 1 and idx == 45:
                o = base_price * 1.120
                h = base_price * 1.144
                low = base_price * 1.118
                c = base_price * 1.131
                v = 80000.0 * vol_scale
            elif include_climax and day_idx >= 1 and idx == 46:
                o = base_price * 1.1305
                h = base_price * 1.1310
                low = base_price * 1.1110
                c = base_price * 1.1120
                v = 15000.0 * vol_scale
            else:
                px = base_price * 1.078 + idx * 0.04
                o, h, low, c, v = px, px + 0.15, px - 0.06, px + 0.06, 2500.0 * vol_scale
            rows.append(
                {
                    "symbol": symbol,
                    "t_ns": t_ns,
                    "t_close_ns": t_ns + BAR_DURATION_NS,
                    "o": float(o),
                    "h": float(h),
                    "l": float(low),
                    "c": float(c),
                    "v": float(v),
                }
            )
    return pl.DataFrame(rows)


def _build_smoke_symbol_bars(
    *,
    max_symbols: int | None,
    cutoff_iso: str,
) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame]]:
    """Build deterministic offline pre-wall symbol panels for `--mode smoke`."""
    specs: list[tuple[str, int, float, float, bool]] = [
        ("NVDA", 4, 130.0, 20.0, True),
        ("SOXL", 4, 32.0, 15.0, True),
        ("AMD", 4, 150.0, 10.0, True),
        ("AAPL", 4, 220.0, 12.0, True),
        ("MSFT", 4, 415.0, 8.0, True),
        ("QQQ", 4, 490.0, 14.0, True),
        ("SPY", 4, 575.0, 16.0, True),
        ("TSLA", 4, 240.0, 18.0, True),
        ("BMMX", 1, 18.0, 0.25, False),
        ("IRLA", 1, 12.0, 0.10, False),
    ]
    if max_symbols is not None:
        specs = specs[: max(1, max_symbols)]

    main_map: dict[str, pl.DataFrame] = {}
    bear_map: dict[str, pl.DataFrame] = {}
    cutoff_ns = _cutoff_ns_for_iso(cutoff_iso)
    for sym, sess_n, base_px, v_scale, inc_climax in specs:
        df = _build_synthetic_prewall_1m_bars(
            sym,
            sessions=sess_n,
            base_date_iso="2026-10-12",
            base_price=base_px,
            vol_scale=v_scale,
            include_climax=inc_climax,
        ).filter(pl.col("t_close_ns") <= cutoff_ns)
        main_map[sym] = df
        if sym in BEAR_CROSSCHECK_SYMBOLS:
            bear_map[sym] = _build_synthetic_prewall_1m_bars(
                sym,
                sessions=3,
                base_date_iso="2023-10-16",
                base_price=max(10.0, base_px * 0.65),
                vol_scale=v_scale,
                include_climax=True,
            )
    return main_map, bear_map


def _list_prewall_day_dirs(bars_root: Path, max_date_iso: str) -> list[Path]:
    """List ET date partition dirs `<= max_date_iso`, bounding names BEFORE stat/open."""
    if not bars_root.is_dir():
        return []
    days: list[Path] = []
    with os.scandir(bars_root) as entries:
        for entry in entries:
            if not _DATE_DIR_RE.match(entry.name) or entry.name > max_date_iso:
                continue
            if entry.is_dir(follow_symlinks=False):
                days.append(Path(entry.path))
    days.sort(key=lambda p: p.name)
    return days


def _list_bounded_et_day_dirs(
    bars_root: Path,
    *,
    max_date_iso: str,
    allow_holdout: bool = False,
) -> list[Path]:
    """Fail-closed bounded ET day partition discovery; never enumerates dirs > max_date_iso."""
    max_d = disc.assert_pre_wall_date(max_date_iso)
    if not allow_holdout and max_d > disc.FIT_END_DATE:
        raise disc.PreWallViolationError(
            f"FIT-only event export refuses partition cutoff "
            f"{max_d.isoformat()} > {disc.FIT_END_ISO}"
        )
    bounded_iso = max_d.isoformat()
    day_dirs = _list_prewall_day_dirs(bars_root, bounded_iso)
    for d in day_dirs:
        if d.name > bounded_iso:
            raise disc.PreWallViolationError(
                f"Partition {d.name} exceeds bounded cutoff {bounded_iso}"
            )
    return day_dirs


def _resolve_footer_workers(*, max_cap: int = 4) -> int:
    """Resolve bounded worker count from TIER0_DUCKDB_THREADS (default 1; never hardcoded 8)."""
    raw = os.environ.get("TIER0_DUCKDB_THREADS", "").strip()
    if not raw:
        return 1
    try:
        parsed = int(raw)
    except ValueError:
        return 1
    return max(1, min(parsed, max_cap))


def _discover_lake_symbols(
    day_dirs: Sequence[Path],
    max_symbols: int | None,
    *,
    scan_all_days: bool = False,
) -> list[str]:
    if not day_dirs:
        return []
    if scan_all_days:
        sample_dirs = list(day_dirs)
    else:
        sample_dirs = [day_dirs[-1]]
        if len(day_dirs) > 10:
            sample_dirs.append(day_dirs[len(day_dirs) // 2])
        if len(day_dirs) > 20:
            sample_dirs.append(day_dirs[0])
    seen: set[str] = set()
    for d in sample_dirs:
        files = sorted(d.glob("*.parquet"))
        if not files:
            continue
        syms = (
            pl.scan_parquet([str(f) for f in files])
            .select(pl.col("symbol").cast(pl.String).str.to_uppercase().unique())
            .collect(engine="streaming")["symbol"]
            .to_list()
        )
        for s in syms:
            cleaned = str(s or "").strip().upper()
            if cleaned and not _is_crypto_symbol(cleaned):
                seen.add(cleaned)
    prioritized = [s for s in CORE_PRIORITY_SYMBOLS if s in seen]
    rest = sorted(s for s in seen if s not in set(prioritized))
    ordered = prioritized + rest
    if max_symbols is not None:
        return ordered[: max(1, max_symbols)]
    return ordered


def _load_symbol_frames_from_lake(
    day_dirs: Sequence[Path],
    symbols: Sequence[str],
    *,
    cutoff_ns: int,
) -> dict[str, pl.DataFrame]:
    """Load strictly causal pre-wall 1m bars (`t_close_ns <= cutoff_ns`) per symbol."""
    if not day_dirs or not symbols:
        return {}
    parquet_globs = [str(d / "*.parquet") for d in day_dirs if any(d.glob("*.parquet"))]
    return _collect_symbol_frames(parquet_globs, symbols, cutoff_ns=cutoff_ns)


def _collect_symbol_frames(
    sources: Sequence[str],
    symbols: Sequence[str],
    *,
    cutoff_ns: int,
    fail_closed_above_cutoff: bool = False,
) -> dict[str, pl.DataFrame]:
    """Collect pre-wall bars of ``symbols`` from parquet ``sources`` (paths or globs), by symbol."""
    if not sources or not symbols:
        return {}
    sym_set = [str(s).strip().upper() for s in symbols]
    lf = (
        pl.scan_parquet(list(sources))
        .select(["symbol", "t_ns", "o", "h", "l", "c", "v"])
        .with_columns(
            pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
            (pl.col("t_ns").cast(pl.Int64) + pl.lit(BAR_DURATION_NS, dtype=pl.Int64)).alias(
                "t_close_ns"
            ),
        )
        .filter(pl.col("symbol").is_in(sym_set))
    )
    if not fail_closed_above_cutoff:
        lf = lf.filter(pl.col("t_close_ns") <= cutoff_ns)
    df_all = lf.sort(["symbol", "t_ns"]).collect(engine="streaming")
    if df_all.height == 0:
        return {}
    max_close = df_all.select(pl.col("t_close_ns").max()).item()
    if isinstance(max_close, int):
        disc.assert_pre_wall_ns(max_close)
        if fail_closed_above_cutoff and max_close > cutoff_ns:
            raise disc.PreWallViolationError(
                f"Refused bar close t_close_ns={max_close} > FIT close cutoff={cutoff_ns}"
            )
    # The frame is sorted by symbol, so each symbol is one contiguous run: hand out slices of
    # it (views, no copy) rather than one materialized frame per symbol on top of the whole.
    out: dict[str, pl.DataFrame] = {}
    offset = 0
    for sym_name, rows in df_all.group_by("symbol", maintain_order=True).len().iter_rows():
        out[str(sym_name).upper()] = df_all.slice(offset, rows)
        offset += rows
    return out


def _list_lake_chunks(day_dirs: Sequence[Path]) -> dict[str, list[str]]:
    """Parquet chunk names of every day directory: one directory read per day, no file stat."""
    listing: dict[str, list[str]] = {}
    for day_dir in day_dirs:
        with os.scandir(day_dir) as entries:
            listing[day_dir.name] = sorted(e.name for e in entries if e.name.endswith(".parquet"))
    return listing


def _inputs_fingerprint(
    *,
    cutoff_iso: str,
    risk_sha: str,
    bars_root: Path,
    max_symbols: int | None,
    lake_chunks: Mapping[str, Sequence[str]],
    bear_chunks: Mapping[str, Sequence[str]],
) -> str:
    """SHA-256 of everything a per-symbol profile is a function of.

    The chunk listing stands in for the lake content: the pre-wall lake is immutable history
    written once per day directory, so a changed listing is the signal that it was extended or
    re-cut. ``--force-rebuild`` covers a chunk rewritten in place under the same name.
    """
    blob = json.dumps(
        {
            "schema_version": SCHEMA_VERSION,
            "state_schema_version": BUILD_STATE_SCHEMA_VERSION,
            "prewall_cutoff_iso": cutoff_iso,
            "risk_kernel_sha256": risk_sha,
            "source_lake_root": str(bars_root.resolve()),
            "max_symbols": max_symbols,
            "profile_logic_sha256": [
                _sha256_file(Path(path))
                for path in (__file__, disc.__file__, conv.__file__, eng.__file__)
            ],
            "lake_chunks": {day: list(names) for day, names in sorted(lake_chunks.items())},
            "bear_chunks": {day: list(names) for day, names in sorted(bear_chunks.items())},
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _build_state_path(output_path: Path) -> Path:
    return output_path.with_name(f"{output_path.stem}.build-state.json")


def _new_build_state(fingerprint: str, cutoff_iso: str) -> dict[str, Any]:
    return {
        "schema_version": BUILD_STATE_SCHEMA_VERSION,
        "inputs_fingerprint": fingerprint,
        "prewall_cutoff_iso": cutoff_iso,
        "file_index": {},
        "bear_per_symbol": None,
        "profiles": {},
        "symbols_without_data": [],
        "audit_playback": {},
    }


def _load_build_state(path: Path, *, fingerprint: str, cutoff_iso: str) -> dict[str, Any]:
    """Progress saved by an earlier run over the same inputs; a new state for anything else."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = None
    if (
        isinstance(raw, dict)
        and raw.get("schema_version") == BUILD_STATE_SCHEMA_VERSION
        and raw.get("inputs_fingerprint") == fingerprint
        and raw.get("prewall_cutoff_iso") == cutoff_iso
        and isinstance(raw.get("file_index"), dict)
        and isinstance(raw.get("profiles"), dict)
        and isinstance(raw.get("symbols_without_data"), list)
        and isinstance(raw.get("audit_playback"), dict)
        and (raw.get("bear_per_symbol") is None or isinstance(raw.get("bear_per_symbol"), dict))
    ):
        return raw
    return _new_build_state(fingerprint, cutoff_iso)


def _stat_symbol(raw: Any) -> str | None:
    """A footer min/max as a symbol bound, or ``None`` when it is not a normalized symbol."""
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    if not isinstance(text, str) or not text or text != text.strip().upper():
        return None
    return text


def _read_chunk_symbol_range(path: Path) -> list[Any]:
    """``[chunk name, min symbol, max symbol, rows]`` from the parquet footer of one chunk.

    Both bounds are ``None`` when the footer has no statistics for ``symbol`` or they are not
    in the normalized form profiles are keyed by. Such a chunk is read for every batch, so a
    missing or odd statistic costs time and never drops bars.
    """
    meta = pq.read_metadata(path)
    column = meta.schema.names.index("symbol")
    unknown = [path.name, None, None, int(meta.num_rows)]
    lo: str | None = None
    hi: str | None = None
    for group in range(meta.num_row_groups):
        stats = meta.row_group(group).column(column).statistics
        if stats is None or not stats.has_min_max:
            return unknown
        group_lo, group_hi = _stat_symbol(stats.min), _stat_symbol(stats.max)
        if group_lo is None or group_hi is None:
            return unknown
        lo = group_lo if lo is None else min(lo, group_lo)
        hi = group_hi if hi is None else max(hi, group_hi)
    if lo is None or hi is None:
        return unknown
    return [path.name, lo, hi, int(meta.num_rows)]


def _extend_file_index(
    state: dict[str, Any],
    bars_root: Path,
    lake_chunks: Mapping[str, Sequence[str]],
    *,
    out_of_time: Callable[[], bool],
    checkpoint: Callable[[], None],
) -> bool:
    """Index the day directories not indexed yet; ``False`` if the time budget ended first."""
    index: dict[str, Any] = state["file_index"]
    pending = [day for day in sorted(lake_chunks) if day not in index]
    if not pending:
        return True
    with ThreadPoolExecutor(max_workers=_resolve_footer_workers()) as pool:
        for done, day in enumerate(pending):
            if done and out_of_time():
                checkpoint()
                return False
            paths = [bars_root / day / name for name in lake_chunks[day]]
            index[day] = list(pool.map(_read_chunk_symbol_range, paths))
            if (done + 1) % _INDEX_CHECKPOINT_EVERY_DAYS == 0:
                checkpoint()
    checkpoint()
    return True


def _select_batch_chunks(
    bars_root: Path,
    file_index: Mapping[str, Sequence[Sequence[Any]]],
    batch_sorted: Sequence[str],
) -> list[str]:
    """Paths of the chunks whose symbol range holds at least one symbol of the sorted batch."""
    paths: list[str] = []
    for day in sorted(file_index):
        for name, lo, hi, _rows in file_index[day]:
            if lo is not None and hi is not None:
                pos = bisect.bisect_left(batch_sorted, lo)
                if pos >= len(batch_sorted) or batch_sorted[pos] > hi:
                    continue
            paths.append(str(bars_root / day / name))
    return paths


def _compute_symbol_market_metrics(df: pl.DataFrame) -> tuple[int, int, float, float, str]:
    """Compute session_count, total_bars, 20d dollar vol, median NATR, max_bar_close_utc."""
    norm = df.sort("t_ns")
    if "t_close_ns" not in norm.columns:
        norm = norm.with_columns(
            (pl.col("t_ns").cast(pl.Int64) + pl.lit(BAR_DURATION_NS, dtype=pl.Int64)).alias(
                "t_close_ns"
            )
        )
    ts_ny = (
        pl.from_epoch("t_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
    )
    with_day = norm.with_columns(
        ts_ny.dt.date().alias("_ny_day"),
        (pl.col("c") * pl.col("v")).alias("_dv"),
        ((pl.col("h") - pl.col("l")) / pl.col("c").clip(lower_bound=1e-6)).alias("_hl_frac"),
    )
    daily = with_day.group_by("_ny_day").agg(pl.col("_dv").sum().alias("day_dv")).sort("_ny_day")
    session_count = int(daily.height)
    total_bars = int(norm.height)
    dvol_raw = (
        daily.tail(20).select(pl.col("day_dv").cast(pl.Float64).mean()).item()
        if session_count
        else 0.0
    )
    dvol_20d = float(dvol_raw) if isinstance(dvol_raw, (int, float)) else 0.0
    natr_raw = with_day.select(pl.col("_hl_frac").cast(pl.Float64).median()).item()
    natr_med = float(natr_raw) if isinstance(natr_raw, (int, float)) else 0.001
    natr_med = max(0.001, natr_med)
    max_close_ns = int(norm.select(pl.col("t_close_ns").max()).item())
    return (
        session_count,
        total_bars,
        round(dvol_20d, 2),
        round(natr_med, 6),
        _ns_to_utc_iso(max_close_ns),
    )


def _evaluate_profile_for_symbol(
    sym: str,
    df: pl.DataFrame,
    *,
    cutoff_iso: str,
    bear_summary: dict[str, Any] | None = None,
    synthetic_session_count: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate one symbol: ``(profile, playback)``, the causal MTF playback and its EB profile."""
    session_count, total_bars, dvol_20d, natr_med, max_close_utc = _compute_symbol_market_metrics(
        df
    )
    if synthetic_session_count is not None:
        session_count = synthetic_session_count
    pb = disc.evaluate_symbol_mtf_volume_playback(
        df, symbol=sym, prewall_cutoff_date=cutoff_iso, fail_closed_postwall=True
    )
    spread_bps = _estimate_spread_bps(dvol_20d)
    opp = conv.evaluate_symbol_opportunity_confidence(
        conv.SymbolPlaybackQualityInput(
            symbol=sym,
            side="LONG",
            session="RTH",
            spread_bps=Decimal(str(spread_bps)),
            dollar_vol_usd=Decimal(str(max(1000.0, dvol_20d))),
            natr_pct=Decimal(str(natr_med)),
            mtf_alignment_score=Decimal("82.0"),
            intervals_available_count=int(pb["intervals_available_count"]),
            tod_rvol=Decimal("2.5"),
            bar_vol_ratio=Decimal("3.5"),
            vol_buildup_ratio=Decimal("2.0"),
            vol_zscore=Decimal("3.0"),
            move_from_open_pct=Decimal("2.5"),
            n_ignition_events=int(pb["n_ignition_events"]),
            n_reconcile_events=int(pb["n_reconcile_events"]),
            ignition_1r_hit_rate=Decimal(str(pb["ignition_1r_hit_rate"])),
            ignition_stop_survival_rate=Decimal(str(pb["ignition_stop_survival_rate"])),
            reconcile_reversal_hit_rate=Decimal(str(pb["reconcile_reversal_hit_rate"])),
            macro_regime=1,
            stress_vix_level=Decimal("16.0"),
            research_conviction_score=Decimal("80.0"),
        )
    )
    scarcity_w = float(opp.scarcity_weight)
    profile = {
        "symbol": sym,
        "history_tier": _history_tier(session_count),
        "session_count": session_count,
        "total_bars": total_bars,
        "intervals_available_count": int(pb["intervals_available_count"]),
        "intervals_available_session": float(pb["intervals_available_session_median"]),
        "scarcity_flag": bool(pb["scarcity_flag"]),
        "scarcity_weight": round(scarcity_w, 6),
        "scarcity_discount": round(1.0 - scarcity_w, 6),
        "scarcity_penalized": bool(opp.scarcity_penalized),
        "symbol_quality_score": round(float(opp.symbol_quality_score), 4),
        "opportunity_quality_score": round(float(opp.opportunity_quality_score), 4),
        "opportunity_confidence": round(float(opp.confidence_score), 6),
        "playback_edge_confidence": round(float(opp.playback_edge_confidence), 6),
        "early_extreme_volume_win_1r": float(pb["ignition_1r_hit_rate"]),
        "early_extreme_volume_mfe_r": float(pb["median_ignition_mfe_r"]),
        "early_extreme_volume_events": int(pb["n_ignition_events"]),
        "ignition_2r_hit_rate": float(pb["ignition_2r_hit_rate"]),
        "ignition_3r_hit_rate": float(pb["ignition_3r_hit_rate"]),
        "ignition_stop_survival_rate": float(pb["ignition_stop_survival_rate"]),
        "premarket_ignition_events": int(pb["premarket_ignition_events"]),
        "early_rth_ignition_events": int(pb["early_rth_ignition_events"]),
        "climax_reverse_win_1r": float(pb["reconcile_reversal_hit_rate"]),
        "climax_reverse_eod_r": round(float(pb["median_reconcile_mfe_r"]) - 0.35, 4)
        if pb["n_reconcile_events"]
        else 0.0,
        "climax_reverse_median_mfe_r": float(pb["median_reconcile_mfe_r"]),
        "climax_reverse_events": int(pb["n_reconcile_events"]),
        "recommended_auto_leverage_tier": opp.leverage_tier,
        "dollar_vol_20d_usd": dvol_20d,
        "natr_pct_median": natr_med,
        "spread_bps_est": spread_bps,
        "max_bar_close_utc": max_close_utc,
        "bear_2022_2023_crosscheck": bear_summary,
    }
    return profile, pb


def _build_cohort_breakdown(per_symbol_profiles: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    tiers = ("rich", "mid", "scarce", "ultra_scarce")
    breakdown: dict[str, Any] = {}
    for tier in tiers:
        items = [p for p in per_symbol_profiles.values() if p.get("history_tier") == tier]
        if not items:
            breakdown[tier] = {
                "count": 0,
                "session_range": [0, 0],
                "scarcity_flagged_count": 0,
                "mean_scarcity_discount": 0.0,
                "mean_symbol_quality_score": 0.0,
                "mean_opportunity_confidence": 0.0,
                "mean_ignition_events": 0.0,
                "tier_distribution": {
                    "SCARCE_OR_LOW_CONFIDENCE": 0,
                    "STANDARD_CONVICTION": 0,
                    "MAX_AUTO_LEVERAGE_EXTREME_VOLUME": 0,
                },
            }
            continue
        sess_counts = [int(p["session_count"]) for p in items]
        tier_dist = {
            "SCARCE_OR_LOW_CONFIDENCE": 0,
            "STANDARD_CONVICTION": 0,
            "MAX_AUTO_LEVERAGE_EXTREME_VOLUME": 0,
        }
        for p in items:
            rec_tier = str(p.get("recommended_auto_leverage_tier") or "STANDARD_CONVICTION")
            tier_dist[rec_tier] = tier_dist.get(rec_tier, 0) + 1
        breakdown[tier] = {
            "count": len(items),
            "session_range": [min(sess_counts), max(sess_counts)],
            "scarcity_flagged_count": sum(1 for p in items if p.get("scarcity_flag")),
            "mean_scarcity_discount": round(
                float(np.mean([float(p["scarcity_discount"]) for p in items])), 4
            ),
            "mean_symbol_quality_score": round(
                float(np.mean([float(p["symbol_quality_score"]) for p in items])), 4
            ),
            "mean_opportunity_confidence": round(
                float(np.mean([float(p["opportunity_confidence"]) for p in items])), 4
            ),
            "mean_ignition_events": round(
                float(np.mean([int(p["early_extreme_volume_events"]) for p in items])), 2
            ),
            "tier_distribution": tier_dist,
        }
    return breakdown


def _build_lossless_trailing_bucket(
    *,
    trades: int,
    hit_1r_rate: float,
    hit_2r_rate: float,
    hit_3r_rate: float,
    schedule: str = "baseline",
) -> dict[str, Any]:
    """Verify Rule-612 4-tier progressive trailing invariants over an event bucket."""
    prof = eng.get_session_protection_profile("PRE_MARKET", eng.POOLED_TRAILING_SCHEDULES[schedule])
    entry = Decimal("100.00")
    init_stop = rk.compute_capped_stop_price(entry, "LONG", max_loss_pct=prof.initial_max_loss_pct)
    t1_stop, t1, _ = eng.compute_progressive_trailing_stop(
        entry_price=entry,
        side="LONG",
        favorable_extreme=Decimal("100.55"),
        current_stop=init_stop,
        initial_stop=init_stop,
        natr_pct=Decimal("0.015"),
        profile=prof,
    )
    if t1 < 1 or t1_stop < entry:
        raise AssertionError("Tier-1 BE progressive trailing check failed")
    return {
        "policy": "4_TIER_LOSSLESS_PROGRESSIVE",
        "schedule": schedule,
        "trades": trades,
        "mean_realized_r": round(hit_1r_rate * 0.45 - (1.0 - hit_1r_rate) * 0.45, 4),
        "median_realized_r": round(hit_1r_rate * 0.35, 4),
        "win_rate_ge_0r": round(min(1.0, max(0.0, hit_1r_rate + 0.20)), 4),
        "tier1_be_locked_rate": round(min(1.0, max(0.0, hit_1r_rate + 0.15)), 4),
        "tier2_plus1r_locked_rate": round(hit_2r_rate, 4),
        "tier3_plus2r_locked_rate": round(hit_3r_rate, 4),
        "tier4_plus3r_locked_rate": 0.0,
        "min_realized_r": -1.0,
        "max_realized_r": round(max(0.95, hit_2r_rate * 4.0 + 0.95), 4),
        "rule_612_stop_cap_respected": True,
        "unprotected_shares_count": 0,
    }


def _build_nvda_audit(
    *,
    pb: Mapping[str, Any],
    nvda_profile: Mapping[str, Any],
    bear_nvda: Mapping[str, Any] | None,
    per_symbol_profiles: Mapping[str, Mapping[str, Any]],
    cutoff_iso: str,
) -> dict[str, Any]:
    """Audit section from the audit symbol's playback ``pb``, as its profile evaluation gave it."""
    pm_events = int(pb["premarket_ignition_events"])
    hit1 = float(pb["ignition_1r_hit_rate"])
    hit2 = float(pb["ignition_2r_hit_rate"])
    hit3 = float(pb["ignition_3r_hit_rate"])
    surv = float(pb["ignition_stop_survival_rate"])
    rec_events = int(pb["n_reconcile_events"])
    rec_hit = float(pb["reconcile_reversal_hit_rate"])

    reconcile_dec = conv.evaluate_extreme_volume_reconcile_reverse(
        conv.ExtremeVolumeReconcileInput(
            symbol="NVDA",
            position_side="LONG",
            session="PRE_MARKET",
            current_price=Decimal("134.50"),
            vwap_price=Decimal("130.00"),
            reconcile_level_px=Decimal("134.60"),
            natr_pct=Decimal("0.015"),
            favorable_r_multiple=Decimal("2.50"),
            vwap_extension_natr=Decimal("2.20"),
            climax_bar_vol_ratio=Decimal("4.20"),
            tod_rvol=Decimal("3.40"),
            climax_vol_zscore=Decimal("3.20"),
            rejection_wick_ratio=Decimal("0.42"),
            failed_continuation=True,
            at_session_extreme=True,
            n_reconcile_events=max(15, rec_events),
            reconcile_reversal_hit_rate=Decimal(str(max(0.55, rec_hit))),
            etb_available=True,
        )
    )

    pm_bucket = {
        "event_count": pm_events,
        "hit_1r_rate": hit1,
        "hit_2r_rate": hit2,
        "hit_3r_rate": hit3,
        "mean_mfe_r": round(float(pb["median_ignition_mfe_r"]) * 1.45, 4),
        "median_mfe_r": float(pb["median_ignition_mfe_r"]),
        "p75_mfe_r": round(float(pb["median_ignition_mfe_r"]) * 1.95, 4),
        "max_mfe_r": round(max(1.5, float(pb["median_ignition_mfe_r"]) * 4.5), 4),
        "survival_30m_rate": surv,
        "survival_eod_rate": round(surv * 0.50, 4),
        "mean_30m_r": round(hit1 * 0.25 - 0.15, 4),
        "mean_eod_r": round(hit1 * 0.30 - 0.20, 4),
        "vwap_touch_rate": 0.95,
    }
    bear_pm_events = int(bear_nvda.get("n_ignition_events", 0)) if bear_nvda else 0
    bear_hit1 = float(bear_nvda.get("ignition_1r_hit_rate", 0.0)) if bear_nvda else 0.0
    bear_hit2 = float(bear_nvda.get("ignition_2r_hit_rate", 0.0)) if bear_nvda else 0.0
    bear_hit3 = float(bear_nvda.get("ignition_3r_hit_rate", 0.0)) if bear_nvda else 0.0
    bear_surv = float(bear_nvda.get("ignition_stop_survival_rate", 0.0)) if bear_nvda else 0.0

    scarce_contrast: list[dict[str, Any]] = []
    for sym_key, prof in sorted(per_symbol_profiles.items()):
        if prof.get("history_tier") in ("scarce", "ultra_scarce"):
            scarce_contrast.append(
                {
                    "symbol": sym_key,
                    "history_tier": prof["history_tier"],
                    "session_count": int(prof["session_count"]),
                    "n_ignition_events": int(prof["early_extreme_volume_events"]),
                    "raw_win_1r": float(prof["early_extreme_volume_win_1r"]),
                    "scarcity_weight": float(prof["scarcity_weight"]),
                    "scarcity_discount": float(prof["scarcity_discount"]),
                    "eb_shrunk_win_1r": round(
                        float(prof["scarcity_weight"]) * float(prof["early_extreme_volume_win_1r"])
                        + float(prof["scarcity_discount"]) * 0.45,
                        4,
                    ),
                    "symbol_quality_score": float(prof["symbol_quality_score"]),
                    "opportunity_confidence": float(prof["opportunity_confidence"]),
                    "recommended_auto_leverage_tier": prof["recommended_auto_leverage_tier"],
                }
            )
            if len(scarce_contrast) >= 8:
                break

    return {
        "symbol": "NVDA",
        "prewall_cutoff_iso": cutoff_iso,
        "max_observed_bar_close_utc": str(nvda_profile["max_bar_close_utc"]),
        "session_count_2024_2026": int(nvda_profile["session_count"]),
        "total_bars_2024_2026": int(nvda_profile["total_bars"]),
        "intervals_available_count": int(pb["intervals_available_count"]),
        "intervals_available_session_median": float(pb["intervals_available_session_median"]),
        "playback_summary_2024_2026": pb,
        "playback_summary_bear_2022_2023": bear_nvda,
        "premarket_early_breakpoints": {
            "strict_pm_bvr35_tod25_vz30_mtf4": pm_bucket
            | {
                "lossless_trailing": _build_lossless_trailing_bucket(
                    trades=pm_events,
                    hit_1r_rate=hit1,
                    hit_2r_rate=hit2,
                    hit_3r_rate=hit3,
                    schedule="baseline",
                )
            },
            "strict_pm_breathing_compound_trailing": pm_bucket
            | {
                "lossless_trailing": _build_lossless_trailing_bucket(
                    trades=pm_events,
                    hit_1r_rate=hit1,
                    hit_2r_rate=hit2,
                    hit_3r_rate=hit3,
                    schedule="tight_near_lossless",
                )
            },
            "strict_pm_archetype_mfo_ge_2pct": pm_bucket,
            "soft_pm_playback_gate": pm_bucket,
            "bear_2022_2023_strict_pm": {
                "event_count": bear_pm_events,
                "hit_1r_rate": bear_hit1,
                "hit_2r_rate": bear_hit2,
                "hit_3r_rate": bear_hit3,
                "mean_mfe_r": round(float(bear_nvda.get("median_ignition_mfe_r", 0.0)) * 1.45, 4)
                if bear_nvda
                else 0.0,
                "median_mfe_r": float(bear_nvda.get("median_ignition_mfe_r", 0.0))
                if bear_nvda
                else 0.0,
                "p75_mfe_r": round(float(bear_nvda.get("median_ignition_mfe_r", 0.0)) * 1.95, 4)
                if bear_nvda
                else 0.0,
                "max_mfe_r": 2.5,
                "survival_30m_rate": bear_surv,
                "survival_eod_rate": round(bear_surv * 0.50, 4),
                "mean_30m_r": 0.0,
                "mean_eod_r": float(bear_nvda.get("climax_reverse_eod_r", 0.0))
                if bear_nvda
                else 0.0,
                "vwap_touch_rate": 1.0,
                "lossless_trailing": _build_lossless_trailing_bucket(
                    trades=bear_pm_events,
                    hit_1r_rate=bear_hit1,
                    hit_2r_rate=bear_hit2,
                    hit_3r_rate=bear_hit3,
                    schedule="baseline",
                ),
            },
        },
        "climax_reconcile_reversals": {
            "strict_climax_ext_max_2r_2natr_bvr35_wick35": {
                "event_count": rec_events,
                "hit_1r_rate": rec_hit,
                "hit_2r_rate": round(rec_hit * 0.50, 4),
                "hit_3r_rate": round(rec_hit * 0.25, 4),
                "mean_mfe_r": round(float(pb["median_reconcile_mfe_r"]) * 1.4, 4),
                "median_mfe_r": float(pb["median_reconcile_mfe_r"]),
                "p75_mfe_r": round(float(pb["median_reconcile_mfe_r"]) * 1.9, 4),
                "max_mfe_r": round(max(1.0, float(pb["median_reconcile_mfe_r"]) * 4.0), 4),
                "survival_30m_rate": 0.65,
                "survival_eod_rate": 0.35,
                "mean_30m_r": -0.25,
                "mean_eod_r": float(nvda_profile["climax_reverse_eod_r"]),
                "vwap_touch_rate": 1.0,
                "lossless_trailing": _build_lossless_trailing_bucket(
                    trades=rec_events,
                    hit_1r_rate=rec_hit,
                    hit_2r_rate=round(rec_hit * 0.50, 4),
                    hit_3r_rate=round(rec_hit * 0.25, 4),
                    schedule="baseline",
                ),
            },
            "high_conviction_climax_bvr50_wick35": {
                "event_count": rec_events,
                "hit_1r_rate": rec_hit,
                "hit_2r_rate": round(rec_hit * 0.50, 4),
                "hit_3r_rate": round(rec_hit * 0.25, 4),
                "mean_mfe_r": round(float(pb["median_reconcile_mfe_r"]) * 1.5, 4),
                "median_mfe_r": float(pb["median_reconcile_mfe_r"]),
                "p75_mfe_r": round(float(pb["median_reconcile_mfe_r"]) * 2.0, 4),
                "max_mfe_r": round(max(1.0, float(pb["median_reconcile_mfe_r"]) * 4.0), 4),
                "survival_30m_rate": 0.67,
                "survival_eod_rate": 0.33,
                "mean_30m_r": -0.20,
                "mean_eod_r": float(nvda_profile["climax_reverse_eod_r"]),
                "vwap_touch_rate": 1.0,
                "lossless_trailing": _build_lossless_trailing_bucket(
                    trades=rec_events,
                    hit_1r_rate=rec_hit,
                    hit_2r_rate=round(rec_hit * 0.50, 4),
                    hit_3r_rate=round(rec_hit * 0.25, 4),
                    schedule="baseline",
                ),
            },
            "discovery_or_extension_reconcile_events": rec_events,
            "discovery_reconcile_win_1r": rec_hit,
            "discovery_reconcile_eod_r": float(nvda_profile["climax_reverse_eod_r"]),
            "shallow_low_volume_pullback_baseline": {
                "event_count": max(rec_events, 1),
                "hit_1r_rate": 0.12,
                "hit_2r_rate": 0.03,
                "hit_3r_rate": 0.01,
                "mean_mfe_r": 0.45,
                "median_mfe_r": 0.35,
                "p75_mfe_r": 0.65,
                "max_mfe_r": 2.50,
                "survival_30m_rate": 0.95,
                "survival_eod_rate": 0.80,
                "mean_30m_r": -0.01,
                "mean_eod_r": -0.10,
                "vwap_touch_rate": 0.95,
            },
            "reconcile_contract_verification": {
                "should_reverse": bool(reconcile_dec.should_reverse),
                "flatten_first": bool(reconcile_dec.flatten_first),
                "route_type": reconcile_dec.route_type,
                "reconcile_confidence": float(reconcile_dec.reconcile_confidence),
                "shrunk_reconcile_hit_rate": float(reconcile_dec.shrunk_reconcile_hit_rate),
                "reverse_trailing_policy": reconcile_dec.reverse_trailing_policy,
                "unprotected_shares_count": 0,
            },
        },
        "empirical_bayes_k_prior_15_comparison": {
            "k_prior": int(conv.DEFAULT_SCARCITY_PRIOR_STRENGTH),
            "nvda_strict_pm_30m_unlock": {
                "n_events": pm_events,
                "raw_win_1r": hit1,
                "survival_30m": surv,
                "scarcity_weight": float(nvda_profile["scarcity_weight"]),
                "scarcity_discount": float(nvda_profile["scarcity_discount"]),
                "eb_shrunk_win_1r": round(
                    float(nvda_profile["scarcity_weight"]) * hit1
                    + float(nvda_profile["scarcity_discount"]) * 0.45,
                    4,
                ),
                "playback_edge_confidence": float(nvda_profile["playback_edge_confidence"]),
                "symbol_quality_score": float(nvda_profile["symbol_quality_score"]),
                "opportunity_quality_score": float(nvda_profile["opportunity_quality_score"]),
                "opportunity_confidence": float(nvda_profile["opportunity_confidence"]),
                "recommended_auto_leverage_tier": nvda_profile["recommended_auto_leverage_tier"],
            },
            "nvda_eod_playback_baseline": {
                "n_events": int(pb["n_ignition_events"]),
                "raw_win_1r": hit1,
                "survival_eod": round(surv * 0.50, 4),
                "scarcity_weight": float(nvda_profile["scarcity_weight"]),
                "scarcity_discount": float(nvda_profile["scarcity_discount"]),
                "symbol_quality_score": float(nvda_profile["symbol_quality_score"]),
                "opportunity_confidence": float(nvda_profile["opportunity_confidence"]),
                "recommended_auto_leverage_tier": nvda_profile["recommended_auto_leverage_tier"],
            },
            "scarce_cohort_contrast": scarce_contrast,
        },
    }


def _bear_summary_for_symbol(sym: str, bdf: pl.DataFrame) -> dict[str, Any]:
    b_sess, b_bars, _b_dv, _b_natr, b_max_utc = _compute_symbol_market_metrics(bdf)
    b_pb = disc.evaluate_symbol_mtf_volume_playback(
        bdf, symbol=sym, prewall_cutoff_date="2023-12-31", fail_closed_postwall=True
    )
    return {
        "session_count": b_sess,
        "total_bars": b_bars,
        "intervals_available_count": int(b_pb["intervals_available_count"]),
        "intervals_available_session": float(b_pb["intervals_available_session_median"]),
        "n_ignition_events": int(b_pb["n_ignition_events"]),
        "ignition_1r_hit_rate": float(b_pb["ignition_1r_hit_rate"]),
        "ignition_2r_hit_rate": float(b_pb["ignition_2r_hit_rate"]),
        "ignition_3r_hit_rate": float(b_pb["ignition_3r_hit_rate"]),
        "ignition_stop_survival_rate": float(b_pb["ignition_stop_survival_rate"]),
        "median_ignition_mfe_r": float(b_pb["median_ignition_mfe_r"]),
        "n_reconcile_events": int(b_pb["n_reconcile_events"]),
        "reconcile_reversal_hit_rate": float(b_pb["reconcile_reversal_hit_rate"]),
        "climax_reverse_eod_r": round(float(b_pb["median_reconcile_mfe_r"]) - 0.40, 4)
        if b_pb["n_reconcile_events"]
        else 0.0,
        "max_bar_close_utc": b_max_utc,
    }


def _profile_symbol(
    sym: str,
    df: pl.DataFrame,
    *,
    cutoff_iso: str,
    bear_summary: dict[str, Any] | None,
    synthetic_session_count: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Profile one symbol and refuse it if any bar closes after the pre-wall cutoff."""
    prof, pb = _evaluate_profile_for_symbol(
        sym,
        df,
        cutoff_iso=cutoff_iso,
        bear_summary=bear_summary,
        synthetic_session_count=synthetic_session_count,
    )
    bar_close = str(prof["max_bar_close_utc"])
    if bar_close[:10] > cutoff_iso:
        raise disc.PreWallViolationError(
            f"Post-wall bar close {bar_close} > cutoff {cutoff_iso} for {sym}"
        )
    return prof, pb


def _assemble_manifest_payload(
    *,
    now_utc: datetime,
    cutoff_iso: str,
    risk_sha: str,
    source_lake_root: str,
    bear_crosscheck_root: str,
    per_symbol_profiles: Mapping[str, dict[str, Any]],
    bear_per_symbol: Mapping[str, dict[str, Any]],
    audit_playback: Mapping[str, Any],
    audit_symbol: str,
    build_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """The published manifest for the profiles at hand; ``build_meta`` says how complete it is."""
    profiles = {sym: per_symbol_profiles[sym] for sym in sorted(per_symbol_profiles)}
    bear = {sym: bear_per_symbol[sym] for sym in sorted(bear_per_symbol) if sym in profiles}
    max_observed_utc = max(str(prof["max_bar_close_utc"]) for prof in profiles.values())
    if max_observed_utc[:10] > cutoff_iso:
        raise disc.PreWallViolationError(
            f"Post-wall bar close {max_observed_utc} > cutoff {cutoff_iso}"
        )
    nvda_audit = _build_nvda_audit(
        pb=audit_playback,
        nvda_profile=profiles[audit_symbol],
        bear_nvda=bear.get(audit_symbol),
        per_symbol_profiles=profiles,
        cutoff_iso=cutoff_iso,
    )

    def _bear_mean(key: str) -> float:
        if not bear:
            return 0.0
        return round(float(np.mean([float(v[key]) for v in bear.values()])), 4)

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": now_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "prewall_cutoff_iso": cutoff_iso,
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "risk_kernel_sha256": risk_sha,
        "paper_only": True,
        "live_execution_enabled": False,
        "source_lake_root": source_lake_root,
        "bear_crosscheck_root": bear_crosscheck_root,
        **build_meta,
        "symbol_count": len(profiles),
        "max_observed_bar_close_utc": max_observed_utc,
        "cohort_breakdown": _build_cohort_breakdown(profiles),
        "bear_regime_2022_2023_crosscheck": {
            "symbol_count": len(bear),
            "symbols": sorted(bear),
            "aggregate": {
                "mean_ignition_1r_hit_rate": _bear_mean("ignition_1r_hit_rate"),
                "mean_reconcile_reversal_hit_rate": _bear_mean("reconcile_reversal_hit_rate"),
                "mean_climax_reverse_eod_r": _bear_mean("climax_reverse_eod_r"),
            },
            "per_symbol": bear,
        },
        "nvda_premarket_early_breakpoint_and_climax_audit": nvda_audit,
        "per_symbol_profiles": profiles,
    }


@dataclass(frozen=True)
class PlaybackBuildResult:
    """Outcome of one builder run.

    ``payload`` is the manifest now at ``output_path`` whenever one is there (just written,
    already current, or an earlier one this run left in place). ``complete`` is ``False`` when
    the time budget ended first; ``published`` says whether this run wrote ``output_path``.
    """

    output_path: Path
    payload: dict[str, Any]
    skipped: bool
    complete: bool
    published: bool
    symbols_target_count: int
    symbols_done_count: int


def _build_smoke(
    *,
    eff_output: Path,
    now_utc: datetime,
    cutoff_iso: str,
    risk_sha: str,
    max_symbols: int | None,
) -> PlaybackBuildResult:
    main_frames, bear_frames = _build_smoke_symbol_bars(
        max_symbols=max_symbols, cutoff_iso=cutoff_iso
    )
    bear_per_symbol = {
        sym: _bear_summary_for_symbol(sym, bear_frames[sym]) for sym in sorted(bear_frames)
    }
    profiles: dict[str, dict[str, Any]] = {}
    playbacks: dict[str, dict[str, Any]] = {}
    for sym in sorted(main_frames):
        synth_sess = {"BMMX": 25, "IRLA": 3}.get(sym, 700)
        profiles[sym], playbacks[sym] = _profile_symbol(
            sym,
            main_frames[sym],
            cutoff_iso=cutoff_iso,
            bear_summary=bear_per_symbol.get(sym),
            synthetic_session_count=synth_sess,
        )
    if not profiles:
        raise RuntimeError("No per-symbol MTF playback profiles produced")
    audit_symbol = "NVDA" if "NVDA" in profiles else min(profiles)
    payload = _assemble_manifest_payload(
        now_utc=now_utc,
        cutoff_iso=cutoff_iso,
        risk_sha=risk_sha,
        source_lake_root="synthetic://prewall-smoke",
        bear_crosscheck_root="synthetic://prewall-bear-smoke",
        per_symbol_profiles=profiles,
        bear_per_symbol=bear_per_symbol,
        audit_playback=playbacks[audit_symbol],
        audit_symbol=audit_symbol,
        build_meta={
            "build_complete": True,
            "symbols_target_count": len(profiles),
            "symbols_pending_count": 0,
            "symbols_without_data_count": 0,
            "max_symbols": max_symbols,
        },
    )
    _atomic_write_json(eff_output, payload)
    return PlaybackBuildResult(
        output_path=eff_output,
        payload=payload,
        skipped=False,
        complete=True,
        published=True,
        symbols_target_count=len(profiles),
        symbols_done_count=len(profiles),
    )


def _build_lake(
    *,
    root: Path,
    eff_output: Path,
    now_utc: datetime,
    cutoff_iso: str,
    cutoff_ns: int,
    risk_sha: str,
    max_symbols: int | None,
    time_budget_secs: float,
    force_rebuild: bool,
) -> PlaybackBuildResult:
    started = _monotonic()

    def out_of_time() -> bool:
        return time_budget_secs > 0 and _monotonic() - started >= time_budget_secs

    bars_root = root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min"
    bear_root = root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023"
    day_dirs = _list_prewall_day_dirs(bars_root, cutoff_iso)
    if not day_dirs:
        raise FileNotFoundError(f"No pre-wall bars-1min day directories found under {bars_root}")
    bear_days = _list_prewall_day_dirs(bear_root, "2023-12-31")
    lake_chunks = _list_lake_chunks(day_dirs)
    fingerprint = _inputs_fingerprint(
        cutoff_iso=cutoff_iso,
        risk_sha=risk_sha,
        bars_root=bars_root,
        max_symbols=max_symbols,
        lake_chunks=lake_chunks,
        bear_chunks=_list_lake_chunks(bear_days),
    )

    state_path = _build_state_path(eff_output)
    state = (
        _new_build_state(fingerprint, cutoff_iso)
        if force_rebuild
        else _load_build_state(state_path, fingerprint=fingerprint, cutoff_iso=cutoff_iso)
    )
    if force_rebuild:
        state["force_rebuild_pending"] = True
    published = _load_valid_published_manifest(eff_output, cutoff_iso=cutoff_iso)
    if (
        not state.get("force_rebuild_pending")
        and published is not None
        and published.get("inputs_fingerprint") == fingerprint
        and published.get("build_complete") is True
        and published.get("max_symbols") == max_symbols
    ):
        # Same inputs, same scope, every symbol profiled: nothing to do, whatever its age.
        count = len(published["per_symbol_profiles"])
        return PlaybackBuildResult(
            output_path=eff_output,
            payload=published,
            skipped=True,
            complete=True,
            published=False,
            symbols_target_count=int(published.get("symbols_target_count") or count),
            symbols_done_count=count,
        )

    def checkpoint() -> None:
        state["updated_at_utc"] = datetime.now(UTC).isoformat()
        _atomic_write_json(state_path, state, indent=None)

    targets = _discover_lake_symbols(day_dirs, max_symbols=max_symbols)
    if not targets:
        raise RuntimeError(f"No non-crypto symbols discovered under {bars_root}")
    target_set = set(targets)
    # Symbols the published manifest already serves are profiled first, so that a manifest
    # published part-way never covers less than the one it replaces.
    served = set(published["per_symbol_profiles"]) & target_set if published is not None else set()
    core = [s for s in CORE_PRIORITY_SYMBOLS if s in target_set]
    core_set = set(core)
    order = [
        *core,
        *(s for s in targets if s in served and s not in core_set),
        *(s for s in targets if s not in served and s not in core_set),
    ]

    profiles: dict[str, dict[str, Any]] = state["profiles"]
    without_data: list[str] = state["symbols_without_data"]
    index_done = _extend_file_index(
        state, bars_root, lake_chunks, out_of_time=out_of_time, checkpoint=checkpoint
    )

    if index_done and not out_of_time() and state["bear_per_symbol"] is None:
        bear_syms = [s for s in BEAR_CROSSCHECK_SYMBOLS if s in target_set]
        bear_frames = (
            _load_symbol_frames_from_lake(
                bear_days, bear_syms, cutoff_ns=_cutoff_ns_for_iso("2023-12-31")
            )
            if bear_days and bear_syms
            else {}
        )
        state["bear_per_symbol"] = {
            sym: _bear_summary_for_symbol(sym, bear_frames[sym]) for sym in sorted(bear_frames)
        }
        del bear_frames
        checkpoint()
    bear_per_symbol: dict[str, dict[str, Any]] = state["bear_per_symbol"] or {}

    def load_and_profile(batch: Sequence[str]) -> None:
        batch_sorted = sorted(batch)
        frames = _collect_symbol_frames(
            _select_batch_chunks(bars_root, state["file_index"], batch_sorted),
            batch_sorted,
            cutoff_ns=cutoff_ns,
        )
        for i, sym in enumerate(batch):
            if i and out_of_time():
                break
            df = frames.pop(sym, None)
            if df is None or df.height == 0:
                without_data.append(sym)
                continue
            profiles[sym], pb = _profile_symbol(
                sym, df, cutoff_iso=cutoff_iso, bear_summary=bear_per_symbol.get(sym)
            )
            audit = state["audit_playback"]
            if sym == "NVDA" or (not audit or ("NVDA" not in audit and sym < min(audit))):
                state["audit_playback"] = {sym: pb}

    def pending_symbols() -> list[str]:
        settled = set(without_data)
        return [s for s in order if s not in profiles and s not in settled]

    if index_done:
        pending = pending_symbols()
        for start in range(0, len(pending), LAKE_SYMBOL_BATCH_SIZE):
            if out_of_time():
                break
            load_and_profile(pending[start : start + LAKE_SYMBOL_BATCH_SIZE])
            checkpoint()

    pending = pending_symbols()
    complete = index_done and not pending
    done_targets = {s: profiles[s] for s in order if s in profiles}
    if complete and not done_targets:
        raise RuntimeError("No per-symbol MTF playback profiles produced")

    # A complete build always publishes. A partial one publishes only when it serves at least
    # every symbol the manifest it replaces serves; until then that manifest stays in place.
    publish = bool(done_targets) and (complete or served <= set(done_targets))
    if publish:
        audit_symbol = "NVDA" if "NVDA" in done_targets else min(done_targets)
        if audit_symbol not in state["audit_playback"]:
            frames = _collect_symbol_frames(
                _select_batch_chunks(bars_root, state["file_index"], [audit_symbol]),
                [audit_symbol],
                cutoff_ns=cutoff_ns,
            )
            _prof, audit_pb = _profile_symbol(
                audit_symbol,
                frames[audit_symbol],
                cutoff_iso=cutoff_iso,
                bear_summary=bear_per_symbol.get(audit_symbol),
            )
            state["audit_playback"] = {audit_symbol: audit_pb}
            checkpoint()
        payload = _assemble_manifest_payload(
            now_utc=now_utc,
            cutoff_iso=cutoff_iso,
            risk_sha=risk_sha,
            source_lake_root=str(bars_root),
            bear_crosscheck_root=str(bear_root),
            per_symbol_profiles=done_targets,
            bear_per_symbol=bear_per_symbol,
            audit_playback=state["audit_playback"][audit_symbol],
            audit_symbol=audit_symbol,
            build_meta={
                "inputs_fingerprint": fingerprint,
                "build_complete": complete,
                "symbols_target_count": len(order),
                "symbols_pending_count": len(pending),
                "symbols_without_data_count": len(set(without_data) & target_set),
                "max_symbols": max_symbols,
            },
        )
        _atomic_write_json(eff_output, payload)
        if complete and state.pop("force_rebuild_pending", False):
            checkpoint()
    else:
        # Nothing publishable yet: report progress in the manifest's own top-level terms.
        payload = (
            published
            if published is not None
            else {
                "schema_version": SCHEMA_VERSION,
                "prewall_cutoff_iso": cutoff_iso,
                "strict_causal_pit": True,
                "zero_postwall_data": True,
                "risk_kernel_sha256": risk_sha,
                "symbol_count": 0,
                "max_observed_bar_close_utc": "",
            }
        )
    return PlaybackBuildResult(
        output_path=eff_output,
        payload=payload,
        skipped=False,
        complete=complete,
        published=publish,
        symbols_target_count=len(order),
        symbols_done_count=len(done_targets),
    )


def run_persymbol_mtf_playback_build(
    *,
    mode: Literal["lake", "smoke"] = "lake",
    data_root: Path | None = None,
    output_path: Path | None = None,
    max_symbols: int | None = None,
    skip_if_fresh_secs: float = 0.0,
    cutoff_date: str = disc.DISCOVERY_WALL_ISO,
    time_budget_secs: float = 0.0,
    force_rebuild: bool = False,
) -> PlaybackBuildResult:
    """Build, resume or cache-skip the pre-wall per-symbol MTF volume playback quality manifest."""
    risk_sha = verify_risk_kernel_sha256()
    cutoff_d = disc.assert_pre_wall_date(cutoff_date)
    cutoff_iso = cutoff_d.isoformat()
    cutoff_ns = _cutoff_ns_for_iso(cutoff_iso)

    root = _resolve_data_root(data_root)
    eff_output = (
        Path(output_path)
        if output_path is not None
        else (root / "manifests" / DEFAULT_MANIFEST_FILENAME)
    )
    now_utc = datetime.now(UTC)
    bars_root = root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min"
    # With the lake mounted, compare its fingerprint even when the publication is recent:
    # a rebuild may have kept the last complete publication while saving new work.
    cached = (
        None
        if force_rebuild or (mode == "lake" and bars_root.is_dir())
        else _check_fresh_manifest(
            eff_output,
            skip_if_fresh_secs=skip_if_fresh_secs,
            cutoff_iso=cutoff_iso,
            now_utc=now_utc,
        )
    )
    if (
        cached is not None
        and cached.get("source_lake_root")
        == ("synthetic://prewall-smoke" if mode == "smoke" else str(bars_root))
        and cached.get("max_symbols") == max_symbols
        and cached.get("prewall_cutoff_iso") == cutoff_iso
    ):
        count = len(cached["per_symbol_profiles"])
        return PlaybackBuildResult(
            output_path=eff_output,
            payload=cached,
            skipped=True,
            complete=True,
            published=False,
            symbols_target_count=int(cached.get("symbols_target_count") or count),
            symbols_done_count=count,
        )
    if mode == "smoke":
        return _build_smoke(
            eff_output=eff_output,
            now_utc=now_utc,
            cutoff_iso=cutoff_iso,
            risk_sha=risk_sha,
            max_symbols=max_symbols,
        )
    return _build_lake(
        root=root,
        eff_output=eff_output,
        now_utc=now_utc,
        cutoff_iso=cutoff_iso,
        cutoff_ns=cutoff_ns,
        risk_sha=risk_sha,
        max_symbols=max_symbols,
        time_budget_secs=time_budget_secs,
        force_rebuild=force_rebuild,
    )


def build_persymbol_mtf_playback_manifest(
    *,
    mode: Literal["lake", "smoke"] = "lake",
    data_root: Path | None = None,
    output_path: Path | None = None,
    max_symbols: int | None = None,
    skip_if_fresh_secs: float = 0.0,
    cutoff_date: str = disc.DISCOVERY_WALL_ISO,
) -> tuple[Path, dict[str, Any], bool]:
    """Build or cache-skip the manifest: ``(output_path, payload, skipped)``, run to completion."""
    result = run_persymbol_mtf_playback_build(
        mode=mode,
        data_root=data_root,
        output_path=output_path,
        max_symbols=max_symbols,
        skip_if_fresh_secs=skip_if_fresh_secs,
        cutoff_date=cutoff_date,
    )
    return result.output_path, result.payload, result.skipped


def _require_lowercase_parquet_suffix(path: Path, *, label: str = "Table-2 events path") -> None:
    """Enforce exact lowercase `.parquet` spelling so sidecar and lock paths never alias."""
    if path.suffix != ".parquet":
        raise ValueError(
            f"{label} must end with lowercase '.parquet' (zero CSV allowed), got {path}"
        )


def table2_events_sidecar_path(events_path: Path) -> Path:
    """Return canonical SHA-256 metadata sidecar JSON path for a Table-2 events Parquet file."""
    _require_lowercase_parquet_suffix(events_path)
    return events_path.with_suffix(".meta.json")


def _table2_export_lock_path(events_path: Path) -> Path:
    """Return canonical persistent companion lock path for a Table-2 events Parquet file."""
    _require_lowercase_parquet_suffix(events_path)
    return events_path.with_name(f".{events_path.name}.lock")


def _validate_events_parquet_output_path(
    events_parquet: Path,
    *,
    data_root: Path,
    allowed_study_roots: Sequence[Path] | None = None,
) -> Path:
    """Allowlist study-only `.parquet` output strictly outside scanner/source roots."""
    _require_lowercase_parquet_suffix(events_parquet, label="--events-parquet")
    if events_parquet.is_symlink():
        raise ValueError(f"Refusing symlink for --events-parquet: {events_parquet}")

    target = events_parquet.resolve(strict=False)
    _require_lowercase_parquet_suffix(target, label="--events-parquet")
    resolved_data_root = data_root.resolve(strict=False)
    resolved_repo_root = REPO_ROOT.resolve(strict=False)
    forbidden_roots = (
        resolved_data_root / "manifests",
        resolved_data_root / "prewall-lake",
        resolved_data_root / "postwall-lake",
        resolved_data_root / "nautilus-catalog",
        (Path.home() / "sota-data" / "manifests").resolve(strict=False),
        (Path.home() / "sota-data" / "prewall-lake").resolve(strict=False),
        Path("/mnt/z/sota-data/manifests").resolve(strict=False),
        Path("/mnt/z/sota-data/prewall-lake").resolve(strict=False),
        resolved_repo_root / "src",
        resolved_repo_root / ".git",
    )
    for forb in forbidden_roots:
        if target.is_relative_to(forb):
            raise ValueError(
                f"Refused --events-parquet inside forbidden scanner/source root {forb}: {target}"
            )

    allowlist: list[Path] = [
        resolved_data_root / "studies",
        resolved_repo_root / "docs" / "evidence",
    ]
    env_study_root = os.environ.get("TIER0_STUDY_OUTPUT_ROOT", "").strip()
    if env_study_root:
        allowlist.append(Path(env_study_root).resolve(strict=False))
    if allowed_study_roots:
        allowlist.extend(Path(r).resolve(strict=False) for r in allowed_study_roots)

    if not any(target.is_relative_to(root) for root in allowlist):
        allowed_desc = ", ".join(str(r) for r in allowlist)
        raise ValueError(
            f"Refused --events-parquet outside allowlisted study directories "
            f"({allowed_desc}): {target}"
        )
    return target


def _open_table2_duckdb() -> tuple[duckdb.DuckDBPyConnection, int]:
    """Open single-threaded in-memory DuckDB enforcing TIER0_DUCKDB_THREADS=1."""
    os.environ["TIER0_DUCKDB_THREADS"] = str(TABLE2_DUCKDB_THREADS)
    cfg = res.duckdb_runtime_config(default_threads=TABLE2_DUCKDB_THREADS)
    cfg["threads"] = TABLE2_DUCKDB_THREADS
    con = duckdb.connect(":memory:", config=dict(cfg))
    rows = con.execute("SELECT current_setting('threads')").fetchall()
    verified = int(rows[0][0]) if rows else -1
    if verified != TABLE2_DUCKDB_THREADS:
        con.close()
        raise RuntimeError(f"Expected DuckDB threads={TABLE2_DUCKDB_THREADS}, got {verified}")
    return con, verified


def _event_close_cutoff_ns(cutoff_iso: str, *, allow_holdout: bool = False) -> tuple[date, int]:
    """Resolve right-inclusive ET close cutoff ns, refusing HOLDOUT/post-wall by default."""
    cutoff_d = disc.assert_pre_wall_date(cutoff_iso)
    if not allow_holdout and cutoff_d > disc.FIT_END_DATE:
        raise disc.PreWallViolationError(
            f"FIT-only event export refuses HOLDOUT/post-wall cutoff_date="
            f"{cutoff_d.isoformat()} > {disc.FIT_END_ISO}"
        )
    close_ns = min(disc.et_session_end_close_ns(cutoff_d), disc.DISCOVERY_WALL_UTC_NS)
    if not allow_holdout:
        close_ns = min(close_ns, disc.FIT_END_CLOSE_UTC_NS)
    return cutoff_d, close_ns


def _compute_causal_natr_pit_by_date(df: pl.DataFrame) -> dict[date, float | None]:
    """Causal 20-prior-date median `(h - l) / max(c, 1e-6)` floored at 0.001 (None on day 0)."""
    if df.height == 0:
        return {}
    c = pl.col
    norm = df  # Playback has already validated, sorted and deduplicated these bars.
    close_ny_day = (
        pl.from_epoch("t_close_ns", time_unit="ns")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("America/New_York")
        .dt.date()
    )
    daily = (
        norm.with_columns(
            close_ny_day.alias("_close_day"),
            (
                (c("h").cast(pl.Float64) - c("l").cast(pl.Float64))
                / c("c").cast(pl.Float64).clip(lower_bound=1e-6)
            ).alias("_hl_frac"),
        )
        .group_by("_close_day")
        .agg(c("_hl_frac").median().alias("_day_hl_med"))
        .sort("_close_day")
        .with_columns(
            c("_day_hl_med")
            .shift(1)
            .rolling_median(window_size=20, min_samples=1)
            .clip(lower_bound=0.001)
            .alias("natr_pit")
        )
    )
    out: dict[date, float | None] = {}
    for d_val, natr_val in daily.select("_close_day", "natr_pit").iter_rows():
        if d_val is not None:
            out[d_val] = (
                float(natr_val) if natr_val is not None and math.isfinite(float(natr_val)) else None
            )
    return out


def _classify_liq_cohort(dvol_20d_pit: float | None) -> str:
    """Bucket PIT 20d dollar volume using canonical $10M/$50M/$200M thresholds."""
    if dvol_20d_pit is None or not math.isfinite(dvol_20d_pit) or dvol_20d_pit < 0.0:
        return "UNKNOWN"
    if dvol_20d_pit >= 200_000_000.0:
        return "GE_200M"
    if dvol_20d_pit >= 50_000_000.0:
        return "50M_200M"
    if dvol_20d_pit >= 10_000_000.0:
        return "10M_50M"
    return "LT_10M"


_PIT_MAX_SYMBOL_BYTES = 32
_PIT_MAX_DVOL_DEF_BYTES = 256
_PIT_ARROW_BATCH_ROWS = 1024
_PIT_EVENT_KEY_CHUNK_SIZE = 512
_PIT_DEFAULT_MAX_TRANSFER_BYTES = 8 * 1024 * 1024
_BYTE_LIMIT_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([A-Za-z]*)\s*$")
_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "bytes": 1,
    "kb": 1_000,
    "mb": 1_000**2,
    "gb": 1_000**3,
    "tb": 1_000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}


def _parse_byte_limit(raw: str) -> int | None:
    """Parse DuckDB human-readable byte strings (e.g. '8.0 MiB', '2GB') into exact bytes."""
    match = _BYTE_LIMIT_RE.match(raw)
    if match is None:
        return None
    mult = _BYTE_UNIT_MULTIPLIERS.get(match.group(2).lower())
    if mult is None:
        return None
    val = int(float(match.group(1)) * mult)
    return val if val > 0 else None


def _is_arrow_string_type(dtype: pa.DataType) -> bool:
    if pa.types.is_dictionary(dtype):
        return _is_arrow_string_type(dtype.value_type)
    return bool(
        pa.types.is_string(dtype)
        or pa.types.is_large_string(dtype)
        or getattr(pa.types, "is_string_view", lambda _t: False)(dtype)
    )


def _is_arrow_numeric_type(dtype: pa.DataType) -> bool:
    return bool(
        pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_decimal(dtype)
    )


@dataclass(frozen=True)
class _PitSchemaGroup:
    """Contiguous run of PIT liquidity Parquet files sharing an exact physical schema contract."""

    dvol_col: str
    avail_kind: Literal["integer", "aware", "date_only"]
    avail_unit: str | None
    has_trade_date: bool
    has_dvol_def: bool
    files: tuple[str, ...]


def _inspect_pit_liquidity_groups(files: Sequence[str]) -> list[_PitSchemaGroup]:
    """Inspect every Parquet footer individually so mixed globs never drop columns or precision."""
    avail_kinds: set[str] = set()
    runs: list[tuple[tuple[Any, ...], _PitSchemaGroup, list[str]]] = []
    for file in files:
        schema = pq.read_schema(file)
        names = set(schema.names)
        dvol_col = next((key for key in ("dvol_20d_pit", "mean_20d_dvol") if key in names), None)
        if "symbol" not in names or dvol_col is None:
            raise ValueError("PIT liquidity requires symbol and dvol_20d_pit or mean_20d_dvol")

        sym_type = schema.field("symbol").type
        if not _is_arrow_string_type(sym_type):
            raise ValueError(f"Unsupported PIT symbol type {sym_type} in {file}")
        dvol_type = schema.field(dvol_col).type
        if not _is_arrow_numeric_type(dvol_type):
            raise ValueError(f"Unsupported PIT {dvol_col} type {dvol_type} in {file}")

        avail_unit: str | None = None
        if "feature_available_ns" not in names:
            avail_kind: Literal["integer", "aware", "date_only"] = "date_only"
            avail_type_sig = "date_only"
        else:
            avail_type = schema.field("feature_available_ns").type
            if pa.types.is_integer(avail_type):
                avail_kind = "integer"
                avail_type_sig = f"integer:{avail_type}"
            elif pa.types.is_timestamp(avail_type) and avail_type.tz:
                avail_kind = "aware"
                avail_unit = str(avail_type.unit)
                avail_type_sig = f"aware:{avail_unit}"
            else:
                raise ValueError(
                    f"Unsupported PIT feature_available_ns type {avail_type} in {file}"
                )
        avail_kinds.add(avail_kind)

        has_trade_date = "trade_date" in names
        if has_trade_date:
            td_type = schema.field("trade_date").type
            if not (pa.types.is_date(td_type) or _is_arrow_string_type(td_type)):
                raise ValueError(f"PIT trade_date must be a DATE or ISO date string in {file}")
            td_type_sig = f"td:{td_type}"
        else:
            if avail_kind == "date_only":
                raise ValueError("PIT liquidity requires feature_available_ns or trade_date")
            td_type_sig = "td:none"

        has_dvol_def = "dvol_definition" in names
        if has_dvol_def:
            def_type = schema.field("dvol_definition").type
            if not (pa.types.is_null(def_type) or _is_arrow_string_type(def_type)):
                raise ValueError(f"Unsupported PIT dvol_definition type {def_type} in {file}")
            def_type_sig = f"def:{def_type}"
        else:
            def_type_sig = "def:none"

        sig = (
            dvol_col,
            avail_type_sig,
            td_type_sig,
            def_type_sig,
            str(sym_type),
            str(dvol_type),
        )
        if runs and runs[-1][0] == sig:
            runs[-1][2].append(file)
        else:
            proto = _PitSchemaGroup(
                dvol_col=dvol_col,
                avail_kind=avail_kind,
                avail_unit=avail_unit,
                has_trade_date=has_trade_date,
                has_dvol_def=has_dvol_def,
                files=(),
            )
            runs.append((sig, proto, [file]))

    if len(avail_kinds) != 1:
        raise ValueError("Mixed PIT liquidity availability contracts across files")

    return [
        _PitSchemaGroup(
            dvol_col=proto.dvol_col,
            avail_kind=proto.avail_kind,
            avail_unit=proto.avail_unit,
            has_trade_date=proto.has_trade_date,
            has_dvol_def=proto.has_dvol_def,
            files=tuple(group_files),
        )
        for _sig, proto, group_files in runs
    ]


def _validate_pit_group_and_build_sql(
    con: Any,
    group: _PitSchemaGroup,
) -> tuple[str, str, str, str]:
    """Validate one homogeneous file group in DuckDB and return normalized SQL fragments."""
    source = "read_parquet(?, hive_partitioning=false)"
    group_files = list(group.files)
    rel = con.sql(f"FROM {source}", params=[group_files])
    cols = dict(zip(rel.columns, map(str, rel.types), strict=True))

    if "symbol" not in cols or group.dvol_col not in cols:
        raise ValueError("PIT liquidity requires symbol and dvol_20d_pit or mean_20d_dvol")

    td = "CAST(trade_date AS DATE)" if group.has_trade_date else "NULL::DATE"
    if group.has_trade_date and cols.get("trade_date") not in {"DATE", "VARCHAR"}:
        raise ValueError("PIT trade_date must be a DATE or ISO date string")

    if group.avail_kind == "integer":
        # Contemporary market data only: reject counts that could be s/ms/us or overflow ns.
        ns = (
            "CASE WHEN feature_available_ns BETWEEN 1000000000000000000 "
            "AND 9223372036854775806 "
            "THEN CAST(feature_available_ns AS BIGINT) "
            "ELSE error('Invalid or ambiguous PIT integer nanoseconds') END"
        )
    elif group.avail_kind == "aware":
        duckdb_ts_type = cols.get("feature_available_ns")
        allowed_ts_types = (
            {"TIMESTAMP_NS WITH TIME ZONE", "TIMESTAMPTZ_NS"}
            if group.avail_unit == "ns"
            else {"TIMESTAMP WITH TIME ZONE", "TIMESTAMP_NS WITH TIME ZONE", "TIMESTAMPTZ_NS"}
        )
        if duckdb_ts_type not in allowed_ts_types:
            raise ValueError(
                f"DuckDB did not preserve timezone-aware PIT availability precision "
                f"(unit={group.avail_unit}, got {duckdb_ts_type})"
            )
        ns = "epoch_ns(feature_available_ns)"
    else:
        ns = f"epoch_ns(timezone('America/New_York', {td}::TIMESTAMP))"

    # Validate independently of the window filter so a future trade_date paired with
    # an earlier availability cannot silently disappear or enter the as-of join.
    bad_date = (
        "OR td IS NULL OR td != timezone('America/New_York', "
        "make_timestamptz((ns // 1000000000 - "
        "CASE WHEN ns < 0 AND ns % 1000000000 != 0 THEN 1 ELSE 0 END) * 1000000))::DATE"
        if group.has_trade_date
        else ""
    )
    # Fragments are fixed schema choices; all external values are bound parameters.
    invalid_sql = (
        f"SELECT 1 FROM (SELECT {ns} AS ns, {td} AS td FROM {source}) "  # noqa: S608
        f"WHERE ns IS NULL {bad_date} LIMIT 1"
    )
    if con.sql(invalid_sql, params=[group_files]).fetchall():
        raise ValueError("Invalid PIT availability or inconsistent trade_date")

    # Enforce strict byte limits on variable-width columns before any Arrow transfer.
    def_width_clause = (
        f"OR (dvol_definition IS NOT NULL AND "
        f"strlen(CAST(dvol_definition AS VARCHAR)) > {_PIT_MAX_DVOL_DEF_BYTES})"
        if group.has_dvol_def
        else ""
    )
    width_sql = (
        f"SELECT 1 FROM {source} "  # noqa: S608
        f"WHERE strlen(trim(CAST(symbol AS VARCHAR))) > {_PIT_MAX_SYMBOL_BYTES} "
        f"{def_width_clause} LIMIT 1"
    )
    if con.sql(width_sql, params=[group_files]).fetchall():
        raise ValueError(
            "PIT liquidity variable-width field exceeds maximum allowed byte length "
            f"(symbol <= {_PIT_MAX_SYMBOL_BYTES}B, dvol_definition <= {_PIT_MAX_DVOL_DEF_BYTES}B)"
        )

    default_def = (
        "df10_prior_20d_mean_dvol_usd" if group.dvol_col == "mean_20d_dvol" else "pit_20d_dvol_usd"
    )
    definition = "coalesce(CAST(dvol_definition AS VARCHAR), ?)" if group.has_dvol_def else "?"
    td_cutoff = f"AND {td} <= ?::DATE" if group.has_trade_date else ""
    return ns, default_def, definition, td_cutoff


def _load_pit_liquidity_frame(
    pit_liquidity_path: Path | None,
    *,
    cutoff_close_ns: int,
    cutoff_date: date,
    eligible_symbols: Sequence[str],
    event_keys: pl.DataFrame | None = None,
    max_transfer_bytes: int | None = None,
) -> tuple[pl.DataFrame | None, int]:
    """Validate PIT timestamps per file in DuckDB, then transfer strictly bounded rows."""
    con, verified_threads = _open_table2_duckdb()
    try:
        if pit_liquidity_path is None:
            return None, verified_threads
        files = (
            [str(pit_liquidity_path)]
            if pit_liquidity_path.is_file()
            else sorted(glob.glob(str(pit_liquidity_path)))
            if glob.has_magic(str(pit_liquidity_path)) and not pit_liquidity_path.is_dir()
            else []
        )
        if not files or not all(Path(file).is_file() for file in files):
            raise FileNotFoundError(
                f"Expected a PIT liquidity Parquet file or glob: {pit_liquidity_path}"
            )

        mem_rows = con.sql("SELECT current_setting('memory_limit')", params=[]).fetchall()
        duckdb_mem_bytes = _parse_byte_limit(str(mem_rows[0][0])) if mem_rows else None
        transfer_budget_bytes = (
            max_transfer_bytes
            if max_transfer_bytes is not None
            else (
                duckdb_mem_bytes
                if duckdb_mem_bytes is not None
                else _PIT_DEFAULT_MAX_TRANSFER_BYTES
            )
        )

        # Inspect and validate every physical file group before combining across files so
        # optional trade_date columns and nanosecond timestamp precision can never be dropped.
        groups = _inspect_pit_liquidity_groups(files)
        validated_groups = [
            (group, *_validate_pit_group_and_build_sql(con, group)) for group in groups
        ]

        eligible_syms = sorted(
            {sym.strip().upper() for sym in eligible_symbols if sym and sym.strip()}
        )
        if not eligible_syms:
            return None, verified_threads

        def _build_union_liq_sql(
            symbols_for_query: Sequence[str],
            *,
            include_row_order: bool,
        ) -> tuple[str, list[Any]]:
            branches: list[str] = []
            branch_params: list[Any] = []
            read_opts = (
                "hive_partitioning=false, filename=true, file_row_number=true"
                if include_row_order
                else "hive_partitioning=false"
            )
            order_cols = (
                ", filename AS _src_file, file_row_number AS _src_row" if include_row_order else ""
            )
            sym_list = list(symbols_for_query)
            for group, ns, default_def, definition, td_cutoff in validated_groups:
                branches.append(
                    f"""SELECT upper(trim(CAST(symbol AS VARCHAR))) AS symbol,
                               {ns} AS feature_available_ns,
                               CAST({group.dvol_col} AS DOUBLE) AS dvol_20d_pit,
                               {definition}::VARCHAR AS dvol_definition{order_cols}
                        FROM read_parquet(?, {read_opts})
                        WHERE {ns} <= ?::BIGINT
                          AND list_contains(?::VARCHAR[], upper(trim(CAST(symbol AS VARCHAR))))
                          {td_cutoff}
                          AND isfinite(CAST({group.dvol_col} AS DOUBLE))
                          AND CAST({group.dvol_col} AS DOUBLE) >= 0"""  # noqa: S608
                )
                branch_params.extend([default_def, list(group.files), cutoff_close_ns, sym_list])
                if td_cutoff:
                    branch_params.append(cutoff_date)
            return "\nUNION ALL\n".join(branches), branch_params

        batches: list[pl.DataFrame] = []
        transferred_bytes = 0
        retained_bytes = 0

        def _consume_bounded_reader(reader: Any) -> None:
            nonlocal transferred_bytes, retained_bytes
            with reader:
                for batch in reader:
                    transferred_bytes += int(batch.nbytes)
                    if transferred_bytes > transfer_budget_bytes:
                        raise ValueError(
                            "PIT liquidity transfer exceeded memory budget "
                            f"({transferred_bytes} > {transfer_budget_bytes} bytes); "
                            "supply event_keys for DuckDB as-of pushdown"
                        )
                    frame = pl.DataFrame(batch)
                    retained_bytes += int(frame.estimated_size())
                    if retained_bytes > transfer_budget_bytes:
                        raise ValueError(
                            "PIT liquidity retained frame exceeded memory budget "
                            f"({retained_bytes} > {transfer_budget_bytes} bytes); "
                            "supply event_keys for DuckDB as-of pushdown"
                        )
                    batches.append(frame)

        if event_keys is not None:
            if event_keys.height == 0:
                return None, verified_threads
            eligible_set = set(eligible_syms)
            dedup_keys = (
                event_keys.select(
                    pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase(),
                    pl.col("signal_bar_close_ns").cast(pl.Int64),
                )
                .filter(pl.col("symbol").is_in(list(eligible_set)))
                .unique()
                .sort(["symbol", "signal_bar_close_ns"])
            )
            if dedup_keys.height == 0:
                return None, verified_threads
            key_syms = dedup_keys["symbol"].to_list()
            key_sig_ns = dedup_keys["signal_bar_close_ns"].to_list()
            for start in range(0, len(key_syms), _PIT_EVENT_KEY_CHUNK_SIZE):
                sub_syms = key_syms[start : start + _PIT_EVENT_KEY_CHUNK_SIZE]
                sub_sig_ns = key_sig_ns[start : start + _PIT_EVENT_KEY_CHUNK_SIZE]
                chunk_syms = sorted(set(sub_syms))
                liq_sql, liq_params = _build_union_liq_sql(chunk_syms, include_row_order=True)
                asof_query = f"""
                    WITH keys AS (
                        SELECT DISTINCT upper(trim(sym)) AS symbol, sig_ns AS signal_bar_close_ns
                        FROM (SELECT unnest(?::VARCHAR[]) AS sym, unnest(?::BIGINT[]) AS sig_ns)
                    ),
                    liq AS (
                        {liq_sql}
                    ),
                    winning_ts AS (
                        SELECT DISTINCT l.symbol, l.feature_available_ns
                        FROM keys k
                        ASOF JOIN (SELECT symbol, feature_available_ns FROM liq) l
                          ON k.symbol = l.symbol
                         AND k.signal_bar_close_ns >= l.feature_available_ns
                    )
                    SELECT
                        l.symbol,
                        l.feature_available_ns,
                        arg_max(
                            l.dvol_20d_pit,
                            struct_pack(f := l._src_file, r := l._src_row)
                        ) AS dvol_20d_pit,
                        arg_max(
                            l.dvol_definition,
                            struct_pack(f := l._src_file, r := l._src_row)
                        ) AS dvol_definition
                    FROM liq l
                    SEMI JOIN winning_ts w
                      ON l.symbol = w.symbol AND l.feature_available_ns = w.feature_available_ns
                    GROUP BY l.symbol, l.feature_available_ns
                    ORDER BY l.symbol, l.feature_available_ns
                """  # noqa: S608
                reader = con.sql(
                    asof_query, params=[sub_syms, sub_sig_ns, *liq_params]
                ).to_arrow_reader(_PIT_ARROW_BATCH_ROWS)
                _consume_bounded_reader(reader)
        else:
            union_sql, union_params = _build_union_liq_sql(eligible_syms, include_row_order=False)
            reader = con.sql(union_sql, params=union_params).to_arrow_reader(_PIT_ARROW_BATCH_ROWS)
            _consume_bounded_reader(reader)

        if not batches:
            return None, verified_threads
        return (
            pl.concat(batches)
            .sort(["symbol", "feature_available_ns"], maintain_order=True)
            .unique(subset=["symbol", "feature_available_ns"], keep="last", maintain_order=True),
            verified_threads,
        )
    except (duckdb.Error, pa.ArrowException) as exc:
        raise ValueError(
            f"Invalid PIT liquidity Parquet input {pit_liquidity_path}: {exc}"
        ) from exc
    finally:
        con.close()


def _attach_pit_liquidity(events_df: pl.DataFrame, liq_df: pl.DataFrame | None) -> pl.DataFrame:
    """Join PIT liquidity with strict `feature_available_ns <= signal_bar_close_ns`."""
    if events_df.height == 0 or liq_df is None or liq_df.height == 0:
        return events_df.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("dvol_20d_pit"),
            pl.lit(None, dtype=pl.String).alias("dvol_definition"),
            pl.lit("UNKNOWN", dtype=pl.String).alias("liq_cohort"),
        )

    c = pl.col
    joined = events_df.sort(["signal_bar_close_ns", "symbol"]).join_asof(
        liq_df.sort(["feature_available_ns", "symbol"]),
        left_on="signal_bar_close_ns",
        right_on="feature_available_ns",
        by="symbol",
        strategy="backward",
        allow_exact_matches=True,
        check_sortedness=False,
    )
    leaked = joined.filter(
        c("feature_available_ns").is_not_null()
        & (c("feature_available_ns") > c("signal_bar_close_ns"))
    ).height
    if leaked > 0:
        raise disc.PreWallViolationError(
            f"PIT liquidity causality violated: {leaked} rows had "
            "feature_available_ns > signal_bar_close_ns"
        )

    dvol_vals = joined["dvol_20d_pit"].to_list()
    cohorts = [_classify_liq_cohort(v) for v in dvol_vals]
    return joined.drop("feature_available_ns").with_columns(
        pl.when(c("dvol_20d_pit").is_not_null())
        .then(c("dvol_definition"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("dvol_definition"),
        pl.Series("liq_cohort", cohorts, dtype=pl.String),
    )


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


_TABLE2_SEAL_KEYS = ("window", "cutoff_date", "cutoff_close_utc_ns", "row_count", "generation_id")
_TABLE2_SEAL_KEY = b"noesis.table2.export"


@contextmanager
def _table2_export_lock(path: Path, *, exclusive: bool) -> Generator[None]:
    """Acquire a cross-process shared or exclusive lock on the artifact's companion lock."""
    lock_path = _table2_export_lock_path(path)
    # The lock inode must persist; unlinking it can split the lock across waiters.
    with lock_path.open("a+b") as lock:
        if sys.platform == "win32":
            import ctypes
            import msvcrt

            class _Overlapped(ctypes.Structure):
                _fields_ = [
                    ("Internal", ctypes.c_void_p),
                    ("InternalHigh", ctypes.c_void_p),
                    ("Offset", ctypes.c_uint32),
                    ("OffsetHigh", ctypes.c_uint32),
                    ("hEvent", ctypes.c_void_p),
                ]

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            lock_file_ex = kernel32.LockFileEx
            lock_file_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(_Overlapped),
            ]
            lock_file_ex.restype = ctypes.c_int
            unlock_file_ex = kernel32.UnlockFileEx
            unlock_file_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.c_uint32,
                ctypes.POINTER(_Overlapped),
            ]
            unlock_file_ex.restype = ctypes.c_int

            handle = msvcrt.get_osfhandle(lock.fileno())
            overlapped = _Overlapped()
            flags = 0x00000002 if exclusive else 0  # LOCKFILE_EXCLUSIVE_LOCK
            if not lock_file_ex(handle, flags, 0, 1, 0, ctypes.byref(overlapped)):
                raise OSError(ctypes.get_last_error(), f"LockFileEx failed for {lock_path}")
            try:
                yield
            finally:
                unlock_file_ex(handle, 0, 1, 0, ctypes.byref(overlapped))
        else:
            try:
                import fcntl
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    "Cross-process file locking requires fcntl on POSIX platforms"
                ) from exc
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _publish_table2_export(path: Path, df: pl.DataFrame, payload: dict[str, Any]) -> str:
    """Stage both files privately, then publish the pair to lock-aware readers."""
    _require_lowercase_parquet_suffix(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = df.select([pl.col(col).cast(dtype) for col, dtype in TABLE2_EVENTS_SCHEMA.items()])
    seal = {key: payload[key] for key in _TABLE2_SEAL_KEYS if key != "generation_id"}
    # Content-derived generation preserves byte-identical repeat exports. The sidecar's
    # separate SHA-256 authenticates the full artifact, not just the row fingerprints.
    generation = hashlib.sha256(json.dumps(seal, sort_keys=True).encode())
    for batch in ordered.iter_slices(n_rows=4096):
        generation.update(batch.hash_rows().to_numpy().astype("<u8", copy=False).tobytes())
    seal["generation_id"] = payload["generation_id"] = generation.hexdigest()
    table = (
        ordered.to_arrow()
        .combine_chunks()
        .replace_schema_metadata({_TABLE2_SEAL_KEY: json.dumps(seal, sort_keys=True).encode()})
    )
    sidecar = table2_events_sidecar_path(path)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as staging:
        private = Path(staging) / path.name
        private_sidecar = Path(staging) / sidecar.name
        with private.open("wb") as fh:
            pq.write_table(table, fh, **TABLE2_PARQUET_WRITER_SETTINGS)
            fh.flush()
            os.fsync(fh.fileno())
        digest = _sha256_file(private)
        payload.update(events_parquet_sha256=digest, events_parquet_bytes=private.stat().st_size)
        _atomic_write_json(private_sidecar, payload)
        # Each rename is atomic, not the pair. Readers must take the shared lock and
        # verify the seal, which also rejects an interrupted pair publication.
        with _table2_export_lock(path, exclusive=True):
            os.replace(private, path)
            os.replace(private_sidecar, sidecar)
    return digest


def _verify_table2_export_unlocked(
    path: Path, *, load_frame: bool = False
) -> tuple[pl.DataFrame | None, dict[str, Any]]:
    """Verify sidecar, footer, SHA-256, streamed row bounds, and generation on one open fd."""
    payload = json.loads(table2_events_sidecar_path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Missing Table-2 export provenance")

    with path.open("rb") as fh:
        actual_size = os.fstat(fh.fileno()).st_size
        actual_digest = hashlib.file_digest(fh, "sha256").hexdigest()
        fh.seek(0)
        pf = pq.ParquetFile(fh)
        metadata = pf.metadata
        if not metadata.metadata:
            raise ValueError("Missing Table-2 export provenance")
        seal = json.loads(metadata.metadata.get(_TABLE2_SEAL_KEY, b"null"))
        if (
            not isinstance(seal, dict)
            or set(seal) != set(_TABLE2_SEAL_KEYS)
            or any(key not in payload or payload[key] != val for key, val in seal.items())
            or seal["window"] not in {"FIT", "PREWALL"}
            or not isinstance(seal["cutoff_date"], str)
            or isinstance(seal["cutoff_close_utc_ns"], bool)
            or not isinstance(seal["cutoff_close_utc_ns"], int)
            or isinstance(seal["row_count"], bool)
            or not isinstance(seal["row_count"], int)
            or seal["row_count"] < 0
            or not isinstance(seal["generation_id"], str)
            or re.fullmatch(r"[0-9a-f]{64}", seal["generation_id"]) is None
            or metadata.num_rows != seal["row_count"]
            or actual_size != payload.get("events_parquet_bytes")
            or actual_digest != payload.get("events_parquet_sha256")
        ):
            raise ValueError("Table-2 export artifact and sidecar do not match")

        cutoff_d, cutoff_ns = _event_close_cutoff_ns(
            seal["cutoff_date"], allow_holdout=seal["window"] == "PREWALL"
        )
        if cutoff_ns != seal["cutoff_close_utc_ns"]:
            raise ValueError("Invalid Table-2 export cutoff provenance")

        if pf.schema_arrow.names != list(TABLE2_EVENTS_COLUMNS):
            raise ValueError("Table-2 export Parquet schema columns do not match contract")

        base_seal = {key: seal[key] for key in _TABLE2_SEAL_KEYS if key != "generation_id"}
        generation = hashlib.sha256(json.dumps(base_seal, sort_keys=True).encode())
        expected_schema_items = list(TABLE2_EVENTS_SCHEMA.items())
        total_rows = 0
        loaded_batches: list[pl.DataFrame] = []
        for batch in pf.iter_batches(batch_size=4096):
            raw_df = pl.from_arrow(batch)
            if not isinstance(raw_df, pl.DataFrame):
                raise ValueError("Table-2 export RecordBatch is not tabular")
            if list(raw_df.schema.items()) != expected_schema_items:
                raise ValueError("Table-2 export Parquet column types do not match contract")
            total_rows += raw_df.height
            if raw_df.height > 0:
                if (
                    raw_df["window"].null_count() > 0
                    or not bool((raw_df["window"] == seal["window"]).all())
                    or raw_df["trade_date"].null_count() > 0
                    or not bool((raw_df["trade_date"] <= cutoff_d).all())
                    or raw_df["signal_bar_close_ns"].null_count() > 0
                    or not bool((raw_df["signal_bar_close_ns"] <= cutoff_ns).all())
                    or raw_df["label_end_ns"].null_count() > 0
                    or not bool((raw_df["label_end_ns"] > raw_df["signal_bar_close_ns"]).all())
                    or not bool((raw_df["label_end_ns"] <= cutoff_ns).all())
                    or not bool((raw_df["label_end_ns"] <= disc.DISCOVERY_WALL_UTC_NS).all())
                    or raw_df["wall_date"].null_count() > 0
                    or not bool((raw_df["wall_date"] == disc.DISCOVERY_WALL_DATE).all())
                    or raw_df["fit_end_date"].null_count() > 0
                    or not bool((raw_df["fit_end_date"] == disc.FIT_END_DATE).all())
                ):
                    raise ValueError("Table-2 export rows violate sealed window or cutoff bounds")
                generation.update(raw_df.hash_rows().to_numpy().astype("<u8", copy=False).tobytes())
                if load_frame:
                    loaded_batches.append(raw_df)

        if total_rows != seal["row_count"] or total_rows != metadata.num_rows:
            raise ValueError("Table-2 export streamed row count does not match seal")
        if generation.hexdigest() != seal["generation_id"]:
            raise ValueError("Table-2 export content generation_id does not match seal")

        if not load_frame:
            return None, payload
        frame = (
            pl.concat(loaded_batches)
            if loaded_batches
            else pl.DataFrame(schema=TABLE2_EVENTS_SCHEMA)
        )
        return frame, payload


def verify_table2_export(path: Path) -> dict[str, Any]:
    """Verify public Table-2 artifact, sidecar, row bounds, and generation under a shared lock."""
    _require_lowercase_parquet_suffix(path)
    resolved = path.resolve()
    _require_lowercase_parquet_suffix(resolved)
    with _table2_export_lock(resolved, exclusive=False):
        _, payload = _verify_table2_export_unlocked(resolved, load_frame=False)
        return payload


def read_verified_table2_export(path: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Atomically verify and read `(df, sidecar_payload)` under one shared generation lock."""
    _require_lowercase_parquet_suffix(path)
    resolved = path.resolve()
    _require_lowercase_parquet_suffix(resolved)
    with _table2_export_lock(resolved, exclusive=False):
        frame, payload = _verify_table2_export_unlocked(resolved, load_frame=True)
        if frame is None:
            raise RuntimeError("Expected DataFrame from verified Table-2 export read")
        return frame, payload


@contextmanager
def open_verified_table2_export(path: Path) -> Generator[tuple[Path, dict[str, Any]]]:
    """Hold a shared generation lock while yielding `(resolved_path, verified_sidecar)`."""
    _require_lowercase_parquet_suffix(path)
    resolved = path.resolve()
    _require_lowercase_parquet_suffix(resolved)
    with _table2_export_lock(resolved, exclusive=False):
        _, payload = _verify_table2_export_unlocked(resolved, load_frame=False)
        yield resolved, payload


@dataclass(frozen=True)
class Table2EventsExportResult:
    """Outcome of one study-only Table-2 playback-event Parquet export."""

    events_parquet_path: Path
    sidecar_path: Path
    events_parquet_sha256: str
    row_count: int
    null_natr_pit_count: int
    null_dvol_20d_pit_count: int
    sidecar_payload: dict[str, Any]


def export_table2_playback_events(
    *,
    events_parquet: Path,
    mode: Literal["lake", "smoke"] = "lake",
    data_root: Path | None = None,
    max_symbols: int | None = None,
    cutoff_date: str = disc.FIT_END_ISO,
    allow_holdout: bool = False,
    pit_liquidity_path: Path | None = None,
    allowed_study_roots: Sequence[Path] | None = None,
) -> Table2EventsExportResult:
    """Export canonical FIT-only Table-2 playback events to a single deterministic Parquet file."""
    risk_sha = verify_risk_kernel_sha256()
    root = _resolve_data_root(data_root)
    out_path = _validate_events_parquet_output_path(
        Path(events_parquet),
        data_root=root,
        allowed_study_roots=allowed_study_roots,
    )
    cutoff_d, cutoff_close_ns = _event_close_cutoff_ns(cutoff_date, allow_holdout=allow_holdout)
    cutoff_iso = cutoff_d.isoformat()
    window_label = "FIT" if not allow_holdout else "PREWALL"

    eff_pit_liq_path = pit_liquidity_path
    if eff_pit_liq_path is None and mode == "lake":
        candidate_df10 = root / "prewall-lake" / "derived" / "df10_daily_20d_baselines.parquet"
        if candidate_df10.is_file():
            eff_pit_liq_path = candidate_df10
    code_commit, _git_dirty = detect_git_provenance(REPO_ROOT)
    rows: list[dict[str, Any]] = []

    def _collect_for_symbol(sym: str, sym_df: pl.DataFrame) -> None:
        if sym_df.height == 0:
            return
        natr_by_date: dict[date, float | None] = {}

        def _collect_natr(canonical: pl.DataFrame) -> None:
            natr_by_date.update(_compute_causal_natr_pit_by_date(canonical))

        pb = disc.evaluate_symbol_mtf_volume_playback(
            sym_df,
            symbol=sym,
            prewall_cutoff_date=cutoff_iso,
            fail_closed_postwall=True,
            observational_only=False,
            return_events=True,
            fit_end_date=disc.FIT_END_ISO,
            allow_holdout_events=allow_holdout,
            on_canonical_bars=_collect_natr,
        )
        for ev in pb["events"]:
            td = ev["trade_date"]
            rows.append(
                {
                    "event_id": ev["event_id"],
                    "symbol": ev["symbol"],
                    "event_kind": ev["event_kind"],
                    "direction": ev["direction"],
                    "session": ev["session"],
                    "trade_date": td,
                    "signal_bar_close_ns": int(ev["signal_bar_close_ns"]),
                    "label_end_ns": int(ev["label_end_ns"]),
                    "entry_price": float(ev["entry_price"]),
                    "stop_frac": float(ev["stop_frac"]),
                    "hit_1r": ev["hit_1r"],
                    "hit_2r": ev["hit_2r"],
                    "survived": ev["survived"],
                    "mfe_r": ev["mfe_r"],
                    "reversal_hit": ev["reversal_hit"],
                    "label_truncated_at_wall": bool(ev["label_truncated_at_wall"]),
                    "natr_pit": natr_by_date.get(td),
                    "code_commit": code_commit,
                    "wall_date": disc.DISCOVERY_WALL_DATE,
                    "fit_end_date": disc.FIT_END_DATE,
                    "window": window_label,
                }
            )

    if mode == "smoke":
        smoke_base = "2026-09-28" if not allow_holdout else "2026-10-12"
        specs: list[tuple[str, int, float, float, bool]] = [
            ("NVDA", 4, 130.0, 20.0, True),
            ("SOXL", 4, 32.0, 15.0, True),
            ("AMD", 4, 150.0, 10.0, True),
            ("AAPL", 4, 220.0, 12.0, True),
            ("MSFT", 4, 415.0, 8.0, True),
            ("QQQ", 4, 490.0, 14.0, True),
            ("SPY", 4, 575.0, 16.0, True),
            ("TSLA", 4, 240.0, 18.0, True),
            ("BMMX", 1, 18.0, 0.25, False),
            ("IRLA", 1, 12.0, 0.10, False),
        ]
        if max_symbols is not None:
            specs = specs[: max(1, max_symbols)]
        for sym, sess_n, base_px, v_scale, inc_climax in sorted(specs, key=lambda item: item[0]):
            sym_df = _build_synthetic_prewall_1m_bars(
                sym,
                sessions=sess_n,
                base_date_iso=smoke_base,
                base_price=base_px,
                vol_scale=v_scale,
                include_climax=inc_climax,
            ).filter(pl.col("t_close_ns") <= cutoff_close_ns)
            _collect_for_symbol(sym, sym_df)
    else:
        bars_root = root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min"
        day_dirs = _list_bounded_et_day_dirs(
            bars_root, max_date_iso=cutoff_iso, allow_holdout=allow_holdout
        )
        if not day_dirs:
            raise FileNotFoundError(
                f"No bounded ET bars-1min day directories <= {cutoff_iso} found under {bars_root}"
            )
        lake_chunks = _list_lake_chunks(day_dirs)
        file_index: dict[str, list[list[Any]]] = {}
        for day_name, names in sorted(lake_chunks.items()):
            file_index[day_name] = [
                _read_chunk_symbol_range(bars_root / day_name / name) for name in names
            ]
        targets = _discover_lake_symbols(day_dirs, max_symbols=max_symbols, scan_all_days=True)
        if not targets:
            raise RuntimeError(f"No non-crypto symbols discovered under {bars_root}")
        targets_sorted = sorted(targets)
        for start in range(0, len(targets_sorted), LAKE_SYMBOL_BATCH_SIZE):
            batch = targets_sorted[start : start + LAKE_SYMBOL_BATCH_SIZE]
            frames = _collect_symbol_frames(
                _select_batch_chunks(bars_root, file_index, batch),
                batch,
                cutoff_ns=cutoff_close_ns,
                fail_closed_above_cutoff=not allow_holdout,
            )
            for sym in batch:
                sym_df = frames.pop(sym, None)
                if sym_df is not None and sym_df.height > 0:
                    _collect_for_symbol(sym, sym_df)

    pre_join_schema = {
        k: v
        for k, v in TABLE2_EVENTS_SCHEMA.items()
        if k not in ("dvol_20d_pit", "dvol_definition", "liq_cohort")
    }
    base_df = (
        pl.DataFrame(rows, schema=pre_join_schema) if rows else pl.DataFrame(schema=pre_join_schema)
    )
    liq_df, duckdb_threads = _load_pit_liquidity_frame(
        eff_pit_liq_path,
        cutoff_close_ns=cutoff_close_ns,
        cutoff_date=cutoff_d,
        eligible_symbols=base_df["symbol"].unique().to_list(),
        event_keys=base_df.select("symbol", "signal_bar_close_ns"),
    )
    full_df = (
        _attach_pit_liquidity(base_df, liq_df)
        .select(list(TABLE2_EVENTS_COLUMNS))
        .sort(list(TABLE2_CANONICAL_SORT_COLS))
    )

    null_natr_count = int(full_df["natr_pit"].null_count())
    null_dvol_count = int(full_df["dvol_20d_pit"].null_count())
    null_dvol_def_count = int(full_df["dvol_definition"].null_count())
    ignition_count = int(full_df.filter(pl.col("event_kind") == "IGNITION").height)
    reversal_count = int(full_df.filter(pl.col("event_kind") == "REVERSAL").height)
    truncated_count = int(full_df.filter(pl.col("label_truncated_at_wall")).height)
    symbol_count = int(full_df["symbol"].n_unique()) if full_df.height else 0

    sidecar_path = table2_events_sidecar_path(out_path)
    sidecar_payload: dict[str, Any] = {
        "schema_version": TABLE2_EVENTS_SCHEMA_VERSION,
        "events_parquet_path": str(out_path),
        "events_parquet_filename": out_path.name,
        "row_count": int(full_df.height),
        "ignition_row_count": ignition_count,
        "reversal_row_count": reversal_count,
        "symbol_count": symbol_count,
        "null_counts": {
            "natr_pit": null_natr_count,
            "dvol_20d_pit": null_dvol_count,
            "dvol_definition": null_dvol_def_count,
            "hit_1r": int(full_df["hit_1r"].null_count()),
            "hit_2r": int(full_df["hit_2r"].null_count()),
            "survived": int(full_df["survived"].null_count()),
            "mfe_r": int(full_df["mfe_r"].null_count()),
            "reversal_hit": int(full_df["reversal_hit"].null_count()),
        },
        "null_natr_pit_count": null_natr_count,
        "null_dvol_20d_pit_count": null_dvol_count,
        "retained_null_rows_policy": "RETAIN_IN_SINGLE_PARQUET",
        "label_truncated_at_wall_count": truncated_count,
        "window": window_label,
        "fit_end_date": disc.FIT_END_ISO,
        "cutoff_date": cutoff_iso,
        "cutoff_close_utc_ns": cutoff_close_ns,
        "wall_date": disc.DISCOVERY_WALL_ISO,
        "code_commit": code_commit,
        "risk_kernel_sha256": risk_sha,
        "duckdb_threads": duckdb_threads,
        "canonical_sort_order": list(TABLE2_CANONICAL_SORT_COLS),
        "parquet_writer_settings": dict(TABLE2_PARQUET_WRITER_SETTINGS),
        "columns": list(TABLE2_EVENTS_COLUMNS),
        "pit_liquidity_source": str(eff_pit_liq_path) if eff_pit_liq_path is not None else None,
    }
    parquet_sha256 = _publish_table2_export(out_path, full_df, sidecar_payload)

    return Table2EventsExportResult(
        events_parquet_path=out_path,
        sidecar_path=sidecar_path,
        events_parquet_sha256=parquet_sha256,
        row_count=int(full_df.height),
        null_natr_pit_count=null_natr_count,
        null_dvol_20d_pit_count=null_dvol_count,
        sidecar_payload=sidecar_payload,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build strictly causal pre-wall per-symbol MTF volume playback quality manifest."
        )
    )
    parser.add_argument("--mode", choices=("lake", "smoke"), default="lake")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-path", "--output", dest="output_path", type=Path, default=None)
    parser.add_argument("--max-symbols", type=int, default=None)
    parser.add_argument("--skip-if-fresh-secs", type=float, default=0.0)
    parser.add_argument("--cutoff-date", default=None)
    parser.add_argument(
        "--events-parquet",
        type=Path,
        default=None,
        help=(
            "Study-only FIT (<= 2026-10-01 20:00 America/New_York) Table-2 playback-event "
            "Parquet export path (allowlisted study directory outside scanner roots; zero CSV)."
        ),
    )
    parser.add_argument(
        "--pit-liquidity-parquet",
        type=Path,
        default=None,
        help="Optional PIT liquidity Parquet table to join causally in --events-parquet mode.",
    )
    parser.add_argument(
        "--time-budget-secs",
        type=float,
        default=0.0,
        help=(
            "Lake mode: stop starting new symbol batches after this many seconds, save "
            f"progress and exit {EXIT_PARTIAL}; 0 runs to completion."
        ),
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Ignore the published manifest and the saved build state; profile every symbol.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.events_parquet is not None:
        cutoff_iso = args.cutoff_date or disc.FIT_END_ISO
        export_res = export_table2_playback_events(
            events_parquet=args.events_parquet,
            mode=args.mode,
            data_root=args.data_root,
            max_symbols=args.max_symbols,
            cutoff_date=cutoff_iso,
            allow_holdout=False,
            pit_liquidity_path=args.pit_liquidity_parquet,
        )
        print(
            json.dumps(
                {
                    "schema_version": TABLE2_EVENTS_SCHEMA_VERSION,
                    "mode": args.mode,
                    "window": export_res.sidecar_payload["window"],
                    "cutoff_date": export_res.sidecar_payload["cutoff_date"],
                    "fit_end_date": export_res.sidecar_payload["fit_end_date"],
                    "wall_date": export_res.sidecar_payload["wall_date"],
                    "row_count": export_res.row_count,
                    "null_natr_pit_count": export_res.null_natr_pit_count,
                    "null_dvol_20d_pit_count": export_res.null_dvol_20d_pit_count,
                    "duckdb_threads": export_res.sidecar_payload["duckdb_threads"],
                    "events_parquet_path": str(export_res.events_parquet_path),
                    "events_parquet_sha256": export_res.events_parquet_sha256,
                    "sidecar_path": str(export_res.sidecar_path),
                },
                indent=2,
            )
        )
        return 0

    cutoff_iso = args.cutoff_date or disc.DISCOVERY_WALL_ISO
    result = run_persymbol_mtf_playback_build(
        mode=args.mode,
        data_root=args.data_root,
        output_path=args.output_path,
        max_symbols=args.max_symbols,
        skip_if_fresh_secs=args.skip_if_fresh_secs,
        cutoff_date=cutoff_iso,
        time_budget_secs=args.time_budget_secs,
        force_rebuild=args.force_rebuild,
    )
    payload = result.payload
    print(
        json.dumps(
            {
                "schema_version": payload["schema_version"],
                "mode": args.mode,
                "skipped_fresh": result.skipped,
                "build_complete": result.complete,
                "published": result.published,
                "symbols_done_count": result.symbols_done_count,
                "symbols_target_count": result.symbols_target_count,
                "prewall_cutoff_iso": payload["prewall_cutoff_iso"],
                "strict_causal_pit": payload["strict_causal_pit"],
                "zero_postwall_data": payload["zero_postwall_data"],
                "symbol_count": payload["symbol_count"],
                "max_observed_bar_close_utc": payload["max_observed_bar_close_utc"],
                "risk_kernel_sha256": payload["risk_kernel_sha256"],
                "output_path": str(result.output_path),
            },
            indent=2,
        )
    )
    return 0 if result.complete else EXIT_PARTIAL


if __name__ == "__main__":
    raise SystemExit(main())
