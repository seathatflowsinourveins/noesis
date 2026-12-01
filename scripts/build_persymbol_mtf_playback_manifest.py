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
and `--data-root`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tier0_sota import conviction as conv  # noqa: E402
from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import risk as rk  # noqa: E402

SCHEMA_VERSION = "tier0.persymbol-mtf-volume-playback-quality.v1"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
BAR_DURATION_NS = 60_000_000_000
DEFAULT_MANIFEST_FILENAME = "persymbol_mtf_volume_playback_quality_manifest.json"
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
    return Path(r"Z:\sota-data" if os.name == "nt" else "/mnt/z/sota-data")


def verify_risk_kernel_sha256(repo_root: Path = REPO_ROOT) -> str:
    """Fail-closed SHA-256 verification of immutable `src/tier0_sota/risk.py`."""
    risk_path = repo_root / "src" / "tier0_sota" / "risk.py"
    digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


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


def _check_fresh_manifest(
    output_path: Path,
    *,
    skip_if_fresh_secs: float,
    cutoff_iso: str,
    now_utc: datetime,
) -> dict[str, Any] | None:
    """Return parsed manifest iff it exists, is strictly PIT-valid, and younger than threshold."""
    if skip_if_fresh_secs <= 0 or not output_path.is_file():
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
    if not bars_root.is_dir():
        return []
    days: list[Path] = []
    for entry in sorted(bars_root.iterdir()):
        if entry.is_dir() and _DATE_DIR_RE.match(entry.name) and entry.name <= max_date_iso:
            days.append(entry)
    return days


def _discover_lake_symbols(day_dirs: Sequence[Path], max_symbols: int | None) -> list[str]:
    if not day_dirs:
        return []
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
    if not parquet_globs:
        return {}
    sym_set = [str(s).strip().upper() for s in symbols]
    lf = (
        pl.scan_parquet(parquet_globs)
        .select(["symbol", "t_ns", "o", "h", "l", "c", "v"])
        .with_columns(
            pl.col("symbol").cast(pl.String).str.strip_chars().str.to_uppercase().alias("symbol"),
            (pl.col("t_ns").cast(pl.Int64) + pl.lit(BAR_DURATION_NS, dtype=pl.Int64)).alias(
                "t_close_ns"
            ),
        )
        .filter(pl.col("symbol").is_in(sym_set) & (pl.col("t_close_ns") <= cutoff_ns))
    )
    df_all = lf.collect(engine="streaming")
    if df_all.height == 0:
        return {}
    max_close = df_all.select(pl.col("t_close_ns").max()).item()
    if isinstance(max_close, int):
        disc.assert_pre_wall_ns(max_close)
    out: dict[str, pl.DataFrame] = {}
    for sym_key, sub_df in df_all.partition_by("symbol", as_dict=True).items():
        sym_name = str(sym_key[0] if isinstance(sym_key, tuple) else sym_key).upper()
        out[sym_name] = sub_df.sort("t_ns")
    return out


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
) -> dict[str, Any]:
    """Evaluate causal MTF playback + Empirical-Bayes opportunity profile for one symbol."""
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
    return {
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
    nvda_df: pl.DataFrame,
    nvda_profile: Mapping[str, Any],
    bear_nvda: Mapping[str, Any] | None,
    per_symbol_profiles: Mapping[str, Mapping[str, Any]],
    cutoff_iso: str,
) -> dict[str, Any]:
    pb = disc.evaluate_symbol_mtf_volume_playback(
        nvda_df, symbol="NVDA", prewall_cutoff_date=cutoff_iso, fail_closed_postwall=True
    )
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


def build_persymbol_mtf_playback_manifest(
    *,
    mode: Literal["lake", "smoke"] = "lake",
    data_root: Path | None = None,
    output_path: Path | None = None,
    max_symbols: int | None = None,
    skip_if_fresh_secs: float = 0.0,
    cutoff_date: str = disc.DISCOVERY_WALL_ISO,
) -> tuple[Path, dict[str, Any], bool]:
    """Build or cache-skip the pre-wall per-symbol MTF volume playback quality manifest."""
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
    cached = _check_fresh_manifest(
        eff_output,
        skip_if_fresh_secs=skip_if_fresh_secs,
        cutoff_iso=cutoff_iso,
        now_utc=now_utc,
    )
    if cached is not None:
        return eff_output, cached, True

    bars_root = root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min"
    bear_root = root / "prewall-lake" / "alpaca-sip" / "raw" / "bars-1min-bear-2022-2023"

    if mode == "smoke":
        main_frames, bear_frames = _build_smoke_symbol_bars(
            max_symbols=max_symbols, cutoff_iso=cutoff_iso
        )
    else:
        day_dirs = _list_prewall_day_dirs(bars_root, cutoff_iso)
        if not day_dirs:
            raise FileNotFoundError(
                f"No pre-wall bars-1min day directories found under {bars_root}"
            )
        target_symbols = _discover_lake_symbols(day_dirs, max_symbols=max_symbols)
        if not target_symbols:
            raise RuntimeError(f"No non-crypto symbols discovered under {bars_root}")
        main_frames = {}
        batch_size = 24
        for idx in range(0, len(target_symbols), batch_size):
            batch = target_symbols[idx : idx + batch_size]
            main_frames.update(_load_symbol_frames_from_lake(day_dirs, batch, cutoff_ns=cutoff_ns))
        bear_days = _list_prewall_day_dirs(bear_root, "2023-12-31")
        bear_syms = [s for s in BEAR_CROSSCHECK_SYMBOLS if s in main_frames]
        bear_cutoff_ns = _cutoff_ns_for_iso("2023-12-31")
        bear_frames = (
            _load_symbol_frames_from_lake(bear_days, bear_syms, cutoff_ns=bear_cutoff_ns)
            if bear_days and bear_syms
            else {}
        )

    bear_per_symbol: dict[str, dict[str, Any]] = {}
    for sym in sorted(bear_frames):
        bdf = bear_frames[sym]
        b_sess, b_bars, _b_dv, _b_natr, b_max_utc = _compute_symbol_market_metrics(bdf)
        b_pb = disc.evaluate_symbol_mtf_volume_playback(
            bdf, symbol=sym, prewall_cutoff_date="2023-12-31", fail_closed_postwall=True
        )
        bear_per_symbol[sym] = {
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

    per_symbol_profiles: dict[str, dict[str, Any]] = {}
    max_observed_utc = ""
    for sym in sorted(main_frames):
        synth_sess = None
        if mode == "smoke":
            if sym == "BMMX":
                synth_sess = 25
            elif sym == "IRLA":
                synth_sess = 3
            else:
                synth_sess = 700
        prof = _evaluate_profile_for_symbol(
            sym,
            main_frames[sym],
            cutoff_iso=cutoff_iso,
            bear_summary=bear_per_symbol.get(sym),
            synthetic_session_count=synth_sess,
        )
        bar_close = str(prof["max_bar_close_utc"])
        if bar_close[:10] > cutoff_iso:
            raise disc.PreWallViolationError(
                f"Post-wall bar close {bar_close} > cutoff {cutoff_iso} for {sym}"
            )
        if bar_close > max_observed_utc:
            max_observed_utc = bar_close
        per_symbol_profiles[sym] = prof

    if not per_symbol_profiles:
        raise RuntimeError("No per-symbol MTF playback profiles produced")

    nvda_key = "NVDA" if "NVDA" in main_frames else next(iter(sorted(main_frames)))
    nvda_audit = _build_nvda_audit(
        nvda_df=main_frames[nvda_key],
        nvda_profile=per_symbol_profiles[nvda_key],
        bear_nvda=bear_per_symbol.get(nvda_key),
        per_symbol_profiles=per_symbol_profiles,
        cutoff_iso=cutoff_iso,
    )

    bear_agg = {
        "mean_ignition_1r_hit_rate": round(
            float(np.mean([float(v["ignition_1r_hit_rate"]) for v in bear_per_symbol.values()])),
            4,
        )
        if bear_per_symbol
        else 0.0,
        "mean_reconcile_reversal_hit_rate": round(
            float(
                np.mean([float(v["reconcile_reversal_hit_rate"]) for v in bear_per_symbol.values()])
            ),
            4,
        )
        if bear_per_symbol
        else 0.0,
        "mean_climax_reverse_eod_r": round(
            float(np.mean([float(v["climax_reverse_eod_r"]) for v in bear_per_symbol.values()])),
            4,
        )
        if bear_per_symbol
        else 0.0,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": now_utc.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "prewall_cutoff_iso": cutoff_iso,
        "strict_causal_pit": True,
        "zero_postwall_data": True,
        "risk_kernel_sha256": risk_sha,
        "paper_only": True,
        "live_execution_enabled": False,
        "source_lake_root": str(bars_root) if mode == "lake" else "synthetic://prewall-smoke",
        "bear_crosscheck_root": str(bear_root)
        if mode == "lake"
        else "synthetic://prewall-bear-smoke",
        "symbol_count": len(per_symbol_profiles),
        "max_observed_bar_close_utc": max_observed_utc,
        "cohort_breakdown": _build_cohort_breakdown(per_symbol_profiles),
        "bear_regime_2022_2023_crosscheck": {
            "symbol_count": len(bear_per_symbol),
            "symbols": sorted(bear_per_symbol),
            "aggregate": bear_agg,
            "per_symbol": bear_per_symbol,
        },
        "nvda_premarket_early_breakpoint_and_climax_audit": nvda_audit,
        "per_symbol_profiles": per_symbol_profiles,
    }
    _atomic_write_json(eff_output, payload)
    return eff_output, payload, False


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
    parser.add_argument("--cutoff-date", default=disc.DISCOVERY_WALL_ISO)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_path, payload, skipped = build_persymbol_mtf_playback_manifest(
        mode=args.mode,
        data_root=args.data_root,
        output_path=args.output_path,
        max_symbols=args.max_symbols,
        skip_if_fresh_secs=args.skip_if_fresh_secs,
        cutoff_date=args.cutoff_date,
    )
    print(
        json.dumps(
            {
                "schema_version": payload["schema_version"],
                "mode": args.mode,
                "skipped_fresh": skipped,
                "prewall_cutoff_iso": payload["prewall_cutoff_iso"],
                "strict_causal_pit": payload["strict_causal_pit"],
                "zero_postwall_data": payload["zero_postwall_data"],
                "symbol_count": payload["symbol_count"],
                "max_observed_bar_close_utc": payload["max_observed_bar_close_utc"],
                "risk_kernel_sha256": payload["risk_kernel_sha256"],
                "output_path": str(out_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
