#!/usr/bin/env python3
"""Pre-Wall (<= 2026-10-15) H110 Payoff-Asymmetry & Sim-to-Paper Parity 6-Gate Study.

Preregistered in `evals/prewall_h110_payoff_parity_prereg.json`:
1. Runs apples-to-apples NautilusTrader v2 `BacktestNode` streaming comparison on a pre-wall
   `ParquetDataCatalog` comparing `default_tight` + `MARKET` (baseline `+$61.33` / `-$224.90`)
   against `breathing_compound` (+1.5R/+3.0R/+5.0R) + `COLLARED_LIMIT_OTO` (`OrderEmulator`)
   and emits the unmodified official `nautilus_trader.analysis.tearsheet.create_tearsheet` HTML.
2. Evaluates all 12 preregistered arms across independent `LONG` and `SHORT` (incl. `SOXS`/`SQQQ`
   inverse hedges) legs on strictly causal Tuning (`2024-06-03..2025-10-31`) and untouched
   Holdout (`2025-11-11..2026-10-15`, `<= 2026-10-15`), targeting `>= 48` trades/leg for full
   `skfolio` `8/3` 21-path CPCV.
3. Evaluates real pre-wall `published-orb` L1 queue markout via Rust `hftbacktest`
   (`RiskAdverseQueueModel` primary + `PowerProbQueueModel(n=2)` sensitivity, zero synthetic L1).
4. Delegates all 6 gates to canonical `tier0_sota.research` with zero gate relaxation, logs to
   `MLflow :5000`, appends exact `+12` arms to `prewall_trial_ledger.jsonl` ONLY when
   `--write-ledger` is set on live runs, and writes `prewall_h110_falsification_dossier.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from datetime import time as dt_time
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from nautilus_trader.persistence import ParquetDataCatalog

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.resolve_tailnet_host import (  # noqa: E402
    resolve_mlflow_tracking_uri,
    resolve_tearsheets_base_url,
)
from scripts.run_sim_backtest_tearsheet_suite import (  # noqa: E402
    PREWALL_BASKET_BENCHMARKS,
    PREWALL_BASKET_TRADED,
    build_causal_multi_session_signals,
)

from tier0_sota import discovery as disc  # noqa: E402
from tier0_sota import engine as eng  # noqa: E402
from tier0_sota import provenance as prov  # noqa: E402
from tier0_sota import research as res  # noqa: E402

ET_TZ = ZoneInfo("America/New_York")
RISK_KERNEL_PATH = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
SCHEMA_VERSION = "tier0.prewall-h110-falsification-dossier.v1"
PREWALL_CUTOFF_ISO = disc.MAX_PREWALL_DATE.isoformat()

DEFAULT_PREREG_PATH = REPO_ROOT / "evals" / "prewall_h110_payoff_parity_prereg.json"
DEFAULT_LAKE_ROOT = disc.DEFAULT_MARKET_DATA_ROOT
DEFAULT_CATALOG_DIR = disc.DEFAULT_DATA_ROOT / "nautilus-catalog"
DEFAULT_FULL_CATALOG_DIR = disc.DEFAULT_DATA_ROOT / "nautilus-catalog-full-prewall"
DEFAULT_DOSSIER_PATH = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "prewall_h110_falsification_dossier.json"
)
DEFAULT_LEDGER_PATH = disc.DEFAULT_DATA_ROOT / "manifests" / "prewall_trial_ledger.jsonl"
DEFAULT_TEARSHEET_PATH = (
    disc.DEFAULT_DATA_ROOT / "manifests" / "tearsheets" / "nautilus_prewall_h110_tearsheet.html"
)
DEFAULT_MLFLOW_URI = resolve_mlflow_tracking_uri()
DEFAULT_MLFLOW_EXPERIMENT = "tier0-sota-h110-falsification"

PRIORITY_LEADERS: tuple[str, ...] = (
    "NVDA",
    "AMD",
    "TSLA",
    "PLTR",
    "SMCI",
    "ROKU",
    "DELL",
    "ASTS",
    "MRVL",
    "APP",
    "MU",
    "ARM",
    "HOOD",
    "AVGO",
    "INTC",
    "META",
    "COIN",
    "AMZN",
    "MSFT",
    "MSTR",
)
INVERSE_CRASH_HEDGES: tuple[str, ...] = ("SOXS", "SQQQ")
REGIME_BENCHMARKS: tuple[str, ...] = ("SPY", "QQQ", "SOXX")


def verify_risk_kernel_sha256() -> str:
    """Fail-closed SHA-256 verification of immutable src/tier0_sota/risk.py."""
    digest = hashlib.sha256(RISK_KERNEL_PATH.read_bytes()).hexdigest()
    if digest != EXPECTED_RISK_SHA256:
        raise RuntimeError(
            f"Immutable risk.py SHA-256 mismatch: expected {EXPECTED_RISK_SHA256}, got {digest}"
        )
    return digest


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 6) if math.isfinite(obj) else None
    if isinstance(obj, Decimal):
        return float(obj)
    return obj


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(_sanitize_json(dict(payload)), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _session_rth_bounds_ns(trade_date_iso: str) -> tuple[int, int]:
    d = date.fromisoformat(trade_date_iso)
    open_dt = datetime.combine(d, dt_time(9, 30), tzinfo=ET_TZ)
    close_dt = datetime.combine(d, dt_time(16, 0), tzinfo=ET_TZ)
    return int(open_dt.timestamp() * 1_000_000_000), int(close_dt.timestamp() * 1_000_000_000)


def _select_stratified(items: Sequence[str], target: int) -> list[str]:
    if not items or target <= 0:
        return []
    if len(items) <= target:
        return list(items)
    idx = np.linspace(0, len(items) - 1, num=target, dtype=int)
    seen: set[int] = set()
    out: list[str] = []
    for i in idx.tolist():
        if i not in seen:
            seen.add(i)
            out.append(items[i])
    return out


def load_preregistration(path: Path = DEFAULT_PREREG_PATH) -> tuple[dict[str, Any], str]:
    """Load H110 preregistration JSON and fail closed on cutoff, paper-only, or arm-count rules."""
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    cutoff = str(doc.get("prewall_cutoff_iso", ""))
    disc.assert_pre_wall_date(cutoff)
    if doc.get("paper_only") is not True or doc.get("live_execution_enabled") is not False:
        raise ValueError("H110 preregistration failed paper_only / live_execution_enabled check")
    arms = doc.get("candidate_arms")
    if not isinstance(arms, list) or not (1 <= len(arms) <= 12):
        raise ValueError(
            "H110 preregistration must declare between 1 and 12 bounded candidate_arms"
        )
    return doc, sha


def read_prior_ledger_cumulative_k(ledger_path: Path, floor_k: int) -> int:
    """Read cumulative counted K from prewall_trial_ledger.jsonl without undercounting."""
    if not ledger_path.is_file():
        return floor_k
    k_freeze = 0
    k_counted_sum = 0
    k_post_freeze = 0
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        txt = line.strip()
        if not txt:
            continue
        try:
            rec = json.loads(txt)
        except json.JSONDecodeError:
            continue
        if rec.get("K_counted_at_freeze") is not None:
            k_freeze = max(k_freeze, int(rec["K_counted_at_freeze"]))
        if rec.get("counted_in_K") is True:
            ev = int(rec.get("trials_evaluated") or rec.get("n_trials_added") or 0)
            k_counted_sum += ev
            if rec.get("is_trial") is True:
                k_post_freeze += ev
    return max(floor_k, k_counted_sum, k_freeze + k_post_freeze)


def _append_trial_ledger(
    ledger_path: Path,
    *,
    study_id: str,
    hypothesis_id: str,
    prereg_path: Path,
    prereg_sha256: str,
    arms_evaluated: int,
    prior_k: int,
    selected_arm_id: str,
    verdict: Mapping[str, Any],
    mlflow_run_id: str | None,
) -> dict[str, Any]:
    """Append an audited H110 trial increment to prewall_trial_ledger.jsonl (live runs only)."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "row_type": "TRIAL",
        "study_id": study_id,
        "hypothesis_id": hypothesis_id,
        "is_trial": True,
        "counted_in_K": True,
        "registered_hypothesis": True,
        "objective_kind": "RETURN",
        "trials_evaluated": int(arms_evaluated),
        "prior_cumulative_K": int(prior_k),
        "cumulative_K_after": int(prior_k + arms_evaluated),
        "headline_arm": selected_arm_id,
        "prereg_path": str(prereg_path),
        "prereg_sha256": prereg_sha256,
        "risk_kernel_sha256": EXPECTED_RISK_SHA256,
        "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
        "mlflow_run_id": mlflow_run_id,
        "verdict": str(verdict.get("overall_verdict", "DISCARD")),
        "per_leg_verdict": {
            "LONG": verdict.get("long_verdict"),
            "SHORT": verdict.get("short_verdict"),
            "COMBINED": verdict.get("combined_verdict"),
        },
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }
    with ledger_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")
    return {"appended": True, "ledger_path": str(ledger_path), "record": record}


def build_h110_causal_signals(
    bars_df: pl.DataFrame,
    *,
    mean_20d_vol: float,
    macro_regime_by_close_ns: Mapping[int, int],
    leg: str,
    arm: Mapping[str, Any],
    regsho_restricted: bool = False,
    is_inverse_hedge: bool = False,
) -> dict[int, int]:
    """Generate strictly causal bar-close (`t_ns + 60s`) signals for one symbol-day."""
    if bars_df.is_empty() or leg not in ("LONG", "SHORT"):
        return {}
    if leg == "SHORT" and regsho_restricted and not is_inverse_hedge:
        return {}

    sdf = bars_df.sort("t_ns")
    min_rvol = float(arm.get("min_rvol", 1.8))
    min_move_pct = float(arm.get("min_move_pct", 1.2))
    signal_mode = str(arm.get("signal_mode", "ignition_rvol_1p8"))

    rth_open_px: float | None = None
    cum_vol = 0.0
    cum_tpv = 0.0
    orh_5m = 0.0
    orl_5m = float("inf")
    prev_high = 0.0
    prev_low = float("inf")
    prev_close = 0.0
    tr_hist: list[float] = []
    signals: dict[int, int] = {}
    rth_idx = 0
    latest_regime = 0
    sorted_reg_ts = sorted(macro_regime_by_close_ns)
    reg_ptr = 0

    for row in sdf.select(["t_ns", "o", "h", "l", "c", "v"]).iter_rows():
        t_ns = int(row[0])
        o_f, h_f, l_f, c_f, v_f = (
            float(row[1]),
            float(row[2]),
            float(row[3]),
            float(row[4]),
            float(row[5]),
        )
        if o_f <= 0.0 or c_f <= 0.0:
            continue
        t_close_ns = t_ns + disc.BAR_DURATION_NS
        while reg_ptr < len(sorted_reg_ts) and sorted_reg_ts[reg_ptr] <= t_close_ns:
            latest_regime = int(macro_regime_by_close_ns[sorted_reg_ts[reg_ptr]])
            reg_ptr += 1

        sess = eng.classify_us_equity_session_et(t_ns)
        if sess != "RTH":
            prev_close = c_f
            continue

        rth_idx += 1
        if rth_open_px is None:
            rth_open_px = o_f
        tp = (h_f + l_f + c_f) / 3.0
        cum_vol += v_f
        cum_tpv += tp * v_f
        vwap = (cum_tpv / cum_vol) if cum_vol > 0.0 else c_f

        tr = (
            max(h_f - l_f, abs(h_f - prev_close), abs(l_f - prev_close))
            if prev_close > 0
            else (h_f - l_f)
        )
        tr_hist.append(tr)
        if len(tr_hist) > 14:
            tr_hist.pop(0)
        atr = sum(tr_hist) / max(1, len(tr_hist))

        if rth_idx <= 5:
            orh_5m = max(orh_5m, h_f)
            orl_5m = min(orl_5m, l_f)
            prev_high, prev_low, prev_close = h_f, l_f, c_f
            continue

        # Only trigger within prime RTH liquidity window (minutes 6..320), max 1 entry/symbol-day.
        if signals or rth_idx > 320:
            prev_high, prev_low, prev_close = h_f, l_f, c_f
            continue

        expected_cum_vol = max(1.0, mean_20d_vol * (rth_idx / 390.0))
        rvol = cum_vol / expected_cum_vol
        move_pct = ((c_f / rth_open_px) - 1.0) * 100.0 if rth_open_px > 0.0 else 0.0
        ext_above_vwap = (h_f - vwap) / max(atr, 1e-6)

        if leg == "LONG":
            if is_inverse_hedge:
                prev_high, prev_low, prev_close = h_f, l_f, c_f
                continue
            regime_ok = (
                latest_regime >= 0
                if signal_mode != "climax_reversal_regime_aligned"
                else latest_regime >= -1
            )
            if signal_mode == "ignition_rvol_2p2_vwap":
                trig = (
                    regime_ok
                    and rvol >= min_rvol
                    and move_pct >= min_move_pct
                    and c_f > orh_5m
                    and c_f > vwap
                    and c_f > o_f
                )
            elif signal_mode == "climax_reversal_regime_aligned":
                # Oversold flush reclaim above prior high & VWAP or clean ORH ignition
                trig = (
                    regime_ok
                    and rvol >= min_rvol
                    and (
                        (c_f > orh_5m and move_pct >= min_move_pct)
                        or (l_f < vwap - 1.2 * atr and c_f > prev_high and c_f > o_f)
                    )
                )
            else:
                trig = (
                    regime_ok
                    and rvol >= min_rvol
                    and move_pct >= min_move_pct
                    and c_f > orh_5m
                    and c_f > vwap
                )
            if trig:
                signals[t_close_ns] = 1
        else:
            # SHORT leg: inverse ETF hedges (BUY SOXS/SQQQ when regime <= 0) OR direct ETB short
            if is_inverse_hedge:
                if (
                    latest_regime <= 0
                    and rvol >= max(1.2, min_rvol * 0.75)
                    and c_f > orh_5m
                    and c_f > vwap
                ):
                    signals[t_close_ns] = 1
            else:
                crash_short = (
                    latest_regime == -1
                    and rvol >= max(1.3, min_rvol * 0.85)
                    and move_pct <= -min_move_pct * 0.85
                    and c_f < orl_5m
                    and c_f < vwap
                )
                climax_peak_short = (
                    latest_regime <= 0
                    and rvol >= min_rvol
                    and ext_above_vwap
                    >= (1.2 if signal_mode == "climax_reversal_regime_aligned" else 1.5)
                    and c_f < prev_low
                    and c_f < o_f
                )
                vwap_fail_short = (
                    signal_mode != "ignition_rvol_2p2_vwap"
                    and latest_regime <= 0
                    and rvol >= max(1.4, min_rvol * 0.85)
                    and move_pct <= -min_move_pct
                    and c_f < orl_5m
                    and c_f < vwap
                    and c_f < o_f
                )
                if crash_short or climax_peak_short or vwap_fail_short:
                    signals[t_close_ns] = -1

        prev_high, prev_low, prev_close = h_f, l_f, c_f

    return signals


def _load_symbol_day_bundles(
    lake_root: Path,
    *,
    dates: Sequence[str],
    symbols: Sequence[str],
    max_bundles: int,
) -> list[dict[str, Any]]:
    """Load real pre-wall 1m bar bundles + causal SPY/QQQ/SOXX regime + PIT Reg SHO flag."""
    for d in dates:
        disc.assert_pre_wall_date(d)

    df10_pq = lake_root / "derived" / "df10_daily_20d_baselines.parquet"
    df6_pq = lake_root / "derived" / "df6_regsho_threshold_pit.parquet"
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"

    regsho_set: set[tuple[str, str]] = set()
    if df6_pq.is_file():
        df6 = (
            pl.scan_parquet(str(df6_pq))
            .filter(pl.col("effective_trade_date").is_in(list(dates)))
            .select(["effective_trade_date", "symbol"])
            .collect()
        )
        regsho_set = {(str(td), str(sym).upper()) for td, sym in df6.iter_rows()}

    target_syms = sorted(set(symbols) | set(INVERSE_CRASH_HEDGES))
    base_by_date: dict[str, list[tuple[str, float, float]]] = {}
    if df10_pq.is_file():
        base_df = (
            pl.scan_parquet(str(df10_pq))
            .filter(
                pl.col("trade_date").is_in(list(dates))
                & pl.col("symbol").is_in(target_syms)
                & (pl.col("raw_open") >= 10.0)
                & (pl.col("mean_20d_dvol") >= 5_000_000.0)
                & (pl.col("prior_sessions_count") >= 20)
            )
            .select(["trade_date", "symbol", "raw_open", "prev_raw_close", "mean_20d_vol"])
            .collect()
        )
        for td, sym, op, prev_close, m20v in base_df.iter_rows():
            gap = abs((float(op) / max(float(prev_close or op), 1e-6)) - 1.0)
            base_by_date.setdefault(str(td), []).append((str(sym), float(m20v), gap))

    bundles: list[dict[str, Any]] = []
    per_day_cap = max(6, math.ceil(max_bundles / max(1, len(dates))))

    for td in dates:
        day_dir = bars_root / td
        if not day_dir.is_dir():
            continue
        cands = sorted(base_by_date.get(td, []), key=lambda x: x[2], reverse=True)
        inv_cands = [c for c in cands if c[0] in INVERSE_CRASH_HEDGES][:2]
        eq_cands = [c for c in cands if c[0] not in INVERSE_CRASH_HEDGES][
            : max(4, per_day_cap - len(inv_cands))
        ]
        chosen = eq_cands + inv_cands
        if not chosen:
            continue
        rth_open_ns, rth_close_ns = _session_rth_bounds_ns(td)
        needed_syms = sorted({c[0] for c in chosen} | set(REGIME_BENCHMARKS))
        day_bars = (
            pl.scan_parquet(str(day_dir / "*.parquet"))
            .filter(
                pl.col("symbol").is_in(needed_syms)
                & (pl.col("t_ns") >= rth_open_ns)
                & (pl.col("t_ns") < rth_close_ns)
            )
            .select(["symbol", "t_ns", "o", "h", "l", "c", "v"])
            .sort(["symbol", "t_ns"])
            .collect()
        )
        if day_bars.is_empty():
            continue
        bm_bars = day_bars.filter(pl.col("symbol").is_in(list(REGIME_BENCHMARKS)))
        regime_map: dict[int, int] = (
            disc.compute_causal_market_regime(bm_bars) if bm_bars.height >= 15 else {}
        )
        for sym, m20v, _gap in chosen:
            s_bars = day_bars.filter(pl.col("symbol") == sym)
            if s_bars.height < 60:
                continue
            bundles.append(
                {
                    "trade_date": td,
                    "symbol": sym,
                    "mean_20d_vol": m20v,
                    "bars_df": s_bars,
                    "regime_map": regime_map,
                    "regsho_restricted": (td, sym) in regsho_set,
                    "is_inverse_hedge": sym in INVERSE_CRASH_HEDGES,
                }
            )
            if len(bundles) >= max_bundles:
                return bundles
    return bundles


def _build_synthetic_dry_run_bundles(dates: Sequence[str], *, seed: int) -> list[dict[str, Any]]:
    """Deterministic pre-wall synthetic bundles strictly for fast offline `--dry-run` CI tests."""
    rng = np.random.default_rng(seed)
    bundles: list[dict[str, Any]] = []
    for d_idx, td in enumerate(dates):
        rth_open_ns, _ = _session_rth_bounds_ns(td)
        for sym_idx, sym in enumerate(("NVDA", "AMD", "SMCI", "SOXS")):
            is_inv = sym == "SOXS"
            up_day = (d_idx + sym_idx) % 2 == 0
            px = 100.0 + sym_idx * 15.0
            rows: list[dict[str, Any]] = []
            regime_map: dict[int, int] = {}
            for m in range(90):
                t_ns = rth_open_ns + m * disc.BAR_DURATION_NS
                if m < 5:
                    step = float(rng.normal(0.0, 0.05))
                    vol = 20_000.0
                elif m == 10:
                    step = 2.4 if (up_day or is_inv) else -2.4
                    vol = 250_000.0
                else:
                    drift = 0.08 if (up_day or is_inv) else -0.08
                    step = drift + float(rng.normal(0.0, 0.18))
                    vol = 30_000.0
                o_px = max(12.0, px)
                c_px = max(12.0, o_px + step)
                h_px = max(o_px, c_px) + 0.12
                l_px = max(11.5, min(o_px, c_px) - 0.12)
                px = c_px
                rows.append(
                    {
                        "symbol": sym,
                        "t_ns": t_ns,
                        "o": o_px,
                        "h": h_px,
                        "l": l_px,
                        "c": c_px,
                        "v": vol,
                    }
                )
                regime_map[t_ns + disc.BAR_DURATION_NS] = 1 if up_day else -1
            bundles.append(
                {
                    "trade_date": td,
                    "symbol": sym,
                    "mean_20d_vol": 2_500_000.0,
                    "bars_df": pl.DataFrame(rows),
                    "regime_map": regime_map,
                    "regsho_restricted": False,
                    "is_inverse_hedge": is_inv,
                }
            )
    return bundles


def _run_arm_on_bundles(
    bundles: Sequence[Mapping[str, Any]],
    *,
    arm: Mapping[str, Any],
    leg: str,
    cost_bps_per_side: Decimal,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Replay one leg of an H110 arm across symbol-day bundles on NautilusTrader v2."""
    rets: list[float] = []
    stats = {
        "bundles_triggered": 0,
        "orders_total": 0,
        "fills_total": 0,
        "stops_attached": 0,
        "trailing_ratchets": 0,
        "rth_limit_oto_entries": 0,
        "oto_emulated_stops": 0,
        "max_lock_tier": 0,
    }
    rth_mode = str(arm.get("rth_entry_mode", "MARKET"))
    emulate_stop = bool(arm.get("emulate_oto_stop", False))
    r_preset = str(arm.get("r_lock_preset", "default_tight"))
    half_r = bool(arm.get("enable_half_r_micro_lock", True))
    floor_mult = Decimal(str(arm.get("min_trail_floor_mult", "1.0")))

    for b in bundles:
        sigs = build_h110_causal_signals(
            b["bars_df"],
            mean_20d_vol=float(b["mean_20d_vol"]),
            macro_regime_by_close_ns=b["regime_map"],
            leg=leg,
            arm=arm,
            regsho_restricted=bool(b["regsho_restricted"]),
            is_inverse_hedge=bool(b["is_inverse_hedge"]),
        )
        if not sigs:
            continue
        bt = eng.run_nautilus_signal_backtest(
            b["bars_df"],
            sigs,
            cost_bps_per_side=cost_bps_per_side,
            venue_profile="ALPACA_PAPER_1000",
            enable_24x5_trailing=True,
            auto_reverse=False,
            auto_reentry=False,
            enable_native_5m_bars=False,
            rth_entry_mode=rth_mode,
            emulate_oto_stop=emulate_stop,
            r_lock_preset=r_preset,
            enable_half_r_micro_lock=half_r,
            min_trail_floor_mult=floor_mult,
            mark_open_positions_at_eof=True,
            enable_default_sim_modules=True,
        )
        stats["bundles_triggered"] += 1
        stats["orders_total"] += bt.orders_total
        stats["fills_total"] += bt.fills_total
        stats["stops_attached"] += bt.stops_attached
        stats["trailing_ratchets"] += bt.trailing_ratchets
        stats["rth_limit_oto_entries"] += bt.rth_limit_oto_entries
        stats["oto_emulated_stops"] += bt.oto_emulated_stops
        stats["max_lock_tier"] = max(stats["max_lock_tier"], bt.max_lock_tier)
        rets.extend(bt.trade_returns)

    return np.asarray(rets, dtype=float), stats


def _evaluate_real_l1_overlap_gate(
    lake_root: Path,
    *,
    start_date: str,
    end_date: str,
    max_slices: int = 36,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run real Rust hftbacktest RiskAdverseQueueModel + PowerProbQueueModel on published-orb L1."""
    disc.assert_pre_wall_date(end_date)
    q_root = lake_root / "published-orb" / "quotes"
    t_root = lake_root / "published-orb" / "trades"
    slices: list[tuple[str, pl.DataFrame, pl.DataFrame]] = []
    if q_root.is_dir() and t_root.is_dir():
        syms = sorted(
            [s for s in PRIORITY_LEADERS if (q_root / s).is_dir() and (t_root / s).is_dir()]
            + [
                p.name
                for p in q_root.iterdir()
                if p.is_dir() and p.name not in set(PRIORITY_LEADERS) and (t_root / p.name).is_dir()
            ]
        )
        for sym in syms:
            if len(slices) >= max_slices:
                break
            q_dir = q_root / sym
            t_dir = t_root / sym
            common = sorted(
                {p.name for p in q_dir.glob("*.parquet")}
                & {p.name for p in t_dir.glob("*.parquet")}
            )
            per_sym = 0
            for fname in reversed(common):
                if len(slices) >= max_slices or per_sym >= 3:
                    break
                td = fname[:10]
                if not (start_date <= td <= end_date):
                    continue
                try:
                    disc.assert_pre_wall_date(td)
                except ValueError:
                    continue
                qdf = (
                    pl.scan_parquet(q_dir / fname)
                    .select(["t_ns", "bp", "bs", "ap", "as"])
                    .filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
                    .head(6000)
                    .collect()
                )
                tdf = (
                    pl.scan_parquet(t_dir / fname)
                    .select(["t_ns", "p", "s"])
                    .filter(pl.col("t_ns") <= disc.DISCOVERY_WALL_UTC_NS)
                    .head(2500)
                    .collect()
                )
                if qdf.height >= 15 and tdf.height >= 8:
                    slices.append((sym, qdf, tdf))
                    per_sym += 1

    if not slices:
        empty_leg = {
            "queue_model": "RiskAdverseQueueModel",
            "data_source": "prewall_lake_orb_l1",
            "n_slices_evaluated": 0,
            "passive_orders_submitted": 0,
            "passive_filled": 0,
            "passive_fills": 0,
            "fill_rate": 0.0,
            "mean_markout_bps": None,
            "median_markout_bps": None,
            "markout_bps": None,
            "markout_floor_bps": -20.0,
            "gate_1_passed": False,
        }
        return (
            {
                "status": "NO_L1_SLICES",
                "synthetic_l1_used": False,
                "LONG": empty_leg,
                "SHORT": empty_leg,
                "COMBINED": empty_leg,
            },
            {"LONG": empty_leg, "SHORT": empty_leg, "COMBINED": empty_leg},
        )

    buy_rep = res.evaluate_hftbacktest_multi_order_markout(
        slices=slices, side="BUY", include_prob_queue_sensitivity=True
    )
    sell_rep = res.evaluate_hftbacktest_multi_order_markout(
        slices=slices, side="SELL", include_prob_queue_sensitivity=True
    )

    def _fmt_leg(rep: Mapping[str, Any], *, expected_side: str) -> dict[str, Any]:
        exp: Any = "BUY" if expected_side == "BUY" else "SELL"
        g1_floor, _ = res._evaluate_l1_gate1(
            rep, min_l1_fills=res.MIN_CPCV_SAMPLES, expected_side=exp, require_side=True
        )
        g1_elig, g1_elig_reason = res.verify_gate1_fixed_horizon_eligibility(rep)
        g1 = bool(g1_floor and g1_elig)
        raw_fills = rep.get("passive_fills", 0)
        fills = (
            int(raw_fills)
            if isinstance(raw_fills, int) and not isinstance(raw_fills, bool) and raw_fills >= 0
            else 0
        )
        mk = rep.get("mean_markout_bps")
        mk_clean = (
            float(mk)
            if not isinstance(mk, bool)
            and isinstance(mk, (int, float))
            and math.isfinite(float(mk))
            else None
        )
        med = rep.get("median_markout_bps")
        med_clean = (
            float(med)
            if not isinstance(med, bool)
            and isinstance(med, (int, float))
            and math.isfinite(float(med))
            else None
        )
        mk_obs = bool(rep.get("markout_observable") is True and mk_clean is not None)
        return {
            "side": expected_side,
            "queue_model": str(rep.get("queue_model", "RiskAdverseQueueModel")),
            "data_source": "prewall_lake_orb_l1",
            "n_slices_evaluated": int(rep.get("orders_evaluated", 0)),
            "passive_order_submitted": bool(rep.get("passive_order_submitted") is True),
            "passive_orders_submitted": int(rep.get("passive_orders_submitted", 0)),
            "passive_filled": fills,
            "passive_fills": fills,
            "fill_rate": float(rep.get("fill_rate", 0.0)),
            "markout_observable": mk_obs,
            "mean_markout_bps": mk_clean,
            "median_markout_bps": med_clean,
            "markout_bps": mk_clean,
            "markout_floor_bps": -20.0,
            "events_replayed": int(rep.get("events_replayed", 0)),
            "orders_evaluated": int(rep.get("orders_evaluated", 0)),
            "exchange_model": rep.get("exchange_model"),
            "markout_horizon_ns": rep.get("markout_horizon_ns"),
            "order_receipts": list(rep.get("order_receipts") or []),
            "gate1_eligible": bool(g1_elig),
            "gate1_ineligible_reason": g1_elig_reason,
            "gate_1_passed": bool(g1),
        }

    def _combine(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
        fa, fb = int(a["passive_fills"]), int(b["passive_fills"])
        sa, sb = int(a["passive_orders_submitted"]), int(b["passive_orders_submitted"])
        tot_f = fa + fb
        tot_s = sa + sb
        both_observable = bool(
            a.get("markout_observable") is True
            and b.get("markout_observable") is True
            and a.get("mean_markout_bps") is not None
            and b.get("mean_markout_bps") is not None
            and fa > 0
            and fb > 0
        )
        c_mean: float | None = None
        c_med: float | None = None
        if both_observable:
            # P1-5: raw (unrounded) fill-weighted aggregation; never round before the floor check.
            m_vals = [float(a["mean_markout_bps"])] * fa + [float(b["mean_markout_bps"])] * fb
            c_mean = float(np.mean(m_vals))
            c_med = float(np.median(m_vals))
        comb = {
            "side": "COMBINED",
            "queue_model": a["queue_model"],
            "data_source": "prewall_lake_orb_l1",
            "n_slices_evaluated": int(a["n_slices_evaluated"]) + int(b["n_slices_evaluated"]),
            "passive_order_submitted": bool(
                a.get("passive_order_submitted") is True
                and b.get("passive_order_submitted") is True
                and tot_s > 0
            ),
            "passive_orders_submitted": tot_s,
            "passive_filled": tot_f,
            "passive_fills": tot_f,
            "fill_rate": round(tot_f / tot_s, 4) if tot_s > 0 else 0.0,
            "markout_observable": both_observable,
            "mean_markout_bps": c_mean,
            "median_markout_bps": c_med,
            "markout_bps": c_mean,
            "markout_floor_bps": -20.0,
            "events_replayed": int(a["events_replayed"]) + int(b["events_replayed"]),
            "constituents": {"LONG": dict(a), "SHORT": dict(b)},
        }
        lineage_ok, lineage_flags = _validate_combined_l1_lineage(comb)
        return comb | {"constituent_gate_1_passed": lineage_flags, "gate_1_passed": lineage_ok}

    l1_long = _fmt_leg(buy_rep, expected_side="BUY")
    l1_short = _fmt_leg(sell_rep, expected_side="SELL")
    l1_comb = _combine(l1_long, l1_short)
    primary = {
        "status": "REAL_PREWALL_ORB_L1",
        "synthetic_l1_used": False,
        "slices_loaded": len(slices),
        "LONG": l1_long,
        "SHORT": l1_short,
        "COMBINED": l1_comb,
    }

    p_long = _fmt_leg(buy_rep["prob_queue_sensitivity"], expected_side="BUY")
    p_short = _fmt_leg(sell_rep["prob_queue_sensitivity"], expected_side="SELL")
    p_comb = _combine(p_long, p_short)
    prob_sens = {"LONG": p_long, "SHORT": p_short, "COMBINED": p_comb}
    return primary, prob_sens


def _validate_combined_l1_lineage(info: Any) -> tuple[bool, dict[str, bool]]:
    """Validate a COMBINED L1 receipt against its distinct BUY and SELL constituent receipts.

    Each constituent must independently pass canonical Gate 1 for its own side (explicit side,
    `>= 16` fills, affirmative evidence, `>= -20 bps` raw markout) and the shared fixed-horizon
    eligibility verifier. COMBINED counts are derived: `passive_fills == buy + sell (>= 32)`,
    `events_replayed == buy + sell`, and submissions sum, with a COMBINED-tagged side.
    """
    flags = {"LONG": False, "SHORT": False}
    if not isinstance(info, Mapping):
        return False, flags
    constituents = info.get("constituents")
    if not isinstance(constituents, Mapping) or set(constituents.keys()) != {"LONG", "SHORT"}:
        return False, flags
    legs: dict[str, Mapping[str, Any]] = {}
    for leg_name, side in (("LONG", "BUY"), ("SHORT", "SELL")):
        rec = constituents.get(leg_name)
        if not isinstance(rec, Mapping):
            return False, flags
        side_ok: Literal["BUY", "SELL"] = "BUY" if side == "BUY" else "SELL"
        floor_ok, fills = res._evaluate_l1_gate1(
            rec, min_l1_fills=res.MIN_CPCV_SAMPLES, expected_side=side_ok, require_side=True
        )
        elig_ok, _ = res.verify_gate1_fixed_horizon_eligibility(rec)
        flags[leg_name] = bool(floor_ok and elig_ok and fills >= res.MIN_CPCV_SAMPLES)
        legs[leg_name] = rec
    if not (flags["LONG"] and flags["SHORT"]):
        return False, flags
    raw_side = info.get("side")
    if not isinstance(raw_side, str) or raw_side != "COMBINED":
        return False, flags
    long_rec, short_rec = legs["LONG"], legs["SHORT"]
    exp_fills = int(long_rec["passive_fills"]) + int(short_rec["passive_fills"])
    exp_events = int(long_rec["events_replayed"]) + int(short_rec["events_replayed"])
    raw_fills, raw_events = info.get("passive_fills"), info.get("events_replayed")
    if not (res._is_strict_int(raw_fills) and int(raw_fills) == exp_fills):
        return False, flags
    if exp_fills < 2 * res.MIN_CPCV_SAMPLES:
        return False, flags
    if not (res._is_strict_int(raw_events) and int(raw_events) == exp_events):
        return False, flags
    if "passive_orders_submitted" in info:
        exp_sub = int(long_rec.get("passive_orders_submitted", 0)) + int(
            short_rec.get("passive_orders_submitted", 0)
        )
        raw_sub = info.get("passive_orders_submitted")
        if not (res._is_strict_int(raw_sub) and int(raw_sub) == exp_sub):
            return False, flags
    claimed = info.get("constituent_gate_1_passed")
    if claimed is not None and claimed != flags:
        return False, flags
    comb_ok, _ = res._evaluate_l1_gate1(
        info, min_l1_fills=2 * res.MIN_CPCV_SAMPLES, expected_side="COMBINED", require_side=True
    )
    return bool(comb_ok), flags


def _evaluate_leg_six_gates(
    *,
    returns_1x: np.ndarray,
    returns_2x: np.ndarray,
    l1_gate_info: Mapping[str, Any],
    n_trials_total: int,
    trial_returns: Sequence[np.ndarray] | None,
    leg_direction: Literal["LONG", "SHORT", "COMBINED"] | None = None,
) -> dict[str, Any]:
    """Delegate all 6 statistical gates to canonical tier0_sota.research (zero gate relaxation)."""
    f1 = res.falsify_trade_returns(
        returns_1x, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    f2 = res.falsify_trade_returns(
        returns_2x, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    hlz = float(res.hlz_t_hurdle(n_trials_total))
    g1_flag = isinstance(l1_gate_info, Mapping) and l1_gate_info.get("gate_1_passed") is True
    has_constituents = isinstance(l1_gate_info, Mapping) and (
        "constituent_gate_1_passed" in l1_gate_info or "constituents" in l1_gate_info
    )
    direction_valid = True
    g1_eval_ok = False
    if leg_direction in ("LONG", "SHORT") and not has_constituents:
        expected_side: Literal["BUY", "SELL"] = "BUY" if leg_direction == "LONG" else "SELL"
        floor_ok, _ = res._evaluate_l1_gate1(
            l1_gate_info,
            min_l1_fills=res.MIN_CPCV_SAMPLES,
            expected_side=expected_side,
            require_side=True,
        )
        elig_ok, _ = res.verify_gate1_fixed_horizon_eligibility(l1_gate_info)
        g1_eval_ok = bool(floor_ok and elig_ok)
    elif leg_direction == "COMBINED" or (leg_direction is None and has_constituents):
        # COMBINED is derived from two independently valid BUY and SELL receipts; side-less,
        # single-side, or COMBINED-tagged receipts without that lineage never pass.
        g1_eval_ok, _ = _validate_combined_l1_lineage(l1_gate_info)
    else:
        direction_valid = False
    constituents_ok = True
    g1_ok = bool(direction_valid and g1_flag and g1_eval_ok and constituents_ok)
    f1_gc = f1.get("gate_checks") or {}
    f2_gc = f2.get("gate_checks") or {}
    g2_ok = bool(f1_gc.get("2_return_positive") is True and f2_gc.get("2_return_positive") is True)
    g3_ok = bool(
        f1_gc.get("3_cpcv_oos_positive") is True and f2_gc.get("3_cpcv_oos_positive") is True
    )
    g4_ok = bool(
        f1_gc.get("4_dsr_pbo_credible") is True and f2_gc.get("4_dsr_pbo_credible") is True
    )
    g5_ok = bool(
        f1_gc.get("5_hansen_spa_significant") is True
        and f2_gc.get("5_hansen_spa_significant") is True
    )
    g6_ok = bool(
        f1_gc.get("6_hac_t_stat_significant") is True
        and f2_gc.get("6_hac_t_stat_significant") is True
    )
    gates = {
        "gate_1_l1_queue_markout": g1_ok,
        "gate_2_net_positive_1x_and_2x": g2_ok,
        "gate_3_cpcv_oos_positive": g3_ok,
        "gate_4_dsr_mintrl_pbo": g4_ok,
        "gate_5_hansen_spa": g5_ok,
        "gate_6_hac_t_hlz_hurdle": g6_ok,
    }
    passed_count = sum(1 for v in gates.values() if v)
    promoted = passed_count == 6
    return {
        "verdict": "PROMOTE" if promoted else "DISCARD",
        "promoted": promoted,
        "gates": gates,
        "gates_passed_count": passed_count,
        "n_trials_total": int(n_trials_total),
        "hlz_t_hurdle": round(hlz, 4),
        "empirical_pbo": f1.get("pbo"),
        "l1_markout": dict(l1_gate_info),
        "falsification_1x": f1,
        "falsification_2x": f2,
    }


def _assert_catalog_bars_prewall_strict(catalog_dir: Path) -> None:
    """Fail-closed PIT pre-wall check on BOTH ts_event and ts_init across all catalog bar files.

    Compares raw physical integer ticks directly in each source Arrow time unit (`s`/`ms`/`us`/`ns`
    or native `int64`/`uint64` ns) against the pre-wall cutoff expressed in that unit strictly
    BEFORE opening ParquetDataCatalog, avoiding any int64 nanosecond conversion overflow (e.g.
    year-2600 Arrow us/ms/s timestamps) and rejecting null, negative, or unsupported schemas.
    """
    bars_root = catalog_dir / "data" / "bars"
    if not bars_root.is_dir():
        raise FileNotFoundError(f"ParquetDataCatalog missing data/bars directory: {bars_root}")

    pq_files = sorted(bars_root.rglob("*.parquet"))
    if not pq_files:
        raise ValueError(f"No bar Parquet files found in catalog: {catalog_dir}")

    wall_ns = int(disc.DISCOVERY_WALL_UTC_NS)
    unit_scale: dict[str, int] = {
        "s": 1_000_000_000,
        "ms": 1_000_000,
        "us": 1_000,
        "ns": 1,
    }

    def _resolve_tick_spec(
        col_name: str, field_type: pa.DataType, pq_path: Path
    ) -> tuple[int, bool]:
        if pa.types.is_int64(field_type) or pa.types.is_uint64(field_type):
            return 1, False
        if pa.types.is_timestamp(field_type) and field_type.unit in unit_scale:
            return unit_scale[str(field_type.unit)], True
        raise ValueError(
            f"Unsupported physical timestamp schema for {col_name} in {pq_path}: {field_type!r}"
        )

    total_rows = 0
    for pq_path in pq_files:
        pf = pq.ParquetFile(pq_path)
        pq_schema = pf.metadata.schema
        int96_cols = {
            pq_schema.column(i).name
            for i in range(len(pq_schema))
            if pq_schema.column(i).physical_type == "INT96"
        } & {"ts_event", "ts_init"}
        if int96_cols:
            # Arrow's default INT96 decoder targets int64 nanoseconds and silently wraps beyond
            # 2262 (a year-2600 value decodes to 2015). Decode the 96-bit Julian-day +
            # nanoseconds-of-day value losslessly at second resolution BEFORE reading any value;
            # flooring to whole seconds is exact for the 23:59:59.999999999 wall comparison.
            pf = pq.ParquetFile(pq_path, coerce_int96_timestamp_unit="s")
        schema = pf.schema_arrow
        missing = [c for c in ("ts_event", "ts_init") if c not in schema.names]
        if missing:
            raise ValueError(
                f"Catalog Parquet {pq_path} missing required timestamp column(s): {missing}"
            )
        col_specs = {
            c: _resolve_tick_spec(c, schema.field(c).type, pq_path) for c in ("ts_event", "ts_init")
        }
        for batch in pf.iter_batches(columns=["ts_event", "ts_init"]):
            n_rows = int(batch.num_rows)
            if n_rows == 0:
                continue
            total_rows += n_rows
            for col_name in ("ts_event", "ts_init"):
                arr = batch.column(col_name)
                if arr.null_count > 0:
                    raise ValueError(f"Null timestamp detected in catalog Parquet: {pq_path}")
                scale, is_ts = col_specs[col_name]
                ticks = arr.cast(pa.int64()) if is_ts else arr
                if ticks.null_count > 0:
                    raise ValueError(
                        f"Timestamp conversion produced null in catalog Parquet: {pq_path}"
                    )
                mm = pc.call_function("min_max", [ticks]).as_py()
                if mm is None or mm["min"] is None or mm["max"] is None:
                    raise ValueError(f"Empty/null timestamp extrema in catalog Parquet: {pq_path}")
                min_tick = int(mm["min"])
                max_tick = int(mm["max"])
                if min_tick < 0:
                    raise ValueError(f"Negative timestamp detected in catalog Parquet: {pq_path}")
                wall_ticks = wall_ns // scale
                if max_tick > wall_ticks:
                    disc.assert_pre_wall_ns(max_tick * scale)

    if total_rows == 0:
        raise ValueError(f"No matching bar Parquet rows found in catalog: {catalog_dir}")


def _run_catalog_payoff_asymmetry_ab(
    catalog_dir: Path,
    *,
    tearsheet_path: Path | None,
    dry_run: bool,
) -> dict[str, Any]:
    """Run apples-to-apples BacktestNode streaming A/B comparing default_tight vs breathing+OTO."""
    if dry_run or not (catalog_dir / "data" / "bars").is_dir():
        return {
            "executed": False,
            "reason": "dry_run" if dry_run else f"catalog_missing:{catalog_dir}",
            "arm_id": "H110_PAYOFF_AB_SKIPPED",
        }

    # Fail-closed PIT pre-wall catalog check on BOTH ts_event & ts_init strictly BEFORE opening.
    _assert_catalog_bars_prewall_strict(catalog_dir)

    cat = ParquetDataCatalog(str(catalog_dir))
    insts = list(cat.instruments())
    avail_syms = {str(i.id.symbol).upper() for i in insts}
    traded = [s for s in PREWALL_BASKET_TRADED if s in avail_syms]
    benchmarks = [s for s in PREWALL_BASKET_BENCHMARKS if s in avail_syms]
    if not traded:
        traded = sorted(s for s in avail_syms if s not in set(PREWALL_BASKET_BENCHMARKS))[:7]

    # Build Polars bar frame directly from the catalog bars so signals are 100% aligned with catalog
    rows_frames: list[pl.DataFrame] = []
    for sym in sorted(set(traded) | set(benchmarks)):
        bt_str = f"{sym}.XNAS-1-MINUTE-LAST-EXTERNAL"
        bars = list(cat.query_bars(identifiers=[bt_str]))
        if not bars:
            continue
        for b in bars:
            disc.assert_pre_wall_ns(int(b.ts_event))
            disc.assert_pre_wall_ns(int(b.ts_init))
        rows_frames.append(
            pl.DataFrame(
                {
                    "symbol": [sym] * len(bars),
                    "t_ns": [int(b.ts_event) for b in bars],
                    "o": [float(b.open) for b in bars],
                    "h": [float(b.high) for b in bars],
                    "l": [float(b.low) for b in bars],
                    "c": [float(b.close) for b in bars],
                    "v": [float(b.volume) for b in bars],
                }
            )
        )
    if not rows_frames:
        return {"executed": False, "reason": "empty_catalog_bars"}

    bars_df = pl.concat(rows_frames, how="vertical_relaxed").sort(["symbol", "t_ns"])
    signals_by_symbol, spy_bench, _ = build_causal_multi_session_signals(
        bars_df,
        traded_symbols=traded,
        benchmark_symbols=benchmarks,
    )
    base_kw = {
        "enable_24x5_trailing": True,
        "session_protection_24x5": eng.SESSION_PROTECTION_24X5,
        "auto_reverse": False,
        "auto_reentry": False,
        "semi_auto_confirmed": True,
        "shortable": True,
        "enable_native_5m_bars": True,
        "enable_adaptive_lossless_be": True,
    }

    before = eng.run_nautilus_catalog_backtest_node(
        catalog_dir,
        symbols=traded,
        benchmark_symbols=benchmarks,
        signals_by_symbol=signals_by_symbol,
        venue_profile="IBKR_PAPER_4002",
        rth_entry_mode="MARKET",
        emulate_oto_stop=False,
        r_lock_preset="default_tight",
        enable_default_sim_modules=True,
        strategy_kwargs={
            **base_kw,
            "enable_half_r_micro_lock": True,
            "min_trail_floor_mult": Decimal("1.0"),
        },
    )
    after_mkt = eng.run_nautilus_catalog_backtest_node(
        catalog_dir,
        symbols=traded,
        benchmark_symbols=benchmarks,
        signals_by_symbol=signals_by_symbol,
        venue_profile="IBKR_PAPER_4002",
        rth_entry_mode="MARKET",
        emulate_oto_stop=False,
        r_lock_preset="breathing_compound",
        enable_default_sim_modules=True,
        strategy_kwargs={
            **base_kw,
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": Decimal("1.5"),
        },
    )
    after_oto = eng.run_nautilus_catalog_backtest_node(
        catalog_dir,
        symbols=traded,
        benchmark_symbols=benchmarks,
        signals_by_symbol=signals_by_symbol,
        venue_profile="ALPACA_PAPER_1000",
        rth_entry_mode="COLLARED_LIMIT_OTO",
        emulate_oto_stop=True,
        r_lock_preset="breathing_compound",
        enable_default_sim_modules=True,
        strategy_kwargs={
            **base_kw,
            "enable_half_r_micro_lock": False,
            "min_trail_floor_mult": Decimal("1.5"),
        },
        tearsheet_output_path=tearsheet_path,
        tearsheet_title=(
            "Tier-0 SOTA H110 BacktestNode Payoff Parity "
            "(breathing_compound + COLLARED_LIMIT_OTO + OrderEmulator, Pre-Wall)"
        ),
        benchmark_returns=spy_bench,
        benchmark_name="SPY (Pre-Wall)",
    )

    def _compact(rep: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "engine": rep["engine"],
            "rth_entry_mode": rep["rth_entry_mode"],
            "emulate_oto_stop": rep["emulate_oto_stop"],
            "r_lock_preset": rep["r_lock_preset"],
            "trades_count": int(rep["round_trip_trades_count"]),
            "win_rate_pct": round(float(rep["win_rate"]) * 100.0, 2),
            "avg_winner_usd": rep["avg_winner_usd"],
            "avg_loser_usd": rep["avg_loser_usd"],
            "payoff_ratio": rep["payoff_ratio"],
            "profit_factor": rep["profit_factor"],
            "sharpe_ratio_252": rep["sharpe_ratio_252"],
            "sortino_ratio_252": rep["sortino_ratio_252"],
            "max_drawdown_pct": rep["max_drawdown_pct"],
            "total_return_pct": rep["total_return_pct"],
            "pnl_total_usd": rep["pnl_total_usd"],
            "stops_attached_total": int(rep["stops_attached_total"]),
            "trailing_ratchets_total": int(rep["trailing_ratchets_total"]),
            "rth_limit_oto_entries": int(rep["rth_limit_oto_entries"]),
            "oto_emulated_stops": int(rep["oto_emulated_stops"]),
            "max_lock_tier": int(rep["max_lock_tier"]),
        }

    b_c = _compact(before)
    am_c = _compact(after_mkt)
    ao_c = _compact(after_oto)
    ts_receipt: dict[str, Any] | None = None
    if tearsheet_path is not None and tearsheet_path.is_file():
        ts_receipt = {
            "path": str(tearsheet_path),
            "size_bytes": tearsheet_path.stat().st_size,
            "sha256": _sha256_file(tearsheet_path),
            "generator": "nautilus_trader.analysis.tearsheet.create_tearsheet",
            "theme": "nautilus_dark",
            "caddy_url": f"{resolve_tearsheets_base_url()}/tearsheets/{tearsheet_path.name}",
        }

    return {
        "executed": True,
        "catalog_dir": str(catalog_dir),
        "symbols_traded": traded,
        "arm_id": "H110_BREATHING_COLLARED_LIMIT_OTO",
        # Top-level summary fields auto-hydrated by OpenBB tier0_payoff_asymmetry_attribution widget
        "trades_count": ao_c["trades_count"],
        "win_rate_pct": ao_c["win_rate_pct"],
        "avg_winner_usd": ao_c["avg_winner_usd"],
        "avg_loser_usd": ao_c["avg_loser_usd"],
        "payoff_ratio": ao_c["payoff_ratio"],
        "profit_factor": ao_c["profit_factor"],
        "sharpe_ratio_252": ao_c["sharpe_ratio_252"],
        "sortino_ratio_252": ao_c["sortino_ratio_252"],
        "max_drawdown_pct": ao_c["max_drawdown_pct"],
        "pnl_total_usd": ao_c["pnl_total_usd"],
        "stops_attached_total": ao_c["stops_attached_total"],
        "trailing_ratchets_total": ao_c["trailing_ratchets_total"],
        "max_lock_tier": ao_c["max_lock_tier"],
        "before_default_tight_market": b_c,
        "after_breathing_market": am_c,
        "after_breathing_collared_limit_oto": ao_c,
        "delta_oto_vs_before": {
            "payoff_ratio_delta": (
                round(ao_c["payoff_ratio"] - b_c["payoff_ratio"], 4)
                if ao_c["payoff_ratio"] is not None and b_c["payoff_ratio"] is not None
                else None
            ),
            "avg_winner_usd_delta": (
                round(ao_c["avg_winner_usd"] - b_c["avg_winner_usd"], 2)
                if ao_c["avg_winner_usd"] is not None and b_c["avg_winner_usd"] is not None
                else None
            ),
            "avg_loser_usd_delta": (
                round(ao_c["avg_loser_usd"] - b_c["avg_loser_usd"], 2)
                if ao_c["avg_loser_usd"] is not None and b_c["avg_loser_usd"] is not None
                else None
            ),
            "total_return_pct_delta": round(
                float(ao_c["total_return_pct"]) - float(b_c["total_return_pct"]), 4
            ),
        },
        "tearsheet": ts_receipt,
    }


def _log_h110_to_mlflow(
    dossier: Mapping[str, Any],
    *,
    tracking_uri: str | None = None,
    experiment_name: str,
    tearsheet_path: Path | None,
    provenance_bundle: prov.ProvenanceBundleV1 | None = None,
    prereg: Mapping[str, Any] | None = None,
    cost_table: Mapping[str, Any] | None = None,
    trades_df: pl.DataFrame | None = None,
    equity_curve_df: pl.DataFrame | None = None,
) -> dict[str, Any]:
    import mlflow

    resolved_tracking_uri = resolve_mlflow_tracking_uri(explicit=tracking_uri)
    mlflow.set_tracking_uri(resolved_tracking_uri)
    exp = mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name="h110-payoff-parity-6gate") as run:
        mlflow.set_tags(
            {
                "hypothesis_id": str(dossier["hypothesis_id"]),
                "paper_only": "true",
                "live_execution_enabled": "false",
                "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
                "risk_kernel_sha256": EXPECTED_RISK_SHA256,
                "overall_verdict": str(dossier["verdict"]["overall_verdict"]),
            }
        )
        mlflow.log_params(
            {
                "selected_arm_id": str(dossier["tuning"]["selected_arm_id"]),
                "arms_evaluated": int(dossier["trial_accounting"]["h110_arms_evaluated"]),
                "cumulative_trials_total": int(
                    dossier["trial_accounting"]["cumulative_trials_total"]
                ),
            }
        )
        metrics: dict[str, float] = {
            "cumulative_trials_total": float(
                dossier["trial_accounting"]["cumulative_trials_total"]
            ),
            "hlz_t_hurdle": float(dossier["trial_accounting"]["hlz_t_hurdle"]),
        }
        for leg in ("LONG", "SHORT", "COMBINED"):
            ho = dossier["holdout_six_gate"][leg]
            f1 = ho["falsification_1x"]
            f2 = ho["falsification_2x"]
            metrics[f"{leg.lower()}_gates_passed"] = float(ho["gates_passed_count"])
            metrics[f"{leg.lower()}_n_trades"] = float(f1.get("n_trades") or 0)
            for k_name, val in (
                (f"{leg.lower()}_mean_1x_bps", f1.get("mean_bps")),
                (f"{leg.lower()}_mean_2x_bps", f2.get("mean_bps")),
                (f"{leg.lower()}_dsr", f1.get("dsr")),
                (f"{leg.lower()}_hac_t", f1.get("hac_t")),
                (f"{leg.lower()}_spa_p", f1.get("spa_p")),
                (f"{leg.lower()}_pbo", f1.get("pbo")),
            ):
                if isinstance(val, (int, float)) and math.isfinite(float(val)):
                    metrics[k_name] = float(val)
        pay = dossier.get("payoff_asymmetry") or {}
        if isinstance(pay, Mapping) and pay.get("executed"):
            for pk in ("avg_winner_usd", "avg_loser_usd", "payoff_ratio", "profit_factor"):
                pv = pay.get(pk)
                if isinstance(pv, (int, float)) and math.isfinite(float(pv)):
                    metrics[f"payoff_after_{pk}"] = float(pv)
        mlflow.log_metrics(metrics)
        extra_arts: list[tuple[Path, str]] = (
            [(tearsheet_path, "tearsheets")]
            if tearsheet_path is not None and tearsheet_path.is_file()
            else []
        )
        prov_receipt: dict[str, Any] = {}
        if provenance_bundle is not None:
            provenance_bundle.manifest.mlflow_run_id = str(run.info.run_id)
            prov_receipt = prov.log_mlflow_run_provenance(
                provenance_bundle,
                dataset_name="h110_prewall_holdout",
                dataset_context="h110_prewall_falsification",
                dossier=dossier,
                prereg=prereg,
                cost_table=cost_table,
                trades_df=trades_df,
                equity_curve_df=equity_curve_df,
                extra_artifacts=extra_arts,
            )
        else:
            for art_path, art_sub in extra_arts:
                mlflow.log_artifact(str(art_path), artifact_path=art_sub)
        return {
            "enabled": True,
            "logged": True,
            "tracking_uri": resolved_tracking_uri,
            "experiment_name": experiment_name,
            "experiment_id": str(exp.experiment_id),
            "run_id": str(run.info.run_id),
            "dataset_input_logged": bool(prov_receipt.get("dataset_input_logged", False)),
            "artifacts_logged": list(prov_receipt.get("artifacts_logged") or ()),
        }


def run_h110_study(
    *,
    prereg_path: Path = DEFAULT_PREREG_PATH,
    lake_root: Path = DEFAULT_LAKE_ROOT,
    catalog_dir: Path | None = None,
    output_path: Path = DEFAULT_DOSSIER_PATH,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    tearsheet_path: Path | None = DEFAULT_TEARSHEET_PATH,
    max_tuning_bundles: int = 160,
    max_holdout_bundles: int = 240,
    max_l1_slices: int = 36,
    enable_mlflow: bool = True,
    mlflow_uri: str | None = None,
    write_ledger: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute the preregistered H110 payoff-parity & dual-leg 6-gate falsification study."""
    t0 = time.monotonic()
    risk_sha = verify_risk_kernel_sha256()
    prereg, prereg_sha = load_preregistration(prereg_path)

    splits = prereg["temporal_splits"]
    tuning_start = str(splits["tuning_start"])
    tuning_end = str(splits["tuning_end"])
    holdout_start = str(splits["holdout_start"])
    holdout_end = str(splits["holdout_end"])
    disc.assert_pre_wall_date(tuning_end)
    disc.assert_pre_wall_date(holdout_end)

    # Resolve catalog directory for BacktestNode A/B payoff parity comparison.
    resolved_catalog = catalog_dir if catalog_dir is not None else DEFAULT_CATALOG_DIR
    payoff_ab = _run_catalog_payoff_asymmetry_ab(
        resolved_catalog,
        tearsheet_path=None if dry_run else tearsheet_path,
        dry_run=dry_run,
    )

    # Load Tuning & Holdout symbol-day bundles + real L1 overlap slices.
    if dry_run:
        tuning_dates = [f"2025-07-{10 + i:02d}" for i in range(4)]
        holdout_dates = [f"2026-06-{10 + i:02d}" for i in range(4)]
        tuning_bundles = _build_synthetic_dry_run_bundles(tuning_dates, seed=20261128)
        holdout_bundles = _build_synthetic_dry_run_bundles(holdout_dates, seed=20261129)
        empty_l1 = {
            "queue_model": "RiskAdverseQueueModel",
            "data_source": "dry_run_bypassed",
            "n_slices_evaluated": 0,
            "passive_orders_submitted": 0,
            "passive_filled": 0,
            "passive_fills": 0,
            "fill_rate": 0.0,
            "mean_markout_bps": None,
            "median_markout_bps": None,
            "markout_bps": None,
            "markout_floor_bps": -20.0,
            "gate_1_passed": False,
        }
        l1_primary: dict[str, Any] = {
            "status": "DRY_RUN_SYNTHETIC_BYPASSED",
            "synthetic_l1_used": False,
            "LONG": empty_l1,
            "SHORT": empty_l1,
            "COMBINED": empty_l1,
        }
        l1_prob: dict[str, Any] = {"LONG": empty_l1, "SHORT": empty_l1, "COMBINED": empty_l1}
    else:
        bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
        all_dates = sorted(
            p.name
            for p in bars_root.iterdir()
            if p.is_dir() and len(p.name) == 10 and p.name <= holdout_end
        )
        t_pool = [d for d in all_dates if tuning_start <= d <= tuning_end]
        h_pool = [d for d in all_dates if holdout_start <= d <= holdout_end]
        tuning_dates = _select_stratified(t_pool, 32)
        holdout_dates = _select_stratified(h_pool, 48)
        tuning_bundles = _load_symbol_day_bundles(
            lake_root,
            dates=tuning_dates,
            symbols=PRIORITY_LEADERS,
            max_bundles=max_tuning_bundles,
        )
        holdout_bundles = _load_symbol_day_bundles(
            lake_root,
            dates=holdout_dates,
            symbols=PRIORITY_LEADERS,
            max_bundles=max_holdout_bundles,
        )
        l1_primary, l1_prob = _evaluate_real_l1_overlap_gate(
            lake_root,
            start_date=holdout_start,
            end_date=holdout_end,
            max_slices=max_l1_slices,
        )

    arms: list[dict[str, Any]] = list(prereg["candidate_arms"])
    if dry_run:
        arms = arms[:4]

    cost_1x = Decimal("4.0")
    cost_2x = Decimal("8.0")
    tuning_summaries: list[dict[str, Any]] = []
    tuning_long_arrays: list[np.ndarray] = []
    tuning_short_arrays: list[np.ndarray] = []
    tuning_comb_arrays: list[np.ndarray] = []

    best_arm = arms[0]
    best_obj = -1e9
    for arm in arms:
        r_l, st_l = _run_arm_on_bundles(
            tuning_bundles, arm=arm, leg="LONG", cost_bps_per_side=cost_2x
        )
        r_s, st_s = _run_arm_on_bundles(
            tuning_bundles, arm=arm, leg="SHORT", cost_bps_per_side=cost_2x
        )
        r_c = np.concatenate([r_l, r_s]) if (r_l.size or r_s.size) else np.asarray([], dtype=float)
        tuning_long_arrays.append(r_l)
        tuning_short_arrays.append(r_s)
        tuning_comb_arrays.append(r_c)

        mean_l = round(float(np.mean(r_l)) * 1e4, 3) if r_l.size else -999.0
        mean_s = round(float(np.mean(r_s)) * 1e4, 3) if r_s.size else -999.0
        mean_c = round(float(np.mean(r_c)) * 1e4, 3) if r_c.size else -999.0
        # Balance dual-leg performance while requiring trades on both legs
        obj = min(mean_l, mean_s) + 0.25 * mean_c
        tuning_summaries.append(
            {
                "arm_id": arm["arm_id"],
                "r_lock_preset": arm["r_lock_preset"],
                "rth_entry_mode": arm["rth_entry_mode"],
                "signal_mode": arm["signal_mode"],
                "tuning_2x_long_n": int(r_l.size),
                "tuning_2x_long_mean_bps": mean_l,
                "tuning_2x_short_n": int(r_s.size),
                "tuning_2x_short_mean_bps": mean_s,
                "tuning_2x_combined_mean_bps": mean_c,
                "tuning_objective": round(obj, 4),
                "rth_limit_oto_entries": st_l["rth_limit_oto_entries"]
                + st_s["rth_limit_oto_entries"],
                "oto_emulated_stops": st_l["oto_emulated_stops"] + st_s["oto_emulated_stops"],
            }
        )
        if obj > best_obj:
            best_obj = obj
            best_arm = arm

    prior_floor = int(prereg["trial_accounting"]["prior_ledger_cumulative_k_base"])
    prior_k = prior_floor if dry_run else read_prior_ledger_cumulative_k(ledger_path, prior_floor)
    n_trials_total = prior_k + len(arms)

    # Single-pass untouched Holdout evaluation on selected arm at 1x and 2x costs.
    ho_rets: dict[str, dict[str, np.ndarray]] = {"LONG": {}, "SHORT": {}, "COMBINED": {}}
    ho_stats: dict[str, Any] = {}
    for leg in ("LONG", "SHORT"):
        for cname, cbps in (("1x", cost_1x), ("2x", cost_2x)):
            arr, st = _run_arm_on_bundles(
                holdout_bundles, arm=best_arm, leg=leg, cost_bps_per_side=cbps
            )
            ho_rets[leg][cname] = arr
            if cname == "1x":
                ho_stats[leg] = st

    for cname in ("1x", "2x"):
        rl, rs = ho_rets["LONG"][cname], ho_rets["SHORT"][cname]
        ho_rets["COMBINED"][cname] = (
            np.concatenate([rl, rs]) if (rl.size or rs.size) else np.asarray([], dtype=float)
        )

    long_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["LONG"]["1x"],
        returns_2x=ho_rets["LONG"]["2x"],
        l1_gate_info=l1_primary["LONG"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_long_arrays,
        leg_direction="LONG",
    )
    short_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["SHORT"]["1x"],
        returns_2x=ho_rets["SHORT"]["2x"],
        l1_gate_info=l1_primary["SHORT"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_short_arrays,
        leg_direction="SHORT",
    )
    comb_6g = _evaluate_leg_six_gates(
        returns_1x=ho_rets["COMBINED"]["1x"],
        returns_2x=ho_rets["COMBINED"]["2x"],
        l1_gate_info=l1_primary["COMBINED"],
        n_trials_total=n_trials_total,
        trial_returns=tuning_comb_arrays,
        leg_direction="COMBINED",
    )
    cross_leg_promoted = bool(long_6g["promoted"] and short_6g["promoted"])
    verdict = {
        "cross_leg_promoted": cross_leg_promoted,
        "overall_verdict": "PROMOTE" if cross_leg_promoted else "DISCARD",
        "long_verdict": long_6g["verdict"],
        "short_verdict": short_6g["verdict"],
        "combined_verdict": comb_6g["verdict"],
        "rule": prereg["six_gate_promotion_contract"]["promote_rule"],
    }

    cost_table: dict[str, Any] = {
        "cost_1x_bps": float(cost_1x),
        "cost_2x_bps": float(cost_2x),
        "enable_default_sim_modules": True,
    }
    provenance_bundle = prov.build_provenance_bundle(
        study_id=str(prereg["trial_accounting"]["ledger_study_id"]),
        fill_model="UsEquitiesMicrostructureFillModel",
        latency_model="StaticLatencyModel(alpaca_sip_calibrated)",
        cost_table=cost_table,
        seed=20261128,
        claim_ceiling=(
            "DRY_RUN_SYNTHETIC_NO_CLAIM" if dry_run else "PREWALL_FALSIFICATION_PAPER_ONLY"
        ),
        n_trials_cumulative=n_trials_total,
        prereg_sha256=prereg_sha,
        dataset_metadata={
            "tuning_window": f"{tuning_start}..{tuning_end}",
            "holdout_window": f"{holdout_start}..{holdout_end}",
            "tuning_bundles_count": len(tuning_bundles),
            "holdout_bundles_count": len(holdout_bundles),
            "dry_run": dry_run,
        },
        catalog_dir=None if dry_run else resolved_catalog,
        split_config=prov.SplitConfigV1(
            prewall_cutoff=PREWALL_CUTOFF_ISO,
            cpcv_min_samples=res.cpcv_min_samples(),
            tuning_window=f"{tuning_start}..{tuning_end}",
            holdout_window=f"{holdout_start}..{holdout_end}",
        ),
    )
    compounding_run_id = provenance_bundle.manifest.compounding_run_id

    trial_accounting: dict[str, Any] = {
        "prior_cumulative_trials_base": prior_k,
        "h110_arms_evaluated": len(arms),
        "cumulative_trials_total": n_trials_total,
        "hlz_t_hurdle": round(float(res.hlz_t_hurdle(n_trials_total)), 4),
        "ledger_appended": False,
    }
    dossier: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "compounding_run_id": compounding_run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "hypothesis_id": prereg["hypothesis_id"],
        "prewall_cutoff_iso": PREWALL_CUTOFF_ISO,
        "paper_only": True,
        "live_execution_enabled": False,
        "dry_run": dry_run,
        "risk_kernel_sha256": risk_sha,
        "provenance": provenance_bundle.manifest.model_dump(mode="json"),
        "preregistration": {
            "path": str(prereg_path),
            "prereg_sha256": prereg_sha,
        },
        "trial_accounting": trial_accounting,
        "temporal_splits": {
            "tuning_window": f"{tuning_start}..{tuning_end}",
            "holdout_window": f"{holdout_start}..{holdout_end}",
            "tuning_dates_count": len(tuning_dates),
            "holdout_dates_count": len(holdout_dates),
            "tuning_bundles_count": len(tuning_bundles),
            "holdout_bundles_count": len(holdout_bundles),
        },
        "payoff_asymmetry": payoff_ab,
        "tuning": {
            "selected_arm_id": best_arm["arm_id"],
            "selected_arm": best_arm,
            "best_tuning_objective": round(best_obj, 4),
            "arms_summary": tuning_summaries,
        },
        "l1_queue_markout": l1_primary,
        "l1_prob_queue_sensitivity": l1_prob,
        "holdout_nautilus_stats": ho_stats,
        "holdout_six_gate": {
            "LONG": long_6g,
            "SHORT": short_6g,
            "COMBINED": comb_6g,
        },
        "verdict": verdict,
        "mlflow": {"enabled": False, "logged": False, "run_id": None},
        "elapsed_secs": round(time.monotonic() - t0, 2),
    }

    comb_1x = ho_rets["COMBINED"]["1x"]
    trades_df = pl.DataFrame(
        {
            "trade_idx": list(range(int(comb_1x.size))),
            "return_1x": [float(x) for x in comb_1x.tolist()],
        }
    )
    eq_curve: list[float] = []
    eq = 1.0
    for r_val in comb_1x.tolist():
        eq *= 1.0 + float(r_val)
        eq_curve.append(round(eq, 8))
    equity_curve_df = pl.DataFrame(
        {"step": list(range(len(eq_curve))), "equity_multiplier": eq_curve}
    )

    if enable_mlflow and not dry_run:
        dossier["mlflow"] = _log_h110_to_mlflow(
            dossier,
            tracking_uri=mlflow_uri,
            experiment_name=DEFAULT_MLFLOW_EXPERIMENT,
            tearsheet_path=tearsheet_path,
            provenance_bundle=provenance_bundle,
            prereg=prereg,
            cost_table=cost_table,
            trades_df=trades_df,
            equity_curve_df=equity_curve_df,
        )
        dossier["provenance"] = provenance_bundle.manifest.model_dump(mode="json")

    if write_ledger and not dry_run:
        raw_run_id = dossier["mlflow"].get("run_id")
        ledger_res = _append_trial_ledger(
            ledger_path,
            study_id=str(prereg["trial_accounting"]["ledger_study_id"]),
            hypothesis_id=str(prereg["hypothesis_id"]),
            prereg_path=prereg_path,
            prereg_sha256=prereg_sha,
            arms_evaluated=len(arms),
            prior_k=prior_k,
            selected_arm_id=str(best_arm["arm_id"]),
            verdict=verdict,
            mlflow_run_id=raw_run_id if isinstance(raw_run_id, str) else None,
        )
        trial_accounting["ledger_appended"] = bool(ledger_res["appended"])
        trial_accounting["ledger_path"] = str(ledger_path)

    prov.write_canonical_dossier(
        dossier,
        manifests_dir=output_path.parent,
        study_slug="h110",
        legacy_path=output_path,
    )
    return dossier


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="H110 Pre-Wall (<= 2026-10-15) Payoff-Parity & Dual-Leg 6-Gate Study"
    )
    p.add_argument("--prereg-path", type=Path, default=DEFAULT_PREREG_PATH)
    p.add_argument("--lake-root", type=Path, default=DEFAULT_LAKE_ROOT)
    p.add_argument("--catalog-dir", type=Path, default=None)
    p.add_argument("--output-path", type=Path, default=DEFAULT_DOSSIER_PATH)
    p.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    p.add_argument("--tearsheet-path", type=Path, default=DEFAULT_TEARSHEET_PATH)
    p.add_argument("--max-tuning-bundles", type=int, default=160)
    p.add_argument("--max-holdout-bundles", type=int, default=240)
    p.add_argument("--max-l1-slices", type=int, default=36)
    p.add_argument("--mlflow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--mlflow-uri", type=str, default=resolve_mlflow_tracking_uri())
    p.add_argument("--write-ledger", action="store_true", default=False)
    p.add_argument("--dry-run", action="store_true", default=False)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    dossier = run_h110_study(
        prereg_path=args.prereg_path,
        lake_root=args.lake_root,
        catalog_dir=args.catalog_dir,
        output_path=args.output_path,
        ledger_path=args.ledger_path,
        tearsheet_path=args.tearsheet_path,
        max_tuning_bundles=args.max_tuning_bundles,
        max_holdout_bundles=args.max_holdout_bundles,
        max_l1_slices=args.max_l1_slices,
        enable_mlflow=bool(args.mlflow),
        mlflow_uri=args.mlflow_uri,
        write_ledger=bool(args.write_ledger),
        dry_run=bool(args.dry_run),
    )
    print(
        json.dumps(
            {
                "output_path": str(args.output_path),
                "hypothesis_id": dossier["hypothesis_id"],
                "selected_arm_id": dossier["tuning"]["selected_arm_id"],
                "trial_accounting": dossier["trial_accounting"],
                "payoff_asymmetry": dossier["payoff_asymmetry"],
                "l1_long_fills": dossier["l1_queue_markout"]["LONG"]["passive_filled"],
                "l1_short_fills": dossier["l1_queue_markout"]["SHORT"]["passive_filled"],
                "holdout_summary": {
                    leg: {
                        "n_trades": dossier["holdout_six_gate"][leg]["falsification_1x"][
                            "n_trades"
                        ],
                        "mean_1x_bps": dossier["holdout_six_gate"][leg]["falsification_1x"][
                            "mean_bps"
                        ],
                        "mean_2x_bps": dossier["holdout_six_gate"][leg]["falsification_2x"][
                            "mean_bps"
                        ],
                        "cpcv_paths": dossier["holdout_six_gate"][leg]["falsification_1x"][
                            "cpcv_oos_paths"
                        ],
                        "dsr": dossier["holdout_six_gate"][leg]["falsification_1x"]["dsr"],
                        "pbo": dossier["holdout_six_gate"][leg]["falsification_1x"]["pbo"],
                        "spa_p": dossier["holdout_six_gate"][leg]["falsification_1x"]["spa_p"],
                        "hac_t": dossier["holdout_six_gate"][leg]["falsification_1x"]["hac_t"],
                        "gates_passed": (
                            f"{dossier['holdout_six_gate'][leg]['gates_passed_count']}/6"
                        ),
                        "verdict": dossier["holdout_six_gate"][leg]["verdict"],
                    }
                    for leg in ("LONG", "SHORT", "COMBINED")
                },
                "verdict": dossier["verdict"],
                "mlflow": dossier["mlflow"],
                "elapsed_secs": dossier["elapsed_secs"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
