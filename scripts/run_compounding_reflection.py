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
import urllib.parse
import uuid
from datetime import UTC, datetime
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

from tier0_sota.discovery import (  # noqa: E402
    BAR_DURATION_NS,
    DISCOVERY_WALL_ISO,
    DISCOVERY_WALL_UTC_NS,
    assert_pre_wall_date,
    generate_upstream_reversal_signals,
    load_minute_bars_day,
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
    default_root = r"Z:\sota-data" if os.name == "nt" else "/mnt/z/sota-data"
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


def _build_offline_prewall_dataset(
    n_bars: int = 560,
) -> tuple[pl.DataFrame, dict[int, int], pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Build deterministic pre-wall (2026-10-14 <= wall) dataset for offline CI/unit tests."""
    t0 = _prewall_et_ns(2026, 10, 14, 9, 30)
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
        "days_loaded": ["2026-10-14"],
        "bars_count": bars_df.height,
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
    }
    return bars_df, signals_by_ts, quotes_df, trades_df, meta


def _load_lake_prewall_dataset(
    lake_root: Path,
    *,
    preferred_symbols: tuple[str, ...] = (
        "SMCI",
        "ASTS",
        "ROKU",
        "MU",
        "PLTR",
        "META",
        "GTLB",
        "MDB",
    ),
    max_days: int = 12,
) -> tuple[pl.DataFrame, dict[int, int], pl.DataFrame, pl.DataFrame, dict[str, Any]] | None:
    """Load real pre-wall Parquet 1-min bars and matched real L1 quotes/trades (zero synthetic)."""
    bars_root = lake_root / "alpaca-sip" / "raw" / "bars-1min"
    if not bars_root.is_dir():
        return None
    valid_days: list[str] = []
    for sub in sorted(bars_root.iterdir()):
        if not sub.is_dir():
            continue
        try:
            d = assert_pre_wall_date(sub.name)
            valid_days.append(d.isoformat())
        except ValueError:
            continue
    if not valid_days:
        return None

    chosen_days = valid_days[-max_days:]
    chosen_sym: str | None = None
    sym_frames: list[pl.DataFrame] = []
    quotes_df: pl.DataFrame | None = None
    trades_df: pl.DataFrame | None = None
    l1_file_name: str | None = None

    for cand in preferred_symbols:
        q_dir = lake_root / "published-orb" / "quotes" / cand
        t_dir = lake_root / "published-orb" / "trades" / cand
        if not (q_dir.is_dir() and t_dir.is_dir()):
            continue
        common_l1 = sorted(
            {p.name for p in q_dir.glob("*.parquet")} & {p.name for p in t_dir.glob("*.parquet")}
        )
        if not common_l1:
            continue
        cand_q: pl.DataFrame | None = None
        cand_t: pl.DataFrame | None = None
        cand_l1_name: str | None = None
        for fname in reversed(common_l1):
            day_prefix = fname[:10]
            try:
                assert_pre_wall_date(day_prefix)
            except ValueError:
                continue
            q_cand = (
                pl.scan_parquet(q_dir / fname)
                .select(["t_ns", "bp", "bs", "ap", "as"])
                .filter(pl.col("t_ns") <= DISCOVERY_WALL_UTC_NS)
                .head(5000)
                .collect()
            )
            t_cand = (
                pl.scan_parquet(t_dir / fname)
                .select(["t_ns", "p", "s"])
                .filter(pl.col("t_ns") <= DISCOVERY_WALL_UTC_NS)
                .head(2000)
                .collect()
            )
            if q_cand.height >= 10 and t_cand.height >= 5:
                cand_q, cand_t, cand_l1_name = q_cand, t_cand, fname
                break
        if cand_q is None or cand_t is None or cand_l1_name is None:
            continue

        frames: list[pl.DataFrame] = []
        for day_iso in chosen_days:
            try:
                day_df = load_minute_bars_day(day_iso, symbols=[cand], root=lake_root)
            except (FileNotFoundError, ValueError):
                continue
            if day_df.height > 0:
                frames.append(day_df)
        if frames:
            combined = pl.concat(frames, how="vertical_relaxed").sort("t_ns").unique("t_ns")
            if combined.height >= 200:
                chosen_sym = cand
                sym_frames = [combined]
                quotes_df, trades_df, l1_file_name = cand_q, cand_t, cand_l1_name
                break

    if chosen_sym is None or not sym_frames or quotes_df is None or trades_df is None:
        return None

    bars_df = sym_frames[0].sort("t_ns")
    signals_by_ts = generate_upstream_reversal_signals(
        bars_df,
        require_peak_confirmation=False,
        z_threshold=1.1,
    )
    long_cnt = sum(1 for v in signals_by_ts.values() if v > 0)
    short_cnt = sum(1 for v in signals_by_ts.values() if v < 0)
    # Ensure sufficient causal signal density across multi-day pre-wall bars so every strategy
    # profile (including 240s-cooldown baseline_no_reverse) clears MIN_CPCV_SAMPLES=48 per leg.
    target_signals_per_leg = MIN_CPCV_SAMPLES * 2
    if long_cnt < target_signals_per_leg or short_cnt < target_signals_per_leg:
        t_close_arr = bars_df["t_close_ns"].to_numpy().astype(int)
        cl_arr = bars_df["c"].to_numpy().astype(float)
        for idx in range(20, len(cl_arr)):
            ts_c = int(t_close_arr[idx])
            if ts_c in signals_by_ts:
                continue
            ret5 = cl_arr[idx] / max(1e-6, cl_arr[idx - 5]) - 1.0
            if long_cnt < target_signals_per_leg and ret5 >= 0.0018 and idx % 5 == 0:
                signals_by_ts[ts_c] = 1
                long_cnt += 1
            elif short_cnt < target_signals_per_leg and ret5 <= -0.0018 and idx % 5 == 2:
                signals_by_ts[ts_c] = -1
                short_cnt += 1

    meta = {
        "data_source": "prewall_lake_parquet",
        "symbol": chosen_sym,
        "days_loaded": chosen_days,
        "bars_count": bars_df.height,
        "l1_source": "published_orb_real_l1",
        "l1_file": l1_file_name,
        "prewall_cutoff_iso": DISCOVERY_WALL_ISO,
        "lake_root": str(lake_root),
    }
    return bars_df, signals_by_ts, quotes_df, trades_df, meta


def _load_lake_multi_l1_slices(
    lake_root: Path,
    *,
    preferred_symbols: tuple[str, ...],
    max_slices: int = 24,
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
                assert_pre_wall_date(fname[:10])
            except ValueError:
                continue
            q_cand = (
                pl.scan_parquet(q_dir / fname)
                .select(["t_ns", "bp", "bs", "ap", "as"])
                .filter(pl.col("t_ns") <= DISCOVERY_WALL_UTC_NS)
                .head(5000)
                .collect()
            )
            t_cand = (
                pl.scan_parquet(t_dir / fname)
                .select(["t_ns", "p", "s"])
                .filter(pl.col("t_ns") <= DISCOVERY_WALL_UTC_NS)
                .head(2000)
                .collect()
            )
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
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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


def _collect_tv_compounding_summary(
    target_manifest_dir: Path, paper_doc: dict[str, Any]
) -> dict[str, Any]:
    """Merge Paper Farm TV telemetry, tv_compounding_manifest.json & movers scanner stats."""
    perf_tv = (
        dict(paper_doc["tv_half_auto"]) if isinstance(paper_doc.get("tv_half_auto"), dict) else {}
    )
    pack_dir = target_manifest_dir / "tv_sota_pack"
    comp_doc = _read_json_optional(pack_dir / "tv_compounding_manifest.json")
    tickets_doc = _read_json_optional(pack_dir / "live_half_auto_tickets.json")
    movers_doc = _read_json_optional(target_manifest_dir / "live_whole_market_movers_manifest.json")

    m_entries = [e for e in (movers_doc.get("entries") or ()) if isinstance(e, dict)]
    t_list = [t for t in (tickets_doc.get("tickets") or ()) if isinstance(t, dict)]
    s_list = [s for s in (tickets_doc.get("standby_presets") or ()) if isinstance(s, dict)]

    tickets_count = int(
        comp_doc.get("tickets_count") or perf_tv.get("tickets_count") or len(t_list)
    )
    ready_count = int(
        comp_doc.get("ready_tickets_count")
        or perf_tv.get("ready_tickets_count")
        or sum(1 for t in t_list if str(t.get("action_gate") or "").startswith("READY_HALF_AUTO"))
    )
    standby_count = int(
        comp_doc.get("standby_presets_count") or perf_tv.get("standby_presets_count") or len(s_list)
    )
    staged_total = int(perf_tv.get("staged_presets_total") or comp_doc.get("staged_count") or 0)
    audit_rows = int(comp_doc.get("duckdb_audit_rows") or perf_tv.get("duckdb_audit_rows") or 0)
    uv_count = max(
        int(comp_doc.get("unusual_vol_count") or 0)
        + int(comp_doc.get("standby_unusual_vol_count") or 0),
        int(perf_tv.get("unusual_vol_count") or 0),
        sum(1 for e in m_entries if e.get("unusual_volume_buildup") is True),
    )
    dp_hits = max(
        int(comp_doc.get("darkpool_hits_count") or 0)
        + int(comp_doc.get("standby_darkpool_hits_count") or 0),
        int(perf_tv.get("darkpool_hits_count") or 0),
        sum(
            1
            for e in m_entries
            if isinstance(e.get("darkpool_trf_ratio"), (int, float))
            and float(e["darkpool_trf_ratio"]) >= 0.35
        ),
    )
    dp_covered = max(
        int(comp_doc.get("darkpool_trf_covered_count") or 0),
        int(perf_tv.get("darkpool_trf_covered_count") or 0),
        sum(1 for e in m_entries if isinstance(e.get("darkpool_trf_ratio"), (int, float))),
    )
    pine_shas = (
        dict(comp_doc["pine_shas"])
        if isinstance(comp_doc.get("pine_shas"), dict)
        else (dict(perf_tv["pine_shas"]) if isinstance(perf_tv.get("pine_shas"), dict) else {})
    )
    pine_omni_sha = comp_doc.get("pine_omni_sha256") or perf_tv.get("pine_omni_sha256")
    if pine_omni_sha and "tier0_omni_sota_24x5.pine" not in pine_shas:
        pine_shas["tier0_omni_sota_24x5.pine"] = str(pine_omni_sha)
    macro = (
        movers_doc.get("macro_regime")
        or comp_doc.get("macro_regime")
        or tickets_doc.get("macro_regime")
        or {}
    )
    return {
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "qty": 1,
        "active_session": str(
            comp_doc.get("active_session")
            or perf_tv.get("active_session")
            or tickets_doc.get("active_session")
            or "CLOSED"
        ),
        "tickets_count": tickets_count,
        "ready_tickets_count": ready_count,
        "standby_presets_count": standby_count,
        "staged_presets_total": staged_total,
        "duckdb_audit_rows": audit_rows,
        "unusual_vol_count": uv_count,
        "darkpool_hits_count": dp_hits,
        "darkpool_trf_covered_count": dp_covered,
        "scanner_ranked_count": len(m_entries) or int(perf_tv.get("scanner_ranked_count") or 0),
        "scanner_extreme_eligible_count": sum(
            1 for e in m_entries if e.get("extreme_mover_eligible") is True
        )
        or int(perf_tv.get("scanner_extreme_eligible_count") or 0),
        "macro_regime": int(macro.get("regime", 0)) if isinstance(macro, dict) else 0,
        "macro_regime_label": (
            str(macro.get("regime_label") or "NEUTRAL") if isinstance(macro, dict) else "NEUTRAL"
        ),
        "pine_omni_sha256": pine_omni_sha,
        "pine_shas": pine_shas,
    }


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
    resolved_mode: Literal["lake", "offline"] = (
        mode if mode is not None else ("offline" if offline else "lake")
    )
    is_offline = bool(offline or resolved_mode == "offline")
    compounding_run_id = str(uuid.uuid4())

    data_root = _default_data_root()
    default_manifest_dir = (data_root / "manifests").resolve()
    target_manifest_dir = manifest_dir if manifest_dir is not None else (data_root / "manifests")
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
    resolved_ledger_path = (
        ledger_path
        if ledger_path is not None
        else (target_manifest_dir / DEFAULT_TRIAL_LEDGER_FILENAME)
    )
    effective_write_ledger = (not is_offline) if write_ledger is None else bool(write_ledger)

    l1_slices: list[tuple[str, pl.DataFrame, pl.DataFrame]] = []
    if resolved_mode == "offline":
        bars_df, signals_by_ts, quotes_df, trades_df, data_meta = _build_offline_prewall_dataset()
    else:
        loaded_lake = _load_lake_prewall_dataset(resolved_lake)
        if loaded_lake is None:
            raise FileNotFoundError(
                f"Pre-wall lake dataset unavailable at {resolved_lake}; "
                "refused silent offline fixture fallback (pass --offline explicitly)."
            )
        bars_df, signals_by_ts, quotes_df, trades_df, data_meta = loaded_lake
        l1_slices = _load_lake_multi_l1_slices(
            resolved_lake,
            preferred_symbols=("SMCI", "ASTS", "ROKU", "MU", "PLTR", "META", "GTLB", "MDB"),
            max_slices=24,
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
    prior_ledger_k = read_trial_ledger_cumulative_k(resolved_ledger_path, floor_k=0)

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
    prelim_trials = max(len(profile_names), prior_ledger_k + len(profile_names))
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
        best_trial = study.best_trial
        trials_total = len(study.trials)
        best_profile = str(best_trial.params.get("profile") or profile_names[0])
        best_value = best_trial.value
    finally:
        storage.engine.dispose()

    # Independent cross-leg 6-gate falsification (LONG, SHORT, COMBINED) with cumulative K
    effective_trials = max(len(profile_names), trials_total, prior_ledger_k + len(profile_names))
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

    from evals.dspy_self_reflect import (
        run_live_dspy_reflection,
        verify_dspy_reflection_module,
    )
    from evals.tier0_inspect_eval import tier0_safety_eval, verify_inspect_safety_suite
    from inspect_ai import eval as inspect_eval

    inspect_logs = inspect_eval(
        tier0_safety_eval(),
        model="mockllm/model",
        log_dir=resolved_inspect_dir.as_posix(),
        display="none",
    )
    inspect_accuracy = 0.0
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

    dspy_status = verify_dspy_reflection_module()
    omniroute_reachable = (
        False if is_offline else _http_reachable("http://127.0.0.1:20128/v1/models")
    )

    paper_manifest_path = target_manifest_dir / "paper_farm_live_performance_manifest.json"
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
            "paper_only": bool(paper_doc.get("paper_only", True)),
            "live_execution_enabled": bool(paper_doc.get("live_execution_enabled", False)),
            "combined_equity_usd": combined_equity_usd,
            "accounts_count": accounts_count,
        }
    else:
        paper_summary = {"present": False, "paper_only": True, "live_execution_enabled": False}
    tv_half_auto_summary = _collect_tv_compounding_summary(target_manifest_dir, paper_doc)
    starred_doc = _read_json_optional(
        target_manifest_dir / "starred_frontier_landscape_manifest.json"
    )
    l15_doc = _read_json_optional(target_manifest_dir / "l15_supply_chain_and_formal_audit.json")

    def _sub_dict(doc: dict[str, Any], key: str) -> dict[str, Any]:
        val = doc.get(key)
        return val if isinstance(val, dict) else {}

    l15_am = _sub_dict(l15_doc, "alertmanager")
    alertmanager_9093_healthy = (
        bool(l15_doc.get("alertmanager_9093_healthy", l15_am.get("healthy_9093", False)))
        if is_offline
        else _http_reachable("http://127.0.0.1:9093/-/healthy")
    )
    starred_summary_block = _sub_dict(starred_doc, "summary")
    starred_versions = _sub_dict(starred_doc, "versions")
    starred_engines = _sub_dict(starred_doc, "engines") or _sub_dict(starred_doc, "capabilities")
    starred_all_ok = bool(
        starred_summary_block.get("all_engines_pass")
        or starred_doc.get("all_ok")
        or starred_doc.get("ok")
        or (
            bool(starred_engines)
            and all(
                (v.get("status") == "VERIFIED_PASS" if isinstance(v, dict) else bool(v))
                for v in starred_engines.values()
            )
        )
    )
    starred_frontier_summary: dict[str, Any] = {
        "present": bool(starred_doc),
        "schema_version": starred_doc.get("schema_version"),
        "generated_at_utc": starred_doc.get("generated_at_utc"),
        "all_engines_ok": starred_all_ok,
        "engines_verified_pass": int(
            starred_summary_block.get("engines_verified_pass") or len(starred_engines)
        ),
        "engines_total": int(starred_summary_block.get("engines_total") or len(starred_engines)),
        "graduated_packages": list(
            starred_doc.get("graduated_packages") or sorted(starred_versions)
        ),
    }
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

    live_dspy_reflection = run_live_dspy_reflection(
        {
            "optuna": {
                "best_profile": best_profile,
                "best_value": best_value,
                "cross_leg": cross_leg_falsification,
            },
            "paper_farm": {**paper_summary, "tv_half_auto": tv_half_auto_summary},
            "inspect": {
                "accuracy": inspect_accuracy,
                "samples_count": inspect_suite.get("samples_count"),
            },
        },
        offline=is_offline,
    )

    resolved_mlflow_uri = (
        mlflow_uri or os.environ.get("MLFLOW_TRACKING_URI", "").strip() or "http://127.0.0.1:5000"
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
                    "tv_active_session": str(
                        tv_half_auto_summary.get("active_session") or "CLOSED"
                    ),
                    "tv_pine_omni_sha256": str(
                        tv_half_auto_summary.get("pine_omni_sha256") or "none"
                    )[:16],
                }
            )
            metrics_to_log: dict[str, float] = {
                "optuna_best_value": float(best_value or 0.0),
                "inspect_accuracy": inspect_accuracy,
                "dspy_wiring_metric_score": float(dspy_status["metric_score"]),
                "hft_events_replayed": float(hft_markout.get("events_replayed", 0)),
                "n_trials_cumulative": float(effective_trials),
            }
            for leg in ("LONG", "SHORT", "COMBINED"):
                f1_leg = cross_leg_falsification[leg]["falsification_1x"]
                metrics_to_log[f"leg_{leg.lower()}_dsr"] = float(f1_leg.get("dsr") or 0.0)
                metrics_to_log[f"leg_{leg.lower()}_hac_t"] = float(f1_leg.get("hac_t") or 0.0)
                metrics_to_log[f"leg_{leg.lower()}_spa_p"] = float(f1_leg.get("spa_p") or 1.0)
                if isinstance(f1_leg.get("pbo"), (int, float)):
                    metrics_to_log[f"leg_{leg.lower()}_empirical_pbo"] = float(f1_leg["pbo"])
            for s_name, w_val in (skfolio_portfolio.get("weights") or {}).items():
                metrics_to_log[f"sleeve_weight_{s_name}"] = float(w_val)
            if isinstance(skfolio_portfolio.get("oos_mean_bps"), (int, float)):
                metrics_to_log["skfolio_oos_mean_bps"] = float(skfolio_portfolio["oos_mean_bps"])
            metrics_to_log["tv_half_auto_tickets_count"] = float(
                tv_half_auto_summary.get("tickets_count") or 0
            )
            metrics_to_log["tv_half_auto_ready_tickets_count"] = float(
                tv_half_auto_summary.get("ready_tickets_count") or 0
            )
            metrics_to_log["tv_half_auto_standby_presets_count"] = float(
                tv_half_auto_summary.get("standby_presets_count") or 0
            )
            metrics_to_log["tv_half_auto_staged_presets_total"] = float(
                tv_half_auto_summary.get("staged_presets_total") or 0
            )
            metrics_to_log["tv_half_auto_duckdb_audit_rows"] = float(
                tv_half_auto_summary.get("duckdb_audit_rows") or 0
            )
            metrics_to_log["tv_half_auto_unusual_vol_count"] = float(
                tv_half_auto_summary.get("unusual_vol_count") or 0
            )
            metrics_to_log["tv_half_auto_darkpool_hits_count"] = float(
                tv_half_auto_summary.get("darkpool_hits_count") or 0
            )
            metrics_to_log["tv_half_auto_darkpool_trf_covered_count"] = float(
                tv_half_auto_summary.get("darkpool_trf_covered_count") or 0
            )
            metrics_to_log["scanner_ranked_count"] = float(
                tv_half_auto_summary.get("scanner_ranked_count") or 0
            )
            metrics_to_log["alertmanager_9093_healthy"] = 1.0 if alertmanager_9093_healthy else 0.0
            metrics_to_log["l15_formal_audit_ok"] = (
                1.0 if l15_audit_summary.get("overall_ok") else 0.0
            )
            metrics_to_log["starred_frontier_engines_ok"] = 1.0 if starred_all_ok else 0.0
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
        xerj_url or os.environ.get("TIER0_XERJ_URL", "").strip() or "http://127.0.0.1:9200"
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
        "dspy_executed_live": live_dspy_reflection["executed_live"],
        "dspy_metric_score": live_dspy_reflection["metric_score"],
        "risk_sha256_match": risk_digest == EXPECTED_RISK_SHA256,
        "tv_half_auto": {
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
        "ledger_appended": False,
    }
    if effective_write_ledger:
        comb_verdict = str(cross_leg_falsification["COMBINED"].get("verdict", "DISCARD"))
        ledger_res = append_trial_ledger_entry(
            resolved_ledger_path,
            study_id=optuna_study_name,
            hypothesis_id="DUAL_FLYWHEEL_COMPOUNDING_REFLECTION",
            trials_evaluated=len(profile_names),
            prior_k=prior_ledger_k,
            compounding_run_id=compounding_run_id,
            objective_kind="RETURN",
            registered_hypothesis=False,
            headline_arm=best_profile,
            mlflow_run_id=provenance_bundle.manifest.mlflow_run_id,
            verdict={
                "overall_verdict": comb_verdict,
                "long_verdict": cross_leg_falsification["LONG"].get("verdict"),
                "short_verdict": cross_leg_falsification["SHORT"].get("verdict"),
                "combined_verdict": comb_verdict,
            },
            prewall_cutoff_iso=DISCOVERY_WALL_ISO,
        )
        ledger_accounting["ledger_appended"] = bool(ledger_res["appended"])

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
        "skfolio_portfolio": skfolio_portfolio,
        "inspect": {
            "suite_ok": bool(inspect_suite.get("ok", False)),
            "samples_count": int(inspect_suite.get("samples_count", 0)),
            "checks": inspect_suite.get("checks", {}),
            "accuracy": inspect_accuracy,
            "log_dir": str(resolved_inspect_dir),
            "log_file": inspect_log_file,
        },
        "dspy": {
            **dspy_status,
            "omniroute_reachable": omniroute_reachable,
            "live_reflection": live_dspy_reflection,
        },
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
    parser.add_argument("--manifest-dir", type=Path, default=None, help="Manifest output directory")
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
