#!/usr/bin/env python3
"""Official MCP stdio server exposing Tier-0 NautilusTrader v2 & risk/research tools.

The same script also serves the Item 505 loopback read-only HTTP entry
(`--readonly-http`): a separate SDK 2.x server with exactly two read-only projections.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Any, Literal
from zoneinfo import ZoneInfo


def _apply_mcp_stdio_thread_bounds() -> None:
    """Cap idle thread pools for long-lived stdio MCP server processes."""
    if (
        __name__ != "__main__"
        or "--smoke" in sys.argv
        or "--self-check" in sys.argv
        or os.environ.get("TIER0_UNBOUNDED_THREADS", "").strip() == "1"
    ):
        return
    raw = os.environ.get("TIER0_MCP_THREADS", "2").strip()
    threads = raw if raw.isdigit() and int(raw) > 0 else "2"
    for key in (
        "POLARS_MAX_THREADS",
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "TOKIO_WORKER_THREADS",
    ):
        os.environ[key] = threads
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "0")


_apply_mcp_stdio_thread_bounds()

import duckdb  # noqa: E402
import polars as pl  # noqa: E402

try:  # SDK 1.x: the default groups, where edgartools[ai] still pins mcp<2
    from mcp.server.fastmcp import FastMCP  # noqa: E402

    _MCP_SDK_V2 = False
except ModuleNotFoundError:  # SDK 2.x renamed FastMCP to MCPServer (readonly-mcp, minimal)
    from mcp.server.mcpserver import (  # noqa: E402  # ty: ignore[import-not-found]
        MCPServer as FastMCP,
    )

    _MCP_SDK_V2 = True
from mcp.types import ToolAnnotations  # noqa: E402
from pydantic import StrictInt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from tier0_sota import conviction  # noqa: E402
from tier0_sota.discovery import (  # noqa: E402
    BAR_DURATION_NS,
    DISCOVERY_WALL_ISO,
    assert_pre_wall_date,
    load_minute_bars_day,
    previous_xnys_session,
)
from tier0_sota.engine import (  # noqa: E402
    SESSION_PROTECTION_24X5,
    VenueOrderIntent,
    build_sandbox_live_node,
    build_venue_live_node_config,
    build_venue_order_handle_spec,
    inspect_venue_capability,
    run_nautilus_signal_backtest,
    validate_venue_order_capability,
)
from tier0_sota.risk import (  # noqa: E402
    MAX_STOP_LOSS_PCT,
    Side,
    compute_capped_stop_price,
    size_position_by_risk,
)
from tier0_sota.tv.audit_status import (  # noqa: E402
    ORIGINAL_SYNTHETIC,
    BridgeAuditSource,
    ReleaseIdentity,
    TvBridgeAuditProjection,
    opt_in_local_bridge_audit_source,
    production_bridge_audit_source,
    synthetic_bridge_audit_source,
)
from tier0_sota.tv.bridge import (  # noqa: E402
    DEFAULT_MANIFEST_DIR,
    DEFAULT_STAGED_PATH,
    DEFAULT_WATCHLIST_PATH,
    _load_watchlist_manifest,
    _lookup_watchlist_entry,
    build_session_broker_metadata,
    compute_session_initial_stop,
    enrich_session_order_presets_with_broker_metadata,
    persist_staged_preset_record,
    refuse_live_endpoints,
    stage_tv_alert_preset,
    sync_active_session_stop_and_collar,
    validate_rth_oto_stop_feasibility,
    validate_session_preset_contract,
)
from tier0_sota.tv.tickets import (  # noqa: E402
    _extract_m4_early_mover_fields,
    _sort_by_m4_priority,
)


class LivePackageUnavailableError(RuntimeError):
    """`tier0_sota.live` cannot load here; the tools that need it report so when invoked."""


def _live(module: str) -> Any:
    """Import `tier0_sota.live.<module>` on first use, not at server start.

    The package's `__init__` imports `performance`, which needs `prometheus_client` from the
    observability group. Deferring the import lets a strict `--no-default-groups` environment
    start, initialize and list all twelve tools; a tool that needs the package then fails with
    this error naming the missing module instead of the whole server failing to start.
    """
    import importlib

    try:
        # The package first, every time: after one failed `__init__`, submodules it had
        # already loaded stay in `sys.modules`, and importing them directly would then
        # succeed or fail depending on call order.
        importlib.import_module("tier0_sota.live")
        return importlib.import_module(f"tier0_sota.live.{module}")
    except ModuleNotFoundError as exc:
        raise LivePackageUnavailableError(
            f"tier0_sota.live.{module} is unavailable in this environment: "
            f"{exc.name or 'a dependency'} is not installed (dependency group: observability)"
        ) from exc


def read_json_retry(path: Path, **kwargs: Any) -> Any:
    return _live("compounding_feedback").read_json_retry(path, **kwargs)


def read_json_dict_retry(path: Path) -> dict[str, Any] | None:
    return _live("compounding_feedback").read_json_dict_retry(path)


def build_symbol_24x5_session_presets(**kwargs: Any) -> dict[str, Any]:
    return _live("paper_farm").build_symbol_24x5_session_presets(**kwargs)


def resolve_alpaca_paper_venue_profile(*args: Any, **kwargs: Any) -> tuple[str, int]:
    return _live("paper_farm").resolve_alpaca_paper_venue_profile(*args, **kwargs)


_NY_TZ = ZoneInfo("America/New_York")
_DEFAULT_LAKE_ROOT = (
    Path("Z:/sota-data/prewall-lake")
    if os.name == "nt"
    else Path.home() / "sota-data" / "prewall-lake"
)
_DEFAULT_PERF_PATH = DEFAULT_MANIFEST_DIR / "paper_farm_live_performance_manifest.json"
_FALLBACK_PERF_PATH = DEFAULT_MANIFEST_DIR / "live_performance_manifest.json"
_FALLBACK_MOVERS_PATH = DEFAULT_MANIFEST_DIR / "live_whole_market_movers_manifest.json"
LOG = logging.getLogger(__name__)

mcp = FastMCP("tier0-nautilus-engine")
# MCP tool annotation hints: eleven tools only read local state; the staging tool rewrites
# the staged-ticket JSON and upserts the local DuckDB audit (no broker or network calls).
_READ_ONLY_LOCAL = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
_STAGES_LOCAL_TICKET = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False
)


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_engine_backbone_status(venue_profile: str = "IBKR_PAPER_4002") -> dict[str, Any]:
    """Return read-only Environment.SANDBOX LiveNode spec and 24/5 session metadata."""
    prof = validate_venue_order_capability(venue_profile)
    lcfg = build_venue_live_node_config(prof.venue_id)
    node = build_sandbox_live_node(venue_profile=prof.venue_id)
    try:
        env_name = node.environment.name
    finally:
        node.dispose()
    re_cfg = lcfg.risk_engine
    return {
        "native_engine": "nautilus_trader.live.node.LiveNode",
        "environment": env_name,
        "venue_profile": prof.venue_id,
        "broker_ports_open": 0,
        "paper_live_deployed": False,
        "live_execution_enabled": False,
        "risk_engine": {
            "bypass": bool(re_cfg.bypass),
            "max_order_submit_rate": str(re_cfg.max_order_submit_rate),
            "max_order_modify_rate": str(re_cfg.max_order_modify_rate),
        },
        "order_handle_spec": build_venue_order_handle_spec(prof.venue_id),
        "sessions_24x5": sorted(SESSION_PROTECTION_24X5.keys()),
        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def inspect_venue_profile(
    venue_profile: str = "IBKR_PAPER_4002",
    algo: str = "STOP_LIMIT",
    requested_rpm: int | None = None,
    require_24x5_overnight: bool = False,
    session: str = "RTH",
    trailing_schedule: str = "baseline",
    intent: VenueOrderIntent = "AUTONOMOUS_ENTRY",
) -> dict[str, Any]:
    """Inspect multi-venue RPM pacing, order-handle spec, algo support & ADR-0029 LIVE tier gate."""
    cap = inspect_venue_capability(
        venue_profile,
        algo=algo,
        requested_rpm=requested_rpm,
        require_24x5_overnight=require_24x5_overnight,
        intent=intent,
    )
    cap["order_handle_spec"] = build_venue_order_handle_spec(
        venue_profile, session=session, trailing_schedule=trailing_schedule
    )
    return cap


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def compute_risk_sized_stop(
    entry_price: str,
    side: str,
    equity: str,
    max_loss_pct: str = "0.0200",
    max_notional_pct: str = "0.10",
) -> dict[str, Any]:
    """Compute exact Decimal Rule-612 stop (<= 2.00% cap) and integer risk position size."""
    sd_raw = side.strip().upper()
    if sd_raw not in ("LONG", "SHORT"):
        raise ValueError(f"Unsupported side={side!r}; expected LONG or SHORT")
    sd: Side = "LONG" if sd_raw == "LONG" else "SHORT"
    e, eq = Decimal(entry_price), Decimal(equity)
    ml, mn = Decimal(max_loss_pct), Decimal(max_notional_pct)
    stop = compute_capped_stop_price(e, sd, max_loss_pct=ml)
    shares = size_position_by_risk(equity=eq, entry_price=e, stop_price=stop, max_notional_pct=mn)
    return {
        "entry_price": str(e),
        "side": sd,
        "capped_stop_price": str(stop),
        "shares": int(shares),
        "max_loss_pct": str(min(ml, MAX_STOP_LOSS_PCT)),
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def run_prewall_native_backbone_parity(
    symbol: str = "AAPL", day: str = "2026-10-15"
) -> dict[str, Any]:
    """Run deterministic pre-wall BacktestEngine + Environment.SANDBOX parity witness."""
    d = assert_pre_wall_date(day)
    sym = symbol.strip().upper() or "AAPL"
    t0_s = int(datetime(d.year, d.month, d.day, 9, 30, tzinfo=_NY_TZ).astimezone(UTC).timestamp())
    t0 = t0_s * 1_000_000_000
    closes = [100.0, 100.4, 101.2, 102.0, 102.5, 102.1]
    rows = [
        {
            "symbol": sym,
            "t_ns": t0 + i * BAR_DURATION_NS,
            "t_close_ns": t0 + (i + 1) * BAR_DURATION_NS,
            "o": closes[i - 1] if i > 0 else c,
            "h": max(closes[i - 1] if i > 0 else c, c) * 1.001,
            "l": min(closes[i - 1] if i > 0 else c, c) * 0.999,
            "c": c,
            "v": 20_000.0,
        }
        for i, c in enumerate(closes)
    ]
    df = pl.DataFrame(rows)
    sigs: dict[int, int] = {t0 + BAR_DURATION_NS: 1, t0 + 5 * BAR_DURATION_NS: 0}
    bt = run_nautilus_signal_backtest(df, sigs, fixed_qty=10, enable_24x5_trailing=True)
    sbx = build_venue_live_node_config("IBKR_PAPER_4002")
    live_refused = False
    try:
        validate_venue_order_capability("IBKR_LIVE_3000")
    except PermissionError:
        live_refused = True
    return {
        "overall_ok": bt.bars_processed == len(closes) and bt.stops_attached >= 1 and live_refused,
        "symbol": sym,
        "day": d.isoformat(),
        "sandbox_environment": sbx.environment.name,
        "broker_ports_open": 0,
        "paper_live_deployed": False,
        "live_execution_enabled": False,
        "live_profile_refused": live_refused,
        "bars_processed": bt.bars_processed,
        "stops_attached": bt.stops_attached,
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def check_prewall_pit_session(day: str = "2026-10-15") -> dict[str, Any]:
    """Validate pre-wall PIT date (<= 2026-10-15) and resolve prior XNYS session."""
    d = assert_pre_wall_date(day)
    prev = previous_xnys_session(d)
    return {
        "pre_wall_ok": True,
        "day": d.isoformat(),
        "prior_xnys_session": prev.isoformat(),
        "discovery_wall_iso": DISCOVERY_WALL_ISO,
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def evaluate_l1_queue_markout(
    symbol: str, day: str = "2026-10-15", side: str = "BUY", root: str | None = None
) -> dict[str, Any]:
    """Run pre-wall Rust hftbacktest RiskAdverseQueueModel L1 markout when lake files exist."""
    d = assert_pre_wall_date(day)
    sd = side.strip().upper()
    if sd not in ("BUY", "SELL"):
        raise ValueError(f"Unsupported side={side!r}; expected BUY or SELL")
    sym = symbol.strip().upper()
    base = Path(root) if root else _DEFAULT_LAKE_ROOT
    q_dir = base / "published-orb" / "quotes" / sym
    t_dir = base / "published-orb" / "trades" / sym
    q_files = sorted(q_dir.glob(f"{d.isoformat()}_*.parquet")) if q_dir.is_dir() else []
    t_files = sorted(t_dir.glob(f"{d.isoformat()}_*.parquet")) if t_dir.is_dir() else []
    if not q_files or not t_files:
        return {"ok": False, "error": f"Missing L1 quotes/trades for {sym} on {d.isoformat()}"}
    q_df = pl.scan_parquet([str(p) for p in q_files]).collect()
    t_df = pl.scan_parquet([str(p) for p in t_files]).collect()
    from tier0_sota.research import evaluate_hftbacktest_queue_markout

    res = evaluate_hftbacktest_queue_markout(q_df, t_df, symbol=sym, side=sd)
    return {"ok": True, **res}


_ADMITTED_WATCHLIST_SCHEMAS = frozenset(
    {
        "tier0.watchlist-manifest.v1",
        "tier0.whole-market-movers.v2",
        "tier0.live-half-auto-tickets.v1",
        "tier0.live-lane-preset-bundle.v1",
        "tier0.tv-compounding-manifest.v1",
        "tier0.tv-engine-coordination.v1",
        "tier0.tv-order-presets.v1",
        "tier0.staged-tv-presets.v1",
    }
)


_ALLOWED_WATCHLIST_FILENAMES = frozenset(
    {
        "live_watchlist_manifest.json",
        "live_whole_market_movers_manifest.json",
        "live_half_auto_tickets.json",
        "live_lane_order_preset_bundle.json",
        "tv_compounding_manifest.json",
        "tv_engine_coordination_manifest.json",
        "tv_order_presets.json",
        "staged_tv_presets.json",
    }
)
_ALLOWED_PERFORMANCE_FILENAMES = frozenset(
    {
        "paper_farm_live_performance_manifest.json",
        "live_performance_manifest.json",
        "perf.json",
    }
)
_ALLOWED_LIVE_TIER_FILENAMES = frozenset(
    {
        "live_account_tier1_telemetry_manifest.json",
        "lossless_coverage_manifest.json",
        "live_promotion_state.json",
        "paper_farm_execution_status.json",
        "1000rpm_lossless_workflow_manifest.json",
        "nonstop_compounding_loop_status.json",
        "live_whole_market_movers_manifest.json",
    }
)
_ALLOWED_TV_ECOSYSTEM_FILENAMES = frozenset(
    {
        "live_whole_market_movers_manifest.json",
        "multi_interval_sota_decision_manifest.json",
        "grand_market_ranking_manifest.json",
        "1000rpm_lossless_workflow_manifest.json",
        "tv_upstream_sota_convergence_manifest.json",
        "tv_alert_and_screener_blueprints.json",
        "tv_mcp_sync_receipt.json",
        "tv_grand_rank_alerts.json",
        "staged_tv_presets.json",
    }
)


def _resolve_data_root() -> Path:
    env_root = os.environ.get("TIER0_DATA_ROOT", "").strip()
    default_root = Path("Z:/sota-data") if os.name == "nt" else (Path.home() / "sota-data")
    return Path(env_root) if env_root else default_root


def _allowed_manifest_roots() -> tuple[Path, ...]:
    from tier0_sota.live.terminal_feed_store import resolve_terminal_manifest_dir

    data_root = _resolve_data_root()
    candidates = (
        resolve_terminal_manifest_dir(plane="paper").resolve(strict=False),
        resolve_terminal_manifest_dir(plane="live").resolve(strict=False),
        (data_root / "manifests").resolve(strict=False),
        (data_root / "live" / "manifests").resolve(strict=False),
        DEFAULT_MANIFEST_DIR.resolve(strict=False),
        Path(gettempdir()).resolve(strict=False),
    )
    return tuple(dict.fromkeys(candidates))


def _resolve_confined_manifest_path(
    raw_path: str | Path,
    *,
    allowed_filenames: frozenset[str],
    allowed_roots: tuple[Path, ...] | None = None,
) -> Path:
    """Resolve `raw_path` with realpath and confine to approved manifest roots & filenames."""
    raw = Path(raw_path)
    if ".." in raw.parts:
        raise PermissionError(f"Refused manifest path with parent traversal: {raw_path!r}")
    target = raw.expanduser().resolve(strict=False)
    if target.name not in allowed_filenames:
        raise PermissionError(f"Refused unapproved manifest filename: {target.name!r}")
    roots = allowed_roots if allowed_roots is not None else _allowed_manifest_roots()
    if not any(target.is_relative_to(root) for root in roots):
        raise PermissionError(f"Refused manifest path outside allowed roots: {target}")
    return target


def _read_optional_json_dict(path: Path) -> dict[str, Any] | None:
    """An optional manifest as a dict; ``None`` when missing, corrupt or not a JSON object.

    The supervisors rewrite their manifests every few seconds, and on the manifest mount a file
    being replaced is absent or empty for a few milliseconds: the read is retried before a
    manifest that exists is reported as missing.
    """
    return read_json_dict_retry(path)


def _summarize_movers_by_side(movers_doc: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(movers_doc, Mapping):
        return {
            "ranked_count": 0,
            "early_long_count": 0,
            "early_short_count": 0,
            "eligible_long_count": 0,
            "eligible_short_count": 0,
            "macro_regime": None,
            "macro_regime_label": None,
        }
    entries = [r for r in (movers_doc.get("entries") or ()) if isinstance(r, Mapping)]
    early_rows = [
        r for r in (movers_doc.get("early_stage_ignition_movers") or ()) if isinstance(r, Mapping)
    ]
    full_rows = [
        r for r in (movers_doc.get("full_market_top_movers") or ()) if isinstance(r, Mapping)
    ]
    by_sym: dict[str, dict[str, Any]] = {}
    for row in (*full_rows, *early_rows, *entries):
        sym = str(row.get("symbol") or "").strip().upper()
        if sym:
            by_sym.setdefault(sym, {}).update(dict(row))
    early_long = 0
    early_short = 0
    eligible_long = 0
    eligible_short = 0
    for row in by_sym.values():
        side_up = str(row.get("side") or "BUY").strip().upper()
        is_short = side_up in {"SELL", "SHORT"}
        stage_up = " ".join(
            str(row.get(k) or "") for k in ("stage", "setup_archetype", "potential_category")
        ).upper()
        if (
            row.get("early_ignition_detected")
            or row.get("premarket_ignition")
            or "EARLY" in stage_up
            or "IGNITION" in stage_up
            or "REVERSAL" in stage_up
            or "AVWAP" in stage_up
        ):
            if is_short:
                early_short += 1
            else:
                early_long += 1
        if row.get("extreme_mover_eligible") is True:
            if is_short:
                eligible_short += 1
            else:
                eligible_long += 1
    raw_macro = movers_doc.get("macro_regime")
    macro: Mapping[str, Any] = raw_macro if isinstance(raw_macro, Mapping) else {}
    return {
        "ranked_count": int(movers_doc.get("ranked_count") or len(entries)),
        "early_stage_ignition_count": len(early_rows),
        "early_long_count": early_long,
        "early_short_count": early_short,
        "eligible_long_count": eligible_long,
        "eligible_short_count": eligible_short,
        "macro_regime": macro.get("regime"),
        "macro_regime_label": macro.get("regime_label"),
    }


def _read_confined_sibling_json_dict(base_dir: Path, filename: str) -> dict[str, Any] | None:
    """Read a sibling JSON dict only when resolved path stays confined within `base_dir`."""
    base_resolved = base_dir.resolve(strict=False)
    candidate = base_dir / filename
    if not candidate.resolve(strict=False).is_relative_to(base_resolved):
        return None
    return _read_optional_json_dict(candidate)


def _summarize_adr0040_e2e_doc(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact sanitized ADR-0040 E2E receipt summary without paths or secrets."""
    raw_tiers = doc.get("auto_leverage_tiers")
    raw_symbols = doc.get("symbols")
    symbols = (
        [str(s).strip().upper() for s in raw_symbols if isinstance(s, str) and s.strip()]
        if isinstance(raw_symbols, list)
        else []
    )
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "mode": doc.get("mode"),
        "account": doc.get("account"),
        "session": doc.get("session"),
        "session_mode": doc.get("session_mode"),
        "target_symbol": doc.get("target_symbol"),
        "symbols": symbols,
        "verdict": doc.get("verdict"),
        "orders_placed_count": doc.get("orders_placed_count"),
        "unprotected_shares_count": doc.get("unprotected_shares_count"),
        "all_shares_protected": doc.get("all_shares_protected"),
        "target_symbol_flat_after_cleanup": doc.get("target_symbol_flat_after_cleanup"),
        "paper_only": doc.get("paper_only"),
        "live_execution_enabled": doc.get("live_execution_enabled"),
        "risk_kernel_sha256_ok": doc.get("risk_kernel_sha256_ok"),
        "climax_reconcile_reverse_triggered": doc.get("climax_reconcile_reverse_triggered"),
        "auto_leverage_tiers": dict(raw_tiers) if isinstance(raw_tiers, Mapping) else None,
    }


def _summarize_persymbol_playback_doc(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Return compact pre-wall playback summary omitting full `per_symbol_profiles`."""
    raw_cohort = doc.get("cohort_breakdown")
    raw_bear = doc.get("bear_regime_2022_2023_crosscheck")
    bear_summary: dict[str, Any] | None = None
    if isinstance(raw_bear, Mapping):
        raw_agg = raw_bear.get("aggregate")
        bear_summary = {
            "symbol_count": raw_bear.get("symbol_count"),
            "aggregate": dict(raw_agg) if isinstance(raw_agg, Mapping) else None,
        }
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "prewall_cutoff_iso": doc.get("prewall_cutoff_iso"),
        "strict_causal_pit": doc.get("strict_causal_pit"),
        "zero_postwall_data": doc.get("zero_postwall_data"),
        "paper_only": doc.get("paper_only"),
        "live_execution_enabled": doc.get("live_execution_enabled"),
        "symbol_count": doc.get("symbol_count"),
        "max_observed_bar_close_utc": doc.get("max_observed_bar_close_utc"),
        "cohort_breakdown": dict(raw_cohort) if isinstance(raw_cohort, Mapping) else None,
        "bear_regime_2022_2023_crosscheck": bear_summary,
    }


def _summarize_compounding_doc(comp_doc: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(comp_doc, Mapping):
        return {"present": False, "overall_verdict": None, "cycles_completed": 0}
    raw_totals = comp_doc.get("compounding_totals")
    totals: Mapping[str, Any] = raw_totals if isinstance(raw_totals, Mapping) else {}
    return {
        "present": True,
        "schema_version": comp_doc.get("schema_version"),
        "completed_at_utc": comp_doc.get("completed_at_utc"),
        "next_scheduled_utc": comp_doc.get("next_scheduled_utc"),
        "interval_secs": comp_doc.get("interval_secs"),
        "iteration": int(comp_doc.get("iteration") or 0),
        "overall_verdict": comp_doc.get("overall_verdict"),
        "cycles_completed": int(totals.get("cycles_completed") or 0),
        "optuna_trials_total": int(totals.get("optuna_trials_total") or 0),
        "mlflow_runs_logged": int(totals.get("mlflow_runs_logged") or 0),
        "tca_rows_calibrated": int(totals.get("tca_rows_calibrated") or 0),
        "xerj_lessons_pushed": int(totals.get("xerj_lessons_pushed") or 0),
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_live_watchlist_manifest(manifest_path: str | None = None) -> dict[str, Any]:
    """Read live watchlist, movers, preset bundle, or TV compounding manifest fail-closed."""
    env_p = os.environ.get("TIER0_WATCHLIST_MANIFEST") or os.environ.get(
        "TIER0_LIVE_WATCHLIST_MANIFEST"
    )
    default_p = (
        DEFAULT_WATCHLIST_PATH if DEFAULT_WATCHLIST_PATH.is_file() else _FALLBACK_MOVERS_PATH
    )
    raw_target = manifest_path or env_p
    try:
        target = (
            _resolve_confined_manifest_path(
                raw_target, allowed_filenames=_ALLOWED_WATCHLIST_FILENAMES
            )
            if raw_target is not None
            else default_p.resolve(strict=False)
        )
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        data = read_json_retry(target)
    except LivePackageUnavailableError as exc:
        return {"ok": False, "error": str(exc)}
    except FileNotFoundError:
        return {"ok": False, "error": f"Watchlist manifest not found: {target}"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid watchlist manifest JSON: {exc}"}
    if not isinstance(data, dict):
        return {"ok": False, "error": "Invalid watchlist manifest JSON: expected object"}
    schema = data.get("schema_version")
    if schema not in _ADMITTED_WATCHLIST_SCHEMAS:
        return {"ok": False, "error": f"Unexpected schema_version: {schema!r}"}
    res: dict[str, Any] = {"ok": True, "manifest_path": str(target), **data}
    if schema == "tier0.whole-market-movers.v2":
        tv_sync: dict[str, Any] = {}
        bundle = _read_optional_json_dict(target.parent / "live_lane_order_preset_bundle.json")
        if bundle is not None:
            tv_sync["preset_bundle_count"] = len(bundle.get("top_potential_symbols") or ())
            tv_sync["tca_calibration_ok"] = bool(bundle.get("tca_calibration_ok", True))
        comp = _read_optional_json_dict(
            target.parent / "tv_sota_pack" / "tv_compounding_manifest.json"
        )
        if comp is not None:
            tv_sync["tv_compounding"] = comp
        tickets = _read_optional_json_dict(
            target.parent / "tv_sota_pack" / "live_half_auto_tickets.json"
        )
        if tickets is not None:
            tv_sync["tickets_count"] = len(tickets.get("tickets") or ())
            tv_sync["standby_presets_count"] = len(tickets.get("standby_presets") or ())
        coord = _read_optional_json_dict(
            target.parent / "tv_sota_pack" / "tv_engine_coordination_manifest.json"
        )
        if coord is not None:
            tv_sync["tv_engine_coordination"] = coord
        staged_doc = _read_optional_json_dict(
            target.parent / "tv_sota_pack" / "staged_tv_presets.json"
        )
        if staged_doc is not None:
            staged_rows = [
                row
                for row in (staged_doc.get("presets") or ())
                if isinstance(row, Mapping) and row.get("symbol")
            ]
            tv_sync["staged_tv_presets_count"] = len(staged_rows)
            tv_sync["staged_tv_presets"] = [
                {
                    "alert_id": row.get("alert_id"),
                    "symbol": row.get("symbol"),
                    "side": row.get("side"),
                    "session": row.get("session"),
                    "venue_profile": row.get("venue_profile"),
                    "order_type": row.get("order_type"),
                    "min_trailing_pct": row.get("min_trailing_pct"),
                    "semi_auto_confirmed": bool(row.get("semi_auto_confirmed", False)),
                    "sessions_covered": sorted(
                        (row.get("session_order_presets") or {}).keys()
                        if isinstance(row.get("session_order_presets"), Mapping)
                        else ()
                    ),
                }
                for row in staged_rows
            ]
        order_presets_doc = _read_optional_json_dict(
            target.parent / "tv_sota_pack" / "tv_order_presets.json"
        )
        if order_presets_doc is not None:
            cards = order_presets_doc.get("symbol_order_cards") or ()
            tv_sync["tv_order_presets_count"] = len(cards)
            tv_sync["tv_order_presets_venue_profile"] = order_presets_doc.get("venue_profile")
            tv_sync["tv_order_presets_sessions"] = sorted(SESSION_PROTECTION_24X5.keys())
        early_summary = _summarize_movers_by_side(data)
        tv_sync["early_movers_by_side"] = early_summary
        tv_sync["lossless_trailing_profile"] = "4_TIER_LOSSLESS_PROGRESSIVE"
        rankings_src: list[Mapping[str, Any]] = []
        if tickets is not None and isinstance(tickets.get("tickets"), list):
            rankings_src = [
                r for r in tickets["tickets"] if isinstance(r, Mapping) and r.get("symbol")
            ]
        elif isinstance(data.get("entries"), list):
            rankings_src = [
                r for r in data["entries"] if isinstance(r, Mapping) and r.get("symbol")
            ]
        rankings = [
            {
                "symbol": str(r["symbol"]).strip().upper(),
                **_extract_m4_early_mover_fields(r),
            }
            for r in _sort_by_m4_priority(rankings_src)
        ]
        tv_sync["early_mover_rankings"] = rankings
        res["early_movers_by_side"] = early_summary
        res["early_mover_rankings"] = rankings
        res["lossless_trailing_profile"] = "4_TIER_LOSSLESS_PROGRESSIVE"
        if tv_sync:
            res["tv_sync"] = tv_sync
    elif schema == "tier0.watchlist-manifest.v1":
        wl_entries = [
            r for r in (data.get("entries") or ()) if isinstance(r, Mapping) and r.get("symbol")
        ]
        res["lossless_trailing_profile"] = "4_TIER_LOSSLESS_PROGRESSIVE"
        res["early_mover_rankings"] = [
            {
                "symbol": str(r["symbol"]).strip().upper(),
                **_extract_m4_early_mover_fields(r),
            }
            for r in _sort_by_m4_priority(wl_entries)
        ]
    return res


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_live_performance_manifest(manifest_path: str | None = None) -> dict[str, Any]:
    """Read Paper Farm live performance manifest JSON fail-closed with sibling TV sync."""
    env_p = os.environ.get("TIER0_PERFORMANCE_MANIFEST") or os.environ.get(
        "TIER0_LIVE_PERFORMANCE_MANIFEST"
    )
    default_p = _DEFAULT_PERF_PATH if _DEFAULT_PERF_PATH.is_file() else _FALLBACK_PERF_PATH
    raw_target = manifest_path or env_p
    try:
        target = (
            _resolve_confined_manifest_path(
                raw_target, allowed_filenames=_ALLOWED_PERFORMANCE_FILENAMES
            )
            if raw_target is not None
            else default_p.resolve(strict=False)
        )
    except PermissionError as exc:
        return {"ok": False, "error": str(exc)}
    try:
        data = read_json_retry(target)
    except LivePackageUnavailableError as exc:
        return {"ok": False, "error": str(exc)}
    except FileNotFoundError:
        return {"ok": False, "error": f"Performance manifest not found: {target}"}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"Invalid performance manifest JSON: {exc}"}
    if not isinstance(data, dict):
        return {"ok": False, "error": "Invalid performance manifest JSON: expected object"}
    schema = data.get("schema_version")
    if not isinstance(schema, str) or not schema.startswith("tier0."):
        return {"ok": False, "error": f"Unexpected schema_version: {schema!r}"}
    res: dict[str, Any] = {"ok": True, **data}
    comp = _read_optional_json_dict(target.parent / "tv_sota_pack" / "tv_compounding_manifest.json")
    if comp is not None:
        res["tv_compounding"] = comp
    coord = _read_optional_json_dict(
        target.parent / "tv_sota_pack" / "tv_engine_coordination_manifest.json"
    )
    if coord is not None:
        res["tv_engine_coordination"] = coord
    exe = _read_optional_json_dict(target.parent / "paper_farm_execution_status.json")
    if exe is not None:
        res["execution_status_snapshot"] = exe
    wf = _read_optional_json_dict(target.parent / "1000rpm_lossless_workflow_manifest.json")
    if wf is not None:
        res["workflow_1000rpm"] = {
            **_summarize_workflow_health(wf),
            "micro_live_1share_enabled": bool(wf.get("micro_live_1share_enabled", False)),
            "micro_live_max_qty": int(wf.get("micro_live_max_qty") or 1),
            "venues": wf.get("venues"),
            "movers_summary": wf.get("movers_summary"),
            "compounding_status": wf.get("compounding_status"),
        }
    comp_loop = _read_optional_json_dict(target.parent / "nonstop_compounding_loop_status.json")
    if comp_loop is not None:
        res["compounding_status"] = _summarize_compounding_doc(comp_loop)
    adr0040_doc = _read_confined_sibling_json_dict(
        target.parent, "adr0040_real_order_placed_e2e_manifest.json"
    )
    if adr0040_doc is not None:
        res["adr0040_real_order_e2e"] = _summarize_adr0040_e2e_doc(adr0040_doc)
    playback_doc = _read_confined_sibling_json_dict(
        target.parent, "persymbol_mtf_volume_playback_quality_manifest.json"
    )
    if playback_doc is not None:
        res["persymbol_mtf_playback_quality"] = _summarize_persymbol_playback_doc(playback_doc)
    return res


def _parse_utc_age_secs(
    raw_ts: Any,
    *,
    now_utc: datetime | None = None,
) -> float | None:
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        return None
    try:
        ts = datetime.fromisoformat(raw_ts)
    except ValueError:
        return None
    if ts.tzinfo is None:
        return None
    ref_now = now_utc.astimezone(UTC) if now_utc is not None else datetime.now(UTC)
    return (ref_now - ts.astimezone(UTC)).total_seconds()


def _summarize_workflow_health(
    wf_doc: Mapping[str, Any],
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Health verdict of the 1000 RPM workflow manifest with the predicates that set it.

    ``degraded_reasons`` are the exact predicates behind ``DEGRADED`` / ``INCOMPLETE`` (for
    example ``stale:paper_execution_status``). ``manifest_age_secs`` says how old that verdict
    is, so an operator can tell a current reason from one a stalled writer left behind.
    """
    raw_reasons = wf_doc.get("degraded_reasons")
    reasons = (
        sorted({r for r in raw_reasons if isinstance(r, str) and r})
        if isinstance(raw_reasons, (list, tuple))
        else []
    )
    age = _parse_utc_age_secs(wf_doc.get("generated_at_utc"), now_utc=now_utc)
    return {
        "manifest_health": wf_doc.get("manifest_health"),
        "degraded_reasons": reasons,
        "generated_at_utc": wf_doc.get("generated_at_utc"),
        "manifest_age_secs": round(age, 3) if age is not None else None,
    }


def _is_fresh_complete_coverage(
    coverage: Mapping[str, Any] | None,
    *,
    now_utc: datetime | None = None,
    max_age_secs: float = 60.0,
) -> tuple[bool, float | None]:
    if coverage is None:
        return False, None
    if coverage.get("complete") is not True:
        return False, None
    if coverage.get("orders_unreadable_accounts"):
        return False, None
    raw_unprot = coverage.get("unprotected_shares_count")
    if (
        isinstance(raw_unprot, bool)
        or not isinstance(raw_unprot, int | float)
        or not math.isfinite(float(raw_unprot))
        or float(raw_unprot) < 0.0
    ):
        return False, None
    if coverage.get("environment") != "LIVE":
        return False, None
    if coverage.get("paper_only") is not False:
        return False, None
    age_secs = _parse_utc_age_secs(coverage.get("generated_at_utc"), now_utc=now_utc)
    if age_secs is None:
        return False, None
    return (-5.0 <= age_secs <= max_age_secs), round(age_secs, 3)


def _coerce_cadence_float(raw: Any, *, account: str = "ALPACA_LIVE1") -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, Mapping):
        acct_u = account.strip().upper()
        for key, val in raw.items():
            if str(key).strip().upper() == acct_u and not isinstance(val, bool):
                try:
                    return round(float(val), 3)
                except (TypeError, ValueError):
                    return None
        nums: list[float] = []
        for val in raw.values():
            if val is None or isinstance(val, bool):
                continue
            try:
                fval = float(val)
                if math.isfinite(fval):
                    nums.append(fval)
            except (TypeError, ValueError):
                continue
        return round(min(nums), 3) if nums else None
    try:
        fval = float(raw)
        return round(fval, 3) if math.isfinite(fval) else None
    except (TypeError, ValueError):
        return None


def _resolve_dynamic_ratchet_cadence(
    live_exec: Mapping[str, Any] | None,
    exec_rb: Mapping[str, Any] | None,
    *,
    account: str = "ALPACA_LIVE1",
) -> float | None:
    if isinstance(exec_rb, Mapping):
        val = _coerce_cadence_float(exec_rb.get("dynamic_ratchet_cadence_secs"), account=account)
        if val is not None:
            return val
    if isinstance(live_exec, Mapping):
        return _coerce_cadence_float(live_exec.get("dynamic_ratchet_cadence_secs"), account=account)
    return None


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_live_tier_status_manifest() -> dict[str, Any]:
    """Read local ADR-0029 Tier-1 observer, coverage & Tier-3 merit manifests."""
    resolved_root = _resolve_data_root()
    obs_root = (resolved_root / "manifests").resolve(strict=False)
    live_root = (resolved_root / "live" / "manifests").resolve(strict=False)

    specs = (
        ("observer", obs_root / "live_account_tier1_telemetry_manifest.json", (obs_root,)),
        ("lossless_coverage", live_root / "lossless_coverage_manifest.json", (live_root,)),
        ("live_promotion_state", live_root / "live_promotion_state.json", (live_root,)),
    )
    loaded: dict[str, dict[str, Any] | None] = {}
    resolved_paths: dict[str, str] = {}
    refused: dict[str, str] = {}

    for label, candidate, roots in specs:
        try:
            confined = _resolve_confined_manifest_path(
                candidate,
                allowed_filenames=_ALLOWED_LIVE_TIER_FILENAMES,
                allowed_roots=roots,
            )
            resolved_paths[label] = str(confined)
            loaded[label] = _read_optional_json_dict(confined)
        except (PermissionError, LivePackageUnavailableError) as exc:
            resolved_paths[label] = str(candidate)
            loaded[label] = None
            refused[label] = str(exc)

    observer = loaded["observer"]
    coverage = loaded["lossless_coverage"]
    promotion = loaded["live_promotion_state"]

    optional_specs = (
        ("live_exec", live_root / "paper_farm_execution_status.json", (live_root,)),
        ("workflow_1000rpm", obs_root / "1000rpm_lossless_workflow_manifest.json", (obs_root,)),
        ("compounding_loop", obs_root / "nonstop_compounding_loop_status.json", (obs_root,)),
        ("movers", obs_root / "live_whole_market_movers_manifest.json", (obs_root,)),
    )
    opt_loaded: dict[str, dict[str, Any] | None] = {}
    for label, candidate, roots in optional_specs:
        try:
            confined = _resolve_confined_manifest_path(
                candidate,
                allowed_filenames=_ALLOWED_LIVE_TIER_FILENAMES,
                allowed_roots=roots,
            )
            opt_loaded[label] = _read_optional_json_dict(confined)
        except (PermissionError, LivePackageUnavailableError) as exc:
            opt_loaded[label] = None
            refused[label] = str(exc)

    live_exec = opt_loaded["live_exec"]
    wf_doc = opt_loaded["workflow_1000rpm"]
    comp_doc = opt_loaded["compounding_loop"]
    movers_doc = opt_loaded["movers"]

    missing = [
        label
        for label in ("observer", "lossless_coverage", "live_promotion_state")
        if loaded[label] is None
    ]

    tier3_legs: dict[str, dict[str, Any]] = {}
    raw_legs = (promotion or {}).get("legs")
    if isinstance(raw_legs, Mapping):
        for leg_name, leg_info in sorted(raw_legs.items()):
            if isinstance(leg_info, Mapping):
                tier3_legs[str(leg_name)] = {
                    "status": leg_info.get("status"),
                    "live_entry_eligible": bool(leg_info.get("live_entry_eligible", False)),
                    "latched": bool(leg_info.get("latched", False)),
                    "hold_reasons": list(leg_info.get("hold_reasons") or ()),
                }

    ref_now = datetime.now(UTC)
    coverage_fresh, coverage_age_secs = _is_fresh_complete_coverage(coverage, now_utc=ref_now)
    raw_observer_age = (
        _parse_utc_age_secs(observer.get("generated_at_utc"), now_utc=ref_now)
        if observer is not None
        else None
    )
    observer_age_secs = round(raw_observer_age, 3) if raw_observer_age is not None else None

    native_resting_unprotected: Any = None
    if observer is not None:
        if "native_resting_unprotected_shares" in observer:
            native_resting_unprotected = observer.get("native_resting_unprotected_shares")
        else:
            audit = observer.get("lossless_coverage_audit")
            if isinstance(audit, Mapping) and "native_resting_unprotected_shares" in audit:
                native_resting_unprotected = audit.get("native_resting_unprotected_shares")
            else:
                native_resting_unprotected = observer.get("live_unprotected_shares_count")

    observer_is_fresher = (
        observer is not None
        and raw_observer_age is not None
        and -5.0 <= raw_observer_age <= 60.0
        and coverage_age_secs is not None
        and raw_observer_age < coverage_age_secs
    )

    if coverage_fresh and coverage is not None and not observer_is_fresher:
        unprotected_shares = coverage.get("unprotected_shares_count")
        unprotected_shares_source: str | None = "lossless_coverage"
    elif observer is not None:
        unprotected_shares = observer.get("live_unprotected_shares_count")
        unprotected_shares_source = "observer_fresher" if observer_is_fresher else "observer"
    elif coverage is not None:
        unprotected_shares = coverage.get("unprotected_shares_count")
        unprotected_shares_source = "lossless_coverage_fallback"
    else:
        unprotected_shares = None
        unprotected_shares_source = None

    live_exec_enabled = bool(
        observer is not None
        and observer.get("live_execution_enabled") is True
        and any(info["live_entry_eligible"] for info in tier3_legs.values())
    )

    obs_micro = observer.get("micro_live_1share") if isinstance(observer, Mapping) else None
    wf_t1 = (
        wf_doc.get("tiers", {}).get("tier1_protective")
        if isinstance(wf_doc, Mapping) and isinstance(wf_doc.get("tiers"), Mapping)
        else None
    )
    raw_exec_rb_root = (
        live_exec.get("rate_budget_live_rpm") if isinstance(live_exec, Mapping) else None
    )
    raw_exec_pa = (
        raw_exec_rb_root.get("per_account") if isinstance(raw_exec_rb_root, Mapping) else None
    )
    exec_rb = raw_exec_pa.get("ALPACA_LIVE1") if isinstance(raw_exec_pa, Mapping) else None
    raw_exec_cnt = exec_rb.get("counters") if isinstance(exec_rb, Mapping) else None
    exec_cnt: Mapping[str, Any] = raw_exec_cnt if isinstance(raw_exec_cnt, Mapping) else {}
    obs_cadence = (
        _coerce_cadence_float(obs_micro.get("dynamic_ratchet_cadence_secs"), account="ALPACA_LIVE1")
        if isinstance(obs_micro, Mapping)
        else None
    )
    resolved_cadence = _resolve_dynamic_ratchet_cadence(live_exec, exec_rb, account="ALPACA_LIVE1")
    track12e_micro_fields = {
        "gain_protect_exits_total": int(
            (live_exec.get("gain_protect_exits_total") if isinstance(live_exec, Mapping) else None)
            or (
                obs_micro.get("gain_protect_exits_total")
                if isinstance(obs_micro, Mapping)
                else None
            )
            or exec_cnt.get("gain_protect_exits")
            or exec_cnt.get("fast_sells")
            or 0
        ),
        "fast_sell_reentries_total": int(
            (live_exec.get("fast_sell_reentries_total") if isinstance(live_exec, Mapping) else None)
            or (
                obs_micro.get("fast_sell_reentries_total")
                if isinstance(obs_micro, Mapping)
                else None
            )
            or exec_cnt.get("fast_sell_reentries")
            or 0
        ),
        "dynamic_ratchet_cadence_secs": (
            resolved_cadence if resolved_cadence is not None else obs_cadence
        ),
    }
    micro_live_summary = (
        (dict(obs_micro) | track12e_micro_fields)
        if isinstance(obs_micro, Mapping)
        else (
            {
                "enabled": bool(
                    live_exec.get("micro_live_1share_enabled")
                    if isinstance(live_exec, Mapping)
                    and isinstance(live_exec.get("micro_live_1share_enabled"), bool)
                    else (
                        wf_doc.get("micro_live_1share_enabled", False)
                        if isinstance(wf_doc, Mapping)
                        else False
                    )
                ),
                "max_qty": int(
                    (
                        live_exec.get("micro_live_max_qty")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or (wf_doc.get("micro_live_max_qty") if isinstance(wf_doc, Mapping) else None)
                    or 1
                ),
                "entries_submitted": int(
                    (
                        live_exec.get("orders_submitted_total")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or exec_cnt.get("orders_submitted")
                    or 0
                ),
                "fills_confirmed": int(
                    (
                        live_exec.get("fills_confirmed_total")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or exec_cnt.get("fills")
                    or 0
                ),
                "auto_reverses_dispatched_total": int(
                    (
                        live_exec.get("auto_reverses_dispatched_total")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or exec_cnt.get("reverses")
                    or 0
                ),
                "rapid_reentries_admitted_total": int(
                    (
                        live_exec.get("rapid_reentries_admitted_total")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or exec_cnt.get("reentries")
                    or 0
                ),
                "reentry_cooldown_blocks_total": int(
                    (
                        live_exec.get("reentry_cooldown_blocks_total")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or 0
                ),
                "adverse_below_entry_cuts_total": int(
                    (
                        live_exec.get("adverse_below_entry_cuts_total")
                        if isinstance(live_exec, Mapping)
                        else None
                    )
                    or exec_cnt.get("adverse_below_entry_cuts")
                    or 0
                ),
            }
            | track12e_micro_fields
        )
    )

    obs_rb = observer.get("rate_budget_utilization") if isinstance(observer, Mapping) else None
    cov_rb_acct = (
        coverage.get("rate_budget", {}).get("ALPACA_LIVE1")
        if isinstance(coverage, Mapping) and isinstance(coverage.get("rate_budget"), Mapping)
        else None
    )
    rate_budget_summary = (
        dict(obs_rb)
        if isinstance(obs_rb, Mapping)
        else (
            dict(exec_rb)
            if isinstance(exec_rb, Mapping) and exec_rb
            else (dict(cov_rb_acct) if isinstance(cov_rb_acct, Mapping) else {})
        )
    )

    obs_positions = observer.get("open_positions") if isinstance(observer, Mapping) else None
    exec_positions = live_exec.get("active_positions") if isinstance(live_exec, Mapping) else None
    adverse_armed_count = 0
    for plist in (obs_positions, exec_positions):
        if isinstance(plist, list):
            cnt_p = sum(
                1
                for p in plist
                if isinstance(p, Mapping)
                and (p.get("adverse_below_entry_cut_armed") or p.get("adverse_below_entry_armed"))
            )
            adverse_armed_count = max(adverse_armed_count, cnt_p)
    adverse_summary = {
        "adverse_below_entry_cuts_total": int(
            micro_live_summary.get("adverse_below_entry_cuts_total") or 0
        ),
        "adverse_below_entry_armed_count": adverse_armed_count,
    }

    early_movers_summary = (
        dict(observer["market_scanner_summary"])
        if isinstance(observer, Mapping)
        and isinstance(observer.get("market_scanner_summary"), Mapping)
        else (
            _summarize_movers_by_side(movers_doc)
            if movers_doc is not None
            else (
                dict(wf_doc["movers_summary"])
                if isinstance(wf_doc, Mapping) and isinstance(wf_doc.get("movers_summary"), Mapping)
                else _summarize_movers_by_side(None)
            )
        )
    )
    compounding_summary = (
        dict(observer["compounding_loop_summary"])
        if isinstance(observer, Mapping)
        and isinstance(observer.get("compounding_loop_summary"), Mapping)
        else (
            _summarize_compounding_doc(comp_doc)
            if comp_doc is not None
            else (
                dict(wf_doc["compounding_status"])
                if isinstance(wf_doc, Mapping)
                and isinstance(wf_doc.get("compounding_status"), Mapping)
                else _summarize_compounding_doc(None)
            )
        )
    )
    wf_summary = (
        {
            **_summarize_workflow_health(wf_doc, now_utc=ref_now),
            "micro_live_1share_enabled": bool(wf_doc.get("micro_live_1share_enabled", False)),
            "tier1_protective": wf_t1,
        }
        if isinstance(wf_doc, Mapping)
        else None
    )

    return {
        "ok": (not refused)
        and (observer is not None or coverage is not None or promotion is not None),
        "read_only": True,
        "broker_calls": 0,
        "live_execution_enabled": live_exec_enabled,
        "unprotected_shares_count": unprotected_shares,
        "native_resting_unprotected_shares": native_resting_unprotected,
        "unprotected_shares_source": unprotected_shares_source,
        "lossless_coverage_fresh": coverage_fresh,
        "lossless_coverage_complete": bool(
            coverage is not None and coverage.get("complete") is True
        ),
        "lossless_coverage_age_secs": coverage_age_secs,
        "observer_age_secs": observer_age_secs,
        "tier1_observer_present": observer is not None,
        "tier1_coverage_present": coverage is not None,
        "tier3_promotion_present": promotion is not None,
        "tier3_legs": tier3_legs,
        "micro_live_1share": micro_live_summary,
        "rate_budget_utilization": rate_budget_summary,
        "adverse_below_entry_cut": adverse_summary,
        "early_movers_summary": early_movers_summary,
        "compounding_status": compounding_summary,
        "workflow_manifest_summary": wf_summary,
        "missing": missing,
        "refused": refused,
        "paths": resolved_paths,
        "observer": observer,
        "lossless_coverage": coverage,
        "live_promotion_state": promotion,
    }


def _load_confined_tv_ecosystem_docs() -> tuple[dict[str, dict[str, Any] | None], dict[str, str]]:
    """Read confined Disk-Z TV ecosystem & Grand Market Ranking manifests (zero network calls)."""
    data_root = _resolve_data_root()
    manifests_root = data_root / "manifests"
    tv_pack_root = manifests_root / "tv_sota_pack"
    allowed_roots = (
        manifests_root.resolve(strict=False),
        tv_pack_root.resolve(strict=False),
    )
    specs = (
        ("movers", manifests_root / "live_whole_market_movers_manifest.json"),
        ("mtf_decisions", manifests_root / "multi_interval_sota_decision_manifest.json"),
        ("grand_market_ranking", manifests_root / "grand_market_ranking_manifest.json"),
        ("workflow_manifest", manifests_root / "1000rpm_lossless_workflow_manifest.json"),
        ("tv_convergence", tv_pack_root / "tv_upstream_sota_convergence_manifest.json"),
        ("tv_blueprints", tv_pack_root / "tv_alert_and_screener_blueprints.json"),
        ("tv_mcp_sync_receipt", tv_pack_root / "tv_mcp_sync_receipt.json"),
        ("tv_grand_rank_alerts", tv_pack_root / "tv_grand_rank_alerts.json"),
        ("staged_presets", tv_pack_root / "staged_tv_presets.json"),
    )
    loaded: dict[str, dict[str, Any] | None] = {}
    refused: dict[str, str] = {}
    for label, candidate in specs:
        try:
            confined = _resolve_confined_manifest_path(
                candidate,
                allowed_filenames=_ALLOWED_TV_ECOSYSTEM_FILENAMES,
                allowed_roots=allowed_roots,
            )
            loaded[label] = _read_optional_json_dict(confined)
        except (PermissionError, LivePackageUnavailableError) as exc:
            loaded[label] = None
            refused[label] = str(exc)
    return loaded, refused


def _build_lossless_1000rpm_gain_protect(
    workflow_doc: Mapping[str, Any] | None,
    raw_grand: Mapping[str, Any] | None,
    *,
    mega_trend: Sequence[Mapping[str, Any]],
    landscape: Sequence[Mapping[str, Any]],
    mid_large: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Summarize 1000-RPM dynamic lossless gain-protect contract for dual Wave-3 lists."""
    wf_map = workflow_doc if isinstance(workflow_doc, Mapping) else {}
    wf_gp_raw = wf_map.get("grand_ranking_gain_protect")
    wf_gp: Mapping[str, Any] = wf_gp_raw if isinstance(wf_gp_raw, Mapping) else {}
    raw_rb = wf_map.get("rate_budgets")
    rate_budgets: Mapping[str, Any] = raw_rb if isinstance(raw_rb, Mapping) else {}
    raw_cad = wf_map.get("cadence")
    cadence: Mapping[str, Any] = raw_cad if isinstance(raw_cad, Mapping) else {}
    grand_map = raw_grand if isinstance(raw_grand, Mapping) else {}
    raw_gs = grand_map.get("summary")
    grand_sum: Mapping[str, Any] = raw_gs if isinstance(raw_gs, Mapping) else {}
    return {
        "available": bool(wf_gp.get("available") or wf_map or grand_map),
        "venue_profile": str(wf_map.get("venue_profile") or "ALPACA_PAPER_1000"),
        "max_rpm": int(rate_budgets.get("total_rpm_budget") or 1000),
        "exit_reserve_rpm": max(
            100, int(wf_gp.get("exit_reserve_rpm") or rate_budgets.get("exit_reserve_rpm") or 100)
        ),
        "gain_protect_mode": "DYNAMIC_WAVE12E_LOSSLESS",
        "landscape_rocket_cadence_secs": float(
            wf_gp.get("landscape_rocket_cadence_secs")
            or cadence.get("fast_gain_lock_cadence_secs")
            or 0.60
        ),
        "mid_large_cap_cadence_secs": float(
            wf_gp.get("mid_large_cap_cadence_secs")
            or cadence.get("trailing_ratchet_cadence_secs")
            or 0.75
        ),
        "mega_trend_unanimous_count": int(
            wf_gp.get("mega_trend_unanimous_count")
            or grand_sum.get("mega_trend_unanimous_count")
            or len(mega_trend)
        ),
        "landscape_extreme_movers_count": int(
            wf_gp.get("landscape_extreme_movers_count")
            or grand_sum.get("landscape_extreme_movers_count")
            or len(landscape)
        ),
        "lossless_high_liq_mid_large_caps_count": int(
            wf_gp.get("lossless_high_liq_mid_large_caps_count")
            or grand_sum.get("lossless_high_liq_mid_large_caps_count")
            or len(mid_large)
        ),
        "top_mega_trend_symbols": [
            str(s)
            for s in (
                wf_gp.get("top_mega_trend_symbols")
                or [r.get("symbol") for r in mega_trend if r.get("symbol")]
            )
        ][:10],
        "top_landscape_extreme_symbols": [
            str(s)
            for s in (
                wf_gp.get("top_landscape_extreme_symbols")
                or [r.get("symbol") for r in landscape if r.get("symbol")]
            )
        ][:10],
        "top_high_liq_mid_large_symbols": [
            str(s)
            for s in (
                wf_gp.get("top_high_liq_mid_large_symbols")
                or [r.get("symbol") for r in mid_large if r.get("symbol")]
            )
        ][:10],
        "paper_only": True,
        "live_execution_enabled": False,
        "unprotected_shares_count": 0,
    }


def _build_grand_ranking_and_reversals(
    grand_doc: Mapping[str, Any] | None,
    movers_doc: Mapping[str, Any],
    *,
    workflow_doc: Mapping[str, Any] | None = None,
    limit: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    raw_grand = (
        grand_doc
        if isinstance(grand_doc, Mapping) and grand_doc
        else movers_doc.get("grand_market_ranking")
    )
    if not isinstance(raw_grand, Mapping) or not raw_grand:
        return (
            {
                "present": False,
                "schema_version": None,
                "summary": {},
                "top_candidates": [],
                "tracks": {
                    "early_momentum_ignition": [],
                    "at_decisive_reversal": [],
                    "approaching_reversal_point": [],
                    "mega_trend_mtf_unanimous": [],
                },
                "mega_trend_mtf_unanimous": [],
                "landscape_extreme_movers": [],
                "lossless_high_liq_mid_large_caps": [],
                "lossless_1000rpm_gain_protect": _build_lossless_1000rpm_gain_protect(
                    workflow_doc, None, mega_trend=(), landscape=(), mid_large=()
                ),
                "disarmed_count": 0,
                "disarmed_candidates": [],
            },
            [],
        )

    summary = (
        dict(raw_grand.get("summary") or {})
        if isinstance(raw_grand.get("summary"), Mapping)
        else {}
    )
    top_candidates = [
        dict(r) for r in (raw_grand.get("top_candidates") or ()) if isinstance(r, Mapping)
    ]
    raw_tracks = raw_grand.get("tracks")
    tracks_map: Mapping[str, Any] = raw_tracks if isinstance(raw_tracks, Mapping) else {}
    early_track = [
        dict(r) for r in (tracks_map.get("early_momentum_ignition") or ()) if isinstance(r, Mapping)
    ]
    at_rev_track = [
        dict(r) for r in (tracks_map.get("at_decisive_reversal") or ()) if isinstance(r, Mapping)
    ]
    app_rev_track = [
        dict(r)
        for r in (tracks_map.get("approaching_reversal_point") or ())
        if isinstance(r, Mapping)
    ]
    mega_trend_track = [
        dict(r)
        for r in (tracks_map.get("mega_trend_mtf_unanimous") or ())
        if isinstance(r, Mapping)
    ]
    if not mega_trend_track:
        mega_trend_track = [
            dict(r)
            for r in top_candidates
            if (
                isinstance(r.get("mtf_mega_trend"), Mapping)
                and r["mtf_mega_trend"].get("aligned") is True
            )
            or "MEGA_TREND_MTF_UNANIMOUS"
            in {str(m).strip().upper() for m in (r.get("list_memberships") or ())}
        ]
    landscape_movers = [
        dict(r) for r in (raw_grand.get("landscape_extreme_movers") or ()) if isinstance(r, Mapping)
    ]
    if not landscape_movers:
        landscape_movers = [
            dict(r)
            for r in top_candidates
            if r.get("early_momentum_rocket") is True
            or "LANDSCAPE_EXTREME_MOVERS"
            in {str(m).strip().upper() for m in (r.get("list_memberships") or ())}
        ]
    mid_large_caps = [
        dict(r)
        for r in (raw_grand.get("lossless_high_liq_mid_large_caps") or ())
        if isinstance(r, Mapping)
    ]
    if not mid_large_caps:
        mid_large_caps = [
            dict(r)
            for r in top_candidates
            if "LOSSLESS_HIGH_LIQ_MID_LARGE_CAPS"
            in {str(m).strip().upper() for m in (r.get("list_memberships") or ())}
            or str(r.get("symbol_quality_tier") or "").strip().upper()
            in {"MID_LARGE_LIQUID", "LARGE_CAP_LIQUID"}
        ]
    disarmed_list = [
        dict(r) for r in (raw_grand.get("disarmed_candidates") or ()) if isinstance(r, Mapping)
    ]
    gain_protect = _build_lossless_1000rpm_gain_protect(
        workflow_doc,
        raw_grand,
        mega_trend=mega_trend_track,
        landscape=landscape_movers,
        mid_large=mid_large_caps,
    )

    approaching_revs: list[dict[str, Any]] = []
    seen_rev_syms: set[str] = set()
    rev_pool = [
        *app_rev_track,
        *at_rev_track,
        *(
            c
            for c in top_candidates
            if str(c.get("opportunity_track") or "").strip().upper()
            in {"APPROACHING_REVERSAL_POINT", "AT_DECISIVE_REVERSAL"}
            or (
                isinstance(c.get("reversal_convergence"), Mapping)
                and str(c["reversal_convergence"].get("reversal_stage") or "").strip().upper()
                in {"APPROACHING_REVERSAL_POINT", "AT_DECISIVE_REVERSAL"}
            )
        ),
    ]
    for item in rev_pool:
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym or sym in seen_rev_syms:
            continue
        seen_rev_syms.add(sym)
        rev_conv = item.get("reversal_convergence")
        rev_map: Mapping[str, Any] = rev_conv if isinstance(rev_conv, Mapping) else {}
        approaching_revs.append(
            {
                "symbol": sym,
                "tv_symbol": str(item.get("tv_symbol") or ""),
                "side": str(item.get("side") or ""),
                "opportunity_track": str(item.get("opportunity_track") or ""),
                "confidence_tier": str(item.get("confidence_tier") or ""),
                "grand_rank_score": item.get("grand_rank_score"),
                "reversal_stage": str(
                    rev_map.get("reversal_stage") or item.get("opportunity_track") or ""
                ),
                "reversal_direction": rev_map.get("reversal_direction"),
                "reversal_proximity_score": rev_map.get("reversal_proximity_score"),
                "vwap_dist_natr": rev_map.get("vwap_dist_natr"),
                "reconcile_level_px": rev_map.get("reconcile_level_px"),
                "reconcile_distance_pct": rev_map.get("reconcile_distance_pct"),
                "reconcile_confidence": rev_map.get("reconcile_confidence"),
                "auto_reverse_ready": bool(rev_map.get("auto_reverse_ready") is True),
            }
        )
        if len(approaching_revs) >= limit:
            break

    return (
        {
            "present": True,
            "schema_version": raw_grand.get("schema_version") or "tier0.grand-market-ranking.v1",
            "summary": summary,
            "top_candidates": top_candidates[:limit],
            "tracks": {
                "early_momentum_ignition": early_track[:limit],
                "at_decisive_reversal": at_rev_track[:limit],
                "approaching_reversal_point": app_rev_track[:limit],
                "mega_trend_mtf_unanimous": mega_trend_track[:limit],
            },
            "mega_trend_mtf_unanimous": mega_trend_track[:limit],
            "landscape_extreme_movers": landscape_movers[:limit],
            "lossless_high_liq_mid_large_caps": mid_large_caps[:limit],
            "lossless_1000rpm_gain_protect": gain_protect,
            "disarmed_count": int(summary.get("disarmed_count") or len(disarmed_list)),
            "disarmed_candidates": disarmed_list[:limit],
        },
        approaching_revs,
    )


def _build_decisive_summary(
    *,
    movers_doc: Mapping[str, Any],
    mtf_sync: Mapping[str, Any],
    mtf_doc: Mapping[str, Any],
    all_mtf_decs: Sequence[Mapping[str, Any]],
    bp_doc: Mapping[str, Any],
    first_hint_summary: Mapping[str, Any],
    grand_ranking: Mapping[str, Any],
    limit: int,
) -> tuple[dict[str, Any], int]:
    all_fh_rows = [
        dict(r)
        for r in (movers_doc.get("first_hint_unusual_volume_movers") or ())
        if isinstance(r, Mapping)
    ]
    grand_top = [
        dict(r) for r in (grand_ranking.get("top_candidates") or ()) if isinstance(r, Mapping)
    ]
    all_candidates = [*grand_top, *all_fh_rows, *all_mtf_decs]
    disarmed_items = [
        r
        for r in all_candidates
        if str(r.get("decisive_setup_mode") or "").strip() == "DISARMED_FALSE_ALARM"
        or str(r.get("confidence_tier") or "").strip() == "DISARMED_FALSE_ALARM"
    ]
    disarmed_count_candidates = (
        bp_doc.get("disarmed_false_alarms_count"),
        (grand_ranking.get("summary") or {}).get("disarmed_count")
        if isinstance(grand_ranking.get("summary"), Mapping)
        else None,
        first_hint_summary.get("disarmed_false_alarms_count"),
        mtf_doc.get("disarmed_false_alarms_count"),
        movers_doc.get("disarmed_false_alarms_count"),
        mtf_sync.get("disarmed_false_alarms_count"),
    )
    disarmed_false_alarms_count = next(
        (int(v) for v in disarmed_count_candidates if v is not None and not isinstance(v, bool)),
        len(disarmed_items),
    )

    quality_tier_counts: dict[str, int] = {}
    decisive_by_sym: dict[str, dict[str, Any]] = {}
    disarm_reasons_seen: list[str] = []
    for cand in all_candidates:
        q_tier = str(cand.get("symbol_quality_tier") or "").strip()
        if q_tier:
            quality_tier_counts[q_tier] = quality_tier_counts.get(q_tier, 0) + 1
        reasons = cand.get("disarm_reasons")
        if isinstance(reasons, list):
            for reason in reasons:
                r_txt = str(reason).strip()
                if r_txt and r_txt not in disarm_reasons_seen:
                    disarm_reasons_seen.append(r_txt)
        sym = str(cand.get("symbol") or "").strip().upper()
        score_raw = (
            cand.get("decisive_confidence_score")
            if cand.get("decisive_confidence_score") is not None
            else cand.get("confidence_score")
        )
        if not sym or score_raw is None or isinstance(score_raw, bool):
            continue
        score_val = float(score_raw)
        prev = decisive_by_sym.get(sym)
        if prev is None or score_val > float(prev["decisive_confidence_score"]):
            decisive_by_sym[sym] = {
                "symbol": sym,
                "decisive_confidence_score": round(score_val, 2),
                "confidence_tier": str(cand.get("confidence_tier") or ""),
                "decisive_setup_mode": str(
                    cand.get("decisive_setup_mode") or cand.get("opportunity_track") or ""
                ),
                "symbol_quality_tier": q_tier,
                "recommended_cash_alloc_pct": (
                    round(float(cand["recommended_cash_alloc_pct"]), 4)
                    if cand.get("recommended_cash_alloc_pct") is not None
                    and not isinstance(cand.get("recommended_cash_alloc_pct"), bool)
                    else None
                ),
                "disarm_reasons": [str(r) for r in reasons] if isinstance(reasons, list) else [],
            }
    top_decisive = sorted(
        decisive_by_sym.values(),
        key=lambda item: (-float(item["decisive_confidence_score"]), item["symbol"]),
    )[:limit]
    decisive_candidates_count = sum(
        1
        for item in decisive_by_sym.values()
        if item["decisive_setup_mode"] != "DISARMED_FALSE_ALARM"
        and item["confidence_tier"] != "DISARMED_FALSE_ALARM"
        and float(item["decisive_confidence_score"]) >= 70.0
    )
    grand_sum = grand_ranking.get("summary")
    primary_focus = (
        grand_sum.get("primary_focus_symbol")
        if isinstance(grand_sum, Mapping) and grand_sum.get("primary_focus_symbol")
        else (bp_doc.get("primary_focus_symbol") or first_hint_summary.get("top_tv_symbol"))
    )
    return (
        {
            "decisive_candidates_count": decisive_candidates_count,
            "disarmed_false_alarms_count": disarmed_false_alarms_count,
            "quality_tier_counts": quality_tier_counts,
            "top_disarm_reasons": disarm_reasons_seen[:limit],
            "top_decisive_candidates": top_decisive,
            "primary_focus_symbol": primary_focus,
        },
        disarmed_false_alarms_count,
    )


def _build_tv_sync_status(
    *,
    receipt_doc: Mapping[str, Any] | None,
    conv_doc: Mapping[str, Any] | None,
    alerts_doc: Mapping[str, Any] | None,
) -> dict[str, Any]:
    receipt = dict(receipt_doc) if isinstance(receipt_doc, Mapping) else {}
    conv = dict(conv_doc) if isinstance(conv_doc, Mapping) else {}
    raw_rec_off = receipt.get("official_tv_mcp")
    rec_off: Mapping[str, Any] = raw_rec_off if isinstance(raw_rec_off, Mapping) else {}
    raw_conv_up = conv.get("official_tradingview_upstreams")
    conv_up: Mapping[str, Any] = raw_conv_up if isinstance(raw_conv_up, Mapping) else {}
    raw_conv_off = conv_up.get("tradingview_official_mcp")
    conv_off: Mapping[str, Any] = raw_conv_off if isinstance(raw_conv_off, Mapping) else {}

    rec_auth = rec_off.get("authenticated")
    conv_auth = conv_off.get("authenticated")
    eff_auth = (
        bool(rec_auth)
        if isinstance(rec_auth, bool)
        else (bool(conv_auth) if isinstance(conv_auth, bool) else False)
    )
    eff_status = str(
        rec_off.get("status")
        or conv_off.get("status")
        or ("VERIFIED_OAUTH_CONNECTED" if eff_auth else "AWAITING_OAUTH_CLOUD_RECEIPT")
    )
    raw_vals = receipt.get("pine_cloud_validations") or conv_off.get("cloud_pine_compiles") or {}
    vals_map: Mapping[str, Any] = raw_vals if isinstance(raw_vals, Mapping) else {}
    sha_matches = 0
    sha_mismatches: list[str] = []
    for k, v in vals_map.items():
        if not isinstance(v, Mapping):
            continue
        if v.get("sha256_matches_cloud") is True:
            sha_matches += 1
        elif v.get("sha256_matches_cloud") is False:
            sha_mismatches.append(Path(str(k)).name)

    raw_pine_ref = receipt.get("pinescript_reference_mcp")
    pine_ref: Mapping[str, Any] = raw_pine_ref if isinstance(raw_pine_ref, Mapping) else {}
    auth_consistent = (
        True
        if not (isinstance(rec_auth, bool) and isinstance(conv_auth, bool))
        else rec_auth == conv_auth
    )
    return {
        "receipt_present": bool(receipt),
        "convergence_present": bool(conv),
        "official_tv_mcp_authenticated": eff_auth,
        "official_tv_mcp_status": eff_status,
        "convergence_reported_authenticated": conv_auth if isinstance(conv_auth, bool) else None,
        "convergence_reported_status": conv_off.get("status"),
        "auth_status_consistent": auth_consistent,
        "pine_cloud_validations_count": len(vals_map),
        "pine_cloud_sha256_matches_count": sha_matches,
        "pine_cloud_sha256_mismatches": sha_mismatches,
        "pinescript_mcp_status": pine_ref.get("status"),
        "grand_rank_alerts_present": isinstance(alerts_doc, Mapping) and bool(alerts_doc),
        "grand_rank_alerts_count": int((alerts_doc or {}).get("alerts_count") or 0),
        "zero_cdp": True,
        "paper_only": True,
        "live_execution_enabled": False,
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def get_tv_ecosystem_and_first_hint_snapshot(limit: int = 15) -> dict[str, Any]:
    """Read-only snapshot of Grand Ranking, First-Hint UV, MTF sync, TV blueprints & sync status."""
    bounded_limit = max(1, min(int(limit), 50))
    loaded, refused = _load_confined_tv_ecosystem_docs()

    missing = [label for label, doc in loaded.items() if doc is None]
    movers_doc = loaded["movers"] or {}
    first_hint_rows = [
        dict(r)
        for r in (movers_doc.get("first_hint_unusual_volume_movers") or ())
        if isinstance(r, Mapping)
    ][:bounded_limit]
    uv_anomalies = [
        dict(r)
        for r in (movers_doc.get("unusual_volume_anomalies") or ())
        if isinstance(r, Mapping)
    ][:bounded_limit]
    raw_fh_summary = movers_doc.get("first_hint_summary")
    first_hint_summary = dict(raw_fh_summary) if isinstance(raw_fh_summary, Mapping) else {}

    mtf_doc = loaded["mtf_decisions"] or {}
    raw_sync = mtf_doc.get("market_indicator_mtf_sync")
    mtf_sync = dict(raw_sync) if isinstance(raw_sync, Mapping) else {}
    raw_decs = mtf_doc.get("symbol_mtf_decisions")
    all_mtf_decs: list[dict[str, Any]] = []
    if isinstance(raw_decs, Mapping):
        all_mtf_decs = [dict(v) for v in raw_decs.values() if isinstance(v, Mapping)]
    elif isinstance(raw_decs, list):
        all_mtf_decs = [dict(v) for v in raw_decs if isinstance(v, Mapping)]
    top_mtf = all_mtf_decs[:bounded_limit]

    conv_doc = loaded["tv_convergence"]
    bp_doc = loaded["tv_blueprints"] or {}
    staged_doc = loaded["staged_presets"] or {}
    staged_list = [r for r in (staged_doc.get("presets") or ()) if isinstance(r, Mapping)]

    grand_ranking, approaching_revs = _build_grand_ranking_and_reversals(
        loaded["grand_market_ranking"],
        movers_doc,
        workflow_doc=loaded["workflow_manifest"],
        limit=bounded_limit,
    )
    decisive_summary, disarmed_false_alarms_count = _build_decisive_summary(
        movers_doc=movers_doc,
        mtf_sync=mtf_sync,
        mtf_doc=mtf_doc,
        all_mtf_decs=all_mtf_decs,
        bp_doc=bp_doc,
        first_hint_summary=first_hint_summary,
        grand_ranking=grand_ranking,
        limit=bounded_limit,
    )
    tv_sync_status = _build_tv_sync_status(
        receipt_doc=loaded["tv_mcp_sync_receipt"],
        conv_doc=conv_doc,
        alerts_doc=loaded["tv_grand_rank_alerts"],
    )

    return {
        "ok": (not refused) and any(loaded[k] is not None for k in loaded),
        "read_only": True,
        "broker_calls": 0,
        "paper_only": True,
        "live_execution_enabled": False,
        "semi_auto_confirmed": False,
        "first_hint_count": len(first_hint_rows),
        "first_hint_unusual_volume_movers": first_hint_rows,
        "unusual_volume_anomalies": uv_anomalies,
        "first_hint_summary": first_hint_summary,
        "market_indicator_mtf_sync": mtf_sync,
        "top_mtf_decisions": top_mtf,
        "grand_market_ranking": grand_ranking,
        "mega_trend_mtf_unanimous": grand_ranking["mega_trend_mtf_unanimous"],
        "landscape_extreme_movers": grand_ranking["landscape_extreme_movers"],
        "lossless_high_liq_mid_large_caps": grand_ranking["lossless_high_liq_mid_large_caps"],
        "lossless_1000rpm_gain_protect": grand_ranking["lossless_1000rpm_gain_protect"],
        "decisive_summary": decisive_summary,
        "approaching_reversals": approaching_revs,
        "tv_sync_status": tv_sync_status,
        "tv_convergence": dict(conv_doc) if isinstance(conv_doc, Mapping) else None,
        "tv_blueprints_summary": {
            "present": loaded["tv_blueprints"] is not None,
            "alert_templates_count": len(
                bp_doc.get("tv_alert_v1_templates") or bp_doc.get("alert_templates") or ()
            ),
            "grand_rank_alerts_count": int(
                bp_doc.get("grand_rank_alerts_count")
                or (loaded["tv_grand_rank_alerts"] or {}).get("alerts_count")
                or 0
            ),
            "screener_filters_count": len(
                bp_doc.get("pine_screener_plot_flags") or bp_doc.get("screener_filters") or ()
            ),
            "mtf_layouts_count": len(
                bp_doc.get("tradingview_layouts") or bp_doc.get("mtf_layouts") or ()
            ),
            "order_presets_count": len(
                bp_doc.get("native_tv_order_panel_presets") or bp_doc.get("order_presets") or ()
            ),
            "disarmed_false_alarms_count": disarmed_false_alarms_count,
        },
        "staged_presets_count": len(staged_list),
        "missing": missing,
        "refused": refused,
    }


@mcp.tool(annotations=_READ_ONLY_LOCAL)
def rank_symbols_advisory(
    day: str = "2026-10-15",
    top_k: int = 10,
    min_dollar_volume: float = 5_000_000.0,
    root: str | None = None,
) -> dict[str, Any]:
    """Read-only advisory ranking of pre-wall extreme movers, reconcile levels & Grand Ranking."""
    td = assert_pre_wall_date(day)
    lake_root = Path(root) if root else _DEFAULT_LAKE_ROOT
    try:
        bars = load_minute_bars_day(td.isoformat(), root=lake_root)
    except FileNotFoundError as exc:
        return {"ok": False, "advisory_only": True, "error": str(exc)}
    c = pl.col
    bounded_k = max(1, int(top_k))
    ranked_rows = (
        bars.sort(["symbol", "t_ns"])
        .group_by("symbol")
        .agg(
            (c("c") * c("v")).sum().alias("dollar_volume"),
            ((c("c").last() - c("o").first()) / c("o").first().clip(lower_bound=1e-6)).alias(
                "signed_ret"
            ),
            ((c("h").max() - c("l").min()) / c("o").first().clip(lower_bound=1e-6)).alias(
                "range_pct"
            ),
            ((c("c") * c("v")).sum() / c("v").sum().clip(lower_bound=1e-6)).alias("vwap_px"),
            c("c").last().alias("last_close"),
            c("h").last().alias("last_high"),
            c("l").last().alias("last_low"),
            (
                (2.0 * c("c").last() - c("h").last() - c("l").last())
                / (c("h").last() - c("l").last()).clip(lower_bound=1e-6)
            ).alias("clv_last"),
        )
        .filter(c("dollar_volume") >= float(min_dollar_volume))
        .with_columns(
            (c("signed_ret").abs() * c("range_pct") * 10_000.0).alias("score"),
            ((c("last_close") - c("vwap_px")) / c("vwap_px").clip(lower_bound=1e-6)).alias(
                "vwap_dist_pct"
            ),
            ((c("last_close") + c("vwap_px")) * 0.5).alias("reconcile_level_px"),
        )
        .sort("score", descending=True)
        .head(bounded_k)
        .to_dicts()
    )

    loaded, refused = _load_confined_tv_ecosystem_docs()
    movers_doc = loaded["movers"] or {}
    mtf_doc = loaded["mtf_decisions"] or {}
    raw_sync = mtf_doc.get("market_indicator_mtf_sync")
    mtf_sync = dict(raw_sync) if isinstance(raw_sync, Mapping) else {}
    raw_decs = mtf_doc.get("symbol_mtf_decisions")
    all_mtf_decs: list[dict[str, Any]] = []
    if isinstance(raw_decs, Mapping):
        all_mtf_decs = [dict(v) for v in raw_decs.values() if isinstance(v, Mapping)]
    elif isinstance(raw_decs, list):
        all_mtf_decs = [dict(v) for v in raw_decs if isinstance(v, Mapping)]
    raw_fh_summary = movers_doc.get("first_hint_summary")
    fh_summary = dict(raw_fh_summary) if isinstance(raw_fh_summary, Mapping) else {}

    grand_ranking, approaching_revs = _build_grand_ranking_and_reversals(
        loaded["grand_market_ranking"],
        movers_doc,
        workflow_doc=loaded["workflow_manifest"],
        limit=bounded_k,
    )
    decisive_summary, _ = _build_decisive_summary(
        movers_doc=movers_doc,
        mtf_sync=mtf_sync,
        mtf_doc=mtf_doc,
        all_mtf_decs=all_mtf_decs,
        bp_doc=loaded["tv_blueprints"] or {},
        first_hint_summary=fh_summary,
        grand_ranking=grand_ranking,
        limit=bounded_k,
    )
    tv_sync_status = _build_tv_sync_status(
        receipt_doc=loaded["tv_mcp_sync_receipt"],
        conv_doc=loaded["tv_convergence"],
        alerts_doc=loaded["tv_grand_rank_alerts"],
    )
    grand_by_sym = {
        str(item.get("symbol") or "").strip().upper(): item
        for item in grand_ranking.get("top_candidates") or ()
        if isinstance(item, Mapping) and item.get("symbol")
    }

    def _opt_parquet(rel: str) -> pl.DataFrame | None:
        p = lake_root / rel
        return pl.read_parquet(p) if p.is_file() else None

    sec_symbols_df = _opt_parquet("public-tables/sec_symbols.parquet")
    sec_float_df = _opt_parquet("public-tables/sec_float.parquet")
    sec_shares_df = _opt_parquet("public-tables/sec_shares.parquet")
    sec_filings_df = _opt_parquet("public-tables/sec_filings.parquet")
    short_interest_df = _opt_parquet("public-tables/short_interest.parquet")
    baselines_df = _opt_parquet("derived/df10_daily_20d_baselines.parquet")
    has_pit_tables = any(
        df is not None
        for df in (
            sec_symbols_df,
            sec_float_df,
            sec_shares_df,
            sec_filings_df,
            short_interest_df,
            baselines_df,
        )
    )
    as_of_ns = (
        int(datetime(td.year, td.month, td.day, 20, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
    )

    enriched_entries: list[dict[str, Any]] = []
    for row in ranked_rows:
        sym = str(row["symbol"]).strip().upper()
        dvol = float(row.get("dollar_volume") or 0.0)
        sret = float(row.get("signed_ret") or 0.0)
        rpct = float(row.get("range_pct") or 0.0)
        last_close = float(row.get("last_close") or 10.0)
        sc = float(row.get("score") or 0.0)
        side_lit: Side = "LONG" if sret >= 0.0 else "SHORT"
        early_stage = (
            "EARLY_IGNITION"
            if abs(sret) >= 0.08
            else ("CRITICAL_BREAKOUT" if abs(sret) >= 0.04 else "POST_CRITICAL_CONTINUATION")
        )
        mtf_score = round(min(100.0, 50.0 + min(50.0, rpct * 200.0)), 2)

        opp_conf: conviction.SymbolOpportunityConfidence | None = None
        if has_pit_tables:
            try:
                fund_prof, liq_prof = (
                    conviction.build_pit_fundamental_and_liquidity_profiles_from_frames(
                        symbol=sym,
                        as_of_ns=as_of_ns,
                        as_of_date=td.isoformat(),
                        enforce_prewall=True,
                        sec_symbols_df=sec_symbols_df,
                        sec_float_df=sec_float_df,
                        sec_shares_df=sec_shares_df,
                        sec_filings_df=sec_filings_df,
                        short_interest_df=short_interest_df,
                        daily_baselines_df=baselines_df,
                        ref_price=Decimal(str(round(max(0.01, last_close), 4))),
                        spread_bps=Decimal("5.0"),
                    )
                )
                eff_dvol = (
                    liq_prof.dollar_vol_20d_usd
                    if liq_prof is not None
                    else Decimal(str(round(max(1.0, dvol), 2)))
                )
                pb_in = conviction.SymbolPlaybackQualityInput(
                    symbol=sym,
                    side=side_lit,
                    session="RTH",
                    spread_bps=liq_prof.spread_bps if liq_prof is not None else Decimal("5.0"),
                    dollar_vol_usd=eff_dvol,
                    natr_pct=Decimal(str(round(min(0.45, max(0.005, rpct * 0.25)), 4))),
                    mtf_alignment_score=Decimal(str(mtf_score)),
                    intervals_available_count=5,
                    tod_rvol=Decimal(str(round(min(50.0, max(1.0, sc / 20.0)), 2))),
                    bar_vol_ratio=Decimal("3.5"),
                    vol_buildup_ratio=Decimal("2.0"),
                    vol_zscore=Decimal("3.0"),
                    move_from_open_pct=Decimal(str(round(sret * 100.0, 2))),
                    n_ignition_events=12 if dvol >= 50_000_000.0 else 4,
                    ignition_1r_hit_rate=Decimal("0.65")
                    if dvol >= 50_000_000.0
                    else Decimal("0.35"),
                    ignition_stop_survival_rate=Decimal("0.75"),
                    fundamental_quality=fund_prof,
                    liquidity_quality=liq_prof,
                    as_of_date=td.isoformat(),
                    as_of_ns=as_of_ns,
                    enforce_prewall=True,
                )
                opp_conf = conviction.evaluate_symbol_opportunity_confidence(pb_in)
            except Exception as exc:
                LOG.warning(
                    "PIT opportunity confidence fallback to bar heuristic for %s (%s): %s",
                    sym,
                    td.isoformat(),
                    exc,
                )
                opp_conf = None

        if opp_conf is not None:
            qual_score = float(opp_conf.symbol_quality_score)
            conf_score = float(opp_conf.confidence_score)
            lev_tier = opp_conf.leverage_tier
            max_lev = (
                4.0
                if lev_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
                else (2.0 if lev_tier == "STANDARD_CONVICTION" else 0.5)
            )
            pit_scoring_mode = "pit_confidence"
        else:
            pit_scoring_mode = "bar_heuristic_fallback"
            qual_score = round(
                min(100.0, max(10.0, math.log10(max(1.0, dvol)) * 10.0 + min(20.0, sc / 50.0))),
                2,
            )
            conf_score = round(min(0.95, max(0.15, qual_score / 110.0)), 4)
            if dvol >= 100_000_000.0 and qual_score >= 82.0:
                lev_tier = "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
                max_lev = 4.0
            elif dvol >= 20_000_000.0 and qual_score >= 65.0:
                lev_tier = "STANDARD_CONVICTION"
                max_lev = 2.0
            else:
                lev_tier = "SCARCE_OR_LOW_CONFIDENCE"
                max_lev = 0.5

        vwap_dist = abs(float(row.get("vwap_dist_pct") or 0.0))
        clv = float(row.get("clv_last") or 0.0)
        if vwap_dist >= 0.02 and abs(clv) >= 0.35:
            rev_stage = "AT_DECISIVE_REVERSAL"
        elif vwap_dist >= 0.012:
            rev_stage = "APPROACHING_REVERSAL_POINT"
        else:
            rev_stage = "NONE"

        enriched_entries.append(
            {
                **row,
                "symbol": sym,
                "dollar_volume": dvol,
                "signed_ret": sret,
                "range_pct": rpct,
                "score": sc,
                "early_second_stage": early_stage,
                "mtf_sync_score": mtf_score,
                "symbol_quality_score": qual_score,
                "confidence_score": conf_score,
                "auto_leverage_tier": lev_tier,
                "max_permitted_leverage": max_lev,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "pit_scoring_mode": pit_scoring_mode,
                "reversal_stage": rev_stage,
                "grand_rank_match": grand_by_sym.get(sym),
            }
        )

    return {
        "ok": not refused,
        "advisory_only": True,
        "day": td.isoformat(),
        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
        "entries": enriched_entries,
        "grand_market_ranking": grand_ranking,
        "mega_trend_mtf_unanimous": grand_ranking["mega_trend_mtf_unanimous"],
        "landscape_extreme_movers": grand_ranking["landscape_extreme_movers"],
        "lossless_high_liq_mid_large_caps": grand_ranking["lossless_high_liq_mid_large_caps"],
        "lossless_1000rpm_gain_protect": grand_ranking["lossless_1000rpm_gain_protect"],
        "decisive_summary": decisive_summary,
        "approaching_reversals": approaching_revs,
        "tv_sync_status": tv_sync_status,
        "refused": refused,
    }


def _stage_minimal_order_preset(
    src: Mapping[str, Any],
    *,
    staged_path: str | None,
    venue: str,
    watchlist_path: str | None = None,
    require_affirmative_borrow: bool = True,
) -> dict[str, Any]:
    if staged_path is not None and not require_affirmative_borrow:
        raise ValueError(
            "Refusing require_affirmative_borrow=False when staged_path is set (preview-only)"
        )
    refuse_live_endpoints(src)
    sym = str(src.get("symbol") or "").strip().upper()
    if not sym or len(sym) > 16 or not sym.replace(".", "").replace("-", "").isalnum():
        raise ValueError(f"Invalid symbol: {src.get('symbol')!r}")
    vu = venue.strip().upper()
    if vu not in ("IBKR", "ALPACA"):
        raise ValueError(f"Unsupported venue {venue!r}")
    src_venue = str(src.get("venue") or "").strip().upper()
    if src_venue and src_venue != vu:
        raise ValueError(f"Preset venue {src_venue!r} disagrees with routed venue {vu!r}")
    req_vp = str(src.get("venue_profile") or "").strip().upper()
    if req_vp:
        vprof = validate_venue_order_capability(req_vp)
        if vprof.broker != vu:
            raise ValueError(f"Preset venue_profile {req_vp!r} disagrees with routed venue {vu!r}")
        resolved_vp = vprof.venue_id
    else:
        resolved_vp = "IBKR_PAPER_4002" if vu == "IBKR" else resolve_alpaca_paper_venue_profile()[0]
    raw_px: Any = "100.00"
    for px_key in ("trigger_price", "entry_price", "price"):
        if px_key in src and src[px_key] is not None:
            raw_px = src[px_key]
            break
    if isinstance(raw_px, bool):
        raise ValueError(f"Invalid reference price: {raw_px!r}")
    import time

    from tier0_sota.tv.bridge import (
        _check_non_live_short_borrow,
        _format_decimal_hash_token,
        _preflight_numeric_token,
        _require_float_roundtrip_exact,
    )

    _preflight_numeric_token(raw_px, label="reference price", allow_zero=False)
    for _mkey, _az in (
        ("stop_price", False),
        ("limit_price", False),
        ("natr_pct", False),
        ("limit_collar_bps", True),
    ):
        if _mkey in src and src[_mkey] is not None:
            _preflight_numeric_token(src[_mkey], label=_mkey, allow_zero=_az)
    ref_px = Decimal(str(raw_px))
    if not ref_px.is_finite() or ref_px <= Decimal("0"):
        raise ValueError(f"Invalid reference price: {raw_px!r}")
    _require_float_roundtrip_exact(ref_px, "reference price")

    contract = validate_session_preset_contract(
        session=src.get("session"),
        side=src.get("side"),
        venue=vu,
        qty=src.get("qty", 1),
        natr_pct=src.get("natr_pct", "0.020"),
        order_type=src.get("order_type") if src.get("order_type") is not None else None,
        limit_collar_bps=(
            src.get("limit_collar_bps") if src.get("limit_collar_bps") is not None else None
        ),
        trailing_schedule=(
            src.get("trailing_schedule") if src.get("trailing_schedule") is not None else None
        ),
        wire_fields=src,
        ref_price=ref_px,
        semi_auto_confirmed=src.get("semi_auto_confirmed"),
        live_execution_enabled=src.get("live_execution_enabled"),
        paper_only=src.get("paper_only"),
        validate_local_stop_price=True,
    )
    out_side: str = contract["out_side"]
    route_side: Side = contract["route_side"]
    natr: Decimal = contract["natr_pct"]
    prof = contract["profile"]
    req_sched: str = contract["trailing_schedule"]
    order_type: str = contract["order_type"]
    collar: float = contract["limit_collar_bps"]

    if out_side == "SELL":
        w_path = DEFAULT_WATCHLIST_PATH if watchlist_path is None else Path(watchlist_path)
        wl_data = _load_watchlist_manifest(w_path)
        wl_entry = _lookup_watchlist_entry(wl_data, sym)
        _check_non_live_short_borrow(
            sym,
            venue=vu,
            wl_entry=wl_entry,
            now_ms=time.time_ns() // 1_000_000,
            require_affirmative_borrow=require_affirmative_borrow,
            watchlist_manifest=wl_data,
        )

    raw_cd = src.get("reentry_cooldown_secs", 60)
    if isinstance(raw_cd, bool) or type(raw_cd) is not int:
        raise ValueError(f"reentry_cooldown_secs must be an integer, got {raw_cd!r}")
    cd = raw_cd
    if cd < 60 or cd > 86_400:
        raise ValueError("reentry_cooldown_secs must be in [60, 86400]")
    handle_spec = build_venue_order_handle_spec(
        resolved_vp, session=prof.session, trailing_schedule=req_sched
    )
    alp_vp = resolved_vp if resolved_vp in ("ALPACA_PAPER_200", "ALPACA_PAPER_1000") else None
    alp_rpm = (
        1000 if alp_vp == "ALPACA_PAPER_1000" else (200 if alp_vp == "ALPACA_PAPER_200" else None)
    )
    cal_trail = src.get("min_trailing_pct")
    raw_ts_ms = src.get("ts_utc_ms")
    if raw_ts_ms is not None:
        if isinstance(raw_ts_ms, bool) or type(raw_ts_ms) is not int or raw_ts_ms < 0:
            raise ValueError(f"ts_utc_ms must be a non-negative integer, got {raw_ts_ms!r}")
        explicit_ts_ms: int | None = raw_ts_ms
    else:
        explicit_ts_ms = None
    staged_now = datetime.now(UTC)
    effective_ts_ms = (
        explicit_ts_ms if explicit_ts_ms is not None else int(staged_now.timestamp() * 1000)
    )
    raw_ds = str(src.get("data_source") or "").strip() or None
    raw_obs_ds = str(src.get("observed_data_source") or "").strip() or None
    raw_obs_ts = src.get("observed_data_ts_utc_ms")
    obs_ts_ms = (
        raw_obs_ts
        if isinstance(raw_obs_ts, int) and not isinstance(raw_obs_ts, bool) and raw_obs_ts >= 0
        else None
    )
    session_presets = enrich_session_order_presets_with_broker_metadata(
        build_symbol_24x5_session_presets(
            symbol=sym,
            side=route_side,
            ref_price=ref_px,
            natr_pct=natr,
            spread_bps=src.get("spread_bps"),
            calibrated_min_trailing_pct=cal_trail,
            alpaca_venue_profile=alp_vp,
            alpaca_max_rpm=alp_rpm,
            inverse_hedge_symbol=(str(src.get("pair_symbol") or "").strip().upper() or None),
            venue=vu,
        ),
        venue=vu,
        ts_utc_ms=effective_ts_ms,
        data_source=raw_ds,
        active_session=prof.session,
        observed_data_source=raw_obs_ds,
        observed_data_ts_utc_ms=obs_ts_ms,
    )
    prof_stop_d = Decimal(str(session_presets[prof.session]["initial_stop_price"]))
    if vu == "ALPACA" and prof.session == "RTH":
        # The preset builder caps this stop from the entry limit alone. An Alpaca RTH OTO stop
        # must be inside the cap of the trigger as well, which the shared helper provides.
        prof_stop_d = compute_session_initial_stop(
            ref_px,
            route_side,
            venue=vu,
            session=prof.session,
            max_loss_pct=prof.initial_max_loss_pct,
        )
    eff_stop_d = (
        contract["validated_stop_price"]
        if contract["validated_stop_price"] is not None
        else prof_stop_d
    )
    active_sp = sync_active_session_stop_and_collar(
        session_presets,
        session=prof.session,
        route_side=route_side,
        stop_price=eff_stop_d,
        limit_collar_pct=prof.limit_collar_pct,
    )
    validate_rth_oto_stop_feasibility(
        venue=vu,
        session=prof.session,
        route_side=route_side,
        ref_price=ref_px,
        entry_limit_price=Decimal(str(active_sp["entry_limit_price"])),
        stop_price=eff_stop_d,
    )
    active_meta = build_session_broker_metadata(
        prof.session,
        venue=vu,
        ts_utc_ms=effective_ts_ms,
        data_source=raw_ds,
        observed_data_source=raw_obs_ds,
        observed_data_ts_utc_ms=obs_ts_ms,
    )
    r_locks: dict[str, Any] = {
        "be_plus_fee_price": active_sp["be_plus_fee_price"],
        "lock_at_1r": active_sp["lock_at_1r"],
        "lock_at_2r": active_sp["lock_at_2r"],
        "lock_at_3r": active_sp["lock_at_3r"],
        "fast_sell_non_noise_reverse_trigger": active_sp["fast_sell_non_noise_reverse_trigger"],
    }
    momentum_reason = {
        k: v
        for k, v in (
            (
                "calibrated_category",
                str(src.get("calibrated_category") or src.get("setup_archetype") or "").strip()
                or None,
            ),
            ("rvol", float(src["rvol"]) if src.get("rvol") is not None else None),
            (
                "darkpool_trf_ratio",
                float(src["darkpool_trf_ratio"])
                if src.get("darkpool_trf_ratio") is not None
                else None,
            ),
            (
                "technical_alignment_score",
                float(src["technical_alignment_score"])
                if src.get("technical_alignment_score") is not None
                else None,
            ),
        )
        if v is not None
    }
    _require_float_roundtrip_exact(eff_stop_d, "stop_price")
    digest_src = (
        f"minimal:{sym}:{explicit_ts_ms or 0}:{out_side}:{prof.session}:{resolved_vp}:"
        f"{_format_decimal_hash_token(ref_px)}:{_format_decimal_hash_token(eff_stop_d)}:"
        f"{req_sched}:{collar}"
    )
    alert_id = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16].lower()
    norm_preset: dict[str, Any] = {
        "alert_id": alert_id,
        "symbol": sym,
        "ts_utc_ms": effective_ts_ms,
        "qty": 1,
        "side": out_side,
        "session": prof.session,
        "venue": vu,
        "venue_profile": resolved_vp,
        "order_type": order_type,
        "trigger_price": float(ref_px),
        "stop_price": float(eff_stop_d),
        "limit_collar_bps": collar,
        "trailing_schedule": req_sched,
        "min_trailing_pct": float(active_sp["min_trailing_pct"]),
        "execution_mechanism": active_meta["execution_mechanism"],
        "broker_entry_order": active_meta["broker_entry_order"],
        "protective_order_mechanism": active_meta["protective_order_mechanism"],
        "broker_protective_order": active_meta["broker_protective_order"],
        "market_data_source_policy": active_meta["market_data_source_policy"],
        "r_lock_levels": r_locks,
        "session_order_presets": session_presets,
        "auto_reverse": bool(src.get("auto_reverse", True)),
        "auto_reverse_policy": "FLATTEN_FIRST_PEAK_CLIMAX_REVERSE",
        "auto_reentry": bool(src.get("auto_reentry", True)),
        "reentry_cooldown_secs": cd,
        "staged_at_utc": staged_now.isoformat(),
        "paper_only": True,
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "order_handle_spec": handle_spec,
        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
    }
    if raw_ds is not None:
        norm_preset["data_source"] = raw_ds
    for m4_str_key in ("early_second_stage", "auto_leverage_tier"):
        if val := str(src.get(m4_str_key) or "").strip():
            norm_preset[m4_str_key] = val
    for m4_num_key, hi in (
        ("mtf_sync_score", 100.0),
        ("symbol_quality_score", 100.0),
        ("confidence_score", 1.0),
        ("max_permitted_leverage", 4.0),
    ):
        if src.get(m4_num_key) is not None and not isinstance(src[m4_num_key], bool):
            nv = float(src[m4_num_key])
            if not 0.0 <= nv <= hi:
                raise ValueError(f"{m4_num_key} must be in [0.0, {hi}]")
            norm_preset[m4_num_key] = round(nv, 4)
    if momentum_reason:
        norm_preset["momentum_trigger_reason"] = momentum_reason
    if src.get("darkpool_trf_ratio") is not None:
        trf_v = float(src["darkpool_trf_ratio"])
        if not 0.0 <= trf_v <= 1.0:
            raise ValueError("darkpool_trf_ratio must be in [0.0, 1.0]")
        norm_preset["darkpool_trf_ratio"] = round(trf_v, 4)
    for num_key in ("vol_buildup_ratio", "hidden_volume_ratio"):
        if src.get(num_key) is not None:
            nv = float(src[num_key])
            if nv < 0.0:
                raise ValueError(f"{num_key} must be >= 0.0")
            norm_preset[num_key] = round(nv, 4)
    for bool_key in ("unusual_volume_buildup", "peak_confirmed"):
        if src.get(bool_key) is not None:
            norm_preset[bool_key] = bool(src[bool_key])
    for str_key in ("pair_symbol", "setup_archetype", "order_preset_id"):
        if val := str(src.get(str_key) or "").strip():
            norm_preset[str_key] = val.upper() if str_key == "pair_symbol" else val
    if src.get("script_kind") is not None:
        sk = str(src["script_kind"]).strip().lower()
        if sk not in ("indicator", "strategy"):
            raise ValueError(f"Unsupported script_kind: {src['script_kind']!r}")
        norm_preset["script_kind"] = sk
    if staged_path is not None:
        persist_staged_preset_record(
            Path(staged_path),
            norm_preset,
            source="mcp_minimal",
            status="ACTIVE_STAGED",
            input_form="minimal",
        )
    return norm_preset


def _build_terminal_generation_manifest_payload(
    *,
    symbol: str | None = None,
    manifest_dir: str | None = None,
    asof_utc: str | None = None,
    evaluated_at_utc: str | None = None,
    max_allowed_staleness_sec: int = 5,
) -> dict[str, Any]:
    """Internal terminal generation manifest helper (confines test clock/staleness overrides)."""
    from tier0_sota.terminal.manifest import (
        TERMINAL_FEED_MANIFEST_FILENAME,
        build_terminal_generation_manifest,
        resolve_terminal_manifest_dir,
    )

    raw_dir: Path
    if manifest_dir is not None and str(manifest_dir).strip():
        raw_text = str(manifest_dir).strip()
        if any(tok in raw_text.lower() for tok in ("auth.json", ".credentials", ".env")):
            return {
                "ok": False,
                "read_only": True,
                "broker_calls": 0,
                "live_execution_enabled": False,
                "error": "Refused secret/credential path",
            }
        raw_dir = Path(raw_text)
        if ".." in raw_dir.parts:
            return {
                "ok": False,
                "read_only": True,
                "broker_calls": 0,
                "live_execution_enabled": False,
                "error": f"Refused manifest directory with parent traversal: {raw_text!r}",
            }
    else:
        raw_dir = resolve_terminal_manifest_dir()

    try:
        confined_sentinel = _resolve_confined_manifest_path(
            raw_dir / TERMINAL_FEED_MANIFEST_FILENAME,
            allowed_filenames=frozenset({TERMINAL_FEED_MANIFEST_FILENAME}),
        )
    except PermissionError as exc:
        return {
            "ok": False,
            "read_only": True,
            "broker_calls": 0,
            "live_execution_enabled": False,
            "error": str(exc),
        }
    mdir = confined_sentinel.parent
    if mdir.exists() and not mdir.is_dir():
        return {
            "ok": False,
            "read_only": True,
            "broker_calls": 0,
            "live_execution_enabled": False,
            "error": f"Refused non-directory manifest path: {mdir}",
        }

    try:
        manifest = build_terminal_generation_manifest(
            manifest_dir=mdir,
            focused_symbol=symbol,
            asof_utc=asof_utc,
            evaluated_at_utc=evaluated_at_utc,
            max_allowed_staleness_sec=int(max_allowed_staleness_sec),
        )
    except PermissionError as exc:
        return {
            "ok": False,
            "read_only": True,
            "broker_calls": 0,
            "live_execution_enabled": False,
            "error": str(exc),
        }
    return {
        "ok": True,
        "read_only": True,
        "broker_calls": 0,
        "live_execution_enabled": False,
        "schema_version": manifest.schema_version,
        "terminal_id": manifest.terminal_id,
        "generation_hash": manifest.generation_hash,
        "asof_utc": manifest.asof_utc,
        "decision_scan_utc": manifest.decision_scan_utc,
        "scan_id": manifest.scan_id,
        "focused_symbol": manifest.focused_symbol,
        "feed_status": manifest.feed_status,
        "fully_evidenced_5tf": manifest.fully_evidenced_5tf,
        "symbol_focus_bus": manifest.symbol_focus_bus.model_dump(),
        "focused_slot_finality": {
            k: v.model_dump() for k, v in manifest.focused_slot_finality.items()
        },
        "deterministic_disarmer_triage_only": manifest.deterministic_disarmer_triage_only,
        "safety": manifest.safety.model_dump(),
    }


def get_terminal_generation_manifest(
    symbol: str | None = None,
    manifest_dir: str | None = None,
) -> dict[str, Any]:
    """Read-only Item 629A terminal generation manifest (identical hash across REST/WS/MCP).

    Always evaluates feed and ranking freshness against server UTC under the locked
    production staleness policy (clock and staleness overrides are confined to internal
    fixture helpers).

    Exposed via the dedicated opt-in terminal MCP server (`build_terminal_mcp_server()` /
    `--terminal-mcp`), keeping the default stdio MCP registry pinned at 12 tools and the
    SDK 2.x loopback read-only HTTP entry pinned at 2 tools.
    """
    from tier0_sota.terminal.manifest import MAX_ALLOWED_STALENESS_SEC

    return _build_terminal_generation_manifest_payload(
        symbol=symbol,
        manifest_dir=manifest_dir,
        asof_utc=None,
        evaluated_at_utc=None,
        max_allowed_staleness_sec=MAX_ALLOWED_STALENESS_SEC,
    )


TERMINAL_MCP_SERVER_NAME = "tier0-nautilus-terminal"
TERMINAL_MANIFEST_TOOL_NAME = "get_terminal_generation_manifest"


def build_terminal_mcp_server() -> Any:
    """Build the dedicated opt-in FastMCP server exposing only the terminal manifest read tool."""
    server = FastMCP(TERMINAL_MCP_SERVER_NAME)
    server.tool(name=TERMINAL_MANIFEST_TOOL_NAME, annotations=_READ_ONLY_LOCAL)(
        get_terminal_generation_manifest
    )
    return server


@mcp.tool(annotations=_STAGES_LOCAL_TICKET)
def stage_semi_auto_order_preset(
    payload: dict[str, Any] | None = None,
    symbol: str | None = None,
    side: str | None = None,
    session: str | None = None,
    qty: StrictInt = 1,
    preset: dict[str, Any] | None = None,
    order_preset: dict[str, Any] | None = None,
    entry: dict[str, Any] | None = None,
    staged_path: str | None = None,
    watchlist_path: str | None = None,
    venue: str = "IBKR",
    venue_profile: str | None = None,
    live_intake: bool = False,
) -> dict[str, Any]:
    """Validate and stage a semi-auto qty=1 preset (always semi_auto_confirmed=False)."""
    if payload is not None and not isinstance(payload, Mapping):
        return {"ok": False, "error": "payload must be a mapping", "semi_auto_confirmed": False}
    src: dict[str, Any] = {}
    for candidate in (entry, order_preset, preset, payload):
        if isinstance(candidate, Mapping):
            src.update(candidate)
    if symbol is not None:
        src["symbol"] = symbol
    if side is not None:
        src["side"] = side
    if session is not None:
        src["session"] = session
    if venue_profile is not None:
        src["venue_profile"] = venue_profile
    if isinstance(qty, bool) or type(qty) is not int or qty != 1:
        src["qty"] = qty
    elif "qty" not in src:
        src["qty"] = 1
    try:
        for path in (staged_path, watchlist_path):
            if path is not None and (not path.strip() or Path(path).is_dir()):
                raise ValueError("Expected a nonempty file path")
        if "schema_version" in src:
            vu = venue.strip().upper()
            if vu not in ("IBKR", "ALPACA"):
                raise ValueError(f"Unsupported venue {venue!r}")
            req_vp = str(src.get("venue_profile") or "").strip().upper()
            if req_vp:
                vprof = validate_venue_order_capability(req_vp)
                if vprof.broker != vu:
                    raise ValueError(
                        f"Alert venue_profile {req_vp!r} disagrees with routed venue {vu!r}"
                    )
                resolved_vp = vprof.venue_id
            else:
                resolved_vp = (
                    "IBKR_PAPER_4002" if vu == "IBKR" else resolve_alpaca_paper_venue_profile()[0]
                )
            s_path = DEFAULT_STAGED_PATH if staged_path is None else Path(staged_path)
            w_path = DEFAULT_WATCHLIST_PATH if watchlist_path is None else Path(watchlist_path)
            staged = stage_tv_alert_preset(
                src,
                staged_path=s_path,
                watchlist_path=w_path,
                venue=venue,
                live_intake=live_intake,
                require_affirmative_borrow=True,
            )
            staged_sess = str(staged.get("session") or "RTH")
            staged_sp = staged["session_order_presets"][staged_sess]
            staged_with_handle = {
                **staged,
                "venue_profile": resolved_vp,
                "paper_only": True,
                "live_execution_enabled": False,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "broker_entry_order": staged_sp["broker_entry_order"],
                "protective_order_mechanism": staged_sp["protective_order_mechanism"],
                "broker_protective_order": staged_sp["broker_protective_order"],
                "market_data_source_policy": staged_sp["market_data_source_policy"],
                "order_handle_spec": build_venue_order_handle_spec(
                    resolved_vp,
                    session=staged_sess,
                    trailing_schedule=str(staged.get("trailing_schedule") or "baseline"),
                ),
            }
            return {
                "ok": True,
                **staged_with_handle,
                "semi_auto_confirmed": False,
                "preset": staged_with_handle,
                "order_preset": staged_with_handle,
            }
        if live_intake:
            raise ValueError("Live intake requires a complete tier0.tv-alert.v1 payload")
        norm = _stage_minimal_order_preset(
            src,
            staged_path=staged_path,
            venue=venue,
            watchlist_path=watchlist_path,
            require_affirmative_borrow=True,
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        OverflowError,
        PermissionError,
        InvalidOperation,
        duckdb.Error,
        LivePackageUnavailableError,
        ModuleNotFoundError,
    ) as exc:
        return {"ok": False, "error": str(exc), "semi_auto_confirmed": False}
    return {
        "ok": True,
        **norm,
        "semi_auto_confirmed": False,
        "order_preset": norm,
        "preset": norm,
    }


# ---------------------------------------------------------------------------------------------
# Item 505: loopback read-only HTTP entry (`noesis-nautilus-readonly`, 127.0.0.1:16906/mcp).
#
# A separate SDK 2.x `MCPServer` with native stateless Streamable HTTP (protocol 2026-07-28:
# `server/discover`, no `initialize`, no `Mcp-Session-Id`) registers exactly the two
# projections below. The twelve stdio tools above stay on `mcp` and are never registered there,
# so `stage_semi_auto_order_preset` is an unknown tool on that entry and creates nothing.
# Neither projection takes an argument: the operator fixes every source at launch, and no
# caller can name a path, a clock or an entitlement.
# ---------------------------------------------------------------------------------------------

STAGER_TOOL_NAME = "stage_semi_auto_order_preset"
READONLY_SERVER_NAME = "noesis-nautilus-readonly"
READONLY_LOOPBACK_HOST = "127.0.0.1"
READONLY_DEFAULT_PORT = 16906
READONLY_HTTP_PATH = "/mcp"
TV_BRIDGE_AUDIT_TOOL = "get_tv_bridge_audit_status"
OPTIONS_GEX_TOOL = "get_options_surface_and_gex_snapshot"
READONLY_TOOL_NAMES: tuple[str, ...] = (OPTIONS_GEX_TOOL, TV_BRIDGE_AUDIT_TOOL)


# --- get_options_surface_and_gex_snapshot (Quant 512 `tier0.options-surface-gex.v1`) ----------

OPTIONS_GEX_MANIFEST_FILENAME = "options_surface_gex_manifest.json"
OPTIONS_GEX_SCHEMA = "tier0.options-surface-gex.v1"
OPTIONS_GEX_RESPONSE_SCHEMA = "tier0.readonly-options-surface-gex-projection.v1"
GEX_FIELD = "gex_usd_delta_change_per_1pct_spot_move"
VEX_FIELD = "vex_usd_per_1pct_iv_move"
CEX_FIELD = "cex_usd_per_calendar_day"
_OPTIONS_CONVENTIONS_EXACT = {
    "gex_unit": "usd_delta_change_per_1pct_spot_move",
    "vex_unit": "usd_per_1pct_iv_move",
    "cex_unit": "usd_per_calendar_day_delta_bleed",
    "sign_convention": "dealer_long_call_short_put_assumption",
    "multiplier_policy": "explicit_contract_multiplier",
    "iv_units": "annualized_decimal",
}
_OPTIONS_NO_ARB_CHECKS = (
    "butterfly_ok",
    "calendar_ok",
    "put_call_parity_ok",
    "right_wing_asymptotic_ok",
)
_OPTIONS_REJECTION_REASONS = (
    "crossed_quote",
    "no_arb_violation",
    "stale_bar",
    "stale_quote",
    "truncated_pagination",
    "uninvertible_tail",
    "wide_spread",
    "zero_bid",
)
_SYNTHETIC_FEED = "SYNTHETIC_FIXTURE"
OPTIONS_RECEIVING_AUDIENCE = READONLY_SERVER_NAME
# Server-side freshness ceiling; a document may tighten it, never widen it.
_OPTIONS_MAX_AGE_CEILING_SECS = 180.0
# Producer id -> audiences its grant covers. No production producer is approved yet, so every
# production read stays UNAVAILABLE_UNAUTHORIZED, whatever the document says about itself, until
# an independently entitled producer and its grant are added here through review.
APPROVED_OPTIONS_PRODUCERS: Mapping[str, frozenset[str]] = {}


@dataclass(frozen=True, slots=True)
class OptionsGexSource:
    """Operator-fixed source of the options projection. Synthetic mode carries its own clock."""

    mode: Literal["production", "synthetic"]
    path: Path
    synthetic_clock_utc: datetime | None = None

    def __post_init__(self) -> None:
        if self.mode == "synthetic":
            if self.synthetic_clock_utc is None or self.synthetic_clock_utc.tzinfo is None:
                raise ValueError("the synthetic opt-in needs a timezone-aware fixture clock")
        elif self.synthetic_clock_utc is not None:
            raise ValueError("production reads the host clock only")


def production_options_gex_source() -> OptionsGexSource:
    return OptionsGexSource(
        "production", _resolve_data_root() / "manifests" / OPTIONS_GEX_MANIFEST_FILENAME
    )


def synthetic_options_gex_source(path: Path, clock_utc: datetime) -> OptionsGexSource:
    return OptionsGexSource("synthetic", path, clock_utc)


class _OptionsUnavailable(Exception):
    def __init__(self, status: str, reason: str) -> None:
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _opt_invalid(reason: str) -> _OptionsUnavailable:
    return _OptionsUnavailable("UNAVAILABLE_INVALID", reason)


def _opt_mapping(doc: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = doc.get(key)
    if not isinstance(value, Mapping):
        raise _opt_invalid(f"{key}_not_an_object")
    return value


def _opt_str(doc: Mapping[str, Any], key: str) -> str:
    value = doc.get(key)
    if not isinstance(value, str) or not value.strip():
        raise _opt_invalid(f"{key}_missing")
    return value


def _opt_exact(doc: Mapping[str, Any], key: str, expected: str) -> str:
    if _opt_str(doc, key) != expected:
        raise _opt_invalid(f"{key}_unexpected")
    return expected


def _opt_bool(doc: Mapping[str, Any], key: str) -> bool:
    value = doc.get(key)
    if not isinstance(value, bool):
        raise _opt_invalid(f"{key}_not_boolean")
    return value


def _opt_finite(doc: Mapping[str, Any], key: str) -> float:
    value = doc.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise _opt_invalid(f"{key}_not_finite")
    return float(value)


def _opt_count(doc: Mapping[str, Any], key: str) -> int:
    value = doc.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise _opt_invalid(f"{key}_not_a_count")
    return value


def _opt_utc(doc: Mapping[str, Any], key: str) -> datetime:
    raw = _opt_str(doc, key)
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise _opt_invalid(f"{key}_not_iso8601") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != UTC.utcoffset(None):
        raise _opt_invalid(f"{key}_not_utc")
    return parsed


def _opt_date(doc: Mapping[str, Any], key: str) -> str:
    raw = _opt_str(doc, key)
    try:
        datetime.strptime(raw, "%Y-%m-%d")  # noqa: DTZ007 (a calendar date, no instant)
    except ValueError as exc:
        raise _opt_invalid(f"{key}_not_iso_date") from exc
    return raw


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token}")


def _read_options_document(path: Path) -> Mapping[str, Any]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise _OptionsUnavailable("UNAVAILABLE_MISSING", "source_missing") from exc
    except OSError as exc:
        raise _OptionsUnavailable("UNAVAILABLE_MISSING", "source_unreadable") from exc
    try:
        doc = json.loads(raw, parse_constant=_reject_json_constant)
    except (ValueError, UnicodeDecodeError) as exc:
        raise _opt_invalid("source_malformed_json") from exc
    if not isinstance(doc, Mapping):
        raise _opt_invalid("source_not_an_object")
    return doc


def _project_options_symbol(entry: Any, greeks_model: str) -> tuple[dict[str, Any], bool]:
    if not isinstance(entry, Mapping):
        raise _opt_invalid("symbol_entry_not_an_object")
    if _opt_str(entry, "greeks_model") != greeks_model:
        raise _opt_invalid("symbol_greeks_model_differs_from_conventions")
    checks_doc = _opt_mapping(entry, "no_arbitrage_checks")
    checks = {name: _opt_bool(checks_doc, name) for name in _OPTIONS_NO_ARB_CHECKS}
    rejected_doc = _opt_mapping(entry, "contracts_rejected_by_reason")
    skew_doc = _opt_mapping(entry, "iv_skew_25d_by_expiry")
    skew: dict[str, float] = {}
    for expiry in sorted(skew_doc):
        skew[_opt_date({"expiry": expiry}, "expiry")] = _opt_finite(skew_doc, expiry)
    projected = {
        "symbol": _opt_str(entry, "symbol"),
        "open_interest_date": _opt_date(entry, "open_interest_date"),
        "greeks_model": greeks_model,
        "sign_convention": _opt_exact(
            entry, "sign_convention", _OPTIONS_CONVENTIONS_EXACT["sign_convention"]
        ),
        "spot_reference": _opt_finite(entry, "spot_reference"),
        "spot_timestamp_utc": _opt_utc(entry, "spot_timestamp_utc").isoformat(),
        GEX_FIELD: _opt_finite(entry, GEX_FIELD),
        VEX_FIELD: _opt_finite(entry, VEX_FIELD),
        CEX_FIELD: _opt_finite(entry, CEX_FIELD),
        "iv_skew_25d_by_expiry": skew,
        "uoa_active": _opt_bool(entry, "uoa_active"),
        "uoa_call_put_ratio": _opt_finite(entry, "uoa_call_put_ratio"),
        "uoa_vol_oi_ratio": _opt_finite(entry, "uoa_vol_oi_ratio"),
        "contracts_included": _opt_count(entry, "contracts_included"),
        "contracts_rejected_by_reason": {
            name: _opt_count(rejected_doc, name) for name in _OPTIONS_REJECTION_REASONS
        },
        "no_arbitrage_checks": checks,
    }
    return projected, all(checks.values())


def _authorize_options_document(
    doc: Mapping[str, Any], source: OptionsGexSource, producer_id: str
) -> dict[str, Any]:
    entitlement_doc = _opt_mapping(doc, "entitlement")
    entitlement = {
        "entitled": _opt_bool(entitlement_doc, "entitled"),
        "feed": _opt_str(entitlement_doc, "feed"),
        "entitlement_ref": _opt_str(entitlement_doc, "entitlement_ref"),
        "redistribution_allowed": _opt_bool(entitlement_doc, "redistribution_allowed"),
    }
    synthetic_doc = (
        _opt_str(doc, "source_class") == ORIGINAL_SYNTHETIC
        or entitlement["feed"] == _SYNTHETIC_FEED
    )
    if source.mode == "synthetic":
        if doc["source_class"] != ORIGINAL_SYNTHETIC or entitlement["feed"] != _SYNTHETIC_FEED:
            raise _OptionsUnavailable(
                "UNAVAILABLE_UNAUTHORIZED", "synthetic_opt_in_needs_original_synthetic_source"
            )
    elif synthetic_doc:
        raise _OptionsUnavailable(
            "UNAVAILABLE_SYNTHETIC_NOT_OPTED_IN", "synthetic_source_without_operator_opt_in"
        )
    else:
        # The document's own entitlement flag never confers access; only a reviewed grant does.
        audiences = APPROVED_OPTIONS_PRODUCERS.get(producer_id)
        if audiences is None:
            raise _OptionsUnavailable("UNAVAILABLE_UNAUTHORIZED", "producer_not_approved")
        if OPTIONS_RECEIVING_AUDIENCE not in audiences:
            raise _OptionsUnavailable(
                "UNAVAILABLE_UNAUTHORIZED", "grant_excludes_receiving_audience"
            )
    if not entitlement["entitled"]:
        raise _OptionsUnavailable("UNAVAILABLE_UNAUTHORIZED", "entitlement_not_granted")
    return entitlement


def _options_base(source: OptionsGexSource | None) -> dict[str, Any]:
    return {
        "schema_version": OPTIONS_GEX_RESPONSE_SCHEMA,
        "source_schema_version": OPTIONS_GEX_SCHEMA,
        "source_mode": source.mode if source is not None else None,
        "read_only": True,
        "real_data": False,
        "broker_calls": 0,
        "live_execution_enabled": False,
    }


def project_options_surface_and_gex(
    source: OptionsGexSource | None, *, host_now_utc: datetime | None = None
) -> dict[str, Any]:
    """Documented aggregates of `options_surface_gex_manifest.json`, or UNAVAILABLE_* with none.

    Missing, stale, future-dated, unauthorized, invalid and no-arbitrage-failed sources return
    empty symbols and the reason. Synthetic mode uses the operator's fixture clock and is
    always `real_data: false`; production uses the host clock (`host_now_utc` is a test seam).
    """
    try:
        if source is None:
            raise _OptionsUnavailable("UNAVAILABLE_MISSING", "source_not_configured")
        doc = _read_options_document(source.path)
        _opt_exact(doc, "schema_version", OPTIONS_GEX_SCHEMA)
        if doc.get("live_execution_enabled") is not False:
            raise _opt_invalid("live_execution_enabled_not_false")
        if doc.get("paper_only") is not True:
            raise _opt_invalid("paper_only_not_true")
        conventions_doc = _opt_mapping(doc, "conventions")
        conventions: dict[str, Any] = {
            "greeks_model": _opt_str(conventions_doc, "greeks_model"),
            **{
                key: _opt_exact(conventions_doc, key, value)
                for key, value in _OPTIONS_CONVENTIONS_EXACT.items()
            },
            "bsm_carry_db_dr": _opt_finite(conventions_doc, "bsm_carry_db_dr"),
        }
        as_of = _opt_utc(doc, "as_of_utc")
        declared_max_age = _opt_finite(doc, "max_age_seconds")
        if declared_max_age <= 0:
            raise _opt_invalid("max_age_seconds_not_positive")
        max_age = min(declared_max_age, _OPTIONS_MAX_AGE_CEILING_SECS)
        producer_id = _opt_str(doc, "producer_id")
        producer_code_digest = _opt_str(doc, "producer_code_digest")
        raw_symbols = doc.get("symbols")
        if not isinstance(raw_symbols, list) or not raw_symbols:
            raise _opt_invalid("symbols_missing")
        checked = [
            _project_options_symbol(entry, conventions["greeks_model"]) for entry in raw_symbols
        ]
        entitlement = _authorize_options_document(doc, source, producer_id)
        now = (
            source.synthetic_clock_utc
            if source.mode == "synthetic"
            else (host_now_utc or datetime.now(UTC))
        )
        if now is None:
            raise _opt_invalid("clock_unavailable")
        age = (now - as_of).total_seconds()
        if age < 0:
            raise _OptionsUnavailable("UNAVAILABLE_FUTURE", "as_of_after_clock")
        if age > max_age:
            raise _OptionsUnavailable("UNAVAILABLE_STALE", "age_exceeds_max_age")
        if not all(passed for _, passed in checked):
            raise _OptionsUnavailable("UNAVAILABLE_NO_ARB_FAILED", "no_arbitrage_check_false")
    except _OptionsUnavailable as exc:
        return {
            **_options_base(source),
            "ok": False,
            "status": exc.status,
            "reason": exc.reason,
            "symbols": [],
        }
    synthetic = source.mode == "synthetic"
    return {
        **_options_base(source),
        "ok": True,
        "status": "OK_SYNTHETIC" if synthetic else "OK",
        "reason": "synthetic_fixture_opt_in" if synthetic else "approved_producer",
        "real_data": not synthetic,
        "as_of_utc": as_of.isoformat(),
        "clock_source": "operator_fixture_clock" if synthetic else "host_clock",
        "age_seconds": age,
        "max_age_seconds": max_age,
        "source_class": doc["source_class"],
        "producer_id": producer_id,
        "producer_code_digest": producer_code_digest,
        "entitlement": entitlement,
        "conventions": conventions,
        "symbols": [projected for projected, _ in checked],
    }


# --- The SDK 2.x loopback entry ------------------------------------------------------------------


def build_readonly_http_server(
    options_source: OptionsGexSource | None,
    bridge_source: BridgeAuditSource,
    release: ReleaseIdentity | None = None,
) -> Any:
    """Build the read-only `MCPServer` with exactly `READONLY_TOOL_NAMES` and nothing else."""
    if not _MCP_SDK_V2:
        raise RuntimeError(
            "the read-only HTTP entry needs MCP SDK 2.x (uv sync --no-default-groups "
            "--group readonly-mcp); SDK 1.x keeps serving the stdio tools"
        )
    # Built once with the server object: the release identity is read here from the module that
    # serves the call (MASTER 505/e7935, C37), and the three production roots come from the
    # default provider at each call (Clarifications 02 C31, C39).
    bridge_projection = TvBridgeAuditProjection(bridge_source, release=release)
    server = FastMCP(
        READONLY_SERVER_NAME,
        instructions=(
            "Read-only Noesis projections over loopback. Each tool returns documented "
            "aggregates or an UNAVAILABLE_* reason. No tool calls a broker, writes a file or "
            "stages an order."
        ),
    )

    @server.tool(name=TV_BRIDGE_AUDIT_TOOL, annotations=_READ_ONLY_LOCAL)
    def get_tv_bridge_audit_status() -> dict[str, Any]:
        """Content-free status of the TV bridge audit store (tier0.tv-bridge-audit-status.v1).

        Counts under fixed labels, aggregate instants, the serving code's release identity and
        receipt status UNAVAILABLE/NO_RECEIPT_SOURCE. No symbol, alert id, price or path.
        """
        return bridge_projection()

    @server.tool(name=OPTIONS_GEX_TOOL, annotations=_READ_ONLY_LOCAL)
    def get_options_surface_and_gex_snapshot() -> dict[str, Any]:
        """Documented aggregates of options_surface_gex_manifest.json (options-surface-gex v1).

        Per symbol: GEX, VEX and CEX exposures, 25-delta skew, UOA ratios, rejection counts and
        the four no-arbitrage checks, with the declared Greeks model, dealer sign assumption,
        multiplier policy, age, source class and entitlement. Missing, stale, future-dated,
        unauthorized, invalid or no-arbitrage-failed sources return UNAVAILABLE_* and no symbols.
        """
        return project_options_surface_and_gex(options_source)

    return server


def readonly_transport_security(port: int) -> Any:
    """DNS-rebinding protection pinned to this loopback listener's Host and Origin."""
    from mcp.server.transport_security import TransportSecuritySettings

    hosts = [f"{READONLY_LOOPBACK_HOST}:{port}", f"localhost:{port}"]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=[f"http://{host}" for host in hosts],
    )


def _parse_synthetic_clock(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError("the synthetic clock needs an explicit UTC offset")
    return parsed


def run_readonly_http(args: argparse.Namespace) -> int:
    """Serve the two projections over stateless Streamable HTTP on 127.0.0.1 only."""
    if (args.synthetic_options_fixture is None) != (args.synthetic_clock is None):
        print("--synthetic-options-fixture and --synthetic-clock go together", file=sys.stderr)
        return 2
    if not 0 < args.port < 65536:
        print("--port must be a TCP port", file=sys.stderr)
        return 2
    if not _MCP_SDK_V2:
        print(
            json.dumps({"ok": False, "reason": "MCP_SDK_2_REQUIRED", "mcp_sdk_major": 1}),
            file=sys.stderr,
        )
        return 2
    options_source = (
        synthetic_options_gex_source(args.synthetic_options_fixture, args.synthetic_clock)
        if args.synthetic_options_fixture is not None
        else production_options_gex_source()
    )
    if args.synthetic_bridge_data_root is not None and getattr(
        args, "allow_local_bridge_audit", False
    ):
        print(
            "--synthetic-bridge-data-root and --allow-local-bridge-audit are mutually exclusive",
            file=sys.stderr,
        )
        return 2
    bridge_source = (
        synthetic_bridge_audit_source(args.synthetic_bridge_data_root)
        if args.synthetic_bridge_data_root is not None
        else (
            opt_in_local_bridge_audit_source()
            if getattr(args, "allow_local_bridge_audit", False)
            else production_bridge_audit_source()
        )
    )
    server = build_readonly_http_server(options_source, bridge_source)
    names = sorted(tool.name for tool in asyncio.run(server.list_tools()))
    if names != sorted(READONLY_TOOL_NAMES):
        print(json.dumps({"ok": False, "tools": names}), file=sys.stderr)
        return 1
    if args.list_readonly_tools:
        print(json.dumps({"ok": True, "server": READONLY_SERVER_NAME, "tools": names}))
        return 0
    server.run(
        transport="streamable-http",
        host=READONLY_LOOPBACK_HOST,
        port=args.port,
        streamable_http_path=READONLY_HTTP_PATH,
        json_response=True,
        stateless_http=True,
        transport_security=readonly_transport_security(args.port),
    )
    return 0


def run_smoke_check() -> dict[str, Any]:
    """Verify all 12 FastMCP tools register cleanly and pass offline checks."""
    expected = [
        "check_prewall_pit_session",
        "compute_risk_sized_stop",
        "evaluate_l1_queue_markout",
        "get_engine_backbone_status",
        "get_live_performance_manifest",
        "get_live_tier_status_manifest",
        "get_live_watchlist_manifest",
        "get_tv_ecosystem_and_first_hint_snapshot",
        "inspect_venue_profile",
        "rank_symbols_advisory",
        "run_prewall_native_backbone_parity",
        "stage_semi_auto_order_preset",
    ]

    def _list_tools() -> list[str]:
        return sorted(t.name for t in asyncio.run(mcp.list_tools()))

    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            tools = pool.submit(_list_tools).result()
    except RuntimeError:
        tools = _list_tools()

    try:
        _live("paper_farm")  # the staging and manifest checks below need the package
        st = get_engine_backbone_status()
        vp = inspect_venue_profile()
        vp_alp1000 = inspect_venue_profile("ALPACA_PAPER_1000")
        vp_live_t1 = inspect_venue_profile("ALPACA_LIVE_PRO_LINE_1000", intent="PROTECTIVE")
        vp_live_t3 = inspect_venue_profile("ALPACA_LIVE_PRO_LINE_1000")
        vp_ibkr_live = inspect_venue_profile("IBKR_LIVE_3000", intent="PROTECTIVE")
        stop = compute_risk_sized_stop("100.00", "LONG", "100000")
        pit = check_prewall_pit_session("2026-10-15")
        par = run_prewall_native_backbone_parity()
        with TemporaryDirectory() as tmp:
            staged = stage_semi_auto_order_preset(
                symbol="NVDA",
                side="BUY",
                session="RTH",
                staged_path=str(Path(tmp) / "staged.json"),
            )
            wl_miss = get_live_watchlist_manifest(str(Path(tmp) / "missing_wl.json"))
            pf_miss = get_live_performance_manifest(str(Path(tmp) / "missing_perf.json"))
            wl_refused = get_live_watchlist_manifest("~/.codex/auth.json")
            pf_refused = get_live_performance_manifest("~/.claude/.credentials.json")
            prev_data_root = os.environ.get("TIER0_DATA_ROOT")
            os.environ["TIER0_DATA_ROOT"] = tmp
            try:
                lt_miss = get_live_tier_status_manifest()
                tv_miss = get_tv_ecosystem_and_first_hint_snapshot()
            finally:
                if prev_data_root is None:
                    os.environ.pop("TIER0_DATA_ROOT", None)
                else:
                    os.environ["TIER0_DATA_ROOT"] = prev_data_root
            l1_miss = evaluate_l1_queue_markout("NVDA", day="2026-10-15", root=tmp)
            rk_miss = rank_symbols_advisory(day="2026-10-15", root=tmp)
            term_gen = get_terminal_generation_manifest(symbol="NVDA", manifest_dir=tmp)

        ok = (
            tools == sorted(expected)
            and st["environment"] == "SANDBOX"
            and st["broker_ports_open"] == 0
            and st["live_execution_enabled"] is False
            and vp["allowed"] is True
            and vp_alp1000["allowed"] is True
            and vp_alp1000["max_rpm"] == 1000
            and vp_alp1000["exit_reserve_rpm"] == 100
            and vp_alp1000["live_execution_enabled"] is False
            and vp_alp1000["order_handle_spec"]["trailing_modify_cadence_secs"] >= 1.0
            and vp_live_t1["allowed"] is True
            and vp_live_t1["executable_now"] is True
            and vp_live_t1["live_execution_enabled"] is False
            and vp_live_t3["allowed"] is False
            and vp_live_t3["executable_now"] is False
            and vp_ibkr_live["allowed"] is False
            and vp_ibkr_live["executable_now"] is False
            and int(stop["shares"]) > 0
            and pit["pre_wall_ok"] is True
            and par["overall_ok"] is True
            and staged["ok"] is True
            and staged["semi_auto_confirmed"] is False
            and wl_miss["ok"] is False
            and pf_miss["ok"] is False
            and wl_refused["ok"] is False
            and pf_refused["ok"] is False
            and lt_miss["ok"] is False
            and lt_miss["read_only"] is True
            and lt_miss["broker_calls"] == 0
            and tv_miss["ok"] is False
            and tv_miss["read_only"] is True
            and tv_miss["broker_calls"] == 0
            and tv_miss["live_execution_enabled"] is False
            and l1_miss["ok"] is False
            and rk_miss["ok"] is False
            and term_gen["ok"] is True
            and term_gen["read_only"] is True
            and term_gen["broker_calls"] == 0
            and term_gen["live_execution_enabled"] is False
            and len(term_gen["generation_hash"]) == 64
        )
        return {
            "ok": ok,
            "tools_count": len(tools),
            "tools": tools,
            "environment": st["environment"],
            "live_execution_enabled": st["live_execution_enabled"],
            "stop_shares": stop["shares"],
        }
    except LivePackageUnavailableError as exc:
        # Initialization and listing still succeeded; report the missing capability.
        return {"ok": False, "tools_count": len(tools), "tools": tools, "unavailable": str(exc)}


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting --smoke/--self-check or stdio MCP transport."""
    ap = argparse.ArgumentParser(description="Tier-0 native NautilusTrader v2 MCP server")
    ap.add_argument("--smoke", action="store_true", help="Verify all 12 tools offline and exit")
    ap.add_argument("--self-check", action="store_true", help="Alias for --smoke")
    ap.add_argument(
        "--readonly-http",
        action="store_true",
        help="Serve only the two read-only projections over stateless HTTP on 127.0.0.1 (SDK 2.x)",
    )
    ap.add_argument("--port", type=int, default=READONLY_DEFAULT_PORT, help="Loopback port")
    ap.add_argument(
        "--synthetic-options-fixture",
        type=Path,
        default=None,
        help="Opt in to an original synthetic options fixture (review and tests only)",
    )
    ap.add_argument(
        "--synthetic-clock",
        type=_parse_synthetic_clock,
        default=None,
        help="ISO-8601 clock with offset that belongs to the synthetic options fixture",
    )
    ap.add_argument(
        "--synthetic-bridge-data-root",
        type=Path,
        default=None,
        help="Opt in to an original synthetic TV bridge audit store under this data root",
    )
    ap.add_argument(
        "--allow-local-bridge-audit",
        action="store_true",
        help="Explicit operator opt-in activating LOCAL_BRIDGE_AUDIT on loopback :16906",
    )
    ap.add_argument(
        "--list-readonly-tools",
        action="store_true",
        help="With --readonly-http: print the registered read-only tools and exit",
    )
    ap.add_argument(
        "--read-only",
        action="store_true",
        help="Stdio with the eleven read tools; stage_semi_auto_order_preset is not registered",
    )
    ap.add_argument(
        "--terminal-mcp",
        action="store_true",
        help="Dedicated opt-in stdio server exposing only get_terminal_generation_manifest",
    )
    args = ap.parse_args(argv)
    if args.read_only and (
        args.readonly_http or args.smoke or args.self_check or args.terminal_mcp
    ):
        ap.error("--read-only selects the stdio transport and takes no other mode")
    if args.terminal_mcp and (args.readonly_http or args.smoke or args.self_check):
        ap.error("--terminal-mcp selects the dedicated opt-in stdio server and takes no other mode")
    if args.readonly_http:
        return run_readonly_http(args)
    if args.terminal_mcp:
        build_terminal_mcp_server().run(transport="stdio")
        return 0
    if args.smoke or args.self_check:
        res = run_smoke_check()
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.read_only:
        # Server-side omission (Hygiene 448/e7940): a call to the stager is an unknown tool
        # at the protocol layer and never reaches its handler.
        mcp.remove_tool(STAGER_TOOL_NAME)
    mcp.run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
