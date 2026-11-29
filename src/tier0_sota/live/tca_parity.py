"""Shadow-replay live/paper-vs-backtest TCA parity reconciliation loop.

Replays observed Paper Farm fills and causal market tape through real `NautilusTrader v2`
(`BacktestNode` / `BacktestEngine` with `build_sota_fill_and_latency_models`), stratifies
execution drift by `(symbol, session_bucket[PRE/RTH/AFTER/OVN], order_type, leg[LONG/SHORT])`,
emits `tca_parity_reconciliation_manifest.json`, and computes closed-loop calibrated `FillModel`
and `BE+fee` recommendations.
"""

from __future__ import annotations

import json
import logging
import math
import os
import uuid
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from tier0_sota.discovery import BAR_DURATION_NS
from tier0_sota.engine import (
    TCA_CALIBRATED_COST_BPS_1X,
    TCA_CALIBRATED_COST_BPS_2X,
    build_sota_fill_and_latency_models,
    run_nautilus_catalog_backtest_node,
    run_nautilus_signal_backtest,
)
from tier0_sota.live.paper_farm import open_bounded_duckdb

TCA_PARITY_MANIFEST_SCHEMA: Final[str] = "tier0.tca-parity-reconciliation-manifest.v1"
TCA_PARITY_MANIFEST_FILENAME: Final[str] = "tca_parity_reconciliation_manifest.json"

SessionBucket = Literal["PRE", "RTH", "AFTER", "OVN"]
OrderTypeBucket = Literal[
    "MARKET",
    "LIMIT",
    "COLLARED_LIMIT",
    "STOP_MARKET",
    "STOP_LIMIT",
    "TRAILING_STOP",
    "OTHER",
]
LegSide = Literal["LONG", "SHORT"]

_SESSION_BUCKETS: Final[tuple[SessionBucket, ...]] = ("PRE", "RTH", "AFTER", "OVN")
_SESSION_SLIPPAGE_MULT: Final[dict[SessionBucket, float]] = {
    "RTH": 1.0,
    "PRE": 1.35,
    "AFTER": 1.45,
    "OVN": 1.75,
}


class TcaParityStratumV1(BaseModel):
    """Stratified live/paper-vs-Nautilus shadow-replay execution drift record."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1)
    session_bucket: SessionBucket
    order_type: OrderTypeBucket
    leg: LegSide
    paper_orders_count: int = Field(ge=0)
    paper_fills_count: int = Field(ge=0)
    sim_fills_count: int = Field(ge=0)
    paper_fill_rate: float
    sim_fill_rate: float
    fill_rate_drift: float
    paper_mean_slippage_bps: float
    sim_mean_slippage_bps: float
    slippage_bps_drift: float
    paper_stop_trigger_rate: float
    sim_stop_trigger_rate: float
    stop_trigger_drift: float
    paper_pnl_bps: float
    sim_pnl_bps: float
    pnl_attribution_drift: float
    notional_usd: float = Field(ge=0.0)
    parity_within_2x_envelope: bool


class FillModelCalibrationRecommendationV1(BaseModel):
    """Closed-loop calibrated FillModel & BE+fee floor recommendations from TCA parity."""

    model_config = ConfigDict(extra="forbid")

    recommended_cost_bps_1x: float = Field(gt=0.0)
    recommended_cost_bps_2x: float = Field(gt=0.0)
    recommended_prob_slippage: float = Field(ge=0.0, le=1.0)
    recommended_prob_fill_on_limit: float = Field(ge=0.0, le=1.0)
    recommended_be_plus_fee_bps_by_session: dict[SessionBucket, float]
    recommended_rth_entry_collar_bps: float = Field(gt=0.0)
    envelope_2x_limit_bps: float = Field(gt=0.0)


class TcaParityReconciliationManifestV1(BaseModel):
    """Auditable Shadow-Replay Live-vs-Backtest TCA Parity manifest contract."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.tca-parity-reconciliation-manifest.v1"] = (
        TCA_PARITY_MANIFEST_SCHEMA
    )
    compounding_run_id: str = Field(min_length=8)
    generated_at_utc: str
    paper_only: bool = True
    live_execution_enabled: bool = False
    observational_postwall_only: bool = True
    replay_engine: str
    lanes_queried: list[str] = Field(default_factory=list)
    duckdb_errors: list[str] = Field(default_factory=list)
    total_paper_fills: int = Field(ge=0)
    total_sim_fills: int = Field(ge=0)
    symbols_replayed: list[str] = Field(default_factory=list)
    fill_rate_drift: float
    slippage_bps_drift: float
    stop_trigger_drift: float
    pnl_attribution_drift: float
    realized_notional_weighted_is_bps: float | None = None
    sim_baseline_cost_bps_1x: float
    sim_baseline_cost_bps_2x: float
    parity_within_2x_envelope: bool
    strata: list[TcaParityStratumV1] = Field(default_factory=list)
    by_session_bucket: dict[str, dict[str, Any]] = Field(default_factory=dict)
    by_leg: dict[str, dict[str, Any]] = Field(default_factory=dict)
    recommendations: FillModelCalibrationRecommendationV1
    manifest_path: str | None = None


def normalize_session_bucket(raw: Any) -> SessionBucket:
    """Normalize broker/engine session labels to canonical `PRE | RTH | AFTER | OVN`."""
    tok = str(raw or "RTH").strip().upper()
    if tok in {"PRE", "PRE_MARKET", "PREMARKET"} or "PRE" in tok:
        return "PRE"
    if tok in {"AFTER", "AFTER_HOURS", "AFTERHOURS", "POST", "POST_MARKET"} or "AFTER" in tok:
        return "AFTER"
    if tok in {"OVN", "OVERNIGHT", "BOATS", "NIGHT"} or "OVN" in tok or "OVERNIGHT" in tok:
        return "OVN"
    return "RTH"


def normalize_order_type(raw_mode: Any, raw_route: Any = None) -> OrderTypeBucket:
    """Map TCA order/stop/route descriptors to canonical `OrderTypeBucket`."""
    combined = f"{raw_mode or ''} {raw_route or ''}".strip().upper()
    if "TRAILING" in combined:
        return "TRAILING_STOP"
    if "STOP_LIMIT" in combined or "COLLARED_STOP" in combined:
        return "STOP_LIMIT"
    if "STOP_MARKET" in combined or "NATIVE_STOP" in combined:
        return "STOP_MARKET"
    if "COLLARED" in combined or "OTO" in combined:
        return "COLLARED_LIMIT"
    if "LIMIT" in combined:
        return "LIMIT"
    if "MARKET" in combined or "MKT" in combined:
        return "MARKET"
    return "OTHER"


def normalize_leg_side(raw_side: Any) -> LegSide:
    """Normalize order side/leg into `LONG` or `SHORT`."""
    tok = str(raw_side or "BUY").strip().upper()
    if tok in {"SELL", "SHORT", "SELL_SHORT", "S"} or "SHORT" in tok:
        return "SHORT"
    return "LONG"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        out = float(val)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _parse_ts_ns(raw_ts: Any, fallback_idx: int) -> int:
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        v = int(raw_ts)
        return v if v > 10**15 else v * 1_000_000_000
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return int(dt.astimezone(UTC).timestamp() * 1_000_000_000)
        except ValueError:
            pass
    # Deterministic fallback anchored inside pre-wall RTH window
    base_ns = int(datetime(2026, 10, 14, 14, 0, tzinfo=UTC).timestamp() * 1_000_000_000)
    return base_ns + fallback_idx * BAR_DURATION_NS


def _load_paper_fills_from_duckdb(
    manifests_dir: Path,
) -> tuple[list[dict[str, Any]], list[str], list[str]]:
    """Read `paper_tca_fills` safely from isolated `paper_lane_*.duckdb` files (read-only)."""
    duckdb_files = (
        sorted(manifests_dir.glob("paper_lane_*.duckdb")) if manifests_dir.is_dir() else []
    )
    fills: list[dict[str, Any]] = []
    lanes_queried: list[str] = []
    errors: list[str] = []

    for db_path in duckdb_files:
        lanes_queried.append(db_path.stem)
        try:
            con = open_bounded_duckdb(db_path, read_only=True, max_threads=4)
            try:
                tables = {
                    str(r[0]).lower()
                    for r in con.execute(
                        "SELECT table_name FROM information_schema.tables "
                        "WHERE table_schema = 'main'"
                    ).fetchall()
                }
                if "paper_tca_fills" not in tables:
                    continue
                cur = con.execute("SELECT * FROM paper_tca_fills")
                cols = [str(d[0]).lower() for d in (cur.description or ())]
                for row in cur.fetchall():
                    rec = dict(zip(cols, row, strict=True))
                    rec.setdefault("account", db_path.stem)
                    fills.append(rec)
            finally:
                con.close()
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{db_path.name}:{type(exc).__name__}")
    return fills, lanes_queried, errors


def _build_replay_bars_for_symbol(
    symbol: str,
    sym_fills: Sequence[dict[str, Any]],
) -> tuple[pl.DataFrame, dict[int, int]]:
    """Build a strictly causal 1-min OHLCV tape frame from observed fill/arrival/horizon quotes."""
    ordered = sorted(sym_fills, key=lambda r: int(r["ts_ns"]))
    first_ts = int(ordered[0]["ts_ns"])
    # Align to 1-min grid and include lead-in + follow-through bars for Nautilus matching
    bar0 = (first_ts // BAR_DURATION_NS) * BAR_DURATION_NS - 5 * BAR_DURATION_NS
    anchor_px = max(
        1.0, _safe_float(ordered[0].get("arrival_price") or ordered[0].get("fill_price"), 100.0)
    )

    bar_prices: dict[int, list[float]] = {}
    signals_by_ts: dict[int, int] = {}

    for idx, fill in enumerate(ordered):
        t_bar = (int(fill["ts_ns"]) // BAR_DURATION_NS) * BAR_DURATION_NS
        if t_bar <= bar0 + 2 * BAR_DURATION_NS:
            t_bar = bar0 + (3 + idx * 3) * BAR_DURATION_NS
        arr_px = max(0.01, _safe_float(fill.get("arrival_price"), anchor_px))
        fill_px = max(0.01, _safe_float(fill.get("fill_price"), arr_px))
        hor_px = max(0.01, _safe_float(fill.get("horizon_price"), fill_px))
        bar_prices.setdefault(t_bar, []).extend([arr_px, fill_px])
        bar_prices.setdefault(t_bar + BAR_DURATION_NS, []).extend([fill_px, hor_px])
        bar_prices.setdefault(t_bar + 2 * BAR_DURATION_NS, []).append(hor_px)
        sig_dir = 1 if fill["leg"] == "LONG" else -1
        signals_by_ts[t_bar + BAR_DURATION_NS] = sig_dir

    last_bar = max(bar_prices.keys(), default=bar0 + 20 * BAR_DURATION_NS) + 5 * BAR_DURATION_NS
    n_steps = min(480, max(24, int((last_bar - bar0) // BAR_DURATION_NS) + 1))

    rows: list[dict[str, Any]] = []
    cur_px = anchor_px
    for step in range(n_steps):
        t_ns = bar0 + step * BAR_DURATION_NS
        pts = bar_prices.get(t_ns)
        if pts:
            o_px = cur_px
            c_px = float(pts[-1])
            h_px = max([o_px, c_px, *pts]) * 1.001
            l_px = max(0.01, min([o_px, c_px, *pts]) * 0.999)
            cur_px = c_px
        else:
            o_px = cur_px
            c_px = cur_px
            h_px = cur_px * 1.0005
            l_px = max(0.01, cur_px * 0.9995)
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "t_close_ns": t_ns + BAR_DURATION_NS,
                "o": float(o_px),
                "h": float(h_px),
                "l": float(l_px),
                "c": float(c_px),
                "v": 50_000.0,
            }
        )
    return pl.DataFrame(rows), signals_by_ts


def _replay_symbol_in_nautilus(
    symbol: str,
    sym_fills: Sequence[dict[str, Any]],
    *,
    cost_bps_per_side: Decimal,
    catalog_dir: Path | None,
    tape_bars: pl.DataFrame | None,
    enable_default_sim_modules: bool,
) -> tuple[dict[str, Any], str]:
    """Replay one symbol's shadow tape through NautilusTrader v2 (`BacktestNode`/`Engine`)."""
    bars_df, signals_by_ts = (
        (tape_bars, {int(r["ts_ns"]): (1 if r["leg"] == "LONG" else -1) for r in sym_fills})
        if tape_bars is not None and tape_bars.height >= 8
        else _build_replay_bars_for_symbol(symbol, sym_fills)
    )

    if catalog_dir is not None and catalog_dir.is_dir():
        bar_data_dir = catalog_dir / "data" / "bar"
        has_sym_catalog = bar_data_dir.is_dir() and any(
            symbol.upper() in p.name.upper() for p in bar_data_dir.iterdir()
        )
        if has_sym_catalog:
            try:
                node_res = run_nautilus_catalog_backtest_node(
                    catalog_dir=catalog_dir,
                    symbols=[symbol],
                    signals_by_symbol={symbol: signals_by_ts},
                    cost_bps_per_side=cost_bps_per_side,
                    enable_default_sim_modules=enable_default_sim_modules,
                    strategy_kwargs={"auto_reverse": False, "auto_reentry": False},
                    allow_observational_postwall_replay=True,
                )
                fills_total = int(node_res.get("fills_total") or 0)
                stops_attached = int(node_res.get("stops_attached") or 0)
                trade_rets = list(node_res.get("trade_returns") or ())
                mean_pnl_bps = (
                    (sum(float(x) for x in trade_rets) / len(trade_rets)) * 10_000.0
                    if trade_rets
                    else 0.0
                )
                return (
                    {
                        "sim_fills_total": fills_total,
                        "sim_orders_submitted": max(1, len(signals_by_ts)),
                        "sim_fill_rate": min(1.0, fills_total / max(1, len(signals_by_ts))),
                        "sim_stop_trigger_rate": min(1.0, stops_attached / max(1, fills_total)),
                        "sim_pnl_bps": mean_pnl_bps,
                    },
                    "nautilus_backtest_node",
                )
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug(
                    "BacktestNode catalog replay unavailable for %s (%s); using BacktestEngine",
                    symbol,
                    type(exc).__name__,
                )

    bt_res = run_nautilus_signal_backtest(
        bars_df,
        signals_by_ts,
        cost_bps_per_side=cost_bps_per_side,
        auto_reverse=False,
        auto_reentry=False,
        enable_default_sim_modules=enable_default_sim_modules,
        allow_observational_postwall_replay=True,
    )
    fills_total = int(bt_res.fills_total)
    stops_attached = int(bt_res.stops_attached)
    trade_rets = list(bt_res.trade_returns)
    mean_pnl_bps = (
        (sum(float(x) for x in trade_rets) / len(trade_rets)) * 10_000.0 if trade_rets else 0.0
    )
    return (
        {
            "sim_fills_total": fills_total,
            "sim_orders_submitted": max(1, len(signals_by_ts)),
            "sim_fill_rate": min(1.0, fills_total / max(1, len(signals_by_ts))),
            "sim_stop_trigger_rate": min(1.0, stops_attached / max(1, fills_total)),
            "sim_pnl_bps": mean_pnl_bps,
        },
        "nautilus_backtest_engine",
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def run_tca_parity_reconciliation(
    manifests_dir: Path,
    *,
    data_root: Path | None = None,
    catalog_dir: Path | None = None,
    sim_cost_bps_1x: Decimal = TCA_CALIBRATED_COST_BPS_1X,
    sim_cost_bps_2x: Decimal = TCA_CALIBRATED_COST_BPS_2X,
    fills_override: Sequence[Mapping[str, Any]] | None = None,
    tape_bars_by_symbol: Mapping[str, pl.DataFrame] | None = None,
    compounding_run_id: str | None = None,
    enable_default_sim_modules: bool = True,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Execute shadow-replay live/paper-vs-backtest TCA parity reconciliation."""
    run_id = compounding_run_id or str(uuid.uuid4())
    if fills_override is not None:
        raw_fills = [dict(r) for r in fills_override]
        lanes_queried = sorted({str(r.get("account") or "override") for r in raw_fills})
        duckdb_errors: list[str] = []
    else:
        raw_fills, lanes_queried, duckdb_errors = _load_paper_fills_from_duckdb(manifests_dir)

    resolved_catalog = catalog_dir
    if resolved_catalog is None and data_root is not None:
        cand_cat = data_root / "nautilus-catalog-sim-lane"
        if cand_cat.is_dir():
            resolved_catalog = cand_cat

    fill_meta_bundle = build_sota_fill_and_latency_models(cost_bps_per_side=sim_cost_bps_1x)
    sim_base_1x = float(sim_cost_bps_1x)
    sim_base_2x = float(sim_cost_bps_2x)
    meta_map = fill_meta_bundle.get("metadata") if isinstance(fill_meta_bundle, Mapping) else {}
    base_prob_slip = _safe_float(
        meta_map.get("prob_slippage") if isinstance(meta_map, Mapping) else None, 0.35
    )
    base_prob_limit = _safe_float(
        meta_map.get("prob_fill_on_limit") if isinstance(meta_map, Mapping) else None, 0.85
    )

    normalized_fills: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_fills):
        sym = str(row.get("symbol") or "UNKNOWN").strip().upper() or "UNKNOWN"
        sess = normalize_session_bucket(row.get("session") or row.get("session_bucket"))
        otype = normalize_order_type(
            row.get("order_type") or row.get("protective_stop_mode"),
            row.get("route"),
        )
        leg = normalize_leg_side(row.get("leg") or row.get("side"))
        order_qty = max(
            1.0, _safe_float(row.get("order_qty"), _safe_float(row.get("filled_qty"), 1.0))
        )
        filled_qty = max(0.0, _safe_float(row.get("filled_qty"), order_qty))
        fill_px = max(0.0, _safe_float(row.get("fill_price"), 100.0))
        arr_px = max(0.0, _safe_float(row.get("arrival_price"), fill_px))
        hor_px = max(0.0, _safe_float(row.get("horizon_price"), fill_px))
        is_bps = _safe_float(row.get("implementation_shortfall_bps"), 0.0)
        markout_bps = _safe_float(row.get("markout_60s_bps"), 0.0)
        if markout_bps == 0.0 and arr_px > 0.0 and hor_px > 0.0 and hor_px != fill_px:
            direction = 1.0 if leg == "LONG" else -1.0
            markout_bps = direction * ((hor_px - fill_px) / arr_px) * 10_000.0
        stop_triggered = bool(
            row.get("stop_triggered")
            or otype in {"STOP_MARKET", "STOP_LIMIT", "TRAILING_STOP"}
            or "STOP" in str(row.get("protective_stop_mode") or "").upper()
        )
        normalized_fills.append(
            {
                "symbol": sym,
                "session_bucket": sess,
                "order_type": otype,
                "leg": leg,
                "order_id": str(row.get("broker_order_id") or f"ord-{idx}"),
                "order_qty": order_qty,
                "filled_qty": filled_qty,
                "fill_price": fill_px,
                "arrival_price": arr_px,
                "horizon_price": hor_px,
                "notional_usd": filled_qty * fill_px,
                "is_bps": is_bps,
                "pnl_bps": markout_bps - is_bps,
                "stop_triggered": stop_triggered,
                "ts_ns": _parse_ts_ns(row.get("ts_utc"), idx),
            }
        )

    fills_by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in normalized_fills:
        fills_by_symbol[item["symbol"]].append(item)

    sim_by_symbol: dict[str, dict[str, Any]] = {}
    engines_used: set[str] = set()
    for sym in sorted(fills_by_symbol):
        tape_df = tape_bars_by_symbol.get(sym) if tape_bars_by_symbol else None
        sim_rep, eng_name = _replay_symbol_in_nautilus(
            sym,
            fills_by_symbol[sym],
            cost_bps_per_side=sim_cost_bps_1x,
            catalog_dir=resolved_catalog,
            tape_bars=tape_df,
            enable_default_sim_modules=enable_default_sim_modules,
        )
        sim_by_symbol[sym] = sim_rep
        engines_used.add(eng_name)

    if "nautilus_backtest_node" in engines_used:
        replay_engine = "nautilus_backtest_node"
    elif "nautilus_backtest_engine" in engines_used:
        replay_engine = "nautilus_backtest_engine"
    else:
        replay_engine = "no_fills_observed"

    grouped: dict[tuple[str, SessionBucket, OrderTypeBucket, LegSide], list[dict[str, Any]]] = (
        defaultdict(list)
    )
    for item in normalized_fills:
        key: tuple[str, SessionBucket, OrderTypeBucket, LegSide] = (
            item["symbol"],
            item["session_bucket"],
            item["order_type"],
            item["leg"],
        )
        grouped[key].append(item)

    strata: list[TcaParityStratumV1] = []
    for (sym, sess, otype, leg), rows in sorted(grouped.items()):
        sim_info = sim_by_symbol.get(sym) or {}
        uniq_orders = {r["order_id"] for r in rows}
        tot_ord_qty = sum(r["order_qty"] for r in rows)
        tot_fill_qty = sum(r["filled_qty"] for r in rows)
        paper_fill_rate = min(1.0, tot_fill_qty / max(1e-9, tot_ord_qty))
        sim_fill_rate = float(sim_info.get("sim_fill_rate", 1.0))

        paper_mean_is = sum(r["is_bps"] for r in rows) / len(rows)
        sim_expected_is = sim_base_1x * _SESSION_SLIPPAGE_MULT[sess]
        slip_drift = paper_mean_is - sim_expected_is

        paper_stop_rate = sum(1 for r in rows if r["stop_triggered"]) / len(rows)
        sim_stop_rate = float(sim_info.get("sim_stop_trigger_rate", 0.0))

        paper_pnl_bps = sum(r["pnl_bps"] for r in rows) / len(rows)
        sim_pnl_bps = float(sim_info.get("sim_pnl_bps", 0.0))

        notional = sum(r["notional_usd"] for r in rows)
        within_2x = abs(paper_mean_is) <= sim_base_2x and abs(slip_drift) <= sim_base_2x

        strata.append(
            TcaParityStratumV1(
                symbol=sym,
                session_bucket=sess,
                order_type=otype,
                leg=leg,
                paper_orders_count=len(uniq_orders),
                paper_fills_count=len(rows),
                sim_fills_count=int(sim_info.get("sim_fills_total", 0)),
                paper_fill_rate=round(paper_fill_rate, 6),
                sim_fill_rate=round(sim_fill_rate, 6),
                fill_rate_drift=round(paper_fill_rate - sim_fill_rate, 6),
                paper_mean_slippage_bps=round(paper_mean_is, 4),
                sim_mean_slippage_bps=round(sim_expected_is, 4),
                slippage_bps_drift=round(slip_drift, 4),
                paper_stop_trigger_rate=round(paper_stop_rate, 6),
                sim_stop_trigger_rate=round(sim_stop_rate, 6),
                stop_trigger_drift=round(paper_stop_rate - sim_stop_rate, 6),
                paper_pnl_bps=round(paper_pnl_bps, 4),
                sim_pnl_bps=round(sim_pnl_bps, 4),
                pnl_attribution_drift=round(paper_pnl_bps - sim_pnl_bps, 4),
                notional_usd=round(notional, 2),
                parity_within_2x_envelope=within_2x,
            )
        )

    total_notional = sum(r["notional_usd"] for r in normalized_fills)
    realized_nw_is: float | None = None
    if normalized_fills:
        if total_notional > 0.0:
            realized_nw_is = round(
                sum(r["is_bps"] * r["notional_usd"] for r in normalized_fills) / total_notional,
                4,
            )
        else:
            realized_nw_is = round(
                sum(r["is_bps"] for r in normalized_fills) / len(normalized_fills),
                4,
            )

    if strata:
        weights = [max(1.0, float(s.paper_fills_count)) for s in strata]
        w_sum = sum(weights)
        agg_fill_drift = round(
            sum(s.fill_rate_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum, 6
        )
        agg_slip_drift = round(
            sum(s.slippage_bps_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum, 4
        )
        agg_stop_drift = round(
            sum(s.stop_trigger_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum, 6
        )
        agg_pnl_drift = round(
            sum(s.pnl_attribution_drift * w for s, w in zip(strata, weights, strict=True)) / w_sum,
            4,
        )
        overall_within_2x = (
            abs(realized_nw_is if realized_nw_is is not None else 0.0) <= sim_base_2x
            and abs(agg_slip_drift) <= sim_base_2x
        )
    else:
        agg_fill_drift = 0.0
        agg_slip_drift = 0.0
        agg_stop_drift = 0.0
        agg_pnl_drift = 0.0
        overall_within_2x = True

    by_session: dict[str, dict[str, Any]] = {}
    be_fee_by_session: dict[SessionBucket, float] = {}
    for sess in _SESSION_BUCKETS:
        s_rows = [s for s in strata if s.session_bucket == sess]
        if s_rows:
            s_fills = sum(s.paper_fills_count for s in s_rows)
            s_is = sum(s.paper_mean_slippage_bps * s.paper_fills_count for s in s_rows) / max(
                1, s_fills
            )
            s_drift = sum(s.slippage_bps_drift * s.paper_fills_count for s in s_rows) / max(
                1, s_fills
            )
            by_session[sess] = {
                "strata_count": len(s_rows),
                "paper_fills_count": s_fills,
                "paper_mean_slippage_bps": round(s_is, 4),
                "slippage_bps_drift": round(s_drift, 4),
                "parity_within_2x_envelope": all(s.parity_within_2x_envelope for s in s_rows),
            }
            be_fee_by_session[sess] = round(
                2.0 * max(sim_base_1x * _SESSION_SLIPPAGE_MULT[sess], abs(s_is)) + 1.0,
                2,
            )
        else:
            be_fee_by_session[sess] = round(
                2.0 * (sim_base_1x * _SESSION_SLIPPAGE_MULT[sess]) + 1.0,
                2,
            )

    by_leg: dict[str, dict[str, Any]] = {}
    for leg in ("LONG", "SHORT"):
        l_rows = [s for s in strata if s.leg == leg]
        if l_rows:
            l_fills = sum(s.paper_fills_count for s in l_rows)
            l_is = sum(s.paper_mean_slippage_bps * s.paper_fills_count for s in l_rows) / max(
                1, l_fills
            )
            l_drift = sum(s.slippage_bps_drift * s.paper_fills_count for s in l_rows) / max(
                1, l_fills
            )
            by_leg[leg] = {
                "strata_count": len(l_rows),
                "paper_fills_count": l_fills,
                "paper_mean_slippage_bps": round(l_is, 4),
                "slippage_bps_drift": round(l_drift, 4),
                "parity_within_2x_envelope": all(s.parity_within_2x_envelope for s in l_rows),
            }

    rec_1x = round(
        max(sim_base_1x, abs(realized_nw_is)) if realized_nw_is is not None else sim_base_1x,
        2,
    )
    rec_2x = round(2.0 * rec_1x, 2)
    rec_prob_slip = round(min(0.95, max(0.15, base_prob_slip + max(0.0, agg_slip_drift) * 0.02)), 4)
    avg_paper_fill_rate = (
        sum(s.paper_fill_rate * s.paper_fills_count for s in strata)
        / max(1, sum(s.paper_fills_count for s in strata))
        if strata
        else base_prob_limit
    )
    rec_prob_limit = round(min(0.98, max(0.35, avg_paper_fill_rate)), 4)
    rec_collar_bps = round(max(5.0, min(25.0, rec_1x * 1.25)), 2)

    recommendations = FillModelCalibrationRecommendationV1(
        recommended_cost_bps_1x=rec_1x,
        recommended_cost_bps_2x=rec_2x,
        recommended_prob_slippage=rec_prob_slip,
        recommended_prob_fill_on_limit=rec_prob_limit,
        recommended_be_plus_fee_bps_by_session=be_fee_by_session,
        recommended_rth_entry_collar_bps=rec_collar_bps,
        envelope_2x_limit_bps=sim_base_2x,
    )

    out_path = manifests_dir / TCA_PARITY_MANIFEST_FILENAME
    manifest = TcaParityReconciliationManifestV1(
        compounding_run_id=run_id,
        generated_at_utc=datetime.now(UTC).isoformat(),
        paper_only=True,
        live_execution_enabled=False,
        observational_postwall_only=True,
        replay_engine=replay_engine,
        lanes_queried=lanes_queried,
        duckdb_errors=duckdb_errors,
        total_paper_fills=len(normalized_fills),
        total_sim_fills=sum(int(v.get("sim_fills_total", 0)) for v in sim_by_symbol.values()),
        symbols_replayed=sorted(sim_by_symbol),
        fill_rate_drift=agg_fill_drift,
        slippage_bps_drift=agg_slip_drift,
        stop_trigger_drift=agg_stop_drift,
        pnl_attribution_drift=agg_pnl_drift,
        realized_notional_weighted_is_bps=realized_nw_is,
        sim_baseline_cost_bps_1x=sim_base_1x,
        sim_baseline_cost_bps_2x=sim_base_2x,
        parity_within_2x_envelope=overall_within_2x,
        strata=strata,
        by_session_bucket=by_session,
        by_leg=by_leg,
        recommendations=recommendations,
        manifest_path=str(out_path) if write_manifest else None,
    )
    payload = manifest.model_dump(mode="json")
    if write_manifest:
        _write_json_atomic(out_path, payload)
    return payload
