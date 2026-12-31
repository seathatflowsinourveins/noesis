"""PR 2 tests: Gate-1 fail-closed L1 enforcement, H110 gate-key alignment, and Manifest v2."""

from __future__ import annotations

import copy
import json
import math
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from zoneinfo import ZoneInfo

import jsonschema
import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError
from scripts.run_h110_prewall_study import _evaluate_leg_six_gates as h110_eval_leg_six_gates

from tier0_sota import conviction as conv
from tier0_sota import discovery as disc
from tier0_sota import engine as eng
from tier0_sota import provenance as prov
from tier0_sota import research as res

_ET_TZ = ZoneInfo("America/New_York")
_FIT_START_NS = int(datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
_FIT_END_NS = (
    int(datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC).timestamp()) * 1_000_000_000 + 999_999_999
)
_HOLDOUT_START_NS = int(datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC).timestamp()) * 1_000_000_000
_WALL_NS = int(disc.DISCOVERY_WALL_UTC_NS)
# Fixed prespecified markout horizon that every synthetic entry can observe on the 42 s tape.
_FIXED_HORIZON_NS = 1_000_000_000


def _et_ns(day: str, hhmmss: str) -> int:
    dt = datetime.fromisoformat(f"{day}T{hhmmss}").replace(tzinfo=_ET_TZ)
    return int(dt.astimezone(UTC).timestamp() * 1_000_000_000)


def _build_prewall_l1_frames(
    *,
    day: str = "2026-08-19",
    side: str = "BUY",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build deterministic pre-wall L1 quote/trade frames yielding >= 16 Rust hftbacktest fills."""
    base_ns = _et_ns(day, "09:30:00")
    q_rows: list[dict[str, Any]] = []
    t_rows: list[dict[str, Any]] = []
    for i in range(420):
        tns = base_ns + i * 100_000_000
        if side == "BUY":
            bp = 116.00 + (i // 40) * 0.01
            ap = bp + 0.02
        else:
            bp = 120.00 - (i // 40) * 0.01
            ap = bp + 0.02
        q_rows.append({"t_ns": tns, "bp": bp, "bs": 500.0, "ap": ap, "as": 500.0})
    for i in range(210):
        tns = base_ns + (i * 2 + 1) * 100_000_000
        if side == "BUY":
            bp = 116.00 + ((i * 2) // 40) * 0.01
            tpx = bp
        else:
            bp = 120.00 - ((i * 2) // 40) * 0.01
            tpx = bp + 0.02
        t_rows.append({"t_ns": tns, "p": tpx, "s": 1000.0})
    return pl.DataFrame(q_rows), pl.DataFrame(t_rows)


def _build_prewall_bars_df(symbol: str = "NVDA", n_bars: int = 40) -> pl.DataFrame:
    t0 = _et_ns("2026-08-19", "09:35:00")
    rows: list[dict[str, Any]] = []
    px = 100.0
    for i in range(n_bars):
        t_ns = t0 + i * disc.BAR_DURATION_NS
        step = 0.20 if i < n_bars // 2 else 0.10
        o_px = px
        c_px = px + step
        rows.append(
            {
                "symbol": symbol,
                "t_ns": t_ns,
                "o": o_px,
                "h": max(o_px, c_px) + 0.08,
                "l": min(o_px, c_px) - 0.08,
                "c": c_px,
                "v": 50_000.0,
            }
        )
        px = c_px
    return pl.DataFrame(rows)


def _eligible_l1_receipt(
    side: str,
    *,
    fills: int = 16,
    markout_bps: float = 2.0,
    horizon_ns: int = _FIXED_HORIZON_NS,
    exchange_model: str = "NoPartialFillExchange",
    events_per_order: int = 80,
) -> dict[str, Any]:
    """Synthetic aggregate receipt carrying complete fixed-horizon three-call replay evidence."""
    orders: list[dict[str, Any]] = []
    for i in range(fills):
        sub_ts = _FIT_END_NS - 10_000_000_000_000 + i * 60_000_000_000
        orders.append(
            {
                "symbol": "NVDA",
                "side": side,
                "entry_ts_ns": sub_ts,
                "entry_outside_tape": False,
                "passive_order_submitted": True,
                "passive_filled": True,
                "exec_qty": 1.0,
                "markout_horizon_ns": horizon_ns,
                "horizon_start_ts_ns": sub_ts,
                "clock_after_order_submit_ns": sub_ts + 200_000,
                "requested_horizon_end_ns": sub_ts + horizon_ns,
                "replay_clock_end_ns": sub_ts + horizon_ns,
                "initial_elapse_rc": 0,
                "order_submit_rc": 0,
                "final_elapse_rc": 0,
                "horizon_best_bid": 116.0,
                "horizon_best_ask": 116.02,
                "exchange_model": exchange_model,
                "event_order": "trade-first",
                "failing_stage": None,
                "end_of_data": False,
                "engine_error": False,
                "horizon_reached": True,
                "gate1_eligible": True,
                "gate1_ineligible_reason": None,
            }
        )
    return {
        "side": side,
        "queue_model": "RiskAdverseQueueModel",
        "exchange_model": exchange_model,
        "latency_model": "IntpOrderLatency(100000ns/100000ns)",
        "passive_order_submitted": True,
        "passive_orders_submitted": fills,
        "orders_evaluated": fills,
        "passive_fills": fills,
        "passive_filled": fills,
        "fill_rate": 1.0,
        "markout_observable": True,
        "observable_markout_fills": fills,
        "markout_bps": markout_bps,
        "mean_markout_bps": markout_bps,
        "median_markout_bps": markout_bps,
        "events_replayed": events_per_order * fills,
        "markout_horizon_ns": horizon_ns,
        "order_receipts": orders,
    }


def _combined_receipt(buy: dict[str, Any], sell: dict[str, Any]) -> dict[str, Any]:
    """COMBINED receipt whose counts derive from its BUY and SELL constituent receipts."""
    fills = int(buy["passive_fills"]) + int(sell["passive_fills"])
    return {
        "side": "COMBINED",
        "passive_order_submitted": True,
        "passive_orders_submitted": int(buy["passive_orders_submitted"])
        + int(sell["passive_orders_submitted"]),
        "passive_fills": fills,
        "passive_filled": fills,
        "fill_rate": 1.0,
        "markout_observable": True,
        "markout_bps": 2.0,
        "mean_markout_bps": 2.0,
        "events_replayed": int(buy["events_replayed"]) + int(sell["events_replayed"]),
        "constituents": {"LONG": buy, "SHORT": sell},
        "constituent_gate_1_passed": {"LONG": True, "SHORT": True},
        "gate_1_passed": True,
    }


def _strong_returns(seed: int, n: int = 64) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return 0.012 + 0.0025 * rng.standard_normal(n)


def _build_leg_v2(
    *,
    direction: str,
    returns_1x: np.ndarray,
    returns_2x: np.ndarray,
    trial_returns: list[np.ndarray],
    l1_rep: dict[str, Any] | None,
    harmful_shift_detected: bool = False,
    n_trials_total: int = 12,
    cost_1x_per_side: str = "4.00",
    cost_2x_per_side: str = "8.00",
    combined_gate1: bool | None = None,
) -> dict[str, Any]:
    f1 = res.falsify_trade_returns(
        returns_1x, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    f2 = res.falsify_trade_returns(
        returns_2x, n_trials_total=n_trials_total, trial_returns=trial_returns
    )
    expected_side_arg: Literal["BUY", "SELL", "COMBINED"] = (
        "BUY" if direction == "LONG" else ("SELL" if direction == "SHORT" else "COMBINED")
    )
    if direction == "COMBINED":
        # R5 P1-6: COMBINED stores no own receipt; its Gate 1 derives from LONG and SHORT.
        g1_ok = bool(combined_gate1)
        l1_rep = None
    else:
        g1_floor, _ = res._evaluate_l1_gate1(
            l1_rep,
            min_l1_fills=res.MIN_CPCV_SAMPLES,
            expected_side=expected_side_arg,
            require_side=True,
        )
        g1_elig = isinstance(l1_rep, dict) and res.verify_gate1_fixed_horizon_eligibility(l1_rep)[0]
        g1_ok = bool(g1_floor and g1_elig)
    c1, c2 = f1["gate_checks"], f2["gate_checks"]
    g2 = bool(c1["2_return_positive"] and c2["2_return_positive"])
    g3 = bool(c1["3_cpcv_oos_positive"] and c2["3_cpcv_oos_positive"])
    g4 = bool(c1["4_dsr_pbo_credible"] and c2["4_dsr_pbo_credible"])
    g5 = bool(c1["5_hansen_spa_significant"] and c2["5_hansen_spa_significant"])
    g6 = bool(c1["6_hac_t_stat_significant"] and c2["6_hac_t_stat_significant"])
    all_passed = bool(g1_ok and g2 and g3 and g4 and g5 and g6)

    def _fals_block(arr: np.ndarray, fdoc: dict[str, Any], cost_side: str) -> dict[str, Any]:
        from scipy.stats import kurtosis, skew

        n_obs = int(arr.size)
        sd = float(np.std(arr, ddof=1)) if n_obs > 1 else 0.0
        sr = float(np.mean(arr) / sd) if sd > 1e-12 else 0.0
        nw = max(1, int(4 * (max(1, n_obs) / 100.0) ** (2.0 / 9.0)))
        emp_var = res._compute_empirical_trial_sr_variance(trial_returns) or 0.25
        rt_cost = f"{(Decimal(cost_side) * Decimal('2')):.2f}"
        raw_min_trl = fdoc["min_trl"]
        min_trl_ratio = (
            None
            if raw_min_trl is None or n_obs <= 0
            else round(float(raw_min_trl) / float(n_obs), 8)
        )
        return {
            "sharpe": round(sr, 6),
            "sharpe_unit": "PER_TRADE",
            "n_obs": n_obs,
            "skew": round(float(skew(arr)), 6) if n_obs > 2 else None,
            "kurtosis": round(float(kurtosis(arr)), 6) if n_obs > 3 else None,
            "dsr": float(fdoc["dsr"]),
            "dsr_trial_variance": round(float(emp_var), 6),
            "dsr_trial_variance_source": "empirical_cross_sectional",
            "sr_trials_std": round(math.sqrt(float(emp_var)), 6),
            "min_trl_obs_ratio": min_trl_ratio,
            "min_trl_unit": "FRACTION_OF_N_OBS",
            "pbo": fdoc["pbo"],
            "pbo_method": "cpcv_split_mean_return_rank_ml4t",
            "spa_p_consistent": float(fdoc["spa_p"]),
            "spa_p_upper": float(fdoc["spa_p_upper"]),
            "spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
            "spa_bootstrap": "stationary",
            "spa_block_size": 2,
            "spa_reps": 300,
            "spa_seed": 42,
            "hac_t_minus_hlz_hurdle": float(fdoc["hac_t_raw"]) - float(fdoc["hlz_t_hurdle_raw"]),
            "hac_lags": nw,
            "cost_bps_per_side": cost_side,
            "cost_bps_round_trip": rt_cost,
            "cost_table_source": "alpaca_sip_prewall_cost_table_v2",
            "borrow_cost_bps": None,
            "locate_model": "UNMODELED",
            "fill_assumption": "nautilus_v2_collared_limit_oto_plus_hftbacktest_l1_queue",
            "halt_handling": "luld_freeze_cancel_open_entries",
            "gap_through_stop_handling": "adverse_open_fill_with_2pct_decimal_cap",
        }

    l1_block: dict[str, Any] | None = None
    if l1_rep is not None:
        l1_block = {
            "side": str(l1_rep.get("side", expected_side_arg)).upper(),
            "engine": "hftbacktest",
            "engine_version": "2.4.4",
            "queue_model": str(l1_rep.get("queue_model", "RiskAdverseQueueModel")),
            "exchange_model": str(l1_rep.get("exchange_model", "PartialFillExchange")),
            "latency_model": str(
                l1_rep.get("latency_model", "IntpOrderLatency(100000ns/100000ns)")
            ),
            "passive_order_submitted": bool(l1_rep.get("passive_order_submitted", False)),
            "markout_bps": (
                float(l1_rep["markout_bps"])
                if isinstance(l1_rep.get("markout_bps"), (int, float))
                and math.isfinite(float(l1_rep["markout_bps"]))
                else None
            ),
            "mean_markout_bps": (
                float(l1_rep["mean_markout_bps"])
                if isinstance(l1_rep.get("mean_markout_bps"), (int, float))
                and math.isfinite(float(l1_rep["mean_markout_bps"]))
                else None
            ),
            "median_markout_bps": (
                float(l1_rep["median_markout_bps"])
                if isinstance(l1_rep.get("median_markout_bps"), (int, float))
                and math.isfinite(float(l1_rep["median_markout_bps"]))
                else None
            ),
            "coverage_ratio": 1.0,
            "events_replayed": int(l1_rep.get("events_replayed", 0)),
            "replay_audit": prov.build_l1_replay_audit_v2(l1_rep),
        }

    return {
        "definition_id": f"h110_mtf_parity_{direction.lower()}_v2",
        "source_sha256": prov.compute_canonical_sha256({"src": direction, "v": 2}),
        "params_sha256": prov.compute_canonical_sha256({"params": direction, "v": 2}),
        "truth_definition_id": "nautilus_v2_backtest_engine_parity",
        "timeframes": ["1m", "5m", "15m", "1h", "1D"],
        "bar_source": "alpaca_sip_prewall_1m",
        "all_triggers_scored": True,
        "by_trigger_timeframe": {"1m": int(returns_1x.size), "5m": int(returns_1x.size // 2)},
        "causality_counts": {
            "bar_close": {
                "checked": int(returns_1x.size),
                "unchecked": 0,
                "violations": 0,
            },
            "finra_t1_lag": {
                "checked": int(returns_1x.size),
                "unchecked": 0,
                "violations": 0,
            },
            "sec_acceptance": {"checked": 12, "unchecked": 0, "violations": 0},
        },
        "gate1_wrapper": {
            "passed": g1_ok,
            "min_l1_fills": res.MIN_CPCV_SAMPLES,
            "markout_floor_bps": -20.0,
            "fail_closed_reason": None if g1_ok else "invalid_or_absent_l1",
        },
        "l1": l1_block,
        "cpcv": {
            "n_groups": 8,
            "n_test_groups": 3,
            "n_oos_paths": 21,
            "purge_observations": 2,
            "embargo_observations": 2,
            "purge_min_ns": 120_000_000_000,
            "embargo_min_ns": 120_000_000_000,
            "label_horizon_ns": 900_000_000_000,
            "refit_per_fold": False,
            "params_fitted": [],
            "min_test_fold_obs_fraction": 0.375,
            "cpcv_min_samples": 48,
            "cpcv_min_samples_scope": "total_input_trades",
            "observed_splits": int(f1["cpcv_splits"]),
            "observed_oos_paths": int(f1["cpcv_oos_paths"]),
        },
        "falsification_1x": _fals_block(returns_1x, f1, cost_1x_per_side),
        "falsification_2x": _fals_block(returns_2x, f2, cost_2x_per_side),
        "gates": {
            "gate1": g1_ok,
            "gate2": g2,
            "gate3": g3,
            "gate4": g4,
            "gate5": g5,
            "gate6": g6,
            "all_passed": all_passed,
        },
        "risk_invariants": {
            "stop_distance_unit": "USD_PER_SHARE",
            "stop_frac": "0.0200",
            "max_session_drawdown_pct": "-0.0150",
            "protective_exit_rate_reserve_pct": "0.1000",
        },
        "early_entry_control": None,
        "stress_regimes": {
            "status": "UNAVAILABLE_NO_FIT_VINTAGE",
            "vixcls_vintage": None,
            "baml_hy_oas_vintage": None,
            "regimes": {},
        },
        "eb_calibration": {
            "k_prior": 15,
            "min_events": 8,
            "thin_history_max_scale": "0.50",
            "applied": True,
        },
        "shadow": {
            "engine": "mapie",
            "version": "1.6.0",
            "mode": "SHADOW_ONLY",
            "harmful_shift_detected": harmful_shift_detected,
            "coverage_target": 0.90,
            "empirical_coverage": 0.91 if not harmful_shift_detected else 0.72,
        },
        "joint_spa_member_1x": True,
        "joint_spa_member_2x": True,
        "promotion_eligible": bool(all_passed and not harmful_shift_detected),
    }


def _build_full_manifest_v2_payload(
    *,
    window: str = "FIT",
    synthetic: bool = False,
    parent_manifest_sha256: str | None = None,
    l1_buy: dict[str, Any] | None = None,
    l1_sell: dict[str, Any] | None = None,
    harmful_shift: bool = False,
    n_trials: int = 12,
) -> dict[str, Any]:
    long_1x = _strong_returns(101, 64)
    short_1x = _strong_returns(202, 64)
    comb_1x = np.concatenate([long_1x, short_1x])
    long_2x = long_1x - 0.0004
    short_2x = short_1x - 0.0004
    comb_2x = comb_1x - 0.0004
    rng = np.random.default_rng(303)
    trials = [0.005 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_1x.copy()
    trials_comb = [np.concatenate([t, t]) for t in trials]

    if l1_buy is None:
        qb, tb = _build_prewall_l1_frames(side="BUY")
        l1_buy = res.evaluate_hftbacktest_multi_order_markout(
            quotes_df=qb, trades_df=tb, symbol="NVDA", side="BUY", horizon_ns=_FIXED_HORIZON_NS
        )
    if l1_sell is None:
        qs, ts = _build_prewall_l1_frames(side="SELL")
        l1_sell = res.evaluate_hftbacktest_multi_order_markout(
            quotes_df=qs, trades_df=ts, symbol="NVDA", side="SELL", horizon_ns=_FIXED_HORIZON_NS
        )

    leg_long = _build_leg_v2(
        direction="LONG",
        returns_1x=long_1x,
        returns_2x=long_2x,
        trial_returns=trials,
        l1_rep=l1_buy,
        harmful_shift_detected=harmful_shift,
        n_trials_total=n_trials,
    )
    leg_short = _build_leg_v2(
        direction="SHORT",
        returns_1x=short_1x,
        returns_2x=short_2x,
        trial_returns=trials,
        l1_rep=l1_sell,
        harmful_shift_detected=False,
        n_trials_total=n_trials,
    )
    leg_comb = _build_leg_v2(
        direction="COMBINED",
        returns_1x=comb_1x,
        returns_2x=comb_2x,
        trial_returns=trials_comb,
        l1_rep=None,
        harmful_shift_detected=False,
        combined_gate1=bool(leg_long["gates"]["gate1"] and leg_short["gates"]["gate1"]),
        n_trials_total=n_trials,
    )
    can_promote = bool(
        not synthetic
        and not harmful_shift
        and leg_long["promotion_eligible"]
        and leg_short["promotion_eligible"]
        and leg_comb["promotion_eligible"]
    )
    max_ts = _FIT_END_NS if window == "FIT" else _WALL_NS
    return {
        "schema_version": prov.UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA,
        "study_id": "prewall_pr2_manifest_v2_verification",
        "git_commit": "a" * 40,
        "risk_kernel_sha256": prov.EXPECTED_RISK_SHA256,
        "prereg_sha256": "b" * 64,
        "dataset_digest": "c" * 64,
        "catalog_snapshot_sha256": "d" * 64,
        "cost_table_sha256": prov.CANONICAL_COST_TABLE_4BPS_SHA256,
        "split_config": {
            "prewall_cutoff": "2026-10-15",
            "cpcv_n_folds": 8,
            "cpcv_n_test_folds": 3,
            "cpcv_oos_paths": 21,
            "cpcv_min_samples": 48,
            "tuning_window": "2024-01-01..2026-10-01",
            "holdout_window": "2026-10-02..2026-10-15",
            "purge_gap_trading_days": 2,
        },
        "n_trials_cumulative": n_trials,
        "window": window,
        "synthetic": synthetic,
        "promotion_eligible": can_promote,
        "run_seq": 1 if window == "FIT" else 2,
        "generated_at_ns": _WALL_NS,
        "producer_id": "test:gate1_and_manifest_v2",
        "universe_sha256": "e" * 64,
        "universe_selected_at_ns": _FIT_END_NS,
        "parent_manifest_sha256": parent_manifest_sha256,
        "fit_start_ns": _FIT_START_NS,
        "fit_end_ns": _FIT_END_NS,
        "holdout_start_ns": _HOLDOUT_START_NS,
        "holdout_end_ns": _WALL_NS,
        "wall_ns": _WALL_NS,
        "max_input_ts_ns": max_ts,
        "max_label_end_ns": max_ts,
        "mtf_asof_lag_ns": 60_000_000_000,
        "holdout_rows_accessed": 0 if window == "FIT" else 128,
        "post_wall_rows_accessed": 0,
        "live_execution_enabled": False,
        "offline_attestation": {
            "mlflow_endpoint_contacted": False,
            "xerj_endpoint_contacted": False,
            "network_isolated": True,
        },
        "thresholds": {
            "gate1_min_l1_fills": 16,
            "gate1_markout_floor_bps": -20.0,
            "cpcv_min_samples": 48,
            "cpcv_min_oos_paths": 16,
            "dsr_min": 0.95,
            "pbo_max": 0.50,
            "spa_alpha": 0.05,
            "hlz_t_hurdle": float(res.hlz_t_hurdle(n_trials)),
            "max_stop_loss_pct": "0.0200",
            "max_session_drawdown_pct": "-0.0150",
        },
        "joint_spa": {
            "1x": {
                "spa_panel_unit": "ET_TRADE_DATE",
                "spa_n_dates": 64,
                "spa_p_upper": 0.0100,
                "spa_p_consistent_to_upper_ratio": 0.67,
                "spa_p_lower_to_consistent_ratio": 0.5,
                "spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
                "spa_bootstrap": "stationary",
                "spa_block_size": 2,
                "spa_reps": 300,
                "spa_seed": 42,
                "spa_studentize": True,
                "spa_nested": False,
            },
            "2x": {
                "spa_panel_unit": "ET_TRADE_DATE",
                "spa_n_dates": 64,
                "spa_p_upper": 0.0133,
                "spa_p_consistent_to_upper_ratio": 0.75,
                "spa_p_lower_to_consistent_ratio": 0.67,
                "spa_variance_estimator": "arch_kernel_lrv_stationary_bootstrap",
                "spa_bootstrap": "stationary",
                "spa_block_size": 2,
                "spa_reps": 300,
                "spa_seed": 42,
                "spa_studentize": True,
                "spa_nested": False,
            },
        },
        "legs": {
            "primary": {
                "LONG": leg_long,
                "SHORT": leg_short,
                "COMBINED": leg_comb,
            }
        },
    }


@pytest.mark.parametrize(
    "bad_l1",
    [
        None,
        {},
        {"passive_fills": 20},
        {"markout_bps": 5.0},
        {"passive_order_submitted": True},
        {"passive_order_submitted": True, "passive_fills": 0, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_filled": 0, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_fills": -5, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_fills": True, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_filled": True, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_fills": 1.5, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_fills": 20.0, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_fills": "20", "markout_bps": 5.0},
        {"passive_order_submitted": False, "passive_fills": 20, "markout_bps": 5.0},
        {"passive_order_submitted": True, "passive_fills": 20, "markout_bps": float("nan")},
        {"passive_order_submitted": True, "passive_fills": 20, "markout_bps": float("inf")},
        {"passive_order_submitted": True, "passive_fills": 20, "markout_bps": float("-inf")},
        {"passive_order_submitted": True, "passive_fills": 20, "mean_markout_bps": float("nan")},
        {"passive_order_submitted": True, "passive_fills": 20, "markout_bps": None},
        {"passive_order_submitted": True, "passive_fills": 20, "markout_bps": True},
        {
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "error": "partial_l1_evidence",
        },
    ],
)
def test_gate1_fail_closed_across_all_callers_and_both_legs(bad_l1: Any) -> None:
    """Invalid/absent L1 MUST fail Gate 1 closed and block promotion on LONG, SHORT & COMBINED."""
    # Direct helper check (even at min_l1_fills=1, booleans/floats/zero/NaN MUST fail!)
    ok_16, _ = res._evaluate_l1_gate1(bad_l1, min_l1_fills=16)
    ok_1, _ = res._evaluate_l1_gate1(bad_l1, min_l1_fills=1)
    assert ok_16 is False
    assert ok_1 is False

    long_r = _strong_returns(11, 64)
    short_r = _strong_returns(22, 64)
    bt = SimpleNamespace(trade_returns=long_r.tolist(), total_return_pct=8.5)

    # 1) evaluate_six_gate_falsification (COMBINED / single leg)
    rep_single = res.evaluate_six_gate_falsification(
        bars_df=pl.DataFrame(),
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.10,
        min_l1_fills=1,
        precomputed_bt_1x=bt,
        precomputed_bt_2x=bt,
        precomputed_l1_markout=bad_l1,
    )
    assert rep_single["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_single["promoted"] is False
    assert rep_single["verdict"] == "DISCARD"

    # 2) evaluate_early_second_six_gate_falsification (LONG, SHORT, COMBINED)
    rep_es = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r,
        n_trials_total=10,
        pbo=0.10,
        min_l1_fills=1,
        precomputed_l1_markout=bad_l1,
    )
    assert rep_es["gate1_l1_markout_passed"] is False
    assert rep_es["promoted"] is False
    assert rep_es["verdict"] == "DISCARD"
    for leg in ("LONG", "SHORT", "COMBINED"):
        assert rep_es["legs"][leg]["gates"]["1_hftbacktest_l1_markout"] is False
        assert rep_es["legs"][leg]["promoted"] is False
        assert rep_es["legs"][leg]["verdict"] != "PROMOTE"

    # 3) evaluate_levered_conviction_falsification
    prewall_ns = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000
    sig = conv.ConvictionSignalInput.model_validate(
        {
            "symbol": "NVDA",
            "exchange": "NASDAQ",
            "as_of_ns": prewall_ns,
            "sec_accepted_ns": prewall_ns - 600_000_000_000,
            "prewall_cutoff_date": "2026-10-15",
            "enforce_prewall": True,
            "research_conviction_score": Decimal("88.00"),
            "thesis_horizon": "LONG_TERM_COMPOUNDER",
            "side": "LONG",
            "realized_vol_annual": Decimal("0.35"),
            "target_vol_annual": Decimal("0.30"),
            "macro_regime": 1,
            "crash_detected": False,
            "etb_available": True,
            "session": "RTH",
            "natr_pct": Decimal("0.015"),
            "entry_price": Decimal("125.00"),
            "equity_usd": Decimal("100000"),
            "hold_days_estimate": 5,
        }
    )
    resolution = conv.resolve_two_stage_auto_leverage(sig)
    rep_lev = res.evaluate_levered_conviction_falsification(
        unlevered_trade_returns=long_r.tolist(),
        resolution=resolution,
        n_trials_total=10,
        pbo=0.10,
        min_l1_fills=1,
        precomputed_l1_markout=bad_l1,
    )
    assert rep_lev["gate1_l1_markout_passed"] is False
    assert rep_lev["promoted_1x_and_2x"] is False


def test_real_hftbacktest_l1_passes_gate1_both_legs_and_cpcv_48_floor() -> None:
    """Real Rust hftbacktest 2.4.4 L1 receipts pass Gate 1 cleanly on BUY/LONG and SELL/SHORT."""
    qb, tb = _build_prewall_l1_frames(side="BUY")
    qs, ts = _build_prewall_l1_frames(side="SELL")

    l1_buy = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=qb, trades_df=tb, symbol="NVDA", side="BUY", horizon_ns=_FIXED_HORIZON_NS
    )
    l1_sell = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=qs, trades_df=ts, symbol="NVDA", side="SELL", horizon_ns=_FIXED_HORIZON_NS
    )
    g1_buy, fills_buy = res._evaluate_l1_gate1(l1_buy, min_l1_fills=16)
    g1_sell, fills_sell = res._evaluate_l1_gate1(l1_sell, min_l1_fills=16)
    assert g1_buy is True and fills_buy >= 16
    assert g1_sell is True and fills_sell >= 16

    # Single-order Rust hftbacktest receipt now emits integer passive_fills and passes at min=1.
    single_l1 = res.evaluate_hftbacktest_queue_markout(qb, tb, symbol="NVDA", side="BUY")
    assert isinstance(single_l1["passive_fills"], int)
    assert not isinstance(single_l1["passive_fills"], bool)
    g1_s1, f_s1 = res._evaluate_l1_gate1(single_l1, min_l1_fills=1)
    assert g1_s1 is (single_l1["passive_fills"] == 1)
    assert f_s1 == single_l1["passive_fills"]

    # 8/3 CPCV (21 OOS paths, cpcv_min_samples=48) + both-leg 6-gate promotion with real L1.
    assert res.cpcv_min_samples() == 48
    long_r = _strong_returns(77, 64)
    short_r = _strong_returns(88, 64)
    rng = np.random.default_rng(99)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_r.copy()

    rep_pass = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r,
        n_trials_total=8,
        trial_returns=trials,
        precomputed_l1_markout_by_leg={"LONG": l1_buy, "SHORT": l1_sell},
        min_l1_fills=16,
    )
    assert rep_pass["gate1_l1_markout_passed"] is True
    assert rep_pass["promoted"] is True
    for leg in ("LONG", "SHORT", "COMBINED"):
        assert rep_pass["legs"][leg]["promoted"] is True
        assert rep_pass["legs"][leg]["verdict"] == "PROMOTE"
        assert rep_pass["legs"][leg]["falsification_1x"]["cpcv_oos_paths"] == 21
        assert rep_pass["legs"][leg]["falsification_1x"]["cpcv_min_samples"] == 48


def test_h110_gate_key_alignment_parses_canonical_research_gate_checks() -> None:
    """H110 _evaluate_leg_six_gates accurately parses canonical research.py gate_checks keys."""
    long_r = _strong_returns(41, 64)
    short_r = _strong_returns(42, 64)
    rng = np.random.default_rng(43)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_r.copy()

    qb, tb = _build_prewall_l1_frames(side="BUY")
    l1_buy = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=qb, trades_df=tb, symbol="NVDA", side="BUY", horizon_ns=_FIXED_HORIZON_NS
    )
    l1_pass = {**l1_buy, "gate_1_passed": True}

    for leg_rets in (long_r, short_r):
        rep = h110_eval_leg_six_gates(
            returns_1x=leg_rets,
            returns_2x=leg_rets - 0.0004,
            l1_gate_info=l1_pass,
            n_trials_total=8,
            trial_returns=trials,
            leg_direction="LONG",
        )
        assert rep["gates"] == {
            "gate_1_l1_queue_markout": True,
            "gate_2_net_positive_1x_and_2x": True,
            "gate_3_cpcv_oos_positive": True,
            "gate_4_dsr_mintrl_pbo": True,
            "gate_5_hansen_spa": True,
            "gate_6_hac_t_hlz_hurdle": True,
        }
        assert rep["gates_passed_count"] == 6
        assert rep["promoted"] is True
        assert rep["verdict"] == "PROMOTE"

    # Bad L1 fills (even if caller falsely sets gate_1_passed=True) MUST fail Gate 1 closed.
    rep_bad_l1 = h110_eval_leg_six_gates(
        returns_1x=long_r,
        returns_2x=long_r - 0.0004,
        l1_gate_info={"gate_1_passed": True, "passive_fills": 0, "markout_bps": 5.0},
        n_trials_total=8,
        trial_returns=trials,
    )
    assert rep_bad_l1["gates"]["gate_1_l1_queue_markout"] is False
    assert rep_bad_l1["promoted"] is False
    assert rep_bad_l1["verdict"] == "DISCARD"


def test_manifest_v2_schema_roundtrip_with_nautilus_hftbacktest_and_cpcv(tmp_path: Path) -> None:
    """FIT & HOLDOUT v2 manifests pass both Pydantic v2 and jsonschema Draft202012Validator."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    # Exercise real NautilusTrader v2 BacktestEngine on pre-wall synthetic bars.
    bars = _build_prewall_bars_df("NVDA", n_bars=40)
    t_close_0 = int(bars["t_ns"][2]) + disc.BAR_DURATION_NS
    bt = eng.run_nautilus_signal_backtest(
        bars,
        {t_close_0: 1},
        cost_bps_per_side=Decimal("4.0"),
        venue_profile="ALPACA_PAPER_1000",
        auto_reverse=False,
        auto_reentry=False,
    )
    assert bt.fills_total >= 1

    # 1) Build and seal admitted FIT manifest (real hftbacktest + 8/3 CPCV + 6-gate both legs).
    fit_path = tmp_path / "fit_manifest_v2.json"
    fit_doc = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False),
        output_path=fit_path,
    )
    assert fit_path.is_file()
    loaded_fit = json.loads(fit_path.read_text(encoding="utf-8"))
    assert loaded_fit == fit_doc
    validator.validate(loaded_fit)
    model_fit = prov.validate_unified_sota_backtest_manifest_v2(loaded_fit)
    assert model_fit.schema_version == "tier0.unified-sota-backtest-manifest.v2"
    assert model_fit.promotion_eligible is True
    assert model_fit.holdout_rows_accessed == 0
    assert model_fit.post_wall_rows_accessed == 0
    assert model_fit.live_execution_enabled is False
    # Verify Gate-5 arch SPA vs Gate-6 Newey-West HAC explicit separation.
    long_leg = model_fit.legs["primary"].LONG
    assert long_leg.falsification_1x.spa_variance_estimator == (
        "arch_kernel_lrv_stationary_bootstrap"
    )
    assert long_leg.falsification_1x.hac_lags >= 1
    assert long_leg.falsification_1x.borrow_cost_bps is None
    assert long_leg.falsification_1x.locate_model == "UNMODELED"
    assert long_leg.risk_invariants.stop_distance_unit == "USD_PER_SHARE"
    assert Decimal(long_leg.risk_invariants.stop_frac) == Decimal("0.0200")
    assert long_leg.stress_regimes.status == "UNAVAILABLE_NO_FIT_VINTAGE"
    assert long_leg.shadow.engine == "mapie"
    assert long_leg.shadow.mode == "SHADOW_ONLY"

    # 2) Build and validate HOLDOUT manifest chained to FIT parent_manifest_sha256.
    holdout_doc = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(
            window="HOLDOUT",
            synthetic=False,
            parent_manifest_sha256=fit_doc["manifest_sha256"],
        )
    )
    validator.validate(holdout_doc)
    model_ho = prov.validate_unified_sota_backtest_manifest_v2(holdout_doc)
    assert model_ho.parent_manifest_sha256 == fit_doc["manifest_sha256"]

    # 3) Synthetic FIT manifest with promotion_eligible=False also validates cleanly.
    synth_doc = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=True)
    )
    validator.validate(synth_doc)
    assert synth_doc["promotion_eligible"] is False


def test_manifest_v2_fail_closed_rejections_pydantic_and_jsonschema() -> None:
    """Pydantic v2 and jsonschema both fail closed on PIT, Gate-1, shift, and safety violations."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    validator = jsonschema.Draft202012Validator(schema)
    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )
    validator.validate(valid_fit)

    def _assert_both_reject(mutated: dict[str, Any]) -> None:
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(mutated, verify_manifest_sha256=False)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(mutated)

    # 1) Missing required field
    m_missing = copy.deepcopy(valid_fit)
    del m_missing["universe_sha256"]
    _assert_both_reject(m_missing)

    # 2) FIT window with holdout_rows_accessed > 0
    m_holdout_leak = copy.deepcopy(valid_fit)
    m_holdout_leak["holdout_rows_accessed"] = 1
    _assert_both_reject(m_holdout_leak)

    # 3) HOLDOUT window with null parent_manifest_sha256
    m_ho_no_parent = copy.deepcopy(valid_fit)
    m_ho_no_parent["window"] = "HOLDOUT"
    m_ho_no_parent["parent_manifest_sha256"] = None
    _assert_both_reject(m_ho_no_parent)

    # 4) post_wall_rows_accessed > 0
    m_postwall = copy.deepcopy(valid_fit)
    m_postwall["post_wall_rows_accessed"] = 1
    _assert_both_reject(m_postwall)

    # 5) live_execution_enabled = True
    m_live = copy.deepcopy(valid_fit)
    m_live["live_execution_enabled"] = True
    _assert_both_reject(m_live)

    # 6) harmful_shift_detected = True with promotion_eligible = True
    m_shift = copy.deepcopy(valid_fit)
    m_shift["legs"]["primary"]["LONG"]["shadow"]["harmful_shift_detected"] = True
    m_shift["legs"]["primary"]["LONG"]["promotion_eligible"] = True
    m_shift["promotion_eligible"] = True
    _assert_both_reject(m_shift)

    # 6b) harmful_shift_detected=True on one leg with leg=False but top-level promotion=True
    m_shift_top = copy.deepcopy(valid_fit)
    m_shift_top["legs"]["primary"]["LONG"]["shadow"]["harmful_shift_detected"] = True
    m_shift_top["legs"]["primary"]["LONG"]["promotion_eligible"] = False
    m_shift_top["promotion_eligible"] = True
    _assert_both_reject(m_shift_top)

    # 7) Absent l1 = None with gate1 = True
    m_no_l1 = copy.deepcopy(valid_fit)
    m_no_l1["legs"]["primary"]["SHORT"]["l1"] = None
    m_no_l1["legs"]["primary"]["SHORT"]["gate1_wrapper"]["passed"] = True
    m_no_l1["legs"]["primary"]["SHORT"]["gates"]["gate1"] = True
    _assert_both_reject(m_no_l1)

    # 8) Zero L1 passive_fills with gate1 = True
    m_zero_l1 = copy.deepcopy(valid_fit)
    _set_wire_fills(m_zero_l1["legs"]["primary"]["LONG"]["l1"], 0)
    m_zero_l1["legs"]["primary"]["LONG"]["gate1_wrapper"]["passed"] = True
    m_zero_l1["legs"]["primary"]["LONG"]["gates"]["gate1"] = True
    _assert_both_reject(m_zero_l1)

    # 9) Non-synthetic run missing prereg_sha256
    m_no_prereg = copy.deepcopy(valid_fit)
    m_no_prereg["prereg_sha256"] = None
    _assert_both_reject(m_no_prereg)

    # 10) network_isolated=True with mlflow_endpoint_contacted=True
    m_net = copy.deepcopy(valid_fit)
    m_net["offline_attestation"]["mlflow_endpoint_contacted"] = True
    _assert_both_reject(m_net)

    # 11) wall_ns past pre-wall cutoff (2026-10-15)
    m_wall = copy.deepcopy(valid_fit)
    m_wall["wall_ns"] = _WALL_NS + 1
    _assert_both_reject(m_wall)

    # 12) Float instead of exact Decimal string for stop_frac
    m_float_risk = copy.deepcopy(valid_fit)
    m_float_risk["legs"]["primary"]["LONG"]["risk_invariants"]["stop_frac"] = 0.02
    _assert_both_reject(m_float_risk)

    # 13) Wrong Gate-5 SPA estimator (must be arch_kernel_lrv_stationary_bootstrap)
    m_bad_spa = copy.deepcopy(valid_fit)
    m_bad_spa["joint_spa"]["1x"]["spa_variance_estimator"] = "newey_west_hac"
    _assert_both_reject(m_bad_spa)

    # 14) Tampered manifest_sha256 rejected by validate_unified_sota_backtest_manifest_v2
    m_tampered = copy.deepcopy(valid_fit)
    m_tampered["manifest_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        prov.validate_unified_sota_backtest_manifest_v2(m_tampered, verify_manifest_sha256=True)

    # 15) Risk cap > 2% (Decimal("0.0500")) rejected by Pydantic exact Decimal invariant
    m_cap = copy.deepcopy(valid_fit)
    m_cap["legs"]["primary"]["LONG"]["risk_invariants"]["stop_frac"] = "0.0500"
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(m_cap, verify_manifest_sha256=False)


def test_dagster_unified_sota_backtest_manifest_asset_validates_against_v2_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dagster unified_sota_backtest_manifest emits a sealed, v2-schema-valid JSON manifest."""
    from tier0_sota.definitions import unified_sota_backtest_manifest

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    out = unified_sota_backtest_manifest()
    assert isinstance(out, dict)
    assert out["schema_version"] == prov.UNIFIED_SOTA_BACKTEST_MANIFEST_V2_SCHEMA

    manifest_path = tmp_path / "manifests" / "unified_sota_backtest_manifest.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))

    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    jsonschema.Draft202012Validator(schema).validate(doc)
    validated = prov.validate_unified_sota_backtest_manifest_v2(doc, verify_manifest_sha256=True)
    assert validated.window == "FIT"
    assert validated.holdout_rows_accessed == 0
    assert validated.post_wall_rows_accessed == 0
    assert validated.live_execution_enabled is False
    assert validated.offline_attestation.network_isolated is True


def test_r2_p1_1_unobservable_horizon_book_missing_submission_and_impossible_counts() -> None:
    """P1-1: Zero-depth horizon book, missing submission flag, and impossible counts fail Gate 1."""
    # Real Rust hftbacktest replay: BUY fills at 116.00, then both sides have 0 displayed size.
    t0 = _et_ns("2026-08-19", "09:30:00")
    q_df = pl.DataFrame(
        {
            "t_ns": [t0, t0 + 1_000_000_000, t0 + 5_000_000_000, t0 + 10_000_000_000],
            "bp": [116.00, 116.00, 116.00, 116.00],
            "bs": [500.0, 500.0, 0.0, 0.0],
            "ap": [116.02, 116.02, 116.02, 116.02],
            "as": [500.0, 500.0, 0.0, 0.0],
        }
    )
    t_df = pl.DataFrame(
        {
            "t_ns": [t0 + 2_000_000_000, t0 + 3_000_000_000],
            "p": [116.00, 116.00],
            "s": [1000.0, 1000.0],
        }
    )
    single_rep = res.evaluate_hftbacktest_queue_markout(
        q_df,
        t_df,
        symbol="NVDA",
        side="BUY",
        entry_ts_ns=t0 + 500_000_000,
    )
    assert single_rep["passive_order_submitted"] is True
    assert single_rep["passive_filled"] is True
    assert single_rep["passive_fills"] == 1
    assert single_rep["markout_observable"] is False
    assert single_rep["markout_bps"] is None
    g1_empty_book, _ = res._evaluate_l1_gate1(single_rep, min_l1_fills=1)
    assert g1_empty_book is False

    multi_rep = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q_df,
        trades_df=t_df,
        symbol="NVDA",
        side="BUY",
        entry_timestamps_ns=[t0 + 500_000_000],
    )
    assert multi_rep["passive_fills"] == 1
    assert multi_rep["markout_observable"] is False
    assert multi_rep["markout_bps"] is None
    g1_multi_empty, _ = res._evaluate_l1_gate1(multi_rep, min_l1_fills=1)
    assert g1_multi_empty is False

    # Missing submission flag and impossible/inconsistent counts MUST all fail Gate 1 closed.
    bad_receipts: list[dict[str, Any]] = [
        {"passive_fills": 20, "markout_bps": 5.0},  # missing passive_order_submitted
        {
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "fill_rate": -0.25,
        },
        {
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "fill_rate": float("nan"),
        },
        {
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "fill_rate": 1.25,
        },
        {
            "passive_order_submitted": True,
            "passive_orders_submitted": -5,
            "passive_fills": 20,
            "markout_bps": 5.0,
        },
        {
            "passive_order_submitted": True,
            "passive_orders_submitted": 10,
            "passive_fills": 20,
            "markout_bps": 5.0,
        },
        {
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "events_replayed": -1,
        },
        {
            "passive_order_submitted": True,
            "passive_orders_submitted": 20,
            "passive_fills": 20,
            "fill_rate": 0.25,  # contradicts 20 / 20 == 1.0
            "markout_bps": 5.0,
        },
        {
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "markout_observable": False,
        },
    ]
    long_r = _strong_returns(151, 64)
    bt = SimpleNamespace(trade_returns=long_r.tolist(), total_return_pct=9.0)
    for bad in bad_receipts:
        ok, _ = res._evaluate_l1_gate1(bad, min_l1_fills=1)
        assert ok is False, f"Expected fail-closed for {bad!r}"
        rep = res.evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=8,
            pbo=0.10,
            min_l1_fills=1,
            precomputed_bt_1x=bt,
            precomputed_bt_2x=bt,
            precomputed_l1_markout=bad,
        )
        assert rep["gates"]["1_hftbacktest_l1_markout"] is False
        assert rep["promoted"] is False


def test_r2_p1_2_directional_l1_isolation_and_h110_combined_constituent_gating(
    tmp_path: Path,
) -> None:
    """P1-2: One direction's L1 fills NEVER certify the opposite direction or COMBINED."""
    from scripts.run_h110_prewall_study import _evaluate_real_l1_overlap_gate

    long_r = _strong_returns(161, 64)
    short_r = _strong_returns(162, 64)
    rng = np.random.default_rng(163)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_r.copy()

    qb, tb = _build_prewall_l1_frames(side="BUY")
    qs, ts = _build_prewall_l1_frames(side="SELL")

    # BUY-only replay passes LONG ONLY; SHORT, COMBINED, and overall report MUST fail.
    rep_buy_only = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r,
        n_trials_total=8,
        trial_returns=trials,
        l1_quotes_df=qb,
        l1_trades_df=tb,
        l1_symbol="NVDA",
        l1_side="BUY",
        min_l1_fills=16,
        l1_markout_horizon_ns=_FIXED_HORIZON_NS,
    )
    assert rep_buy_only["legs"]["LONG"]["gates"]["1_hftbacktest_l1_markout"] is True
    assert rep_buy_only["legs"]["LONG"]["promoted"] is True
    assert rep_buy_only["legs"]["SHORT"]["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_buy_only["legs"]["SHORT"]["promoted"] is False
    assert rep_buy_only["legs"]["COMBINED"]["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_buy_only["legs"]["COMBINED"]["promoted"] is False
    assert rep_buy_only["gate1_l1_markout_passed"] is False
    assert rep_buy_only["promoted"] is False

    # SELL-only replay passes SHORT ONLY; LONG, COMBINED, and overall report MUST fail.
    rep_sell_only = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=short_r,
        n_trials_total=8,
        trial_returns=trials,
        l1_quotes_df=qs,
        l1_trades_df=ts,
        l1_symbol="NVDA",
        l1_side="SELL",
        min_l1_fills=16,
        l1_markout_horizon_ns=_FIXED_HORIZON_NS,
    )
    assert rep_sell_only["legs"]["SHORT"]["gates"]["1_hftbacktest_l1_markout"] is True
    assert rep_sell_only["legs"]["SHORT"]["promoted"] is True
    assert rep_sell_only["legs"]["LONG"]["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_sell_only["legs"]["LONG"]["promoted"] is False
    assert rep_sell_only["legs"]["COMBINED"]["gates"]["1_hftbacktest_l1_markout"] is False
    assert rep_sell_only["legs"]["COMBINED"]["promoted"] is False
    assert rep_sell_only["gate1_l1_markout_passed"] is False
    assert rep_sell_only["promoted"] is False

    # H110 real L1 overlap gate on a pre-wall lake where LONG gets >= 16 fills and SHORT gets 0.
    for idx in range(18):
        day = f"2026-08-{idx + 1:02d}"
        base_ns = _et_ns(day, "09:30:00")
        # Constant bid=116.00, ask=116.10 with trades strictly at 116.00: BUY fills, SELL gets 0.
        q_i = pl.DataFrame(
            [
                {
                    "t_ns": base_ns + k * 100_000_000,
                    "bp": 116.00,
                    "bs": 500.0,
                    "ap": 116.10,
                    "as": 500.0,
                }
                for k in range(40)
            ]
        )
        t_i = pl.DataFrame(
            [
                {"t_ns": base_ns + (k * 2 + 1) * 100_000_000, "p": 116.00, "s": 1000.0}
                for k in range(18)
            ]
        )
        sym_dir_q = tmp_path / "published-orb" / "quotes" / f"SYM{idx:02d}"
        sym_dir_t = tmp_path / "published-orb" / "trades" / f"SYM{idx:02d}"
        sym_dir_q.mkdir(parents=True, exist_ok=True)
        sym_dir_t.mkdir(parents=True, exist_ok=True)
        q_i.write_parquet(sym_dir_q / f"{day}.parquet")
        t_i.write_parquet(sym_dir_t / f"{day}.parquet")

    primary_l1, _ = _evaluate_real_l1_overlap_gate(
        tmp_path,
        start_date="2026-08-01",
        end_date="2026-08-31",
        max_slices=20,
    )
    assert primary_l1["LONG"]["passive_fills"] >= 16
    # R5 MASTER ruling (B): H110 slices carry no prespecified entry time/horizon, so they are
    # end-of-tape diagnostics only and can never certify Gate 1.
    assert primary_l1["LONG"]["gate_1_passed"] is False
    assert primary_l1["LONG"]["gate1_ineligible_reason"] == "no_markout_horizon_requested"
    assert primary_l1["SHORT"]["passive_fills"] == 0
    assert primary_l1["SHORT"]["gate_1_passed"] is False
    assert primary_l1["COMBINED"]["gate_1_passed"] is False
    assert primary_l1["COMBINED"]["markout_observable"] is False


def test_r2_p1_3_h110_rejects_summary_flag_without_valid_receipt() -> None:
    """P1-3: H110 _evaluate_leg_six_gates never trusts gate_1_passed=True without valid receipt."""
    rets = _strong_returns(171, 64)
    rng = np.random.default_rng(172)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = rets.copy()

    for bad_l1 in (
        {"gate_1_passed": True},
        {"gate_1_passed": True, "markout_bps": float("nan")},
        {"gate_1_passed": True, "passive_fills": 20, "markout_bps": 5.0},
        {
            "gate_1_passed": True,
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "fill_rate": -0.5,
        },
        {
            "gate_1_passed": True,
            "passive_order_submitted": True,
            "passive_fills": 20,
            "markout_bps": 5.0,
            "constituent_gate_1_passed": {"LONG": True, "SHORT": False},
        },
    ):
        rep = h110_eval_leg_six_gates(
            returns_1x=rets,
            returns_2x=rets - 0.0004,
            l1_gate_info=bad_l1,
            n_trials_total=8,
            trial_returns=trials,
        )
        assert rep["gates"]["gate_1_l1_queue_markout"] is False
        assert rep["gates_passed_count"] < 6
        assert rep["promoted"] is False
        assert rep["verdict"] == "DISCARD"


def test_r2_p1_4_h110_rejects_postwall_catalog_before_materializing_bars_or_signals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P1-4: H110 rejects a post-wall catalog bar BEFORE querying bars or building signals."""
    import scripts.run_h110_prewall_study as h110_mod
    from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog

    bars = _build_prewall_bars_df("NVDA", n_bars=10)
    cat_dir = tmp_path / "catalog_postwall"
    populate_nautilus_parquet_catalog(bars, cat_dir, clear_existing=True)

    # Inject a single post-wall bar at 1792108800000000000 (2026-10-16T00:00:00Z).
    bar_dir = cat_dir / "data" / "bars" / "NVDA.XNAS-1-MINUTE-LAST-EXTERNAL"
    pq_files = sorted(bar_dir.glob("*.parquet"))
    assert pq_files
    df_pq = pl.read_parquet(pq_files[0])
    post_row = df_pq.head(1).with_columns(
        pl.lit(1_792_108_800_000_000_000, dtype=df_pq.schema["ts_event"]).alias("ts_event"),
        pl.lit(1_792_108_800_000_000_000, dtype=df_pq.schema["ts_init"]).alias("ts_init"),
    )
    pl.concat([df_pq, post_row], how="vertical").write_parquet(pq_files[0])

    signal_builder_called = False

    def _forbid_signal_builder(*args: Any, **kwargs: Any) -> Any:
        nonlocal signal_builder_called
        signal_builder_called = True
        raise AssertionError("build_causal_multi_session_signals must NOT run on post-wall data")

    monkeypatch.setattr(h110_mod, "build_causal_multi_session_signals", _forbid_signal_builder)

    with pytest.raises(disc.PreWallViolationError):
        h110_mod._run_catalog_payoff_asymmetry_ab(cat_dir, tearsheet_path=None, dry_run=False)
    assert signal_builder_called is False


def test_r2_p1_5_raw_wire_seal_strict_types_prewall_split_date_fit_leak_and_nonfinite() -> None:
    """P1-5: Raw-wire seal, strict types, split_config<=2026-10-15, FIT-in-HOLDOUT & NaN/Inf."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    validator = jsonschema.Draft202012Validator(schema)
    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )
    validator.validate(valid_fit)
    prov.validate_unified_sota_backtest_manifest_v2(valid_fit, verify_manifest_sha256=True)

    # Removing defaulted required keys MUST fail public validator (original seal) & schema.
    for key in ("live_execution_enabled", "post_wall_rows_accessed", "schema_version"):
        mut = copy.deepcopy(valid_fit)
        del mut[key]
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(mut, verify_manifest_sha256=True)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(mut)

    # Substituting 0 for bool or "48" for int MUST fail raw-wire strict validation & schema.
    for mut in (
        {**copy.deepcopy(valid_fit), "live_execution_enabled": 0},
        {**copy.deepcopy(valid_fit), "synthetic": 0},
        {
            **copy.deepcopy(valid_fit),
            "split_config": {**copy.deepcopy(valid_fit["split_config"]), "cpcv_min_samples": "48"},
        },
    ):
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(mut, verify_manifest_sha256=True)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(mut)

    # Post-wall split_config.prewall_cutoff="2026-10-16" rejected in BOTH Pydantic and JSON Schema.
    post_split = copy.deepcopy(valid_fit)
    post_split["split_config"]["prewall_cutoff"] = "2026-10-16"
    with pytest.raises((ValidationError, ValueError)):
        prov.build_unified_sota_backtest_manifest_v2(post_split)
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(post_split, verify_manifest_sha256=False)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(post_split)

    # FIT input timestamp inside HOLDOUT (>= 2026-10-02T00:00:00Z) rejected by schema & Pydantic.
    fit_in_holdout = copy.deepcopy(valid_fit)
    fit_in_holdout["max_input_ts_ns"] = _HOLDOUT_START_NS
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(
            fit_in_holdout, verify_manifest_sha256=False
        )
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(fit_in_holdout)

    # In-memory non-finite floats (NaN, +Inf, -Inf) rejected in BOTH Pydantic and JSON Schema.
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        m_nf = copy.deepcopy(valid_fit)
        m_nf["legs"]["primary"]["LONG"]["falsification_1x"]["sharpe"] = bad_float
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(m_nf, verify_manifest_sha256=False)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(m_nf)

    # Also reject in-memory NaN inside free-form optional dict (early_entry_control).
    m_nf_free = copy.deepcopy(valid_fit)
    m_nf_free["legs"]["primary"]["LONG"]["early_entry_control"] = {"score": float("nan")}
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(m_nf_free, verify_manifest_sha256=False)


def test_r2_p1_6_rejects_contradictory_gate_claims_against_study_thresholds() -> None:
    """P1-6: Builder, verifier & JSON Schema reject gate/promotion claims contradicting floors."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    validator = jsonschema.Draft202012Validator(schema)
    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )

    def _assert_all_reject(mut: dict[str, Any], *, check_schema: bool = True) -> None:
        with pytest.raises((ValidationError, ValueError)):
            prov.build_unified_sota_backtest_manifest_v2(mut)
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(mut, verify_manifest_sha256=False)
        if check_schema:
            with pytest.raises(jsonschema.ValidationError):
                validator.validate(mut)

    # 1) LONG markout -75 bps with local wrapper floor -100 bps vs study floor -20 bps
    m_mk = copy.deepcopy(valid_fit)
    m_mk["legs"]["primary"]["LONG"]["l1"]["markout_bps"] = -75.0
    m_mk["legs"]["primary"]["LONG"]["l1"]["mean_markout_bps"] = -75.0
    m_mk["legs"]["primary"]["LONG"]["gate1_wrapper"]["markout_floor_bps"] = -100.0
    _assert_all_reject(m_mk)

    # 2) LONG 1 fill with local min_l1_fills=1 vs study min 16
    m_fills = copy.deepcopy(valid_fit)
    _set_wire_fills(m_fills["legs"]["primary"]["LONG"]["l1"], 1)
    m_fills["legs"]["primary"]["LONG"]["gate1_wrapper"]["min_l1_fills"] = 1
    _assert_all_reject(m_fills)

    # 3) LONG 1x DSR=0.0 with gates.gate4=True & promotion_eligible=True
    m_dsr = copy.deepcopy(valid_fit)
    m_dsr["legs"]["primary"]["LONG"]["falsification_1x"]["dsr"] = 0.0
    _assert_all_reject(m_dsr)

    # 4) LONG 1x SPA p=1.0 with gates.gate5=True & promotion_eligible=True
    m_spa = copy.deepcopy(valid_fit)
    m_spa["legs"]["primary"]["LONG"]["falsification_1x"]["spa_p_consistent"] = 1.0
    m_spa["legs"]["primary"]["LONG"]["falsification_1x"]["spa_p_upper"] = 1.0
    _assert_all_reject(m_spa)

    # 5) LONG 2x HAC t=0.5 below HLZ hurdle with gates.gate6=True & promotion_eligible=True
    m_hac = copy.deepcopy(valid_fit)
    m_hac["legs"]["primary"]["LONG"]["falsification_2x"]["hac_t"] = 0.5
    _assert_all_reject(m_hac, check_schema=True)

    # 6) COMBINED gate1=True while SHORT gate1=False
    m_comb = copy.deepcopy(valid_fit)
    m_comb["legs"]["primary"]["SHORT"]["l1"] = None
    m_comb["legs"]["primary"]["SHORT"]["gate1_wrapper"]["passed"] = False
    m_comb["legs"]["primary"]["SHORT"]["gates"]["gate1"] = False
    m_comb["legs"]["primary"]["SHORT"]["gates"]["all_passed"] = False
    m_comb["legs"]["primary"]["SHORT"]["promotion_eligible"] = False
    m_comb["promotion_eligible"] = False
    _assert_all_reject(m_comb)


def test_r2_p1_7_risk_invariants_enforced_to_immutable_kernel_limits() -> None:
    """P1-7: Daily drawdown and exit-reserve claims bounded strictly to risk.py limits."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    validator = jsonschema.Draft202012Validator(schema)
    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )

    for bad_dd in ("-0.5000", "-0.0151", "0.0000", "0.0150"):
        m_dd = copy.deepcopy(valid_fit)
        m_dd["legs"]["primary"]["LONG"]["risk_invariants"]["max_session_drawdown_pct"] = bad_dd
        with pytest.raises((ValidationError, ValueError)):
            prov.build_unified_sota_backtest_manifest_v2(m_dd)
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(m_dd, verify_manifest_sha256=False)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(m_dd)

    for bad_res in ("2.0000", "1.0001", "0.0999", "0.0000"):
        m_res = copy.deepcopy(valid_fit)
        m_res["legs"]["primary"]["LONG"]["risk_invariants"]["protective_exit_rate_reserve_pct"] = (
            bad_res
        )
        with pytest.raises((ValidationError, ValueError)):
            prov.build_unified_sota_backtest_manifest_v2(m_res)
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(m_res, verify_manifest_sha256=False)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(m_res)

    # Boundary-valid kernel-bounded values MUST pass builder, verifier, and JSON Schema.
    m_ok = copy.deepcopy(valid_fit)
    m_ok["legs"]["primary"]["LONG"]["risk_invariants"]["stop_frac"] = "0.0150"
    m_ok["legs"]["primary"]["LONG"]["risk_invariants"]["max_session_drawdown_pct"] = "-0.0150"
    m_ok["legs"]["primary"]["LONG"]["risk_invariants"]["protective_exit_rate_reserve_pct"] = (
        "1.0000"
    )
    sealed = prov.build_unified_sota_backtest_manifest_v2(m_ok)
    validator.validate(sealed)
    prov.validate_unified_sota_backtest_manifest_v2(sealed, verify_manifest_sha256=True)


def test_r2_p2_1_dagster_manifest_records_measured_risk_digest_on_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-1: Fault-injected mismatched risk digest is recorded verbatim, never expected hash."""
    import tier0_sota.definitions as defs_mod

    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    zero_sha = "0" * 64
    monkeypatch.setattr(
        defs_mod,
        "risk_kernel_sha256_attestation",
        lambda: {
            "sha256": zero_sha,
            "sha256_match": False,
            "max_stop_loss_pct": "0.0200",
            "daily_drawdown_breaker_pct": "0.0150",
            "min_exit_rate_reserve_fraction": "0.10",
        },
    )

    out = defs_mod.unified_sota_backtest_manifest()
    assert isinstance(out, dict)
    assert out["risk_kernel_sha256_match"] is False

    manifest_path = tmp_path / "manifests" / "unified_sota_backtest_manifest.json"
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert doc["risk_kernel_sha256"] == zero_sha
    assert doc["risk_kernel_sha256"] != prov.EXPECTED_RISK_SHA256
    assert doc["risk_kernel_sha256_match"] is False
    assert doc["promotion_eligible"] is False

    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    jsonschema.Draft202012Validator(schema).validate(doc)
    prov.validate_unified_sota_backtest_manifest_v2(doc, verify_manifest_sha256=True)


def _assert_all_four_manifest_interfaces_reject(
    doc: dict[str, Any],
    validator: Any,
    *,
    check_resealed: bool = True,
) -> None:
    """Assert builder, direct Pydantic model, Draft 2020-12, and public verifier all reject."""
    with pytest.raises((ValidationError, ValueError)):
        prov.build_unified_sota_backtest_manifest_v2(doc)
    with pytest.raises((ValidationError, ValueError)):
        prov.UnifiedSotaBacktestManifestV2.model_validate(doc)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(doc)
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(doc, verify_manifest_sha256=False)
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(doc, verify_manifest_sha256=True)
    if check_resealed:
        resealed = copy.deepcopy(doc)
        resealed["manifest_sha256"] = prov.compute_unified_manifest_v2_sha256(doc)
        with pytest.raises((ValidationError, ValueError)):
            prov.validate_unified_sota_backtest_manifest_v2(resealed, verify_manifest_sha256=True)


def test_r3_p1_1_zero_events_replayed_rejected_everywhere() -> None:
    """R3 P1-1: Positive fills with events_replayed=0 fail Gate 1, H110, and all 4 manifest APIs."""
    zero_ev_l1 = {
        "side": "BUY",
        "passive_order_submitted": True,
        "passive_fills": 16,
        "passive_orders_submitted": 16,
        "events_replayed": 0,
        "fill_rate": 1.0,
        "markout_observable": True,
        "markout_bps": 2.0,
        "gate_1_passed": True,
    }
    ok, fills = res._evaluate_l1_gate1(zero_ev_l1, min_l1_fills=16)
    assert ok is False
    assert fills == 16

    long_ret = _strong_returns(171, 64)
    rng = np.random.default_rng(172)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_ret.copy()
    h110_res = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=zero_ev_l1,
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="LONG",
    )
    assert h110_res["gates"]["gate_1_l1_queue_markout"] is False
    assert h110_res["gates_passed_count"] == 5
    assert h110_res["verdict"] == "DISCARD"

    validator = jsonschema.Draft202012Validator(
        prov.load_unified_sota_backtest_manifest_v2_schema()
    )
    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )
    mut = copy.deepcopy(valid_fit)
    mut["legs"]["primary"]["LONG"]["l1"]["events_replayed"] = 0
    _assert_all_four_manifest_interfaces_reject(mut, validator)


def test_r3_p1_2_h110_combined_requires_complete_constituents_and_direction() -> None:
    """R3 P1-2: H110 consumer enforces expected direction and complete {LONG, SHORT} keys."""
    long_ret = _strong_returns(181, 64)
    rng = np.random.default_rng(182)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_ret.copy()
    base_buy = _eligible_l1_receipt("BUY") | {"gate_1_passed": True}

    # Incomplete or arbitrary constituent maps MUST fail even when leg_direction is omitted.
    for bad_constituents in (
        {"LONG": True},
        {"SHORT": True},
        {"other": True},
        {"LONG": True, "SHORT": False},
    ):
        info = {**base_buy, "constituent_gate_1_passed": bad_constituents}
        out = h110_eval_leg_six_gates(
            returns_1x=long_ret,
            returns_2x=long_ret - 0.0004,
            l1_gate_info=info,
            n_trials_total=8,
            trial_returns=trials,
        )
        assert out["gates"]["gate_1_l1_queue_markout"] is False
        assert out["verdict"] == "DISCARD"

    # Explicit COMBINED with missing constituent_gate_1_passed MUST fail closed.
    out_comb_missing = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=base_buy,
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="COMBINED",
    )
    assert out_comb_missing["gates"]["gate_1_l1_queue_markout"] is False
    assert out_comb_missing["verdict"] == "DISCARD"

    # Explicit SHORT with BUY receipt MUST fail closed; explicit LONG with BUY passes Gate 1.
    out_wrong_dir = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=base_buy,
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="SHORT",
    )
    assert out_wrong_dir["gates"]["gate_1_l1_queue_markout"] is False
    assert out_wrong_dir["verdict"] == "DISCARD"

    out_long_ok = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=base_buy,
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="LONG",
    )
    assert out_long_ok["gates"]["gate_1_l1_queue_markout"] is True

    # R5 P1-2: COMBINED passes only with distinct, independently valid BUY + SELL receipts.
    comb_ok = _combined_receipt(_eligible_l1_receipt("BUY"), _eligible_l1_receipt("SELL"))
    out_comb_ok = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=comb_ok,
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="COMBINED",
    )
    assert out_comb_ok["gates"]["gate_1_l1_queue_markout"] is True


def test_r3_p1_3_catalog_precheck_blocks_postwall_ts_init_and_arrow_units(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 P1-3: Catalog precheck blocks post-wall ts_init, Arrow us/ms/s/ns, & bad schemas early."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import scripts.run_h110_prewall_study as h110
    from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog

    cat = tmp_path / "catalog"
    populate_nautilus_parquet_catalog(_build_prewall_bars_df("NVDA", 10), cat, clear_existing=True)
    parq_path = next((cat / "data" / "bars").glob("*/*.parquet"))
    base_table = pq.read_table(parq_path)
    postwall_ns = _WALL_NS + 1  # 2026-10-16T00:00:00Z = 1792108800000000000

    for label, unit, only_init in (
        ("midnight_native", "int_ns", False),
        ("postwall_availability", "int_ns", True),
        ("midnight_arrow_ns", "ns", False),
        ("midnight_arrow_us", "us", False),
        ("midnight_arrow_ms", "ms", False),
        ("midnight_arrow_s", "s", False),
    ):
        batch = base_table
        for key in ("ts_event", "ts_init"):
            col = base_table[key].to_pylist()
            if key == "ts_init" or not only_init:
                col[-1] = postwall_ns
            arr = pa.array(col, type=base_table.schema.field(key).type)
            if unit != "int_ns":
                arr = pc.cast(pc.cast(arr, pa.int64()), pa.timestamp("ns", tz="UTC"))
                arr = pc.cast(arr, pa.timestamp(unit, tz="UTC"), safe=False)
            batch = batch.set_column(base_table.schema.get_field_index(key), key, arr)
        pq.write_table(batch, parq_path)

        opened = {"catalog": 0, "signals": 0}

        def _make_forbidden_catalog(counts: dict[str, int], case_label: str) -> type:
            class _ForbiddenCatalog:
                def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                    counts["catalog"] += 1
                    raise AssertionError(f"ParquetDataCatalog must not open for {case_label}")

            return _ForbiddenCatalog

        def _make_forbidden_signals(counts: dict[str, int], case_label: str) -> Any:
            def _forbidden_signals(*_args: Any, **_kwargs: Any) -> Any:
                counts["signals"] += 1
                raise AssertionError(f"Signals must not be built for {case_label}")

            return _forbidden_signals

        monkeypatch.setattr(h110, "ParquetDataCatalog", _make_forbidden_catalog(opened, label))
        monkeypatch.setattr(
            h110, "build_causal_multi_session_signals", _make_forbidden_signals(opened, label)
        )
        with pytest.raises(disc.PreWallViolationError):
            h110._run_catalog_payoff_asymmetry_ab(cat, tearsheet_path=None, dry_run=False)
        assert opened == {"catalog": 0, "signals": 0}, f"Failed early block for {label}"

    # Unsupported physical timestamp schema (Utf8) MUST also fail before opening ParquetDataCatalog.
    bad_schema_table = base_table.set_column(
        base_table.schema.get_field_index("ts_init"),
        "ts_init",
        pa.array([str(x) for x in base_table["ts_init"].to_pylist()], type=pa.string()),
    )
    pq.write_table(bad_schema_table, parq_path)
    with pytest.raises(ValueError, match="Unsupported physical timestamp schema"):
        h110._run_catalog_payoff_asymmetry_ab(cat, tearsheet_path=None, dry_run=False)


def test_r3_p1_4_to_p1_10_and_p2_1_manifest_v2_adversarial_matrix() -> None:
    """R3 P1-4..P1-10 & P2-1: Full adversarial parity across all 4 manifest v2 interfaces."""
    validator = jsonschema.Draft202012Validator(
        prov.load_unified_sota_backtest_manifest_v2_schema()
    )
    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )
    assert valid_fit["promotion_eligible"] is True

    # Positive control passes all 4 interfaces + external digest checks.
    prov.validate_unified_sota_backtest_manifest_v2(
        valid_fit,
        verify_manifest_sha256=True,
        expected_dataset_digest=valid_fit["dataset_digest"],
        expected_cost_table_sha256=valid_fit["cost_table_sha256"],
        expected_prereg_sha256=valid_fit["prereg_sha256"],
    )
    with pytest.raises(ValueError, match="dataset_digest mismatch"):
        prov.validate_unified_sota_backtest_manifest_v2(valid_fit, expected_dataset_digest="f" * 64)

    # P1-4: Omitted required safety/version keys rejected by ALL 4 interfaces.
    for key in ("live_execution_enabled", "schema_version", "post_wall_rows_accessed"):
        mut = copy.deepcopy(valid_fit)
        del mut[key]
        _assert_all_four_manifest_interfaces_reject(mut, validator)

    # P1-4: Wire-type bool/int cross-coercions rejected by ALL 4 interfaces even when resealed.
    for dotted, bad_val in (
        ("live_execution_enabled", 0),
        ("post_wall_rows_accessed", False),
        ("joint_spa.1x.spa_studentize", 1),
        ("joint_spa.1x.spa_nested", 0),
    ):
        mut = copy.deepcopy(valid_fit)
        cur: Any = mut
        parts = dotted.split(".")
        for part in parts[:-1]:
            cur = cur[part]
        cur[parts[-1]] = bad_val
        _assert_all_four_manifest_interfaces_reject(mut, validator)

    # P1-5: Window evidence, universe selection time, split bounds, and dataset_digest hex.
    p1_5_cases: list[dict[str, Any]] = []
    # FIT universe selected after FIT end
    m = copy.deepcopy(valid_fit)
    m["universe_selected_at_ns"] = valid_fit["holdout_end_ns"]
    p1_5_cases.append(m)
    # FIT max_input_ts_ns after declared fit_end_ns
    m = copy.deepcopy(valid_fit)
    m["fit_end_ns"] = valid_fit["fit_end_ns"] - 10
    m["universe_selected_at_ns"] = valid_fit["fit_end_ns"] - 10
    p1_5_cases.append(m)
    # HOLDOUT claiming only FIT inputs with zero holdout rows
    m = copy.deepcopy(valid_fit)
    m["window"] = "HOLDOUT"
    m["parent_manifest_sha256"] = valid_fit["manifest_sha256"]
    m["run_seq"] = 2
    m["holdout_rows_accessed"] = 0
    p1_5_cases.append(m)
    # Post-wall split_config.holdout_window
    m = copy.deepcopy(valid_fit)
    m["split_config"]["holdout_window"] = "2026-10-16..2026-10-30"
    p1_5_cases.append(m)
    # Contradictory CPCV split metadata
    m = copy.deepcopy(valid_fit)
    m["split_config"]["cpcv_min_samples"] = 1
    m["split_config"]["cpcv_oos_paths"] = 1
    p1_5_cases.append(m)
    # Non-hex dataset_digest
    m = copy.deepcopy(valid_fit)
    m["dataset_digest"] = "this-is-no-digest"
    p1_5_cases.append(m)
    for case_doc in p1_5_cases:
        _assert_all_four_manifest_interfaces_reject(case_doc, validator)

    # P1-6: Failed study-level joint_spa at 1x or 2x blocks promotion on ALL 4 interfaces.
    for cost_k in ("1x", "2x"):
        m = copy.deepcopy(valid_fit)
        for pkey in ("spa_p_lower", "spa_p_consistent", "spa_p_upper"):
            m["joint_spa"][cost_k][pkey] = 1.0
        _assert_all_four_manifest_interfaces_reject(m, validator)

    # P1-7: Caller-lowered HLZ hurdle rejected on ALL 4 interfaces.
    m = copy.deepcopy(valid_fit)
    m["thresholds"]["hlz_t_hurdle"] = 0.01
    m["legs"]["primary"]["LONG"]["falsification_2x"]["hlz_t_hurdle"] = 0.01
    m["legs"]["primary"]["LONG"]["falsification_2x"]["hac_t"] = 0.02
    _assert_all_four_manifest_interfaces_reject(m, validator)

    # P1-8: Zero/collapsed 2x costs, under-scaled 2x, and sub-floor 1x/2x rejected on ALL 4 APIs.
    m = copy.deepcopy(valid_fit)
    m["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_per_side"] = "0"
    m["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_round_trip"] = "0"
    _assert_all_four_manifest_interfaces_reject(m, validator)

    m_same_2x = copy.deepcopy(valid_fit)
    m_same_2x["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_per_side"] = "4.00"
    m_same_2x["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_round_trip"] = "8.00"
    _assert_all_four_manifest_interfaces_reject(m_same_2x, validator)

    m_tiny_both = copy.deepcopy(valid_fit)
    m_tiny_both["legs"]["primary"]["LONG"]["falsification_1x"]["cost_bps_per_side"] = "0.01"
    m_tiny_both["legs"]["primary"]["LONG"]["falsification_1x"]["cost_bps_round_trip"] = "0.02"
    m_tiny_both["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_per_side"] = "0.02"
    m_tiny_both["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_round_trip"] = "0.04"
    _assert_all_four_manifest_interfaces_reject(m_tiny_both, validator)

    m_tca_bad = copy.deepcopy(valid_fit)
    m_tca_bad["legs"]["primary"]["LONG"]["falsification_1x"]["cost_bps_per_side"] = "6.87"
    m_tca_bad["legs"]["primary"]["LONG"]["falsification_1x"]["cost_bps_round_trip"] = "13.74"
    m_tca_bad["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_per_side"] = "8.00"
    m_tca_bad["legs"]["primary"]["LONG"]["falsification_2x"]["cost_bps_round_trip"] = "16.00"
    _assert_all_four_manifest_interfaces_reject(m_tca_bad, validator)

    # Positive control: calibrated TCA 1x (6.87/13.74) & 2x (13.74/27.48) with matching TCA digest.
    m_tca_ok = copy.deepcopy(valid_fit)
    m_tca_ok["cost_table_sha256"] = prov.CANONICAL_COST_TABLE_TCA_SHA256
    for leg_dir in ("LONG", "SHORT", "COMBINED"):
        m_tca_ok["legs"]["primary"][leg_dir]["falsification_1x"]["cost_bps_per_side"] = "6.87"
        m_tca_ok["legs"]["primary"][leg_dir]["falsification_1x"]["cost_bps_round_trip"] = "13.74"
        m_tca_ok["legs"]["primary"][leg_dir]["falsification_2x"]["cost_bps_per_side"] = "13.74"
        m_tca_ok["legs"]["primary"][leg_dir]["falsification_2x"]["cost_bps_round_trip"] = "27.48"
    sealed_tca = prov.build_unified_sota_backtest_manifest_v2(m_tca_ok)
    prov.UnifiedSotaBacktestManifestV2.model_validate(sealed_tca)
    validator.validate(sealed_tca)
    prov.validate_unified_sota_backtest_manifest_v2(
        sealed_tca,
        verify_manifest_sha256=True,
        expected_cost_table_sha256=prov.CANONICAL_COST_TABLE_TCA_SHA256,
    )

    # P1-1 / P1-4 / P1-7 extra guards: submitted-with-zero-events, promoted n_trials=0, bool CPCV.
    m_sub_zero = copy.deepcopy(valid_fit)
    _set_wire_fills(m_sub_zero["legs"]["primary"]["LONG"]["l1"], 0)
    m_sub_zero["legs"]["primary"]["LONG"]["l1"]["events_replayed"] = 0
    m_sub_zero["legs"]["primary"]["LONG"]["gate1_wrapper"]["passed"] = False
    m_sub_zero["legs"]["primary"]["LONG"]["gates"]["gate1"] = False
    m_sub_zero["legs"]["primary"]["LONG"]["gates"]["all_passed"] = False
    m_sub_zero["legs"]["primary"]["LONG"]["promotion_eligible"] = False
    m_sub_zero["promotion_eligible"] = False
    _assert_all_four_manifest_interfaces_reject(m_sub_zero, validator)

    m_zero_trials = copy.deepcopy(valid_fit)
    m_zero_trials["n_trials_cumulative"] = 0
    _assert_all_four_manifest_interfaces_reject(m_zero_trials, validator)

    bad_cpcv = copy.deepcopy(valid_fit["legs"]["primary"]["LONG"]["cpcv"])
    bad_cpcv["n_groups"] = True
    with pytest.raises((ValidationError, ValueError)):
        prov.CpcvSpecV2.model_validate(bad_cpcv)

    # P1-9: Zero observed CPCV fold fraction & incomplete causal coverage rejected on ALL 4 APIs.
    m = copy.deepcopy(valid_fit)
    m["legs"]["primary"]["LONG"]["cpcv"]["min_test_fold_obs_fraction"] = 0.0
    _assert_all_four_manifest_interfaces_reject(m, validator)

    m_unchecked = copy.deepcopy(valid_fit)
    m_unchecked["legs"]["primary"]["LONG"]["causality_counts"]["bar_close"]["checked"] = 62
    m_unchecked["legs"]["primary"]["LONG"]["causality_counts"]["bar_close"]["unchecked"] = 1
    _assert_all_four_manifest_interfaces_reject(m_unchecked, validator)

    m_zero_checked = copy.deepcopy(valid_fit)
    m_zero_checked["legs"]["primary"]["LONG"]["causality_counts"]["bar_close"]["checked"] = 0
    _assert_all_four_manifest_interfaces_reject(m_zero_checked, validator)

    # P1-10: Sole failing leg, hac_t, min_trl_obs_ratio, & strict_study_floor rejected on ALL 4.
    m_fail_leg = copy.deepcopy(valid_fit)
    m_fail_leg["legs"]["primary"]["SHORT"]["falsification_2x"]["dsr"] = 0.0
    m_fail_leg["legs"]["primary"]["SHORT"]["gates"]["gate4"] = False
    m_fail_leg["legs"]["primary"]["SHORT"]["gates"]["all_passed"] = False
    m_fail_leg["legs"]["primary"]["SHORT"]["promotion_eligible"] = False
    _assert_all_four_manifest_interfaces_reject(m_fail_leg, validator)

    for leg_name in ("LONG", "SHORT", "COMBINED"):
        for cost_k in ("1x", "2x"):
            for fld, bad_val in (("hac_t", 0.5), ("min_trl_obs_ratio", 1000.0 / 64.0)):
                m = copy.deepcopy(valid_fit)
                m["legs"]["primary"][leg_name][f"falsification_{cost_k}"][fld] = bad_val
                _assert_all_four_manifest_interfaces_reject(m, validator)

    m_floor = copy.deepcopy(valid_fit)
    m_floor["thresholds"]["gate1_markout_floor_bps"] = 3.0
    m_floor["legs"]["primary"]["LONG"]["l1"]["markout_bps"] = 2.0
    _assert_all_four_manifest_interfaces_reject(m_floor, validator)

    # P2-1: Non-finite in-memory extensions (NaN, +Inf, -Inf) rejected by ALL 4 interfaces.
    for bad_num in (math.nan, math.inf, -math.inf):
        m_eec = copy.deepcopy(valid_fit)
        m_eec["legs"]["primary"]["LONG"]["early_entry_control"] = {"score": bad_num}
        _assert_all_four_manifest_interfaces_reject(m_eec, validator, check_resealed=False)
        m_nv2 = copy.deepcopy(valid_fit)
        m_nv2["nautilus_v2"] = {"nested": [bad_num]}
        _assert_all_four_manifest_interfaces_reject(m_nv2, validator, check_resealed=False)
        m_reg = copy.deepcopy(valid_fit)
        m_reg["legs"]["primary"]["LONG"]["stress_regimes"]["regimes"] = {"vix": bad_num}
        _assert_all_four_manifest_interfaces_reject(m_reg, validator, check_resealed=False)

    # Positive control: valid null inside optional extension seals cleanly & stale seal fails.
    m_null_ext = copy.deepcopy(valid_fit)
    m_null_ext["nautilus_v2"] = {"unsealed": None}
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        prov.validate_unified_sota_backtest_manifest_v2(m_null_ext, verify_manifest_sha256=True)
    sealed_ext = prov.build_unified_sota_backtest_manifest_v2(m_null_ext)
    validator.validate(sealed_ext)
    prov.validate_unified_sota_backtest_manifest_v2(sealed_ext, verify_manifest_sha256=True)


def test_r4_p1_1_and_p1_2_and_p1_9_research_and_h110_fail_closed() -> None:
    """R4 P1-1, P1-2, P1-9: missing events_replayed, directional reuse, and <16-fill promotion."""
    long_ret = _strong_returns(211, 64)
    short_ret = _strong_returns(212, 64)
    rng = np.random.default_rng(213)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_ret.copy()

    # P1-1: Deleting events_replayed from a valid 16/16 +2 bps BUY receipt MUST fail L1 & H110.
    no_ev = {
        "side": "BUY",
        "passive_order_submitted": True,
        "passive_fills": 16,
        "passive_orders_submitted": 16,
        "fill_rate": 1.0,
        "markout_observable": True,
        "markout_bps": 2.0,
        "gate_1_passed": True,
    }
    ok_l1, fills_l1 = res._evaluate_l1_gate1(no_ev, min_l1_fills=16, expected_side="BUY")
    assert ok_l1 is False
    assert fills_l1 == 16
    out_h110 = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=no_ev,
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="LONG",
    )
    assert out_h110["gates"]["gate_1_l1_queue_markout"] is False
    assert out_h110["verdict"] == "DISCARD"

    # P1-2 (H110): Single-sided BUY/SELL receipt with constituent flags MUST fail COMBINED.
    for bad_side in ("BUY", "SELL"):
        single_sided_comb = {
            "side": bad_side,
            "passive_order_submitted": True,
            "passive_fills": 32,
            "passive_orders_submitted": 32,
            "events_replayed": 130,
            "fill_rate": 1.0,
            "markout_observable": True,
            "markout_bps": 2.0,
            "constituent_gate_1_passed": {"LONG": True, "SHORT": True},
            "gate_1_passed": True,
        }
        res_comb = h110_eval_leg_six_gates(
            returns_1x=long_ret,
            returns_2x=long_ret - 0.0004,
            l1_gate_info=single_sided_comb,
            n_trials_total=8,
            trial_returns=trials,
            leg_direction="COMBINED",
        )
        assert res_comb["gates"]["gate_1_l1_queue_markout"] is False
        assert res_comb["verdict"] == "DISCARD"

    # P1-2 (early-second study): Side-less receipt reused under LONG & SHORT MUST NOT promote.
    sideless = {
        "passive_order_submitted": True,
        "passive_fills": 20,
        "passive_orders_submitted": 20,
        "events_replayed": 65,
        "fill_rate": 1.0,
        "markout_observable": True,
        "markout_bps": 2.0,
    }
    rep_sideless = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_ret,
        short_returns_1x=short_ret,
        n_trials_total=8,
        trial_returns=trials,
        precomputed_l1_markout_by_leg={"LONG": sideless, "SHORT": sideless},
        min_l1_fills=16,
    )
    assert rep_sideless["promoted"] is False
    assert rep_sideless["verdict"] == "DISCARD"
    for leg in ("LONG", "SHORT", "COMBINED"):
        assert rep_sideless["legs"][leg]["gates"]["1_hftbacktest_l1_markout"] is False
        assert rep_sideless["legs"][leg]["promoted"] is False

    # P1-9: Diagnostic min_l1_fills=1 with 1 BUY + 1 SELL fill MUST NEVER emit PROMOTE.
    one_buy = {
        "side": "BUY",
        "passive_order_submitted": True,
        "passive_fills": 1,
        "passive_orders_submitted": 1,
        "events_replayed": 20,
        "fill_rate": 1.0,
        "markout_observable": True,
        "markout_bps": 2.0,
    }
    one_sell = {**one_buy, "side": "SELL"}
    rep_one_fill = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_ret,
        short_returns_1x=short_ret,
        n_trials_total=8,
        trial_returns=trials,
        precomputed_l1_markout_by_leg={"LONG": one_buy, "SHORT": one_sell},
        min_l1_fills=1,
    )
    assert rep_one_fill["gate1_l1_markout_passed"] is True
    assert rep_one_fill["promoted"] is False
    assert rep_one_fill["verdict"] == "DISCARD"
    for leg in ("LONG", "SHORT", "COMBINED"):
        assert rep_one_fill["legs"][leg]["promoted"] is False
        assert rep_one_fill["legs"][leg]["verdict"] != "PROMOTE"


def test_r4_p1_3_catalog_precheck_blocks_year_2600_arrow_overflow(tmp_path: Path) -> None:
    """R4 P1-3: Year-2600 Arrow us/ms/s timestamps on ts_init/ts_event fail before catalog open."""
    from unittest.mock import patch

    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts import run_h110_prewall_study as h110_mod
    from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog

    cat = tmp_path / "cat_2600"
    populate_nautilus_parquet_catalog(_build_prewall_bars_df("NVDA", 10), cat, clear_existing=True)
    parq = next((cat / "data" / "bars").glob("*/*.parquet"))
    base_table = pq.read_table(parq)

    dt_ok = datetime(2026, 8, 19, 13, 30, 0, tzinfo=UTC)
    dt_2600 = datetime(2600, 1, 1, 0, 0, 0, tzinfo=UTC)
    n_rows = base_table.num_rows

    for unit in ("us", "ms", "s"):
        for target_col in ("ts_init", "ts_event"):
            ev_vals = [dt_ok] * (n_rows - 1) + [dt_2600 if target_col == "ts_event" else dt_ok]
            init_vals = [dt_ok] * (n_rows - 1) + [dt_2600 if target_col == "ts_init" else dt_ok]
            batch = base_table.set_column(
                base_table.schema.get_field_index("ts_event"),
                "ts_event",
                pa.array(ev_vals, type=pa.timestamp(unit, tz="UTC")),
            ).set_column(
                base_table.schema.get_field_index("ts_init"),
                "ts_init",
                pa.array(init_vals, type=pa.timestamp(unit, tz="UTC")),
            )
            pq.write_table(batch, parq)

            counts = {"catalog": 0, "signals": 0}

            def _open_cat(*_a: Any, _c: dict[str, int] = counts, **_kw: Any) -> Any:
                _c["catalog"] += 1
                raise AssertionError("ParquetDataCatalog MUST NOT open on year-2600 timestamp")

            def _sig(*_a: Any, _c: dict[str, int] = counts, **_kw: Any) -> Any:
                _c["signals"] += 1
                raise AssertionError("Signals MUST NOT run on year-2600 timestamp")

            with (
                patch.object(h110_mod, "ParquetDataCatalog", side_effect=_open_cat),
                patch.object(h110_mod, "build_causal_multi_session_signals", side_effect=_sig),
                pytest.raises(disc.PreWallViolationError),
            ):
                h110_mod._run_catalog_payoff_asymmetry_ab(cat, tearsheet_path=None, dry_run=False)
            assert counts == {"catalog": 0, "signals": 0}


def test_r4_all_manifest_p1_findings_and_seven_between_boundary_cases() -> None:
    """R4 P1-2, P1-4(a..g), P1-5, P1-6, P1-7, P1-8: exact RRRR parity across all 4 interfaces."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)

    valid_fit = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False)
    )
    valid_holdout = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(
            window="HOLDOUT",
            synthetic=False,
            parent_manifest_sha256=valid_fit["manifest_sha256"],
        )
    )
    # Positive controls (FIT, HOLDOUT, exact 16-fill) MUST give AAAA.
    for ctrl in (valid_fit, valid_holdout):
        prov.build_unified_sota_backtest_manifest_v2(ctrl)
        prov.UnifiedSotaBacktestManifestV2.model_validate(ctrl)
        validator.validate(ctrl)
        prov.validate_unified_sota_backtest_manifest_v2(ctrl, verify_manifest_sha256=True)

    # P1-2 (Manifest v2): Substituting LONG's BUY L1 receipt into SHORT MUST give RRRR.
    m_sub_l1 = copy.deepcopy(valid_fit)
    m_sub_l1["legs"]["primary"]["SHORT"]["l1"] = copy.deepcopy(
        valid_fit["legs"]["primary"]["LONG"]["l1"]
    )
    _assert_all_four_manifest_interfaces_reject(m_sub_l1, validator)

    # P1-4(a): Narrowing FIT end by 2 ns while max_input is narrowed by 1 ns -> RRRR.
    m_4a_fit = copy.deepcopy(valid_fit)
    m_4a_fit["fit_end_ns"] = _FIT_END_NS - 2
    m_4a_fit["universe_selected_at_ns"] = _FIT_END_NS - 1
    m_4a_fit["max_input_ts_ns"] = _FIT_END_NS - 1
    _assert_all_four_manifest_interfaces_reject(m_4a_fit, validator)

    # P1-4(a): Narrowing HOLDOUT end by 1 ns while retaining old maxima -> RRRR.
    m_4a_ho = copy.deepcopy(valid_holdout)
    m_4a_ho["holdout_end_ns"] = _WALL_NS - 1
    _assert_all_four_manifest_interfaces_reject(m_4a_ho, validator)

    # P1-4(a): Reversed pre-wall HOLDOUT date range -> RRRR.
    m_4a_rev = copy.deepcopy(valid_fit)
    m_4a_rev["split_config"]["holdout_window"] = "2026-10-15..2026-10-02"
    _assert_all_four_manifest_interfaces_reject(m_4a_rev, validator)

    # P1-4(b): Requiring 21 fills while receipts/wrapper stay at 20/16 -> RRRR.
    m_4b = copy.deepcopy(valid_fit)
    m_4b["thresholds"]["gate1_min_l1_fills"] = 21
    _assert_all_four_manifest_interfaces_reject(m_4b, validator)

    # P1-4(c): Tightening study SPA alpha to 0.02 with joint 2x upper p=0.03 -> RRRR.
    m_4c = copy.deepcopy(valid_fit)
    m_4c["thresholds"]["spa_alpha"] = 0.02
    m_4c["joint_spa"]["2x"]["spa_p_upper"] = 0.03
    _assert_all_four_manifest_interfaces_reject(m_4c, validator)

    # P1-4(d): K=13 retaining K=12 hurdles -> RRRR.
    m_4d = copy.deepcopy(valid_fit)
    m_4d["n_trials_cumulative"] = 13
    _assert_all_four_manifest_interfaces_reject(m_4d, validator)

    # P1-4(e): 1x 5/10 bps with 2x 8/16 bps -> RRRR.
    m_4e = copy.deepcopy(valid_fit)
    m_4e["legs"]["primary"]["LONG"]["falsification_1x"]["cost_bps_per_side"] = "5.00"
    m_4e["legs"]["primary"]["LONG"]["falsification_1x"]["cost_bps_round_trip"] = "10.00"
    _assert_all_four_manifest_interfaces_reject(m_4e, validator)

    # P1-4(f): 62 of 63 eligible bar closes checked (unchecked=1, violations=0) -> RRRR.
    m_4f = copy.deepcopy(valid_fit)
    m_4f["legs"]["primary"]["LONG"]["causality_counts"]["bar_close"] = {
        "checked": 62,
        "unchecked": 1,
        "violations": 0,
    }
    _assert_all_four_manifest_interfaces_reject(m_4f, validator)

    # P1-4(g): SHORT 63 observations with MinTRL=64 (ratio 64/63 > 1.0) at 1x or 2x -> RRRR.
    for cost_k in ("1x", "2x"):
        m_4g = copy.deepcopy(valid_fit)
        m_4g["legs"]["primary"]["SHORT"][f"falsification_{cost_k}"]["n_obs"] = 63
        m_4g["legs"]["primary"]["SHORT"][f"falsification_{cost_k}"]["min_trl_obs_ratio"] = 64 / 63
        _assert_all_four_manifest_interfaces_reject(m_4g, validator)

    # P1-5: Promoted FIT with max_input_ts_ns and max_label_end_ns before fit_start_ns -> RRRR.
    m_5 = copy.deepcopy(valid_fit)
    m_5["max_input_ts_ns"] = _FIT_START_NS - 1
    m_5["max_label_end_ns"] = _FIT_START_NS - 1
    _assert_all_four_manifest_interfaces_reject(m_5, validator)

    # P1-6: Trusted 6.87/13.74 TCA cost_table_sha256 with understated 4/8 & 8/16 costs -> RRRR.
    m_6 = copy.deepcopy(valid_fit)
    m_6["cost_table_sha256"] = prov.CANONICAL_COST_TABLE_TCA_SHA256
    _assert_all_four_manifest_interfaces_reject(m_6, validator)

    # P1-7: Impossible 8/3 CPCV evidence (57 splits, 22 OOS paths, fold fraction 65/64) -> RRRR.
    for fld, bad_val in (
        ("observed_splits", 57),
        ("observed_oos_paths", 22),
        ("min_test_fold_obs_fraction", 65.0 / 64.0),
    ):
        m_7 = copy.deepcopy(valid_fit)
        m_7["legs"]["primary"]["LONG"]["cpcv"][fld] = bad_val
        _assert_all_four_manifest_interfaces_reject(m_7, validator)

    # P1-8: Zero epsilon relaxation on Gate 6 canonical HLZ comparison at 1x and 2x -> RRRR.
    canonical_k12 = float(res.hlz_t_hurdle(12))
    below_half_millionth = canonical_k12 - 5e-7
    for cost_k in ("1x", "2x"):
        m_8 = copy.deepcopy(valid_fit)
        m_8["legs"]["primary"]["SHORT"][f"falsification_{cost_k}"]["hac_t"] = below_half_millionth
        _assert_all_four_manifest_interfaces_reject(m_8, validator)


# ---------------------------------------------------------------------------------------------
# R5: Codex R4 P1-1..P1-10, P2-1, P2-2, NB-1 and the MASTER three-call / fixed-horizon rulings.
# ---------------------------------------------------------------------------------------------


def _r5_tape(n_quotes: int, *, bid: float = 116.0, ask: float = 116.02) -> pl.DataFrame:
    base = _et_ns("2026-08-19", "09:30:00")
    return pl.DataFrame(
        [
            {"t_ns": base + i * 100_000_000, "bp": bid, "bs": 500.0, "ap": ask, "as": 500.0}
            for i in range(n_quotes)
        ]
    )


def _r5_trades(n_quotes: int, *, px: float = 116.0) -> pl.DataFrame:
    base = _et_ns("2026-08-19", "09:30:00")
    return pl.DataFrame(
        [
            {"t_ns": base + (2 * i + 1) * 100_000_000, "p": px, "s": 1000.0}
            for i in range(n_quotes // 2)
        ]
    )


def _r5_error14_frames(*, entry_ns: int, gap1_ns: int, gap2_ns: int) -> tuple[Any, Any]:
    """1-lot BUY at bid behind 5 lots; a 6-lot sell trade fills it exactly, then a 1-lot trade."""
    base = _et_ns("2026-08-19", "09:30:00")
    quotes = pl.DataFrame(
        [
            {"t_ns": base + i * 100_000_000, "bp": 100.0, "bs": 5.0, "ap": 100.02, "as": 5.0}
            for i in range(60)
        ]
    )
    trades = pl.DataFrame(
        [
            {"t_ns": entry_ns + gap1_ns, "p": 100.0, "s": 6.0},
            {"t_ns": entry_ns + gap2_ns, "p": 100.0, "s": 1.0},
        ]
    )
    return quotes, trades


def _r5_validator() -> Any:
    return jsonschema.Draft202012Validator(prov.load_unified_sota_backtest_manifest_v2_schema())


def _r5_promoted_doc(**kwargs: Any) -> dict[str, Any]:
    doc = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, **kwargs)
    )
    assert doc["promotion_eligible"] is True
    return doc


def _r5_assert_all_four_accept(doc: dict[str, Any], validator: Any) -> None:
    sealed = copy.deepcopy(doc)
    sealed["manifest_sha256"] = prov.compute_unified_manifest_v2_sha256(sealed)
    prov.build_unified_sota_backtest_manifest_v2(sealed)
    prov.UnifiedSotaBacktestManifestV2.model_validate(sealed)
    validator.validate(sealed)
    prov.validate_unified_sota_backtest_manifest_v2(sealed, verify_manifest_sha256=True)


def _r5_reseal(doc: dict[str, Any]) -> dict[str, Any]:
    doc["manifest_sha256"] = prov.compute_unified_manifest_v2_sha256(doc)
    return doc


def test_r5_p1_4_real_rust_three_call_audit_controls() -> None:
    """R5 P1-4 (i)-(vii): real Rust three-call return codes, stages, horizon & book controls."""
    base = _et_ns("2026-08-19", "09:30:00")

    # (i) 16 entries requesting 30 s on a 3.95 s tape: end-of-data at the final elapse, never an
    # observable markout, recorded separately from engine errors and no-horizon diagnostics.
    q, t = _r5_tape(40), _r5_trades(40)
    entries = [base + 150_000_000 + k * 200_000_000 for k in range(16)]
    rep = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q,
        trades_df=t,
        symbol="NVDA",
        side="BUY",
        entry_timestamps_ns=entries,
        horizon_ns=30_000_000_000,
        include_prob_queue_sensitivity=False,
        include_latency_sensitivity=False,
    )
    assert rep["orders_evaluated"] == 16
    assert rep["passive_fills"] >= 1
    assert rep["end_of_data_orders"] == 16
    assert rep["engine_error_orders"] == 0
    assert rep["no_horizon_orders"] == 0
    assert rep["shortened_horizon_orders"] == 16
    assert rep["failing_stages"] == ["final_elapse"]
    assert rep["markout_observable"] is False
    assert rep["gate1_eligible"] is False
    assert rep["gate1_ineligible_reason"] == "end_of_data:final_elapse"
    for order in rep["order_receipts"]:
        assert (order["initial_elapse_rc"], order["order_submit_rc"]) == (0, 0)
        assert order["final_elapse_rc"] == 1
        assert order["replay_clock_end_ns"] < order["requested_horizon_end_ns"]
    assert res._evaluate_l1_gate1(rep, min_l1_fills=1, expected_side="BUY")[0] is False
    assert res.verify_gate1_fixed_horizon_eligibility(rep) == (False, "end_of_data:final_elapse")

    # (ii) Explicit PartialFillExchange exact-fill reproducer: final elapse returns 14.
    entry = base + 1_000_000_000
    q14, t14 = _r5_error14_frames(entry_ns=entry, gap1_ns=1_000_000_000, gap2_ns=2_000_000_000)
    r14 = res.evaluate_hftbacktest_queue_markout(
        q14,
        t14,
        symbol="X",
        side="BUY",
        qty=1.0,
        entry_ts_ns=entry,
        horizon_ns=4_000_000_000,
        partial_fill=True,
    )
    assert r14["exchange_model"] == "PartialFillExchange"
    assert (r14["initial_elapse_rc"], r14["order_submit_rc"], r14["final_elapse_rc"]) == (0, 0, 14)
    assert r14["failing_stage"] == "final_elapse"
    assert r14["engine_error"] is True
    assert r14["end_of_data"] is False
    assert r14["markout_observable"] is False
    assert r14["gate1_eligible"] is False
    assert r14["gate1_ineligible_reason"] == "engine_error:final_elapse"
    r14_npf = res.evaluate_hftbacktest_queue_markout(
        q14,
        t14,
        symbol="X",
        side="BUY",
        qty=1.0,
        entry_ts_ns=entry,
        horizon_ns=4_000_000_000,
        partial_fill=False,
    )
    assert r14_npf["exchange_model"] == "NoPartialFillExchange"
    assert (r14_npf["initial_elapse_rc"], r14_npf["order_submit_rc"]) == (0, 0)
    assert r14_npf["final_elapse_rc"] == 0
    assert r14_npf["gate1_eligible"] is True

    # (iii) Explicit PartialFillExchange: the same trades land while the submission waits for its
    # response, so the submission itself returns 14.
    q_sub, t_sub = _r5_error14_frames(entry_ns=entry, gap1_ns=10_000_000, gap2_ns=20_000_000)
    sub_kw: dict[str, Any] = {
        "symbol": "X",
        "side": "BUY",
        "qty": 1.0,
        "entry_ts_ns": entry,
        "horizon_ns": 2_000_000_000,
        "use_intp_order_latency": False,
        "order_entry_latency_ns": 1_000,
        "order_resp_latency_ns": 500_000_000,
    }
    r_sub = res.evaluate_hftbacktest_queue_markout(q_sub, t_sub, partial_fill=True, **sub_kw)
    assert r_sub["order_submit_rc"] == 14
    assert r_sub["failing_stage"] == "order_submission"
    assert r_sub["engine_error"] is True
    assert r_sub["passive_order_submitted"] is False
    assert r_sub["gate1_eligible"] is False
    assert r_sub["gate1_ineligible_reason"] == "engine_error:order_submission"
    r_sub_npf = res.evaluate_hftbacktest_queue_markout(q_sub, t_sub, partial_fill=False, **sub_kw)
    assert r_sub_npf["order_submit_rc"] == 0
    assert r_sub_npf["gate1_eligible"] is True

    # (v) No-horizon runs: final rc 1 is normal tape exhaustion; fills and provenance are returned
    # as end-of-tape diagnostics but never Gate-1 eligible.
    r_nh = res.evaluate_hftbacktest_queue_markout(q, t, symbol="X", side="BUY")
    assert r_nh["passive_filled"] is True
    assert r_nh["markout_horizon_ns"] is None
    assert (r_nh["initial_elapse_rc"], r_nh["order_submit_rc"], r_nh["final_elapse_rc"]) == (
        0,
        0,
        1,
    )
    assert r_nh["end_of_data"] is True
    assert r_nh["engine_error"] is False
    assert r_nh["gate1_eligible"] is False
    assert r_nh["gate1_ineligible_reason"] == "no_markout_horizon_requested"
    ev_keys = (
        *res.GATE1_ORDER_EVIDENCE_KEYS,
        *res.GATE1_ORDER_BINDING_KEYS,
        *res.GATE1_ORDER_SUBMISSION_KEYS,
        *res.GATE1_ORDER_EXECUTION_KEYS,
    )
    all_zero_nh = {k: r_nh[k] for k in ev_keys} | {"final_elapse_rc": 0}
    assert res.verify_gate1_fixed_horizon_eligibility(all_zero_nh) == (
        False,
        "no_markout_horizon_requested",
    )

    # Eligible real control at a horizon the tape can observe.
    r_ok = res.evaluate_hftbacktest_queue_markout(
        q, t, symbol="X", side="BUY", entry_ts_ns=base + 100_000_000, horizon_ns=1_000_000_000
    )
    assert r_ok["gate1_eligible"] is True
    assert r_ok["replay_clock_end_ns"] >= r_ok["requested_horizon_end_ns"]
    ok_ev = {
        k: r_ok[k]
        for k in (
            *res.GATE1_ORDER_EVIDENCE_KEYS,
            *res.GATE1_ORDER_BINDING_KEYS,
            *res.GATE1_ORDER_SUBMISSION_KEYS,
            *res.GATE1_ORDER_EXECUTION_KEYS,
        )
    }
    assert res.verify_gate1_fixed_horizon_eligibility(ok_ev) == (True, None)

    # (iv) Shortened horizon even though every call returned 0.
    short_ev = ok_ev | {"replay_clock_end_ns": ok_ev["requested_horizon_end_ns"] - 1}
    assert res.verify_gate1_fixed_horizon_eligibility(short_ev) == (False, "shortened_horizon")
    moved_ev = ok_ev | {"requested_horizon_end_ns": ok_ev["horizon_start_ts_ns"] + 1}
    assert res.verify_gate1_fixed_horizon_eligibility(moved_ev) == (
        False,
        "requested_endpoint_mismatch",
    )

    # (vi) Missing return code at any stage.
    for key, stage in (
        ("initial_elapse_rc", "initial_elapse"),
        ("order_submit_rc", "order_submission"),
        ("final_elapse_rc", "final_elapse"),
    ):
        missing = {k: v for k, v in ok_ev.items() if k != key}
        assert res.verify_gate1_fixed_horizon_eligibility(missing) == (
            False,
            f"missing_return_code:{stage}",
        )
        assert res.verify_gate1_fixed_horizon_eligibility(ok_ev | {key: None}) == (
            False,
            f"missing_return_code:{stage}",
        )
    assert res.verify_gate1_fixed_horizon_eligibility(ok_ev | {"initial_elapse_rc": 1}) == (
        False,
        "end_of_data:initial_elapse",
    )
    assert res.verify_gate1_fixed_horizon_eligibility(ok_ev | {"order_submit_rc": 1}) == (
        False,
        "engine_error:order_submission",
    )

    # (vii) Empty or one-sided/crossed book at the horizon with all calls 0 and clock at endpoint.
    for bid, ask in ((None, 116.02), (116.0, None), (0.0, 116.02), (116.05, 116.0)):
        bad_book = ok_ev | {"horizon_best_bid": bid, "horizon_best_ask": ask}
        assert res.verify_gate1_fixed_horizon_eligibility(bad_book) == (
            False,
            "invalid_horizon_book",
        )
    assert res.verify_gate1_fixed_horizon_eligibility(ok_ev | {"exchange_model": "none"}) == (
        False,
        "unknown_exchange_model",
    )


def test_r5_p1_4_viii_manifest_replay_audit_failures_reject_on_all_four_interfaces() -> None:
    """R5 P1-4 (viii): every replay-audit failure mode on a promoted receipt returns RRRR."""
    validator = jsonschema.Draft202012Validator(
        prov.load_unified_sota_backtest_manifest_v2_schema()
    )
    doc = _r5_promoted_doc()
    _r5_assert_all_four_accept(doc, validator)
    audit_path = ("legs", "primary", "SHORT", "l1", "replay_audit")
    # R7 P1-4: failure categories live on the per-order outcome records (counts are derived).
    for audit_patch, outcome_patch in (
        ({"markout_horizon_ns": None}, {}),
        ({"markout_horizon_ns": None}, {"no_horizon": True}),
        ({}, {"engine_error": True, "failing_stage": "final_elapse"}),
        ({}, {"engine_error": True, "failing_stage": "order_submission"}),
        ({}, {"end_of_data": True, "failing_stage": "final_elapse"}),
        ({}, {"missing_return_code": True}),
        ({}, {"shortened_horizon": True}),
        ({}, {"invalid_horizon_book": True}),
        ({}, {"no_horizon": True}),
        ({}, {"failing_stage": "initial_elapse"}),
        ({}, {"status": "unsubmitted"}),
        ({"set_gate1_eligible": False, "gate1_ineligible_reasons": ["shortened_horizon"]}, {}),
    ):
        mut = copy.deepcopy(doc)
        node: Any = mut
        for key in audit_path:
            node = node[key]
        node.update(audit_patch)
        node["order_outcomes"][0].update(outcome_patch)
        _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
    mut = copy.deepcopy(doc)
    mut["legs"]["primary"]["LONG"]["l1"]["exchange_model"] = "SomeOtherExchange"
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)


def test_r5_p1_1_int96_year_2600_blocked_before_catalog_open(tmp_path: Path) -> None:
    """R5 P1-1: INT96 year-2600 ts_event/ts_init can never alias to 2015 and open the catalog."""
    from unittest.mock import patch

    import pyarrow as pa
    import pyarrow.parquet as pq
    from scripts import run_h110_prewall_study as h110_mod
    from scripts.run_sim_backtest_tearsheet_suite import populate_nautilus_parquet_catalog

    cat = tmp_path / "cat_int96"
    populate_nautilus_parquet_catalog(_build_prewall_bars_df("NVDA", 10), cat, clear_existing=True)
    parq = next((cat / "data" / "bars").glob("*/*.parquet"))
    base_table = pq.read_table(parq)
    n_rows = base_table.num_rows
    dt_ok = datetime(2026, 8, 19, 13, 30, 0, tzinfo=UTC)
    dt_2600 = datetime(2600, 1, 1, 0, 0, 0, tzinfo=UTC)

    def _write(ev_last: datetime, init_last: datetime) -> None:
        table = base_table.set_column(
            base_table.schema.get_field_index("ts_event"),
            "ts_event",
            pa.array([dt_ok] * (n_rows - 1) + [ev_last], type=pa.timestamp("us", tz="UTC")),
        ).set_column(
            base_table.schema.get_field_index("ts_init"),
            "ts_init",
            pa.array([dt_ok] * (n_rows - 1) + [init_last], type=pa.timestamp("us", tz="UTC")),
        )
        pq.write_table(table, parq, use_deprecated_int96_timestamps=True)
        meta = pq.ParquetFile(parq).metadata.schema
        phys = {meta.column(i).name: meta.column(i).physical_type for i in range(len(meta))}
        assert phys["ts_event"] == "INT96"
        assert phys["ts_init"] == "INT96"

    for ev_last, init_last in ((dt_ok, dt_2600), (dt_2600, dt_ok)):
        _write(ev_last, init_last)
        # Arrow's default INT96 decoder wraps the year-2600 value into 2015.
        wrapped = pq.read_table(parq).column("ts_init" if init_last == dt_2600 else "ts_event")
        assert wrapped[-1].as_py().year == 2015
        counts = {"catalog": 0, "signals": 0}

        def _open_cat(*_a: Any, _c: dict[str, int] = counts, **_kw: Any) -> Any:
            _c["catalog"] += 1
            raise AssertionError("ParquetDataCatalog MUST NOT open on INT96 year-2600")

        def _sig(*_a: Any, _c: dict[str, int] = counts, **_kw: Any) -> Any:
            _c["signals"] += 1
            raise AssertionError("Signals MUST NOT run on INT96 year-2600")

        with (
            patch.object(h110_mod, "ParquetDataCatalog", side_effect=_open_cat),
            patch.object(h110_mod, "build_causal_multi_session_signals", side_effect=_sig),
            pytest.raises(disc.PreWallViolationError),
        ):
            h110_mod._run_catalog_payoff_asymmetry_ab(cat, tearsheet_path=None, dry_run=False)
        assert counts == {"catalog": 0, "signals": 0}

    # Pre-wall INT96 control passes the precheck and reaches the catalog sentinel.
    _write(dt_ok, dt_ok)
    control = {"catalog": 0}

    def _sentinel(*_a: Any, _c: dict[str, int] = control, **_kw: Any) -> Any:
        _c["catalog"] += 1
        raise RuntimeError("catalog sentinel reached")

    with (
        patch.object(h110_mod, "ParquetDataCatalog", side_effect=_sentinel),
        pytest.raises(RuntimeError, match="catalog sentinel reached"),
    ):
        h110_mod._run_catalog_payoff_asymmetry_ab(cat, tearsheet_path=None, dry_run=False)
    assert control == {"catalog": 1}


def test_r5_p1_2_h110_combined_requires_distinct_valid_buy_and_sell_receipts() -> None:
    """R5 P1-2: side-less or single-side 16-fill receipts never pass as COMBINED in H110."""
    long_ret = _strong_returns(511, 64)
    rng = np.random.default_rng(512)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_ret.copy()
    buy, sell = _eligible_l1_receipt("BUY"), _eligible_l1_receipt("SELL")

    def _g1(info: dict[str, Any], direction: Any = "COMBINED") -> bool:
        out = h110_eval_leg_six_gates(
            returns_1x=long_ret,
            returns_2x=long_ret - 0.0004,
            l1_gate_info=info,
            n_trials_total=8,
            trial_returns=trials,
            leg_direction=direction,
        )
        return bool(out["gates"]["gate_1_l1_queue_markout"])

    flags = {"constituent_gate_1_passed": {"LONG": True, "SHORT": True}, "gate_1_passed": True}
    sideless = {k: v for k, v in buy.items() if k != "side"} | flags
    assert _g1(sideless) is False
    assert _g1(sideless, None) is False
    assert _g1(buy | {"side": "COMBINED"} | flags) is False
    assert _g1(buy | flags) is False

    good = _combined_receipt(buy, sell)
    assert _g1(good) is True
    assert _g1(good, None) is True
    bad_cases = [
        _combined_receipt(buy, buy),
        _combined_receipt(sell, sell),
        _combined_receipt(buy, _eligible_l1_receipt("SELL", fills=8)),
        _combined_receipt(buy, {k: v for k, v in sell.items() if k != "side"}),
        _combined_receipt(buy, sell | {"order_receipts": sell["order_receipts"][:-1]}),
        good | {"passive_fills": 33, "passive_filled": 33},
        good | {"events_replayed": good["events_replayed"] + 1},
        good | {"passive_orders_submitted": 31},
        good | {"constituent_gate_1_passed": {"LONG": True, "SHORT": False}},
        good | {"side": "BUY"},
        {k: v for k, v in good.items() if k != "constituents"},
    ]
    for bad in bad_cases:
        assert _g1(bad) is False
    # A valid COMBINED receipt can never certify a directional leg.
    assert _g1(good, "LONG") is False


def test_r5_p1_3_public_falsifiers_enforce_promotion_floor_direction_and_horizon() -> None:
    """R5 P1-3: diagnostic min_l1_fills never promotes below 16, side-less or no-horizon L1."""
    long_r = _strong_returns(531, 64)
    bt = SimpleNamespace(trade_returns=long_r.tolist(), total_return_pct=8.5)
    prewall_ns = conv.PREWALL_CUTOFF_UTC_NS - 3_600_000_000_000
    resolution = conv.resolve_two_stage_auto_leverage(
        conv.ConvictionSignalInput.model_validate(
            {
                "symbol": "NVDA",
                "exchange": "NASDAQ",
                "as_of_ns": prewall_ns,
                "sec_accepted_ns": prewall_ns - 600_000_000_000,
                "prewall_cutoff_date": "2026-10-15",
                "enforce_prewall": True,
                "research_conviction_score": Decimal("88.00"),
                "thesis_horizon": "LONG_TERM_COMPOUNDER",
                "side": "LONG",
                "realized_vol_annual": Decimal("0.35"),
                "target_vol_annual": Decimal("0.30"),
                "macro_regime": 1,
                "crash_detected": False,
                "etb_available": True,
                "session": "RTH",
                "natr_pct": Decimal("0.015"),
                "entry_price": Decimal("125.00"),
                "equity_usd": Decimal("100000"),
                "hold_days_estimate": 5,
            }
        )
    )

    def _run(l1: dict[str, Any], min_fills: int) -> tuple[dict[str, Any], dict[str, Any]]:
        six = res.evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=10,
            pbo=0.10,
            min_l1_fills=min_fills,
            precomputed_bt_1x=bt,
            precomputed_bt_2x=bt,
            precomputed_l1_markout=l1,
        )
        lev = res.evaluate_levered_conviction_falsification(
            unlevered_trade_returns=long_r.tolist(),
            resolution=resolution,
            n_trials_total=10,
            pbo=0.10,
            min_l1_fills=min_fills,
            precomputed_l1_markout=l1,
        )
        return six, lev

    six_ok, lev_ok = _run(_eligible_l1_receipt("BUY"), 16)
    assert six_ok["verdict"] == "PROMOTE"
    assert lev_ok["promoted_1x_and_2x"] is True

    one_fill = _eligible_l1_receipt("BUY", fills=1)
    six_1, lev_1 = _run(one_fill, 1)
    assert six_1["gates"]["1_hftbacktest_l1_markout"] is True  # diagnostic threshold preserved
    assert six_1["gate1_promotion_ineligible_reason"] == "gate1_promotion_fill_floor"
    assert six_1["verdict"] == "DISCARD"
    assert six_1["promoted"] is False
    assert lev_1["gate1_l1_markout_passed"] is True
    assert lev_1["promoted_1x_and_2x"] is False

    sideless = {k: v for k, v in _eligible_l1_receipt("BUY").items() if k != "side"}
    six_s, lev_s = _run(sideless, 1)
    assert six_s["verdict"] == "DISCARD"
    assert six_s["gate1_promotion_ineligible_reason"] == "gate1_directional_lineage"
    assert lev_s["promoted_1x_and_2x"] is False

    no_horizon = _eligible_l1_receipt("BUY")
    no_horizon["markout_horizon_ns"] = None
    for order in no_horizon["order_receipts"]:
        order["markout_horizon_ns"] = None
    six_nh, lev_nh = _run(no_horizon, 16)
    assert six_nh["verdict"] == "DISCARD"
    assert six_nh["gate1_promotion_ineligible_reason"] == "no_markout_horizon_requested"
    assert lev_nh["promoted_1x_and_2x"] is False

    # Fallback no-horizon replay inside the falsifier is an end-of-tape diagnostic only.
    q, t = _r5_tape(420), _r5_trades(420)
    six_fb = res.evaluate_six_gate_falsification(
        bars_df=pl.DataFrame({"symbol": ["NVDA"]}),
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.10,
        min_l1_fills=1,
        precomputed_bt_1x=bt,
        precomputed_bt_2x=bt,
        l1_quotes_df=q,
        l1_trades_df=t,
    )
    assert six_fb["l1_markout"]["gate1_ineligible_reason"] == "no_markout_horizon_requested"
    assert six_fb["promoted"] is False

    # Early-second public API: the same rules per leg.
    rep_es = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_r,
        short_returns_1x=_strong_returns(532, 64),
        n_trials_total=10,
        pbo=0.10,
        min_l1_fills=1,
        precomputed_l1_markout_by_leg={"LONG": one_fill, "SHORT": _eligible_l1_receipt("SELL")},
    )
    assert rep_es["gate1_promotion_eligible_by_leg"]["LONG"] is False
    assert rep_es["promoted"] is False


def test_r5_p1_5_raw_markout_below_floor_fails_gate1_without_rounding() -> None:
    """R5 P1-5: a raw -20.0020002 bps markout fails Gate 1 even though it displays as -20.0."""
    base = _et_ns("2026-08-19", "09:30:00")
    quotes = pl.DataFrame(
        [
            {
                "t_ns": base + i * 100_000_000,
                "bp": 99.99 if i < 20 else 99.78,
                "bs": 5.0,
                "ap": 100.01 if i < 20 else 99.80,
                "as": 5.0,
            }
            for i in range(60)
        ]
    )
    trades = pl.DataFrame([{"t_ns": base + 1_500_000_000, "p": 99.99, "s": 50.0}])
    r = res.evaluate_hftbacktest_queue_markout(
        quotes,
        trades,
        symbol="X",
        side="BUY",
        entry_ts_ns=base + 1_000_000_000,
        horizon_ns=3_000_000_000,
        partial_fill=False,
    )
    assert r["passive_filled"] is True
    assert r["gate1_eligible"] is True
    expected = ((99.79 - 99.99) / 99.99) * 1e4
    assert r["markout_bps"] == pytest.approx(expected, abs=1e-9)
    assert r["markout_bps"] < -20.0
    assert r["markout_bps_display"] == -20.0

    raw = _eligible_l1_receipt("BUY", markout_bps=float(r["markout_bps"]))
    assert res._evaluate_l1_gate1(raw, min_l1_fills=16, expected_side="BUY")[0] is False
    validator = jsonschema.Draft202012Validator(
        prov.load_unified_sota_backtest_manifest_v2_schema()
    )
    doc = _r5_promoted_doc()
    for key in ("markout_bps", "mean_markout_bps"):
        mut = copy.deepcopy(doc)
        mut["legs"]["primary"]["LONG"]["l1"][key] = -20.0020002
        _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)


def test_r5_manifest_p1_6_to_p1_9_nb1_and_p2_1_four_interface_matrix() -> None:
    """R5 P1-6..P1-9, NB-1, P2-1: Draft 2020-12 agrees with Pydantic and the public verifier."""
    validator = jsonschema.Draft202012Validator(
        prov.load_unified_sota_backtest_manifest_v2_schema()
    )
    doc = _r5_promoted_doc()
    _r5_assert_all_four_accept(doc, validator)
    legs = ("legs", "primary")

    def _mut(fn: Any) -> dict[str, Any]:
        m = copy.deepcopy(doc)
        fn(m["legs"]["primary"], m)
        return _r5_reseal(m)

    cases: list[tuple[str, Any]] = [
        # P1-6: counts are stored once (no COMBINED receipt, no wrapper fill duplicate).
        (
            "combined_receipt_present",
            lambda lg, _m: lg["COMBINED"].__setitem__("l1", copy.deepcopy(lg["LONG"]["l1"])),
        ),
        (
            "wrapper_fill_duplicate",
            lambda lg, _m: lg["SHORT"]["gate1_wrapper"].__setitem__("passive_fills", 17),
        ),
        (
            "combined_gate1_without_both",
            lambda lg, _m: (
                lg["SHORT"]["gates"].update({"gate1": False, "all_passed": False}),
                lg["SHORT"]["gate1_wrapper"].update({"passed": False, "fail_closed_reason": "x"}),
                lg["SHORT"].__setitem__("promotion_eligible", False),
            ),
        ),
        # P1-7: passing wrapper with a failure reason, zero coverage, placeholder provenance.
        (
            "passing_wrapper_reason",
            lambda lg, _m: lg["SHORT"]["gate1_wrapper"].__setitem__(
                "fail_closed_reason", "missing_l1_evidence"
            ),
        ),
        ("zero_coverage", lambda lg, _m: lg["SHORT"]["l1"].__setitem__("coverage_ratio", 0.0)),
        *[
            (f"none_{fld}", lambda lg, _m, f=fld: lg["SHORT"]["l1"].__setitem__(f, "none"))
            for fld in (
                "engine",
                "engine_version",
                "queue_model",
                "exchange_model",
                "latency_model",
            )
        ],
        # P1-8: one split cannot complete 21 OOS paths (also with gate3 False).
        ("cpcv_1_split_21_paths", lambda lg, _m: lg["SHORT"]["cpcv"].update(observed_splits=1)),
        (
            "cpcv_1_split_21_paths_gate3_false",
            lambda lg, _m: (
                lg["SHORT"]["cpcv"].update(observed_splits=1),
                lg["SHORT"]["gates"].update({"gate3": False, "all_passed": False}),
                lg["SHORT"].__setitem__("promotion_eligible", False),
            ),
        ),
        # P1-9: membership stored once; promoted cells must be members at both costs; ordering.
        (
            "promoted_not_member_2x",
            lambda lg, _m: lg["SHORT"].__setitem__("joint_spa_member_2x", False),
        ),
        (
            "legacy_cell_ids",
            lambda _lg, m: m["joint_spa"]["2x"].__setitem__("cell_ids", ["other:LONG"]),
        ),
        ("legacy_n_models", lambda _lg, m: m["joint_spa"]["1x"].__setitem__("spa_n_models", 50)),
        (
            "reversed_order",
            lambda _lg, m: m["joint_spa"]["1x"].update(
                spa_p_upper=0.01, spa_p_upper_minus_consistent=-0.01
            ),
        ),
        (
            "reversed_order_lower",
            lambda _lg, m: m["joint_spa"]["2x"].__setitem__("spa_p_consistent_minus_lower", -0.02),
        ),
        ("upper_at_alpha", lambda _lg, m: m["joint_spa"]["2x"].__setitem__("spa_p_upper", 0.05)),
        (
            "partial_null_pvalues",
            lambda _lg, m: m["joint_spa"]["1x"].__setitem__("spa_p_consistent_minus_lower", None),
        ),
        # NB-1: promoted legs must score every trigger.
        (
            "not_all_triggers",
            lambda lg, _m: lg["SHORT"].__setitem__("all_triggers_scored", False),
        ),
        ("empty_triggers", lambda lg, _m: lg["SHORT"].__setitem__("by_trigger_timeframe", {})),
        (
            "zero_trigger_count",
            lambda lg, _m: lg["COMBINED"]["by_trigger_timeframe"].__setitem__("5m", 0),
        ),
        # P2-1: contradictory stricter policies.
        ("min_21_not_policy", lambda _lg, m: m["thresholds"].__setitem__("gate1_min_l1_fills", 21)),
        (
            "min_24_with_20_fills",
            lambda lg, m: (
                m["thresholds"].__setitem__("gate1_min_l1_fills", 24),
                *[lg[d]["gate1_wrapper"].__setitem__("min_l1_fills", 24) for d in lg],
            ),
        ),
        (
            "wrapper_min_mismatch",
            lambda lg, _m: lg["LONG"]["gate1_wrapper"].__setitem__("min_l1_fills", 20),
        ),
        ("alpha_not_policy", lambda _lg, m: m["thresholds"].__setitem__("spa_alpha", 0.03)),
    ]
    for label, fn in cases:
        try:
            _assert_all_four_manifest_interfaces_reject(_mut(fn), validator)
        except BaseException as exc:  # pragma: no cover - diagnostic label
            raise AssertionError(f"R5 case {label!r} was not rejected on all four") from exc
    del legs

    # P2-1 positive controls: stricter consistent policies are representable.
    strict = _r5_promoted_doc(
        l1_buy=_eligible_l1_receipt("BUY", fills=20), l1_sell=_eligible_l1_receipt("SELL", fills=20)
    )
    strict["thresholds"]["gate1_min_l1_fills"] = 20
    for d in ("LONG", "SHORT", "COMBINED"):
        strict["legs"]["primary"][d]["gate1_wrapper"]["min_l1_fills"] = 20
    _r5_assert_all_four_accept(strict, validator)
    alpha = copy.deepcopy(strict)
    alpha["thresholds"]["spa_alpha"] = 0.02
    max_p = max(
        float(alpha["legs"]["primary"][d][f]["spa_p_upper"])
        for d in ("LONG", "SHORT", "COMBINED")
        for f in ("falsification_1x", "falsification_2x")
    )
    assert max_p < 0.02
    _r5_assert_all_four_accept(alpha, validator)
    contra = copy.deepcopy(alpha)
    contra["legs"]["primary"]["LONG"]["falsification_2x"]["spa_p_upper"] = 0.03
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(contra), validator)
    contra_j = copy.deepcopy(alpha)
    contra_j["joint_spa"]["1x"]["spa_p_upper"] = 0.03
    contra_j["joint_spa"]["1x"]["spa_p_upper_minus_consistent"] = 0.0
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(contra_j), validator)
    min21 = copy.deepcopy(strict)
    min21["thresholds"]["gate1_min_l1_fills"] = 21
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(min21), validator)

    # Derived panel: distinct cells and model count come from leg membership.
    model = prov.validate_unified_sota_backtest_manifest_v2(doc, verify_manifest_sha256=True)
    assert model.joint_spa_cell_ids("1x") == [
        "primary:LONG",
        "primary:SHORT",
        "primary:COMBINED",
    ]
    assert model.joint_spa_n_models("2x") == 3
    blk = model.joint_spa.cost_1x
    assert blk.spa_p_lower is not None and blk.spa_p_consistent is not None
    assert blk.spa_p_lower <= blk.spa_p_consistent <= float(blk.spa_p_upper or 0.0)
    long_l1, short_l1 = model.legs["primary"].LONG.l1, model.legs["primary"].SHORT.l1
    assert long_l1 is not None and short_l1 is not None
    assert model.legs["primary"].combined_passive_fills == (
        long_l1.passive_fills + short_l1.passive_fills
    )


@pytest.mark.parametrize("k_trials", [257, 1764, 3794])
def test_r5_p1_10_cumulative_k_above_256_promoted_and_failure_receipts(k_trials: int) -> None:
    """R5 P1-10: K=257/1764/3794 manifests validate with the exact HLZ hurdle everywhere."""
    validator = jsonschema.Draft202012Validator(
        prov.load_unified_sota_backtest_manifest_v2_schema()
    )
    promoted = _r5_promoted_doc(n_trials=k_trials)
    assert promoted["n_trials_cumulative"] == k_trials
    assert promoted["thresholds"]["hlz_t_hurdle"] == res.hlz_t_hurdle(k_trials)
    _r5_assert_all_four_accept(promoted, validator)
    failing = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=True, n_trials=k_trials)
    )
    assert failing["promotion_eligible"] is False
    _r5_assert_all_four_accept(failing, validator)
    # A hurdle outside the K >= 257 bracket is rejected everywhere.
    low = copy.deepcopy(promoted)
    low["thresholds"]["hlz_t_hurdle"] = res.hlz_t_hurdle(256)
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(low), validator)
    # Inside the bracket the exact per-K binding is enforced by Pydantic and the public verifier.
    near = copy.deepcopy(promoted)
    near["thresholds"]["hlz_t_hurdle"] = res.hlz_t_hurdle(k_trials + 1)
    _r5_reseal(near)
    with pytest.raises((ValidationError, ValueError)):
        prov.UnifiedSotaBacktestManifestV2.model_validate(near)
    with pytest.raises((ValidationError, ValueError)):
        prov.validate_unified_sota_backtest_manifest_v2(near, verify_manifest_sha256=True)


def test_r5_p1_10_dagster_asset_records_k_1764_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R5 P1-10: the Dagster asset records a cumulative K=1764 ledger instead of raising."""
    from tier0_sota.definitions import unified_sota_backtest_manifest

    ledger = tmp_path / "manifests" / prov.DEFAULT_TRIAL_LEDGER_FILENAME
    ledger.parent.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps({"cumulative_K_after": 1764}) + "\n", encoding="utf-8")
    monkeypatch.setenv("TIER0_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("TIER0_DAGSTER_OFFLINE", "1")
    unified_sota_backtest_manifest()
    doc = json.loads(
        (tmp_path / "manifests" / "unified_sota_backtest_manifest.json").read_text("utf-8")
    )
    assert doc["n_trials_cumulative"] == 1764
    assert doc["thresholds"]["hlz_t_hurdle"] == res.hlz_t_hurdle(1764)
    jsonschema.Draft202012Validator(prov.load_unified_sota_backtest_manifest_v2_schema()).validate(
        doc
    )
    prov.validate_unified_sota_backtest_manifest_v2(doc, verify_manifest_sha256=True)


def test_r5_default_exchange_models_recorded_in_results() -> None:
    """Exchange model is recorded on every single-order and aggregate result."""
    base = _et_ns("2026-08-19", "09:30:00")
    q, t = _r5_tape(420), _r5_trades(420)
    single = res.evaluate_hftbacktest_queue_markout(
        q, t, symbol="X", side="BUY", entry_ts_ns=base + 100_000_000, horizon_ns=1_000_000_000
    )
    multi = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q,
        trades_df=t,
        symbol="X",
        side="BUY",
        horizon_ns=1_000_000_000,
        include_prob_queue_sensitivity=False,
        include_latency_sensitivity=False,
    )
    assert single["exchange_model"] in res.HFTBACKTEST_EXCHANGE_MODELS
    assert multi["exchange_model"] in res.HFTBACKTEST_EXCHANGE_MODELS
    assert {o["exchange_model"] for o in multi["order_receipts"]} == {multi["exchange_model"]}
    assert multi["gate1_eligible"] is True


def test_r5_item223_pit_truncated_tape_single_order_contract_and_set_verdict() -> None:
    """PR #246 caller contract: entry + horizon == last exchange ts, local = exch + 50 us."""
    base = _et_ns("2026-08-19", "09:30:00")
    entry, horizon = base + 1_000_000_000, 2_000_000_000
    label_end = entry + horizon
    quotes = pl.DataFrame(
        [
            {"t_ns": base + i * 100_000_000, "bp": 116.0, "bs": 500.0, "ap": 116.02, "as": 500.0}
            for i in range(31)
        ]
    )
    trades = pl.DataFrame(
        [{"t_ns": base + (2 * i + 1) * 50_000_000, "p": 116.0, "s": 1000.0} for i in range(30)]
        + [{"t_ns": label_end, "p": 116.0, "s": 10.0}]
    )
    assert quotes["t_ns"].to_list()[-1] == label_end == trades["t_ns"].to_list()[-1]
    results = []
    for pf in (True, False):
        r = res.evaluate_hftbacktest_queue_markout(
            quotes,
            trades,
            symbol="NVDA",
            side="BUY",
            entry_ts_ns=entry,
            horizon_ns=horizon,
            partial_fill=pf,
        )
        assert (r["initial_elapse_rc"], r["order_submit_rc"], r["final_elapse_rc"]) == (0, 0, 0)
        assert r["requested_horizon_end_ns"] == label_end
        assert type(r["requested_horizon_end_ns"]) is int
        assert r["replay_clock_end_ns"] == label_end
        assert r["clock_after_initial_elapse_ns"] <= entry
        assert entry <= r["clock_after_order_submit_ns"] < label_end
        assert res.verify_gate1_fixed_horizon_eligibility(r) == (True, None)
        for key in ("passive_order_submitted", "partially_filled", "passive_filled"):
            assert type(r[key]) is bool
        assert type(r["gate1_eligible"]) is bool
        for key in res.GATE1_ORDER_EVIDENCE_KEYS:
            assert type(r[key]) in (int, float, str), key
        results.append(r)

    # Set verdict over per-order results: every order (filled or unfilled) must be eligible.
    assert res.verify_gate1_fixed_horizon_eligibility(results[1:]) == (True, None)
    unfilled_bad = results[1] | {"passive_filled": False, "final_elapse_rc": 1}
    assert res.verify_gate1_fixed_horizon_eligibility([results[1], unfilled_bad]) == (
        False,
        "end_of_data:final_elapse",
    )
    assert res.verify_gate1_fixed_horizon_eligibility(results) == (
        False,
        "order_exchange_model_mismatch",
    )
    assert res.verify_gate1_fixed_horizon_eligibility([]) == (False, "missing_replay_evidence")
    assert res.verify_gate1_fixed_horizon_eligibility([{}]) == (False, "missing_replay_evidence")

    # Early return (entry outside the tape, before any engine call) is never eligible.
    for bad_entry in (base - 1, label_end + res.FEED_LATENCY_NS):
        r_out = res.evaluate_hftbacktest_queue_markout(
            quotes, trades, symbol="NVDA", side="BUY", entry_ts_ns=bad_entry, horizon_ns=horizon
        )
        assert r_out["markout_bps"] is None
        assert res.verify_gate1_fixed_horizon_eligibility(r_out) == (False, "entry_outside_tape")

    # Closed, importable reason vocabulary; every reason produced above belongs to it.
    assert set(res.GATE1_INELIGIBLE_REASONS) >= {
        "entry_outside_tape",
        "end_of_data:final_elapse",
        "order_exchange_model_mismatch",
        "missing_replay_evidence",
        "no_markout_horizon_requested",
        "shortened_horizon",
        "invalid_horizon_book",
    }
    assert len(set(res.GATE1_INELIGIBLE_REASONS)) == len(res.GATE1_INELIGIBLE_REASONS)


def test_r5_adr0016_no_partial_fill_exchange_default_and_explicit_override() -> None:
    """ADR-0016: both replay APIs default to NoPartialFillExchange; explicit override stays."""
    base = _et_ns("2026-08-19", "09:30:00")
    q, t = _r5_tape(420), _r5_trades(420)
    single = res.evaluate_hftbacktest_queue_markout(
        q, t, symbol="X", side="BUY", entry_ts_ns=base + 100_000_000, horizon_ns=1_000_000_000
    )
    assert single["exchange_model"] == "NoPartialFillExchange"
    multi = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q,
        trades_df=t,
        symbol="X",
        side="BUY",
        horizon_ns=1_000_000_000,
        include_prob_queue_sensitivity=False,
        include_latency_sensitivity=False,
    )
    assert multi["exchange_model"] == "NoPartialFillExchange"
    assert {o["exchange_model"] for o in multi["order_receipts"]} == {"NoPartialFillExchange"}
    slices = res.evaluate_hftbacktest_multi_order_markout(
        slices=[("X", q, t)], side="BUY", include_latency_sensitivity=False
    )
    assert slices["exchange_model"] == "NoPartialFillExchange"
    assert slices["prob_queue_sensitivity"]["exchange_model"] == "NoPartialFillExchange"

    # Explicit large-order override: a 100,000-lot BUY against 1,000-lot prints partially fills
    # under PartialFillExchange and records it; the default never partially fills.
    big_kw: dict[str, Any] = {
        "symbol": "X",
        "side": "BUY",
        "qty": 100_000.0,
        "entry_ts_ns": base + 100_000_000,
        "horizon_ns": 1_000_000_000,
    }
    part = res.evaluate_hftbacktest_queue_markout(q, t, partial_fill=True, **big_kw)
    assert part["exchange_model"] == "PartialFillExchange"
    assert part["partially_filled"] is True
    assert 0.0 < part["fill_ratio"] < 1.0
    no_part = res.evaluate_hftbacktest_queue_markout(q, t, **big_kw)
    assert no_part["exchange_model"] == "NoPartialFillExchange"
    assert no_part["partially_filled"] is False
    multi_part = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q,
        trades_df=t,
        symbol="X",
        side="BUY",
        qty=100_000.0,
        horizon_ns=1_000_000_000,
        partial_fill=True,
        include_prob_queue_sensitivity=False,
        include_latency_sensitivity=False,
    )
    assert multi_part["exchange_model"] == "PartialFillExchange"
    assert multi_part["partial_fills"] >= 1


# ---------------------------------------------------------------------------------------------
# R6: Sentinel R5 F1-F9 (P1) and F10 (P2) paired adversarial / genuine-positive controls.
# ---------------------------------------------------------------------------------------------


def _r6_replace_audit(doc: dict[str, Any], direction: str, receipt: dict[str, Any]) -> dict:
    mut = copy.deepcopy(doc)
    mut["legs"]["primary"][direction]["l1"]["replay_audit"] = prov.build_l1_replay_audit_v2(receipt)
    return _r5_reseal(mut)


def _set_wire_fills(l1: dict[str, Any], fills: int) -> None:
    """R7 P1-4: the wire fill count is the number of `filled` per-order outcome records."""
    for i, outcome in enumerate(l1["replay_audit"]["order_outcomes"]):
        outcome["status"] = "filled" if i < fills else "submitted_unfilled"


def test_r6_f1_nested_order_direction_binds_aggregate_and_leg() -> None:
    """F1: a BUY study relabelled SELL never certifies SHORT/COMBINED anywhere."""
    long_ret = _strong_returns(611, 64)
    rng = np.random.default_rng(612)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_ret.copy()
    buy, sell = _eligible_l1_receipt("BUY", fills=20), _eligible_l1_receipt("SELL", fills=20)
    relabelled: dict[str, Any] = {**copy.deepcopy(buy), "side": "SELL"}
    assert all(o["side"] == "BUY" for o in relabelled["order_receipts"])
    assert res.verify_gate1_fixed_horizon_eligibility(sell) == (True, None)
    assert res.verify_gate1_fixed_horizon_eligibility(relabelled) == (
        False,
        "missing_replay_evidence",
    )
    sideless_order = copy.deepcopy(sell)
    del sideless_order["order_receipts"][3]["side"]
    assert res.verify_gate1_fixed_horizon_eligibility(sideless_order)[0] is False

    def _h110(info: dict[str, Any], direction: Any) -> bool:
        out = h110_eval_leg_six_gates(
            returns_1x=long_ret,
            returns_2x=long_ret - 0.0004,
            l1_gate_info=info | {"gate_1_passed": True},
            n_trials_total=8,
            trial_returns=trials,
            leg_direction=direction,
        )
        return bool(out["gates"]["gate_1_l1_queue_markout"])

    assert _h110(sell, "SHORT") is True
    assert _h110(relabelled, "SHORT") is False
    assert _h110(_combined_receipt(buy, sell), "COMBINED") is True
    assert _h110(_combined_receipt(buy, relabelled), "COMBINED") is False

    def _es(short_l1: dict[str, Any]) -> dict[str, Any]:
        return res.evaluate_early_second_six_gate_falsification(
            long_returns_1x=long_ret,
            short_returns_1x=_strong_returns(613, 64),
            n_trials_total=8,
            trial_returns=trials,
            precomputed_l1_markout_by_leg={"LONG": buy, "SHORT": short_l1},
        )

    assert _es(sell)["gate1_promotion_eligible_by_leg"]["SHORT"] is True
    rep_bad = _es(relabelled)
    assert rep_bad["gate1_promotion_eligible_by_leg"]["SHORT"] is False
    assert rep_bad["promoted"] is False

    validator = _r5_validator()
    doc = _r5_promoted_doc(l1_buy=buy, l1_sell=sell)
    _r5_assert_all_four_accept(doc, validator)
    _assert_all_four_manifest_interfaces_reject(
        _r6_replace_audit(doc, "SHORT", relabelled), validator
    )
    payload = _build_full_manifest_v2_payload(window="FIT", l1_buy=buy, l1_sell=relabelled)
    assert payload["legs"]["primary"]["SHORT"]["gates"]["gate1"] is False
    assert payload["promotion_eligible"] is False


def test_r6_f2_single_order_receipt_cannot_claim_more_than_one_fill() -> None:
    """F2: one genuine Rust fill relabelled as 16 fills never satisfies the promotion floor."""
    base = _et_ns("2026-08-19", "09:30:00")
    q, t = _r5_tape(420), _r5_trades(420)
    one = res.evaluate_hftbacktest_queue_markout(
        q, t, symbol="NVDA", side="BUY", entry_ts_ns=base + 100_000_000, horizon_ns=10**9
    )
    assert one["passive_fills"] == 1
    assert res.verify_gate1_fixed_horizon_eligibility(one) == (True, None)
    forged = one | {"passive_fills": 16}
    assert res.verify_gate1_fixed_horizon_eligibility(forged) == (
        False,
        "order_receipt_fill_mismatch",
    )
    assert res.verify_gate1_fixed_horizon_eligibility([one, forged])[0] is False
    assert res._evaluate_l1_gate1(forged, min_l1_fills=16, expected_side="BUY")[0] is False
    bt = SimpleNamespace(trade_returns=_strong_returns(621, 64).tolist(), total_return_pct=8.5)

    def _six(l1: dict[str, Any]) -> dict[str, Any]:
        return res.evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=10,
            pbo=0.10,
            precomputed_bt_1x=bt,
            precomputed_bt_2x=bt,
            precomputed_l1_markout=l1,
        )

    assert _six(forged)["verdict"] == "DISCARD"
    assert _six(one)["verdict"] == "DISCARD"
    assert _six(_eligible_l1_receipt("BUY", fills=16))["verdict"] == "PROMOTE"
    short_seq = _eligible_l1_receipt("BUY", fills=16)
    short_seq["order_receipts"] = short_seq["order_receipts"][:1]
    short_seq["orders_evaluated"] = 1
    assert res._evaluate_l1_gate1(short_seq, min_l1_fills=16, expected_side="BUY")[0] is False


def test_r6_f3_horizon_origin_and_post_endpoint_book_fail_closed() -> None:
    """F3: a later quote never qualifies a 1 ns label; shifted origins are rejected."""
    base = _et_ns("2026-08-19", "09:30:00")
    entry = base + 1_000_000_000
    q = _r5_tape(31)
    q_jump = pl.concat(
        [
            q,
            pl.DataFrame(
                [{"t_ns": entry + 20_000, "bp": 119.0, "bs": 500.0, "ap": 119.02, "as": 500.0}]
            ),
        ]
    )
    t = _r5_trades(31)
    for pf in (False, True):
        late = res.evaluate_hftbacktest_queue_markout(
            q_jump, t, symbol="NVDA", side="BUY", entry_ts_ns=entry, horizon_ns=1, partial_fill=pf
        )
        assert late["requested_horizon_end_ns"] == entry + 1
        assert late["clock_after_order_submit_ns"] > late["requested_horizon_end_ns"]
        assert late["gate1_eligible"] is False
        assert late["gate1_ineligible_reason"] == "requested_endpoint_mismatch"
        assert late["markout_bps"] is None
    good = res.evaluate_hftbacktest_queue_markout(
        q, t, symbol="NVDA", side="BUY", entry_ts_ns=entry, horizon_ns=10**9
    )
    assert res.verify_gate1_fixed_horizon_eligibility(good) == (True, None)
    shifted = good | {
        k: good[k] - 1_000
        for k in ("horizon_start_ts_ns", "requested_horizon_end_ns", "replay_clock_end_ns")
    }
    for x in (shifted, [shifted], [good, shifted]):
        assert res.verify_gate1_fixed_horizon_eligibility(x) == (
            False,
            "requested_endpoint_mismatch",
        )
    no_ack = {k: v for k, v in good.items() if k != "clock_after_order_submit_ns"}
    assert res.verify_gate1_fixed_horizon_eligibility(no_ack) == (False, "missing_replay_clock")


def test_r6_f4_multi_order_replays_every_requested_entry() -> None:
    """F4: explicit entries are replayed 1-to-1; out-of-tape/empty requests never promote."""
    base = _et_ns("2026-08-19", "09:30:00")
    q, t = _r5_tape(420), _r5_trades(420)
    valid = [base + 150_000_000 + k * 1_500_000_000 for k in range(20)]
    kw: dict[str, Any] = {
        "quotes_df": q,
        "trades_df": t,
        "symbol": "NVDA",
        "side": "BUY",
        "horizon_ns": 10**9,
        "include_prob_queue_sensitivity": False,
        "include_latency_sensitivity": False,
    }
    ok = res.evaluate_hftbacktest_multi_order_markout(entry_timestamps_ns=valid, **kw)
    assert (ok["orders_evaluated"], ok["passive_fills"], ok["gate1_eligible"]) == (20, 20, True)
    assert [o["entry_ts_ns"] for o in ok["order_receipts"]] == valid
    outside = base + 3_600_000_000_000
    plus = res.evaluate_hftbacktest_multi_order_markout(entry_timestamps_ns=[*valid, outside], **kw)
    assert plus["orders_evaluated"] == 21
    assert [o["entry_ts_ns"] for o in plus["order_receipts"]] == [*valid, outside]
    assert plus["order_receipts"][-1]["entry_outside_tape"] is True
    assert (plus["gate1_eligible"], plus["gate1_ineligible_reason"]) == (
        False,
        "entry_outside_tape",
    )
    empty = res.evaluate_hftbacktest_multi_order_markout(entry_timestamps_ns=[], **kw)
    assert (empty["orders_evaluated"], empty["passive_fills"], empty["gate1_eligible"]) == (
        0,
        0,
        False,
    )
    only_out = res.evaluate_hftbacktest_multi_order_markout(
        entry_timestamps_ns=[outside, base - 1], **kw
    )
    assert only_out["orders_evaluated"] == 2
    assert only_out["passive_fills"] == 0
    assert all(o["entry_outside_tape"] for o in only_out["order_receipts"])
    assert only_out["gate1_ineligible_reason"] == "entry_outside_tape"
    bt = SimpleNamespace(trade_returns=_strong_returns(641, 64).tolist(), total_return_pct=8.5)
    for rep_l1, verdict in ((ok, "PROMOTE"), (plus, "DISCARD"), (empty, "DISCARD")):
        six = res.evaluate_six_gate_falsification(
            bars_df=pl.DataFrame(),
            signals_by_ts=None,
            n_trials_total=10,
            pbo=0.10,
            precomputed_bt_1x=bt,
            precomputed_bt_2x=bt,
            precomputed_l1_markout=rep_l1,
        )
        assert six["verdict"] == verdict


def test_r6_f5_f6_partitioned_counts_and_retained_primary_failures() -> None:
    """F5/F6: impossible populations and erased primary failures are RRRR; genuine is AAAA."""
    validator = _r5_validator()
    doc = _r5_promoted_doc(
        l1_buy=_eligible_l1_receipt("BUY", fills=20), l1_sell=_eligible_l1_receipt("SELL")
    )
    _r5_assert_all_four_accept(doc, validator)
    model = prov.validate_unified_sota_backtest_manifest_v2(doc)
    long_l1_model = model.legs["primary"].LONG.l1
    assert long_l1_model is not None
    assert (long_l1_model.orders_evaluated, long_l1_model.fill_rate) == (20, 1.0)

    # Genuine mixed population: 20 filled + 4 submitted-unfilled orders.
    mixed = _eligible_l1_receipt("BUY", fills=20)
    for i in range(4):
        extra = copy.deepcopy(mixed["order_receipts"][0])
        extra.update(
            passive_filled=False,
            exec_qty=0.0,
            entry_ts_ns=extra["entry_ts_ns"] + (i + 1) * 7_000_000_000_000,
        )
        extra["horizon_start_ts_ns"] = extra["entry_ts_ns"]
        extra["requested_horizon_end_ns"] = extra["entry_ts_ns"] + extra["markout_horizon_ns"]
        extra["replay_clock_end_ns"] = extra["requested_horizon_end_ns"]
        extra["clock_after_order_submit_ns"] = extra["entry_ts_ns"] + 200_000
        mixed["order_receipts"].append(extra)
    mixed["orders_evaluated"] = mixed["passive_orders_submitted"] = 24
    assert res.verify_gate1_fixed_horizon_eligibility(mixed) == (True, None)
    audit_mixed = prov.build_l1_replay_audit_v2(mixed)
    statuses = [o["status"] for o in audit_mixed["order_outcomes"]]
    assert (statuses.count("submitted_unfilled"), statuses.count("unsubmitted")) == (4, 0)
    _r5_assert_all_four_accept(_r6_replace_audit(doc, "LONG", mixed), validator)

    long_l1 = ("legs", "primary", "LONG", "l1")

    def _mut(fn: Any) -> dict[str, Any]:
        m = copy.deepcopy(doc)
        node: Any = m
        for key in long_l1:
            node = node[key]
        fn(node)
        return _r5_reseal(m)

    # Stored aggregate counts no longer exist on the wire (R6 F5 / R7 P1-4): every count is
    # derived from the per-order records, so a stored count is an unknown key everywhere.
    for n in (1, 15, 16, 17, 19, 20, 21):
        _assert_all_four_manifest_interfaces_reject(
            _mut(lambda l1, n=n: l1["replay_audit"].update(orders_evaluated=n)), validator
        )
        _assert_all_four_manifest_interfaces_reject(
            _mut(lambda l1, n=n: l1.update(passive_fills=n)), validator
        )
    for rate in (0.01, 1.0):
        _assert_all_four_manifest_interfaces_reject(
            _mut(lambda l1, rate=rate: l1.update(fill_rate=rate)), validator
        )
    _assert_all_four_manifest_interfaces_reject(
        _mut(lambda l1: l1.update(passive_order_submitted=False)), validator
    )
    _assert_all_four_manifest_interfaces_reject(
        _mut(lambda l1: l1["replay_audit"].update(unfilled_submitted_orders=-1)), validator
    )

    # F6: every injected primary failure survives the converter and blocks promotion.
    for label, change in (
        ("missing_origin", lambda o: o.pop("horizon_start_ts_ns")),
        (
            "offset_endpoint",
            lambda o: o.update(requested_horizon_end_ns=o["requested_horizon_end_ns"] - 1),
        ),
        ("unknown_model", lambda o: o.update(exchange_model="other")),
        ("outside", lambda o: o.update(entry_outside_tape=True)),
        ("wrong_side", lambda o: o.update(side="SELL")),
    ):
        bad = _eligible_l1_receipt("BUY", fills=20)
        change(bad["order_receipts"][5])
        audit = prov.build_l1_replay_audit_v2(bad)
        assert audit["set_gate1_eligible"] is False, label
        assert audit["gate1_ineligible_reasons"], label
        _assert_all_four_manifest_interfaces_reject(_r6_replace_audit(doc, "LONG", bad), validator)
    forged_clean = _mut(
        lambda l1: l1["replay_audit"]["order_outcomes"][0].update(
            gate1_eligible=False, ineligible_reason="shortened_horizon"
        )
    )
    _assert_all_four_manifest_interfaces_reject(forged_clean, validator)


def test_r6_f7_spa_nested_fractions_and_f8_exact_k_hurdle() -> None:
    """F7/F8: negative SPA probabilities and sub-hurdle HAC are RRRR on all four interfaces."""
    validator = _r5_validator()
    doc = _r5_promoted_doc()
    blk = prov.validate_unified_sota_backtest_manifest_v2(doc).joint_spa.cost_1x
    assert (
        0.0
        <= (blk.spa_p_lower or 0.0)
        <= (blk.spa_p_consistent or 0.0)
        <= (blk.spa_p_upper or 0.0)
        <= 1.0
    )
    for cost in ("1x", "2x"):
        for patch in (
            {"spa_p_consistent_to_upper_ratio": 1.2},
            {"spa_p_lower_to_consistent_ratio": -0.1},
            {"spa_p_upper_minus_consistent": 0.011, "spa_p_consistent_minus_lower": 0.012},
        ):
            mut = copy.deepcopy(doc)
            mut["joint_spa"][cost].update(patch)
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)

    for k_trials in (257, 1764, 3794):
        promoted = _r5_promoted_doc(n_trials=k_trials)
        _r5_assert_all_four_accept(promoted, validator)
        for cost in ("1x", "2x"):
            below = copy.deepcopy(promoted)
            below["legs"]["primary"]["SHORT"][f"falsification_{cost}"][
                "hac_t_minus_hlz_hurdle"
            ] = -0.00001
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(below), validator)
        wrong = copy.deepcopy(promoted)
        wrong["thresholds"]["hlz_t_hurdle"] = res.hlz_t_hurdle(k_trials - 1)
        _assert_all_four_manifest_interfaces_reject(_r5_reseal(wrong), validator)
    at_k257 = _r5_promoted_doc(n_trials=1764)
    at_k257["thresholds"]["hlz_t_hurdle"] = res.hlz_t_hurdle(257)
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(at_k257), validator)
    # Beyond the exact table promotion fails closed everywhere; failure receipts stay valid.
    too_high = _r5_promoted_doc(n_trials=4096)
    too_high["n_trials_cumulative"] = 4097
    too_high["thresholds"]["hlz_t_hurdle"] = res.hlz_t_hurdle(4097)
    _assert_all_four_manifest_interfaces_reject(_r5_reseal(too_high), validator)
    failure = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=True, n_trials=5000)
    )
    _r5_assert_all_four_accept(failure, validator)


def test_r6_f9_lossless_timestamp_dtypes_before_engine_and_f10_overflow() -> None:
    """F9: lossy/post-wall t_ns never reaches BacktestAsset. F10: 10**400 is a malformed book."""
    from unittest.mock import patch

    import hftbacktest

    q, t = _build_prewall_l1_frames(side="BUY")
    entry = int(q["t_ns"][10]) + res.FEED_LATENCY_NS
    post = 1_792_108_801_000_000_000

    class _Stop(Exception):
        pass

    for idx in (0, 1):
        for dtype, last, exc in (
            (pl.Float64, post, ValueError),
            (pl.Float64, None, ValueError),
            (pl.Float32, None, ValueError),
            (pl.Int64, post, disc.PreWallViolationError),
        ):
            frames = [q, t]
            col = pl.col("t_ns")
            if last is not None:
                col = pl.when(col == col.max()).then(pl.lit(last)).otherwise(col)
            frames[idx] = frames[idx].with_columns(col.cast(dtype).alias("t_ns"))
            with patch.object(hftbacktest, "BacktestAsset", side_effect=_Stop) as asset:
                with pytest.raises(exc):
                    res.evaluate_hftbacktest_queue_markout(
                        frames[0], frames[1], symbol="NVDA", entry_ts_ns=entry, horizon_ns=10**9
                    )
                with pytest.raises(exc):
                    res.evaluate_hftbacktest_multi_order_markout(
                        quotes_df=frames[0], trades_df=frames[1], symbol="NVDA", horizon_ns=10**9
                    )
                assert asset.call_count == 0
    for frames in (
        [q, t],
        [q.with_columns(pl.col("t_ns").cast(pl.Datetime("ns"))), t],
        [q, t.with_columns(pl.col("t_ns").cast(pl.Datetime("ns")))],
    ):
        ok = res.evaluate_hftbacktest_queue_markout(
            frames[0], frames[1], symbol="NVDA", entry_ts_ns=entry, horizon_ns=10**9
        )
        assert ok["gate1_eligible"] is True

    base = res.evaluate_hftbacktest_queue_markout(
        q, t, symbol="NVDA", entry_ts_ns=entry, horizon_ns=10**9
    )
    for key in ("horizon_best_ask", "horizon_best_bid"):
        assert res.verify_gate1_fixed_horizon_eligibility(base | {key: 10**400}) == (
            False,
            "invalid_horizon_book",
        )
    assert set(prov.GATE1_INELIGIBLE_REASONS_V2) == set(res.GATE1_INELIGIBLE_REASONS)
    assert len(res.GATE1_INELIGIBLE_REASONS) == 21


def test_r6_hlz_hurdle_is_platform_independent_and_matches_schema_table() -> None:
    """The exact K table in the standalone schema equals the bit-identical Python hurdle."""
    # Values independently measured by Sentinel (Linux) and the R4 review.
    assert prov.hlz_t_hurdle_exact(12) == 3.689155129853722
    assert prov.hlz_t_hurdle_exact(257) == 4.40649163054886
    assert prov.hlz_t_hurdle_exact(1764) == 4.807196899716105
    assert res.hlz_t_hurdle(1764) == prov.hlz_t_hurdle_exact(1764)
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    table = schema["$defs"]["hlz_by_k"]["allOf"]
    assert len(table) == prov.HLZ_EXACT_SCHEMA_MAX_K + 2
    for k, branch in enumerate(table[:-1]):
        assert branch["if"]["properties"]["n_trials_cumulative"]["const"] == k
        hurdle = branch["then"]["properties"]["thresholds"]["properties"]["hlz_t_hurdle"]
        assert hurdle["const"] == prov.hlz_t_hurdle_exact(k)


# --------------------------------------------------------------------------------------------
# R7 (Sentinel R6 P1-1..P1-5, P2-1..P2-3): paired fail-closed / genuine-positive controls
# through the normal entry points (real Rust replay, the three study callers, four interfaces).
# --------------------------------------------------------------------------------------------


def _r7_native(side: str) -> dict[str, Any]:
    q, t = _build_prewall_l1_frames(side=side)
    return res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q,
        trades_df=t,
        symbol="NVDA",
        side=side,
        horizon_ns=_FIXED_HORIZON_NS,
        include_latency_sensitivity=False,
        include_prob_queue_sensitivity=False,
    )


def _r7_callers(l1_long: dict[str, Any], l1_short: dict[str, Any]) -> tuple[str, str, bool]:
    """(generic, H110, early-second) verdicts for a LONG receipt (SHORT supplied to ES)."""
    long_ret = _strong_returns(531, 64)
    rng = np.random.default_rng(512)
    trials = [0.004 + 0.0025 * rng.standard_normal(64) for _ in range(8)]
    trials[0] = long_ret.copy()
    bt = SimpleNamespace(trade_returns=long_ret.tolist(), total_return_pct=8.5)
    h110 = h110_eval_leg_six_gates(
        returns_1x=long_ret,
        returns_2x=long_ret - 0.0004,
        l1_gate_info=l1_long | {"gate_1_passed": True},
        n_trials_total=8,
        trial_returns=trials,
        leg_direction="LONG",
    )
    generic = res.evaluate_six_gate_falsification(
        bars_df=pl.DataFrame(),
        signals_by_ts=None,
        n_trials_total=10,
        pbo=0.1,
        precomputed_bt_1x=bt,
        precomputed_bt_2x=bt,
        precomputed_l1_markout=l1_long,
    )
    es = res.evaluate_early_second_six_gate_falsification(
        long_returns_1x=long_ret,
        short_returns_1x=_strong_returns(532, 64),
        n_trials_total=10,
        pbo=0.1,
        precomputed_l1_markout_by_leg={"LONG": l1_long, "SHORT": l1_short},
    )
    return str(generic["verdict"]), str(h110["verdict"]), bool(es["promoted"])


def _r7_assert_discarded_everywhere(
    receipt: dict[str, Any], sell: dict[str, Any], reason: str, validator: Any
) -> None:
    """Fail-closed: verifier, three callers, truthful manifest and forced-promoted RRRR."""
    assert res.verify_gate1_fixed_horizon_eligibility(receipt) == (False, reason)
    assert _r7_callers(receipt, sell) == ("DISCARD", "DISCARD", False)
    truthful = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=receipt, l1_sell=sell)
    )
    assert truthful["promotion_eligible"] is False
    _r5_assert_all_four_accept(truthful, validator)
    _assert_all_four_manifest_interfaces_reject(
        _r6_replace_audit(_r5_promoted_doc(), "LONG", receipt), validator
    )


def _r7_assert_promoted_everywhere(
    receipt: dict[str, Any], sell: dict[str, Any], validator: Any
) -> None:
    assert res.verify_gate1_fixed_horizon_eligibility(receipt) == (True, None)
    assert _r7_callers(receipt, sell) == ("PROMOTE", "PROMOTE", True)
    doc = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=receipt, l1_sell=sell)
    )
    assert doc["promotion_eligible"] is True
    _r5_assert_all_four_accept(doc, validator)


def _r7_endpoint_tape(delta_ns: int) -> tuple[pl.DataFrame, pl.DataFrame, int, int]:
    """Sentinel endpoint shape: a 119/119.02 quote locally available at endpoint + delta."""
    b = 1_787_146_200_000_000_000
    # R8 P1-1: the order is now placed AT the decision, so a 100 us response acknowledges at
    # decision + 219,998 ns (previously 50,000 ns earlier, before the decision was aligned).
    entry, horizon = b + 10**9, 219_998

    def quote(ts: int, px: float) -> dict[str, Any]:
        return {"t_ns": ts, "bp": px, "bs": 500.0, "ap": px + 0.02, "as": 500.0}

    q = pl.DataFrame(
        [quote(b + i, 116.0) for i in range(0, 3 * 10**9 + 1, 10**8)]
        + [quote(entry + horizon + delta_ns - res.FEED_LATENCY_NS, 119.0)]
    )
    t = pl.DataFrame(
        [{"t_ns": b + i, "p": 116.0, "s": 1000.0} for i in range(50_000_000, 3 * 10**9, 10**8)]
        + [{"t_ns": entry + 2 * 10**9, "p": 116.0, "s": 10.0}]
    )
    return q, t, entry, horizon


def test_r7_p1_1_book_sampled_exactly_at_requested_endpoint() -> None:
    """P1-1: ack == endpoint never elapses 1 ns past it; a late final clock is ineligible."""
    validator = _r5_validator()
    for pf in (False, True):
        for delta, expected_bid in ((1, 116.0), (0, 119.0)):
            q, t, entry, horizon = _r7_endpoint_tape(delta)
            for lat in (90_000, 100_000):
                o = res.evaluate_hftbacktest_queue_markout(
                    q,
                    t,
                    symbol="NVDA",
                    side="BUY",
                    entry_ts_ns=entry,
                    horizon_ns=horizon,
                    partial_fill=pf,
                    order_resp_latency_ns=lat,
                )
                end = entry + horizon
                assert o["requested_horizon_end_ns"] == o["replay_clock_end_ns"] == end
                assert (o["initial_elapse_rc"], o["order_submit_rc"], o["final_elapse_rc"]) == (
                    0,
                    0,
                    0,
                )
                assert o["clock_after_order_submit_ns"] == (end if lat == 100_000 else end - 11_000)
                # +1 ns quote is never visible; a quote locally available AT the endpoint is.
                assert o["horizon_best_bid"] == expected_bid
                assert res.verify_gate1_fixed_horizon_eligibility(o) == (True, None)
                late = o | {"replay_clock_end_ns": end + 1}
                assert res.verify_gate1_fixed_horizon_eligibility(late) == (
                    False,
                    "requested_endpoint_mismatch",
                )
                assert res.verify_gate1_fixed_horizon_eligibility([o, late]) == (
                    False,
                    "requested_endpoint_mismatch",
                )
    buy, sell = _r7_native("BUY"), _r7_native("SELL")
    _r7_assert_promoted_everywhere(buy, sell, validator)
    bad = copy.deepcopy(buy)
    order = bad["order_receipts"][7]
    order["replay_clock_end_ns"] = order["requested_horizon_end_ns"] + 1
    assert res.verify_gate1_fixed_horizon_eligibility(order) == (
        False,
        "requested_endpoint_mismatch",
    )
    _r7_assert_discarded_everywhere(bad, sell, "requested_endpoint_mismatch", validator)


def test_r7_p1_2_explicit_empty_slices_are_kept_and_fail_closed() -> None:
    """P1-2: an explicit slice with an empty quote or trade frame is never silently dropped."""
    validator = _r5_validator()
    buy, sell = _r7_native("BUY"), _r7_native("SELL")
    q, t = _build_prewall_l1_frames(side="BUY")
    slices = [("NVDA", q, t, o["entry_ts_ns"]) for o in buy["order_receipts"]]
    kw: dict[str, Any] = {
        "side": "BUY",
        "horizon_ns": _FIXED_HORIZON_NS,
        "include_latency_sensitivity": False,
        "include_prob_queue_sensitivity": False,
    }
    ok = res.evaluate_hftbacktest_multi_order_markout(slices, **kw)
    assert (ok["orders_evaluated"], ok["passive_fills"]) == (20, 20)
    _r7_assert_promoted_everywhere(ok, sell, validator)
    tail_entry = slices[-1][3] + 1
    for label, tail in (
        ("empty quotes", ("NVDA", q.head(0), t, tail_entry)),
        ("empty trades", ("NVDA", q, t.head(0), tail_entry)),
    ):
        got = res.evaluate_hftbacktest_multi_order_markout([*slices, tail], **kw)
        assert got["orders_evaluated"] == got["signal_conditioned_orders"] == 21, label
        assert [o["entry_ts_ns"] for o in got["order_receipts"]] == [
            *(s[3] for s in slices),
            tail_entry,
        ]
        last = got["order_receipts"][-1]
        assert (last["entry_outside_tape"], last["passive_filled"], last["gate1_eligible"]) == (
            True,
            False,
            False,
        )
        assert last["passive_order_submitted"] is False
        _r7_assert_discarded_everywhere(got, sell, "entry_outside_tape", validator)
    none = res.evaluate_hftbacktest_multi_order_markout([], **kw)
    assert (none["orders_evaluated"], none["order_receipts"]) == (0, [])
    assert res.verify_gate1_fixed_horizon_eligibility(none) == (False, "missing_replay_evidence")
    assert _r7_callers(none, sell) == ("DISCARD", "DISCARD", False)
    # Explicit entries on empty frames are likewise kept (never replaced by synthetic entries).
    kept = res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q.head(0), trades_df=t, symbol="NVDA", entry_timestamps_ns=[tail_entry], **kw
    )
    assert kept["orders_evaluated"] == 1
    assert kept["gate1_ineligible_reason"] == "entry_outside_tape"


def test_r7_p1_3_submission_evidence_is_strict_and_unsubmitted_never_clean() -> None:
    """P1-3: filled-but-unsubmitted or rc=0-but-unsubmitted orders never qualify or promote."""
    validator = _r5_validator()
    buy, sell = _r7_native("BUY"), _r7_native("SELL")
    assert all(o["passive_order_submitted"] is True for o in buy["order_receipts"])
    bad = copy.deepcopy(buy)
    bad["order_receipts"][3]["passive_order_submitted"] = False
    assert res.verify_gate1_fixed_horizon_eligibility(bad["order_receipts"][3]) == (
        False,
        "order_receipt_fill_mismatch",
    )
    _r7_assert_discarded_everywhere(bad, sell, "order_receipt_fill_mismatch", validator)
    for value in (None, "yes", 1):
        odd = copy.deepcopy(buy)
        odd["order_receipts"][0]["passive_order_submitted"] = value
        assert res.verify_gate1_fixed_horizon_eligibility(odd) == (
            False,
            "missing_replay_evidence",
        )

    # Genuine mixed population: 20 fills + 4 genuinely submitted unfilled orders -> AAAA.
    mixed = _eligible_l1_receipt("BUY", fills=20)
    for i in range(4):
        extra = copy.deepcopy(mixed["order_receipts"][0])
        extra.update(
            passive_filled=False,
            exec_qty=0.0,
            entry_ts_ns=extra["entry_ts_ns"] + (i + 1) * 7 * 10**12,
        )
        extra["horizon_start_ts_ns"] = extra["entry_ts_ns"]
        extra["requested_horizon_end_ns"] = extra["entry_ts_ns"] + extra["markout_horizon_ns"]
        extra["replay_clock_end_ns"] = extra["requested_horizon_end_ns"]
        extra["clock_after_order_submit_ns"] = extra["entry_ts_ns"] + 200_000
        mixed["order_receipts"].append(extra)
    mixed["orders_evaluated"] = mixed["passive_orders_submitted"] = 24
    assert res.verify_gate1_fixed_horizon_eligibility(mixed) == (True, None)
    _r5_assert_all_four_accept(_r6_replace_audit(_r5_promoted_doc(), "LONG", mixed), validator)
    unsub = copy.deepcopy(mixed)
    unsub["order_receipts"][-1]["passive_order_submitted"] = False
    assert res.verify_gate1_fixed_horizon_eligibility(unsub) == (
        False,
        "order_receipt_fill_mismatch",
    )
    audit = prov.build_l1_replay_audit_v2(unsub)
    assert [o["status"] for o in audit["order_outcomes"]].count("unsubmitted") == 1
    assert audit["set_gate1_eligible"] is False
    _assert_all_four_manifest_interfaces_reject(
        _r6_replace_audit(_r5_promoted_doc(), "LONG", unsub), validator
    )
    # Wire: an unsubmitted outcome, or any injected unsubmitted count, on a passing audit.
    doc = _r5_promoted_doc()
    for n in (1, 3):
        mut = copy.deepcopy(doc)
        for o in mut["legs"]["primary"]["LONG"]["l1"]["replay_audit"]["order_outcomes"][:n]:
            o["status"] = "unsubmitted"
        _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
        mut = copy.deepcopy(doc)
        mut["legs"]["primary"]["LONG"]["l1"]["replay_audit"]["unsubmitted_orders"] = n
        _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)


def test_r7_p1_4_every_audit_bounds_counts_and_requires_reasons() -> None:
    """P1-4: impossible counts or reasonless ineligibility: RRRR on every audit object."""
    validator = _r5_validator()
    b = _eligible_l1_receipt("BUY", fills=20)
    s = _eligible_l1_receipt("SELL", fills=20)
    s["order_receipts"][4]["order_submit_rc"] = 14
    failure = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=b, l1_sell=s)
    )
    assert failure["promotion_eligible"] is False
    _r5_assert_all_four_accept(failure, validator)
    both = _r5_promoted_doc(l1_buy=b, l1_sell=_eligible_l1_receipt("SELL", fills=20))
    both["legs"]["alternate"] = copy.deepcopy(failure["legs"]["primary"])
    _r5_reseal(both)
    _r5_assert_all_four_accept(both, validator)
    alt = both["legs"]["alternate"]["SHORT"]["l1"]["replay_audit"]
    outcome = alt["order_outcomes"][4]
    assert (outcome["gate1_eligible"], outcome["ineligible_reason"]) == (
        False,
        "engine_error:order_submission",
    )
    assert (outcome["engine_error"], outcome["failing_stage"]) == (True, "order_submission")
    for doc, leg in ((failure, "primary"), (both, "alternate")):
        mutations: list[Any] = [
            *(
                (lambda a, k=k: a.update({k: 21}))
                for k in (
                    "gate1_ineligible_orders",
                    "engine_error_orders",
                    "end_of_data_orders",
                    "shortened_horizon_orders",
                    "orders_evaluated",
                )
            ),
            lambda a: a.update(gate1_ineligible_reasons=[]),
            lambda a: a["order_outcomes"][4].update(ineligible_reason=None),
            lambda a: a["order_outcomes"][4].update(ineligible_reason="not_a_reason"),
            lambda a: a["order_outcomes"][0].update(gate1_eligible=False, ineligible_reason=None),
            lambda a: a["order_outcomes"][0].update(engine_error=True),
            lambda a: a["order_outcomes"][0].update(failing_stage="final_elapse"),
            lambda a: a["order_outcomes"][4].update(failing_stage=None),
            lambda a: a["order_outcomes"][0].update(gate1_eligible=False, ineligible_reason="x"),
            lambda a: a["order_outcomes"][0].update(
                gate1_eligible=False, ineligible_reason="shortened_horizon"
            ),
            lambda a: a["order_outcomes"].append({"status": "filled"}),
            lambda a: a.update(set_gate1_eligible=True, gate1_ineligible_reasons=[]),
        ]
        for mutate in mutations:
            mut = copy.deepcopy(doc)
            mutate(mut["legs"][leg]["SHORT"]["l1"]["replay_audit"])
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
            with pytest.raises(jsonschema.ValidationError):
                validator.validate(mut)


def _r7_shifted(frame: pl.DataFrame, shift: int) -> pl.DataFrame:
    return frame.with_columns((pl.col("t_ns") + shift).alias("t_ns"))


def test_r7_p1_5_local_availability_and_label_endpoint_prewall_before_engine() -> None:
    """P1-5: post-wall local availability or label raises before any BacktestAsset is built."""
    from unittest.mock import patch

    import hftbacktest

    validator = _r5_validator()
    b = 1_787_146_200_000_000_000
    wall, entry = b + 3_000_000_000, b + 1_000_000_000

    def quote(ts: int, px: float) -> dict[str, Any]:
        return {"t_ns": ts, "bp": px, "ap": px + 0.02, "bs": 500.0, "as": 500.0}

    def tape(trade_px: float) -> tuple[pl.DataFrame, pl.DataFrame]:
        q = pl.DataFrame(
            [quote(b + i, 116.0) for i in range(0, 3_000_000_000, 100_000_000)]
            + [quote(wall - 30_000, 119.0), quote(wall - 1, 119.0)]
        )
        t = pl.DataFrame(
            [
                {"t_ns": b + i, "p": trade_px, "s": 1000.0}
                for i in range(50_000_000, 3_000_000_000, 100_000_000)
            ]
            + [{"t_ns": wall - 1, "p": trade_px, "s": 1000.0}]
        )
        return q, t

    class ReachedAsset(Exception):
        pass

    def refused(call: Any) -> None:
        with patch.object(hftbacktest, "BacktestAsset", side_effect=ReachedAsset) as calls:
            with pytest.raises(disc.PreWallViolationError):
                call()
            assert calls.call_count == 0

    q, t = tape(116.0)
    # Real policy wall: raw rows <= wall - 1 ns (locally available after it), label after it.
    shift = disc.DISCOVERY_WALL_UTC_NS - wall
    rq, rt = _r7_shifted(q, shift), _r7_shifted(t, shift)
    assert max(int(rq["t_ns"].to_list()[-1]), int(rt["t_ns"].to_list()[-1])) == (
        disc.DISCOVERY_WALL_UTC_NS - 1
    )
    refused(
        lambda: res.evaluate_hftbacktest_queue_markout(
            rq, rt, symbol="NVDA", entry_ts_ns=entry + shift, horizon_ns=wall + 30_000 - entry
        )
    )
    # Label alone after the real wall on an all-local-pre-wall tape.
    lq, lt = _r7_shifted(q, shift - 100_000), _r7_shifted(t, shift - 100_000)
    refused(
        lambda: res.evaluate_hftbacktest_queue_markout(
            lq, lt, symbol="NVDA", entry_ts_ns=entry + shift, horizon_ns=wall + 30_000 - entry
        )
    )
    with patch.object(disc, "DISCOVERY_WALL_UTC_NS", wall):
        for pf in (False, True):
            for label in (wall - 1, wall + 30_000):
                refused(
                    lambda label=label, pf=pf: res.evaluate_hftbacktest_queue_markout(
                        q,
                        t,
                        symbol="NVDA",
                        entry_ts_ns=entry,
                        horizon_ns=label - entry,
                        partial_fill=pf,
                    )
                )
        kw: dict[str, Any] = {
            "symbol": "NVDA",
            "entry_timestamps_ns": [entry + i for i in range(20)],
            "include_latency_sensitivity": False,
            "include_prob_queue_sensitivity": False,
        }
        refused(
            lambda: res.evaluate_hftbacktest_multi_order_markout(
                quotes_df=q, trades_df=t, side="BUY", horizon_ns=wall + 30_000 - entry, **kw
            )
        )
        # A post-wall label/clock on replay evidence never verifies, even if fabricated.
        forged = _eligible_l1_receipt("BUY", fills=20)
        assert res.verify_gate1_fixed_horizon_eligibility(forged) == (
            False,
            "requested_endpoint_mismatch",
        )
        # Genuine positive: every raw row, local arrival, entry and label strictly pre-wall.
        horizon = wall - 175_000 - entry
        legs = {}
        for side, px in (("BUY", 116.0), ("SELL", 116.02)):
            sq, st = tape(px)
            legs[side] = res.evaluate_hftbacktest_multi_order_markout(
                quotes_df=_r7_shifted(sq, -100_000),
                trades_df=_r7_shifted(st, -100_000),
                side=side,
                horizon_ns=horizon,
                **kw,
            )
        assert (legs["BUY"]["passive_fills"], legs["SELL"]["passive_fills"]) == (20, 20)
        _r7_assert_promoted_everywhere(legs["BUY"], legs["SELL"], validator)


def test_r7_p2_1_p2_2_converter_counts_every_failure_and_tolerates_malformed_horizon() -> None:
    """P2-1: every failing order and reason is retained; P2-2: unhashable horizons never crash."""
    validator = _r5_validator()
    buy, sell = _r7_native("BUY"), _r7_native("SELL")

    def ineligible(audit: dict[str, Any]) -> int:
        return sum(1 for o in audit["order_outcomes"] if not o["gate1_eligible"])

    two = copy.deepcopy(buy)
    for i in (0, 1):
        two["order_receipts"][i]["passive_fills"] = 2
    audit = prov.build_l1_replay_audit_v2(two)
    assert (ineligible(audit), audit["gate1_ineligible_reasons"]) == (
        2,
        ["order_receipt_fill_mismatch"],
    )
    mixed = copy.deepcopy(buy)
    mixed["order_receipts"][0]["final_elapse_rc"] = 14
    mixed["order_receipts"][1]["passive_fills"] = 2
    audit = prov.build_l1_replay_audit_v2(mixed)
    assert ineligible(audit) == 2
    assert audit["gate1_ineligible_reasons"] == [
        "engine_error:final_elapse",
        "order_receipt_fill_mismatch",
    ]
    for bad_h in ([], {}):
        for receipt in (copy.deepcopy(buy), copy.deepcopy(buy["order_receipts"][1])):
            target = receipt["order_receipts"][1] if "order_receipts" in receipt else receipt
            target["markout_horizon_ns"] = bad_h
            audit = prov.build_l1_replay_audit_v2(receipt)
            assert "invalid_markout_horizon" in audit["gate1_ineligible_reasons"]
            assert audit["set_gate1_eligible"] is False
            assert audit["markout_horizon_ns"] is None
        bad = copy.deepcopy(buy)
        bad["order_receipts"][1]["markout_horizon_ns"] = bad_h
        truthful = prov.build_unified_sota_backtest_manifest_v2(
            _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=bad, l1_sell=sell)
        )
        assert truthful["promotion_eligible"] is False
        _r5_assert_all_four_accept(truthful, validator)
        _assert_all_four_manifest_interfaces_reject(
            _r6_replace_audit(_r5_promoted_doc(), "LONG", bad), validator
        )


def test_r7_p2_3_slice_batch_preflight_before_any_engine_work() -> None:
    """P2-3: a valid first slice never runs when a later slice is lossy or post-wall."""
    from unittest.mock import patch

    import hftbacktest

    buy = _r7_native("BUY")
    q, t = _build_prewall_l1_frames(side="BUY")
    first = ("NVDA", q, t, buy["order_receipts"][0]["entry_ts_ns"])
    entry2 = buy["order_receipts"][1]["entry_ts_ns"]
    post = q.with_columns(
        pl.when(pl.col("t_ns") == pl.col("t_ns").max())
        .then(pl.lit(disc.DISCOVERY_WALL_UTC_NS + 1))
        .otherwise(pl.col("t_ns"))
        .alias("t_ns")
    )
    for late, err in (
        (q.with_columns(pl.col("t_ns").cast(pl.Float64)), ValueError),
        (post, disc.PreWallViolationError),
    ):
        native = hftbacktest.BacktestAsset
        with patch.object(hftbacktest, "BacktestAsset", wraps=native) as calls:
            with pytest.raises(err):
                res.evaluate_hftbacktest_multi_order_markout(
                    [first, ("NVDA", late, t, entry2)],
                    horizon_ns=_FIXED_HORIZON_NS,
                    include_latency_sensitivity=False,
                    include_prob_queue_sensitivity=False,
                )
            assert calls.call_count == 0
        with patch.object(hftbacktest, "BacktestAsset", wraps=native) as calls:
            with pytest.raises(disc.PreWallViolationError):
                res.evaluate_hftbacktest_multi_order_markout(
                    [first, ("NVDA", q, t, disc.DISCOVERY_WALL_UTC_NS - 10)],
                    horizon_ns=_FIXED_HORIZON_NS,
                    include_latency_sensitivity=False,
                    include_prob_queue_sensitivity=False,
                )
            assert calls.call_count == 0


# --------------------------------------------------------------------------------------------
# R8 (Sentinel R7 P1-1..P1-3, P2-1..P2-3): paired fail-closed / genuine-positive controls on
# both real Rust exchanges, the single and batch entry points and all four manifest interfaces.
# --------------------------------------------------------------------------------------------

_R8_BASE = 1_787_146_200_000_000_000
_R8_ENTRY = _R8_BASE + 10**9
_R8_HORIZON = 500_000_000


def _r8_quotes(shift: int = 0) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"t_ns": _R8_BASE + j + shift, "bp": 116.0, "bs": 500.0, "ap": 116.02, "as": 500.0}
            for j in range(0, 3 * 10**9 + 1, 100_000_000)
        ]
    )


def _r8_trades(aggressor_offset: int, shift: int = 0) -> pl.DataFrame:
    """Sentinel causality tape: BUY prints at the ask plus ONE sell aggressor at the bid."""
    rows = [
        {"t_ns": _R8_BASE + 20_000_000 + j + shift, "p": 116.02, "s": 2000.0}
        for j in range(0, 2_900_000_000, 100_000_000)
    ]
    rows.append({"t_ns": _R8_ENTRY + aggressor_offset + shift, "p": 115.99, "s": 10000.0})
    return pl.DataFrame(rows)


def _r8_batch(aggressor_offset: int, latency_ns: int, partial_fill: bool) -> dict[str, Any]:
    slices = [
        (
            "NVDA",
            _r8_quotes(j * 4 * 10**9),
            _r8_trades(aggressor_offset, j * 4 * 10**9),
            _R8_ENTRY + j * 4 * 10**9,
        )
        for j in range(20)
    ]
    return res.evaluate_hftbacktest_multi_order_markout(
        slices,
        side="BUY",
        horizon_ns=_R8_HORIZON,
        partial_fill=partial_fill,
        use_intp_order_latency=False,
        order_entry_latency_ns=latency_ns,
        order_resp_latency_ns=latency_ns,
        include_latency_sensitivity=False,
        include_prob_queue_sensitivity=False,
    )


def _r8_native(side: str, partial_fill: bool, n_entries: int | None = None) -> dict[str, Any]:
    q, t = _build_prewall_l1_frames(side=side)
    kw: dict[str, Any] = {}
    if n_entries is not None:
        kw["entry_timestamps_ns"] = [
            o["entry_ts_ns"] for o in _r7_native(side)["order_receipts"][:n_entries]
        ]
    return res.evaluate_hftbacktest_multi_order_markout(
        quotes_df=q,
        trades_df=t,
        symbol="NVDA",
        side=side,
        horizon_ns=_FIXED_HORIZON_NS,
        partial_fill=partial_fill,
        include_latency_sensitivity=False,
        include_prob_queue_sensitivity=False,
        **kw,
    )


def _r8_assert_causal(receipt: dict[str, Any]) -> None:
    for o in receipt["order_receipts"]:
        assert o["entry_ts_ns"] == o["clock_after_initial_elapse_ns"]
        assert (
            o["entry_ts_ns"]
            <= o["clock_after_order_submit_ns"]
            <= o["requested_horizon_end_ns"]
            == o["replay_clock_end_ns"]
        )


def _r8_assert_nonpromoting_everywhere(
    receipt: dict[str, Any], sell: dict[str, Any], validator: Any
) -> None:
    assert _r7_callers(receipt, sell) == ("DISCARD", "DISCARD", False)
    truthful = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=receipt, l1_sell=sell)
    )
    assert truthful["promotion_eligible"] is False
    _r5_assert_all_four_accept(truthful, validator)
    _assert_all_four_manifest_interfaces_reject(
        _r6_replace_audit(_r5_promoted_doc(), "LONG", receipt), validator
    )


def test_r8_p1_1_order_is_placed_at_the_decision_on_both_exchanges() -> None:
    """P1-1: a trade before the decision never fills; ack precedes decision -> ineligible."""
    validator = _r5_validator()
    sell = _r7_native("SELL")
    for pf in (False, True):
        # Single entry point: the engine sits exactly at the decision before submission.
        for offset, lat, fills in ((-25_000, 1_000, False), (300_000, 1_000, True)):
            o = res.evaluate_hftbacktest_queue_markout(
                _r8_quotes(),
                _r8_trades(offset),
                symbol="NVDA",
                side="BUY",
                entry_ts_ns=_R8_ENTRY,
                horizon_ns=_R8_HORIZON,
                partial_fill=pf,
                use_intp_order_latency=False,
                order_entry_latency_ns=lat,
                order_resp_latency_ns=lat,
            )
            assert o["clock_after_initial_elapse_ns"] == _R8_ENTRY
            assert o["clock_after_order_submit_ns"] == _R8_ENTRY + 2 * lat
            assert (o["passive_filled"], o["passive_order_submitted"]) == (fills, True)
            assert res.verify_gate1_fixed_horizon_eligibility(o) == (True, None)
        # Batch entry point, Sentinel's 20 shifted slices.
        for offset, lat in ((-25_000, 1_000), (-25_000, 60_000)):
            pre = _r8_batch(offset, lat, pf)
            assert (pre["passive_fills"], pre["orders_evaluated"]) == (0, 20)
            _r8_assert_causal(pre)
            _r8_assert_nonpromoting_everywhere(pre, sell, validator)
        for lat in (60_000, 1_000):
            post = _r8_batch(300_000, lat, pf)
            assert post["passive_fills"] == 20
            _r8_assert_causal(post)
            _r7_assert_promoted_everywhere(post, sell, validator)
        # Verifier causal order: an acknowledgement / engine clock before the decision.
        good = _r8_batch(300_000, 60_000, pf)
        for patch in (
            {"clock_after_order_submit_ns": _R8_ENTRY - 48_000},
            {"clock_after_initial_elapse_ns": _R8_ENTRY - 50_000},
        ):
            bad = copy.deepcopy(good)
            bad["order_receipts"][0].update(patch)
            assert res.verify_gate1_fixed_horizon_eligibility(bad["order_receipts"][0]) == (
                False,
                "requested_endpoint_mismatch",
            )
            _r7_assert_discarded_everywhere(bad, sell, "requested_endpoint_mismatch", validator)


def test_r8_p1_2_positive_unrounded_execution_and_quantity_guard() -> None:
    """P1-2: qty <= 0 never replays; a claimed fill needs positive unrounded execution."""
    from unittest.mock import patch

    import hftbacktest

    validator = _r5_validator()
    sell = _r7_native("SELL")
    q, t = _build_prewall_l1_frames(side="BUY")
    entry = _r7_native("BUY")["order_receipts"][0]["entry_ts_ns"]
    for bad_qty in (0.0, -1.0, float("nan"), float("inf"), True):
        with patch.object(hftbacktest, "BacktestAsset", wraps=hftbacktest.BacktestAsset) as calls:
            with pytest.raises(ValueError, match="qty"):
                res.evaluate_hftbacktest_queue_markout(
                    q, t, symbol="NVDA", qty=bad_qty, entry_ts_ns=entry, horizon_ns=10**9
                )
            with pytest.raises(ValueError, match="qty"):
                res.evaluate_hftbacktest_multi_order_markout(
                    quotes_df=q,
                    trades_df=t,
                    symbol="NVDA",
                    qty=bad_qty,
                    horizon_ns=10**9,
                    include_latency_sensitivity=False,
                    include_prob_queue_sensitivity=False,
                )
            assert calls.call_count == 0
    for pf in (False, True):
        tiny = res.evaluate_hftbacktest_queue_markout(
            q, t, symbol="NVDA", qty=0.00001, entry_ts_ns=entry, horizon_ns=10**9, partial_fill=pf
        )
        assert tiny["passive_filled"] is True and tiny["exec_qty"] == 0.00001
        assert tiny["fill_ratio"] == 1.0
        assert res.verify_gate1_fixed_horizon_eligibility(tiny) == (True, None)
        for n in (16, 20):
            genuine = _r8_native("BUY", pf, n_entries=n)
            assert genuine["passive_fills"] == n
            assert all(o["exec_qty"] == 1.0 for o in genuine["order_receipts"])
            _r7_assert_promoted_everywhere(genuine, sell, validator)
        sixteen = _r8_native("BUY", pf, n_entries=16)
        one_zero = copy.deepcopy(sixteen)
        one_zero["order_receipts"][15].update(exec_qty=0.0, fill_ratio=0.0)
        all_zero = copy.deepcopy(_r8_native("BUY", pf))
        for o in all_zero["order_receipts"]:
            o.update(exec_qty=0.0, fill_ratio=0.0)
        for bad in (one_zero, all_zero):
            assert res.verify_gate1_fixed_horizon_eligibility(bad) == (
                False,
                "order_receipt_fill_mismatch",
            )
            _r7_assert_discarded_everywhere(bad, sell, "order_receipt_fill_mismatch", validator)
        # Genuine submitted-unfilled native orders stay eligible without counting as fills.
        unfilled = res.evaluate_hftbacktest_queue_markout(
            _r8_quotes(),
            _r8_trades(-25_000),
            symbol="NVDA",
            entry_ts_ns=_R8_ENTRY,
            horizon_ns=_R8_HORIZON,
            partial_fill=pf,
            use_intp_order_latency=False,
            order_entry_latency_ns=60_000,
            order_resp_latency_ns=60_000,
        )
        assert (unfilled["passive_filled"], unfilled["exec_qty"]) == (False, 0.0)
        assert res.verify_gate1_fixed_horizon_eligibility(unfilled) == (True, None)
        for forged in (
            unfilled | {"passive_filled": True, "passive_fills": 1},
            unfilled | {"exec_qty": 1.0},
            unfilled | {"exec_qty": float("nan")},
            {k: v for k, v in unfilled.items() if k != "exec_qty"},
        ):
            assert res.verify_gate1_fixed_horizon_eligibility(forged) == (
                False,
                "order_receipt_fill_mismatch",
            )
    mixed = _eligible_l1_receipt("BUY", fills=20)
    for i in range(4):
        extra = copy.deepcopy(mixed["order_receipts"][0])
        extra.update(passive_filled=False, exec_qty=0.0, entry_ts_ns=extra["entry_ts_ns"] + (i + 1))
        extra["horizon_start_ts_ns"] = extra["entry_ts_ns"]
        extra["requested_horizon_end_ns"] = extra["entry_ts_ns"] + extra["markout_horizon_ns"]
        extra["replay_clock_end_ns"] = extra["requested_horizon_end_ns"]
        extra["clock_after_order_submit_ns"] = extra["entry_ts_ns"] + 200_000
        mixed["order_receipts"].append(extra)
    mixed["orders_evaluated"] = mixed["passive_orders_submitted"] = 24
    assert res.verify_gate1_fixed_horizon_eligibility(mixed) == (True, None)
    _r5_assert_all_four_accept(_r6_replace_audit(_r5_promoted_doc(), "LONG", mixed), validator)


def test_r8_p1_3_reason_category_and_stage_are_bound_on_every_audit() -> None:
    """P1-3: an engine/EOD reason requires its own flag and stage on all four interfaces."""
    validator = _r5_validator()
    buy, sell = _r7_native("BUY"), _r7_native("SELL")
    bad_sell = copy.deepcopy(sell)
    bad_sell["order_receipts"][4]["order_submit_rc"] = 14
    failure = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=buy, l1_sell=bad_sell)
    )
    assert failure["promotion_eligible"] is False
    both = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=buy, l1_sell=sell)
    )
    both["legs"]["alternate"] = copy.deepcopy(failure["legs"]["primary"])
    _r5_reseal(both)
    assert both["promotion_eligible"] is True
    for doc, leg in ((failure, "primary"), (both, "alternate")):
        _r5_assert_all_four_accept(doc, validator)
        genuine = doc["legs"][leg]["SHORT"]["l1"]["replay_audit"]["order_outcomes"][4]
        assert (
            genuine["ineligible_reason"],
            genuine["engine_error"],
            genuine["failing_stage"],
        ) == ("engine_error:order_submission", True, "order_submission")
        for patch in (
            {"engine_error": False, "failing_stage": None},
            {"failing_stage": "final_elapse"},
            {"engine_error": False, "end_of_data": True, "failing_stage": "order_submission"},
            {"ineligible_reason": "end_of_data:final_elapse"},
            {"ineligible_reason": "engine_error:initial_elapse"},
            {"ineligible_reason": "shortened_horizon"},
            {"ineligible_reason": "missing_return_code:final_elapse"},
            {"ineligible_reason": "invalid_horizon_book"},
            {"ineligible_reason": "no_markout_horizon_requested"},
        ):
            mut = copy.deepcopy(doc)
            mut["legs"][leg]["SHORT"]["l1"]["replay_audit"]["order_outcomes"][4].update(patch)
            if patch.get("ineligible_reason"):
                reasons = mut["legs"][leg]["SHORT"]["l1"]["replay_audit"][
                    "gate1_ineligible_reasons"
                ]
                reasons[:] = [
                    r
                    for r in prov.GATE1_INELIGIBLE_REASONS_V2
                    if r in {*reasons, patch["ineligible_reason"]}
                ]
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
    # Genuine simultaneous flags: final-elapse engine error that also shortened the window.
    multi = copy.deepcopy(sell)
    order = multi["order_receipts"][4]
    order.update(final_elapse_rc=14, replay_clock_end_ns=order["requested_horizon_end_ns"] - 5)
    audit = prov.build_l1_replay_audit_v2(multi)
    outcome = audit["order_outcomes"][4]
    assert outcome["ineligible_reason"] == "engine_error:final_elapse"
    assert (outcome["engine_error"], outcome["shortened_horizon"], outcome["failing_stage"]) == (
        True,
        True,
        "final_elapse",
    )
    truthful = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(window="FIT", synthetic=False, l1_buy=buy, l1_sell=multi)
    )
    _r5_assert_all_four_accept(truthful, validator)


def test_r8_p2_1_untyped_empty_slices_are_kept_and_counterparts_preflighted() -> None:
    """P2-1: untyped/Null empty slices yield receipts; bad non-empty counterparts still raise."""
    from unittest.mock import patch

    import hftbacktest

    q, t = _build_prewall_l1_frames(side="BUY")
    entry = _r7_native("BUY")["order_receipts"][0]["entry_ts_ns"]
    kw: dict[str, Any] = {
        "side": "BUY",
        "horizon_ns": _FIXED_HORIZON_NS,
        "include_latency_sensitivity": False,
        "include_prob_queue_sensitivity": False,
    }
    null_empty = pl.DataFrame({"t_ns": [], "bp": [], "ap": [], "bs": [], "as": []})
    for empty in (q.head(0), pl.DataFrame(), null_empty):
        for pair in ((empty, t), (q, empty if empty.width else pl.DataFrame())):
            out = res.evaluate_hftbacktest_multi_order_markout(
                [("NVDA", q, t, entry), ("NVDA", *pair, entry + 1)], **kw
            )
            assert out["orders_evaluated"] == 2
            assert [o["entry_ts_ns"] for o in out["order_receipts"]] == [entry, entry + 1]
            assert out["order_receipts"][1]["entry_outside_tape"] is True
            assert res.verify_gate1_fixed_horizon_eligibility(out) == (False, "entry_outside_tape")
    post = t.with_columns(
        pl.when(pl.col("t_ns") == pl.col("t_ns").max())
        .then(pl.lit(disc.DISCOVERY_WALL_UTC_NS + 1))
        .otherwise(pl.col("t_ns"))
        .alias("t_ns")
    )
    for bad, err in (
        (t.with_columns(pl.col("t_ns").cast(pl.Float64)), ValueError),
        (post, disc.PreWallViolationError),
    ):
        for empty in (pl.DataFrame(), q.head(0)):
            with patch.object(
                hftbacktest, "BacktestAsset", wraps=hftbacktest.BacktestAsset
            ) as calls:
                with pytest.raises(err):
                    res.evaluate_hftbacktest_multi_order_markout(
                        [("NVDA", q, t, entry), ("NVDA", empty, bad, entry + 1)], **kw
                    )
                assert calls.call_count == 0


def test_r8_p2_2_implicit_decision_and_label_are_prewall_before_engine() -> None:
    """P2-2: entry_ts_ns=None derives the decision and checks its label before any asset."""
    from unittest.mock import patch

    import hftbacktest

    q, t = _build_prewall_l1_frames(side="BUY")
    wall = int(max(q["t_ns"].to_list()[-1], t["t_ns"].to_list()[-1])) + res.FEED_LATENCY_NS + 1
    first_exch = int(min(q["t_ns"].to_list()[0], t["t_ns"].to_list()[0]))

    class ReachedAsset(Exception):
        pass

    with patch.object(disc, "DISCOVERY_WALL_UTC_NS", wall):
        with patch.object(hftbacktest, "BacktestAsset", side_effect=ReachedAsset) as calls:
            with pytest.raises(disc.PreWallViolationError):
                res.evaluate_hftbacktest_queue_markout(
                    q, t, symbol="NVDA", entry_ts_ns=None, horizon_ns=wall - first_exch + 10**9
                )
            assert calls.call_count == 0
        ok = res.evaluate_hftbacktest_queue_markout(
            q, t, symbol="NVDA", entry_ts_ns=None, horizon_ns=10**8
        )
        assert ok["horizon_start_ts_ns"] == ok["clock_after_initial_elapse_ns"]
        assert ok["requested_horizon_end_ns"] <= wall
        assert ok["final_elapse_rc"] == 0
        # The implicit decision is a diagnostic: never Gate-1 eligible without entry_ts_ns.
        assert res.verify_gate1_fixed_horizon_eligibility(ok) == (False, "missing_replay_evidence")


def test_r8_p2_3_primary_stage_failures_precede_order_horizon_mismatch() -> None:
    """P2-3: primary failures win over a different horizon; endpoint-only ones do not."""
    for pf in (False, True):
        native = _r8_native("BUY", pf)
        base = native["order_receipts"][0]
        q, t = _build_prewall_l1_frames(side="BUY")
        last_entry = native["order_receipts"][-1]["entry_ts_ns"]
        trunc = res.evaluate_hftbacktest_queue_markout(
            q, t, symbol="NVDA", entry_ts_ns=last_entry, horizon_ns=600 * 10**9, partial_fill=pf
        )
        assert res.verify_gate1_fixed_horizon_eligibility(trunc) == (
            False,
            "end_of_data:final_elapse",
        )
        assert res.verify_gate1_fixed_horizon_eligibility([base, trunc]) == (
            False,
            "end_of_data:final_elapse",
        )
        longer = dict(base)
        h = base["markout_horizon_ns"] + 1
        longer.update(
            markout_horizon_ns=h,
            requested_horizon_end_ns=base["requested_horizon_end_ns"] + 1,
            replay_clock_end_ns=base["requested_horizon_end_ns"] + 1,
        )
        for patch, reason in (
            ({}, "order_horizon_mismatch"),
            ({"final_elapse_rc": 14}, "engine_error:final_elapse"),
            ({"final_elapse_rc": 1}, "end_of_data:final_elapse"),
            ({"order_submit_rc": None}, "missing_return_code:order_submission"),
            (
                {"replay_clock_end_ns": base["requested_horizon_end_ns"] + 2},
                "order_horizon_mismatch",
            ),
            ({"replay_clock_end_ns": base["requested_horizon_end_ns"]}, "order_horizon_mismatch"),
        ):
            assert res.verify_gate1_fixed_horizon_eligibility([base, longer | patch]) == (
                False,
                reason,
            )


def _r9_es_kwargs() -> dict[str, Any]:
    """Early-second study inputs with complete raw L1 frames (Sentinel R8 `fallback_*` tape)."""
    trades = pl.DataFrame(
        [
            {"t_ns": _R8_BASE + 25_000_000 + i * 50_000_000, "p": 115.99 if i % 2 == 0 else 116.03}
            | {"s": 2000.0}
            for i in range(830)
        ]
    )
    return {
        "long_returns_1x": _strong_returns(531, 64),
        "short_returns_1x": _strong_returns(532, 64),
        "pbo": 0.1,
        "n_trials_total": 10,
        "l1_markout_horizon_ns": 2 * 10**9,
        "l1_symbol": "NVDA",
        "l1_side": "BOTH",
        "l1_quotes_df": _r5_tape(420),
        "l1_trades_df": trades,
    }


def test_r9_p1_1_explicit_empty_selection_never_falls_back_to_raw_tape() -> None:
    """P1-1: `[]`/`()` replay zero orders; only an omitted (None) selection uses the raw tape."""
    validator = _r5_validator()
    kw = _r9_es_kwargs()
    q, t = kw["l1_quotes_df"], kw["l1_trades_df"]
    for empty in ([], ()):
        out = res.evaluate_early_second_six_gate_falsification(**kw, l1_slices=empty)
        assert out["promoted"] is False
        assert {k: (v["gate1_passive_fills"], v["verdict"]) for k, v in out["legs"].items()} == {
            "LONG": (0, "DISCARD"),
            "SHORT": (0, "DISCARD"),
            "COMBINED": (0, "DISCARD"),
        }
        long_rec, short_rec = out["l1_markout"]["LONG"], out["l1_markout"]["SHORT"]
        for rec in (long_rec, short_rec):
            assert (rec["orders_evaluated"], rec["passive_fills"], rec["order_receipts"]) == (
                0,
                0,
                [],
            )
            assert res.verify_gate1_fixed_horizon_eligibility(rec) == (
                False,
                "missing_replay_evidence",
            )
        truthful = prov.build_unified_sota_backtest_manifest_v2(
            _build_full_manifest_v2_payload(
                window="FIT", synthetic=False, l1_buy=long_rec, l1_sell=short_rec
            )
        )
        assert truthful["promotion_eligible"] is False
        _r5_assert_all_four_accept(truthful, validator)
        _assert_all_four_manifest_interfaces_reject(
            _r6_replace_audit(_r5_promoted_doc(), "LONG", long_rec), validator
        )
    # Both Rust exchanges: an explicit empty selection is zero orders for all three callers.
    sell = _r7_native("SELL")
    for pf in (False, True):
        for empty in ([], ()):
            rec = res.evaluate_hftbacktest_multi_order_markout(
                empty,
                quotes_df=q,
                trades_df=t,
                side="BUY",
                horizon_ns=2 * 10**9,
                partial_fill=pf,
                include_latency_sensitivity=False,
                include_prob_queue_sensitivity=False,
            )
            assert (rec["orders_evaluated"], rec["passive_fills"]) == (0, 0)
            assert _r7_callers(rec, sell) == ("DISCARD", "DISCARD", False)
    # Controls: omitted selection keeps the raw-tape fallback; 16 explicit slices replay 16.
    entries = [_R8_BASE + (i + 1) * 2 * 10**9 for i in range(16)]
    for slices, n in ((None, 20), ([("NVDA", q, t, e) for e in entries], 16)):
        out = res.evaluate_early_second_six_gate_falsification(**kw, l1_slices=slices)
        assert out["promoted"] is True
        assert [(v["gate1_passive_fills"], v["verdict"]) for v in out["legs"].values()] == [
            (n, "PROMOTE"),
            (n, "PROMOTE"),
            (2 * n, "PROMOTE"),
        ]
        long_rec, short_rec = out["l1_markout"]["LONG"], out["l1_markout"]["SHORT"]
        assert long_rec["orders_evaluated"] == short_rec["orders_evaluated"] == n
        if slices is not None:
            assert [o["entry_ts_ns"] for o in long_rec["order_receipts"]] == entries
        doc = prov.build_unified_sota_backtest_manifest_v2(
            _build_full_manifest_v2_payload(
                window="FIT", synthetic=False, l1_buy=long_rec, l1_sell=short_rec
            )
        )
        assert doc["promotion_eligible"] is True
        _r5_assert_all_four_accept(doc, validator)


def test_r9_p1_2_requested_quantity_execution_and_ratio_reconcile() -> None:
    """P1-2: optional qty / fill_ratio must reconcile with exec_qty on single, set and callers."""
    validator = _r5_validator()
    sell = _r7_native("SELL")
    q, t = _build_prewall_l1_frames(side="BUY")
    entries = [o["entry_ts_ns"] for o in _r7_native("BUY")["order_receipts"][:16]]
    for pf in (False, True):
        complete = _r8_native("BUY", pf, n_entries=16)
        complete["order_receipts"] = [
            res.evaluate_hftbacktest_queue_markout(
                q, t, symbol="NVDA", entry_ts_ns=e, horizon_ns=_FIXED_HORIZON_NS, partial_fill=pf
            )
            for e in entries
        ]
        assert all(
            (o["qty"], o["exec_qty"], o["fill_ratio"]) == (1.0, 1.0, 1.0)
            for o in complete["order_receipts"]
        )
        _r7_assert_promoted_everywhere(complete, sell, validator)
        # Compact native receipts (no qty / fill_ratio) stay valid.
        _r7_assert_promoted_everywhere(_r8_native("BUY", pf, n_entries=16), sell, validator)
        tiny = copy.deepcopy(complete)
        tiny["order_receipts"][-1] = res.evaluate_hftbacktest_queue_markout(
            q,
            t,
            symbol="NVDA",
            entry_ts_ns=entries[-1],
            horizon_ns=_FIXED_HORIZON_NS,
            qty=0.00001,
            partial_fill=pf,
        )
        last = tiny["order_receipts"][-1]
        assert (last["qty"], last["exec_qty"], last["fill_ratio"]) == (0.00001, 0.00001, 1.0)
        _r7_assert_promoted_everywhere(tiny, sell, validator)
        for patch in (
            {"qty": 0.0, "exec_qty": 1.0, "fill_ratio": 1.0},
            {"qty": 1.0, "exec_qty": 2.0, "fill_ratio": 1.0},
            {"qty": 1.0, "exec_qty": 1.0, "fill_ratio": 0.0},
        ):
            bad = copy.deepcopy(complete)
            bad["order_receipts"][-1].update(patch)
            assert res.verify_gate1_fixed_horizon_eligibility(bad["order_receipts"][-1]) == (
                False,
                "order_receipt_fill_mismatch",
            )
            assert res.verify_gate1_fixed_horizon_eligibility(bad["order_receipts"]) == (
                False,
                "order_receipt_fill_mismatch",
            )
            _r7_assert_discarded_everywhere(bad, sell, "order_receipt_fill_mismatch", validator)
        one = complete["order_receipts"][0]
        for patch in (
            {"qty": -1.0},
            {"qty": float("nan")},
            {"qty": float("inf")},
            {"qty": True},
            {"qty": "1"},
            {"qty": 0.5},
            {"fill_ratio": 1.5},
            {"fill_ratio": -0.5},
            {"fill_ratio": float("nan")},
            {"fill_ratio": True},
            {"fill_ratio": None},
            {"fill_ratio": 0.5},
            {"qty": 2.0},
        ):
            assert res.verify_gate1_fixed_horizon_eligibility(one | patch) == (
                False,
                "order_receipt_fill_mismatch",
            ), patch
        # Reconciled non-native quantities: a 1/4 partial with its own ratio stays eligible.
        assert res.verify_gate1_fixed_horizon_eligibility(
            one | {"qty": 4.0, "fill_ratio": 0.25}
        ) == (True, None)
        # Genuine submitted-unfilled native order: qty 1, nothing executed, ratio 0.
        unfilled = res.evaluate_hftbacktest_queue_markout(
            _r8_quotes(),
            _r8_trades(-25_000),
            symbol="NVDA",
            entry_ts_ns=_R8_ENTRY,
            horizon_ns=_R8_HORIZON,
            partial_fill=pf,
            use_intp_order_latency=False,
            order_entry_latency_ns=60_000,
            order_resp_latency_ns=60_000,
        )
        assert (
            unfilled["qty"],
            unfilled["exec_qty"],
            unfilled["fill_ratio"],
            unfilled["passive_filled"],
        ) == (1.0, 0.0, 0.0, False)
        assert res.verify_gate1_fixed_horizon_eligibility(unfilled) == (True, None)
        for patch in ({"fill_ratio": 0.5}, {"exec_qty": 0.5}):
            assert res.verify_gate1_fixed_horizon_eligibility(unfilled | patch) == (
                False,
                "order_receipt_fill_mismatch",
            )


def _r9_partial_slices(size_shift: int = 4 * 10**9) -> list[tuple[str, pl.DataFrame, Any, int]]:
    """16 independent decisions: one 501-share at-bid print behind a 500-share queue each."""
    slices = []
    for j in range(16):
        shift = j * size_shift
        trades = _r8_trades(300_000, shift).with_columns(
            pl.when(pl.col("p") < 116).then(pl.lit(116.0)).otherwise(pl.col("p")).alias("p"),
            pl.when(pl.col("p") < 116).then(pl.lit(501.0)).otherwise(pl.col("s")).alias("s"),
        )
        slices.append(("NVDA", _r8_quotes(shift), trades, _R8_ENTRY + shift))
    return slices


def test_r9_p2_1_unrounded_partial_fill_ratio_promotes_on_all_callers() -> None:
    """P2-1: 16 real 1/25,000 partial fills keep ratio 4e-05 and promote everywhere."""
    validator = _r5_validator()
    sell = _r7_native("SELL")
    slices = _r9_partial_slices()
    opts: dict[str, Any] = {
        "use_intp_order_latency": False,
        "order_entry_latency_ns": 1000,
        "order_resp_latency_ns": 1000,
        "qty": 25_000.0,
        "horizon_ns": _R8_HORIZON,
    }
    for pf, ratio in ((True, 1 / 25_000), (False, 1.0)):
        _sym, quotes, trades, entry = slices[0]
        single = res.evaluate_hftbacktest_queue_markout(
            quotes, trades, symbol="NVDA", entry_ts_ns=entry, partial_fill=pf, **opts
        )
        assert (single["qty"], single["exec_qty"], single["fill_ratio"]) == (
            (25_000.0, 1.0, 1 / 25_000) if pf else (25_000.0, 25_000.0, 1.0)
        )
        assert single["partially_filled"] is pf
        assert res.verify_gate1_fixed_horizon_eligibility(single) == (True, None)
        agg = res.evaluate_hftbacktest_multi_order_markout(
            slices,
            side="BUY",
            partial_fill=pf,
            include_latency_sensitivity=False,
            include_prob_queue_sensitivity=False,
            **opts,
        )
        assert agg["passive_fills"] == 16
        assert agg["partial_fills"] == (16 if pf else 0)
        assert math.isclose(agg["mean_fill_ratio"], ratio, rel_tol=1e-12)
        assert agg["fill_rate"] == 1.0
        _r7_assert_promoted_everywhere(agg, sell, validator)


def test_r9_nb_1_partially_filled_status_is_the_lazy_upstream_constant() -> None:
    """NB-1: `PARTIALLY_FILLED` comes from pinned `hftbacktest.order`, imported lazily."""
    import inspect
    import subprocess
    import sys

    from hftbacktest.order import PARTIALLY_FILLED

    assert PARTIALLY_FILLED == 5
    assert not hasattr(res, "HFTBACKTEST_PARTIALLY_FILLED_STATUS")
    assert "from hftbacktest.order import PARTIALLY_FILLED" in inspect.getsource(
        res.evaluate_hftbacktest_queue_markout
    )
    cold = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tier0_sota.research; "
            "print([m for m in sys.modules if m.split('.')[0] == 'hftbacktest'])",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert cold.stdout.strip() == "[]"


_R9_RC_KEYS = ("initial_elapse_rc", "order_submit_rc", "final_elapse_rc")
_R9_SIG_KEYS = (
    "ineligible_reason",
    "failing_stage",
    "engine_error",
    "end_of_data",
    "missing_return_code",
)


def _r9_arrangements(
    good: dict[str, Any], sell: dict[str, Any], failing_sell: dict[str, Any]
) -> list[tuple[str, dict[str, Any], str]]:
    """Standalone failed primary, promoted primary + failed alternate, and the reverse."""
    failure = prov.build_unified_sota_backtest_manifest_v2(
        _build_full_manifest_v2_payload(
            window="FIT", synthetic=False, l1_buy=good, l1_sell=failing_sell
        )
    )
    positive = _r5_promoted_doc(l1_buy=good, l1_sell=sell)
    alt_failed = copy.deepcopy(positive)
    alt_failed["legs"]["alternate"] = copy.deepcopy(failure["legs"]["primary"])
    primary_failed = copy.deepcopy(positive)
    primary_failed["legs"]["alternate"] = copy.deepcopy(positive["legs"]["primary"])
    primary_failed["legs"]["primary"] = copy.deepcopy(failure["legs"]["primary"])
    return [
        ("standalone", failure, "primary"),
        ("promoted-primary", _r5_reseal(alt_failed), "alternate"),
        ("promoted-alternate", _r5_reseal(primary_failed), "primary"),
    ]


def _r9_outcome_record(reason: str, sig: tuple[Any, ...]) -> dict[str, Any]:
    flag = prov.L1_REASON_CATEGORY_BINDINGS.get(reason, (None, None))[0]
    return {
        "status": "unsubmitted",
        "gate1_eligible": False,
        "ineligible_reason": reason,
        "failing_stage": sig[0],
        "engine_error": sig[1],
        "end_of_data": sig[2],
        "missing_return_code": sig[3],
        "shortened_horizon": flag == "shortened_horizon",
        "invalid_horizon_book": flag == "invalid_horizon_book",
        "no_horizon": flag == "no_horizon",
    }


def test_r9_p1_3_exhaustive_64_triples_48_histories_25_signatures() -> None:
    """P1-3: all 25 reachable reducer signatures pass AAAA in every audit arrangement.

    R10 NB-1: the raw code cube `{0, 1, 14, None}^3` has 64 triples, forming 48 stage-class
    histories (submission codes 1 and 14 share the engine-error class) and 25 signatures.
    """
    import itertools

    validator = _r5_validator()
    good, sell = _r7_native("BUY"), _r7_native("SELL")
    expected = {
        (reason, *proj)
        for reason, projections in prov.L1_STAGE_HISTORY_SIGNATURES.items()
        for proj in projections
    }
    assert len(expected) == 25
    raw_triples = list(itertools.product((0, 1, 14, None), repeat=3))
    assert len(raw_triples) == 64

    def _cls(code: Any, stage: int) -> str:
        if code is None:
            return "missing"
        if code == 0:
            return "ok"
        return "eod" if code == 1 and stage != 1 else "err"

    histories = {tuple(_cls(c, i) for i, c in enumerate(t)) for t in raw_triples}
    assert len(histories) == 4 * 3 * 4 == 48
    first: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for codes in raw_triples:
        z = copy.deepcopy(sell)
        z["order_receipts"][4].update(zip(_R9_RC_KEYS, codes, strict=True))
        rec = prov.build_l1_replay_audit_v2(z)["order_outcomes"][4]
        first.setdefault(tuple(rec[k] for k in _R9_SIG_KEYS), codes)
    assert set(first) == expected
    for sig, codes in first.items():
        if sig[0] is None:
            continue
        failing = copy.deepcopy(sell)
        failing["order_receipts"][4].update(zip(_R9_RC_KEYS, codes, strict=True))
        for kind, doc, leg in _r9_arrangements(good, sell, failing):
            outcome = doc["legs"][leg]["SHORT"]["l1"]["replay_audit"]["order_outcomes"][4]
            assert tuple(outcome[k] for k in _R9_SIG_KEYS) == sig, (kind, codes)
            assert doc["promotion_eligible"] is (kind != "standalone")
            _r5_assert_all_four_accept(doc, validator)


def test_r9_p1_3_unreachable_stage_histories_rejected_everywhere() -> None:
    """P1-3: contradictory stage/flag combinations fail RRRR in every audit arrangement."""
    import itertools

    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    outcome_schema = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/l1_order_outcome", "$defs": schema["$defs"]}
    )
    # Exhaustive record level: model and standalone schema accept exactly the reachable set.
    stages = (None, "initial_elapse", "order_submission", "final_elapse")
    accepted = 0
    for reason in prov.GATE1_INELIGIBLE_REASONS_V2:
        for sig in itertools.product(stages, (False, True), (False, True), (False, True)):
            record = _r9_outcome_record(reason, sig)
            ok = sig in prov.L1_REASON_STAGE_SIGNATURES[reason]
            accepted += ok
            assert outcome_schema.is_valid(record) is ok, (reason, sig)
            if ok:
                prov.L1OrderOutcomeV2.model_validate(record)
            else:
                with pytest.raises(ValidationError):
                    prov.L1OrderOutcomeV2.model_validate(record)
    # R10 P1-3: the 3 set-only reasons admit no per-order history (5 evidence reasons x 16).
    assert accepted == 5 * 16 + 5 * 1 + 25 - 1
    # Document level: Sentinel's R8 wire edges plus complements, in all three arrangements.
    validator = _r5_validator()
    good, sell = _r7_native("BUY"), _r7_native("SELL")
    order = sell["order_receipts"][4]
    rc = dict.fromkeys(_R9_RC_KEYS, 0)
    cases: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (rc | {"final_elapse_rc": 14}, {"engine_error": True, "end_of_data": True}),
        (rc | {"final_elapse_rc": 14}, {"missing_return_code": True}),
        (rc | {"final_elapse_rc": 1}, {"engine_error": True, "end_of_data": True}),
        (rc | {"final_elapse_rc": 1}, {"missing_return_code": True}),
        (rc | {"final_elapse_rc": None}, {"failing_stage": "final_elapse", "engine_error": True}),
        (rc | {"final_elapse_rc": None}, {"failing_stage": "final_elapse", "end_of_data": True}),
        (
            rc | {"final_elapse_rc": None},
            {"failing_stage": "order_submission", "engine_error": True, "end_of_data": True},
        ),
        (
            rc | {"initial_elapse_rc": None},
            {"failing_stage": "initial_elapse", "engine_error": True},
        ),
        (rc | {"initial_elapse_rc": 1, "final_elapse_rc": 14}, {"missing_return_code": True}),
        (rc | {"order_submit_rc": 14, "final_elapse_rc": 1}, {"failing_stage": "final_elapse"}),
        (
            rc | {"order_submit_rc": None, "final_elapse_rc": 14},
            {"engine_error": False, "end_of_data": True, "failing_stage": "order_submission"},
        ),
        (rc | {"order_submit_rc": 14}, {"missing_return_code": True}),
        (rc | {"initial_elapse_rc": 14}, {"missing_return_code": True}),
        (rc | {"initial_elapse_rc": 1}, {"missing_return_code": True}),
        # Non-return-code reasons cannot hide an impossible history either.
        (
            {"replay_clock_end_ns": order["requested_horizon_end_ns"] + 1},
            {"failing_stage": "initial_elapse", "engine_error": True},
        ),
        (
            {"exec_qty": 0.0} if order["passive_filled"] else {"exec_qty": 1.0},
            {"missing_return_code": True},
        ),
        (
            {"side": None},
            {"failing_stage": "final_elapse", "engine_error": True, "end_of_data": True},
        ),
    ]
    reachable = {(r, *p) for r, ps in prov.L1_STAGE_HISTORY_SIGNATURES.items() for p in ps}
    for receipt_patch, patch in cases:
        failing = copy.deepcopy(sell)
        failing["order_receipts"][4].update(receipt_patch)
        for kind, doc, leg in _r9_arrangements(good, sell, failing):
            _r5_assert_all_four_accept(doc, validator)
            mut = copy.deepcopy(doc)
            outcome = mut["legs"][leg]["SHORT"]["l1"]["replay_audit"]["order_outcomes"][4]
            assert outcome["ineligible_reason"] is not None, (kind, receipt_patch)
            outcome.update(patch)
            sig = tuple(outcome[k] for k in _R9_SIG_KEYS)
            assert sig not in reachable, (kind, sig)
            assert sig[1:] not in prov.L1_REASON_STAGE_SIGNATURES[sig[0]], (kind, sig)
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)


def test_r10_p1_1_explicit_selection_outranks_competing_cache() -> None:
    """P1-1: a cache never widens, narrows or replaces an explicit selection (both spellings)."""
    validator = _r5_validator()
    kw = _r9_es_kwargs()
    q, t = kw["l1_quotes_df"], kw["l1_trades_df"]
    entries = [_R8_BASE + (i + 1) * 2 * 10**9 for i in range(16)]
    slices = [("NVDA", q, t, e) for e in entries]
    es = res.evaluate_early_second_six_gate_falsification
    for pf in (False, True):
        cache = {
            side: res.evaluate_hftbacktest_multi_order_markout(
                slices, side=leg, horizon_ns=2 * 10**9, partial_fill=pf
            )
            for side, leg in (("LONG", "BUY"), ("SHORT", "SELL"))
        }
        assert all(c["orders_evaluated"] == c["passive_fills"] == 16 for c in cache.values())
        for cache_kw in ("precomputed_l1_markout_by_leg", "precomputed_l1_markout"):
            supplied = {cache_kw: cache}
            for sel, n in ((None, 16), (slices, 16)):
                out = es(**kw, **supplied, l1_slices=sel)
                assert out["promoted"] is True, (pf, cache_kw, n)
                # An omitted or exactly matching selection reuses the cached receipts as-is.
                assert (
                    out["l1_markout"]["LONG"]["exchange_model"] == cache["LONG"]["exchange_model"]
                )
                assert (
                    out["l1_markout"]["LONG"]["order_receipts"] == cache["LONG"]["order_receipts"]
                )
                doc = prov.build_unified_sota_backtest_manifest_v2(
                    _build_full_manifest_v2_payload(
                        window="FIT",
                        synthetic=False,
                        l1_buy=out["l1_markout"]["LONG"],
                        l1_sell=out["l1_markout"]["SHORT"],
                    )
                )
                assert doc["promotion_eligible"] is True
                _r5_assert_all_four_accept(doc, validator)
            for sel, n in (([], 0), ((), 0), (slices[:1], 1), (slices[::-1][:2], 2)):
                out = es(**kw, **supplied, l1_slices=sel)
                long_rec, short_rec = out["l1_markout"]["LONG"], out["l1_markout"]["SHORT"]
                assert out["promoted"] is False, (pf, cache_kw, n)
                assert long_rec["orders_evaluated"] == short_rec["orders_evaluated"] == n
                assert [o["entry_ts_ns"] for o in long_rec["order_receipts"]] == [s[3] for s in sel]
                assert all(v["verdict"] == "DISCARD" for v in out["legs"].values())
                truthful = prov.build_unified_sota_backtest_manifest_v2(
                    _build_full_manifest_v2_payload(
                        window="FIT", synthetic=False, l1_buy=long_rec, l1_sell=short_rec
                    )
                )
                assert truthful["promotion_eligible"] is False
                _r5_assert_all_four_accept(truthful, validator)
                _assert_all_four_manifest_interfaces_reject(
                    _r6_replace_audit(_r5_promoted_doc(), "LONG", long_rec), validator
                )
    # Two explicit selectors on the lower API compete -> fail closed before any engine work.
    with pytest.raises(ValueError, match="either slices or entry_timestamps_ns"):
        res.evaluate_hftbacktest_multi_order_markout(
            slices, entry_timestamps_ns=entries, side="BUY", horizon_ns=2 * 10**9
        )


def _r10_complete_receipts(pf: bool) -> dict[str, Any]:
    q, t = _build_prewall_l1_frames(side="BUY")
    entries = [o["entry_ts_ns"] for o in _r7_native("BUY")["order_receipts"][:16]]
    complete = _r8_native("BUY", pf, n_entries=16)
    complete["order_receipts"] = [
        res.evaluate_hftbacktest_queue_markout(
            q, t, symbol="NVDA", entry_ts_ns=e, horizon_ns=_FIXED_HORIZON_NS, partial_fill=pf
        )
        for e in entries
    ]
    return complete


def test_r10_p1_2_every_requested_size_spelling_is_validated_and_agrees() -> None:
    """P1-2: `qty` / `order_qty` / `requested_qty` are one requested size, strictly reconciled."""
    validator = _r5_validator()
    sell = _r7_native("SELL")
    assert res.GATE1_REQUESTED_QTY_KEYS == ("qty", "order_qty", "requested_qty")
    for pf in (False, True):
        complete = _r10_complete_receipts(pf)
        for field in res.GATE1_REQUESTED_QTY_KEYS:
            good = copy.deepcopy(complete)
            last = good["order_receipts"][-1]
            del last["qty"]
            last[field] = 1.0
            _r7_assert_promoted_everywhere(good, sell, validator)
            for bad_size in (0, 0.5):
                bad = copy.deepcopy(good)
                bad["order_receipts"][-1][field] = bad_size
                assert res.verify_gate1_fixed_horizon_eligibility(bad["order_receipts"]) == (
                    False,
                    "order_receipt_fill_mismatch",
                )
                _r7_assert_discarded_everywhere(bad, sell, "order_receipt_fill_mismatch", validator)
        one = complete["order_receipts"][0]
        agreeing = (
            {"order_qty": 1.0},
            {"requested_qty": 1},
            {"order_qty": 1.0, "requested_qty": 1.0},
            {"qty": 4.0, "order_qty": 4, "requested_qty": 4.0, "fill_ratio": 0.25},
        )
        for patch in agreeing:
            assert res.verify_gate1_fixed_horizon_eligibility(one | patch) == (True, None), patch
        for patch in (
            {"order_qty": 2.0},
            {"requested_qty": 0.5},
            {"order_qty": 1.0, "requested_qty": 2.0},
            *(
                {key: bad}
                for key in ("order_qty", "requested_qty")
                for bad in (None, True, "1", float("nan"), float("inf"), -1.0, 0.0)
            ),
        ):
            assert res.verify_gate1_fixed_horizon_eligibility(one | patch) == (
                False,
                "order_receipt_fill_mismatch",
            ), patch
        # Truly compact receipts (no requested size at all) stay valid.
        compact = {k: v for k, v in one.items() if k not in ("qty", "fill_ratio")}
        assert res.verify_gate1_fixed_horizon_eligibility(compact) == (True, None)


def test_r10_p2_1_finite_numpy_scalars_are_quantities_bools_are_not() -> None:
    """P2-1: finite NumPy real scalars validate like floats on all three callers."""
    validator = _r5_validator()
    good, sell = _r7_native("BUY"), _r7_native("SELL")
    passing = (
        (np.float64(1), 1.0, np.float64(1)),
        (np.float32(1), 1.0, 1.0),
        (np.int64(1), 1.0, 1.0),
        (1.0, 1.0, np.float32(1)),
        (1.0, np.float32(1), 1.0),
        (np.int32(4), np.float32(1), np.float32(0.25)),
        (Decimal("1"), Decimal("1"), Decimal("1.0")),
        (*json.loads("[1, 1.0, 1]"),),
        (1.0, float(np.nextafter(1.0, 2.0)), 1.0),
    )
    for q, e, ratio in passing:
        z = copy.deepcopy(good)
        z["order_receipts"][-1].update(qty=q, exec_qty=e, fill_ratio=ratio)
        assert res.verify_gate1_fixed_horizon_eligibility(z["order_receipts"][-1]) == (True, None)
        _r7_assert_promoted_everywhere(z, sell, validator)
    rejecting = (
        (True, 1, 1),
        (np.bool_(True), 1.0, 1.0),
        (1.0, np.bool_(True), 1.0),
        (1.0, 1.0, np.bool_(True)),
        ("1", 1, 1),
        (np.float64("nan"), 1.0, 1.0),
        (1.0, np.float32("inf"), 1.0),
        (1.0, 1.000000002, 1.0),
    )
    for q, e, ratio in rejecting:
        z = copy.deepcopy(good)
        z["order_receipts"][-1].update(qty=q, exec_qty=e, fill_ratio=ratio)
        assert res.verify_gate1_fixed_horizon_eligibility(z["order_receipts"][-1]) == (
            False,
            "order_receipt_fill_mismatch",
        ), (q, e, ratio)
        assert _r7_callers(z, sell) == ("DISCARD", "DISCARD", False)
    z = copy.deepcopy(good)
    z["order_receipts"][-1].update(order_qty=np.float32(1), fill_ratio=np.float32(1))
    _r7_assert_promoted_everywhere(z, sell, validator)


def test_r10_p1_3_set_only_reasons_never_per_order_and_stage_reasons_backed() -> None:
    """P1-3: per-order vs set-only scopes on all four interfaces and three arrangements."""
    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    outcome_schema = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/l1_order_outcome", "$defs": schema["$defs"]}
    )
    audit_schema = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/l1_replay_audit", "$defs": schema["$defs"]}
    )
    assert set(prov.L1_SET_ONLY_REASONS) == {
        "order_receipt_count_mismatch",
        "order_horizon_mismatch",
        "order_exchange_model_mismatch",
    }
    assert len(prov.L1_PER_ORDER_ONLY_REASONS) == 16
    assert set(prov.L1_PER_ORDER_ONLY_REASONS) | set(prov.L1_SET_LEVEL_REASONS) == set(
        prov.GATE1_INELIGIBLE_REASONS_V2
    )
    for reason in prov.L1_SET_ONLY_REASONS:
        record = _r9_outcome_record(reason, (None, False, False, False))
        assert not outcome_schema.is_valid(record)
        with pytest.raises(ValidationError, match="set-only"):
            prov.L1OrderOutcomeV2.model_validate(record)
    validator = _r5_validator()
    good, sell = _r7_native("BUY"), _r7_native("SELL")
    # (1) Genuine set-only failures: every order stays individually eligible -> AAAA.
    eligible_audits = []
    for reason in prov.L1_SET_ONLY_REASONS:
        mixed = copy.deepcopy(sell)
        o = mixed["order_receipts"][4]
        if reason == "order_horizon_mismatch":
            o["markout_horizon_ns"] += 1
            o["requested_horizon_end_ns"] += 1
            o["replay_clock_end_ns"] += 1
        elif reason == "order_exchange_model_mismatch":
            o["exchange_model"] = next(
                x for x in res.HFTBACKTEST_EXCHANGE_MODELS if x != o["exchange_model"]
            )
        else:
            mixed["orders_evaluated"] += 1
        assert res.verify_gate1_fixed_horizon_eligibility(mixed) == (False, reason)
        audit = prov.build_l1_replay_audit_v2(mixed)
        assert all(x["gate1_eligible"] for x in audit["order_outcomes"])
        assert audit["gate1_ineligible_reasons"] == [reason]
        assert audit_schema.is_valid(audit)
        eligible_audits.append((reason, mixed))
        for _kind, doc, _leg in _r9_arrangements(good, sell, mixed):
            _r5_assert_all_four_accept(doc, validator)
    # (2) A genuine final engine error relabelled with a set-only reason -> RRRR everywhere.
    failing = copy.deepcopy(sell)
    failing["order_receipts"][4]["final_elapse_rc"] = 14
    for reason in prov.L1_SET_ONLY_REASONS:
        for _kind, doc, leg in _r9_arrangements(good, sell, failing):
            _r5_assert_all_four_accept(doc, validator)
            mut = copy.deepcopy(doc)
            a = mut["legs"][leg]["SHORT"]["l1"]["replay_audit"]
            a["order_outcomes"][4]["ineligible_reason"] = reason
            a["gate1_ineligible_reasons"] = [reason]
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
    # (3) Every per-order-only reason claimed by the set with no order carrying it -> RRRR; the
    # set-level reasons stay expressible with all orders eligible.
    horizon_mixed = eligible_audits[
        [r for r, _ in eligible_audits].index("order_horizon_mismatch")
    ][1]
    for _kind, doc, leg in _r9_arrangements(good, sell, horizon_mixed):
        for reason in prov.GATE1_INELIGIBLE_REASONS_V2:
            mut = copy.deepcopy(doc)
            a = mut["legs"][leg]["SHORT"]["l1"]["replay_audit"]
            assert all(x["gate1_eligible"] for x in a["order_outcomes"])
            a["gate1_ineligible_reasons"] = [reason]
            if reason in prov.L1_PER_ORDER_ONLY_REASONS:
                assert not audit_schema.is_valid(a), reason
                with pytest.raises(ValidationError, match="no order outcome carries"):
                    prov.L1ReplayAuditV2.model_validate(a)
                if reason in ("engine_error:final_elapse", "end_of_data:initial_elapse"):
                    _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
            else:
                assert audit_schema.is_valid(a), reason
                prov.L1ReplayAuditV2.model_validate(a)
    # (4) Producer: a nested aggregate standing in for one order is malformed per-order evidence.
    nested = copy.deepcopy(sell)
    nested["order_receipts"][4] = copy.deepcopy(sell)
    audit = prov.build_l1_replay_audit_v2(nested)
    assert audit["order_outcomes"][4]["ineligible_reason"] == "missing_replay_evidence"
    prov.L1ReplayAuditV2.model_validate(audit)
    assert audit_schema.is_valid(audit)


def test_r11_p1_1_cache_reuse_binds_direction_horizon_frames_and_preflight() -> None:
    """P1-1: a cache never overrides the requested side, horizon, frames or pre-wall preflight."""
    from unittest.mock import patch

    validator = _r5_validator()
    kw = _r9_es_kwargs()
    q, t = kw["l1_quotes_df"], kw["l1_trades_df"]
    h = 2 * 10**9
    slices = [("NVDA", q, t, _R8_BASE + (j + 1) * h) for j in range(16)]
    empty_trades = [(a, q0, t0.head(0), e) for a, q0, t0, e in slices]

    def es(**k: Any) -> dict[str, Any]:
        return res.evaluate_early_second_six_gate_falsification(**k)

    def fills(out: dict[str, Any]) -> tuple[int, int]:
        return tuple(out["l1_markout"][k].get("passive_fills", 0) for k in ("LONG", "SHORT"))

    for pf in (False, True):
        cache = {
            k: res.evaluate_hftbacktest_multi_order_markout(
                slices,
                side=leg,
                horizon_ns=h,
                partial_fill=pf,
                include_latency_sensitivity=False,
                include_prob_queue_sensitivity=False,
            )
            for k, leg in (("LONG", "BUY"), ("SHORT", "SELL"))
        }
        for key in ("precomputed_l1_markout_by_leg", "precomputed_l1_markout"):
            supplied = {key: cache}
            # Matching explicit selection: identities, horizon and frame digests all agree.
            out = es(**kw, **supplied, l1_slices=slices)
            assert out["promoted"] is True and fills(out) == (16, 16)
            assert out["l1_markout"]["LONG"]["order_receipts"] == cache["LONG"]["order_receipts"]
            for params, sel, want in (
                ({"l1_side": "BUY"}, slices, (16, 0)),
                ({"l1_side": "SELL"}, slices, (0, 16)),
                ({"l1_side": "LONG"}, slices, (16, 0)),
                ({"l1_markout_horizon_ns": 1}, slices, (0, 0)),
                ({}, empty_trades, (0, 0)),
                ({"l1_side": "BUY"}, None, (16, 0)),
                ({"l1_side": "SHORT"}, None, (0, 16)),
                ({"l1_markout_horizon_ns": 1}, None, (0, 0)),
            ):
                out = es(**(kw | params), **supplied, l1_slices=sel)
                assert out["promoted"] is False, (pf, key, params)
                assert fills(out) == want, (pf, key, params, fills(out))
            # Omitted selection with no side/horizon request keeps the valid cache path.
            out = es(**kw, **supplied)
            assert out["promoted"] is True and fills(out) == (16, 16)
            # A stored result from the old event order states none, or another one.
            both = np.array([res.L1_EVENT_ORDER] * 2)
            for stated in ({}, *({"event_order": x} for x in ("quote-first", np.ma.masked, both))):
                old = copy.deepcopy(cache)
                for order in old["LONG"]["order_receipts"] + old["SHORT"]["order_receipts"]:
                    del order["event_order"]
                    order |= stated
                assert prov.build_l1_replay_audit_v2(old["LONG"])["event_order"] is None
                out = es(**kw, **{key: old})
                assert out["promoted"] is False
                assert set(out["gate1_promotion_ineligible_reason_by_leg"].values()) == {
                    "missing_replay_evidence"
                }
        # Every cached order is bound to the exact replayed frame content.
        assert all(len(o["replay_input_sha256"]) == 64 for o in cache["LONG"]["order_receipts"])
        horizon_mm = es(**(kw | {"l1_markout_horizon_ns": 1}), precomputed_l1_markout_by_leg=cache)
        assert horizon_mm["l1_markout"]["LONG"]["error"] == "precomputed_l1_horizon_mismatch"
        long_rec = es(**(kw | {"l1_side": "BUY"}), **{"precomputed_l1_markout": cache})[
            "l1_markout"
        ]["SHORT"]
        assert long_rec["passive_fills"] == 0
        _assert_all_four_manifest_interfaces_reject(
            _r6_replace_audit(
                _r5_promoted_doc(),
                "LONG",
                es(**(kw | {"l1_markout_horizon_ns": 1}), l1_slices=slices, **{key: cache})[
                    "l1_markout"
                ]["LONG"],
            ),
            validator,
        )
    # A stored manifest must state the event order too, neither missing nor null.
    for stated in ({}, {"event_order": None}):
        doc = _r5_promoted_doc()
        audit = doc["legs"]["primary"]["LONG"]["l1"]["replay_audit"]
        assert audit.pop("event_order") == res.L1_EVENT_ORDER
        audit |= stated
        _assert_all_four_manifest_interfaces_reject(_r5_reseal(doc), validator)
    # Pre-wall preflight runs before any reuse (lowered synthetic wall, +1 ns past it).
    cache = es(l1_slices=slices, **kw)["l1_markout"]
    wall = max(q["t_ns"].max(), t["t_ns"].max()) + res.FEED_LATENCY_NS + 5
    assert wall < disc.DISCOVERY_WALL_UTC_NS
    extra = q.tail(1).with_columns(
        pl.lit(wall - res.FEED_LATENCY_NS + 1).alias("t_ns").cast(pl.Int64)
    )
    late_q = pl.concat([q, extra])
    late = [(sym, late_q, ts, e) for sym, _q, ts, e in slices]
    raw = {k: v for k, v in kw.items() if k not in ("l1_quotes_df", "l1_trades_df")}
    with patch.object(disc, "DISCOVERY_WALL_UTC_NS", wall):
        assert es(l1_slices=slices, **raw, precomputed_l1_markout_by_leg=cache)["promoted"] is True
        for call in (
            lambda: es(l1_slices=late, **raw),
            lambda: es(l1_slices=late, **raw, precomputed_l1_markout_by_leg=cache),
            lambda: es(l1_slices=late, **raw, precomputed_l1_markout=cache),
            lambda: es(
                **raw, l1_quotes_df=late_q, l1_trades_df=t, precomputed_l1_markout_by_leg=cache
            ),
            lambda: res.evaluate_six_gate_falsification(
                bars_df=pl.DataFrame(),
                signals_by_ts=None,
                n_trials_total=10,
                pbo=0.1,
                precomputed_bt_1x=SimpleNamespace(trade_returns=[0.01] * 64, total_return_pct=1.0),
                precomputed_bt_2x=SimpleNamespace(trade_returns=[0.01] * 64, total_return_pct=1.0),
                precomputed_l1_markout=cache["LONG"],
                l1_quotes_df=late_q,
                l1_trades_df=t,
            ),
        ):
            with pytest.raises(disc.PreWallViolationError):
                call()


def test_r11_p1_2_numpy_durations_and_non_real_kinds_are_never_quantities() -> None:
    """P1-2: only NumPy kinds i/u/f are quantities; timedelta64/datetime64 & co are rejected."""
    validator = _r5_validator()
    sell = _r7_native("SELL")
    bad_values = (
        np.timedelta64(1, "ns"),
        np.timedelta64(1, "D"),
        np.datetime64("2000-01-01"),
        np.complex128(1),
        np.str_("1"),
        np.bool_(True),
    )
    for pf in (False, True):
        base = _r10_complete_receipts(pf)
        for key in ("qty", "order_qty", "requested_qty", "exec_qty", "fill_ratio"):
            for value in bad_values:
                z = copy.deepcopy(base)
                o = z["order_receipts"][-1]
                if key in ("order_qty", "requested_qty"):
                    del o["qty"]
                o[key] = value
                assert res.verify_gate1_fixed_horizon_eligibility(o) == (
                    False,
                    "order_receipt_fill_mismatch",
                ), (pf, key, value)
                if value.dtype.kind == "m" and value == np.timedelta64(1, "ns"):
                    _r7_assert_discarded_everywhere(
                        z, sell, "order_receipt_fill_mismatch", validator
                    )
        for value in (
            np.int64(1),
            np.uint64(1),
            np.float32(1),
            np.float64(1),
            Decimal("1"),
            1,
            1.0,
        ):
            z = copy.deepcopy(base)
            z["order_receipts"][-1]["qty"] = value
            _r7_assert_promoted_everywhere(z, sell, validator)
        one = base["order_receipts"][0]
        for patch in (
            {"exec_qty": float(np.nextafter(1.0, 2.0))},
            {"qty": np.uint64(4), "fill_ratio": np.float64(0.25)},
        ):
            assert res.verify_gate1_fixed_horizon_eligibility(one | patch) == (True, None)
    mean_bad = copy.deepcopy(_r7_native("BUY"))
    mean_bad["mean_fill_ratio"] = np.timedelta64(1, "ns")
    assert _r7_callers(mean_bad, sell) == ("DISCARD", "DISCARD", False)


def test_r11_p1_3_at_most_one_unbacked_aggregate_diagnosis_per_audit() -> None:
    """P1-3: two distinct unbacked aggregate diagnoses are mutually exclusive everywhere."""
    import itertools

    schema = prov.load_unified_sota_backtest_manifest_v2_schema()
    audit_schema = jsonschema.Draft202012Validator(
        {"$ref": "#/$defs/l1_replay_audit", "$defs": schema["$defs"]}
    )
    validator = _r5_validator()
    good, sell = _r7_native("BUY"), _r7_native("SELL")
    mixed = copy.deepcopy(sell)
    o = mixed["order_receipts"][4]
    o["markout_horizon_ns"] += 1
    o["requested_horizon_end_ns"] += 1
    o["replay_clock_end_ns"] += 1
    assert res.verify_gate1_fixed_horizon_eligibility(mixed) == (False, "order_horizon_mismatch")
    eligible_audit = prov.build_l1_replay_audit_v2(mixed)
    assert all(x["gate1_eligible"] for x in eligible_audit["order_outcomes"])
    # Audit level, exhaustive over the 5 set-level reasons: singles accept, every pair rejects.
    for reason in prov.L1_SET_LEVEL_REASONS:
        a = eligible_audit | {"gate1_ineligible_reasons": [reason]}
        assert audit_schema.is_valid(a), reason
        prov.L1ReplayAuditV2.model_validate(a)
    for pair in itertools.combinations(prov.L1_SET_LEVEL_REASONS, 2):
        a = eligible_audit | {
            "gate1_ineligible_reasons": [r for r in prov.GATE1_INELIGIBLE_REASONS_V2 if r in pair]
        }
        assert not audit_schema.is_valid(a), pair
        with pytest.raises(ValidationError, match="more than one aggregate diagnosis"):
            prov.L1ReplayAuditV2.model_validate(a)
    # Document level, all three arrangements: the 3 set-only pairs and pairs with unbacked
    # missing_replay_evidence / order_receipt_fill_mismatch -> RRRR; the truthful single -> AAAA.
    pairs = [
        *itertools.combinations(prov.L1_SET_ONLY_REASONS, 2),
        ("order_horizon_mismatch", "missing_replay_evidence"),
        ("order_horizon_mismatch", "order_receipt_fill_mismatch"),
        ("missing_replay_evidence", "order_receipt_fill_mismatch"),
    ]
    for _kind, doc, leg in _r9_arrangements(good, sell, mixed):
        _r5_assert_all_four_accept(doc, validator)
        for pair in pairs:
            mut = copy.deepcopy(doc)
            mut["legs"][leg]["SHORT"]["l1"]["replay_audit"]["gate1_ineligible_reasons"] = [
                r for r in prov.GATE1_INELIGIBLE_REASONS_V2 if r in pair
            ]
            _assert_all_four_manifest_interfaces_reject(_r5_reseal(mut), validator)
    # Genuine multiple per-order failures plus one set-only diagnosis stay AAAA.
    multi = copy.deepcopy(mixed)
    multi["order_receipts"][6]["final_elapse_rc"] = 14
    multi["order_receipts"][7]["initial_elapse_rc"] = 1
    multi["order_receipts"][8]["exec_qty"] = (
        0.0 if multi["order_receipts"][8]["passive_filled"] else 1.0
    )
    audit = prov.build_l1_replay_audit_v2(multi)
    assert audit["gate1_ineligible_reasons"] == [
        "end_of_data:initial_elapse",
        "engine_error:final_elapse",
        "order_horizon_mismatch",
        "order_receipt_fill_mismatch",
    ]
    carried = {x["ineligible_reason"] for x in audit["order_outcomes"]}
    assert [r for r in audit["gate1_ineligible_reasons"] if r not in carried] == [
        "order_horizon_mismatch"
    ]
    assert audit_schema.is_valid(audit)
    for _kind, doc, _leg in _r9_arrangements(good, sell, multi):
        _r5_assert_all_four_accept(doc, validator)
