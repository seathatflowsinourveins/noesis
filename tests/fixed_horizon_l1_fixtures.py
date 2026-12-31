"""Shared synthetic L1 receipts carrying complete fixed-horizon Gate-1 replay evidence (R5).

Positive Gate-1 fixtures must supply an explicit side, realistic `events_replayed`, and the
three-call hftbacktest evidence that `tier0_sota.research.verify_gate1_fixed_horizon_eligibility`
re-derives (prespecified horizon, initial elapse / submission / final elapse return codes all 0,
requested endpoint reached, valid two-sided book, recorded exchange model).
"""

from __future__ import annotations

from typing import Any

_T0_NS = 1_787_000_000_000_000_000


def fixed_horizon_l1_receipt(
    side: str,
    *,
    fills: int = 16,
    markout_bps: float = 2.0,
    horizon_ns: int = 1_000_000_000,
    exchange_model: str = "NoPartialFillExchange",
    events_per_order: int = 80,
) -> dict[str, Any]:
    """Aggregate receipt with `fills` filled orders, each fully audited at a fixed horizon."""
    orders = [
        {
            "side": side,
            "entry_ts_ns": _T0_NS + i * 60_000_000_000,
            "entry_outside_tape": False,
            "passive_order_submitted": True,
            "passive_filled": True,
            "exec_qty": 1.0,
            "markout_horizon_ns": horizon_ns,
            "horizon_start_ts_ns": _T0_NS + i * 60_000_000_000,
            "clock_after_order_submit_ns": _T0_NS + i * 60_000_000_000 + 200_000,
            "requested_horizon_end_ns": _T0_NS + i * 60_000_000_000 + horizon_ns,
            "replay_clock_end_ns": _T0_NS + i * 60_000_000_000 + horizon_ns,
            "initial_elapse_rc": 0,
            "order_submit_rc": 0,
            "final_elapse_rc": 0,
            "horizon_best_bid": 100.0,
            "horizon_best_ask": 100.02,
            "exchange_model": exchange_model,
            "event_order": "trade-first",
        }
        for i in range(fills)
    ]
    return {
        "side": side,
        "passive_order_submitted": True,
        "passive_orders_submitted": fills,
        "orders_evaluated": fills,
        "passive_fills": fills,
        "fill_rate": 1.0,
        "markout_bps": markout_bps,
        "mean_markout_bps": markout_bps,
        "markout_observable": True,
        "events_replayed": events_per_order * fills,
        "exchange_model": exchange_model,
        "markout_horizon_ns": horizon_ns,
        "order_receipts": orders,
    }
