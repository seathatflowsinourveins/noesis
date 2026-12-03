"""Unified Paper Farm performance manifest, TCA aggregation & OTel/Prometheus telemetry."""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from weakref import WeakKeyDictionary

import duckdb
import polars as pl
from opentelemetry.metrics import Observation
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    InMemoryMetricReader,
    MetricReader,
    PeriodicExportingMetricReader,
)
from opentelemetry.sdk.resources import Resource
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest

from tier0_sota import engine as eng
from tier0_sota.live.compounding_feedback import atomic_write_text
from tier0_sota.live.paper_farm import (
    _NY_TZ,
    ALPACA_LANE_PROFILES,
    CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX,
    IBKR_PAPER_ACCOUNT,
    MICRO_LIVE_ORIGIN_PREFIX,
    _duckdb_filename,
    daily_fuse_tripped,
    default_manifest_dir,
    open_bounded_duckdb,
)

ALL_FARM_ACCOUNTS: tuple[str, ...] = (*ALPACA_LANE_PROFILES.keys(), IBKR_PAPER_ACCOUNT)
LIVE_LANE_PERFORMANCE_MANIFEST_SCHEMA = "tier0.live-lane-performance-manifest.v1"
LIVE_LANE_PERFORMANCE_MANIFEST_FILENAME = "live_lane_performance_manifest.json"
_DEC_ZERO = Decimal("0")


def _atomic_write_text(path: Path, text: str) -> None:
    atomic_write_text(path, text)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with trailing newline."""
    _atomic_write_text(path, json.dumps(payload, indent=2) + "\n")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    atomic_write_json(path, payload)


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _percentile_decimal(values: list[Decimal], quantile: Decimal) -> Decimal:
    """Deterministic linear-interpolated Decimal quantile (returns 0 on empty)."""
    if not values:
        return _DEC_ZERO
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = quantile * Decimal(len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - Decimal(lo)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def _mean_decimal(values: list[Decimal]) -> Decimal:
    if not values:
        return _DEC_ZERO
    return sum(values, _DEC_ZERO) / Decimal(len(values))


def _to_dec(val: Any) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def _summarize_tca_fill_details(details: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Perold order-level, notional-weighted, and liquid >=$10 TCA metrics in Decimal."""
    if not details:
        return {
            "unique_orders_count": 0,
            "order_mean_is_bps": 0.0,
            "order_median_is_bps": 0.0,
            "notional_weighted_is_bps": 0.0,
            "mean_execution_bps": 0.0,
            "order_mean_execution_bps": 0.0,
            "mean_delay_bps": 0.0,
            "liquid_ge10_fills_count": 0,
            "liquid_ge10_orders_count": 0,
            "liquid_ge10_mean_is_bps": 0.0,
            "liquid_ge10_order_mean_is_bps": 0.0,
            "liquid_ge10_notional_weighted_is_bps": 0.0,
        }

    def _agg(sub: list[dict[str, Any]]) -> tuple[int, Decimal, Decimal, Decimal, Decimal, Decimal]:
        if not sub:
            return 0, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO
        by_order: dict[tuple[str, str], list[dict[str, Any]]] = {}
        notional_sum = _DEC_ZERO
        notional_is_num = _DEC_ZERO
        all_is_vals: list[Decimal] = []
        for idx, row in enumerate(sub):
            oid = str(row.get("broker_order_id") or f"row-{idx}")
            acct = str(row.get("account") or "")
            by_order.setdefault((acct, oid), []).append(row)
            qty_d = _opt_dec(row.get("filled_qty"))
            px_d = _opt_dec(row.get("fill_price"))
            is_d = _opt_dec(row.get("is_bps"))
            if is_d is not None:
                all_is_vals.append(is_d)
            if (
                qty_d is not None
                and px_d is not None
                and is_d is not None
                and qty_d > _DEC_ZERO
                and px_d > _DEC_ZERO
            ):
                notional = qty_d * px_d
                notional_sum += notional
                notional_is_num += is_d * notional
        ord_is_vals: list[Decimal] = []
        ord_exec_vals: list[Decimal] = []
        for rows_o in by_order.values():
            is_w_num = _DEC_ZERO
            is_w_den = _DEC_ZERO
            is_unw: list[Decimal] = []
            ex_w_num = _DEC_ZERO
            ex_w_den = _DEC_ZERO
            ex_unw: list[Decimal] = []
            for r in rows_o:
                q_r = _opt_dec(r.get("filled_qty"))
                is_r = _opt_dec(r.get("is_bps"))
                ex_r = _opt_dec(r.get("execution_bps"))
                if is_r is not None:
                    is_unw.append(is_r)
                    if q_r is not None and q_r > _DEC_ZERO:
                        is_w_num += is_r * q_r
                        is_w_den += q_r
                if ex_r is not None:
                    ex_unw.append(ex_r)
                    if q_r is not None and q_r > _DEC_ZERO:
                        ex_w_num += ex_r * q_r
                        ex_w_den += q_r
            if is_w_den > _DEC_ZERO:
                ord_is_vals.append(is_w_num / is_w_den)
            elif is_unw:
                ord_is_vals.append(_mean_decimal(is_unw))
            if ex_w_den > _DEC_ZERO:
                ord_exec_vals.append(ex_w_num / ex_w_den)
            elif ex_unw:
                ord_exec_vals.append(_mean_decimal(ex_unw))
        nw_is = (
            (notional_is_num / notional_sum)
            if notional_sum > _DEC_ZERO
            else _mean_decimal(ord_is_vals)
        )
        return (
            len(by_order),
            _mean_decimal(ord_is_vals),
            _percentile_decimal(ord_is_vals, Decimal("0.50")),
            nw_is,
            _mean_decimal(ord_exec_vals),
            _mean_decimal(all_is_vals),
        )

    ord_n, ord_mean_is, ord_med_is, nw_is, ord_mean_exec, _ = _agg(details)
    liq_rows = [
        r
        for r in details
        if (px_r := _opt_dec(r.get("fill_price"))) is not None and px_r >= Decimal("10")
    ]
    liq_ord_n, liq_ord_is, _, liq_nw_is, _, liq_row_is = _agg(liq_rows)
    exec_vals = [v for r in details if (v := _opt_dec(r.get("execution_bps"))) is not None]
    delay_vals = [v for r in details if (v := _opt_dec(r.get("delay_bps"))) is not None]
    return {
        "unique_orders_count": ord_n,
        "order_mean_is_bps": round(float(ord_mean_is), 6),
        "order_median_is_bps": round(float(ord_med_is), 6),
        "notional_weighted_is_bps": round(float(nw_is), 6),
        "mean_execution_bps": round(float(_mean_decimal(exec_vals)), 6),
        "order_mean_execution_bps": round(float(ord_mean_exec), 6),
        "mean_delay_bps": round(float(_mean_decimal(delay_vals)), 6),
        "liquid_ge10_fills_count": len(liq_rows),
        "liquid_ge10_orders_count": liq_ord_n,
        "liquid_ge10_mean_is_bps": round(float(liq_row_is), 6),
        "liquid_ge10_order_mean_is_bps": round(float(liq_ord_is), 6),
        "liquid_ge10_notional_weighted_is_bps": round(float(liq_nw_is), 6),
    }


_FIFO_BUY_SIDES = frozenset({"BUY", "BUY_TO_COVER", "COVER", "LONG"})
_FIFO_SELL_SIDES = frozenset({"SELL", "SELL_SHORT", "SHORT", "SELL_TO_CLOSE"})


def _is_raw_non_finite(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, Decimal):
        return not value.is_finite()
    if isinstance(value, str):
        tok = value.strip().lower()
        return tok in {
            "nan",
            "+nan",
            "-nan",
            "inf",
            "+inf",
            "-inf",
            "infinity",
            "+infinity",
            "-infinity",
        }
    return False


def _validate_economic_fill_row(
    fill: Mapping[str, Any],
) -> tuple[str | None, str | None, Decimal | None, Decimal | None, str | None]:
    """Shared finite-economic validator for overall FIFO and per-origin attribution."""
    symbol = str(fill.get("symbol") or "").strip().upper()
    if not symbol:
        return None, None, None, None, "MISSING_SYMBOL"
    side = str(fill.get("side") or "").strip().upper()
    if side not in _FIFO_BUY_SIDES and side not in _FIFO_SELL_SIDES:
        return symbol, None, None, None, "INVALID_SIDE"
    raw_qty = fill.get("filled_qty")
    if _is_raw_non_finite(raw_qty):
        return symbol, side, None, None, "NON_FINITE_QTY"
    qty_d = _opt_dec(raw_qty)
    if qty_d is None or qty_d <= _DEC_ZERO:
        return symbol, side, None, None, "INVALID_QTY"
    raw_price = fill.get("fill_price")
    if _is_raw_non_finite(raw_price):
        return symbol, side, qty_d, None, "NON_FINITE_PRICE"
    price_d = _opt_dec(raw_price)
    if price_d is None or price_d <= _DEC_ZERO:
        return symbol, side, qty_d, None, "INVALID_PRICE"
    return symbol, side, qty_d, price_d, None


_CAUSAL_SEQ_INT_RE = re.compile(r"^[+-]?\d+$")


def _parse_proven_causal_seq(fill: Mapping[str, Any]) -> tuple[int | None, bool]:
    """Return ``(seq_int, malformed)`` for an explicit causal sequence on a fill.

    Never raises ``ValueError`` on malformed text such as ``'--1'``; instead marks
    ``malformed=True`` and treats ordering as unproven.
    """
    malformed = False
    for key in ("sequence_id", "event_seq", "seq_no", "fill_seq"):
        val = fill.get(key)
        if val is None:
            continue
        if isinstance(val, bool):
            malformed = True
            continue
        if isinstance(val, int):
            return val, False
        if isinstance(val, str):
            tok = val.strip()
            if not tok:
                continue
            if _CAUSAL_SEQ_INT_RE.match(tok):
                return int(tok), False
            malformed = True
            continue
        malformed = True
    return None, malformed


def _proven_causal_seq(fill: Mapping[str, Any]) -> int | None:
    """Return a proven integer causal sequence when explicitly recorded on a fill."""
    seq_val, _malformed = _parse_proven_causal_seq(fill)
    return seq_val


def _tie_group_has_unresolved_pnl(entry: Mapping[str, Any]) -> bool:
    """True when an open tie group has withheld order-dependent realized PnL."""
    if entry.get("kind") != "tie_group":
        return False
    closes = entry.get("closes") or []
    if not closes:
        return False
    partial_bookings = entry.get("partial_bookings") or []
    return len(partial_bookings) < len(closes)


def _unique_multiset_permutations(
    items: Sequence[Any],
    *,
    key_fn: Callable[[Any], Any],
    max_perms: int = 1000,
) -> tuple[list[list[Any]], bool]:
    """Generate up to ``max_perms`` unique permutations grouped by ``key_fn``."""
    buckets: dict[Any, list[Any]] = {}
    for item in items:
        buckets.setdefault(key_fn(item), []).append(item)
    keys = list(buckets.keys())
    counts = [len(buckets[k]) for k in keys]
    n_total = len(items)
    out: list[list[Any]] = []
    truncated = False
    buf: list[Any] = []

    def _bt() -> None:
        nonlocal truncated
        if truncated:
            return
        if len(buf) == n_total:
            if len(out) >= max_perms:
                truncated = True
                return
            out.append(list(buf))
            return
        for idx, k in enumerate(keys):
            if counts[idx] > 0:
                counts[idx] -= 1
                buf.append(buckets[k][counts[idx]])
                _bt()
                buf.pop()
                counts[idx] += 1
                if truncated:
                    return

    _bt()
    return out, truncated


def _evaluate_tie_group_closes(
    grp_side: int,
    grp_lots: Sequence[Mapping[str, Any]],
    closes: Sequence[tuple[Decimal, Decimal, Decimal]],
    *,
    max_perms: int = 1000,
) -> tuple[set[tuple[int, int, Decimal, Decimal, Decimal]], bool]:
    """Evaluate ``(wins, losses, gross_win, gross_loss, final_close_pnl)`` across FIFO orderings.

    Every close except the last is an earlier, separate closing fill and is classified on its
    own. The last close is the slice of the fill that settles the group; its PnL is returned
    unclassified so the caller can add that same fill's slices in other lots/groups before it
    is counted as ONE trade.
    """
    if not grp_lots or not closes:
        return {(0, 0, _DEC_ZERO, _DEC_ZERO, _DEC_ZERO)}, False
    perms, truncated = _unique_multiset_permutations(
        grp_lots,
        key_fn=lambda lot: (lot["qty"], lot["price"], lot["fee_per_unit"]),
        max_perms=max_perms,
    )
    if truncated:
        return set(), True
    outcomes: set[tuple[int, int, Decimal, Decimal, Decimal]] = set()
    last_close_idx = len(closes) - 1
    for perm in perms:
        rem_qtys: list[Decimal] = [_to_dec(lot["qty"]) for lot in perm]
        lot_meta: list[tuple[Decimal, Decimal]] = [
            (_to_dec(lot["price"]), _to_dec(lot["fee_per_unit"])) for lot in perm
        ]
        lot_idx = 0
        w_cnt = 0
        l_cnt = 0
        gw = _DEC_ZERO
        gl = _DEC_ZERO
        final_pnl = _DEC_ZERO
        for c_idx, (c_qty, c_px, c_fee) in enumerate(closes):
            rem_c = c_qty
            close_pnl = _DEC_ZERO
            while rem_c > _DEC_ZERO and lot_idx < len(rem_qtys):
                l_qty = rem_qtys[lot_idx]
                l_px, l_fee = lot_meta[lot_idx]
                sq = rem_c if rem_c <= l_qty else l_qty
                gross = (c_px - l_px) * sq if grp_side == 1 else (l_px - c_px) * sq
                close_pnl += gross - (l_fee + c_fee) * sq
                rem_c -= sq
                if l_qty - sq <= _DEC_ZERO:
                    lot_idx += 1
                else:
                    rem_qtys[lot_idx] = l_qty - sq
            if c_idx == last_close_idx:
                final_pnl = close_pnl
            elif close_pnl > _DEC_ZERO:
                w_cnt += 1
                gw += close_pnl
            elif close_pnl < _DEC_ZERO:
                l_cnt += 1
                gl += abs(close_pnl)
        outcomes.add((w_cnt, l_cnt, gw, gl, final_pnl))
    return outcomes, False


def _plain_lot_prefix(dq: Sequence[Mapping[str, Any]], qty: Decimal) -> list[dict[str, Any]] | None:
    """Slices of the first ``qty`` open shares when they are all plain (ordered) lots.

    Returns ``None`` when ``qty`` exceeds the open quantity or reaches an unordered tie group,
    i.e. whenever the earlier inventory a closing fill would hit is not strictly FIFO-known.
    """
    rem = qty
    out: list[dict[str, Any]] = []
    for entry in dq:
        if rem <= _DEC_ZERO:
            break
        if entry.get("kind") != "lot":
            return None
        lot_qty = _to_dec(entry["qty"])
        take = rem if rem <= lot_qty else lot_qty
        out.append({**entry, "qty": take})
        rem -= take
    return out if rem <= _DEC_ZERO else None


def _tied_close_trade_pnls(
    prefix: Sequence[Mapping[str, Any]],
    open_side: int,
    closes: Sequence[tuple[Decimal, Decimal, Decimal]],
) -> list[Decimal]:
    """Per-closing-fill PnL when ``closes`` hit the plain FIFO ``prefix`` in the given order."""
    rem_qtys: list[Decimal] = [_to_dec(lot["qty"]) for lot in prefix]
    lot_idx = 0
    pnls: list[Decimal] = []
    for c_qty, c_px, c_fee in closes:
        rem_c = c_qty
        close_pnl = _DEC_ZERO
        while rem_c > _DEC_ZERO and lot_idx < len(rem_qtys):
            l_qty = rem_qtys[lot_idx]
            l_px = _to_dec(prefix[lot_idx]["price"])
            l_fee = _to_dec(prefix[lot_idx]["fee_per_unit"])
            sq = rem_c if rem_c <= l_qty else l_qty
            gross = (c_px - l_px) * sq if open_side == 1 else (l_px - c_px) * sq
            close_pnl += gross - (l_fee + c_fee) * sq
            rem_c -= sq
            if l_qty - sq <= _DEC_ZERO:
                lot_idx += 1
            else:
                rem_qtys[lot_idx] = l_qty - sq
        pnls.append(close_pnl)
    return pnls


def _combine_settlement_outcomes(
    base_win: int,
    base_loss: int,
    base_gw: Decimal,
    base_gl: Decimal,
    outcome_groups: Sequence[set[tuple[int, int, Decimal, Decimal]]],
    *,
    max_states: int = 2048,
) -> tuple[set[tuple[int, int, Decimal, Decimal]], bool]:
    """Combine deterministic totals with ambiguous settled tie-group outcome sets."""
    states: set[tuple[int, int, Decimal, Decimal]] = {(base_win, base_loss, base_gw, base_gl)}
    for grp in outcome_groups:
        next_states: set[tuple[int, int, Decimal, Decimal]] = set()
        for bw, bl, bgw, bgl in states:
            for gw_c, gl_c, gw_v, gl_v in grp:
                next_states.add((bw + gw_c, bl + gl_c, bgw + gw_v, bgl + gl_v))
                if len(next_states) > max_states:
                    return set(), True
        states = next_states
    return states, False


def compute_fifo_roundtrip_attribution(
    fill_details: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact FIFO matched round-trip PnL, win/loss stats & profit factor in Decimal.

    Lots are matched chronologically per ``(account, symbol)`` using normalized UTC instants.
    Open unmatched inventory never invents unrealized PnL. Simultaneous fills lacking a proven
    causal sequence never let insertion order or opaque IDs govern realized PnL: order-dependent
    partial PnL (including tied fills crossing flat against existing inventory) is withheld inside
    a tie group until flat (flagging ``economics_complete=False`` while unresolved). When a
    deferred tie group settles, closing-fill boundaries are preserved so only order-invariant
    trade metrics are published and indeterminate metrics are identified explicitly.
    """
    valid_fills: list[tuple[datetime, str, str, tuple[str, ...], Mapping[str, Any]]] = []
    excluded_fills_count = 0
    excluded_fill_reasons: dict[str, int] = {}
    malformed_sequence_fills_count = 0

    for fill in fill_details:
        _seq_probe, seq_malformed = _parse_proven_causal_seq(fill)
        if seq_malformed:
            malformed_sequence_fills_count += 1
        symbol, side, qty, price, reason = _validate_economic_fill_row(fill)
        if reason is not None or symbol is None or side is None or qty is None or price is None:
            excluded_fills_count += 1
            eff_reason = reason or "INVALID_FILL"
            excluded_fill_reasons[eff_reason] = excluded_fill_reasons.get(eff_reason, 0) + 1
            continue
        fill_ts = _parse_ts_utc(fill.get("ts_utc"))
        if fill_ts is None:
            excluded_fills_count += 1
            excluded_fill_reasons["UNPARSEABLE_TIMESTAMP"] = (
                excluded_fill_reasons.get("UNPARSEABLE_TIMESTAMP", 0) + 1
            )
            continue
        account = str(fill.get("account") or "").strip().upper()
        tie_key = (
            side,
            str(qty.normalize()),
            str(price.normalize()),
            str(fill.get("execution_id") or "").strip(),
            str(fill.get("broker_order_id") or "").strip(),
        )
        valid_fills.append((fill_ts, account, symbol, tie_key, fill))

    valid_fills.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    grouped_fills: list[tuple[datetime, str, str, list[Mapping[str, Any]]]] = []
    for fill_ts, account, symbol, _tie_key, fill in valid_fills:
        if (
            grouped_fills
            and grouped_fills[-1][0] == fill_ts
            and grouped_fills[-1][1] == account
            and grouped_fills[-1][2] == symbol
        ):
            grouped_fills[-1][3].append(fill)
        else:
            grouped_fills.append((fill_ts, account, symbol, [fill]))

    open_lots: dict[tuple[str, str], deque[dict[str, Any]]] = {}
    roundtrips = 0
    det_win_count = 0
    det_loss_count = 0
    total_pnl = _DEC_ZERO
    det_gross_win = _DEC_ZERO
    det_gross_loss = _DEC_ZERO
    ambiguous_settled_groups: list[set[tuple[int, int, Decimal, Decimal]]] = []
    has_intractable_group = False
    by_symbol: dict[str, dict[str, Any]] = {}

    def _sym_bucket(symbol: str) -> dict[str, Any]:
        return by_symbol.setdefault(
            symbol,
            {
                "symbol": symbol,
                "roundtrips": 0,
                "win_count": 0,
                "loss_count": 0,
                "_pnl": _DEC_ZERO,
                "_gross_win": _DEC_ZERO,
                "_gross_loss": _DEC_ZERO,
                "_ambiguous_groups": [],
                "_intractable": False,
            },
        )

    def _record_matched_roundtrip(symbol: str, matched_pnl: Decimal) -> None:
        nonlocal roundtrips, det_win_count, det_loss_count, total_pnl, det_gross_win, det_gross_loss
        roundtrips += 1
        total_pnl += matched_pnl
        sym_rec = _sym_bucket(symbol)
        sym_rec["roundtrips"] += 1
        sym_rec["_pnl"] += matched_pnl
        if matched_pnl > _DEC_ZERO:
            det_win_count += 1
            det_gross_win += matched_pnl
            sym_rec["win_count"] += 1
            sym_rec["_gross_win"] += matched_pnl
        elif matched_pnl < _DEC_ZERO:
            det_loss_count += 1
            det_gross_loss += abs(matched_pnl)
            sym_rec["loss_count"] += 1
            sym_rec["_gross_loss"] += abs(matched_pnl)

    def _record_settled_tie_groups(
        symbol: str,
        groups: Sequence[
            tuple[int, Sequence[Mapping[str, Any]], Sequence[tuple[Decimal, Decimal, Decimal]]]
        ],
        *,
        final_close_extra_pnl: Decimal = _DEC_ZERO,
    ) -> None:
        """Book every tie group ONE closing fill just settled, keyed by closing-fill identity.

        Each group's earlier closes are separate trades. The settling fill's slices in all of
        the groups, plus whatever it matched in plain lots (``final_close_extra_pnl``), are
        accumulated into a single trade before round trips, wins or averages are counted.
        """
        nonlocal roundtrips, det_win_count, det_loss_count, total_pnl
        nonlocal det_gross_win, det_gross_loss, has_intractable_group
        group_pnl = final_close_extra_pnl
        n_trades = 1
        for grp_side, grp_lots, closes in groups:
            total_open_cost = sum(
                (_to_dec(gl["price"]) * _to_dec(gl["qty"]) for gl in grp_lots), _DEC_ZERO
            )
            total_close_val = sum((cp * cq for cq, cp, _cf in closes), _DEC_ZERO)
            total_fees = sum(
                (_to_dec(gl["fee_per_unit"]) * _to_dec(gl["qty"]) for gl in grp_lots), _DEC_ZERO
            ) + sum((cf * cq for cq, _cp, cf in closes), _DEC_ZERO)
            group_pnl += (
                (total_close_val - total_open_cost)
                if grp_side == 1
                else (total_open_cost - total_close_val)
            ) - total_fees
            n_trades += max(0, len(closes) - 1)

        roundtrips += n_trades
        total_pnl += group_pnl
        sym_rec = _sym_bucket(symbol)
        sym_rec["roundtrips"] += n_trades
        sym_rec["_pnl"] += group_pnl

        states: set[tuple[int, int, Decimal, Decimal, Decimal]] = {
            (0, 0, _DEC_ZERO, _DEC_ZERO, final_close_extra_pnl)
        }
        for grp_side, grp_lots, closes in groups:
            grp_outcomes, truncated = _evaluate_tie_group_closes(grp_side, grp_lots, closes)
            if truncated or not grp_outcomes:
                states = set()
                break
            merged: set[tuple[int, int, Decimal, Decimal, Decimal]] = set()
            for s_w, s_l, s_gw, s_gl, s_fin in states:
                for g_w, g_l, g_gw, g_gl, g_fin in grp_outcomes:
                    merged.add((s_w + g_w, s_l + g_l, s_gw + g_gw, s_gl + g_gl, s_fin + g_fin))
            if len(merged) > 2048:
                states = set()
                break
            states = merged
        if not states:
            has_intractable_group = True
            sym_rec["_intractable"] = True
            return
        outcomes: set[tuple[int, int, Decimal, Decimal]] = set()
        for s_w, s_l, s_gw, s_gl, s_fin in states:
            if s_fin > _DEC_ZERO:
                outcomes.add((s_w + 1, s_l, s_gw + s_fin, s_gl))
            elif s_fin < _DEC_ZERO:
                outcomes.add((s_w, s_l + 1, s_gw, s_gl + abs(s_fin)))
            else:
                outcomes.add((s_w, s_l, s_gw, s_gl))
        if len(outcomes) == 1:
            w_c, l_c, gw_v, gl_v = next(iter(outcomes))
            det_win_count += w_c
            det_loss_count += l_c
            det_gross_win += gw_v
            det_gross_loss += gl_v
            sym_rec["win_count"] += w_c
            sym_rec["loss_count"] += l_c
            sym_rec["_gross_win"] += gw_v
            sym_rec["_gross_loss"] += gl_v
        else:
            ambiguous_settled_groups.append(outcomes)
            sym_rec["_ambiguous_groups"].append(outcomes)

    def _drain_dq_sides(
        dq: deque[dict[str, Any]],
        open_side: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Extract all open-side and opposing-side legs from existing open entries in ``dq``."""
        prior_open_legs: list[dict[str, Any]] = []
        prior_opp_legs: list[dict[str, Any]] = []
        while dq:
            entry = dq.popleft()
            if entry["kind"] == "lot":
                prior_open_legs.append(
                    {
                        "qty": entry["qty"],
                        "price": entry["price"],
                        "fee_per_unit": entry["fee_per_unit"],
                    }
                )
            else:
                # Reverse any uniform-cost partial bookings? Only non-partial groups carry closes
                # without partial bookings; if uniform-cost partial bookings already settled some
                # shares, carry only remaining net qty at uniform open cost.
                p_books = entry.get("partial_bookings") or []
                if p_books and len(p_books) == len(entry.get("closes") or []):
                    open_terms = {(gl["price"], gl["fee_per_unit"]) for gl in entry["lots"]}
                    o_px, o_fee = next(iter(open_terms))
                    if entry["qty"] > _DEC_ZERO:
                        prior_open_legs.append(
                            {"qty": entry["qty"], "price": o_px, "fee_per_unit": o_fee}
                        )
                else:
                    for gl in entry["lots"]:
                        prior_open_legs.append(
                            {
                                "qty": gl["qty"],
                                "price": gl["price"],
                                "fee_per_unit": gl["fee_per_unit"],
                            }
                        )
                    for cq, cp, cf in entry.get("closes") or []:
                        prior_opp_legs.append({"qty": cq, "price": cp, "fee_per_unit": cf})
        _ = open_side
        return prior_open_legs, prior_opp_legs

    def _process_single_fill(account: str, symbol: str, fill: Mapping[str, Any]) -> None:
        side = str(fill.get("side") or "").strip().upper()
        qty = _to_dec(fill.get("filled_qty"))
        price = _to_dec(fill.get("fill_price"))
        signed_side = 1 if side in _FIFO_BUY_SIDES else -1
        comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
        borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
        fee_per_unit = (comm_d + borrow_d) / qty

        dq = open_lots.setdefault((account, symbol), deque())
        rem_qty = qty
        matched_qty = _DEC_ZERO
        matched_pnl = _DEC_ZERO
        settled_groups: list[
            tuple[int, list[dict[str, Any]], list[tuple[Decimal, Decimal, Decimal]]]
        ] = []

        while rem_qty > _DEC_ZERO and dq and int(dq[0]["side"]) != signed_side:
            head = dq[0]
            if head["kind"] == "lot":
                lot_side = int(head["side"])
                lot_qty: Decimal = head["qty"]
                lot_price: Decimal = head["price"]
                lot_fee_per_unit: Decimal = head["fee_per_unit"]
                slice_qty = rem_qty if rem_qty <= lot_qty else lot_qty
                gross_slice = (
                    (price - lot_price) * slice_qty
                    if lot_side == 1
                    else (lot_price - price) * slice_qty
                )
                fee_slice = (lot_fee_per_unit + fee_per_unit) * slice_qty
                matched_pnl += gross_slice - fee_slice
                matched_qty += slice_qty
                rem_qty -= slice_qty
                if lot_qty - slice_qty <= _DEC_ZERO:
                    dq.popleft()
                else:
                    head["qty"] = lot_qty - slice_qty
            else:
                group_qty: Decimal = head["qty"]
                slice_qty = rem_qty if rem_qty <= group_qty else group_qty
                grp_side = int(head["side"])
                grp_lots: list[dict[str, Any]] = head["lots"]
                distinct_open_terms = {(gl["price"], gl["fee_per_unit"]) for gl in grp_lots}
                head["closes"].append((slice_qty, price, fee_per_unit))
                rem_qty -= slice_qty
                head["qty"] = group_qty - slice_qty
                partial_bookings: list[Decimal] = head.setdefault("partial_bookings", [])

                if len(distinct_open_terms) == 1 and not head.get("mixed_simultaneous_open"):
                    open_px, open_fee = next(iter(distinct_open_terms))
                    gross_slice = (
                        (price - open_px) * slice_qty
                        if grp_side == 1
                        else (open_px - price) * slice_qty
                    )
                    slice_pnl = gross_slice - (open_fee + fee_per_unit) * slice_qty
                    matched_pnl += slice_pnl
                    matched_qty += slice_qty
                    partial_bookings.append(slice_pnl)
                    if head["qty"] <= _DEC_ZERO:
                        dq.popleft()
                elif head["qty"] <= _DEC_ZERO:
                    dq.popleft()
                    settled_groups.append((grp_side, grp_lots, list(head["closes"])))

        if settled_groups:
            # R8 (Codex R5 F3): this ONE closing fill settled every group in ``settled_groups``;
            # all of its contributions are accumulated before it is counted as a single trade.
            _record_settled_tie_groups(
                symbol,
                settled_groups,
                final_close_extra_pnl=matched_pnl if matched_qty > _DEC_ZERO else _DEC_ZERO,
            )
        elif matched_qty > _DEC_ZERO:
            _record_matched_roundtrip(symbol, matched_pnl)

        if rem_qty > _DEC_ZERO:
            dq.append(
                {
                    "kind": "lot",
                    "side": signed_side,
                    "qty": rem_qty,
                    "price": price,
                    "fee_per_unit": fee_per_unit,
                }
            )

    def _fill_leg(fill: Mapping[str, Any]) -> tuple[Decimal, Decimal, Decimal]:
        qty = _to_dec(fill.get("filled_qty"))
        comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
        borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
        return qty, _to_dec(fill.get("fill_price")), (comm_d + borrow_d) / qty

    def _append_tied_opens(
        dq: deque[dict[str, Any]], fills: Sequence[Mapping[str, Any]], signed_side: int
    ) -> None:
        """Append simultaneous same-side opening fills behind the existing inventory."""
        prepared_lots: list[dict[str, Any]] = []
        for fill in fills:
            qty, price, fee_per_unit = _fill_leg(fill)
            prepared_lots.append({"qty": qty, "price": price, "fee_per_unit": fee_per_unit})
        distinct_terms = {(lot["price"], lot["fee_per_unit"]) for lot in prepared_lots}
        if len(distinct_terms) == 1:
            for lot in prepared_lots:
                dq.append(
                    {
                        "kind": "lot",
                        "side": signed_side,
                        "qty": lot["qty"],
                        "price": lot["price"],
                        "fee_per_unit": lot["fee_per_unit"],
                    }
                )
        else:
            canonical_lots = sorted(
                prepared_lots,
                key=lambda item: (item["price"], item["fee_per_unit"], item["qty"]),
            )
            dq.append(
                {
                    "kind": "tie_group",
                    "side": signed_side,
                    "qty": sum((lot["qty"] for lot in canonical_lots), _DEC_ZERO),
                    "lots": canonical_lots,
                    "closes": [],
                    "partial_bookings": [],
                }
            )

    def _process_tied_closes(account: str, symbol: str, fills: Sequence[Mapping[str, Any]]) -> None:
        """Book simultaneous closing fills (no proven sequence) against earlier FIFO inventory.

        R8 (Codex R5 F5): the certain total and trade count are always booked. Win/loss counts
        and gross amounts are booked as definite only when every causal ordering of the tied
        closes yields the same values; otherwise the achievable outcomes are kept as an
        ambiguous set so order-sensitive metrics (profit factor, averages) are withheld.
        """
        nonlocal roundtrips, total_pnl, has_intractable_group
        dq = open_lots.setdefault((account, symbol), deque())
        legs = [_fill_leg(fill) for fill in fills]
        q_tot = sum((leg[0] for leg in legs), _DEC_ZERO)
        prefix = _plain_lot_prefix(dq, q_tot) if len(fills) > 1 else None
        if prefix is None or len(set(legs)) == 1:
            # Single fill, identical fills, or inventory that is not plain FIFO lots: the
            # pre-existing sequential handling applies unchanged.
            for fill in fills:
                _process_single_fill(account, symbol, fill)
            return
        open_side = int(dq[0]["side"])
        perms, truncated = _unique_multiset_permutations(
            legs, key_fn=lambda leg: leg, max_perms=720
        )
        outcomes: set[tuple[int, int, Decimal, Decimal]] = set()
        for perm in perms:
            w_cnt = 0
            l_cnt = 0
            gw = _DEC_ZERO
            gl = _DEC_ZERO
            for trade_pnl in _tied_close_trade_pnls(prefix, open_side, perm):
                if trade_pnl > _DEC_ZERO:
                    w_cnt += 1
                    gw += trade_pnl
                elif trade_pnl < _DEC_ZERO:
                    l_cnt += 1
                    gl += abs(trade_pnl)
            outcomes.add((w_cnt, l_cnt, gw, gl))
        if not truncated and len(outcomes) == 1:
            for fill in fills:
                _process_single_fill(account, symbol, fill)
            return
        # Order-sensitive split: consume the earlier inventory once (the remaining queue and
        # the total are identical under every ordering) and defer only the per-trade split.
        group_pnl = sum(_tied_close_trade_pnls(prefix, open_side, legs), _DEC_ZERO)
        rem_q = q_tot
        while rem_q > _DEC_ZERO and dq:
            head_qty: Decimal = dq[0]["qty"]
            if head_qty <= rem_q:
                rem_q -= head_qty
                dq.popleft()
            else:
                dq[0]["qty"] = head_qty - rem_q
                rem_q = _DEC_ZERO
        roundtrips += len(fills)
        total_pnl += group_pnl
        sym_rec = _sym_bucket(symbol)
        sym_rec["roundtrips"] += len(fills)
        sym_rec["_pnl"] += group_pnl
        if truncated:
            has_intractable_group = True
            sym_rec["_intractable"] = True
        else:
            ambiguous_settled_groups.append(outcomes)
            sym_rec["_ambiguous_groups"].append(outcomes)

    for _fill_ts, account, symbol, group in grouped_fills:
        if len(group) == 1:
            _process_single_fill(account, symbol, group[0])
            continue

        seqs = [_proven_causal_seq(f) for f in group]
        if all(s is not None for s in seqs) and len(set(seqs)) == len(group):
            ordered = [
                f
                for _s, f in sorted(
                    zip(seqs, group, strict=True), key=lambda pair: int(pair[0] or 0)
                )
            ]
            for fill in ordered:
                _process_single_fill(account, symbol, fill)
            continue

        dq = open_lots.setdefault((account, symbol), deque())
        group_sides = {
            1 if str(f.get("side") or "").strip().upper() in _FIFO_BUY_SIDES else -1 for f in group
        }
        all_same_opening_side = len(group_sides) == 1 and (
            not dq or int(dq[0]["side"]) == next(iter(group_sides))
        )
        if all_same_opening_side:
            _append_tied_opens(dq, group, next(iter(group_sides)))
        elif len(group_sides) > 1 and not dq:
            buys: list[dict[str, Any]] = []
            sells: list[dict[str, Any]] = []
            for fill in group:
                f_side = str(fill.get("side") or "").strip().upper()
                f_signed = 1 if f_side in _FIFO_BUY_SIDES else -1
                qty = _to_dec(fill.get("filled_qty"))
                price = _to_dec(fill.get("fill_price"))
                comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
                borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
                fee_per_unit = (comm_d + borrow_d) / qty
                item = {"qty": qty, "price": price, "fee_per_unit": fee_per_unit}
                if f_signed == 1:
                    buys.append(item)
                else:
                    sells.append(item)
            q_buy = sum((b["qty"] for b in buys), _DEC_ZERO)
            q_sell = sum((s["qty"] for s in sells), _DEC_ZERO)
            if q_buy == q_sell:
                buy_cost = sum((b["price"] * b["qty"] for b in buys), _DEC_ZERO)
                sell_val = sum((s["price"] * s["qty"] for s in sells), _DEC_ZERO)
                tot_fees = sum((b["fee_per_unit"] * b["qty"] for b in buys), _DEC_ZERO) + sum(
                    (s["fee_per_unit"] * s["qty"] for s in sells), _DEC_ZERO
                )
                _record_matched_roundtrip(symbol, sell_val - buy_cost - tot_fees)
            else:
                larger = buys if q_buy > q_sell else sells
                smaller = sells if q_buy > q_sell else buys
                larger_side = 1 if q_buy > q_sell else -1
                q_matched = min(q_buy, q_sell)
                q_rem = abs(q_buy - q_sell)
                larger_terms = {(x["price"], x["fee_per_unit"]) for x in larger}
                if len(larger_terms) == 1:
                    l_px, l_fee = next(iter(larger_terms))
                    s_val = sum((x["price"] * x["qty"] for x in smaller), _DEC_ZERO)
                    s_fees = sum((x["fee_per_unit"] * x["qty"] for x in smaller), _DEC_ZERO)
                    l_val = l_px * q_matched
                    l_fees = l_fee * q_matched
                    cash_pnl = ((s_val - l_val) if larger_side == 1 else (l_val - s_val)) - (
                        s_fees + l_fees
                    )
                    _record_matched_roundtrip(symbol, cash_pnl)
                    dq.append(
                        {
                            "kind": "lot",
                            "side": larger_side,
                            "qty": q_rem,
                            "price": l_px,
                            "fee_per_unit": l_fee,
                        }
                    )
                else:
                    canonical_larger = sorted(
                        larger,
                        key=lambda item: (item["price"], item["fee_per_unit"], item["qty"]),
                    )
                    carried_closes = [(x["qty"], x["price"], x["fee_per_unit"]) for x in smaller]
                    dq.append(
                        {
                            "kind": "tie_group",
                            "side": larger_side,
                            "qty": q_rem,
                            "lots": canonical_larger,
                            "closes": carried_closes,
                            "partial_bookings": [],
                            "mixed_simultaneous_open": True,
                        }
                    )
        else:
            # R4 F4: Handle simultaneous opposing/mixed fills against existing open inventory
            # without letting content/insertion order fabricate FIFO PnL across a flat crossing.
            open_side = int(dq[0]["side"]) if dq else 1
            open_qty = sum((_to_dec(entry["qty"]) for entry in dq), _DEC_ZERO)
            same_items: list[dict[str, Any]] = []
            opp_items: list[dict[str, Any]] = []
            same_fills: list[Mapping[str, Any]] = []
            opp_fills: list[Mapping[str, Any]] = []
            for fill in group:
                f_side = str(fill.get("side") or "").strip().upper()
                f_signed = 1 if f_side in _FIFO_BUY_SIDES else -1
                qty = _to_dec(fill.get("filled_qty"))
                price = _to_dec(fill.get("fill_price"))
                comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
                borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
                fee_per_unit = (comm_d + borrow_d) / qty
                leg = {"qty": qty, "price": price, "fee_per_unit": fee_per_unit}
                if f_signed == open_side:
                    same_items.append(leg)
                    same_fills.append(fill)
                else:
                    opp_items.append(leg)
                    opp_fills.append(fill)
            q_opp = sum((x["qty"] for x in opp_items), _DEC_ZERO)
            opp_terms = {(x["price"], x["fee_per_unit"]) for x in opp_items}
            crosses_flat_ambiguously = (
                bool(dq) and not same_items and q_opp > open_qty and len(opp_terms) > 1
            )
            mixed_with_open = bool(dq) and bool(same_items) and bool(opp_items)
            if mixed_with_open and q_opp <= open_qty and _plain_lot_prefix(dq, q_opp) is not None:
                # R8 (Codex R5 F4): the tied closing fills are fully covered by inventory that
                # is FIFO-older than every tied opening fill, so under every causal ordering
                # they match that earlier inventory first. Only the tied opens stay unordered.
                _process_tied_closes(account, symbol, opp_fills)
                _append_tied_opens(dq, same_fills, open_side)
            elif crosses_flat_ambiguously or mixed_with_open:
                prior_open, prior_opp = _drain_dq_sides(dq, open_side)
                all_open_side = prior_open + same_items
                all_opp_side = prior_opp + opp_items
                q_open_tot = sum((x["qty"] for x in all_open_side), _DEC_ZERO)
                q_opp_tot = sum((x["qty"] for x in all_opp_side), _DEC_ZERO)
                if q_open_tot == q_opp_tot:
                    open_cost = sum((x["price"] * x["qty"] for x in all_open_side), _DEC_ZERO)
                    opp_val = sum((x["price"] * x["qty"] for x in all_opp_side), _DEC_ZERO)
                    tot_fees = sum(
                        (x["fee_per_unit"] * x["qty"] for x in all_open_side), _DEC_ZERO
                    ) + sum((x["fee_per_unit"] * x["qty"] for x in all_opp_side), _DEC_ZERO)
                    cash_pnl = (
                        (opp_val - open_cost) if open_side == 1 else (open_cost - opp_val)
                    ) - tot_fees
                    _record_matched_roundtrip(symbol, cash_pnl)
                else:
                    if q_opp_tot > q_open_tot:
                        net_side = -open_side
                        larger_legs = all_opp_side
                        smaller_legs = all_open_side
                    else:
                        net_side = open_side
                        larger_legs = all_open_side
                        smaller_legs = all_opp_side
                    canonical_larger = sorted(
                        larger_legs,
                        key=lambda item: (item["price"], item["fee_per_unit"], item["qty"]),
                    )
                    carried_closes = [
                        (x["qty"], x["price"], x["fee_per_unit"]) for x in smaller_legs
                    ]
                    dq.append(
                        {
                            "kind": "tie_group",
                            "side": net_side,
                            "qty": abs(q_opp_tot - q_open_tot),
                            "lots": canonical_larger,
                            "closes": carried_closes,
                            "partial_bookings": [],
                            "mixed_simultaneous_open": True,
                        }
                    )
            else:
                _process_tied_closes(account, symbol, group)

    per_symbol_pnl: dict[str, dict[str, Any]] = {}
    for sym in sorted(by_symbol):
        rec = by_symbol[sym]
        rts_s = int(rec["roundtrips"])
        sym_ambig: list[set[tuple[int, int, Decimal, Decimal]]] = rec["_ambiguous_groups"]
        if rec["_intractable"]:
            sym_wins: int | None = None
            sym_losses: int | None = None
            sym_wr: float | None = None
        elif sym_ambig:
            s_states, s_trunc = _combine_settlement_outcomes(
                int(rec["win_count"]),
                int(rec["loss_count"]),
                rec["_gross_win"],
                rec["_gross_loss"],
                sym_ambig,
            )
            if s_trunc or not s_states:
                sym_wins = None
                sym_losses = None
                sym_wr = None
            else:
                ws_set = {st[0] for st in s_states}
                ls_set = {st[1] for st in s_states}
                sym_wins = next(iter(ws_set)) if len(ws_set) == 1 else None
                sym_losses = next(iter(ls_set)) if len(ls_set) == 1 else None
                sym_wr = (
                    round(sym_wins / rts_s, 6)
                    if (sym_wins is not None and rts_s > 0)
                    else (0.0 if rts_s == 0 else None)
                )
        else:
            sym_wins = int(rec["win_count"])
            sym_losses = int(rec["loss_count"])
            sym_wr = round(sym_wins / rts_s, 6) if rts_s > 0 else 0.0
        per_symbol_pnl[sym] = {
            "symbol": sym,
            "roundtrips": rts_s,
            "win_count": sym_wins,
            "loss_count": sym_losses,
            "win_rate": sym_wr,
            "realized_pnl_usd": round(float(rec["_pnl"]), 2),
        }

    open_inventory_lots = sum(len(q) for q in open_lots.values())
    unresolved_ambiguous_ties_count = sum(
        1 for dq in open_lots.values() for entry in dq if _tie_group_has_unresolved_pnl(entry)
    )
    expectancy_usd = round(float(total_pnl / roundtrips), 4) if roundtrips > 0 else 0.0
    indeterminate_trade_metrics: list[str] = []

    if has_intractable_group:
        win_count_out: int | None = None
        loss_count_out: int | None = None
        win_rate_out: float | None = None
        profit_factor_out: float | None = None
        avg_win_out: float | None = None
        avg_loss_out: float | None = None
        indeterminate_trade_metrics = [
            "avg_loss_usd",
            "avg_win_usd",
            "loss_count",
            "profit_factor",
            "win_count",
            "win_rate",
        ]
    elif ambiguous_settled_groups:
        states, truncated_comb = _combine_settlement_outcomes(
            det_win_count,
            det_loss_count,
            det_gross_win,
            det_gross_loss,
            ambiguous_settled_groups,
        )
        if truncated_comb or not states:
            win_count_out = None
            loss_count_out = None
            win_rate_out = None
            profit_factor_out = None
            avg_win_out = None
            avg_loss_out = None
            indeterminate_trade_metrics = [
                "avg_loss_usd",
                "avg_win_usd",
                "loss_count",
                "profit_factor",
                "win_count",
                "win_rate",
            ]
        else:
            wc_set = {st[0] for st in states}
            lc_set = {st[1] for st in states}
            wr_set = {round(st[0] / roundtrips, 6) if roundtrips > 0 else 0.0 for st in states}
            pf_set = {
                round(float(st[2] / st[3]), 4) if st[3] > _DEC_ZERO else None for st in states
            }
            aw_set = {round(float(st[2] / st[0]), 4) if st[0] > 0 else 0.0 for st in states}
            al_set = {round(float(-st[3] / st[1]), 4) if st[1] > 0 else 0.0 for st in states}
            if len(wc_set) == 1:
                win_count_out = next(iter(wc_set))
            else:
                win_count_out = None
                indeterminate_trade_metrics.append("win_count")
            if len(lc_set) == 1:
                loss_count_out = next(iter(lc_set))
            else:
                loss_count_out = None
                indeterminate_trade_metrics.append("loss_count")
            if len(wr_set) == 1:
                win_rate_out = next(iter(wr_set))
            else:
                win_rate_out = None
                indeterminate_trade_metrics.append("win_rate")
            if len(pf_set) == 1:
                profit_factor_out = next(iter(pf_set))
            else:
                profit_factor_out = None
                indeterminate_trade_metrics.append("profit_factor")
            if len(aw_set) == 1:
                avg_win_out = next(iter(aw_set))
            else:
                avg_win_out = None
                indeterminate_trade_metrics.append("avg_win_usd")
            if len(al_set) == 1:
                avg_loss_out = next(iter(al_set))
            else:
                avg_loss_out = None
                indeterminate_trade_metrics.append("avg_loss_usd")
            indeterminate_trade_metrics.sort()
    else:
        win_count_out = det_win_count
        loss_count_out = det_loss_count
        win_rate_out = round(det_win_count / roundtrips, 6) if roundtrips > 0 else 0.0
        profit_factor_out = (
            round(float(det_gross_win / det_gross_loss), 4) if det_gross_loss > _DEC_ZERO else None
        )
        avg_win_out = round(float(det_gross_win / det_win_count), 4) if det_win_count > 0 else 0.0
        avg_loss_out = (
            round(float(-det_gross_loss / det_loss_count), 4) if det_loss_count > 0 else 0.0
        )

    return {
        "roundtrips": roundtrips,
        "win_count": win_count_out,
        "loss_count": loss_count_out,
        "win_rate": win_rate_out,
        "profit_factor": profit_factor_out,
        "avg_win_usd": avg_win_out,
        "avg_loss_usd": avg_loss_out,
        "expectancy_usd": expectancy_usd,
        "realized_pnl_usd": round(float(total_pnl), 2),
        "open_inventory_lots": open_inventory_lots,
        "per_symbol_roundtrip_pnl": per_symbol_pnl,
        "excluded_fills_count": excluded_fills_count,
        "excluded_fill_reasons": dict(sorted(excluded_fill_reasons.items())),
        "unresolved_ambiguous_ties_count": unresolved_ambiguous_ties_count,
        "malformed_sequence_fills_count": malformed_sequence_fills_count,
        "indeterminate_trade_metrics": indeterminate_trade_metrics,
        "economics_complete": (excluded_fills_count == 0 and unresolved_ambiguous_ties_count == 0),
    }


def _resolve_live_lane_duckdb_path(manifest_dir: Path) -> Path:
    """Locate sibling ``live/manifests/paper_lane_live1.duckdb`` safely."""
    local_live = manifest_dir / "live" / "manifests" / "paper_lane_live1.duckdb"
    if local_live.is_file():
        return local_live
    return manifest_dir.parent / "live" / "manifests" / "paper_lane_live1.duckdb"


def _collect_live_1share_performance(manifest_dir: Path) -> dict[str, Any]:
    """Read-only FIFO attribution and TCA summary from ``paper_lane_live1.duckdb``."""
    live_duck = _resolve_live_lane_duckdb_path(manifest_dir)
    if not live_duck.is_file():
        empty_fifo = compute_fifo_roundtrip_attribution(())
        return {
            **empty_fifo,
            "present": False,
            "snapshot_available": False,
            "unavailable_reason": f"LIVE_LEDGER_MISSING: {live_duck}",
            "account": "ALPACA_LIVE1",
            "tca_fills_count": 0,
            "tca_reference_fills_count": 0,
            "mean_is_bps": None,
            "economics_complete": False,
        }
    duck = _read_duckdb_counts(live_duck)
    if not duck.get("snapshot_available", True):
        empty_fifo = compute_fifo_roundtrip_attribution(())
        return {
            **empty_fifo,
            "present": False,
            "snapshot_available": False,
            "unavailable_reason": duck.get("unavailable_reason") or "LIVE_LEDGER_UNAVAILABLE",
            "account": "ALPACA_LIVE1",
            "tca_fills_count": 0,
            "tca_reference_fills_count": 0,
            "mean_is_bps": None,
            "economics_complete": False,
        }
    fifo = compute_fifo_roundtrip_attribution(duck["tca_fill_details"])
    is_vals: list[Decimal] = duck["tca_is_bps"]
    return {
        "present": True,
        "snapshot_available": True,
        "account": "ALPACA_LIVE1",
        "tca_fills_count": int(duck["tca_fills_count"]),
        "tca_reference_fills_count": len(is_vals),
        "mean_is_bps": round(float(_mean_decimal(is_vals)), 6) if is_vals else None,
        **fifo,
    }


def extract_rpm_activity_breakdown_60s(
    paper_exec_doc: Mapping[str, Any],
    live_exec_doc: Mapping[str, Any] | None = None,
    live_rpm_map: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract rolling 60s RPM breakdown and remaining exit reserve gracefully."""
    paper_raw = paper_exec_doc.get("rpm_activity_breakdown_60s")
    raw = paper_raw if isinstance(paper_raw, Mapping) else {}
    live_doc = live_exec_doc if isinstance(live_exec_doc, Mapping) else {}
    live_raw = live_doc.get("rpm_activity_breakdown_60s")
    live_b = live_raw if isinstance(live_raw, Mapping) else {}
    rpm_map = live_rpm_map if isinstance(live_rpm_map, Mapping) else {}
    if not rpm_map and isinstance(paper_exec_doc.get("rate_budget_live_rpm"), Mapping):
        rpm_map = paper_exec_doc["rate_budget_live_rpm"]

    per_acct = rpm_map.get("per_account")
    exit_reserve_remaining = 0
    if isinstance(per_acct, Mapping) and per_acct:
        for info in per_acct.values():
            if not isinstance(info, Mapping):
                continue
            max_rpm = int(info.get("max_rpm") or 1000)
            exit_res = int(info.get("exit_reserve_rpm") or (300 if max_rpm >= 3000 else 100))
            used = int(info.get("used_rpm_60s") or 0)
            exit_reserve_remaining += min(exit_res, max(0, max_rpm - used))
    else:
        max_total = int(rpm_map.get("alpaca_max_rpm") or 3000)
        exit_total = int(rpm_map.get("alpaca_exit_reserve_rpm") or 300)
        used_total = int(rpm_map.get("alpaca_used_rpm_60s") or 0)
        exit_reserve_remaining = min(exit_total, max(0, max_total - used_total))

    return {
        "entries_60s": int(raw.get("entries_60s") or 0),
        "exits_60s": int(raw.get("exits_60s") or 0),
        "stop_ratchets_60s": int(raw.get("stop_ratchets_60s") or 0),
        "entry_repegs_60s": int(raw.get("entry_repegs_60s") or 0),
        "nbbo_keepalive_polls_60s": int(raw.get("nbbo_keepalive_polls_60s") or 0),
        "entry_repegs_total": int(paper_exec_doc.get("entry_repegs_total") or 0),
        "passive_entry_fills_total": int(paper_exec_doc.get("passive_entry_fills_total") or 0),
        "exit_reserve_rpm_remaining": exit_reserve_remaining,
        "live_entries_60s": int(live_b.get("entries_60s") or 0),
        "live_exits_60s": int(live_b.get("exits_60s") or 0),
        "live_stop_ratchets_60s": int(live_b.get("stop_ratchets_60s") or 0),
        "live_entry_repegs_60s": int(live_b.get("entry_repegs_60s") or 0),
        "live_nbbo_keepalive_polls_60s": int(live_b.get("nbbo_keepalive_polls_60s") or 0),
    }


def summarize_multi_interval_decision_manifest(manifest_dir: Path) -> dict[str, Any]:
    """Summarize ``multi_interval_sota_decision_manifest.json`` safely when present or absent."""
    doc = _read_json_safe(manifest_dir / "multi_interval_sota_decision_manifest.json")
    if not doc:
        return {
            "present": False,
            "schema_version": None,
            "generated_at_utc": None,
            "mtf_sync_state": "UNAVAILABLE",
            "long_bias_score": None,
            "short_bias_score": None,
            "symbols_count": 0,
            "top_decisions": [],
        }
    sync = doc.get("market_indicator_mtf_sync")
    sync_map = sync if isinstance(sync, Mapping) else {}
    raw_decs = doc.get("symbol_mtf_decisions")
    dec_rows: list[dict[str, Any]] = []
    if isinstance(raw_decs, Mapping):
        for sym, item in raw_decs.items():
            if not isinstance(item, Mapping):
                continue
            row = dict(item)
            row.setdefault("symbol", str(sym).strip().upper())
            dec_rows.append(row)
    elif isinstance(raw_decs, list):
        dec_rows = [dict(item) for item in raw_decs if isinstance(item, Mapping)]

    dec_rows.sort(
        key=lambda r: abs(float(r.get("mtf_alignment_score") or 0.0)),
        reverse=True,
    )
    return {
        "present": True,
        "schema_version": doc.get("schema_version"),
        "generated_at_utc": doc.get("generated_at_utc"),
        "mtf_sync_state": str(sync_map.get("mtf_sync_state") or "UNKNOWN"),
        "long_bias_score": sync_map.get("long_bias_score"),
        "short_bias_score": sync_map.get("short_bias_score"),
        "symbols_count": len(dec_rows),
        "top_decisions": dec_rows[:15],
    }


def _file_sig(path: Path) -> tuple[bool, int, int]:
    try:
        st = path.stat()
        return (True, int(st.st_size), int(st.st_mtime_ns))
    except OSError:
        return (False, -1, -1)


@contextlib.contextmanager
def _open_consistent_duckdb_snapshot(duck_path: Path) -> Generator[duckdb.DuckDBPyConnection]:
    """Open a consistent read snapshot, replaying any active writer WAL in an isolated temp dir."""
    wal_path = duck_path.with_name(f"{duck_path.name}.wal")
    wal_exists, wal_size, _ = _file_sig(wal_path)

    # Fast path ONLY when no non-empty WAL exists and read-only direct open succeeds cleanly.
    if not (wal_exists and wal_size > 0):
        try:
            with open_bounded_duckdb(duck_path, read_only=True) as conn:
                wal_after_exists, wal_after_size, _ = _file_sig(wal_path)
                if not (wal_after_exists and wal_after_size > 0):
                    yield conn
                    return
        except (OSError, duckdb.Error):
            pass

    # Active writer or uncheckpointed WAL: copy .duckdb + .wal into a disposable temp dir with
    # double-stat consistency verification, and open the disposable copy RW so DuckDB replays WAL
    # safely without ever acquiring a write lock on the live database file.
    last_exc: Exception | None = None
    for _attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="tier0_duck_snap_") as snap_dir:
            sig_before = (_file_sig(duck_path), _file_sig(wal_path))
            if not sig_before[0][0]:
                raise FileNotFoundError(f"DuckDB file vanished during snapshot: {duck_path}")
            snap_db = Path(snap_dir) / duck_path.name
            try:
                shutil.copy2(duck_path, snap_db)
                if sig_before[1][0]:
                    shutil.copy2(wal_path, Path(snap_dir) / wal_path.name)
                sig_after = (_file_sig(duck_path), _file_sig(wal_path))
                if sig_after != sig_before:
                    last_exc = RuntimeError("DUCKDB_MUTATED_DURING_SNAPSHOT")
                    continue
                with open_bounded_duckdb(snap_db, read_only=False) as conn:
                    yield conn
                    return
            except (OSError, duckdb.Error) as exc:
                last_exc = exc
                continue
    raise RuntimeError(f"DUCKDB_SNAPSHOT_UNAVAILABLE: {last_exc or 'inconsistent snapshot'}")


def _populate_duckdb_counts(
    conn: duckdb.DuckDBPyConnection, out: dict[str, Any], today_et: date
) -> None:
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    if "paper_wire_orders" in tables:
        row = conn.execute("SELECT COUNT(*) FROM paper_wire_orders").fetchone()
        out["duckdb_orders"] = int(row[0]) if row else 0
        ent_row = conn.execute(
            "SELECT COUNT(*) FROM paper_wire_orders "
            "WHERE UPPER(COALESCE(order_type, '')) NOT LIKE '%EXIT%' "
            "AND UPPER(COALESCE(order_type, '')) NOT LIKE '%STOP%'"
        ).fetchone()
        out["duckdb_entries"] = int(ent_row[0]) if ent_row else 0
        ext_row = conn.execute(
            "SELECT COUNT(*) FROM paper_wire_orders "
            "WHERE UPPER(session) IN ('PRE_MARKET', 'AFTER_HOURS', 'OVERNIGHT') "
            "AND order_type = 'LIMIT_EXTENDED'"
        ).fetchone()
        out["ext_orders_db"] = int(ext_row[0]) if ext_row else 0
    elif "paper_entry_decisions" in tables:
        ent_row = conn.execute("SELECT COUNT(*) FROM paper_entry_decisions").fetchone()
        out["duckdb_entries"] = int(ent_row[0]) if ent_row else 0
    if "paper_roundtrips" in tables:
        sql = (
            "SELECT COUNT(*), "
            "COALESCE(SUM(CASE WHEN realized_pnl_usd > 0 THEN 1 ELSE 0 END), 0), "
            "COALESCE(SUM(realized_pnl_usd), 0.0) FROM paper_roundtrips"
        )
        if (row := conn.execute(sql).fetchone()) is not None:
            out["roundtrips"] = int(row[0])
            out["wins"] = int(row[1])
            out["realized_pnl_usd"] = round(float(row[2]), 2)
    if "paper_tca_fills" in tables:
        columns = set(conn.table("paper_tca_fills").columns)
        if "execution_id" in columns and "paper_entry_decisions" in tables:
            count = (
                conn.execute(
                    "SELECT COUNT(*) FROM paper_tca_fills f JOIN paper_wire_orders w "
                    "ON w.account=f.account AND w.broker_order_id=f.broker_order_id "
                    "WHERE f.execution_id IS NOT NULL"
                ).fetchone()
                if "paper_wire_orders" in tables
                else None
            )
            out["worker_fills"] = count[0] if count else 0
        cursor = conn.execute("SELECT * FROM paper_tca_fills")
        col_idx = {desc[0]: idx for idx, desc in enumerate(cursor.description or ())}
        tca_rows = cursor.fetchall()
        out["tca_fills_count"] = len(tca_rows)
        is_vals: list[Decimal] = []
        net_vals: list[Decimal] = []
        borrow_sum = _DEC_ZERO
        borrow_bps_vals: list[Decimal] = []
        mk60_vals: list[Decimal] = []
        fill_details: list[dict[str, Any]] = []

        def _col(row: tuple[Any, ...], name: str, default: Any = None) -> Any:
            idx = col_idx.get(name)
            return row[idx] if idx is not None else default

        for row in tca_rows:
            is_raw = _col(row, "implementation_shortfall_bps")
            is_opt = _opt_dec(is_raw)
            net_raw = _col(row, "total_net_cost_bps")
            net_opt = _opt_dec(net_raw) if net_raw is not None else is_opt
            borrow_v = _col(row, "borrow_fee_usd")
            borrow_bps_v = _col(row, "borrow_bps")
            mk60 = _col(row, "markout_60s_bps")
            qty_v = _col(row, "filled_qty")
            fpx_v = _col(row, "fill_price")
            exec_v = _col(row, "execution_bps")
            delay_v = _col(row, "delay_bps")
            comm_v = _col(row, "commission_usd")
            # R4 F6: Never synthesize qty=1 or price=0 when legacy columns are absent.
            qty_clean: Any = (
                None
                if "filled_qty" not in col_idx
                else (_opt_dec(qty_v) if not _is_raw_non_finite(qty_v) else qty_v)
            )
            fpx_clean: Any = (
                None
                if "fill_price" not in col_idx
                else (_opt_dec(fpx_v) if not _is_raw_non_finite(fpx_v) else fpx_v)
            )
            detail_row: dict[str, Any] = {
                "ts_utc": str(_col(row, "ts_utc") or ""),
                "account": str(_col(row, "account", "") or ""),
                "broker_order_id": str(_col(row, "broker_order_id") or ""),
                "execution_id": str(_col(row, "execution_id") or ""),
                "symbol": str(_col(row, "symbol") or "").strip().upper(),
                "side": str(_col(row, "side") or "").strip().upper(),
                "filled_qty": qty_clean,
                "fill_price": fpx_clean,
                "execution_bps": _opt_dec(exec_v) or _DEC_ZERO,
                "delay_bps": _opt_dec(delay_v) or _DEC_ZERO,
                "commission_usd": _opt_dec(comm_v) or _DEC_ZERO,
                "borrow_fee_usd": _opt_dec(borrow_v) or _DEC_ZERO,
                "borrow_bps": _opt_dec(borrow_bps_v) or _DEC_ZERO,
                "is_bps": is_opt,
                "total_net_cost_bps": net_opt,
                "markout_60s_bps": _opt_dec(mk60),
            }
            for seq_key in ("sequence_id", "event_seq", "seq_no", "fill_seq"):
                if seq_key in col_idx:
                    detail_row[seq_key] = _col(row, seq_key)
            fill_details.append(detail_row)
        canonical_details = _dedupe_canonical_tca_fills(fill_details)
        for cfill in canonical_details:
            c_is = cfill.get("is_bps")
            if isinstance(c_is, Decimal) and c_is.is_finite():
                is_vals.append(c_is)
            c_net = cfill.get("total_net_cost_bps")
            if isinstance(c_net, Decimal) and c_net.is_finite():
                net_vals.append(c_net)
            c_bfee = cfill.get("borrow_fee_usd")
            if isinstance(c_bfee, Decimal) and c_bfee.is_finite():
                borrow_sum += c_bfee
            c_bbps = cfill.get("borrow_bps")
            if isinstance(c_bbps, Decimal) and c_bbps.is_finite():
                borrow_bps_vals.append(c_bbps)
            c_mk60 = cfill.get("markout_60s_bps")
            if isinstance(c_mk60, Decimal) and c_mk60.is_finite():
                mk60_vals.append(c_mk60)
        out["tca_fills_count"] = len(canonical_details)
        out["tca_is_bps"] = is_vals
        out["tca_total_net_cost_bps"] = net_vals
        out["tca_borrow_fee_usd"] = borrow_sum
        out["tca_borrow_bps"] = borrow_bps_vals
        out["tca_markout_60s_bps"] = mk60_vals
        out["tca_fill_details"] = canonical_details
    if "paper_supervised_stops" in tables:
        sup_row = conn.execute(
            "SELECT COUNT(DISTINCT broker_order_id) FROM paper_supervised_stops "
            "WHERE protective_stop_mode = 'COLLARED_STOP_LIMIT_SUPERVISED'"
        ).fetchone()
        out["ext_protected_db"] = int(sup_row[0]) if sup_row else 0
    if "paper_daily_fuse" in tables:
        out["breaker_latched_db"] = daily_fuse_tripped(conn, today_et)


def _read_duckdb_counts(duck_path: Path, today_et: date | None = None) -> dict[str, Any]:
    today_et = today_et or datetime.now(_NY_TZ).date()
    out: dict[str, Any] = {
        "duckdb_orders": 0,
        "duckdb_entries": 0,
        "roundtrips": 0,
        "wins": 0,
        "realized_pnl_usd": 0.0,
        "tca_fills_count": 0,
        "tca_is_bps": [],
        "worker_fills": 0,
        "tca_total_net_cost_bps": [],
        "tca_borrow_fee_usd": _DEC_ZERO,
        "tca_borrow_bps": [],
        "tca_markout_60s_bps": [],
        "tca_fill_details": [],
        "ext_orders_db": 0,
        "ext_protected_db": 0,
        "breaker_latched_db": False,
        "snapshot_available": False,
        "unavailable_reason": None,
    }
    if not duck_path.is_file():
        out["unavailable_reason"] = (
            f"LEDGER_NOT_A_REGULAR_FILE: {duck_path}"
            if duck_path.exists()
            else f"LEDGER_MISSING: {duck_path}"
        )
        return out
    try:
        with _open_consistent_duckdb_snapshot(duck_path) as conn:
            _populate_duckdb_counts(conn, out, today_et)
        out["snapshot_available"] = True
        return out
    except (OSError, RuntimeError, duckdb.Error) as exc:
        out["snapshot_available"] = False
        out["unavailable_reason"] = str(exc)
        return out


_IGNITION_CATEGORIES = frozenset(
    {
        "PREMARKET_CATALYST_LEADER",
        "SUDDEN_VOLUME_IGNITION",
        "DARKPOOL_ACCUMULATION_BREAKOUT",
    }
)


def _collect_executed_tv_alert_ids(
    manifest_dir: Path, active_positions: list[dict[str, Any]]
) -> set[str]:
    """Collect lowercase alert_ids already submitted/adopted in Paper Farm guards or DuckDB."""
    executed: set[str] = set()
    for pos in active_positions:
        cid = str(pos.get("client_order_id") or "").strip().lower()
        if cid.startswith("noesis-tv-"):
            executed.add(cid.removeprefix("noesis-tv-"))
    for acct in ALPACA_LANE_PROFILES:
        db_path = manifest_dir / _duckdb_filename(acct)
        if not db_path.is_file():
            continue
        try:
            with open_bounded_duckdb(db_path, read_only=True) as conn:
                tables = {str(r[0]).lower() for r in conn.execute("SHOW TABLES").fetchall()}
                if "paper_entry_decisions" not in tables:
                    continue
                rows = conn.execute(
                    "SELECT DISTINCT client_order_id FROM paper_entry_decisions "
                    "WHERE client_order_id LIKE 'noesis-tv-%'"
                ).fetchall()
                for (cid_raw,) in rows:
                    cid = str(cid_raw or "").strip().lower()
                    if cid.startswith("noesis-tv-"):
                        executed.add(cid.removeprefix("noesis-tv-"))
        except (OSError, duckdb.Error):
            continue
    return executed


def _collect_tv_half_auto_telemetry(manifest_dir: Path) -> dict[str, Any]:
    """Read TV Half-Auto pack, compounding manifest, movers & DuckDB audit (semi_auto=False)."""
    pack_dir = manifest_dir / "tv_sota_pack"
    tickets_doc = _read_json_safe(pack_dir / "live_half_auto_tickets.json")
    compounding_doc = _read_json_safe(pack_dir / "tv_compounding_manifest.json")
    movers_doc = _read_json_safe(manifest_dir / "live_whole_market_movers_manifest.json")
    cockpit_doc = _read_json_safe(pack_dir / "finos_tv_cockpit.json")
    coord_doc = _read_json_safe(pack_dir / "tv_engine_coordination_manifest.json")
    exec_doc = _read_json_safe(manifest_dir / "paper_farm_execution_status.json")
    scan_presets_doc = _read_json_safe(pack_dir / "staged_scan_presets.json")
    manual_presets_doc = _read_json_safe(pack_dir / "staged_tv_presets.json") or _read_json_safe(
        manifest_dir / "staged_tv_presets.json"
    )
    tickets_list = tickets_doc.get("tickets")
    standby_list = tickets_doc.get("standby_presets")
    scan_list = scan_presets_doc.get("presets")
    manual_list = manual_presets_doc.get("presets")
    movers_entries = movers_doc.get("entries")

    audit_ids: set[str] = set()
    for audit_db in (
        pack_dir / "tv_half_auto_audit.duckdb",
        manifest_dir / "tv_half_auto_audit.duckdb",
    ):
        if audit_db.is_file():
            try:
                with open_bounded_duckdb(audit_db, read_only=True) as conn:
                    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
                    if "tv_staged_presets" in tables:
                        for (aid,) in conn.execute(
                            "SELECT DISTINCT alert_id FROM tv_staged_presets"
                        ).fetchall():
                            if aid is not None:
                                audit_ids.add(str(aid))
            except (OSError, duckdb.Error):
                continue
    audit_rows = len(audit_ids)

    t_items = (
        [t for t in tickets_list if isinstance(t, dict)] if isinstance(tickets_list, list) else []
    )
    s_items = (
        [s for s in standby_list if isinstance(s, dict)] if isinstance(standby_list, list) else []
    )
    m_items = (
        [m for m in movers_entries if isinstance(m, dict)]
        if isinstance(movers_entries, list)
        else []
    )
    tickets_n = len(t_items)
    standby_n = len(s_items)
    scan_n = len(scan_list) if isinstance(scan_list, list) else 0
    manual_n = len(manual_list) if isinstance(manual_list, list) else 0

    ready_n = sum(
        1 for t in t_items if str(t.get("action_gate") or "").startswith("READY_HALF_AUTO")
    )
    combined_rows = m_items or [*t_items, *s_items]
    comp_uv = int(compounding_doc.get("unusual_vol_count") or 0) + int(
        compounding_doc.get("standby_unusual_vol_count") or 0
    )
    movers_uv = sum(1 for r in combined_rows if r.get("unusual_volume_buildup") is True)
    unusual_vol_n = max(comp_uv, movers_uv)

    comp_dp = int(compounding_doc.get("darkpool_hits_count") or 0) + int(
        compounding_doc.get("standby_darkpool_hits_count") or 0
    )
    movers_dp = sum(
        1
        for r in combined_rows
        if isinstance(r.get("darkpool_trf_ratio"), (int, float))
        and float(r["darkpool_trf_ratio"]) >= 0.35
    )
    darkpool_hits_n = max(comp_dp, movers_dp)

    movers_cov = sum(
        1 for r in combined_rows if isinstance(r.get("darkpool_trf_ratio"), (int, float))
    )
    darkpool_covered_n = max(
        int(compounding_doc.get("darkpool_trf_covered_count") or 0),
        movers_cov,
    )
    macro = (
        movers_doc.get("macro_regime")
        or tickets_doc.get("macro_regime")
        or compounding_doc.get("macro_regime")
        or {}
    )
    macro_regime = int(macro.get("regime", 0)) if isinstance(macro, dict) else 0
    macro_label = (
        str(macro.get("regime_label") or "NEUTRAL") if isinstance(macro, dict) else "NEUTRAL"
    )
    feed_sources = list(movers_doc.get("feed_sources") or tickets_doc.get("feed_sources") or [])
    pine_shas = (
        dict(compounding_doc["pine_shas"])
        if isinstance(compounding_doc.get("pine_shas"), dict)
        else {}
    )
    if compounding_doc.get("pine_omni_sha256") and "tier0_omni_sota_24x5.pine" not in pine_shas:
        pine_shas["tier0_omni_sota_24x5.pine"] = str(compounding_doc["pine_omni_sha256"])
    top_symbols = (
        list(compounding_doc["top_symbols"])[:15]
        if isinstance(compounding_doc.get("top_symbols"), list) and compounding_doc["top_symbols"]
        else [
            {
                "symbol": r.get("symbol"),
                "side": r.get("side"),
                "action_gate": r.get("action_gate") or r.get("watch_tier"),
                "score": r.get("score"),
                "rvol": r.get("rvol") if r.get("rvol") is not None else r.get("rvol_normalized"),
                "darkpool_trf_ratio": r.get("darkpool_trf_ratio"),
                "hidden_volume_ratio": r.get("hidden_volume_ratio"),
                "unusual_volume_buildup": bool(r.get("unusual_volume_buildup") is True),
            }
            for r in combined_rows[:15]
        ]
    )
    cockpit_rows = (
        list(cockpit_doc["openbb_rows"])
        if isinstance(cockpit_doc.get("openbb_rows"), list)
        else top_symbols
    )
    active_pos_raw = exec_doc.get("active_positions") or coord_doc.get("active_positions")
    active_positions = (
        [p for p in active_pos_raw if isinstance(p, dict)]
        if isinstance(active_pos_raw, list)
        else []
    )
    venue_handles_raw = exec_doc.get("venue_order_handles") or coord_doc.get("venue_order_handles")
    venue_order_handles = dict(venue_handles_raw) if isinstance(venue_handles_raw, dict) else {}
    live_rpm_raw = exec_doc.get("rate_budget_live_rpm")
    rate_budget_live_rpm = dict(live_rpm_raw) if isinstance(live_rpm_raw, dict) else {}
    adopted_external_n = max(
        int(exec_doc.get("adopted_external_positions_count") or 0),
        int(coord_doc.get("adopted_external_positions_count") or 0),
        sum(1 for p in active_positions if p.get("adopted_external") is True),
    )
    synthetic_offhours_n = max(
        int(exec_doc.get("synthetic_offhours_trailed_count") or 0),
        int(coord_doc.get("synthetic_offhours_trailed_count") or 0),
        sum(
            1
            for p in active_positions
            if str(p.get("execution_mechanism") or "").startswith("SYNTHETIC_")
        ),
    )
    peak_reverse_n = max(
        int(exec_doc.get("peak_reverse_armed_count") or 0),
        int(coord_doc.get("peak_reverse_armed_count") or 0),
        sum(1 for p in active_positions if p.get("peak_reverse_armed") is True),
    )
    rapid_reentry_n = max(
        int(exec_doc.get("rapid_reentry_ready_count") or 0),
        int(coord_doc.get("rapid_reentry_ready_count") or 0),
        sum(1 for p in active_positions if p.get("rapid_reentry_ready") is True),
    )
    active_session = (
        str(
            exec_doc.get("active_session")
            or (m_items[0].get("session") if m_items else None)
            or tickets_doc.get("active_session")
            or compounding_doc.get("active_session")
            or "CLOSED"
        )
        .strip()
        .upper()
    )
    momentum_movers: list[dict[str, Any]] = []
    for row in m_items[:15]:
        sym = str(row.get("symbol") or "").strip().upper()
        if not sym:
            continue
        cat = (
            str(row.get("calibrated_category") or row.get("potential_category") or "UNKNOWN")
            .strip()
            .upper()
        )
        sess_lbl = str(row.get("session") or active_session or "CLOSED").strip().upper()
        score_raw = row.get("score")
        rvol_raw = (
            row.get("rvol_normalized")
            if row.get("rvol_normalized") is not None
            else row.get("rvol")
        )
        trf_raw = row.get("darkpool_trf_ratio")
        momentum_movers.append(
            {
                "symbol": sym,
                "calibrated_category": cat,
                "session": sess_lbl,
                "score": float(score_raw)
                if isinstance(score_raw, (int, float)) and not isinstance(score_raw, bool)
                else 0.0,
                "rvol": float(rvol_raw)
                if isinstance(rvol_raw, (int, float)) and not isinstance(rvol_raw, bool)
                else 0.0,
                "darkpool_trf_ratio": float(trf_raw)
                if isinstance(trf_raw, (int, float)) and not isinstance(trf_raw, bool)
                else None,
                "peak_confirmed": bool(row.get("peak_confirmed") is True),
            }
        )
    momentum_ignition_n = sum(
        1 for m in momentum_movers if m["calibrated_category"] in _IGNITION_CATEGORIES
    )
    momentum_climax_n = sum(
        1
        for m in momentum_movers
        if m["calibrated_category"] == "PARABOLIC_CLIMAX_SHORT_REVERSAL" or m["peak_confirmed"]
    )
    executed_alert_ids = _collect_executed_tv_alert_ids(manifest_dir, active_positions)
    manual_dicts = (
        [p for p in manual_list if isinstance(p, dict)] if isinstance(manual_list, list) else []
    )
    staged_active_n = 0
    staged_stale_n = 0
    for preset in manual_dicts:
        aid = str(preset.get("alert_id") or "").strip().lower()
        p_vp = str(preset.get("venue_profile") or "").strip()
        p_sess = str(preset.get("session") or "").strip().upper()
        is_stale = (
            (bool(aid) and aid in executed_alert_ids)
            or not p_vp
            or (active_session != "CLOSED" and p_sess != active_session)
            or preset.get("semi_auto_confirmed") is not False
        )
        if is_stale:
            staged_stale_n += 1
        else:
            staged_active_n += 1
    return {
        "schema_version": "tier0.tv-half-auto-telemetry.v1",
        "semi_auto_confirmed": False,
        "live_execution_enabled": False,
        "qty": 1,
        "active_session": active_session,
        "tickets_count": tickets_n,
        "ready_tickets_count": ready_n,
        "standby_presets_count": standby_n,
        "schema_validated_count": int(tickets_doc.get("schema_validated_count") or 0),
        "staged_scan_presets_count": scan_n,
        "staged_manual_presets_count": manual_n,
        "staged_presets_total": scan_n + manual_n,
        "staged_alert_active_count": staged_active_n,
        "staged_alert_stale_count": staged_stale_n,
        "duckdb_audit_rows": audit_rows,
        "unusual_vol_count": unusual_vol_n,
        "darkpool_hits_count": darkpool_hits_n,
        "darkpool_trf_covered_count": darkpool_covered_n,
        "scanner_ranked_count": len(m_items),
        "scanner_extreme_eligible_count": sum(
            1 for m in m_items if m.get("extreme_mover_eligible") is True
        ),
        "momentum_movers": momentum_movers,
        "momentum_ignition_count": momentum_ignition_n,
        "momentum_climax_reversal_count": momentum_climax_n,
        "macro_regime": macro_regime,
        "macro_regime_label": macro_label,
        "feed_sources": feed_sources,
        "pine_omni_sha256": compounding_doc.get("pine_omni_sha256"),
        "pine_shas": pine_shas,
        "order_presets_present": (pack_dir / "tv_order_presets.json").is_file(),
        "finos_tv_cockpit_present": bool(cockpit_doc),
        "coordination_present": bool(coord_doc),
        "coordination_evaluated_count": int(coord_doc.get("staged_alerts_evaluated") or 0),
        "coordination_ready_count": int(coord_doc.get("ready_for_operator_confirm_count") or 0),
        "coordination_blocked_count": int(coord_doc.get("blocked_count") or 0),
        "active_trailed_positions": active_positions,
        "active_trailed_positions_count": len(active_positions),
        "adopted_external_positions_count": adopted_external_n,
        "synthetic_offhours_trailed_count": synthetic_offhours_n,
        "peak_reverse_armed_count": peak_reverse_n,
        "rapid_reentry_ready_count": rapid_reentry_n,
        "venue_order_handles": venue_order_handles,
        "rate_budget_live_rpm": rate_budget_live_rpm,
        "top_symbols": top_symbols,
        "tv_openbb_rows": cockpit_rows,
        "generated_at_et": tickets_doc.get("generated_at_et")
        or compounding_doc.get("generated_at_et"),
    }


def _live_quantity(raw: Any, *, absolute: bool = False) -> float | None:
    if isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if absolute:
        value = abs(value)
    return value if 0 <= value < float("inf") else None


def _collect_live_tier1_telemetry(manifest_dir: Path) -> dict[str, Any]:
    """Summarize the observer snapshot. Missing observations stay unknown."""
    doc = _read_json_safe(manifest_dir / "live_account_tier1_telemetry_manifest.json")
    audit = doc.get("lossless_coverage_audit")
    totals = (audit if isinstance(audit, dict) else {}) | doc

    raw_positions = doc.get("open_positions")
    positions = raw_positions if isinstance(raw_positions, list) else []
    count = _live_quantity(totals.get("live_open_positions_count"))
    rows_available = isinstance(raw_positions, list) and all(isinstance(p, dict) for p in positions)
    if rows_available and count is None:
        count = len(positions)
    complete_rows = rows_available and count == len(positions)

    def position_sum(field: str) -> float | None:
        if not complete_rows:
            return None
        result = 0.0
        for position in positions:
            value = _live_quantity(position.get(field), absolute=field == "qty")
            if value is None:
                return None
            if field == "extended_hours_protective_stop_shares":
                qty = _live_quantity(position.get("qty"), absolute=True)
                if qty is None:
                    return None
                value = min(value, qty)
            result += value
        return result

    def share_count(total_field: str, position_field: str) -> float | None:
        value = _live_quantity(totals.get(total_field))
        return value if value is not None else position_sum(position_field)

    total = share_count("live_total_open_shares", "qty")
    protected = share_count("live_protected_shares_count", "protected_shares")
    unprotected = share_count("live_unprotected_shares_count", "unprotected_shares")
    if total is not None and protected is not None:
        unprotected = max(unprotected or 0.0, total - protected)

    extended = position_sum("extended_hours_protective_stop_shares")
    ratio = _live_quantity(totals.get("extended_hours_protected_ratio"))
    if ratio is not None:
        ratio = min(ratio, 1.0)
    elif total == 0:
        ratio = 1.0
    elif total is not None and extended is not None:
        ratio = round(min(total, extended) / total, 6)

    all_protected = None
    if unprotected is not None:
        all_protected = unprotected == 0 and totals.get("all_live_shares_protected") is not False
    elif totals.get("all_live_shares_protected") is False:
        all_protected = False

    generated_at = doc.get("generated_at_utc")
    session = doc.get("active_session")
    if isinstance(generated_at, str):
        try:
            observed = datetime.fromisoformat(generated_at)
            if observed.utcoffset() is not None:
                session = eng.classify_us_equity_session_et(
                    int(observed.timestamp() * 1_000_000_000)
                )
        except (OverflowError, ValueError):
            session = None

    per_sym_positions: list[dict[str, Any]] = []
    if rows_available:
        for position in positions:
            sym = str(position.get("symbol") or "").strip().upper()
            if not sym:
                continue
            qty_v = _live_quantity(position.get("qty"), absolute=True)
            prot_v = _live_quantity(position.get("protected_shares"))
            unprot_v = _live_quantity(position.get("unprotected_shares"))
            if unprot_v is None and qty_v is not None and prot_v is not None:
                unprot_v = max(0.0, qty_v - prot_v)
            ext_v = _live_quantity(position.get("extended_hours_protective_stop_shares"))
            if qty_v is not None and ext_v is not None:
                ext_v = min(qty_v, ext_v)
            r612_raw = position.get("existing_stops_rule_612_compliant")
            r612_v = float(r612_raw) if isinstance(r612_raw, bool) else None
            upl_raw = position.get("unrealized_pl")
            upl_v = (
                float(upl_raw)
                if isinstance(upl_raw, (int, float))
                and not isinstance(upl_raw, bool)
                and math.isfinite(float(upl_raw))
                else 0.0
            )
            per_sym_positions.append(
                {
                    "symbol": sym,
                    "side": str(position.get("side") or position.get("broker_side") or "LONG")
                    .strip()
                    .upper(),
                    "qty": qty_v if qty_v is not None else 0.0,
                    "protected_shares": prot_v if prot_v is not None else 0.0,
                    "unprotected_shares": unprot_v if unprot_v is not None else 0.0,
                    "ext_hours_protected_shares": ext_v if ext_v is not None else 0.0,
                    "rule612_compliant": r612_v,
                    "unrealized_pl_usd": upl_v,
                }
            )

    return {
        "present": bool(doc),
        "read_only": doc.get("read_only"),
        "live_execution_enabled": doc.get("live_execution_enabled"),
        "generated_at_utc": generated_at,
        "active_session": session,
        "observer_reported_session": doc.get("active_session"),
        "open_positions_count": int(count) if count is not None else None,
        "total_open_shares": total,
        "protected_shares_count": protected,
        "unprotected_shares_count": unprotected,
        "extended_hours_protected_shares": extended,
        "extended_hours_protected_ratio": ratio,
        "all_shares_protected": all_protected,
        "open_positions": per_sym_positions,
    }


MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS = 100


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    return fv if math.isfinite(fv) else None


def _collect_persymbol_telemetry(
    manifest_dir: Path,
    live_tier1: dict[str, Any],
    active_trailed: list[dict[str, Any]],
) -> dict[str, Any]:
    """Collect bounded per-symbol Sim/Paper/TCA/Calibration telemetry for Prometheus & OTel."""
    live_syms = {
        str(p["symbol"]).strip().upper()
        for p in (live_tier1.get("open_positions") or [])
        if isinstance(p, dict) and p.get("symbol")
    }
    active_syms = {
        str(p["symbol"]).strip().upper()
        for p in active_trailed
        if isinstance(p, dict) and p.get("symbol")
    }

    ps_manifest = _read_json_safe(manifest_dir / "persymbol_e2e_2020_2026_manifest.json")
    parity_doc = _read_json_safe(manifest_dir / "tca_parity_reconciliation_manifest.json")

    paper_tca_map: dict[str, dict[str, Any]] = {}
    raw_ptca = ps_manifest.get("postwall_paper_tca_by_symbol")
    if isinstance(raw_ptca, dict):
        for sym, row in raw_ptca.items():
            if isinstance(row, dict):
                paper_tca_map[str(sym).strip().upper()] = row

    # Aggregate TCA parity strata uniquely by (symbol, leg, session_bucket).
    parity_grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    for item in parity_doc.get("strata") or []:
        if not isinstance(item, dict):
            continue
        sym = str(item.get("symbol") or "").strip().upper()
        if not sym:
            continue
        leg = str(item.get("leg") or "COMBINED").strip().upper()
        sess = str(item.get("session_bucket") or "RTH").strip().upper()
        bucket = parity_grouped.setdefault(
            (sym, leg, sess),
            {"notional_sum": 0.0, "slip_num": 0.0, "slip_vals": [], "fill_vals": [], "env": []},
        )
        notional = max(0.0, _finite_float(item.get("notional_usd")) or 0.0)
        slip = _finite_float(item.get("slippage_bps_drift"))
        fill_d = _finite_float(item.get("fill_rate_drift"))
        env_v = item.get("parity_within_2x_envelope")
        if slip is not None:
            bucket["slip_vals"].append(slip)
            if notional > 0.0:
                bucket["notional_sum"] += notional
                bucket["slip_num"] += slip * notional
        if fill_d is not None:
            bucket["fill_vals"].append(fill_d)
        if isinstance(env_v, bool):
            bucket["env"].append(env_v)

    tca_parity_rows: list[dict[str, Any]] = []
    parity_syms: set[str] = set()
    for (sym, leg, sess), b in sorted(parity_grouped.items()):
        parity_syms.add(sym)
        if b["notional_sum"] > 0.0:
            slip_val = b["slip_num"] / b["notional_sum"]
        elif b["slip_vals"]:
            slip_val = sum(b["slip_vals"]) / len(b["slip_vals"])
        else:
            slip_val = 0.0
        fill_val = sum(b["fill_vals"]) / len(b["fill_vals"]) if b["fill_vals"] else 0.0
        within_2x = 1.0 if (b["env"] and all(b["env"])) else 0.0
        tca_parity_rows.append(
            {
                "symbol": sym,
                "leg": leg,
                "session_bucket": sess,
                "slippage_drift_bps": slip_val,
                "fill_rate_drift": fill_val,
                "within_2x_envelope": within_2x,
            }
        )

    # Determine bounded symbol allowlist: active paper + live + <=100 core sim symbols.
    core_candidates: list[str] = []
    seen_core: set[str] = set()
    for item in ps_manifest.get("symbol_catalog") or []:
        if not isinstance(item, dict) or not item.get("value"):
            continue
        sym = str(item["value"]).strip().upper()
        is_core = bool(
            item.get("has_tearsheet")
            or item.get("in_full_prewall_60")
            or item.get("in_bear_2022_2023_13")
            or item.get("in_calibrated_27")
            or item.get("has_postwall_paper_tca")
            or item.get("has_live_tier1_position")
        )
        if is_core and sym not in seen_core:
            seen_core.add(sym)
            core_candidates.append(sym)
    bounded_core = core_candidates[:MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS]
    allowed_symbols = live_syms | active_syms | parity_syms | set(paper_tca_map) | set(bounded_core)

    # Read summary parquet if available to hydrate paper TCA fallback & calibrated floors.
    summary_pq = manifest_dir / "persymbol_unified_summary.parquet"
    rows_pq = manifest_dir / "persymbol_e2e_2020_2026_rows.parquet"
    trailing_rows: list[dict[str, Any]] = []
    trailing_src = ps_manifest.get("per_symbol_trailing_and_risk")
    if isinstance(trailing_src, dict):
        for sym, tinfo in sorted(trailing_src.items()):
            s_up = str(sym).strip().upper()
            if s_up not in allowed_symbols or not isinstance(tinfo, dict):
                continue
            for sess_col, sess_lbl in (
                ("rth_min_trailing_pct", "RTH"),
                ("premarket_min_trailing_pct", "PRE_MARKET"),
                ("afterhours_min_trailing_pct", "AFTER_HOURS"),
                ("overnight_min_trailing_pct", "OVERNIGHT"),
            ):
                fv = _finite_float(tinfo.get(sess_col))
                if fv is not None:
                    trailing_rows.append(
                        {"symbol": s_up, "session": sess_lbl, "min_trailing_pct": fv}
                    )

    if not paper_tca_map and summary_pq.is_file():
        try:
            sdf = pl.read_parquet(summary_pq)
            for r in sdf.iter_rows(named=True):
                sym = str(r.get("symbol") or "").strip().upper()
                if not sym:
                    continue
                if (r.get("paper_fills_count") or 0) > 0:
                    paper_tca_map[sym] = {
                        "fills_count": r.get("paper_fills_count"),
                        "mean_is_bps": r.get("paper_mean_is_bps"),
                        "p95_is_bps": r.get("paper_p95_is_bps"),
                        "mean_markout_60s_bps": r.get("paper_mean_markout_60s_bps"),
                    }
                    allowed_symbols.add(sym)
        except Exception as exc:  # noqa: BLE001
            _ = exc

    paper_rows: list[dict[str, Any]] = []
    for sym in sorted(paper_tca_map):
        row = paper_tca_map[sym]
        fills_v = _finite_float(row.get("fills_count")) or 0.0
        mean_is_v = _finite_float(row.get("mean_is_bps"))
        p95_is_v = _finite_float(row.get("p95_is_bps"))
        mk60_v = _finite_float(row.get("mean_markout_60s_bps"))
        if fills_v <= 0 and mean_is_v is None:
            continue
        paper_rows.append(
            {
                "symbol": sym,
                "fills_count": fills_v,
                "mean_is_bps": mean_is_v if mean_is_v is not None else 0.0,
                "p95_is_bps": p95_is_v if p95_is_v is not None else 0.0,
                "markout_60s_bps": mk60_v if mk60_v is not None else 0.0,
            }
        )

    # Sim E2E rows (bounded to allowed_symbols and deduplicated per symbol/strategy/leg/regime).
    sim_dedup: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    raw_sim_rows: list[dict[str, Any]] = []
    if rows_pq.is_file() and allowed_symbols:
        try:
            qdf = (
                pl.scan_parquet(str(rows_pq))
                .filter(
                    pl.col("prewall_only").fill_null(False)
                    & ~pl.col("postwall_observational").fill_null(False)
                    & pl.col("symbol").is_in(sorted(allowed_symbols))
                )
                .select(
                    [
                        "symbol",
                        "strategy_id",
                        "arm_id",
                        "leg",
                        "year_regime",
                        "net_pnl_usd",
                        "win_rate",
                        "profit_factor",
                        "trades_count",
                        "trailing_ratchets",
                        "max_lock_tier_max",
                    ]
                )
                .collect()
            )
            raw_sim_rows = qdf.to_dicts()
        except Exception as exc:  # noqa: BLE001
            _ = exc
    if not raw_sim_rows:
        core_rows = ps_manifest.get("core_symbol_rows")
        if isinstance(core_rows, list):
            raw_sim_rows = [
                r
                for r in core_rows
                if isinstance(r, dict)
                and str(r.get("symbol") or "").strip().upper() in allowed_symbols
            ]

    for r in raw_sim_rows:
        sym = str(r.get("symbol") or "").strip().upper()
        strat = str(r.get("strategy_id") or "").strip()
        leg = str(r.get("leg") or "COMBINED").strip().upper()
        regime = str(r.get("year_regime") or "ALL_PREWALL").strip()
        arm_id = str(r.get("arm_id") or "")
        if not sym or not strat:
            continue
        # Prefer headline S5 arm over secondary arms when deduplicating to protect cardinality.
        is_headline = (
            arm_id == "B1_PL_FIXED_OHLC_CENTRAL_ETB_ALL" or strat != "S5_PAPER_RULE_REPLAY_V1"
        )
        key = (sym, strat, leg, regime)
        if key in sim_dedup and not is_headline:
            continue
        net_v = _finite_float(r.get("net_pnl_usd"))
        wr_v = _finite_float(r.get("win_rate"))
        pf_v = _finite_float(r.get("profit_factor"))
        tr_v = _finite_float(r.get("trades_count"))
        rat_v = _finite_float(r.get("trailing_ratchets"))
        mlt_v = _finite_float(r.get("max_lock_tier_max"))
        if net_v is None and tr_v is None and rat_v is None and mlt_v is None:
            continue
        sim_dedup[key] = {
            "symbol": sym,
            "strategy_id": strat,
            "leg": leg,
            "regime": regime,
            "net_pnl_usd": net_v if net_v is not None else 0.0,
            "win_rate": wr_v if wr_v is not None else 0.0,
            "profit_factor": pf_v if pf_v is not None else 0.0,
            "trades_count": tr_v if tr_v is not None else 0.0,
            "trailing_ratchets": rat_v if rat_v is not None else 0.0,
            "max_lock_tier": mlt_v if mlt_v is not None else 0.0,
        }

    return {
        "core_symbols_cap": MAX_PERSYMBOL_TELEMETRY_CORE_SYMBOLS,
        "core_symbols_count": len(bounded_core),
        "paper_tca": paper_rows,
        "tca_parity_strata": tca_parity_rows,
        "sim_metrics": [sim_dedup[k] for k in sorted(sim_dedup)],
        "calibrated_trailing": trailing_rows,
    }


def _live_coverage_gauges(manifest: dict[str, Any]) -> dict[str, float]:
    """Use NaN for unknown observations, including archived missing-manifest defaults."""
    source = manifest.get("live_tier1_telemetry")
    telemetry = source if isinstance(source, dict) else {}
    present = telemetry.get("present") is True
    values = {"telemetry_present": float(present)}
    for key in (
        "unprotected_shares_count",
        "extended_hours_protected_ratio",
        "open_positions_count",
        "all_shares_protected",
    ):
        value = telemetry.get(key) if present else None
        values[key] = float(value) if value is not None else float("nan")
    return values


class PaperPerformanceAggregator:
    """Aggregate isolated per-lane status, TCA & DuckDB telemetry into manifest + FINOS JSON."""

    def __init__(self, manifest_dir: Path | None = None, *, duckdb_glob: str | None = None) -> None:
        self.manifest_dir = manifest_dir or default_manifest_dir()
        self.duckdb_glob = duckdb_glob

    def _resolve_duckdb_path(self, account: str) -> Path:
        primary = self.manifest_dir / _duckdb_filename(account)
        if primary.is_file():
            return primary
        pattern = self.duckdb_glob or f"{account.lower()}_*.duckdb"
        matches = sorted(self.manifest_dir.glob(pattern))
        return matches[0] if matches else primary

    def _collect_lane_with_samples(self, account: str) -> tuple[dict[str, Any], dict[str, Any]]:
        slug = account.lower()
        status = _read_json_safe(self.manifest_dir / f"{slug}_live_automation_status.json")
        today_et = datetime.now(_NY_TZ).date()
        duck_path = self._resolve_duckdb_path(account)
        duck = _read_duckdb_counts(duck_path, today_et)
        # R8 (Codex R5 F6): a lane's economics are only complete after a successful ledger
        # snapshot read. A missing or unreadable ledger keeps its zero defaults but is flagged.
        snapshot_ok = duck.get("snapshot_available") is True
        snapshot_reason: str | None = (
            None
            if snapshot_ok
            else str(duck.get("unavailable_reason") or f"LEDGER_UNAVAILABLE: {duck_path}")
        )
        default_lane = (
            ALPACA_LANE_PROFILES[account]["lane_id"]
            if account in ALPACA_LANE_PROFILES
            else "IBKR_SMART_24X5"
        )
        lane_id = str(status.get("lane_id") or status.get("strategy_profile") or default_lane)
        fast_sells = int(
            status.get("fast_sells")
            or (
                int(status.get("lossless_fast_sells") or 0) + int(status.get("fast_scratches") or 0)
            )
        )
        entries = max(int(status.get("entries") or 0), int(duck.get("duckdb_entries") or 0))
        entries_60s = int(status.get("entries_60s") or 0)
        orders_submitted = max(int(status.get("orders_submitted") or 0), duck["duckdb_orders"])
        if "fills" in status:
            fills = max(int(status["fills"]), duck["tca_fills_count"])
        else:
            fills = duck["tca_fills_count"]

        fill_details: list[dict[str, Any]] = duck["tca_fill_details"]
        lane_tca_detail = _summarize_tca_fill_details(fill_details)
        lane_fifo = compute_fifo_roundtrip_attribution(fill_details)

        status_rts = int(status.get("session_roundtrips") or 0)
        db_rts = int(duck["roundtrips"] or 0)
        rts = max(status_rts, db_rts, int(lane_fifo["roundtrips"]))
        status_pnl = status.get("session_realized_pnl_usd")
        if status_pnl is not None and float(status_pnl or 0.0) != 0.0:
            pnl_usd = float(status_pnl)
        elif db_rts > 0:
            pnl_usd = float(duck["realized_pnl_usd"])
        else:
            pnl_usd = float(lane_fifo["realized_pnl_usd"])

        if db_rts > 0 and lane_fifo["roundtrips"] == 0:
            lane_win_count: int | None = int(duck["wins"] or 0)
            lane_loss_count: int | None = max(0, db_rts - lane_win_count)
            lane_win_rate: float | None = round(lane_win_count / db_rts, 6)
        else:
            lane_win_count = (
                int(lane_fifo["win_count"]) if lane_fifo["win_count"] is not None else None
            )
            lane_loss_count = (
                int(lane_fifo["loss_count"]) if lane_fifo["loss_count"] is not None else None
            )
            lane_win_rate = (
                float(lane_fifo["win_rate"]) if lane_fifo["win_rate"] is not None else None
            )

        is_vals: list[Decimal] = duck["tca_is_bps"]
        net_vals: list[Decimal] = duck["tca_total_net_cost_bps"]
        borrow_usd: Decimal = duck["tca_borrow_fee_usd"]
        borrow_bps_vals: list[Decimal] = duck["tca_borrow_bps"]
        mk60_vals: list[Decimal] = duck["tca_markout_60s_bps"]

        ext_orders = max(int(status.get("extended_hours_orders") or 0), duck["ext_orders_db"])
        ext_protected = max(
            int(status.get("extended_hours_protected") or 0), duck["ext_protected_db"]
        )
        ext_ratio = (min(ext_protected, ext_orders) / ext_orders) if ext_orders > 0 else 1.0
        sub_vs_fill_ratio = (
            min(1.0, fills / orders_submitted)
            if orders_submitted > 0
            else (1.0 if fills > 0 else 0.0)
        )

        dd_pct = round(float(status.get("daily_drawdown_pct") or 0.0), 6)
        status_latched = bool(
            status.get("breaker_tripped")
            or status.get("daily_drawdown_breaker_latched")
            or dd_pct >= 0.015
            or dd_pct <= -0.015
        )
        if generated_at := status.get("generated_at_utc"):
            try:
                observed = datetime.fromisoformat(generated_at)
                if (
                    observed.utcoffset() is not None
                    and observed.astimezone(_NY_TZ).date() != today_et
                ):
                    status_latched = False
                    dd_pct = 0.0
            except (ValueError, TypeError):
                pass  # Undated legacy status retains its existing breaker fallback.
        breaker_latched = bool(duck.get("breaker_latched_db") or status_latched)
        default_vp = "IBKR_PAPER_4002" if account == IBKR_PAPER_ACCOUNT else "ALPACA_PAPER_1000"
        default_rpm = 3000 if account == IBKR_PAPER_ACCOUNT else 1000
        default_res = 300 if account == IBKR_PAPER_ACCOUNT else 100
        raw_equity = _opt_num_float(status.get("equity"))
        equity_val = round(raw_equity, 2) if raw_equity is not None else None
        acct_sub = status.get("account")
        raw_cash = _opt_num_float(
            status.get("cash")
            if status.get("cash") is not None
            else (acct_sub.get("cash") if isinstance(acct_sub, Mapping) else None)
        )
        if raw_cash is None and equity_val is not None:
            pos_list = status.get("open_positions")
            if not isinstance(pos_list, list):
                exec_doc = _read_json_safe(self.manifest_dir / "paper_farm_execution_status.json")
                raw_active = exec_doc.get("active_positions")
                pos_list = (
                    [
                        p
                        for p in raw_active
                        if isinstance(p, Mapping)
                        and str(p.get("account") or "").strip().upper() == account.upper()
                    ]
                    if isinstance(raw_active, list)
                    else []
                )
            open_mv_sum = 0.0
            for pos in pos_list:
                if not isinstance(pos, Mapping):
                    continue
                mv = _opt_num_float(pos.get("market_value"))
                if mv is None:
                    q_v = _opt_num_float(pos.get("qty")) or 0.0
                    px_v = (
                        _opt_num_float(
                            pos.get("current_price")
                            or pos.get("last_price")
                            or pos.get("entry_price")
                        )
                        or 0.0
                    )
                    mv = q_v * px_v
                open_mv_sum += abs(mv)
            cash_val: float | None = round(max(0.0, equity_val - open_mv_sum), 2)
        else:
            cash_val = round(raw_cash, 2) if raw_cash is not None else None
        cash_util_pct = (
            round(max(0.0, (equity_val - cash_val) / equity_val * 100.0), 2)
            if (equity_val is not None and equity_val > 0.0 and cash_val is not None)
            else None
        )
        metrics = {
            "worker_fills": duck["worker_fills"],
            "account": account,
            "lane_id": lane_id,
            "venue_profile": str(status.get("venue_profile") or default_vp),
            "rate_budget_max_rpm": int(status.get("rate_budget_max_rpm") or default_rpm),
            "exit_reserve_rpm": int(status.get("exit_reserve_rpm") or default_res),
            "paper_only": True,
            "live_execution_enabled": False,
            "equity": equity_val,
            "cash": cash_val,
            "cash_utilization_pct": cash_util_pct,
            "open_positions_count": int(status.get("open_positions_count") or 0),
            "drawdown_pct": dd_pct,
            "breaker_latched": breaker_latched,
            "entries": entries,
            "entries_60s": entries_60s,
            "orders_submitted": orders_submitted,
            "fills": fills,
            "tca_fills_count": duck["tca_fills_count"],
            "unique_orders_count": lane_tca_detail["unique_orders_count"],
            "mean_is_bps": round(float(_mean_decimal(is_vals)), 6),
            "median_is_bps": round(float(_percentile_decimal(is_vals, Decimal("0.50"))), 6),
            "p90_is_bps": round(float(_percentile_decimal(is_vals, Decimal("0.90"))), 6),
            "p95_is_bps": round(float(_percentile_decimal(is_vals, Decimal("0.95"))), 6),
            "order_mean_is_bps": lane_tca_detail["order_mean_is_bps"],
            "order_median_is_bps": lane_tca_detail["order_median_is_bps"],
            "notional_weighted_is_bps": lane_tca_detail["notional_weighted_is_bps"],
            "mean_execution_bps": lane_tca_detail["mean_execution_bps"],
            "order_mean_execution_bps": lane_tca_detail["order_mean_execution_bps"],
            "mean_delay_bps": lane_tca_detail["mean_delay_bps"],
            "liquid_ge10_fills_count": lane_tca_detail["liquid_ge10_fills_count"],
            "liquid_ge10_orders_count": lane_tca_detail["liquid_ge10_orders_count"],
            "liquid_ge10_mean_is_bps": lane_tca_detail["liquid_ge10_mean_is_bps"],
            "liquid_ge10_order_mean_is_bps": lane_tca_detail["liquid_ge10_order_mean_is_bps"],
            "liquid_ge10_notional_weighted_is_bps": lane_tca_detail[
                "liquid_ge10_notional_weighted_is_bps"
            ],
            "mean_total_net_cost_bps": round(float(_mean_decimal(net_vals)), 6),
            "total_borrow_fee_usd": round(float(borrow_usd), 6),
            "mean_borrow_bps": round(float(_mean_decimal(borrow_bps_vals)), 6),
            "mean_markout_60s_bps": (
                round(float(_mean_decimal(mk60_vals)), 6) if mk60_vals else None
            ),
            "extended_hours_orders": ext_orders,
            "extended_hours_protected": ext_protected,
            "extended_hours_protected_ratio": round(ext_ratio, 6),
            "submitted_vs_filled_ratio": round(sub_vs_fill_ratio, 6),
            "auto_shorts": int(status.get("auto_shorts") or 0),
            "reverses": int(status.get("reverses") or 0),
            "reentries": int(status.get("reentries") or 0),
            "stop_replaces": int(status.get("stop_replaces") or 0),
            "fast_sells": fast_sells,
            "roundtrips": rts,
            "realized_pnl_usd": round(pnl_usd, 2),
            "win_count": lane_win_count,
            "loss_count": lane_loss_count,
            "win_rate": lane_win_rate,
            "profit_factor": lane_fifo["profit_factor"],
            "avg_win_usd": lane_fifo["avg_win_usd"],
            "avg_loss_usd": lane_fifo["avg_loss_usd"],
            "expectancy_usd": lane_fifo["expectancy_usd"],
            "per_symbol_roundtrip_pnl": lane_fifo["per_symbol_roundtrip_pnl"],
            "excluded_fills_count": int(lane_fifo["excluded_fills_count"]),
            "excluded_fill_reasons": dict(lane_fifo["excluded_fill_reasons"]),
            "unresolved_ambiguous_ties_count": int(lane_fifo["unresolved_ambiguous_ties_count"]),
            "malformed_sequence_fills_count": int(lane_fifo["malformed_sequence_fills_count"]),
            "indeterminate_trade_metrics": list(lane_fifo["indeterminate_trade_metrics"]),
            "economics_complete": bool(snapshot_ok and lane_fifo["economics_complete"]),
            "snapshot_available": snapshot_ok,
            "unavailable_reason": snapshot_reason,
            "duckdb_orders": duck["duckdb_orders"],
            "duckdb_entries": duck["duckdb_entries"],
            "status_present": bool(status),
            "ready": bool(status.get("ready") is True) if account == IBKR_PAPER_ACCOUNT else None,
            "tcp_reachable": (
                bool(status.get("tcp_reachable") is True)
                if account == IBKR_PAPER_ACCOUNT and status.get("tcp_reachable") is not None
                else None
            ),
            "account_id": (
                str(status["account_id"])
                if account == IBKR_PAPER_ACCOUNT and status.get("account_id")
                else None
            ),
        }
        samples: dict[str, Any] = {
            "is_bps": is_vals,
            "net_bps": net_vals,
            "borrow_usd": borrow_usd,
            "borrow_bps": borrow_bps_vals,
            "markout_60s_bps": mk60_vals,
            "fill_details": fill_details,
        }
        return metrics, samples

    def collect_lane_metrics(self, account: str) -> dict[str, Any]:
        metrics, _ = self._collect_lane_with_samples(account)
        return metrics

    def aggregate(
        self,
        *,
        accounts: tuple[str, ...] = ALL_FARM_ACCOUNTS,
        output_path: Path | None = None,
        finos_output_path: Path | None = None,
        prom_output_path: Path | None = None,
        otlp_endpoint: str | None = None,
    ) -> dict[str, Any]:
        lanes: dict[str, dict[str, Any]] = {}
        all_is: list[Decimal] = []
        all_net: list[Decimal] = []
        all_borrow_bps: list[Decimal] = []
        all_mk60: list[Decimal] = []
        all_fill_details: list[dict[str, Any]] = []
        total_borrow_usd = _DEC_ZERO

        for acct in accounts:
            metrics, samples = self._collect_lane_with_samples(acct)
            lanes[acct] = metrics
            is_s = samples["is_bps"]
            net_s = samples["net_bps"]
            bb_s = samples["borrow_bps"]
            mk_s = samples["markout_60s_bps"]
            fd_s = samples["fill_details"]
            b_u = samples["borrow_usd"]
            if isinstance(is_s, list):
                all_is.extend(is_s)
            if isinstance(net_s, list):
                all_net.extend(net_s)
            if isinstance(bb_s, list):
                all_borrow_bps.extend(bb_s)
            if isinstance(mk_s, list):
                all_mk60.extend(mk_s)
            if isinstance(fd_s, list):
                all_fill_details.extend(fd_s)
            if isinstance(b_u, Decimal):
                total_borrow_usd += b_u

        _agg_cols = (
            "orders_submitted",
            "fills",
            "extended_hours_orders",
            "extended_hours_protected",
            "entries",
            "auto_shorts",
            "reverses",
            "reentries",
            "stop_replaces",
            "fast_sells",
            "roundtrips",
            "realized_pnl_usd",
        )
        df = pl.DataFrame([{col: m[col] for col in _agg_cols} for m in lanes.values()])
        max_dd = max((float(m["drawdown_pct"]) for m in lanes.values()), default=0.0)
        total_submitted = int(df["orders_submitted"].sum())
        total_fills = int(df["fills"].sum())
        total_ext_orders = int(df["extended_hours_orders"].sum())
        total_ext_protected = int(df["extended_hours_protected"].sum())
        ext_protected_ratio = (
            min(total_ext_protected, total_ext_orders) / total_ext_orders
            if total_ext_orders > 0
            else 1.0
        )
        submitted_vs_filled_ratio = (
            min(1.0, total_fills / total_submitted)
            if total_submitted > 0
            else (1.0 if total_fills > 0 else 0.0)
        )

        combined_tca_detail = _summarize_tca_fill_details(all_fill_details)
        tca_summary = {
            "tca_fills_count": len(all_is),
            "unique_orders_count": combined_tca_detail["unique_orders_count"],
            "orders_submitted": total_submitted,
            "fills_confirmed": total_fills,
            "mean_is_bps": round(float(_mean_decimal(all_is)), 6),
            "median_is_bps": round(float(_percentile_decimal(all_is, Decimal("0.50"))), 6),
            "p90_is_bps": round(float(_percentile_decimal(all_is, Decimal("0.90"))), 6),
            "p95_is_bps": round(float(_percentile_decimal(all_is, Decimal("0.95"))), 6),
            "order_mean_is_bps": combined_tca_detail["order_mean_is_bps"],
            "order_median_is_bps": combined_tca_detail["order_median_is_bps"],
            "notional_weighted_is_bps": combined_tca_detail["notional_weighted_is_bps"],
            "mean_execution_bps": combined_tca_detail["mean_execution_bps"],
            "order_mean_execution_bps": combined_tca_detail["order_mean_execution_bps"],
            "mean_delay_bps": combined_tca_detail["mean_delay_bps"],
            "liquid_ge10_fills_count": combined_tca_detail["liquid_ge10_fills_count"],
            "liquid_ge10_orders_count": combined_tca_detail["liquid_ge10_orders_count"],
            "liquid_ge10_mean_is_bps": combined_tca_detail["liquid_ge10_mean_is_bps"],
            "liquid_ge10_order_mean_is_bps": combined_tca_detail["liquid_ge10_order_mean_is_bps"],
            "liquid_ge10_notional_weighted_is_bps": combined_tca_detail[
                "liquid_ge10_notional_weighted_is_bps"
            ],
            "mean_total_net_cost_bps": round(float(_mean_decimal(all_net)), 6),
            "total_borrow_fee_usd": round(float(total_borrow_usd), 6),
            "mean_borrow_bps": round(float(_mean_decimal(all_borrow_bps)), 6),
            "mean_markout_60s_bps": (
                round(float(_mean_decimal(all_mk60)), 6) if all_mk60 else None
            ),
            "extended_hours_orders": total_ext_orders,
            "extended_hours_protected": total_ext_protected,
            "extended_hours_protected_ratio": round(ext_protected_ratio, 6),
            "submitted_vs_filled_ratio": round(submitted_vs_filled_ratio, 6),
        }

        combined = {
            "combined_equity_usd": round(
                sum(m["equity"] for m in lanes.values() if m["equity"] is not None), 2
            ),
            "accounts_with_equity": sum(m["equity"] is not None for m in lanes.values()),
            "max_drawdown_pct": round(max_dd, 6),
            "any_breaker_latched": any(bool(m.get("breaker_latched")) for m in lanes.values()),
            "entries": int(df["entries"].sum()),
            "orders_submitted": total_submitted,
            "fills": total_fills,
            "auto_shorts": int(df["auto_shorts"].sum()),
            "reverses": int(df["reverses"].sum()),
            "reentries": int(df["reentries"].sum()),
            "stop_replaces": int(df["stop_replaces"].sum()),
            "fast_sells": int(df["fast_sells"].sum()),
            "roundtrips": int(df["roundtrips"].sum()),
            "realized_pnl_usd": round(float(df["realized_pnl_usd"].sum()), 2),
            "tca_fills_count": tca_summary["tca_fills_count"],
            "unique_orders_count": tca_summary["unique_orders_count"],
            "mean_is_bps": tca_summary["mean_is_bps"],
            "median_is_bps": tca_summary["median_is_bps"],
            "p90_is_bps": tca_summary["p90_is_bps"],
            "p95_is_bps": tca_summary["p95_is_bps"],
            "order_mean_is_bps": tca_summary["order_mean_is_bps"],
            "order_median_is_bps": tca_summary["order_median_is_bps"],
            "notional_weighted_is_bps": tca_summary["notional_weighted_is_bps"],
            "mean_execution_bps": tca_summary["mean_execution_bps"],
            "order_mean_execution_bps": tca_summary["order_mean_execution_bps"],
            "mean_delay_bps": tca_summary["mean_delay_bps"],
            "liquid_ge10_fills_count": tca_summary["liquid_ge10_fills_count"],
            "liquid_ge10_orders_count": tca_summary["liquid_ge10_orders_count"],
            "liquid_ge10_mean_is_bps": tca_summary["liquid_ge10_mean_is_bps"],
            "liquid_ge10_order_mean_is_bps": tca_summary["liquid_ge10_order_mean_is_bps"],
            "liquid_ge10_notional_weighted_is_bps": tca_summary[
                "liquid_ge10_notional_weighted_is_bps"
            ],
            "mean_total_net_cost_bps": tca_summary["mean_total_net_cost_bps"],
            "total_borrow_fee_usd": tca_summary["total_borrow_fee_usd"],
            "extended_hours_protected_ratio": tca_summary["extended_hours_protected_ratio"],
            "submitted_vs_filled_ratio": tca_summary["submitted_vs_filled_ratio"],
        }
        now_iso = datetime.now(UTC).isoformat()
        tv_half_auto = _collect_tv_half_auto_telemetry(self.manifest_dir)
        worker = _read_json_safe(self.manifest_dir / "paper_farm_execution_status.json")
        heartbeat = worker.get("generated_at_utc", "")
        try:
            age = (datetime.now(UTC) - datetime.fromisoformat(heartbeat)).total_seconds()
        except (ValueError, TypeError):
            age = float("inf")
        supervising = (
            0 <= age < 90
            and worker.get("status") in {"SUPERVISING", "ORDER_ACKNOWLEDGED"}
            and worker.get("entry_fault") is False
        )
        active_trailed = list(tv_half_auto.get("active_trailed_positions") or [])
        active_by_acct: dict[str, list[str]] = {}
        for pos in active_trailed:
            acct_key = str(pos.get("account") or "").strip().upper()
            sym_val = str(pos.get("symbol") or "").strip().upper()
            if acct_key and sym_val:
                active_by_acct.setdefault(acct_key, []).append(sym_val)
        for account, metrics in lanes.items():
            lane_syms = sorted(set(active_by_acct.get(account, ())))
            metrics["open_positions"] = lane_syms
            if supervising and lane_syms:
                metrics["open_positions_count"] = max(
                    int(metrics.get("open_positions_count") or 0), len(lane_syms)
                )
            metrics["worker_verified"] = (
                account in ALPACA_LANE_PROFILES and supervising and metrics["worker_fills"] > 0
            )
        ibkr = _read_json_safe(self.manifest_dir / "ibkr_du_4002_live_automation_status.json")
        ibkr_tcp_ok = ibkr.get("tcp_reachable") is True
        ibkr_ready = ibkr.get("ready") is True
        deployed_blockers: list[str] = []
        if not ibkr_tcp_ok:
            deployed_blockers.append("IBKR_DU_4002:tcp_unreachable")
        elif not ibkr_ready:
            deployed_blockers.append("IBKR_DU_4002:du_handshake_unverified")
        if not supervising:
            deployed_blockers.append(f"SUPERVISOR:{worker.get('status') or 'MISSING'}")
        for account in ALPACA_LANE_PROFILES:
            if lanes.get(account, {}).get("worker_verified") is not True:
                wf = int(lanes.get(account, {}).get("worker_fills") or 0)
                deployed_blockers.append(f"{account}:worker_fills={wf}")
        deployed = (
            ibkr_tcp_ok
            and ibkr_ready
            and all(
                lanes.get(account, {}).get("worker_verified") is True
                for account in ALPACA_LANE_PROFILES
            )
        )
        venue_handles = tv_half_auto.get("venue_order_handles")
        vh_dict = venue_handles if isinstance(venue_handles, dict) else {}
        alpaca_vp = str(
            vh_dict.get("alpaca_venue_profile")
            or next(
                (
                    lanes[a]["venue_profile"]
                    for a in ALPACA_LANE_PROFILES
                    if a in lanes and lanes[a].get("venue_profile")
                ),
                "ALPACA_PAPER_1000",
            )
        )
        combined_max_rpm = int(
            vh_dict.get("combined_max_rpm")
            or sum(int(m.get("rate_budget_max_rpm") or 0) for m in lanes.values())
        )
        configured_max_rpm = int(vh_dict.get("configured_max_rpm") or combined_max_rpm)
        ibkr_lane_rpm = int(lanes.get(IBKR_PAPER_ACCOUNT, {}).get("rate_budget_max_rpm") or 0)
        alpaca_lanes_rpm = sum(
            int(lanes[a].get("rate_budget_max_rpm") or 0)
            for a in ALPACA_LANE_PROFILES
            if a in lanes
        )
        if "active_ready_rpm" in vh_dict and vh_dict.get("ibkr_gateway_ready") is ibkr_ready:
            active_ready_rpm = int(vh_dict["active_ready_rpm"])
        elif ibkr_ready:
            active_ready_rpm = configured_max_rpm
        elif vh_dict.get("configured_max_rpm") or vh_dict.get("combined_max_rpm"):
            active_ready_rpm = max(0, configured_max_rpm - ibkr_lane_rpm)
        else:
            active_ready_rpm = alpaca_lanes_rpm
        combined["alpaca_venue_profile"] = alpaca_vp
        combined["combined_max_rpm"] = combined_max_rpm
        combined["configured_max_rpm"] = configured_max_rpm
        combined["active_ready_rpm"] = active_ready_rpm
        live_rpm_doc = tv_half_auto.get("rate_budget_live_rpm")
        live_rpm_map = dict(live_rpm_doc) if isinstance(live_rpm_doc, dict) else {}
        per_acct_rpm = live_rpm_map.get("per_account")
        if isinstance(per_acct_rpm, dict):
            for acct_k, rpm_row in per_acct_rpm.items():
                if acct_k in lanes and isinstance(rpm_row, dict):
                    lanes[acct_k]["live_used_rpm_60s"] = int(rpm_row.get("used_rpm_60s") or 0)
                    lanes[acct_k]["live_rpm_utilization_pct"] = float(
                        rpm_row.get("utilization_pct") or 0.0
                    )
        combined["alpaca_used_rpm_60s"] = int(live_rpm_map.get("alpaca_used_rpm_60s") or 0)
        combined["alpaca_rpm_utilization_pct"] = float(
            live_rpm_map.get("alpaca_utilization_pct") or 0.0
        )
        combined["active_trailed_positions_count"] = len(active_trailed)
        combined["open_positions_count"] = sum(
            int(m.get("open_positions_count") or 0) for m in lanes.values()
        )
        combined["ibkr_gateway_ready"] = ibkr_ready
        combined["ibkr_account_id"] = ibkr.get("account_id") if ibkr_ready else None

        combined_fifo = compute_fifo_roundtrip_attribution(all_fill_details)
        combined["win_count"] = combined_fifo["win_count"]
        combined["loss_count"] = combined_fifo["loss_count"]
        combined["win_rate"] = combined_fifo["win_rate"]
        combined["profit_factor"] = combined_fifo["profit_factor"]
        combined["avg_win_usd"] = combined_fifo["avg_win_usd"]
        combined["avg_loss_usd"] = combined_fifo["avg_loss_usd"]
        combined["expectancy_usd"] = combined_fifo["expectancy_usd"]
        combined["per_symbol_roundtrip_pnl"] = combined_fifo["per_symbol_roundtrip_pnl"]

        live_tier1 = _collect_live_tier1_telemetry(self.manifest_dir)
        live_1share_perf = _collect_live_1share_performance(self.manifest_dir)
        live_worker_path = (
            self.manifest_dir / "live" / "manifests" / "paper_farm_execution_status.json"
        )
        if not live_worker_path.is_file():
            live_worker_path = (
                self.manifest_dir.parent / "live" / "manifests" / "paper_farm_execution_status.json"
            )
        live_worker = _read_json_safe(live_worker_path)
        rpm_activity = extract_rpm_activity_breakdown_60s(worker, live_worker, live_rpm_map)
        multi_interval_summary = summarize_multi_interval_decision_manifest(self.manifest_dir)
        combined["live_1share_performance"] = live_1share_perf
        combined["rpm_activity_breakdown_60s"] = rpm_activity
        combined["multi_interval_mtf_sync_state"] = multi_interval_summary["mtf_sync_state"]

        persymbol_telemetry = _collect_persymbol_telemetry(
            self.manifest_dir, live_tier1, active_trailed
        )

        finos_doc = build_finos_openbb_export(
            lanes,
            combined,
            generated_at_utc=now_iso,
            tca_summary=tca_summary,
            tv_half_auto=tv_half_auto,
            live_tier1_telemetry=live_tier1,
            live_1share_performance=live_1share_perf,
            rpm_activity_breakdown_60s=rpm_activity,
            multi_interval_sota_decisions=multi_interval_summary,
        )
        manifest: dict[str, Any] = {
            "schema_version": "tier0.paper-farm-live-performance.v1",
            "generated_at_utc": now_iso,
            "paper_only": True,
            "live_execution_enabled": False,
            "paper_live_deployed": deployed,
            "paper_live_deployed_blockers": deployed_blockers,
            "execution_status": worker.get("status"),
            "alpaca_venue_profile": alpaca_vp,
            "combined_max_rpm": combined_max_rpm,
            "configured_max_rpm": configured_max_rpm,
            "active_ready_rpm": active_ready_rpm,
            "rate_budget_live_rpm": live_rpm_map,
            "rpm_activity_breakdown_60s": rpm_activity,
            "active_trailed_positions": active_trailed,
            "summary": combined,
            "tca_summary": tca_summary,
            "per_symbol_roundtrip_pnl": combined_fifo["per_symbol_roundtrip_pnl"],
            "live_1share_performance": live_1share_perf,
            "multi_interval_sota_decisions": multi_interval_summary,
            "tv_half_auto": tv_half_auto,
            "live_tier1_telemetry": live_tier1,
            "persymbol_telemetry": persymbol_telemetry,
            "per_lane": lanes,
            "finos_openbb": finos_doc,
        }
        perf_target = output_path or (
            self.manifest_dir / "paper_farm_live_performance_manifest.json"
        )
        finos_target = finos_output_path or (
            self.manifest_dir / "finos_paper_farm_performance.json"
        )
        _atomic_write_json(perf_target, manifest)
        _atomic_write_json(finos_target, finos_doc)
        if output_path is None:
            _, live_perf_doc = write_live_lane_performance_manifest(
                self.manifest_dir,
                paper_perf=manifest,
                now_utc=datetime.now(UTC),
            )
            manifest["live_lane_performance"] = live_perf_doc
            manifest["unified_performance_scoreboard"] = live_perf_doc.get(
                "unified_performance_scoreboard", {}
            )
            _atomic_write_json(perf_target, manifest)
            from tier0_sota.live.workflow_manifest import (
                WORKFLOW_MANIFEST_FILENAME,
                WorkflowManifestV1,
                write_1000rpm_lossless_workflow_manifest,
            )

            inferred_root = (
                self.manifest_dir.parent
                if self.manifest_dir.name == "manifests"
                else self.manifest_dir
            )
            wf_path, wf_doc = write_1000rpm_lossless_workflow_manifest(
                data_root=inferred_root,
                manifest_dir=self.manifest_dir,
                output_path=self.manifest_dir / WORKFLOW_MANIFEST_FILENAME,
            )
            enrich_workflow_compounding_status(
                wf_doc,
                manifest_dir=self.manifest_dir,
                perf_manifest=manifest,
            )
            WorkflowManifestV1.model_validate(wf_doc)
            _atomic_write_json(wf_path, wf_doc)
        else:
            live_perf_doc = build_live_lane_performance_manifest(
                self.manifest_dir, paper_perf=manifest, now_utc=datetime.now(UTC)
            )
            manifest["live_lane_performance"] = live_perf_doc
            manifest["unified_performance_scoreboard"] = live_perf_doc.get(
                "unified_performance_scoreboard", {}
            )
            _atomic_write_json(perf_target, manifest)
        if prom_output_path is not None or otlp_endpoint is not None:
            record_paper_farm_telemetry(
                manifest, prom_output_path=prom_output_path, otlp_endpoint=otlp_endpoint
            )
        return manifest


def enrich_workflow_compounding_status(
    workflow_doc: dict[str, Any],
    *,
    manifest_dir: Path,
    perf_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach Wave 10 RPM breakdown, FIFO PnL & MTF summary under ``compounding_status``."""
    comp = workflow_doc.get("compounding_status")
    comp_map = dict(comp) if isinstance(comp, Mapping) else {}
    perf = perf_manifest or _read_json_safe(
        manifest_dir / "paper_farm_live_performance_manifest.json"
    )
    paper_exec = _read_json_safe(manifest_dir / "paper_farm_execution_status.json")
    live_exec_path = manifest_dir / "live" / "manifests" / "paper_farm_execution_status.json"
    if not live_exec_path.is_file():
        live_exec_path = (
            manifest_dir.parent / "live" / "manifests" / "paper_farm_execution_status.json"
        )
    live_exec = _read_json_safe(live_exec_path)
    rpm_map = perf.get("rate_budget_live_rpm") if isinstance(perf, Mapping) else None
    rpm_activity = (
        dict(perf["rpm_activity_breakdown_60s"])
        if isinstance(perf, Mapping) and isinstance(perf.get("rpm_activity_breakdown_60s"), Mapping)
        else extract_rpm_activity_breakdown_60s(
            paper_exec,
            live_exec,
            rpm_map if isinstance(rpm_map, Mapping) else None,
        )
    )
    mtf_summary = (
        dict(perf["multi_interval_sota_decisions"])
        if isinstance(perf, Mapping)
        and isinstance(perf.get("multi_interval_sota_decisions"), Mapping)
        else summarize_multi_interval_decision_manifest(manifest_dir)
    )
    summary_map = perf.get("summary") if isinstance(perf, Mapping) else None
    fifo_summary: dict[str, Any] = {}
    if isinstance(summary_map, Mapping):
        for k in (
            "roundtrips",
            "realized_pnl_usd",
            "win_count",
            "loss_count",
            "win_rate",
            "profit_factor",
            "avg_win_usd",
            "avg_loss_usd",
            "expectancy_usd",
        ):
            if k in summary_map:
                fifo_summary[k] = summary_map[k]
    comp_map["rpm_activity_breakdown_60s"] = rpm_activity
    comp_map["multi_interval_sota_decisions"] = mtf_summary
    if fifo_summary:
        comp_map["fifo_roundtrip_attribution"] = fifo_summary
    if isinstance(perf, Mapping) and isinstance(
        perf.get("unified_performance_scoreboard"), Mapping
    ):
        comp_map["unified_performance_scoreboard"] = dict(perf["unified_performance_scoreboard"])
    else:
        live_perf_file = _read_json_safe(manifest_dir / LIVE_LANE_PERFORMANCE_MANIFEST_FILENAME)
        if isinstance(live_perf_file.get("unified_performance_scoreboard"), Mapping):
            comp_map["unified_performance_scoreboard"] = dict(
                live_perf_file["unified_performance_scoreboard"]
            )
    workflow_doc["compounding_status"] = comp_map
    return workflow_doc


def build_finos_openbb_export(
    per_lane: dict[str, dict[str, Any]],
    summary: dict[str, Any],
    *,
    generated_at_utc: str | None = None,
    tca_summary: dict[str, Any] | None = None,
    tv_half_auto: dict[str, Any] | None = None,
    live_tier1_telemetry: dict[str, Any] | None = None,
    live_1share_performance: dict[str, Any] | None = None,
    rpm_activity_breakdown_60s: dict[str, Any] | None = None,
    multi_interval_sota_decisions: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build declarative FINOS/OpenBB tabular JSON export (ADR-0021, zero figure specs)."""
    accts = list(per_lane.keys())
    return {
        "schema_version": "tier0.finos-openbb-paper-farm.v1",
        "generated_at_utc": generated_at_utc or datetime.now(UTC).isoformat(),
        "plugin": "@finos-workspace/ag-grid@2.3.0",
        "paper_only": True,
        "live_execution_enabled": False,
        "openbb_rows": [per_lane[a] for a in accts],
        "tv_openbb_rows": list((tv_half_auto or {}).get("tv_openbb_rows") or []),
        "active_positions": list((tv_half_auto or {}).get("active_trailed_positions") or []),
        "venue_order_handles": dict((tv_half_auto or {}).get("venue_order_handles") or {}),
        "summary": summary,
        "tca_summary": tca_summary or {},
        "live_1share_performance": dict(live_1share_performance or {}),
        "rpm_activity_breakdown_60s": dict(rpm_activity_breakdown_60s or {}),
        "multi_interval_sota_decisions": dict(multi_interval_sota_decisions or {}),
        "tv_half_auto": tv_half_auto or {},
        "live_tier1_telemetry": dict(live_tier1_telemetry or {}),
    }


def export_prometheus_metrics(
    manifest: dict[str, Any],
    *,
    registry: CollectorRegistry | None = None,
    output_path: Path | None = None,
) -> tuple[CollectorRegistry, str]:
    """Build official prometheus_client text exposition without starting any HTTP server."""
    reg = registry if registry is not None else CollectorRegistry()
    labels = ("account", "lane_id")

    g_eq = Gauge(
        "tier0_paper_farm_equity_usd", "Per-lane paper equity in USD", labels, registry=reg
    )
    g_dd = Gauge(
        "tier0_paper_farm_drawdown_pct", "Per-lane daily drawdown fraction", labels, registry=reg
    )
    g_breaker = Gauge(
        "tier0_drawdown_breaker_latched",
        "Per-lane -1.50% session-latched daily drawdown breaker status (1=tripped, 0=clear)",
        labels,
        registry=reg,
    )
    g_is_mean = Gauge(
        "tier0_paper_farm_tca_mean_is_bps",
        "Per-lane mean implementation shortfall in bps",
        labels,
        registry=reg,
    )
    g_is_p95 = Gauge(
        "tier0_paper_farm_tca_p95_is_bps",
        "Per-lane p95 implementation shortfall in bps",
        labels,
        registry=reg,
    )
    g_borrow = Gauge(
        "tier0_paper_farm_tca_borrow_fee_usd",
        "Per-lane cumulative short borrow fee in USD",
        labels,
        registry=reg,
    )
    g_ext = Gauge(
        "tier0_paper_farm_extended_hours_protected_ratio",
        "Per-lane ratio of extended-hours orders with supervised collared stops",
        labels,
        registry=reg,
    )
    g_fill_ratio = Gauge(
        "tier0_paper_farm_submitted_vs_filled_ratio",
        "Per-lane ratio of confirmed fills to submitted orders",
        labels,
        registry=reg,
    )
    c_sub = Counter(
        "tier0_paper_farm_orders_submitted_total",
        "Per-lane submitted paper orders",
        labels,
        registry=reg,
    )
    c_fills = Counter(
        "tier0_paper_farm_fills_confirmed_total",
        "Per-lane broker-confirmed paper fills",
        labels,
        registry=reg,
    )

    per_lane = manifest.get("per_lane", {})
    for acct, row in per_lane.items():
        lane_id = str(row.get("lane_id", acct))
        if row.get("equity") is not None:
            g_eq.labels(acct, lane_id).set(float(row["equity"]))
        g_dd.labels(acct, lane_id).set(float(row.get("drawdown_pct") or 0.0))
        g_breaker.labels(acct, lane_id).set(1.0 if row.get("breaker_latched") else 0.0)
        g_is_mean.labels(acct, lane_id).set(float(row.get("mean_is_bps") or 0.0))
        g_is_p95.labels(acct, lane_id).set(float(row.get("p95_is_bps") or 0.0))
        g_borrow.labels(acct, lane_id).set(float(row.get("total_borrow_fee_usd") or 0.0))
        g_ext.labels(acct, lane_id).set(float(row.get("extended_hours_protected_ratio", 1.0)))
        g_fill_ratio.labels(acct, lane_id).set(float(row.get("submitted_vs_filled_ratio") or 0.0))
        sub_n = int(row.get("orders_submitted") or 0)
        fill_n = int(row.get("fills") or 0)
        if sub_n > 0:
            c_sub.labels(acct, lane_id).inc(sub_n)
        if fill_n > 0:
            c_fills.labels(acct, lane_id).inc(fill_n)

    summary = manifest.get("summary", {})
    Gauge(
        "tier0_paper_farm_combined_equity_usd",
        "Combined Paper Farm equity in USD",
        registry=reg,
    ).set(float(summary.get("combined_equity_usd") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_mean_is_bps",
        "Combined Paper Farm mean implementation shortfall in bps",
        registry=reg,
    ).set(float(summary.get("mean_is_bps") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_order_mean_is_bps",
        "Combined Paper Farm order-level qty-weighted mean implementation shortfall in bps",
        registry=reg,
    ).set(float(summary.get("order_mean_is_bps") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_notional_weighted_is_bps",
        "Combined Paper Farm notional-weighted implementation shortfall in bps",
        registry=reg,
    ).set(float(summary.get("notional_weighted_is_bps") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_liquid_ge10_order_mean_is_bps",
        "Combined Paper Farm liquid >=$10 order-level mean implementation shortfall in bps",
        registry=reg,
    ).set(float(summary.get("liquid_ge10_order_mean_is_bps") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_liquid_ge10_notional_weighted_is_bps",
        "Combined Paper Farm liquid >=$10 notional-weighted implementation shortfall in bps",
        registry=reg,
    ).set(float(summary.get("liquid_ge10_notional_weighted_is_bps") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_p95_is_bps",
        "Combined Paper Farm p95 implementation shortfall in bps",
        registry=reg,
    ).set(float(summary.get("p95_is_bps") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_tca_borrow_fee_usd",
        "Combined Paper Farm total borrow fee in USD",
        registry=reg,
    ).set(float(summary.get("total_borrow_fee_usd") or 0.0))
    Gauge(
        "tier0_paper_farm_combined_extended_hours_protected_ratio",
        "Combined Paper Farm extended-hours protected order ratio",
        registry=reg,
    ).set(float(summary.get("extended_hours_protected_ratio", 1.0)))
    Gauge(
        "tier0_paper_farm_combined_submitted_vs_filled_ratio",
        "Combined Paper Farm confirmed fills vs submitted orders ratio",
        registry=reg,
    ).set(float(summary.get("submitted_vs_filled_ratio") or 0.0))

    tv_doc = manifest.get("tv_half_auto", {})
    Gauge(
        "tier0_tv_half_auto_tickets_count",
        "TradingView Half-Auto extreme-mover tickets generated (qty=1, semi_auto_confirmed=false)",
        registry=reg,
    ).set(float(tv_doc.get("tickets_count") or 0))
    Gauge(
        "tier0_tv_half_auto_ready_tickets_count",
        "TradingView Half-Auto READY_HALF_AUTO actionable tickets count",
        registry=reg,
    ).set(float(tv_doc.get("ready_tickets_count") or 0))
    Gauge(
        "tier0_tv_half_auto_standby_presets_count",
        "TradingView Half-Auto MONITOR_ONLY standby ranked presets count",
        registry=reg,
    ).set(float(tv_doc.get("standby_presets_count") or 0))
    Gauge(
        "tier0_tv_half_auto_staged_presets_count",
        "TradingView Half-Auto staged semi-auto presets total",
        registry=reg,
    ).set(float(tv_doc.get("staged_presets_total") or 0))
    Gauge(
        "tier0_tv_half_auto_schema_validated_count",
        "TradingView Half-Auto schema-validated alert tickets count",
        registry=reg,
    ).set(float(tv_doc.get("schema_validated_count") or 0))
    Gauge(
        "tier0_tv_half_auto_duckdb_audit_rows",
        "TradingView Half-Auto DuckDB persisted audit preset count",
        registry=reg,
    ).set(float(tv_doc.get("duckdb_audit_rows") or 0))
    Gauge(
        "tier0_tv_half_auto_unusual_vol_count",
        "TradingView Half-Auto unusual volume buildup symbols count",
        registry=reg,
    ).set(float(tv_doc.get("unusual_vol_count") or 0))
    Gauge(
        "tier0_tv_half_auto_darkpool_hits_count",
        "TradingView Half-Auto FINRA TRF darkpool hits (>=35% TRF ratio)",
        registry=reg,
    ).set(float(tv_doc.get("darkpool_hits_count") or 0))
    Gauge(
        "tier0_tv_half_auto_darkpool_trf_covered_count",
        "Symbols with non-null FINRA TRF darkpool telemetry coverage",
        registry=reg,
    ).set(float(tv_doc.get("darkpool_trf_covered_count") or 0))
    Gauge(
        "tier0_scanner_ranked_count",
        "Whole-market live extreme-mover scanner ranked entries count",
        registry=reg,
    ).set(float(tv_doc.get("scanner_ranked_count") or 0))
    Gauge(
        "tier0_scanner_extreme_eligible_count",
        "Whole-market scanner entries passing strict extreme_mover_eligible gate",
        registry=reg,
    ).set(float(tv_doc.get("scanner_extreme_eligible_count") or 0))
    Gauge(
        "tier0_scanner_macro_regime",
        "Causal SPY/QQQ/SOXX/RSP market regime (-1 crash, 0 neutral, +1 bull)",
        registry=reg,
    ).set(float(tv_doc.get("macro_regime") or 0))
    Gauge(
        "tier0_tv_engine_coordination_evaluated_count",
        "Staged TradingView presets evaluated against Paper Farm & Nautilus SANDBOX parity",
        registry=reg,
    ).set(float(tv_doc.get("coordination_evaluated_count") or 0))
    Gauge(
        "tier0_tv_engine_coordination_ready_count",
        "Staged TradingView presets ready for manual operator confirmation (semi_auto=false)",
        registry=reg,
    ).set(float(tv_doc.get("coordination_ready_count") or 0))
    Gauge(
        "tier0_paper_farm_active_trailed_positions",
        "Active trailed positions managed across Paper Farm guards",
        registry=reg,
    ).set(float(tv_doc.get("active_trailed_positions_count") or 0))
    Gauge(
        "tier0_paper_farm_adopted_external_positions_count",
        "External manual/TV half-auto positions auto-adopted into hosted lossless trailing",
        registry=reg,
    ).set(float(tv_doc.get("adopted_external_positions_count") or 0))
    Gauge(
        "tier0_paper_farm_synthetic_offhours_trailed_count",
        "Active positions supervised via synthetic collared extended/overnight lossless trailing",
        registry=reg,
    ).set(float(tv_doc.get("synthetic_offhours_trailed_count") or 0))
    Gauge(
        "tier0_paper_farm_peak_reverse_armed_count",
        "Active trailed positions armed for peak-hit climax flatten-first auto-reverse",
        registry=reg,
    ).set(float(tv_doc.get("peak_reverse_armed_count") or 0))
    Gauge(
        "tier0_paper_farm_rapid_reentry_ready_count",
        "Active trailed guards ready for 1000rpm rapid re-entry (exit reserve protected)",
        registry=reg,
    ).set(float(tv_doc.get("rapid_reentry_ready_count") or 0))

    v_handles = tv_doc.get("venue_order_handles")
    venues_map: dict[str, dict[str, Any]] = (
        {str(k): v for k, v in v_handles["venues"].items() if isinstance(v, dict)}
        if isinstance(v_handles, dict) and isinstance(v_handles.get("venues"), dict)
        else {}
    )
    if not venues_map:
        active_sess = str(tv_doc.get("active_session") or "RTH")
        for vp in ("IBKR_PAPER_4002", "ALPACA_PAPER_200", "ALPACA_PAPER_1000"):
            venues_map[vp] = eng.build_venue_order_handle_spec(vp, session=active_sess)
    g_vh_max = Gauge(
        "tier0_venue_order_handle_max_rpm",
        "Configured venue order-handle maximum requests per minute",
        ("venue_profile",),
        registry=reg,
    )
    g_vh_res = Gauge(
        "tier0_venue_order_handle_exit_reserve_rpm",
        "Configured venue order-handle >=10% protective exit reserve RPM",
        ("venue_profile",),
        registry=reg,
    )
    for vp, spec in venues_map.items():
        g_vh_max.labels(vp).set(float(spec.get("max_rpm") or 0))
        g_vh_res.labels(vp).set(float(spec.get("exit_reserve_rpm") or 0))

    live_rpm_src = manifest.get("rate_budget_live_rpm") or tv_doc.get("rate_budget_live_rpm") or {}
    raw_per_acct = live_rpm_src.get("per_account") if isinstance(live_rpm_src, dict) else None
    live_rpm_per_acct: dict[str, Any] = raw_per_acct if isinstance(raw_per_acct, dict) else {}
    g_live_used_rpm = Gauge(
        "tier0_paper_farm_live_used_rpm_60s",
        "Real-time sliding-60s broker order/modify requests per minute by paper account",
        ("account",),
        registry=reg,
    )
    g_live_util_pct = Gauge(
        "tier0_paper_farm_live_rpm_utilization_pct",
        "Real-time sliding-60s RPM utilization percentage against configured max_rpm by account",
        ("account",),
        registry=reg,
    )
    rpm_accounts = list(
        dict.fromkeys([*live_rpm_per_acct.keys(), *manifest.get("per_lane", {}).keys()])
    )
    for acct_k in rpm_accounts:
        acct_lbl = str(acct_k).strip().upper()
        if not acct_lbl:
            continue
        rpm_entry = live_rpm_per_acct.get(acct_k)
        lane_entry = manifest.get("per_lane", {}).get(acct_k)
        if isinstance(rpm_entry, dict):
            used_v = float(rpm_entry.get("used_rpm_60s") or 0.0)
            util_v = float(rpm_entry.get("utilization_pct") or 0.0)
        elif isinstance(lane_entry, dict):
            used_v = float(lane_entry.get("live_used_rpm_60s") or 0.0)
            util_v = float(lane_entry.get("live_rpm_utilization_pct") or 0.0)
        else:
            used_v, util_v = 0.0, 0.0
        g_live_used_rpm.labels(acct_lbl).set(used_v)
        g_live_util_pct.labels(acct_lbl).set(util_v)

    g_mom_score = Gauge(
        "tier0_momentum_top_score",
        "Top ranked extreme-mover momentum score by symbol, category, and session",
        ("symbol", "calibrated_category", "session"),
        registry=reg,
    )
    g_mom_rvol = Gauge(
        "tier0_momentum_rvol",
        "Same-session normalized relative volume (RVOL) for ranked momentum symbols",
        ("symbol", "session"),
        registry=reg,
    )
    g_mom_trf = Gauge(
        "tier0_momentum_darkpool_trf_ratio",
        "FINRA TRF darkpool volume ratio for ranked momentum symbols",
        ("symbol",),
        registry=reg,
    )
    for mover in tv_doc.get("momentum_movers") or ():
        if not isinstance(mover, dict) or not mover.get("symbol"):
            continue
        sym_l = str(mover["symbol"]).strip().upper()
        cat_l = str(mover.get("calibrated_category") or "UNKNOWN").strip().upper()
        sess_l = str(mover.get("session") or "CLOSED").strip().upper()
        g_mom_score.labels(sym_l, cat_l, sess_l).set(float(mover.get("score") or 0.0))
        g_mom_rvol.labels(sym_l, sess_l).set(float(mover.get("rvol") or 0.0))
        if isinstance(mover.get("darkpool_trf_ratio"), (int, float)):
            g_mom_trf.labels(sym_l).set(float(mover["darkpool_trf_ratio"]))
    Gauge(
        "tier0_momentum_ignition_count",
        "Count of live PREMARKET_CATALYST_LEADER / SUDDEN_VOLUME_IGNITION / DARKPOOL movers",
        registry=reg,
    ).set(float(tv_doc.get("momentum_ignition_count") or 0))
    Gauge(
        "tier0_momentum_climax_reversal_count",
        "Count of live PARABOLIC_CLIMAX_SHORT_REVERSAL / peak_confirmed movers",
        registry=reg,
    ).set(float(tv_doc.get("momentum_climax_reversal_count") or 0))

    g_pos_tier = Gauge(
        "tier0_position_profit_lock_tier",
        "Active 24/5 lossless trailing profit-lock tier (0=initial, 1=BE+fee, 2=+1R, 3=+2R, 4=+3R)",
        ("symbol", "account", "session", "order_mode"),
        registry=reg,
    )
    g_pos_fast = Gauge(
        "tier0_position_fast_sell_armed",
        "Whether non-noise fast reversal exit is armed on an active position (1=armed, 0=unarmed)",
        ("symbol", "account"),
        registry=reg,
    )
    for pos in tv_doc.get("active_trailed_positions") or ():
        if not isinstance(pos, dict) or not pos.get("symbol"):
            continue
        p_sym = str(pos["symbol"]).strip().upper()
        p_acct = str(pos.get("account") or "UNKNOWN").strip().upper()
        p_sess = (
            str(pos.get("active_session") or pos.get("entered_session") or "CLOSED").strip().upper()
        )
        p_mode = str(pos.get("order_mode") or "STOP_LIMIT").strip().upper()
        g_pos_tier.labels(p_sym, p_acct, p_sess, p_mode).set(float(pos.get("lock_tier") or 0))
        g_pos_fast.labels(p_sym, p_acct).set(1.0 if pos.get("fast_sell_armed") is True else 0.0)

    Gauge(
        "tier0_staged_alert_active_count",
        "Active current-session venue-stamped unexecuted staged TV presets",
        registry=reg,
    ).set(float(tv_doc.get("staged_alert_active_count") or 0))
    Gauge(
        "tier0_staged_alert_stale_count",
        "Stale cross-session, legacy, or already-executed staged TV presets requiring cleanup",
        registry=reg,
    ).set(float(tv_doc.get("staged_alert_stale_count") or 0))

    live_gauges = _live_coverage_gauges(manifest)
    for key, description in (
        ("telemetry_present", "Whether a readable Tier-1 broker observer manifest is present"),
        ("unprotected_shares_count", "Live shares lacking active protective stop coverage"),
        ("extended_hours_protected_ratio", "Live share coverage ratio from extended-hours stops"),
        ("open_positions_count", "Live account open positions count"),
        ("all_shares_protected", "Live account coverage (1=all shares protected, 0=gap)"),
    ):
        Gauge(f"tier0_live_{key}", description, registry=reg).set(live_gauges[key])

    _emit_persymbol_prometheus_gauges(manifest, reg)

    prom_text = generate_latest(reg).decode("utf-8")
    if output_path is not None:
        _atomic_write_text(output_path, prom_text)
    return reg, prom_text


_LIVE_POSITION_GAUGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("qty", "tier0_live_position_qty", "Live Tier-1 open shares quantity by symbol and side"),
    (
        "protected_shares",
        "tier0_live_position_protected_shares",
        "Live Tier-1 protected shares by symbol and side",
    ),
    (
        "unprotected_shares",
        "tier0_live_position_unprotected_shares",
        "Live Tier-1 unprotected shares by symbol and side",
    ),
    (
        "ext_hours_protected_shares",
        "tier0_live_position_ext_hours_protected_shares",
        "Live Tier-1 extended-hours protected shares by symbol and side",
    ),
    (
        "rule612_compliant",
        "tier0_live_position_rule612_compliant",
        "Live Tier-1 Rule-612 stop compliance (1=compliant, 0=non-compliant)",
    ),
    (
        "unrealized_pl_usd",
        "tier0_live_position_unrealized_pl_usd",
        "Live Tier-1 position unrealized P&L in USD",
    ),
)

_PERSYMBOL_PAPER_GAUGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("fills_count", "tier0_persymbol_paper_fills_count", "Post-wall Paper Farm fills count"),
    (
        "mean_is_bps",
        "tier0_persymbol_paper_mean_is_bps",
        "Post-wall Paper Farm mean implementation shortfall (bps)",
    ),
    (
        "p95_is_bps",
        "tier0_persymbol_paper_p95_is_bps",
        "Post-wall Paper Farm p95 implementation shortfall (bps)",
    ),
    (
        "markout_60s_bps",
        "tier0_persymbol_paper_markout_60s_bps",
        "Post-wall Paper Farm 60s markout (bps)",
    ),
)

_PERSYMBOL_TCA_PARITY_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "slippage_drift_bps",
        "tier0_persymbol_tca_slippage_drift_bps",
        "Sim shadow-replay vs Paper TCA slippage drift (bps)",
    ),
    (
        "fill_rate_drift",
        "tier0_persymbol_tca_fill_rate_drift",
        "Sim shadow-replay vs Paper TCA fill-rate drift",
    ),
    (
        "within_2x_envelope",
        "tier0_persymbol_tca_within_2x_envelope",
        "Whether symbol/leg/session parity stays within 2x sim envelope (1=yes, 0=no)",
    ),
)

_PERSYMBOL_SIM_GAUGE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("net_pnl_usd", "tier0_persymbol_sim_net_pnl_usd", "Pre-wall Sim E2E net P&L (USD)"),
    ("win_rate", "tier0_persymbol_sim_win_rate", "Pre-wall Sim E2E win rate"),
    ("profit_factor", "tier0_persymbol_sim_profit_factor", "Pre-wall Sim E2E profit factor"),
    ("trades_count", "tier0_persymbol_sim_trades_count", "Pre-wall Sim E2E trades count"),
    (
        "trailing_ratchets",
        "tier0_persymbol_sim_trailing_ratchets",
        "Pre-wall Sim E2E trailing ratchets count",
    ),
    ("max_lock_tier", "tier0_persymbol_sim_max_lock_tier", "Pre-wall Sim E2E max lock tier"),
)


def _emit_persymbol_prometheus_gauges(
    manifest: dict[str, Any],
    reg: CollectorRegistry,
) -> None:
    live_src = manifest.get("live_tier1_telemetry")
    live_positions = live_src.get("open_positions") if isinstance(live_src, dict) else []
    ps_src = manifest.get("persymbol_telemetry")
    ps = ps_src if isinstance(ps_src, dict) else {}

    live_gauges = {
        key: Gauge(prom_name, desc, ("symbol", "side"), registry=reg)
        for key, prom_name, desc in _LIVE_POSITION_GAUGE_SPECS
    }
    for pos in live_positions or ():
        if not isinstance(pos, dict) or not pos.get("symbol"):
            continue
        sym = str(pos["symbol"]).strip().upper()
        side = str(pos.get("side") or "LONG").strip().upper()
        for key, g in live_gauges.items():
            value = pos.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                g.labels(sym, side).set(value)

    paper_gauges = {
        key: Gauge(prom_name, desc, ("symbol",), registry=reg)
        for key, prom_name, desc in _PERSYMBOL_PAPER_GAUGE_SPECS
    }
    for row in ps.get("paper_tca") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        for key, g in paper_gauges.items():
            g.labels(sym).set(float(row.get(key) or 0.0))

    parity_gauges = {
        key: Gauge(prom_name, desc, ("symbol", "leg", "session_bucket"), registry=reg)
        for key, prom_name, desc in _PERSYMBOL_TCA_PARITY_SPECS
    }
    for row in ps.get("tca_parity_strata") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        leg = str(row.get("leg") or "COMBINED").strip().upper()
        sess = str(row.get("session_bucket") or "RTH").strip().upper()
        for key, g in parity_gauges.items():
            g.labels(sym, leg, sess).set(float(row.get(key) or 0.0))

    sim_gauges = {
        key: Gauge(prom_name, desc, ("symbol", "strategy_id", "leg", "regime"), registry=reg)
        for key, prom_name, desc in _PERSYMBOL_SIM_GAUGE_SPECS
    }
    for row in ps.get("sim_metrics") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        strat = str(row.get("strategy_id") or "UNKNOWN").strip()
        leg = str(row.get("leg") or "COMBINED").strip().upper()
        regime = str(row.get("regime") or "ALL_PREWALL").strip()
        for key, g in sim_gauges.items():
            g.labels(sym, strat, leg, regime).set(float(row.get(key) or 0.0))

    g_cal = Gauge(
        "tier0_persymbol_calibrated_min_trailing_pct",
        "Pre-wall calibrated 24/5 minimum trailing stop percentage by symbol and session",
        ("symbol", "session"),
        registry=reg,
    )
    for row in ps.get("calibrated_trailing") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        sym = str(row["symbol"]).strip().upper()
        sess = str(row.get("session") or "RTH").strip().upper()
        g_cal.labels(sym, sess).set(float(row.get("min_trailing_pct") or 0.0))


def _read_cgroup_cpu_weight(path: Path) -> float:
    try:
        raw = path.read_text(encoding="utf-8").strip()
        val = float(raw)
        return val if math.isfinite(val) and val >= 0.0 else 0.0
    except (OSError, ValueError):
        return 0.0


def collect_workstation_resource_telemetry(*, probe_gpu: bool = True) -> dict[str, float]:
    """Collect host swap, /tmp usage, cgroup v2 weights, peer worktree count, and optional GPU."""
    stats: dict[str, float] = {
        "gpu_probe_ok": 0.0,
        "swap_total_bytes": 0.0,
        "swap_used_bytes": 0.0,
        "tmp_used_pct": 0.0,
        "cgroup_user_cpu_weight": _read_cgroup_cpu_weight(
            Path("/sys/fs/cgroup/user.slice/cpu.weight")
        ),
        "cgroup_system_cpu_weight": _read_cgroup_cpu_weight(
            Path("/sys/fs/cgroup/system.slice/cpu.weight")
        ),
        "peer_worktrees_count": 0.0,
    }

    try:
        swap_lines = Path("/proc/swaps").read_text(encoding="utf-8").splitlines()[1:]
        total_kib = 0.0
        used_kib = 0.0
        for line in swap_lines:
            parts = line.split()
            if len(parts) >= 4:
                total_kib += float(parts[2])
                used_kib += float(parts[3])
        stats["swap_total_bytes"] = total_kib * 1024.0
        stats["swap_used_bytes"] = used_kib * 1024.0
    except (OSError, ValueError):
        pass

    try:
        usage = shutil.disk_usage("/tmp")  # noqa: S108
        if usage.total > 0:
            stats["tmp_used_pct"] = round((usage.used / usage.total) * 100.0, 2)
    except OSError:
        pass

    wt_dirs: set[Path] = set()
    for base, pattern in (
        (Path("/mnt/z/workspaces/noesis"), "*"),
        (Path("/mnt/z/workspaces"), "noesis-*"),
        (Path("/mnt/z"), "noesis-wt-*"),
    ):
        try:
            if base.is_dir():
                for candidate in base.glob(pattern):
                    if candidate.is_dir():
                        wt_dirs.add(candidate.resolve())
        except OSError:
            pass
    stats["peer_worktrees_count"] = float(len(wt_dirs))

    if probe_gpu:
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            try:
                proc = subprocess.run(  # noqa: S603
                    [
                        nvidia_smi,
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0:
                    first = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
                    cols = [c.strip() for c in first.split(",")]
                    if len(cols) == 3:
                        util, mem_used, mem_total = (float(cols[0]), float(cols[1]), float(cols[2]))
                        if all(math.isfinite(v) for v in (util, mem_used, mem_total)):
                            stats["gpu_probe_ok"] = 1.0
                            stats["gpu_utilization_pct"] = util
                            stats["gpu_memory_used_mib"] = mem_used
                            stats["gpu_memory_total_mib"] = mem_total
            except (OSError, subprocess.SubprocessError, ValueError):
                stats["gpu_probe_ok"] = 0.0

    return stats


def record_otel_metrics(
    manifest: dict[str, Any],
    *,
    otlp_endpoint: str | None = None,
    meter_provider: MeterProvider | None = None,
    host_telemetry: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Record Paper Farm & TCA metrics using official opentelemetry-sdk (offline-safe)."""
    in_memory_reader = InMemoryMetricReader()
    readers: list[MetricReader] = [in_memory_reader]
    otlp_exported = False
    if otlp_endpoint:
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

        readers.append(PeriodicExportingMetricReader(OTLPMetricExporter(endpoint=otlp_endpoint)))
        otlp_exported = True

    owned_provider = meter_provider is None
    provider = (
        meter_provider
        if meter_provider is not None
        else MeterProvider(
            resource=Resource.create(
                {
                    "service.name": "tier0-paper-farm",
                    "service.instance.id": "noesis-paper-farm",
                    "tier0.paper_only": True,
                }
            ),
            metric_readers=readers,
        )
    )
    try:
        meter = provider.get_meter("tier0_sota.live.performance", version="1.0.0")
        g_eq = meter.create_gauge("tier0.paper_farm.equity_usd", unit="USD")
        g_dd = meter.create_gauge("tier0.paper_farm.drawdown_pct", unit="")
        g_breaker = meter.create_gauge("tier0.drawdown_breaker.latched", unit="")
        g_is_mean = meter.create_gauge("tier0.paper_farm.tca.mean_is_bps", unit="bps")
        g_is_p95 = meter.create_gauge("tier0.paper_farm.tca.p95_is_bps", unit="bps")
        g_borrow = meter.create_gauge("tier0.paper_farm.tca.borrow_fee_usd", unit="USD")
        g_ext = meter.create_gauge("tier0.paper_farm.extended_hours.protected_ratio", unit="1")
        g_fill_ratio = meter.create_gauge("tier0.paper_farm.submitted_vs_filled_ratio", unit="1")
        c_sub = meter.create_counter("tier0.paper_farm.orders_submitted", unit="1")
        c_fills = meter.create_counter("tier0.paper_farm.fills_confirmed", unit="1")

        for acct, row in manifest.get("per_lane", {}).items():
            attrs = {"account": str(acct), "lane_id": str(row.get("lane_id", acct))}
            if row.get("equity") is not None:
                g_eq.set(float(row["equity"]), attrs)
            g_dd.set(float(row.get("drawdown_pct") or 0.0), attrs)
            g_breaker.set(1.0 if row.get("breaker_latched") else 0.0, attrs)
            g_is_mean.set(float(row.get("mean_is_bps") or 0.0), attrs)
            g_is_p95.set(float(row.get("p95_is_bps") or 0.0), attrs)
            g_borrow.set(float(row.get("total_borrow_fee_usd") or 0.0), attrs)
            g_ext.set(float(row.get("extended_hours_protected_ratio", 1.0)), attrs)
            g_fill_ratio.set(float(row.get("submitted_vs_filled_ratio") or 0.0), attrs)
            sub_n = int(row.get("orders_submitted") or 0)
            fill_n = int(row.get("fills") or 0)
            c_sub.add(sub_n, attrs)
            c_fills.add(fill_n, attrs)

        summary = manifest.get("summary", {})
        sum_attrs = {"scope": "combined"}
        g_eq.set(float(summary.get("combined_equity_usd") or 0.0), sum_attrs)
        g_dd.set(float(summary.get("max_drawdown_pct") or 0.0), sum_attrs)
        g_breaker.set(1.0 if summary.get("any_breaker_latched") else 0.0, sum_attrs)
        g_is_mean.set(float(summary.get("mean_is_bps") or 0.0), sum_attrs)
        g_is_p95.set(float(summary.get("p95_is_bps") or 0.0), sum_attrs)
        g_borrow.set(float(summary.get("total_borrow_fee_usd") or 0.0), sum_attrs)
        g_ext.set(float(summary.get("extended_hours_protected_ratio", 1.0)), sum_attrs)
        g_fill_ratio.set(float(summary.get("submitted_vs_filled_ratio") or 0.0), sum_attrs)

        # Unitless combined parity gauges (exact Prometheus names without OTel _USD/_ratio suffix).
        meter.create_gauge("tier0.paper_farm.combined_equity_usd", unit="").set(
            float(summary.get("combined_equity_usd") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_tca_mean_is_bps", unit="").set(
            float(summary.get("mean_is_bps") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_tca_order_mean_is_bps", unit="").set(
            float(summary.get("order_mean_is_bps") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_tca_notional_weighted_is_bps", unit="").set(
            float(summary.get("notional_weighted_is_bps") or 0.0), sum_attrs
        )
        meter.create_gauge(
            "tier0.paper_farm.combined_tca_liquid_ge10_order_mean_is_bps", unit=""
        ).set(float(summary.get("liquid_ge10_order_mean_is_bps") or 0.0), sum_attrs)
        meter.create_gauge(
            "tier0.paper_farm.combined_tca_liquid_ge10_notional_weighted_is_bps", unit=""
        ).set(float(summary.get("liquid_ge10_notional_weighted_is_bps") or 0.0), sum_attrs)
        meter.create_gauge("tier0.paper_farm.combined_tca_p95_is_bps", unit="").set(
            float(summary.get("p95_is_bps") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_tca_borrow_fee_usd", unit="").set(
            float(summary.get("total_borrow_fee_usd") or 0.0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_extended_hours_protected_ratio", unit="").set(
            float(summary.get("extended_hours_protected_ratio", 1.0)), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.combined_submitted_vs_filled_ratio", unit="").set(
            float(summary.get("submitted_vs_filled_ratio") or 0.0), sum_attrs
        )

        tv_doc = manifest.get("tv_half_auto", {})
        tv_attrs = {"lane": "half-auto-tv", "semi_auto_confirmed": "false"}
        meter.create_gauge("tier0.tv_half_auto.tickets_count", unit="").set(
            float(tv_doc.get("tickets_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.ready_tickets_count", unit="").set(
            float(tv_doc.get("ready_tickets_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.standby_presets_count", unit="").set(
            float(tv_doc.get("standby_presets_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.staged_presets_count", unit="").set(
            float(tv_doc.get("staged_presets_total") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.schema_validated_count", unit="").set(
            float(tv_doc.get("schema_validated_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.duckdb_audit_rows", unit="").set(
            float(tv_doc.get("duckdb_audit_rows") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.unusual_vol_count", unit="").set(
            float(tv_doc.get("unusual_vol_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.darkpool_hits_count", unit="").set(
            float(tv_doc.get("darkpool_hits_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_half_auto.darkpool_trf_covered_count", unit="").set(
            float(tv_doc.get("darkpool_trf_covered_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.scanner.ranked_count", unit="").set(
            float(tv_doc.get("scanner_ranked_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.scanner.extreme_eligible_count", unit="").set(
            float(tv_doc.get("scanner_extreme_eligible_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.scanner.macro_regime", unit="").set(
            float(tv_doc.get("macro_regime") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_engine_coordination.evaluated_count", unit="").set(
            float(tv_doc.get("coordination_evaluated_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.tv_engine_coordination.ready_count", unit="").set(
            float(tv_doc.get("coordination_ready_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.paper_farm.active_trailed_positions", unit="").set(
            float(tv_doc.get("active_trailed_positions_count") or 0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.adopted_external_positions_count", unit="").set(
            float(tv_doc.get("adopted_external_positions_count") or 0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.synthetic_offhours_trailed_count", unit="").set(
            float(tv_doc.get("synthetic_offhours_trailed_count") or 0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.peak_reverse_armed_count", unit="").set(
            float(tv_doc.get("peak_reverse_armed_count") or 0), sum_attrs
        )
        meter.create_gauge("tier0.paper_farm.rapid_reentry_ready_count", unit="").set(
            float(tv_doc.get("rapid_reentry_ready_count") or 0), sum_attrs
        )
        v_handles = tv_doc.get("venue_order_handles")
        venues_map: dict[str, dict[str, Any]] = (
            {str(k): v for k, v in v_handles["venues"].items() if isinstance(v, dict)}
            if isinstance(v_handles, dict) and isinstance(v_handles.get("venues"), dict)
            else {}
        )
        if not venues_map:
            active_sess = str(tv_doc.get("active_session") or "RTH")
            for vp in ("IBKR_PAPER_4002", "ALPACA_PAPER_200", "ALPACA_PAPER_1000"):
                venues_map[vp] = eng.build_venue_order_handle_spec(vp, session=active_sess)
        g_vh_max_ot = meter.create_gauge("tier0.venue_order_handle.max_rpm", unit="")
        g_vh_res_ot = meter.create_gauge("tier0.venue_order_handle.exit_reserve_rpm", unit="")
        for vp, spec in venues_map.items():
            vp_attrs = {
                "venue_profile": vp,
                "broker": str(spec.get("broker") or ""),
                "environment": str(spec.get("environment") or ""),
            }
            g_vh_max_ot.set(float(spec.get("max_rpm") or 0), vp_attrs)
            g_vh_res_ot.set(float(spec.get("exit_reserve_rpm") or 0), vp_attrs)

        live_rpm_src = (
            manifest.get("rate_budget_live_rpm") or tv_doc.get("rate_budget_live_rpm") or {}
        )
        raw_per_acct_ot = (
            live_rpm_src.get("per_account") if isinstance(live_rpm_src, dict) else None
        )
        live_rpm_per_acct: dict[str, Any] = (
            raw_per_acct_ot if isinstance(raw_per_acct_ot, dict) else {}
        )
        g_live_used_rpm_ot = meter.create_gauge("tier0.paper_farm.live_used_rpm_60s", unit="")
        g_live_util_pct_ot = meter.create_gauge(
            "tier0.paper_farm.live_rpm_utilization_pct", unit=""
        )
        rpm_accounts = list(
            dict.fromkeys([*live_rpm_per_acct.keys(), *manifest.get("per_lane", {}).keys()])
        )
        for acct_k in rpm_accounts:
            acct_lbl = str(acct_k).strip().upper()
            if not acct_lbl:
                continue
            rpm_entry = live_rpm_per_acct.get(acct_k)
            lane_entry = manifest.get("per_lane", {}).get(acct_k)
            if isinstance(rpm_entry, dict):
                used_v = float(rpm_entry.get("used_rpm_60s") or 0.0)
                util_v = float(rpm_entry.get("utilization_pct") or 0.0)
            elif isinstance(lane_entry, dict):
                used_v = float(lane_entry.get("live_used_rpm_60s") or 0.0)
                util_v = float(lane_entry.get("live_rpm_utilization_pct") or 0.0)
            else:
                used_v, util_v = 0.0, 0.0
            g_live_used_rpm_ot.set(used_v, {"account": acct_lbl})
            g_live_util_pct_ot.set(util_v, {"account": acct_lbl})

        g_mom_score_ot = meter.create_gauge("tier0.momentum.top_score", unit="")
        g_mom_rvol_ot = meter.create_gauge("tier0.momentum.rvol", unit="")
        g_mom_trf_ot = meter.create_gauge("tier0.momentum.darkpool_trf_ratio", unit="")
        for mover in tv_doc.get("momentum_movers") or ():
            if not isinstance(mover, dict) or not mover.get("symbol"):
                continue
            sym_l = str(mover["symbol"]).strip().upper()
            cat_l = str(mover.get("calibrated_category") or "UNKNOWN").strip().upper()
            sess_l = str(mover.get("session") or "CLOSED").strip().upper()
            g_mom_score_ot.set(
                float(mover.get("score") or 0.0),
                {"symbol": sym_l, "calibrated_category": cat_l, "session": sess_l},
            )
            g_mom_rvol_ot.set(
                float(mover.get("rvol") or 0.0),
                {"symbol": sym_l, "session": sess_l},
            )
            if isinstance(mover.get("darkpool_trf_ratio"), (int, float)):
                g_mom_trf_ot.set(float(mover["darkpool_trf_ratio"]), {"symbol": sym_l})
        meter.create_gauge("tier0.momentum.ignition_count", unit="").set(
            float(tv_doc.get("momentum_ignition_count") or 0), sum_attrs
        )
        meter.create_gauge("tier0.momentum.climax_reversal_count", unit="").set(
            float(tv_doc.get("momentum_climax_reversal_count") or 0), sum_attrs
        )

        g_pos_tier_ot = meter.create_gauge("tier0.position.profit_lock_tier", unit="")
        g_pos_fast_ot = meter.create_gauge("tier0.position.fast_sell_armed", unit="")
        for pos in tv_doc.get("active_trailed_positions") or ():
            if not isinstance(pos, dict) or not pos.get("symbol"):
                continue
            p_sym = str(pos["symbol"]).strip().upper()
            p_acct = str(pos.get("account") or "UNKNOWN").strip().upper()
            p_sess = (
                str(pos.get("active_session") or pos.get("entered_session") or "CLOSED")
                .strip()
                .upper()
            )
            p_mode = str(pos.get("order_mode") or "STOP_LIMIT").strip().upper()
            g_pos_tier_ot.set(
                float(pos.get("lock_tier") or 0),
                {"symbol": p_sym, "account": p_acct, "session": p_sess, "order_mode": p_mode},
            )
            g_pos_fast_ot.set(
                1.0 if pos.get("fast_sell_armed") is True else 0.0,
                {"symbol": p_sym, "account": p_acct},
            )

        meter.create_gauge("tier0.staged_alert.active_count", unit="").set(
            float(tv_doc.get("staged_alert_active_count") or 0), tv_attrs
        )
        meter.create_gauge("tier0.staged_alert.stale_count", unit="").set(
            float(tv_doc.get("staged_alert_stale_count") or 0), tv_attrs
        )

        t1_attrs = {"lane": "live", "tier": "tier1_read_only"}
        for key, value in _live_coverage_gauges(manifest).items():
            meter.create_gauge(f"tier0.live.{key}", unit="").set(value, t1_attrs)

        _emit_persymbol_otel_gauges(manifest, meter)
        _emit_catalyst_otel_gauges(manifest, meter)

        host_stats = (
            dict(host_telemetry)
            if host_telemetry is not None
            else collect_workstation_resource_telemetry(probe_gpu=bool(otlp_endpoint))
        )
        ws_attrs = {"scope": "workstation"}
        for metric_name, key, required in (
            ("tier0.host.gpu.probe_ok", "gpu_probe_ok", True),
            ("tier0.host.gpu.utilization_pct", "gpu_utilization_pct", False),
            ("tier0.host.gpu.memory_used_mib", "gpu_memory_used_mib", False),
            ("tier0.host.gpu.memory_total_mib", "gpu_memory_total_mib", False),
            ("tier0.host.swap.total_bytes", "swap_total_bytes", True),
            ("tier0.host.swap.used_bytes", "swap_used_bytes", True),
            ("tier0.host.tmp.used_pct", "tmp_used_pct", True),
            ("tier0.host.cgroup.user_cpu_weight", "cgroup_user_cpu_weight", True),
            ("tier0.host.cgroup.system_cpu_weight", "cgroup_system_cpu_weight", True),
            ("tier0.host.peer_worktrees_count", "peer_worktrees_count", True),
        ):
            raw_val = host_stats.get(key)
            if raw_val is None:
                if not required:
                    continue
                raw_val = 0.0
            meter.create_gauge(metric_name, unit="").set(float(raw_val), ws_attrs)

        recorded_names: list[str] = []
        point_count = 0
        if owned_provider:
            metrics_data = in_memory_reader.get_metrics_data()
            if metrics_data is not None:
                for rm in metrics_data.resource_metrics:
                    for sm in rm.scope_metrics:
                        for metric in sm.metrics:
                            recorded_names.append(metric.name)
                            point_count += len(metric.data.data_points)
    finally:
        if owned_provider:
            provider.shutdown()

    return {
        "otel_metric_names": sorted(set(recorded_names)),
        "otel_data_points": point_count,
        "otel_otlp_exported": otlp_exported,
    }


def _otel_name_from_prom(prom_name: str, prefix_dot: str, prefix_prom: str) -> str:
    return prefix_dot + prom_name.removeprefix(prefix_prom)


_RULE612_OTEL_LOCK = threading.Lock()
_RULE612_OTEL_SNAPSHOTS: WeakKeyDictionary[Any, dict[tuple[str, str], float]] = WeakKeyDictionary()


def _emit_persymbol_otel_gauges(manifest: dict[str, Any], meter: Any) -> None:
    live_src = manifest.get("live_tier1_telemetry")
    live_positions = live_src.get("open_positions") if isinstance(live_src, dict) else []
    ps_src = manifest.get("persymbol_telemetry")
    ps = ps_src if isinstance(ps_src, dict) else {}

    live_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.live.position.", "tier0_live_position_"),
            unit="",
        )
        for key, prom_name, _ in _LIVE_POSITION_GAUGE_SPECS
        if key != "rule612_compliant"
    }
    r612_obs: dict[tuple[str, str], float] = {}
    for pos in live_positions or ():
        if not isinstance(pos, dict) or not pos.get("symbol"):
            continue
        sym = str(pos["symbol"]).strip().upper()
        side = str(pos.get("side") or "LONG").strip().upper()
        attrs = {"symbol": sym, "side": side}
        for key, g in live_g.items():
            value = pos.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                g.set(value, attrs)
        r612_val = pos.get("rule612_compliant")
        if isinstance(r612_val, (int, float)) and not isinstance(r612_val, bool):
            r612_obs[(sym, side)] = float(r612_val)

    with _RULE612_OTEL_LOCK:
        need_register = meter not in _RULE612_OTEL_SNAPSHOTS
        _RULE612_OTEL_SNAPSHOTS[meter] = r612_obs
        if need_register:

            def _observe_rule612(_options: Any, m: Any = meter) -> list[Observation]:
                with _RULE612_OTEL_LOCK:
                    snap = dict(_RULE612_OTEL_SNAPSHOTS.get(m, {}))
                return [
                    Observation(val, {"symbol": s, "side": sd}) for (s, sd), val in snap.items()
                ]

            meter.create_observable_gauge(
                "tier0.live.position.rule612_compliant",
                callbacks=[_observe_rule612],
                unit="",
            )

    paper_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.persymbol.paper.", "tier0_persymbol_paper_"),
            unit="",
        )
        for key, prom_name, _ in _PERSYMBOL_PAPER_GAUGE_SPECS
    }
    for row in ps.get("paper_tca") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {"symbol": str(row["symbol"]).strip().upper()}
        for key, g in paper_g.items():
            g.set(float(row.get(key) or 0.0), attrs)

    parity_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.persymbol.tca.", "tier0_persymbol_tca_"),
            unit="",
        )
        for key, prom_name, _ in _PERSYMBOL_TCA_PARITY_SPECS
    }
    for row in ps.get("tca_parity_strata") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {
            "symbol": str(row["symbol"]).strip().upper(),
            "leg": str(row.get("leg") or "COMBINED").strip().upper(),
            "session_bucket": str(row.get("session_bucket") or "RTH").strip().upper(),
        }
        for key, g in parity_g.items():
            g.set(float(row.get(key) or 0.0), attrs)

    sim_g = {
        key: meter.create_gauge(
            _otel_name_from_prom(prom_name, "tier0.persymbol.sim.", "tier0_persymbol_sim_"),
            unit="",
        )
        for key, prom_name, _ in _PERSYMBOL_SIM_GAUGE_SPECS
    }
    for row in ps.get("sim_metrics") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {
            "symbol": str(row["symbol"]).strip().upper(),
            "strategy_id": str(row.get("strategy_id") or "UNKNOWN").strip(),
            "leg": str(row.get("leg") or "COMBINED").strip().upper(),
            "regime": str(row.get("regime") or "ALL_PREWALL").strip(),
        }
        for key, g in sim_g.items():
            g.set(float(row.get(key) or 0.0), attrs)

    g_cal = meter.create_gauge("tier0.persymbol.calibrated_min_trailing_pct", unit="")
    for row in ps.get("calibrated_trailing") or ():
        if not isinstance(row, dict) or not row.get("symbol"):
            continue
        attrs = {
            "symbol": str(row["symbol"]).strip().upper(),
            "session": str(row.get("session") or "RTH").strip().upper(),
        }
        g_cal.set(float(row.get("min_trailing_pct") or 0.0), attrs)


def record_paper_farm_telemetry(
    manifest: dict[str, Any],
    *,
    prom_output_path: Path | None = None,
    otlp_endpoint: str | None = None,
    meter_provider: MeterProvider | None = None,
) -> dict[str, Any]:
    """Emit official Prometheus text exposition + OTel metrics with zero custom HTTP servers."""
    _, prom_text = export_prometheus_metrics(manifest, output_path=prom_output_path)
    otel_rep = record_otel_metrics(
        manifest, otlp_endpoint=otlp_endpoint, meter_provider=meter_provider
    )
    return {
        "paper_only": True,
        "live_execution_enabled": False,
        "custom_http_server": False,
        "prometheus_text": prom_text,
        "prom_output_path": str(prom_output_path) if prom_output_path is not None else None,
        **otel_rep,
    }


def aggregate_paper_farm_performance(
    manifest_dir: Path | None = None,
    *,
    output_path: Path | None = None,
    finos_output_path: Path | None = None,
    duckdb_glob: str | None = None,
    prom_output_path: Path | None = None,
    otlp_endpoint: str | None = None,
) -> dict[str, Any]:
    """Aggregate Paper Farm performance manifest, TCA summary, FINOS/OpenBB & telemetry."""
    return PaperPerformanceAggregator(manifest_dir, duckdb_glob=duckdb_glob).aggregate(
        output_path=output_path,
        finos_output_path=finos_output_path,
        prom_output_path=prom_output_path,
        otlp_endpoint=otlp_endpoint,
    )


_DEFAULT_CATALYST_FEED_STALENESS: tuple[str, ...] = (
    "ipo_edgar",
    "sec_edgar",
    "fda_openfda",
    "macro_alfred",
    "non_market_policy",
    "earnings_pead",
)


def _resolve_catalyst_schedule_and_factors(
    schedule: Any = None,
    *,
    as_of_ns: int | None = None,
    factors: Sequence[Any] = (),
    research_insights: Sequence[Mapping[str, Any]] = (),
    data_root: Path | None = None,
) -> tuple[Any, tuple[Any, ...], tuple[Mapping[str, Any], ...]]:
    from tier0_sota.catalysts import (
        EFFECTIVE_PREWALL_NS,
        CatalystCategory,
        CatalystScheduleV1,
        PrePlannedCatalystFactorV1,
        assert_catalyst_pit_safe,
        build_catalyst_schedule,
        build_default_pit_catalyst_baseline,
        synthesize_preplanned_catalyst_factor,
    )

    resolved_as_of_ns = (
        schedule.as_of_ns
        if isinstance(schedule, CatalystScheduleV1)
        else (int(as_of_ns) if as_of_ns is not None else EFFECTIVE_PREWALL_NS)
    )
    prewall = schedule.prewall_enforced if isinstance(schedule, CatalystScheduleV1) else True
    assert_catalyst_pit_safe(
        known_at_ns=resolved_as_of_ns,
        as_of_ns=resolved_as_of_ns,
        prewall_enforced=prewall,
        context="build_finos_catalyst_schedule_export",
    )

    resolved_schedule: CatalystScheduleV1 | None = (
        schedule
        if isinstance(schedule, CatalystScheduleV1)
        else (CatalystScheduleV1.model_validate(schedule) if schedule is not None else None)
    )

    if resolved_schedule is None:
        raw_root = (
            Path(data_root)
            if data_root is not None
            else (
                Path(os.environ["TIER0_DATA_ROOT"])
                if os.environ.get("TIER0_DATA_ROOT", "").strip()
                else None
            )
        )
        if raw_root is not None:
            pub_dir = (
                raw_root / "prewall-lake" / "public-tables"
                if (raw_root / "prewall-lake" / "public-tables").is_dir()
                else raw_root / "public-tables"
            )
            if pub_dir.is_dir() and any(
                (pub_dir / fn).is_file()
                for fn in (
                    "ipo_events.parquet",
                    "sec_filings.parquet",
                    "fda_catalysts.parquet",
                    "incentive_calendar.parquet",
                    "alfred_macro_vintages.parquet",
                )
            ):
                from tier0_sota.catalyst_feeds import load_unified_catalyst_schedule

                loaded = load_unified_catalyst_schedule(
                    as_of_ns=resolved_as_of_ns,
                    ipo_events_path=pub_dir / "ipo_events.parquet",
                    sec_filings_path=pub_dir / "sec_filings.parquet",
                    sec_symbols_path=pub_dir / "sec_symbols.parquet",
                    fda_catalysts_path=pub_dir / "fda_catalysts.parquet",
                    incentive_calendar_path=pub_dir / "incentive_calendar.parquet",
                    alfred_vintages_path=pub_dir / "alfred_macro_vintages.parquet",
                    sec_lookback_days=7,
                    allow_network=False,
                    prewall_enforced=True,
                )
                bounded_events: list[Any] = []
                by_cat: dict[CatalystCategory, list[Any]] = {c: [] for c in CatalystCategory}
                for ev in loaded.events:
                    by_cat[ev.category].append(ev)
                for cat_key in CatalystCategory:
                    cat_evs = sorted(
                        by_cat[cat_key],
                        key=lambda item: (
                            -float(item.impact_score),
                            -item.known_at_ns,
                            item.event_id,
                        ),
                    )
                    bounded_events.extend(cat_evs[:16])

                present_cats = {ev.category for ev in bounded_events}
                if present_cats < set(CatalystCategory):
                    base_sched, _, _ = build_default_pit_catalyst_baseline(
                        as_of_ns=resolved_as_of_ns,
                        prewall_enforced=True,
                    )
                    bounded_events.extend(
                        ev for ev in base_sched.events if ev.category not in present_cats
                    )
                resolved_schedule = build_catalyst_schedule(
                    events=bounded_events,
                    as_of_ns=resolved_as_of_ns,
                    prewall_enforced=True,
                )

    default_factors: tuple[PrePlannedCatalystFactorV1, ...] = ()
    default_insights: tuple[Mapping[str, Any], ...] = ()
    if resolved_schedule is None:
        resolved_schedule, default_factors, default_insights = build_default_pit_catalyst_baseline(
            as_of_ns=resolved_as_of_ns,
            prewall_enforced=prewall,
        )

    eff_factors: tuple[Any, ...] = tuple(factors)
    if not eff_factors:
        if default_factors:
            eff_factors = default_factors
        else:
            seen_pairs: list[tuple[str, str]] = []
            for ev in sorted(
                resolved_schedule.events,
                key=lambda item: (-float(item.impact_score), item.event_id),
            ):
                if ev.symbol is not None and not any(s == ev.symbol for s, _ in seen_pairs):
                    seen_pairs.append((ev.symbol, ev.sector))
                    if len(seen_pairs) >= 16:
                        break
            eff_factors = tuple(
                synthesize_preplanned_catalyst_factor(
                    symbol=sym,
                    sector=sec,
                    events=resolved_schedule.events,
                    as_of_ns=resolved_as_of_ns,
                    prewall_enforced=prewall,
                )
                for sym, sec in seen_pairs
            )

    eff_insights: tuple[Mapping[str, Any], ...] = tuple(research_insights)
    if not eff_insights:
        if default_insights:
            eff_insights = default_insights
        elif resolved_schedule.events:
            eff_insights = (
                {
                    "insight_id": f"insight_sched_{resolved_as_of_ns}",
                    "as_of_ns": int(resolved_as_of_ns),
                    "rag_index_name": "tier0-catalyst-intelligence",
                    "models_used": ["deterministic-pit-synthesis"],
                    "confidence": 0.85,
                    "synthesized_brief": (
                        f"Synthesized {len(resolved_schedule.events)} PIT catalysts across "
                        f"{len(resolved_schedule.category_counts)} categories."
                    ),
                    "cited_event_ids": [ev.event_id for ev in resolved_schedule.events],
                    "citation_ids": [cit.citation_id for cit in resolved_schedule.citations],
                },
            )

    return resolved_schedule, eff_factors, eff_insights


def build_finos_catalyst_schedule_export(
    schedule: Any = None,
    *,
    as_of_ns: int | None = None,
    factors: Sequence[Any] = (),
    research_insights: Sequence[Mapping[str, Any]] = (),
    data_root: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Export declarative `tier0.finos-catalyst-schedule.v1` JSON for OpenBB & FINOS."""
    from tier0_sota.catalysts import build_finos_catalyst_schedule_payload

    resolved_schedule, eff_factors, eff_insights = _resolve_catalyst_schedule_and_factors(
        schedule,
        as_of_ns=as_of_ns,
        factors=factors,
        research_insights=research_insights,
        data_root=data_root,
    )
    return build_finos_catalyst_schedule_payload(
        resolved_schedule,
        as_of_ns=resolved_schedule.as_of_ns,
        factors=eff_factors,
        research_insights=eff_insights,
        output_path=output_path,
    )


def build_openbb_catalyst_widget_specs() -> dict[str, dict[str, Any]]:
    """Return declarative OpenBB native widget specs (zero markdown/mermaid/reactflow)."""
    return {
        "tier0_catalyst_timeline_lwc": {
            "widgetId": "tier0_catalyst_timeline_lwc",
            "name": "Catalyst Schedule Interactive Timeline (LWC v5)",
            "description": (
                "Grand HTML SOTA TradingView Lightweight Charts v5 timeline and 6-category PIT "
                "catalyst schedule (IPO, SEC, FDA, Macro, Non-Market, PEAD) with L/S caps."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "catalyst-timeline",
            "endpoint": "tier0/catalyst-schedule/full",
            "refetchInterval": 30000,
            "gridData": {"w": 40, "h": 18},
        },
        "tier0_catalyst_schedule": {
            "widgetId": "tier0_catalyst_schedule",
            "name": "Catalyst Schedule & Event Intelligence (6 Categories PIT)",
            "description": (
                "Unified point-in-time schedule covering IPO, SEC, FDA, Macro, "
                "Non-Market Policy Incentives, and Earnings/PEAD catalysts."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "aggrid-table",
            "endpoint": "tier0/catalyst-schedule",
            "refetchInterval": 30000,
            "gridData": {"w": 40, "h": 14},
        },
        "tier0_catalyst_incentive_factors": {
            "widgetId": "tier0_catalyst_incentive_factors",
            "name": "Pre-Planned L/S Auto-Leverage & Trailing Incentive Factors",
            "description": (
                "Bounded Decimal PrePlannedCatalystFactorV1 scores, L/S leverage caps, "
                "binary haircuts, and lossless trailing multipliers."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "aggrid-table",
            "endpoint": "tier0/catalyst-incentive-factors",
            "refetchInterval": 30000,
            "gridData": {"w": 20, "h": 12},
        },
        "tier0_catalyst_research_insights": {
            "widgetId": "tier0_catalyst_research_insights",
            "name": "Multi-Model Research & XERJ RAG Catalyst Synthesis",
            "description": (
                "Off-hot-path multi-model research insights and OSI upstream citations "
                "from tier0-catalyst-intelligence."
            ),
            "category": "Tier-0 Catalyst Intelligence",
            "type": "aggrid-table",
            "endpoint": "tier0/catalyst-research-insights",
            "refetchInterval": 30000,
            "gridData": {"w": 20, "h": 12},
        },
        "tier0_catalyst_grafana_iframe": {
            "widgetId": "tier0_catalyst_grafana_iframe",
            "name": "Grafana Catalyst Intelligence Observability (:3001)",
            "description": "Native Grafana 13 dashboard tracking catalyst feeds and leverage caps.",
            "category": "Tier-0 Catalyst Intelligence",
            "type": "iframe",
            "endpoint": "http://127.0.0.1:3001/d/tier0-catalyst-intel/tier-0-sota-catalyst-intelligence?kiosk",
            "gridData": {"w": 40, "h": 16},
        },
    }


def export_catalyst_prometheus_metrics(
    schedule: Any = None,
    *,
    factors: Sequence[Any] = (),
    feed_staleness_seconds: Mapping[str, float] | None = None,
    registry: CollectorRegistry | None = None,
    output_path: Path | None = None,
) -> str:
    """Emit official prometheus_client text exposition for ADR-0043 catalyst intelligence."""
    reg = registry if registry is not None else CollectorRegistry()
    resolved_schedule, eff_factors, _ = _resolve_catalyst_schedule_and_factors(
        schedule,
        factors=factors,
    )

    g_events = Gauge(
        "tier0_catalyst_events_total",
        "Scheduled point-in-time catalyst events count by category and direction",
        ("category", "direction"),
        registry=reg,
    )
    counts: dict[tuple[str, str], int] = {}
    for ev in resolved_schedule.events:
        key = (ev.category.value, ev.direction.value)
        counts[key] = counts.get(key, 0) + 1
    for (cat_name, direction), count_val in sorted(counts.items()):
        g_events.labels(cat_name, direction).set(float(count_val))

    g_stale = Gauge(
        "tier0_catalyst_feed_staleness_seconds",
        "Age in seconds since last verified point-in-time refresh per catalyst feed",
        ("feed",),
        registry=reg,
    )
    staleness_map = (
        {str(k): float(v) for k, v in feed_staleness_seconds.items()}
        if feed_staleness_seconds is not None
        else {feed_name: 0.0 for feed_name in _DEFAULT_CATALYST_FEED_STALENESS}
    )
    for feed_name, age_secs in sorted(staleness_map.items()):
        g_stale.labels(feed_name).set(age_secs)

    g_cap = Gauge(
        "tier0_catalyst_incentive_leverage_cap",
        "Pre-planned catalyst auto-leverage multiplier cap by symbol and archetype",
        ("symbol", "archetype"),
        registry=reg,
    )
    for fac in eff_factors:
        if isinstance(fac, Mapping):
            sym = str(fac.get("symbol") or "UNKNOWN").strip().upper()
            arch = str(fac.get("archetype_hint") or "NONE").strip().upper()
            cap_val = float(fac.get("auto_leverage_multiplier_cap") or 1.0)
        else:
            sym = str(getattr(fac, "symbol", "UNKNOWN")).strip().upper()
            arch = str(getattr(fac, "archetype_hint", None) or "NONE").strip().upper()
            cap_val = float(getattr(fac, "auto_leverage_multiplier_cap", 1.0))
        g_cap.labels(sym, arch).set(cap_val)

    prom_text = generate_latest(reg).decode("utf-8")
    if output_path is not None:
        _atomic_write_text(output_path, prom_text)
    return prom_text


def _emit_catalyst_otel_gauges(manifest: dict[str, Any], meter: Any) -> None:
    cat_src = manifest.get("catalyst_schedule")
    if isinstance(cat_src, Mapping) and cat_src.get("openbb_rows"):
        rows = [r for r in cat_src.get("openbb_rows", []) if isinstance(r, Mapping)]
        factors = [f for f in cat_src.get("incentive_factors", []) if isinstance(f, Mapping)]
    else:
        resolved_sched, resolved_facs, _ = _resolve_catalyst_schedule_and_factors()
        rows = [
            {
                "category": ev.category.value,
                "direction": ev.direction.value,
            }
            for ev in resolved_sched.events
        ]
        factors = [f.model_dump(mode="json") for f in resolved_facs]

    g_events = meter.create_gauge("tier0.catalyst.events_total", unit="")
    counts: dict[tuple[str, str], int] = {}
    for row in rows:
        key = (str(row.get("category") or "UNKNOWN"), str(row.get("direction") or "NEUTRAL"))
        counts[key] = counts.get(key, 0) + 1
    for (cat_name, direction), count_val in sorted(counts.items()):
        g_events.set(float(count_val), {"category": cat_name, "direction": direction})

    g_stale = meter.create_gauge("tier0.catalyst.feed_staleness_seconds", unit="")
    raw_stale = manifest.get("catalyst_feed_staleness_seconds")
    stale_map = (
        {str(k): float(v) for k, v in raw_stale.items()}
        if isinstance(raw_stale, Mapping)
        else {feed_name: 0.0 for feed_name in _DEFAULT_CATALYST_FEED_STALENESS}
    )
    for feed_name, age_secs in sorted(stale_map.items()):
        g_stale.set(age_secs, {"feed": feed_name})

    g_cap = meter.create_gauge("tier0.catalyst.incentive_leverage_cap", unit="")
    for fac in factors:
        g_cap.set(
            float(fac.get("auto_leverage_multiplier_cap") or 1.0),
            {
                "symbol": str(fac.get("symbol") or "UNKNOWN").strip().upper(),
                "archetype": str(fac.get("archetype_hint") or "NONE").strip().upper(),
            },
        )


def _resolve_live_manifest_file(
    manifest_dir: Path, filename: str, live_manifest_dir: Path | None = None
) -> Path:
    if live_manifest_dir is not None:
        return Path(live_manifest_dir) / filename
    local_live = manifest_dir / "live" / "manifests" / filename
    if local_live.is_file():
        return local_live
    return manifest_dir.parent / "live" / "manifests" / filename


_CANONICAL_ORIGIN_ORDER: tuple[str, ...] = (
    "SCANNER_AUTO",
    "OPERATOR_CONFIRMED",
    "OWNER_ADOPTED",
)
_OWNER_ADOPTED_ORIGINS: frozenset[str] = frozenset(
    {
        "OWNER_ADOPTED",
        "ADOPTED_EXTERNAL_POSITION",
        "ADOPTED_EXTERNAL",
        "OWNER_LINEAGE",
    }
)
_SCANNER_AUTO_ORIGINS: frozenset[str] = frozenset(
    {
        "SCANNER_AUTO",
        "AUTO_ENTRY",
        "FIRST_HINT",
        "DIRECT_SHORT_ETB",
        "CONVICTION_LEVERAGED_ENTRY",
    }
)


def normalize_entry_origin(
    origin: str | None,
    *,
    adopted_external: bool = False,
) -> str:
    """Normalize raw entry origins into canonical attribution buckets (fail-closed to UNKNOWN)."""
    if adopted_external:
        return "OWNER_ADOPTED"
    raw = str(origin or "").strip().upper()
    if not raw:
        return "UNKNOWN"
    if raw in _OWNER_ADOPTED_ORIGINS or raw.startswith(("OWNER_ADOPTED_", "ADOPTED_")):
        return "OWNER_ADOPTED"
    if raw in _SCANNER_AUTO_ORIGINS or raw.startswith(
        (
            "SCANNER_",
            MICRO_LIVE_ORIGIN_PREFIX,
            CONFIDENCE_SCALED_LIVE_ORIGIN_PREFIX,
            "INVERSE_HEDGE_",
            "CONVICTION_INVERSE_HEDGE",
        )
    ):
        return "SCANNER_AUTO"
    if raw == "OPERATOR_CONFIRMED" or raw.startswith(
        ("OPERATOR_", "TV_HALF_AUTO", "TV_ALERT", "TV_PRESET", "MANUAL_")
    ):
        return "OPERATOR_CONFIRMED"
    return raw


def _parse_ts_utc(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo is not None else value.replace(tzinfo=UTC)
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def _origin_sort_key(bucket: str) -> tuple[int, str]:
    if bucket in _CANONICAL_ORIGIN_ORDER:
        return (0, str(_CANONICAL_ORIGIN_ORDER.index(bucket)))
    if bucket == "UNKNOWN":
        return (2, bucket)
    return (1, bucket)


def _opt_dec(value: Any) -> Decimal | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except Exception:  # noqa: BLE001
        return None
    return dec if dec.is_finite() else None


def _dedupe_canonical_tca_fills(
    fills: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Reconcile summary vs execution_id detail rows per (account, broker_order_id).

    Exclude summary rows (blank execution_id) ONLY when detail rows reconcile in both
    aggregate quantity and notional value. If detail rows are incomplete relative to an
    authoritative summary (summary qty > detail qty), keep the summary and exclude the
    partial detail rows so neither overall nor per-origin views under- or double-count.
    """
    details_by_order: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    summaries_by_order: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for fill in fills:
        exec_id = str(fill.get("execution_id") or "").strip()
        broker_oid = str(fill.get("broker_order_id") or "").strip()
        if not broker_oid:
            continue
        acct = str(fill.get("account") or "").strip().upper()
        key = (acct, broker_oid)
        if exec_id:
            details_by_order.setdefault(key, []).append(fill)
        else:
            summaries_by_order.setdefault(key, []).append(fill)

    def _agg_qty_val(rows: Sequence[Mapping[str, Any]]) -> tuple[Decimal | None, Decimal | None]:
        tot_q = _DEC_ZERO
        tot_v = _DEC_ZERO
        for r in rows:
            q = _opt_dec(r.get("filled_qty"))
            p = _opt_dec(r.get("fill_price"))
            if q is None or p is None or q <= _DEC_ZERO or p <= _DEC_ZERO:
                return None, None
            tot_q += q
            tot_v += q * p
        return tot_q, tot_v

    # Mode per (acct, broker_order_id) that has BOTH details and summaries:
    # "details" -> drop summaries; "summaries" -> drop incomplete details; "both" -> keep all.
    keep_mode: dict[tuple[str, str], str] = {}
    for key in set(details_by_order) & set(summaries_by_order):
        d_qty, d_val = _agg_qty_val(details_by_order[key])
        s_qty, s_val = _agg_qty_val(summaries_by_order[key])
        if d_qty is not None and d_val is not None and s_qty is not None and s_val is not None:
            if d_qty == s_qty and abs(d_val - s_val) <= Decimal("0.01"):
                keep_mode[key] = "details"
            elif s_qty > d_qty:
                keep_mode[key] = "summaries"
            elif d_qty > s_qty:
                keep_mode[key] = "details"
            else:
                keep_mode[key] = "summaries"
        elif s_qty is not None and s_val is not None:
            keep_mode[key] = "summaries"
        elif d_qty is not None and d_val is not None:
            keep_mode[key] = "details"
        else:
            keep_mode[key] = "both"

    out: list[Mapping[str, Any]] = []
    for fill in fills:
        exec_id = str(fill.get("execution_id") or "").strip()
        broker_oid = str(fill.get("broker_order_id") or "").strip()
        if broker_oid:
            acct = str(fill.get("account") or "").strip().upper()
            mode = keep_mode.get((acct, broker_oid))
            if mode == "details" and not exec_id:
                continue
            if mode == "summaries" and exec_id:
                continue
        out.append(fill)
    return out


def _order_independent_tie_group_slices(
    grp_side: int,
    grp_lots: Sequence[Mapping[str, Any]],
    closes: Sequence[tuple[Decimal, Decimal, Decimal]],
) -> tuple[int, int, int]:
    """Return (matched_slice_count, guaranteed_wins, guaranteed_losses) across FIFO orderings."""
    if not grp_lots or not closes:
        return 0, 0, 0
    if len(grp_lots) > 6:
        return len(closes), 0, 0

    slice_counts: set[int] = set()
    win_counts: set[int] = set()
    loss_counts: set[int] = set()
    for perm in itertools.permutations(grp_lots):
        rem_lots = [[lot["qty"], lot["price"], lot["fee_per_unit"]] for lot in perm]
        lot_idx = 0
        s_cnt = 0
        w_cnt = 0
        l_cnt = 0
        for c_qty, c_px, c_fee in closes:
            rem_c = c_qty
            while rem_c > _DEC_ZERO and lot_idx < len(rem_lots):
                l_qty, l_px, l_fee = rem_lots[lot_idx]
                sq = rem_c if rem_c <= l_qty else l_qty
                gross = (c_px - l_px) * sq if grp_side == 1 else (l_px - c_px) * sq
                pnl = gross - (l_fee + c_fee) * sq
                s_cnt += 1
                if pnl > _DEC_ZERO:
                    w_cnt += 1
                elif pnl < _DEC_ZERO:
                    l_cnt += 1
                rem_c -= sq
                if l_qty - sq <= _DEC_ZERO:
                    lot_idx += 1
                else:
                    rem_lots[lot_idx][0] = l_qty - sq
        slice_counts.add(s_cnt)
        win_counts.add(w_cnt)
        loss_counts.add(l_cnt)

    eff_slices = next(iter(slice_counts)) if len(slice_counts) == 1 else min(slice_counts)
    eff_wins = next(iter(win_counts)) if len(win_counts) == 1 else 0
    eff_losses = next(iter(loss_counts)) if len(loss_counts) == 1 else 0
    return eff_slices, eff_wins, eff_losses


def _per_origin_uniform_close_slices(
    grp_side: int,
    grp_lots: Sequence[Mapping[str, Any]],
    closes: Sequence[tuple[Decimal, Decimal, Decimal]],
) -> tuple[dict[str, tuple[int, int, int]], set[str]]:
    """Compute per-origin ``(matched_slices, slice_wins, slice_losses)`` and indeterminate origins.

    Uses exact closed-form boundary arithmetic whenever close sizes divide every opening lot
    (or opening lot sizes divide every close), eliminating arbitrary lot-count cutoffs (F5).
    Falls back to deduplicated multiset permutations and flags any remaining uncertainty explicitly.
    """
    origins = sorted({str(lot["origin"]) for lot in grp_lots})
    if not grp_lots or not closes:
        return {o: (0, 0, 0) for o in origins}, set()

    close_px, close_fee = closes[0][1], closes[0][2]
    close_qtys = [cq for cq, _cp, _cf in closes]
    lot_qtys = [_to_dec(lot["qty"]) for lot in grp_lots]
    distinct_close_qtys = set(close_qtys)
    distinct_lot_qtys = set(lot_qtys)

    # Exact O(N) closed-form #1: uniform close size `c_q` dividing every opening lot's qty.
    if len(distinct_close_qtys) == 1:
        c_q = next(iter(distinct_close_qtys))
        if c_q > _DEC_ZERO and all(lq % c_q == _DEC_ZERO for lq in lot_qtys):
            exact_out: dict[str, list[int]] = {o: [0, 0, 0] for o in origins}
            for lot in grp_lots:
                o = str(lot["origin"])
                l_qty = _to_dec(lot["qty"])
                n_slices = int(l_qty // c_q)
                gross = (
                    (close_px - _to_dec(lot["price"])) * c_q
                    if grp_side == 1
                    else (_to_dec(lot["price"]) - close_px) * c_q
                )
                pnl_unit = gross - (_to_dec(lot["fee_per_unit"]) + close_fee) * c_q
                exact_out[o][0] += n_slices
                if pnl_unit > _DEC_ZERO:
                    exact_out[o][1] += n_slices
                elif pnl_unit < _DEC_ZERO:
                    exact_out[o][2] += n_slices
            return {o: (v[0], v[1], v[2]) for o, v in exact_out.items()}, set()

    # Exact O(N) closed-form #2: uniform lot size `l_q` dividing every close size (incl. 1 close).
    if len(distinct_lot_qtys) == 1:
        l_q = next(iter(distinct_lot_qtys))
        if l_q > _DEC_ZERO and all(cq % l_q == _DEC_ZERO for cq in close_qtys):
            exact_out2: dict[str, list[int]] = {o: [0, 0, 0] for o in origins}
            for lot in grp_lots:
                o = str(lot["origin"])
                gross = (
                    (close_px - _to_dec(lot["price"])) * l_q
                    if grp_side == 1
                    else (_to_dec(lot["price"]) - close_px) * l_q
                )
                pnl_lot = gross - (_to_dec(lot["fee_per_unit"]) + close_fee) * l_q
                exact_out2[o][0] += 1
                if pnl_lot > _DEC_ZERO:
                    exact_out2[o][1] += 1
                elif pnl_lot < _DEC_ZERO:
                    exact_out2[o][2] += 1
            return {o: (v[0], v[1], v[2]) for o, v in exact_out2.items()}, set()

    perms, truncated = _unique_multiset_permutations(
        grp_lots,
        key_fn=lambda lot: (
            _to_dec(lot["qty"]),
            _to_dec(lot["price"]),
            _to_dec(lot["fee_per_unit"]),
            str(lot["origin"]),
        ),
        max_perms=1000,
    )
    if truncated or not perms:
        out_fb: dict[str, list[int]] = {o: [0, 0, 0] for o in origins}
        for lot in grp_lots:
            o = str(lot["origin"])
            l_qty = _to_dec(lot["qty"])
            gross = (
                (close_px - _to_dec(lot["price"])) * l_qty
                if grp_side == 1
                else (_to_dec(lot["price"]) - close_px) * l_qty
            )
            pnl = gross - (_to_dec(lot["fee_per_unit"]) + close_fee) * l_qty
            out_fb[o][0] += 1
            if pnl > _DEC_ZERO:
                out_fb[o][1] += 1
            elif pnl < _DEC_ZERO:
                out_fb[o][2] += 1
        return {o: (v[0], v[1], v[2]) for o, v in out_fb.items()}, set(origins)

    per_orig_slices: dict[str, set[int]] = {o: set() for o in origins}
    per_orig_wins: dict[str, set[int]] = {o: set() for o in origins}
    per_orig_losses: dict[str, set[int]] = {o: set() for o in origins}
    for perm in perms:
        rem_qtys: list[Decimal] = [_to_dec(lot["qty"]) for lot in perm]
        lot_meta: list[tuple[Decimal, Decimal, str]] = [
            (_to_dec(lot["price"]), _to_dec(lot["fee_per_unit"]), str(lot["origin"]))
            for lot in perm
        ]
        lot_idx = 0
        s_map = {o: 0 for o in origins}
        w_map = {o: 0 for o in origins}
        l_map = {o: 0 for o in origins}
        for c_qty, c_px, c_fee in closes:
            rem_c = c_qty
            while rem_c > _DEC_ZERO and lot_idx < len(rem_qtys):
                l_qty = rem_qtys[lot_idx]
                l_px, l_fee, l_orig = lot_meta[lot_idx]
                sq = rem_c if rem_c <= l_qty else l_qty
                gross = (c_px - l_px) * sq if grp_side == 1 else (l_px - c_px) * sq
                pnl = gross - (l_fee + c_fee) * sq
                s_map[l_orig] += 1
                if pnl > _DEC_ZERO:
                    w_map[l_orig] += 1
                elif pnl < _DEC_ZERO:
                    l_map[l_orig] += 1
                rem_c -= sq
                if l_qty - sq <= _DEC_ZERO:
                    lot_idx += 1
                else:
                    rem_qtys[lot_idx] = l_qty - sq
        for o in origins:
            per_orig_slices[o].add(s_map[o])
            per_orig_wins[o].add(w_map[o])
            per_orig_losses[o].add(l_map[o])

    result: dict[str, tuple[int, int, int]] = {}
    indeterminate_origins: set[str] = set()
    for o in origins:
        sc = per_orig_slices[o]
        wc = per_orig_wins[o]
        lc = per_orig_losses[o]
        if len(sc) > 1 or len(wc) > 1 or len(lc) > 1:
            indeterminate_origins.add(o)
        eff_s = next(iter(sc)) if len(sc) == 1 else min(sc)
        eff_w = next(iter(wc)) if len(wc) == 1 else min(wc)
        eff_l = next(iter(lc)) if len(lc) == 1 else min(lc)
        result[o] = (eff_s, eff_w, eff_l)
    return result, indeterminate_origins


def _compute_origin_attributed_results(
    decisions: Sequence[Mapping[str, Any]],
    fills: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Aggregate account/window-scoped per-origin decision, lifecycle FIFO, slice, and TCA stats."""
    buckets: dict[str, dict[str, Any]] = {}

    def _bucket(name: str) -> dict[str, Any]:
        return buckets.setdefault(
            name,
            {
                "raw_origins": set(),
                "decisions_count": 0,
                "open_decisions": 0,
                "closed_decisions": 0,
                "lifecycle_count": 0,
                "open_lifecycle_count": 0,
                "matched_slice_count": 0,
                "slice_win_count": 0,
                "slice_loss_count": 0,
                "win_count": 0,
                "loss_count": 0,
                "breakeven_count": 0,
                "_pnl": _DEC_ZERO,
                "_gross_win": _DEC_ZERO,
                "_gross_loss": _DEC_ZERO,
                "_ambiguous_gross": [],
                "_indeterminate": set(),
                "execution_count": 0,
                "_is_bps": [],
                "ambiguous_timestamp_ties_count": 0,
                "unresolved_ambiguous_ties_count": 0,
                "indeterminate_slice_groups_count": 0,
                "malformed_sequence_fills_count": 0,
                "unparseable_timestamp_fills_count": 0,
                "invalid_economic_fills_count": 0,
                "excluded_fills_count": 0,
                "excluded_fill_reasons": {},
            },
        )

    canonical_fills = _dedupe_canonical_tca_fills(fills)
    fill_accounts = {
        str(f.get("account") or "").strip().upper()
        for f in canonical_fills
        if str(f.get("account") or "").strip()
    }
    inferred_single_account: str | None = (
        next(iter(fill_accounts))
        if len(fill_accounts) == 1
        else ("" if not fill_accounts else None)
    )

    # Strictly account-scoped indexes: (account, client_order_id) and (account, symbol).
    by_cid: dict[tuple[str, str], str | None] = {}
    by_symbol: dict[
        tuple[str, str], list[tuple[datetime | None, datetime | None, bool, str, str]]
    ] = {}

    for dec in decisions:
        raw_origin_val = dec.get("origin")
        raw_token = str(raw_origin_val or "").strip().upper() or "NULL"
        adopted = bool(dec.get("adopted_external") is True)
        bucket_name = normalize_entry_origin(
            str(raw_origin_val) if raw_origin_val is not None else None,
            adopted_external=adopted,
        )
        rec = _bucket(bucket_name)
        rec["raw_origins"].add(raw_token)
        rec["decisions_count"] += 1
        raw_closed = dec.get("closed_at")
        has_raw_closed = raw_closed is not None and str(raw_closed).strip() != ""
        if not has_raw_closed:
            rec["open_decisions"] += 1
        else:
            rec["closed_decisions"] += 1

        raw_dec_acct = str(dec.get("account") or "").strip().upper()
        dec_acct: str | None = raw_dec_acct if raw_dec_acct else inferred_single_account
        if dec_acct is None:
            # Multi-account fills with an account-less decision row cannot be safely attributed.
            continue

        cid = str(dec.get("client_order_id") or "").strip()
        if cid:
            cid_key = (dec_acct, cid)
            if cid_key in by_cid and by_cid[cid_key] != bucket_name:
                by_cid[cid_key] = None  # Conflicting owners for same (account, client_order_id)
            else:
                by_cid[cid_key] = bucket_name

        sym = str(dec.get("symbol") or "").strip().upper()
        if sym:
            raw_side = str(dec.get("side") or "").strip().upper()
            if raw_side in {"LONG", "BUY"}:
                side_norm = "LONG"
            elif raw_side in {"SHORT", "SELL", "SELL_SHORT"}:
                side_norm = "SHORT"
            else:
                side_norm = ""
            parsed_closed = _parse_ts_utc(raw_closed)
            close_bound_invalid = has_raw_closed and parsed_closed is None
            by_symbol.setdefault((dec_acct, sym), []).append(
                (
                    _parse_ts_utc(dec.get("decided_at")),
                    parsed_closed,
                    close_bound_invalid,
                    side_norm,
                    bucket_name,
                )
            )

    epoch_min = datetime.min.replace(tzinfo=UTC)
    for sym_rows in by_symbol.values():
        sym_rows.sort(key=lambda item: item[0] or epoch_min)

    def _explicit_fill_origin(account: str, fill: Mapping[str, Any]) -> tuple[str | None, bool]:
        """Return (resolved_origin, explicit_link_attempted) strictly within account."""
        direct_origin = fill.get("origin")
        if isinstance(direct_origin, str) and direct_origin.strip():
            return normalize_entry_origin(direct_origin), True
        entry_cid = str(fill.get("entry_client_order_id") or "").strip()
        if entry_cid:
            # Explicit entry link present: resolve only inside same account; never cross-account
            # or fall back to another owner's window when the explicit link is missing/ambiguous.
            return by_cid.get((account, entry_cid)), True
        for key in ("client_order_id", "broker_order_id"):
            cid_val = str(fill.get(key) or "").strip()
            if cid_val and (account, cid_val) in by_cid:
                return by_cid[(account, cid_val)], True
        return None, False

    def _window_fill_origin(
        account: str,
        symbol: str,
        signed_side: int,
        fill_ts: datetime | None,
    ) -> str:
        """Require a unique compatible active lifecycle covering fill_ts within account."""
        if fill_ts is None:
            return "UNKNOWN"
        candidates = by_symbol.get((account, symbol))
        if not candidates:
            return "UNKNOWN"
        want_side = "LONG" if signed_side == 1 else "SHORT"
        matched_buckets: set[str] = set()
        for dec_ts, close_ts, close_invalid, dec_side, bucket_name in candidates:
            if dec_ts is None or fill_ts < dec_ts:
                continue
            if close_invalid:
                # Non-null malformed closed_at cannot be treated as open; fail closed on overlap.
                return "UNKNOWN"
            if close_ts is not None and fill_ts > close_ts:
                continue
            if dec_side not in {"LONG", "SHORT"}:
                # Missing/unparseable decision side cannot claim fills; fail closed on overlap.
                return "UNKNOWN"
            if dec_side != want_side:
                continue
            matched_buckets.add(bucket_name)
        if len(matched_buckets) == 1:
            return next(iter(matched_buckets))
        return "UNKNOWN"

    # Separate parseable UTC fills from invalid/non-finite/unparseable rows before FIFO sorting.
    valid_fills: list[tuple[datetime, str, str, tuple[str, ...], Mapping[str, Any]]] = []
    excluded_fills: list[tuple[str, Mapping[str, Any]]] = []
    for fill in canonical_fills:
        symbol, side, qty_d, price_d, invalid_reason = _validate_economic_fill_row(fill)
        if (
            invalid_reason is not None
            or symbol is None
            or side is None
            or qty_d is None
            or price_d is None
        ):
            excluded_fills.append((invalid_reason or "INVALID_FILL", fill))
            continue
        fill_ts = _parse_ts_utc(fill.get("ts_utc"))
        if fill_ts is None:
            excluded_fills.append(("UNPARSEABLE_TIMESTAMP", fill))
            continue
        account = str(fill.get("account") or "").strip().upper()
        # Deterministic content-based tie key (does not let opaque IDs govern financial order).
        tie_key = (
            side,
            str(qty_d.normalize()),
            str(price_d.normalize()),
            str(fill.get("origin") or "").strip().upper(),
            str(fill.get("entry_client_order_id") or "").strip(),
            str(fill.get("execution_id") or "").strip(),
            str(fill.get("broker_order_id") or "").strip(),
        )
        valid_fills.append((fill_ts, account, symbol, tie_key, fill))

    # Never drop or misattribute invalid/non-finite/unparseable rows; expose under UNKNOWN.
    for reason, bad_fill in excluded_fills:
        unk = _bucket("UNKNOWN")
        unk["execution_count"] += 1
        unk["excluded_fills_count"] += 1
        reasons_map: dict[str, int] = unk["excluded_fill_reasons"]
        reasons_map[reason] = reasons_map.get(reason, 0) + 1
        if reason == "UNPARSEABLE_TIMESTAMP":
            unk["unparseable_timestamp_fills_count"] += 1
        else:
            unk["invalid_economic_fills_count"] += 1
        is_raw = bad_fill.get("implementation_shortfall_bps")
        if is_raw is None:
            is_raw = bad_fill.get("is_bps")
        is_dec = _opt_dec(is_raw)
        if is_dec is not None:
            unk["_is_bps"].append(is_dec)

    # Sort strictly by normalized UTC instant, then account/symbol and deterministic tie key.
    valid_fills.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    # Group fills sharing the exact same (account, symbol, fill_ts) in chronological order.
    grouped_fills: list[tuple[datetime, str, str, list[Mapping[str, Any]]]] = []
    for fill_ts, account, symbol, _tie_key, fill in valid_fills:
        if (
            grouped_fills
            and grouped_fills[-1][0] == fill_ts
            and grouped_fills[-1][1] == account
            and grouped_fills[-1][2] == symbol
        ):
            grouped_fills[-1][3].append(fill)
        else:
            grouped_fills.append((fill_ts, account, symbol, [fill]))

    open_lots: dict[tuple[str, str], deque[dict[str, Any]]] = {}
    active_lifecycle_pnl: dict[tuple[str, str, str], Decimal] = {}
    # Open lifecycles whose accumulated PnL depends on an unproven fill order (R8 / Codex R5 F5).
    disputed_open_lifecycles: set[tuple[str, str, str]] = set()

    def _origin_still_open(dq: deque[dict[str, Any]], origin: str) -> bool:
        for entry in dq:
            if entry["kind"] == "lot":
                if str(entry["origin"]) == origin:
                    return True
            else:
                if any(str(lot["origin"]) == origin for lot in entry["lots"]):
                    return True
                # Keep provisional UNKNOWN lifecycle open while any multi-origin or forced-UNKNOWN
                # tie group still holds open shares so partial closes never emit phantom lifecycles.
                if origin == "UNKNOWN" and (
                    len({str(lot["origin"]) for lot in entry["lots"]}) > 1
                    or bool(entry.get("force_unknown_owner"))
                ):
                    return True
        return False

    def _record_is_bps(rec: dict[str, Any], fill: Mapping[str, Any]) -> None:
        is_raw = fill.get("implementation_shortfall_bps")
        if is_raw is None:
            is_raw = fill.get("is_bps")
        is_dec = _opt_dec(is_raw)
        if is_dec is not None:
            rec["_is_bps"].append(is_dec)

    def _finalize_closed_lifecycles(
        account: str,
        symbol: str,
        dq: deque[dict[str, Any]],
        matched_pnl_by_origin: Mapping[str, Decimal],
    ) -> None:
        for lot_origin, origin_pnl in matched_pnl_by_origin.items():
            rec = _bucket(lot_origin)
            lc_key = (account, symbol, lot_origin)
            active_lifecycle_pnl[lc_key] = active_lifecycle_pnl.get(lc_key, _DEC_ZERO) + origin_pnl
            if not _origin_still_open(dq, lot_origin):
                lc_pnl = active_lifecycle_pnl.pop(lc_key)
                rec["lifecycle_count"] += 1
                if lc_key in disputed_open_lifecycles:
                    disputed_open_lifecycles.discard(lc_key)
                    rec["_indeterminate"].update(
                        ("win_count", "loss_count", "breakeven_count", "profit_factor")
                    )
                elif lc_pnl > _DEC_ZERO:
                    rec["win_count"] += 1
                    rec["_gross_win"] += lc_pnl
                elif lc_pnl < _DEC_ZERO:
                    rec["loss_count"] += 1
                    rec["_gross_loss"] += abs(lc_pnl)
                else:
                    rec["breakeven_count"] += 1

    def _process_single_fill(
        account: str,
        symbol: str,
        fill_ts: datetime,
        fill: Mapping[str, Any],
        *,
        ambiguous_tie: bool,
    ) -> None:
        side = str(fill.get("side") or "").strip().upper()
        qty = _to_dec(fill.get("filled_qty"))
        price = _to_dec(fill.get("fill_price"))
        signed_side = 1 if side in _FIFO_BUY_SIDES else -1
        comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
        borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
        fee_per_unit = (comm_d + borrow_d) / qty
        explicit_origin, explicit_attempted = _explicit_fill_origin(account, fill)

        dq = open_lots.setdefault((account, symbol), deque())
        rem_qty = qty
        matched_pnl_by_origin: dict[str, Decimal] = {}

        while rem_qty > _DEC_ZERO and dq and int(dq[0]["side"]) != signed_side:
            head = dq[0]
            if head["kind"] == "lot":
                lot_side = int(head["side"])
                lot_qty: Decimal = head["qty"]
                lot_price: Decimal = head["price"]
                lot_fee_per_unit: Decimal = head["fee_per_unit"]
                lot_origin: str = str(head["origin"])
                slice_qty = rem_qty if rem_qty <= lot_qty else lot_qty
                gross_slice = (
                    (price - lot_price) * slice_qty
                    if lot_side == 1
                    else (lot_price - price) * slice_qty
                )
                fee_slice = (lot_fee_per_unit + fee_per_unit) * slice_qty
                slice_pnl = gross_slice - fee_slice
                rec = _bucket(lot_origin)
                rec["matched_slice_count"] += 1
                rec["_pnl"] += slice_pnl
                if slice_pnl > _DEC_ZERO:
                    rec["slice_win_count"] += 1
                elif slice_pnl < _DEC_ZERO:
                    rec["slice_loss_count"] += 1
                matched_pnl_by_origin[lot_origin] = (
                    matched_pnl_by_origin.get(lot_origin, _DEC_ZERO) + slice_pnl
                )
                rem_qty -= slice_qty
                if lot_qty - slice_qty <= _DEC_ZERO:
                    dq.popleft()
                else:
                    head["qty"] = lot_qty - slice_qty
            else:
                # Ambiguous simultaneous opening group:
                # - F6: When the entire tied group closes at a single uniform price (and ownership
                #   is not mixed-side forced UNKNOWN), allocate exact per-lot economics & slices to
                #   each opening lot's origin (reversing any provisional partial UNKNOWN booking).
                # - R1-11a: On a partial close of uniform-cost lots, immediately recognize the
                #   order-independent slice PnL under target_origin (single origin or UNKNOWN).
                # - F5 / R1-11b: On full close across multiple close prices, reconcile total group
                #   cash PnL (including any carried simultaneous closes) & order-independent slices.
                group_qty: Decimal = head["qty"]
                slice_qty = rem_qty if rem_qty <= group_qty else group_qty
                grp_side = int(head["side"])
                grp_lots: list[dict[str, Any]] = head["lots"]
                distinct_open_terms = {(gl["price"], gl["fee_per_unit"]) for gl in grp_lots}
                distinct_origins = {str(gl["origin"]) for gl in grp_lots}
                force_unknown = bool(head.get("force_unknown_owner"))
                target_origin = (
                    next(iter(distinct_origins))
                    if (len(distinct_origins) == 1 and not force_unknown)
                    else "UNKNOWN"
                )
                head["closes"].append((slice_qty, price, fee_per_unit))
                rem_qty -= slice_qty
                head["qty"] = group_qty - slice_qty

                closes: list[tuple[Decimal, Decimal, Decimal]] = head["closes"]
                uniform_close = len({(cp, cf) for _cq, cp, cf in closes}) == 1
                partial_bookings: list[tuple[str, Decimal, int, int]] = head.setdefault(
                    "partial_bookings", []
                )

                if head["qty"] <= _DEC_ZERO and uniform_close and not force_unknown:
                    dq.popleft()
                    # Reverse any provisional partial booking before exact per-lot allocation.
                    for p_orig, p_pnl, p_win, p_loss in partial_bookings:
                        p_rec = _bucket(p_orig)
                        p_rec["matched_slice_count"] -= 1
                        p_rec["_pnl"] -= p_pnl
                        p_rec["slice_win_count"] -= p_win
                        p_rec["slice_loss_count"] -= p_loss
                        p_lc_key = (account, symbol, p_orig)
                        if p_lc_key in active_lifecycle_pnl:
                            active_lifecycle_pnl[p_lc_key] -= p_pnl
                            if active_lifecycle_pnl[p_lc_key] == _DEC_ZERO:
                                active_lifecycle_pnl.pop(p_lc_key, None)
                    partial_bookings.clear()

                    close_px, close_fee = closes[0][1], closes[0][2]
                    per_orig_slices, indet_origs = _per_origin_uniform_close_slices(
                        grp_side, grp_lots, closes
                    )
                    for g_origin, (o_slices, o_wins, o_losses) in per_orig_slices.items():
                        rec = _bucket(g_origin)
                        rec["matched_slice_count"] += o_slices
                        rec["slice_win_count"] += o_wins
                        rec["slice_loss_count"] += o_losses
                        if g_origin in indet_origs:
                            rec["indeterminate_slice_groups_count"] += 1
                    for glot in grp_lots:
                        g_qty: Decimal = glot["qty"]
                        g_px: Decimal = glot["price"]
                        g_fee: Decimal = glot["fee_per_unit"]
                        g_origin = str(glot["origin"])
                        g_gross = (
                            (close_px - g_px) * g_qty
                            if grp_side == 1
                            else (g_px - close_px) * g_qty
                        )
                        g_pnl = g_gross - (g_fee + close_fee) * g_qty
                        rec = _bucket(g_origin)
                        rec["_pnl"] += g_pnl
                        matched_pnl_by_origin[g_origin] = (
                            matched_pnl_by_origin.get(g_origin, _DEC_ZERO) + g_pnl
                        )
                elif len(distinct_open_terms) == 1 and not head.get("mixed_simultaneous_open"):
                    open_px, open_fee = next(iter(distinct_open_terms))
                    gross_slice = (
                        (price - open_px) * slice_qty
                        if grp_side == 1
                        else (open_px - price) * slice_qty
                    )
                    slice_pnl = gross_slice - (open_fee + fee_per_unit) * slice_qty
                    rec = _bucket(target_origin)
                    rec["matched_slice_count"] += 1
                    rec["_pnl"] += slice_pnl
                    s_win = 1 if slice_pnl > _DEC_ZERO else 0
                    s_loss = 1 if slice_pnl < _DEC_ZERO else 0
                    rec["slice_win_count"] += s_win
                    rec["slice_loss_count"] += s_loss
                    partial_bookings.append((target_origin, slice_pnl, s_win, s_loss))
                    matched_pnl_by_origin[target_origin] = (
                        matched_pnl_by_origin.get(target_origin, _DEC_ZERO) + slice_pnl
                    )
                    if head["qty"] <= _DEC_ZERO:
                        dq.popleft()
                elif head["qty"] <= _DEC_ZERO:
                    dq.popleft()
                    total_open_cost = sum((gl["price"] * gl["qty"] for gl in grp_lots), _DEC_ZERO)
                    total_close_val = sum((cp * cq for cq, cp, _cf in closes), _DEC_ZERO)
                    total_fees = sum(
                        (gl["fee_per_unit"] * gl["qty"] for gl in grp_lots), _DEC_ZERO
                    ) + sum((cf * cq for cq, _cp, cf in closes), _DEC_ZERO)
                    group_pnl = (
                        (total_close_val - total_open_cost)
                        if grp_side == 1
                        else (total_open_cost - total_close_val)
                    ) - total_fees
                    inv_slices, inv_wins, inv_losses = _order_independent_tie_group_slices(
                        grp_side, grp_lots, closes
                    )
                    rec = _bucket(target_origin)
                    rec["matched_slice_count"] += inv_slices
                    rec["slice_win_count"] += inv_wins
                    rec["slice_loss_count"] += inv_losses
                    rec["_pnl"] += group_pnl
                    matched_pnl_by_origin[target_origin] = (
                        matched_pnl_by_origin.get(target_origin, _DEC_ZERO) + group_pnl
                    )

        _finalize_closed_lifecycles(account, symbol, dq, matched_pnl_by_origin)

        open_origin: str | None = None
        if rem_qty > _DEC_ZERO:
            if explicit_attempted:
                open_origin = explicit_origin or "UNKNOWN"
            else:
                open_origin = _window_fill_origin(account, symbol, signed_side, fill_ts)
            dq.append(
                {
                    "kind": "lot",
                    "side": signed_side,
                    "qty": rem_qty,
                    "price": price,
                    "fee_per_unit": fee_per_unit,
                    "origin": open_origin,
                }
            )

        if explicit_origin is not None:
            exec_origin = explicit_origin
        elif len(matched_pnl_by_origin) == 1:
            exec_origin = next(iter(matched_pnl_by_origin))
        elif open_origin is not None:
            exec_origin = open_origin
        else:
            exec_origin = "UNKNOWN"

        exec_rec = _bucket(exec_origin)
        exec_rec["execution_count"] += 1
        if ambiguous_tie:
            exec_rec["ambiguous_timestamp_ties_count"] += 1
        _record_is_bps(exec_rec, fill)

    def _open_tied_same_side(
        account: str,
        symbol: str,
        fill_ts: datetime,
        fills: Sequence[Mapping[str, Any]],
        signed_side: int,
    ) -> None:
        """Append simultaneous same-side opening fills behind the existing inventory."""
        dq = open_lots.setdefault((account, symbol), deque())
        prepared_lots: list[dict[str, Any]] = []
        for fill in fills:
            qty = _to_dec(fill.get("filled_qty"))
            price = _to_dec(fill.get("fill_price"))
            comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
            borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
            fee_per_unit = (comm_d + borrow_d) / qty
            explicit_origin, explicit_attempted = _explicit_fill_origin(account, fill)
            open_origin = (
                (explicit_origin or "UNKNOWN")
                if explicit_attempted
                else _window_fill_origin(account, symbol, signed_side, fill_ts)
            )
            prepared_lots.append(
                {
                    "qty": qty,
                    "price": price,
                    "fee_per_unit": fee_per_unit,
                    "origin": open_origin,
                    "fill": fill,
                }
            )
            exec_rec = _bucket(open_origin)
            exec_rec["execution_count"] += 1
            exec_rec["ambiguous_timestamp_ties_count"] += 1
            _record_is_bps(exec_rec, fill)

        distinct_terms = {
            (lot["origin"], lot["price"], lot["fee_per_unit"]) for lot in prepared_lots
        }
        if len(distinct_terms) == 1:
            for lot in prepared_lots:
                dq.append(
                    {
                        "kind": "lot",
                        "side": signed_side,
                        "qty": lot["qty"],
                        "price": lot["price"],
                        "fee_per_unit": lot["fee_per_unit"],
                        "origin": lot["origin"],
                    }
                )
        else:
            # Order-sensitive simultaneous opening lots: store as an unordered tie group
            # so opaque order IDs can never decide realized P&L attribution.
            canonical_lots = sorted(
                (
                    {
                        "qty": lot["qty"],
                        "price": lot["price"],
                        "fee_per_unit": lot["fee_per_unit"],
                        "origin": lot["origin"],
                    }
                    for lot in prepared_lots
                ),
                key=lambda item: (
                    str(item["origin"]),
                    item["price"],
                    item["fee_per_unit"],
                    item["qty"],
                ),
            )
            dq.append(
                {
                    "kind": "tie_group",
                    "side": signed_side,
                    "qty": sum((lot["qty"] for lot in canonical_lots), _DEC_ZERO),
                    "lots": canonical_lots,
                    "closes": [],
                }
            )

    _tied_additive_fields: tuple[tuple[str, str], ...] = (
        ("matched_slice_count", "matched_slice_count"),
        ("slice_win_count", "slice_win_count"),
        ("slice_loss_count", "slice_loss_count"),
        ("lifecycle_count", "lifecycle_count"),
        ("win_count", "win_count"),
        ("loss_count", "loss_count"),
        ("breakeven_count", "breakeven_count"),
        ("_pnl", "realized_pnl_usd"),
    )
    _tied_slice_fields = frozenset({"matched_slice_count", "slice_win_count", "slice_loss_count"})

    def _process_tied_closes(
        account: str,
        symbol: str,
        fill_ts: datetime,
        fills: Sequence[Mapping[str, Any]],
    ) -> None:
        """Attribute simultaneous closing fills (no proven sequence) against earlier inventory.

        R8 (Codex R5 F4/F5): every causal ordering of the tied closes is replayed against the
        same plain FIFO inventory. A per-origin figure that is identical under every ordering
        stays with its owner. A figure that differs is withheld from that owner, named in the
        owner's ``indeterminate_metrics``, and (when the total is certain) the unattributed
        remainder is kept in ``UNKNOWN`` so the sum over owners still equals the certain total.
        """
        key = (account, symbol)
        dq = open_lots.setdefault(key, deque())
        q_tot = sum((_to_dec(f.get("filled_qty")) for f in fills), _DEC_ZERO)

        def _content(fill: Mapping[str, Any]) -> tuple[Any, ...]:
            is_raw = fill.get("implementation_shortfall_bps")
            if is_raw is None:
                is_raw = fill.get("is_bps")
            return (
                _to_dec(fill.get("filled_qty")),
                _to_dec(fill.get("fill_price")),
                _opt_dec(fill.get("commission_usd")) or _DEC_ZERO,
                _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO,
                _explicit_fill_origin(account, fill),
                _opt_dec(is_raw),
            )

        perms: list[list[Mapping[str, Any]]] = []
        truncated = False
        if (
            len(fills) > 1
            and _plain_lot_prefix(dq, q_tot) is not None
            and len({_content(f) for f in fills}) > 1
        ):
            perms, truncated = _unique_multiset_permutations(fills, key_fn=_content, max_perms=720)
        if len(perms) < 2 and not truncated:
            # Single fill, identical fills, or inventory that is not plain FIFO lots: the
            # pre-existing sequential handling applies unchanged.
            for fill in fills:
                _process_single_fill(account, symbol, fill_ts, fill, ambiguous_tie=True)
            return

        # Replay each ordering on scratch state: ``buckets`` is emptied so every trial leaves
        # pure per-origin deltas, while the inventory and open-lifecycle PnL restart from the
        # same baseline.
        saved_buckets = dict(buckets)
        base_active = dict(active_lifecycle_pnl)
        base_disputed = set(disputed_open_lifecycles)
        base_dq = [dict(entry) for entry in dq]
        trials: list[
            tuple[
                dict[str, dict[str, Any]],
                dict[tuple[str, str, str], Decimal],
                list[dict[str, Any]],
            ]
        ] = []
        for perm in perms:
            buckets.clear()
            active_lifecycle_pnl.clear()
            active_lifecycle_pnl.update(base_active)
            disputed_open_lifecycles.clear()
            disputed_open_lifecycles.update(base_disputed)
            open_lots[key] = deque(dict(entry) for entry in base_dq)
            for fill in perm:
                _process_single_fill(account, symbol, fill_ts, fill, ambiguous_tie=True)
            trials.append(
                (
                    dict(buckets),
                    {k: v for k, v in active_lifecycle_pnl.items() if k[:2] == key},
                    [dict(entry) for entry in open_lots[key]],
                )
            )
        buckets.clear()
        buckets.update(saved_buckets)
        active_lifecycle_pnl.clear()
        active_lifecycle_pnl.update(base_active)
        disputed_open_lifecycles.clear()
        disputed_open_lifecycles.update(base_disputed)
        # The remaining inventory is the same under every ordering of non-crossing closes.
        open_lots[key] = deque(dict(entry) for entry in trials[0][2])
        dq = open_lots[key]

        zero_rec: dict[str, Any] = {
            **{fld: 0 for fld, _name in _tied_additive_fields},
            "_pnl": _DEC_ZERO,
            "_gross_win": _DEC_ZERO,
            "_gross_loss": _DEC_ZERO,
            "execution_count": 0,
            "ambiguous_timestamp_ties_count": 0,
            "_is_bps": [],
        }
        origins = sorted({o for delta, _a, _q in trials for o in delta})

        def _d(trial_idx: int, origin: str) -> Mapping[str, Any]:
            return trials[trial_idx][0].get(origin, zero_rec)

        n_trials = len(trials)
        same_queue = all(t[2] == trials[0][2] for t in trials)
        if truncated or not same_queue:
            # Fail closed: too many orderings to enumerate (or an unexpected divergence). Keep
            # the certain total unattributed and name every touched owner as indeterminate.
            total_pnl_fc = sum((_d(0, o)["_pnl"] for o in origins), _DEC_ZERO)
            unk = _bucket("UNKNOWN")
            unk["_pnl"] += total_pnl_fc
            unk["_indeterminate"].add("realized_pnl_usd")
            unk["execution_count"] += len(fills)
            unk["ambiguous_timestamp_ties_count"] += len(fills)
            for fill in fills:
                _record_is_bps(unk, fill)
            for origin in origins:
                _bucket(origin)["_indeterminate"].update(
                    name for _fld, name in _tied_additive_fields
                )
                _bucket(origin)["_indeterminate"].update(("profit_factor", "execution_count"))
                lc_key = (account, symbol, origin)
                if _origin_still_open(dq, origin):
                    disputed_open_lifecycles.add(lc_key)
                else:
                    active_lifecycle_pnl.pop(lc_key, None)
                    disputed_open_lifecycles.discard(lc_key)
            return

        booked: dict[str, dict[str, Any]] = {o: {} for o in origins}
        for origin in origins:
            rec = _bucket(origin)
            for fld, name in _tied_additive_fields:
                vals = {_d(i, origin)[fld] for i in range(n_trials)}
                if len(vals) == 1:
                    val = next(iter(vals))
                elif fld in _tied_slice_fields:
                    # Slice counts keep the existing lower-bound convention, flagged.
                    val = min(vals)
                    rec["_indeterminate"].add(name)
                    if fld == "matched_slice_count":
                        rec["indeterminate_slice_groups_count"] += 1
                else:
                    val = _DEC_ZERO if fld == "_pnl" else 0
                    rec["_indeterminate"].add(name)
                rec[fld] += val
                booked[origin][fld] = val
            gross_vals = {
                (_d(i, origin)["_gross_win"], _d(i, origin)["_gross_loss"]) for i in range(n_trials)
            }
            if len(gross_vals) == 1:
                g_win, g_loss = next(iter(gross_vals))
                rec["_gross_win"] += g_win
                rec["_gross_loss"] += g_loss
            else:
                # Lifecycle gross amounts differ by ordering: keep every achievable pair so the
                # profit factor is published only if all of them agree.
                rec["_ambiguous_gross"].append(gross_vals)

        # Certain totals: whatever no named owner could keep stays unattributed in UNKNOWN.
        for fld, name in _tied_additive_fields:
            totals = {
                sum((_d(i, o)[fld] for o in origins), _DEC_ZERO if fld == "_pnl" else 0)
                for i in range(n_trials)
            }
            if len(totals) != 1:
                continue
            residual = next(iter(totals)) - sum(
                (booked[o][fld] for o in origins), _DEC_ZERO if fld == "_pnl" else 0
            )
            if residual != 0:
                unk = _bucket("UNKNOWN")
                unk[fld] += residual
                unk["_indeterminate"].add(name)
                if fld in {"lifecycle_count", "win_count", "loss_count", "breakeven_count"}:
                    unk["_indeterminate"].update(("win_rate", "profit_factor"))
        for origin in origins:
            for trial_delta, _act, _queue in trials:
                trial_rec = trial_delta.get(origin)
                if trial_rec is not None:
                    _bucket(origin)["_indeterminate"].update(trial_rec["_indeterminate"])

        # Execution / TCA attribution follows the matched owner, which may depend on order.
        def _exec_view(trial_idx: int) -> dict[str, tuple[int, int, tuple[Decimal, ...]]]:
            return {
                o: (
                    int(_d(trial_idx, o)["execution_count"]),
                    int(_d(trial_idx, o)["ambiguous_timestamp_ties_count"]),
                    tuple(sorted(_d(trial_idx, o)["_is_bps"])),
                )
                for o in origins
            }

        exec_views = [_exec_view(i) for i in range(n_trials)]
        if all(view == exec_views[0] for view in exec_views):
            for origin, (exec_n, ties_n, is_vals) in exec_views[0].items():
                rec = _bucket(origin)
                rec["execution_count"] += exec_n
                rec["ambiguous_timestamp_ties_count"] += ties_n
                rec["_is_bps"].extend(is_vals)
        else:
            unk = _bucket("UNKNOWN")
            unk["execution_count"] += len(fills)
            unk["ambiguous_timestamp_ties_count"] += len(fills)
            unk["_indeterminate"].add("execution_count")
            for fill in fills:
                _record_is_bps(unk, fill)
            for origin in origins:
                _bucket(origin)["_indeterminate"].add("execution_count")

        # Open-lifecycle PnL carried forward: keep it only when every ordering agrees.
        lc_keys = {k for _d0, act, _q in trials for k in act} | {
            k for k in base_active if k[:2] == key
        }
        for lc_key in lc_keys:
            carried = {trials[i][1].get(lc_key) for i in range(n_trials)}
            if len(carried) == 1:
                only = next(iter(carried))
                if only is None:
                    active_lifecycle_pnl.pop(lc_key, None)
                    disputed_open_lifecycles.discard(lc_key)
                else:
                    active_lifecycle_pnl[lc_key] = only
            elif None in carried:
                active_lifecycle_pnl.pop(lc_key, None)
                disputed_open_lifecycles.discard(lc_key)
            else:
                disputed_open_lifecycles.add(lc_key)

    for fill_ts, account, symbol, group in grouped_fills:
        if len(group) == 1:
            _process_single_fill(account, symbol, fill_ts, group[0], ambiguous_tie=False)
            continue

        # Check for a proven unique causal sequence across all fills in this timestamp group.
        seqs = [_proven_causal_seq(f) for f in group]
        if all(s is not None for s in seqs) and len(set(seqs)) == len(group):
            ordered = [
                f
                for _s, f in sorted(
                    zip(seqs, group, strict=True), key=lambda pair: int(pair[0] or 0)
                )
            ]
            for fill in ordered:
                _process_single_fill(account, symbol, fill_ts, fill, ambiguous_tie=False)
            continue

        # No proven causal sequence for simultaneous fills at the exact same instant.
        dq = open_lots.setdefault((account, symbol), deque())
        group_sides = {
            1 if str(f.get("side") or "").strip().upper() in _FIFO_BUY_SIDES else -1 for f in group
        }
        all_same_opening_side = len(group_sides) == 1 and (
            not dq or int(dq[0]["side"]) == next(iter(group_sides))
        )
        if all_same_opening_side:
            _open_tied_same_side(account, symbol, fill_ts, group, next(iter(group_sides)))
        elif len(group_sides) > 1 and not dq:
            # Simultaneous opposite-side fills starting from flat without causal sequence:
            # matched cash P&L is order-independent, but which origin opened the trade is unknown.
            buys: list[dict[str, Any]] = []
            sells: list[dict[str, Any]] = []
            resolved_origins: set[str] = set()
            for fill in group:
                f_side = str(fill.get("side") or "").strip().upper()
                f_signed = 1 if f_side in _FIFO_BUY_SIDES else -1
                qty = _to_dec(fill.get("filled_qty"))
                price = _to_dec(fill.get("fill_price"))
                comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
                borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
                fee_per_unit = (comm_d + borrow_d) / qty
                explicit_origin, explicit_attempted = _explicit_fill_origin(account, fill)
                fill_origin = (
                    (explicit_origin or "UNKNOWN")
                    if explicit_attempted
                    else _window_fill_origin(account, symbol, f_signed, fill_ts)
                )
                resolved_origins.add(fill_origin)
                exec_rec = _bucket(fill_origin)
                exec_rec["execution_count"] += 1
                exec_rec["ambiguous_timestamp_ties_count"] += 1
                _record_is_bps(exec_rec, fill)
                item = {
                    "qty": qty,
                    "price": price,
                    "fee_per_unit": fee_per_unit,
                    "origin": fill_origin,
                }
                if f_signed == 1:
                    buys.append(item)
                else:
                    sells.append(item)

            q_buy = sum((b["qty"] for b in buys), _DEC_ZERO)
            q_sell = sum((s["qty"] for s in sells), _DEC_ZERO)
            owner = next(iter(resolved_origins)) if len(resolved_origins) == 1 else "UNKNOWN"
            if q_buy == q_sell:
                buy_cost = sum((b["price"] * b["qty"] for b in buys), _DEC_ZERO)
                sell_val = sum((s["price"] * s["qty"] for s in sells), _DEC_ZERO)
                tot_fees = sum((b["fee_per_unit"] * b["qty"] for b in buys), _DEC_ZERO) + sum(
                    (s["fee_per_unit"] * s["qty"] for s in sells), _DEC_ZERO
                )
                cash_pnl = sell_val - buy_cost - tot_fees
                rec = _bucket(owner)
                rec["matched_slice_count"] += max(1, min(len(buys), len(sells)))
                rec["_pnl"] += cash_pnl
                if cash_pnl > _DEC_ZERO:
                    rec["slice_win_count"] += 1
                elif cash_pnl < _DEC_ZERO:
                    rec["slice_loss_count"] += 1
                _finalize_closed_lifecycles(account, symbol, dq, {owner: cash_pnl})
            else:
                larger = buys if q_buy > q_sell else sells
                smaller = sells if q_buy > q_sell else buys
                larger_side = 1 if q_buy > q_sell else -1
                q_matched = min(q_buy, q_sell)
                q_rem = abs(q_buy - q_sell)
                larger_terms = {(x["price"], x["fee_per_unit"]) for x in larger}
                if len(larger_terms) == 1:
                    l_px, l_fee = next(iter(larger_terms))
                    s_val = sum((x["price"] * x["qty"] for x in smaller), _DEC_ZERO)
                    s_fees = sum((x["fee_per_unit"] * x["qty"] for x in smaller), _DEC_ZERO)
                    l_val = l_px * q_matched
                    l_fees = l_fee * q_matched
                    cash_pnl = ((s_val - l_val) if larger_side == 1 else (l_val - s_val)) - (
                        s_fees + l_fees
                    )
                    rec = _bucket(owner)
                    rec["matched_slice_count"] += max(1, len(smaller))
                    rec["_pnl"] += cash_pnl
                    if cash_pnl > _DEC_ZERO:
                        rec["slice_win_count"] += 1
                    elif cash_pnl < _DEC_ZERO:
                        rec["slice_loss_count"] += 1
                    lc_key = (account, symbol, owner)
                    active_lifecycle_pnl[lc_key] = (
                        active_lifecycle_pnl.get(lc_key, _DEC_ZERO) + cash_pnl
                    )
                    dq.append(
                        {
                            "kind": "lot",
                            "side": larger_side,
                            "qty": q_rem,
                            "price": l_px,
                            "fee_per_unit": l_fee,
                            "origin": owner,
                        }
                    )
                else:
                    # F5: Carry all original larger-side lots AND smaller-side closes (cash/fees)
                    # inside the tie group so returning to flat reconciles exact total realized PnL.
                    canonical_larger = sorted(
                        (
                            {
                                "qty": x["qty"],
                                "price": x["price"],
                                "fee_per_unit": x["fee_per_unit"],
                                "origin": x["origin"],
                            }
                            for x in larger
                        ),
                        key=lambda item: (
                            str(item["origin"]),
                            item["price"],
                            item["fee_per_unit"],
                            item["qty"],
                        ),
                    )
                    carried_closes = [(x["qty"], x["price"], x["fee_per_unit"]) for x in smaller]
                    dq.append(
                        {
                            "kind": "tie_group",
                            "side": larger_side,
                            "qty": q_rem,
                            "lots": canonical_larger,
                            "closes": carried_closes,
                            "force_unknown_owner": owner == "UNKNOWN",
                            "mixed_simultaneous_open": True,
                        }
                    )
        else:
            # R4 F4: Handle simultaneous opposing/mixed fills against existing open inventory
            # without letting content/insertion order fabricate FIFO PnL across a flat crossing.
            open_side = int(dq[0]["side"]) if dq else 1
            open_qty = sum((_to_dec(entry["qty"]) for entry in dq), _DEC_ZERO)
            pre_same: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
            pre_opp: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
            for fill in group:
                f_side = str(fill.get("side") or "").strip().upper()
                f_signed = 1 if f_side in _FIFO_BUY_SIDES else -1
                qty = _to_dec(fill.get("filled_qty"))
                price = _to_dec(fill.get("fill_price"))
                comm_d = _opt_dec(fill.get("commission_usd")) or _DEC_ZERO
                borrow_d = _opt_dec(fill.get("borrow_fee_usd")) or _DEC_ZERO
                fee_per_unit = (comm_d + borrow_d) / qty
                explicit_origin, explicit_attempted = _explicit_fill_origin(account, fill)
                fill_origin = (
                    (explicit_origin or "UNKNOWN")
                    if explicit_attempted
                    else _window_fill_origin(account, symbol, f_signed, fill_ts)
                )
                leg = {
                    "qty": qty,
                    "price": price,
                    "fee_per_unit": fee_per_unit,
                    "origin": fill_origin,
                }
                if f_signed == open_side:
                    pre_same.append((fill, leg))
                else:
                    pre_opp.append((fill, leg))
            q_opp = sum((leg["qty"] for _f, leg in pre_opp), _DEC_ZERO)
            opp_terms = {(leg["price"], leg["fee_per_unit"]) for _f, leg in pre_opp}
            opp_origins = {str(leg["origin"]) for _f, leg in pre_opp}
            crosses_flat_ambiguously = (
                bool(dq)
                and not pre_same
                and q_opp > open_qty
                and (len(opp_terms) > 1 or len(opp_origins) > 1)
            )
            mixed_with_open = bool(dq) and bool(pre_same) and bool(pre_opp)
            if mixed_with_open and q_opp <= open_qty and _plain_lot_prefix(dq, q_opp) is not None:
                # R8 (Codex R5 F4): the tied closing fills are fully covered by inventory that
                # is FIFO-older than every tied opening fill, so under every causal ordering
                # they match that earlier inventory (and its known owner) first. Only the tied
                # opening fills remain unordered among themselves.
                _process_tied_closes(account, symbol, fill_ts, [f for f, _leg in pre_opp])
                _open_tied_same_side(
                    account, symbol, fill_ts, [f for f, _leg in pre_same], open_side
                )
            elif crosses_flat_ambiguously or mixed_with_open:
                for fill_raw, leg in pre_same + pre_opp:
                    exec_rec = _bucket(str(leg["origin"]))
                    exec_rec["execution_count"] += 1
                    exec_rec["ambiguous_timestamp_ties_count"] += 1
                    _record_is_bps(exec_rec, fill_raw)
                prior_open_legs: list[dict[str, Any]] = []
                prior_opp_legs: list[dict[str, Any]] = []
                while dq:
                    entry = dq.popleft()
                    if entry["kind"] == "lot":
                        prior_open_legs.append(
                            {
                                "qty": entry["qty"],
                                "price": entry["price"],
                                "fee_per_unit": entry["fee_per_unit"],
                                "origin": str(entry["origin"]),
                            }
                        )
                    else:
                        p_books = entry.get("partial_bookings") or []
                        for p_orig, p_pnl, p_win, p_loss in p_books:
                            p_rec = _bucket(p_orig)
                            p_rec["matched_slice_count"] -= 1
                            p_rec["_pnl"] -= p_pnl
                            p_rec["slice_win_count"] -= p_win
                            p_rec["slice_loss_count"] -= p_loss
                            p_lc_key = (account, symbol, p_orig)
                            if p_lc_key in active_lifecycle_pnl:
                                active_lifecycle_pnl[p_lc_key] -= p_pnl
                                if active_lifecycle_pnl[p_lc_key] == _DEC_ZERO:
                                    active_lifecycle_pnl.pop(p_lc_key, None)
                        for gl in entry["lots"]:
                            prior_open_legs.append(
                                {
                                    "qty": gl["qty"],
                                    "price": gl["price"],
                                    "fee_per_unit": gl["fee_per_unit"],
                                    "origin": str(gl["origin"]),
                                }
                            )
                        for cq, cp, cf in entry.get("closes") or []:
                            prior_opp_legs.append(
                                {"qty": cq, "price": cp, "fee_per_unit": cf, "origin": "UNKNOWN"}
                            )
                all_open_side = prior_open_legs + [leg for _f, leg in pre_same]
                all_opp_side = prior_opp_legs + [leg for _f, leg in pre_opp]
                all_origins = {str(x["origin"]) for x in all_open_side + all_opp_side}
                net_owner = next(iter(all_origins)) if len(all_origins) == 1 else "UNKNOWN"
                q_open_tot = sum((x["qty"] for x in all_open_side), _DEC_ZERO)
                q_opp_tot = sum((x["qty"] for x in all_opp_side), _DEC_ZERO)
                if q_open_tot == q_opp_tot:
                    open_cost = sum((x["price"] * x["qty"] for x in all_open_side), _DEC_ZERO)
                    opp_val = sum((x["price"] * x["qty"] for x in all_opp_side), _DEC_ZERO)
                    tot_fees = sum(
                        (x["fee_per_unit"] * x["qty"] for x in all_open_side), _DEC_ZERO
                    ) + sum((x["fee_per_unit"] * x["qty"] for x in all_opp_side), _DEC_ZERO)
                    cash_pnl = (
                        (opp_val - open_cost) if open_side == 1 else (open_cost - opp_val)
                    ) - tot_fees
                    rec = _bucket(net_owner)
                    rec["matched_slice_count"] += max(1, min(len(all_open_side), len(all_opp_side)))
                    rec["_pnl"] += cash_pnl
                    if cash_pnl > _DEC_ZERO:
                        rec["slice_win_count"] += 1
                    elif cash_pnl < _DEC_ZERO:
                        rec["slice_loss_count"] += 1
                    _finalize_closed_lifecycles(account, symbol, dq, {net_owner: cash_pnl})
                else:
                    if q_opp_tot > q_open_tot:
                        net_side = -open_side
                        larger_legs = all_opp_side
                        smaller_legs = all_open_side
                    else:
                        net_side = open_side
                        larger_legs = all_open_side
                        smaller_legs = all_opp_side
                    canonical_larger = sorted(
                        larger_legs,
                        key=lambda item: (
                            str(item["origin"]),
                            item["price"],
                            item["fee_per_unit"],
                            item["qty"],
                        ),
                    )
                    carried_closes = [
                        (x["qty"], x["price"], x["fee_per_unit"]) for x in smaller_legs
                    ]
                    dq.append(
                        {
                            "kind": "tie_group",
                            "side": net_side,
                            "qty": abs(q_opp_tot - q_open_tot),
                            "lots": canonical_larger,
                            "closes": carried_closes,
                            "partial_bookings": [],
                            "force_unknown_owner": net_owner == "UNKNOWN",
                            "mixed_simultaneous_open": True,
                        }
                    )
            else:
                _process_tied_closes(account, symbol, fill_ts, group)

    # Count open lifecycles (non-flat open inventory) and unresolved ambiguous ties per origin.
    open_lc_keys: set[tuple[str, str, str]] = set()
    for (acct, sym), dq in open_lots.items():
        for entry in dq:
            if entry["kind"] == "lot":
                open_lc_keys.add((acct, sym, str(entry["origin"])))
            else:
                for lot in entry["lots"]:
                    open_lc_keys.add((acct, sym, str(lot["origin"])))
                if _tie_group_has_unresolved_pnl(entry):
                    grp_origins = {str(lot["origin"]) for lot in entry["lots"]}
                    unres_owner = (
                        next(iter(grp_origins))
                        if (len(grp_origins) == 1 and not bool(entry.get("force_unknown_owner")))
                        else "UNKNOWN"
                    )
                    _bucket(unres_owner)["unresolved_ambiguous_ties_count"] += 1
    for _acct, _sym, lot_origin in open_lc_keys:
        _bucket(lot_origin)["open_lifecycle_count"] += 1

    results: dict[str, dict[str, Any]] = {}
    for bucket_name in sorted(buckets, key=_origin_sort_key):
        rec = buckets[bucket_name]
        lifecycles = int(rec["lifecycle_count"])
        wins = int(rec["win_count"])
        losses = int(rec["loss_count"])
        breakevens = int(rec["breakeven_count"])
        gross_win: Decimal = rec["_gross_win"]
        gross_loss: Decimal = rec["_gross_loss"]
        is_vals: list[Decimal] = rec["_is_bps"]
        exec_n = int(rec["execution_count"])
        tca_n = len(is_vals)
        excluded_n = int(rec["excluded_fills_count"])
        unresolved_n = int(rec["unresolved_ambiguous_ties_count"])
        indet_slices_n = int(rec["indeterminate_slice_groups_count"])
        # R8 (Codex R5 F5): figures withheld because they depend on an unproven fill order.
        indet_metrics: set[str] = set(rec["_indeterminate"])
        amb_gross: list[set[tuple[Decimal, Decimal]]] = rec["_ambiguous_gross"]
        pf_states: set[tuple[Decimal, Decimal]] = {(gross_win, gross_loss)}
        for gross_group in amb_gross:
            pf_states = {(gw + g_w, gl + g_l) for gw, gl in pf_states for g_w, g_l in gross_group}
            if len(pf_states) > 2048:
                pf_states = set()
                break
        pf_values = {(round(float(gw / gl), 4) if gl > _DEC_ZERO else None) for gw, gl in pf_states}
        if len(pf_values) == 1 and "profit_factor" not in indet_metrics:
            origin_pf: float | None = next(iter(pf_values))
        else:
            origin_pf = None
            indet_metrics.add("profit_factor")
        if indet_metrics & {"lifecycle_count", "win_count", "win_rate"}:
            indet_metrics.add("win_rate")
            origin_wr: float | None = None
        else:
            origin_wr = round(wins / lifecycles, 6) if lifecycles > 0 else None
        results[bucket_name] = {
            "origin": bucket_name,
            "raw_origins": sorted(rec["raw_origins"]),
            "reporting_unit": "CLOSED_LIFECYCLE",
            "decisions_count": int(rec["decisions_count"]),
            "open_decisions": int(rec["open_decisions"]),
            "closed_decisions": int(rec["closed_decisions"]),
            "lifecycle_count": lifecycles,
            "open_lifecycle_count": int(rec["open_lifecycle_count"]),
            "matched_slice_count": int(rec["matched_slice_count"]),
            "slice_win_count": int(rec["slice_win_count"]),
            "slice_loss_count": int(rec["slice_loss_count"]),
            "slice_counts_indeterminate": indet_slices_n > 0,
            "indeterminate_slice_groups_count": indet_slices_n,
            "indeterminate_metrics": sorted(indet_metrics),
            "trade_count": lifecycles,
            "roundtrips": lifecycles,
            "win_count": wins,
            "loss_count": losses,
            "breakeven_count": breakevens,
            "realized_pnl_usd": round(float(rec["_pnl"]), 2),
            "win_rate": origin_wr,
            "profit_factor": origin_pf,
            "execution_count": exec_n,
            "tca_fills_count": tca_n,
            "tca_missing_reference_count": exec_n - tca_n,
            "tca_coverage_ratio": round(tca_n / exec_n, 6) if exec_n > 0 else None,
            "mean_is_bps": round(float(_mean_decimal(is_vals)), 6) if is_vals else None,
            "ambiguous_timestamp_ties_count": int(rec["ambiguous_timestamp_ties_count"]),
            "unresolved_ambiguous_ties_count": unresolved_n,
            "unparseable_timestamp_fills_count": int(rec["unparseable_timestamp_fills_count"]),
            "invalid_economic_fills_count": int(rec["invalid_economic_fills_count"]),
            "excluded_fills_count": excluded_n,
            "excluded_fill_reasons": dict(sorted(rec["excluded_fill_reasons"].items())),
            "economics_complete": (
                excluded_n == 0 and unresolved_n == 0 and "realized_pnl_usd" not in indet_metrics
            ),
        }
    return results


def _read_entry_decision_stats_from_conn(
    conn: duckdb.DuckDBPyConnection,
    out: dict[str, Any],
) -> None:
    tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
    decision_rows: list[dict[str, Any]] = []
    if "paper_entry_decisions" in tables:
        cols = {
            row[1] for row in conn.execute("PRAGMA table_info('paper_entry_decisions')").fetchall()
        }
        has_closed_at = "closed_at" in cols
        if has_closed_at:
            cnt_row = conn.execute(
                "SELECT COUNT(*), "
                "SUM(CASE WHEN closed_at IS NULL THEN 1 ELSE 0 END), "
                "SUM(CASE WHEN closed_at IS NOT NULL THEN 1 ELSE 0 END) "
                "FROM paper_entry_decisions"
            ).fetchone()
            if cnt_row:
                out["total_decisions"] = int(cnt_row[0] or 0)
                out["open_decisions"] = int(cnt_row[1] or 0)
                out["closed_decisions"] = int(cnt_row[2] or 0)
        else:
            cnt_row = conn.execute("SELECT COUNT(*) FROM paper_entry_decisions").fetchone()
            if cnt_row:
                out["total_decisions"] = int(cnt_row[0] or 0)
                out["open_decisions"] = int(cnt_row[0] or 0)
        if "close_cause" in cols and has_closed_at:
            causes: dict[str, int] = {}
            for raw_c, n in conn.execute(
                "SELECT coalesce(close_cause, 'NULL'), COUNT(*) "
                "FROM paper_entry_decisions WHERE closed_at IS NOT NULL "
                "GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
            ).fetchall():
                causes[str(raw_c)] = int(n or 0)
            out["close_causes"] = causes
        if "entry_authority" in cols:
            auths: dict[str, int] = {}
            for raw_a, n in conn.execute(
                "SELECT coalesce(entry_authority, 'UNKNOWN'), COUNT(*) "
                "FROM paper_entry_decisions GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
            ).fetchall():
                auths[str(raw_a)] = int(n or 0)
            out["entry_authorities"] = auths
        if "origin" in cols:
            raw_origins: dict[str, int] = {}
            for raw_o, n in conn.execute(
                "SELECT coalesce(nullif(trim(origin), ''), 'NULL'), COUNT(*) "
                "FROM paper_entry_decisions GROUP BY 1 ORDER BY 2 DESC, 1 ASC"
            ).fetchall():
                raw_origins[str(raw_o)] = int(n or 0)
            out["raw_origins"] = raw_origins

        dec_cursor = conn.execute("SELECT * FROM paper_entry_decisions")
        dec_names = [desc[0] for desc in (dec_cursor.description or ())]
        for row in dec_cursor.fetchall():
            decision_rows.append(dict(zip(dec_names, row, strict=True)))

    fill_rows: list[dict[str, Any]] = []
    if "paper_tca_fills" in tables:
        fill_cursor = conn.execute("SELECT * FROM paper_tca_fills")
        fill_names = [desc[0] for desc in (fill_cursor.description or ())]
        for row in fill_cursor.fetchall():
            fill_rows.append(dict(zip(fill_names, row, strict=True)))

    if decision_rows or fill_rows:
        res_by_origin = _compute_origin_attributed_results(decision_rows, fill_rows)
        out["results_by_origin"] = res_by_origin
        excluded_total = sum(int(v.get("excluded_fills_count", 0)) for v in res_by_origin.values())
        unresolved_total = sum(
            int(v.get("unresolved_ambiguous_ties_count", 0)) for v in res_by_origin.values()
        )
        merged_reasons: dict[str, int] = {}
        for v in res_by_origin.values():
            for r_key, r_cnt in (v.get("excluded_fill_reasons") or {}).items():
                merged_reasons[str(r_key)] = merged_reasons.get(str(r_key), 0) + int(r_cnt)
        out["excluded_fills_count"] = excluded_total
        out["excluded_fill_reasons"] = dict(sorted(merged_reasons.items()))
        out["unresolved_ambiguous_ties_count"] = unresolved_total
        out["economics_complete"] = (
            excluded_total == 0
            and unresolved_total == 0
            and all(v.get("economics_complete") is True for v in res_by_origin.values())
        )
    else:
        out["unresolved_ambiguous_ties_count"] = 0
        out["economics_complete"] = True


def _collect_live_entry_decision_stats(live_duck: Path) -> dict[str, Any]:
    """Read entry decision lifecycle, close_cause & results_by_origin from a consistent snapshot."""
    out: dict[str, Any] = {
        "present": False,
        "snapshot_available": False,
        "unavailable_reason": None,
        "total_decisions": 0,
        "open_decisions": 0,
        "closed_decisions": 0,
        "close_causes": {},
        "entry_authorities": {},
        "raw_origins": {},
        "excluded_fills_count": 0,
        "excluded_fill_reasons": {},
        "unresolved_ambiguous_ties_count": 0,
        "economics_complete": False,
        "results_by_origin": {},
    }
    if not live_duck.is_file():
        out["unavailable_reason"] = f"LIVE_LEDGER_MISSING: {live_duck}"
        return out
    try:
        with _open_consistent_duckdb_snapshot(live_duck) as conn:
            _read_entry_decision_stats_from_conn(conn, out)
        out["present"] = True
        out["snapshot_available"] = True
        return out
    except (OSError, RuntimeError, duckdb.Error) as exc:
        out["present"] = False
        out["snapshot_available"] = False
        out["unavailable_reason"] = str(exc)
        out["economics_complete"] = False
        return out


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _opt_num_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def build_unified_performance_scoreboard(
    manifest_dir: Path,
    *,
    live_perf: Mapping[str, Any] | None = None,
    paper_perf: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Consolidate LIVE, PAPER, prewall SIM, and COMPOUNDING KPIs with fail-closed nulls."""
    p_doc = (
        dict(paper_perf)
        if isinstance(paper_perf, Mapping)
        else _read_json_safe(manifest_dir / "paper_farm_live_performance_manifest.json")
    )
    p_sum = _as_mapping(p_doc.get("summary"))
    p_tca = _as_mapping(p_doc.get("tca_summary"))
    live_t1 = _read_json_safe(manifest_dir / "live_account_tier1_telemetry_manifest.json")
    ibkr_doc = _read_json_safe(manifest_dir / "ibkr_du_4002_live_automation_status.json")

    lp = dict(live_perf) if isinstance(live_perf, Mapping) else {}
    if isinstance(lp.get("results_by_origin"), Mapping):
        live_results_by_origin: dict[str, Any] = dict(lp["results_by_origin"])
    else:
        live_duck = _resolve_live_lane_duckdb_path(manifest_dir)
        live_results_by_origin = (
            _collect_live_entry_decision_stats(live_duck)["results_by_origin"]
            if live_duck.is_file()
            else {}
        )
    live_has_snapshot_flag = "snapshot_available" in lp
    live_sec = {
        "present": (
            bool(lp.get("present"))
            if live_has_snapshot_flag
            else bool(lp.get("present") or live_t1)
        ),
        "telemetry_present": bool(lp.get("telemetry_present") or live_t1),
        "snapshot_available": (
            bool(lp.get("snapshot_available")) if live_has_snapshot_flag else None
        ),
        "unavailable_reason": lp.get("unavailable_reason"),
        "economics_complete": (
            bool(lp.get("economics_complete")) if "economics_complete" in lp else None
        ),
        "account": "ALPACA_LIVE1",
        "equity_usd": lp.get("equity_usd"),
        "cash_usd": lp.get("cash_usd"),
        "cash_utilization_pct": lp.get("cash_utilization_pct"),
        "buying_power_usd": lp.get("buying_power_usd"),
        "open_positions_count": lp.get("open_positions_count"),
        "unrealized_pl_usd": lp.get("unrealized_pl_usd"),
        "realized_pnl_usd": lp.get("realized_pnl_usd"),
        "roundtrips": lp.get("roundtrips"),
        "win_rate": lp.get("win_rate"),
        "profit_factor": lp.get("profit_factor"),
        "tca_fills_count": lp.get("tca_fills_count"),
        "tca_reference_fills_count": lp.get("tca_reference_fills_count"),
        "mean_is_bps": lp.get("mean_is_bps"),
        "results_by_origin": live_results_by_origin,
        "unprotected_shares_count": lp.get("unprotected_shares_count"),
        "all_shares_protected": lp.get("all_shares_protected"),
        "broker_ratelimit_limit": lp.get("broker_ratelimit_limit"),
        "broker_ratelimit_remaining": lp.get("broker_ratelimit_remaining"),
        "rpm_governor_mode": lp.get("rpm_governor_mode"),
        "dynamic_confidence_sizing_enabled": lp.get("dynamic_confidence_sizing_enabled"),
        "auto_leverage_high_confidence_enabled": lp.get("auto_leverage_high_confidence_enabled"),
        "pyramid_tranches_executed_total": lp.get("pyramid_tranches_executed_total"),
    }

    p_lanes = _as_mapping(p_doc.get("per_lane"))
    p_cash_vals = [
        _opt_num_float(v.get("cash"))
        for v in p_lanes.values()
        if isinstance(v, Mapping) and _opt_num_float(v.get("cash")) is not None
    ]
    p_eq_vals = [
        _opt_num_float(v.get("equity"))
        for v in p_lanes.values()
        if isinstance(v, Mapping) and _opt_num_float(v.get("equity")) is not None
    ]
    paper_eq_sum = round(sum(v for v in p_eq_vals if v is not None), 2) if p_eq_vals else None
    paper_cash_sum = round(sum(v for v in p_cash_vals if v is not None), 2) if p_cash_vals else None
    paper_util_pct = (
        round(max(0.0, (paper_eq_sum - paper_cash_sum) / paper_eq_sum * 100.0), 2)
        if paper_eq_sum and paper_cash_sum is not None
        else None
    )
    paper_sec = {
        "present": bool(p_doc),
        "generated_at_utc": p_doc.get("generated_at_utc"),
        "execution_status": p_doc.get("execution_status"),
        "combined_equity_usd": paper_eq_sum,
        "cash_utilization_pct": paper_util_pct,
        "unrealized_pl_usd": p_sum.get("unrealized_pnl_usd"),
        "realized_pnl_usd": p_sum.get("realized_pnl_usd"),
        "roundtrips": p_sum.get("roundtrips"),
        "win_rate": p_sum.get("win_rate"),
        "profit_factor": p_sum.get("profit_factor"),
        "tca_fills_count": p_tca.get("tca_fills_count"),
        "mean_is_bps": p_tca.get("mean_is_bps"),
        "active_ready_rpm": p_doc.get("active_ready_rpm"),
        "ibkr_gateway_ready": bool(ibkr_doc.get("ready") is True),
    }

    unified_bt = _read_json_safe(manifest_dir / "unified_sota_backtest_manifest.json")
    sim_cov = _read_json_safe(manifest_dir / "sim_backtest_coverage_manifest.json")
    mtf_play = _read_json_safe(manifest_dir / "prewall_mtf_volume_leverage_playback_study.json")
    em_tune = _read_json_safe(manifest_dir / "early_mover_tuning_manifest.json")
    latest_dossier: dict[str, Any] = {}
    for hname in (
        "h122_prewall_dossier.json",
        "h121_prewall_dossier.json",
        "h120_prewall_dossier.json",
        "h119_prewall_dossier.json",
    ):
        cand = _read_json_safe(manifest_dir / hname)
        if cand:
            latest_dossier = cand
            break
    em_best_raw = em_tune.get("best_trial_number")
    em_best = (
        int(em_best_raw)
        if isinstance(em_best_raw, int) and not isinstance(em_best_raw, bool)
        else None
    )
    sim_sec = {
        "present": bool(unified_bt or sim_cov or mtf_play or em_tune or latest_dossier),
        "prewall_cutoff_iso": (
            unified_bt.get("prewall_cutoff_iso")
            or mtf_play.get("prewall_cutoff_iso")
            or em_tune.get("prewall_cutoff_iso")
            or latest_dossier.get("prewall_cutoff_iso")
        ),
        "unified_backtest_generated_at_utc": unified_bt.get("generated_at_utc"),
        "risk_kernel_sha256_match": (
            unified_bt.get("risk_kernel_sha256_match")
            if unified_bt
            else sim_cov.get("risk_kernel_sha256_match")
        ),
        "sim_coverage_present": bool(sim_cov),
        "mtf_playback_present": bool(mtf_play),
        "mtf_playback_generated_at_utc": mtf_play.get("generated_at_utc"),
        "early_mover_tuning_present": bool(em_tune),
        "early_mover_trials_total": em_tune.get("trials_total"),
        "early_mover_best_trial": em_best,
        "latest_dossier_id": latest_dossier.get("hypothesis_id"),
        "latest_dossier_verdict": latest_dossier.get("verdict"),
        "latest_dossier_per_leg_verdict": latest_dossier.get("per_leg_verdict"),
    }

    comp_doc = _read_json_safe(manifest_dir / "nonstop_compounding_loop_status.json")
    comp_tot = _as_mapping(comp_doc.get("compounding_totals"))
    tca_cal = _read_json_safe(manifest_dir / "tca_calibration_manifest.json")
    fb_doc = _read_json_safe(manifest_dir / "compounding_feedback_policy_manifest.json")
    fb_paper = _as_mapping(fb_doc.get("paper_counterfactual"))
    fb_live = _as_mapping(fb_doc.get("live_counterfactual"))
    comp_sec = {
        "present": bool(comp_doc),
        "completed_at_utc": comp_doc.get("completed_at_utc"),
        "iteration": comp_doc.get("iteration"),
        "overall_verdict": comp_doc.get("overall_verdict"),
        "cycles_completed": comp_tot.get("cycles_completed"),
        "optuna_trials_total": comp_tot.get("optuna_trials_total"),
        "mlflow_runs_logged": comp_tot.get("mlflow_runs_logged"),
        "tca_rows_calibrated": comp_tot.get("tca_rows_calibrated"),
        "xerj_lessons_pushed": comp_tot.get("xerj_lessons_pushed"),
        "risk_kernel_sha256_ok": comp_doc.get("risk_kernel_sha256_ok"),
        "tca_calibration_generated_at_utc": tca_cal.get("generated_at_utc"),
        "compounding_feedback": {
            "present": bool(fb_doc),
            "generated_at_utc": fb_doc.get("generated_at_utc"),
            "quarantined_symbols_count": len(fb_doc.get("quarantined_symbols") or []),
            "stepped_down_symbols_count": len(fb_doc.get("stepped_down_symbols") or []),
            "promoted_symbols_count": len(fb_doc.get("promoted_symbols") or []),
            "quarantined_lane_pairs_count": len(fb_doc.get("quarantined_lane_pairs") or []),
            "paper_avoided_bleed_usd": fb_paper.get("avoided_bleed_usd"),
            "paper_filtered_pf": fb_paper.get("filtered_pf"),
            "live_avoided_bleed_usd": fb_live.get("avoided_bleed_usd"),
            "live_filtered_pf": fb_live.get("filtered_pf"),
        },
    }
    return {
        "live": live_sec,
        "paper": paper_sec,
        "sim": sim_sec,
        "compounding": comp_sec,
    }


def build_live_lane_performance_manifest(
    manifest_dir: Path,
    *,
    live_manifest_dir: Path | None = None,
    paper_perf: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Build ``tier0.live-lane-performance-manifest.v1`` cleanly with zero fabrication."""
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    m_dir = Path(manifest_dir)
    live_t1 = _read_json_safe(m_dir / "live_account_tier1_telemetry_manifest.json")
    live_exec = _read_json_safe(
        _resolve_live_manifest_file(m_dir, "paper_farm_execution_status.json", live_manifest_dir)
    )
    live_cov = _read_json_safe(
        _resolve_live_manifest_file(m_dir, "lossless_coverage_manifest.json", live_manifest_dir)
    )
    live_promo = _read_json_safe(
        _resolve_live_manifest_file(m_dir, "live_promotion_state.json", live_manifest_dir)
    )
    live_duck = (
        Path(live_manifest_dir) / "paper_lane_live1.duckdb"
        if live_manifest_dir is not None
        else _resolve_live_lane_duckdb_path(m_dir)
    )
    decision_stats: dict[str, Any] = {
        "present": False,
        "snapshot_available": False,
        "unavailable_reason": None,
        "total_decisions": 0,
        "open_decisions": 0,
        "closed_decisions": 0,
        "close_causes": {},
        "entry_authorities": {},
        "raw_origins": {},
        "excluded_fills_count": 0,
        "excluded_fill_reasons": {},
        "unresolved_ambiguous_ties_count": 0,
        "economics_complete": False,
        "results_by_origin": {},
    }
    if live_duck.is_file():
        today_et = now.astimezone(_NY_TZ).date()
        duck_counts: dict[str, Any] = {
            "duckdb_orders": 0,
            "duckdb_entries": 0,
            "roundtrips": 0,
            "wins": 0,
            "realized_pnl_usd": 0.0,
            "tca_fills_count": 0,
            "tca_is_bps": [],
            "worker_fills": 0,
            "tca_total_net_cost_bps": [],
            "tca_borrow_fee_usd": _DEC_ZERO,
            "tca_borrow_bps": [],
            "tca_markout_60s_bps": [],
            "tca_fill_details": [],
            "ext_orders_db": 0,
            "ext_protected_db": 0,
            "breaker_latched_db": False,
        }
        try:
            with _open_consistent_duckdb_snapshot(live_duck) as conn:
                _populate_duckdb_counts(conn, duck_counts, today_et)
                _read_entry_decision_stats_from_conn(conn, decision_stats)
            decision_stats["present"] = True
            decision_stats["snapshot_available"] = True
            is_vals_live: list[Decimal] = duck_counts["tca_is_bps"]
            live_fifo = {
                "present": True,
                "snapshot_available": True,
                "unavailable_reason": None,
                "account": "ALPACA_LIVE1",
                "tca_fills_count": int(duck_counts["tca_fills_count"]),
                "tca_reference_fills_count": len(is_vals_live),
                "mean_is_bps": (
                    round(float(_mean_decimal(is_vals_live)), 6) if is_vals_live else None
                ),
                **compute_fifo_roundtrip_attribution(duck_counts["tca_fill_details"]),
            }
        except (OSError, RuntimeError, duckdb.Error) as exc:
            decision_stats["present"] = False
            decision_stats["snapshot_available"] = False
            decision_stats["unavailable_reason"] = str(exc)
            decision_stats["economics_complete"] = False
            live_fifo = {
                **compute_fifo_roundtrip_attribution(()),
                "present": False,
                "snapshot_available": False,
                "unavailable_reason": str(exc),
                "account": "ALPACA_LIVE1",
                "tca_fills_count": 0,
                "tca_reference_fills_count": 0,
                "mean_is_bps": None,
                "economics_complete": False,
            }
    else:
        missing_reason = f"LIVE_LEDGER_MISSING: {live_duck}"
        decision_stats["present"] = False
        decision_stats["snapshot_available"] = False
        decision_stats["unavailable_reason"] = missing_reason
        decision_stats["economics_complete"] = False
        live_fifo = {
            **compute_fifo_roundtrip_attribution(()),
            "present": False,
            "snapshot_available": False,
            "unavailable_reason": missing_reason,
            "account": "ALPACA_LIVE1",
            "tca_fills_count": 0,
            "tca_reference_fills_count": 0,
            "mean_is_bps": None,
            "economics_complete": False,
        }

    acct_map = _as_mapping(live_t1.get("account"))
    equity_usd = _opt_num_float(acct_map.get("equity", live_t1.get("equity")))
    cash_usd = _opt_num_float(acct_map.get("cash", live_t1.get("cash")))
    buying_power_usd = _opt_num_float(acct_map.get("buying_power", live_t1.get("buying_power")))
    positions_raw = live_t1.get("open_positions")
    open_positions = (
        [p for p in positions_raw if isinstance(p, Mapping)]
        if isinstance(positions_raw, list)
        else []
    )
    gross_exposure_usd = round(
        sum(abs(_opt_num_float(p.get("market_value")) or 0.0) for p in open_positions),
        2,
    )
    unrealized_pl_usd = (
        round(sum(_opt_num_float(p.get("unrealized_pl")) or 0.0 for p in open_positions), 2)
        if open_positions
        else 0.0
    )
    idle_cash_usd = round(max(0.0, cash_usd), 2) if cash_usd is not None else None
    cash_util_pct = (
        round(max(0.0, (equity_usd - cash_usd) / equity_usd * 100.0), 2)
        if equity_usd and cash_usd is not None
        else None
    )
    idle_cash_pct = round(max(0.0, 100.0 - cash_util_pct), 2) if cash_util_pct is not None else None

    rb_root = _as_mapping(live_exec.get("rate_budget_live_rpm"))
    rb_exec = _as_mapping(rb_root.get("per_account"))
    rb_live_acct = _as_mapping(rb_exec.get("ALPACA_LIVE1"))
    rb_t1 = _as_mapping(live_t1.get("rate_budget"))
    broker_limit = rb_live_acct.get(
        "observed_broker_ratelimit_limit", rb_t1.get("broker_ratelimit_limit")
    )
    broker_rem = rb_live_acct.get(
        "observed_broker_ratelimit_remaining", rb_t1.get("broker_ratelimit_remaining")
    )
    counters = _as_mapping(rb_live_acct.get("counters"))

    economic_snapshot_available = bool(
        live_fifo.get("snapshot_available") is True
        and decision_stats.get("snapshot_available") is True
    )
    merged_excl_reasons: dict[str, int] = {}
    for r_src in (
        _as_mapping(live_fifo.get("excluded_fill_reasons")),
        _as_mapping(decision_stats.get("excluded_fill_reasons")),
    ):
        for r_key, r_cnt in r_src.items():
            merged_excl_reasons[str(r_key)] = max(
                merged_excl_reasons.get(str(r_key), 0), int(r_cnt or 0)
            )
    merged_excl_count = max(
        int(live_fifo.get("excluded_fills_count", 0) or 0),
        int(decision_stats.get("excluded_fills_count", 0) or 0),
    )
    merged_unres_ties = max(
        int(live_fifo.get("unresolved_ambiguous_ties_count", 0) or 0),
        int(decision_stats.get("unresolved_ambiguous_ties_count", 0) or 0),
    )
    raw_indet_metrics = live_fifo.get("indeterminate_trade_metrics")
    indet_metrics_list: list[str] = (
        [str(item) for item in raw_indet_metrics]
        if isinstance(raw_indet_metrics, (list, tuple))
        else []
    )
    live_summary = {
        "present": economic_snapshot_available,
        "telemetry_present": bool(live_t1 or live_exec),
        "snapshot_available": economic_snapshot_available,
        "unavailable_reason": (
            None
            if economic_snapshot_available
            else (
                live_fifo.get("unavailable_reason")
                or decision_stats.get("unavailable_reason")
                or "LIVE_LEDGER_UNAVAILABLE"
            )
        ),
        "account": "ALPACA_LIVE1",
        "execution_status": live_exec.get("status"),
        "active_session": live_exec.get("active_session") or live_t1.get("active_session"),
        "equity_usd": equity_usd,
        "cash_usd": cash_usd,
        "idle_cash_usd": idle_cash_usd,
        "idle_cash_pct": idle_cash_pct,
        "cash_utilization_pct": cash_util_pct,
        "gross_exposure_usd": gross_exposure_usd,
        "buying_power_usd": buying_power_usd,
        "open_positions_count": (
            len(open_positions)
            if isinstance(positions_raw, list)
            else live_t1.get("live_open_positions_count")
        ),
        "unrealized_pl_usd": unrealized_pl_usd if isinstance(positions_raw, list) else None,
        "realized_pnl_usd": live_fifo.get("realized_pnl_usd"),
        "roundtrips": live_fifo.get("roundtrips"),
        "win_count": live_fifo.get("win_count"),
        "loss_count": live_fifo.get("loss_count"),
        "win_rate": live_fifo.get("win_rate"),
        "profit_factor": live_fifo.get("profit_factor"),
        "avg_win_usd": live_fifo.get("avg_win_usd"),
        "avg_loss_usd": live_fifo.get("avg_loss_usd"),
        "expectancy_usd": live_fifo.get("expectancy_usd"),
        "tca_fills_count": live_fifo.get("tca_fills_count"),
        "tca_reference_fills_count": live_fifo.get("tca_reference_fills_count"),
        "mean_is_bps": live_fifo.get("mean_is_bps"),
        "excluded_fills_count": merged_excl_count,
        "excluded_fill_reasons": dict(sorted(merged_excl_reasons.items())),
        "unresolved_ambiguous_ties_count": merged_unres_ties,
        "malformed_sequence_fills_count": int(
            live_fifo.get("malformed_sequence_fills_count", 0) or 0
        ),
        "indeterminate_trade_metrics": indet_metrics_list,
        "economics_complete": bool(
            economic_snapshot_available
            and live_fifo.get("economics_complete") is True
            and decision_stats.get("economics_complete") is True
        ),
        "results_by_origin": decision_stats["results_by_origin"],
        "unprotected_shares_count": live_cov.get("unprotected_shares_count"),
        "all_shares_protected": live_cov.get("all_shares_protected"),
        "broker_ratelimit_limit": broker_limit,
        "broker_ratelimit_remaining": broker_rem,
        "rpm_governor_mode": rb_live_acct.get("rpm_governor_mode"),
        "rate_limit_tier_mismatch": bool(rb_live_acct.get("rate_limit_tier_mismatch")),
        "dynamic_confidence_sizing_enabled": bool(
            live_exec.get("dynamic_confidence_sizing_enabled")
        ),
        "auto_leverage_high_confidence_enabled": bool(
            live_exec.get("auto_leverage_high_confidence_enabled")
        ),
        "pyramid_tranches_executed_total": int(
            live_exec.get("pyramid_tranches_executed_total")
            or counters.get("pyramid_tranches_executed")
            or 0
        ),
    }

    scoreboard = build_unified_performance_scoreboard(
        m_dir, live_perf=live_summary, paper_perf=paper_perf
    )
    return {
        "schema_version": LIVE_LANE_PERFORMANCE_MANIFEST_SCHEMA,
        "generated_at_utc": now.isoformat(),
        "account": "ALPACA_LIVE1",
        "paper_only": False,
        "live_execution_enabled": bool(live_exec.get("live_execution_enabled") is True),
        "unprotected_shares_count": live_cov.get("unprotected_shares_count"),
        "all_shares_protected": live_cov.get("all_shares_protected"),
        "cash_utilization_pct": cash_util_pct,
        "idle_cash_usd": idle_cash_usd,
        "idle_cash_pct": idle_cash_pct,
        "live_summary": live_summary,
        "fifo_attribution": live_fifo,
        "entry_decision_lifecycle": decision_stats,
        "open_positions": open_positions,
        "promotion_state": live_promo,
        "unified_performance_scoreboard": scoreboard,
    }


def write_live_lane_performance_manifest(
    manifest_dir: Path,
    *,
    live_manifest_dir: Path | None = None,
    output_path: Path | None = None,
    paper_perf: Mapping[str, Any] | None = None,
    now_utc: datetime | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Build and atomically write ``live_lane_performance_manifest.json``."""
    m_dir = Path(manifest_dir)
    payload = build_live_lane_performance_manifest(
        m_dir,
        live_manifest_dir=live_manifest_dir,
        paper_perf=paper_perf,
        now_utc=now_utc,
    )
    target = (
        Path(output_path)
        if output_path is not None
        else m_dir / LIVE_LANE_PERFORMANCE_MANIFEST_FILENAME
    )
    _atomic_write_json(target, payload)
    return target, payload
