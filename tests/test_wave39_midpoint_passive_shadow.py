"""Deterministic offline & -O regression tests for Wave 39D Track-2 Midpoint Passive Shadow."""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import duckdb
import polars as pl
import pytest
from pydantic import ValidationError

from tier0_sota import risk as _risk
from tier0_sota.tv import midpoint_passive_shadow as mps

_NS = 1_000_000_000
_BASE_ALERT_DT = datetime(2026, 7, 2, 13, 35, 0, tzinfo=UTC)
_BASE_ALERT_NS = mps.utc_datetime_to_ns(_BASE_ALERT_DT)
_BASE_NBBO_NS = _BASE_ALERT_NS - 500_000_000  # 500 ms strictly prior to alert


def _make_alert(
    *,
    event_id: str = "ev-t2-001",
    symbol: str = "SMCP",
    track: mps.OpportunityTrack = mps.TRACK_2_SMALL_CAP_EARLY_EXTREME,
    alert_ts_ns: int = _BASE_ALERT_NS,
    nbbo_ts_ns: int = _BASE_NBBO_NS,
    bid: str = "5.10",
    ask: str = "5.14",
    stop_cap_pct: Decimal = _risk.MAX_STOP_LOSS_PCT,
) -> mps.TrackAlertInput:
    return mps.TrackAlertInput(
        event_id=event_id,
        symbol=symbol,
        track=track,
        alert_ts_ns=alert_ts_ns,
        nbbo=mps.CausalNbboQuote(
            symbol=symbol,
            ts_ns=nbbo_ts_ns,
            bid=Decimal(bid),
            ask=Decimal(ask),
        ),
        initial_stop_cap_pct=stop_cap_pct,
    )


def test_track1_passive_blocked_fail_closed_and_config_locks() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))
    t1_alert = _make_alert(
        event_id="ev-t1-rivn",
        symbol="RIVN",
        track=mps.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
        bid="18.37",
        ask="18.38",
    )
    plan = adapter.build_shadow_plan(t1_alert)
    assert plan.status == "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
    assert plan.passive_mode_allowed is False
    assert plan.limit_price is None
    assert plan.stop_price is None
    assert plan.ttl_seconds == 0
    assert plan.exit_mode == "B0"
    assert plan.block_reason is not None and "RIVN" in plan.block_reason
    assert plan.paper_only is True
    assert plan.live_execution_enabled is False
    assert plan.order_eligible is False
    assert plan.semi_auto_confirmed is False
    assert plan.mac_broker_ports == 0

    # Even with post-alert prints far below bid, Track 1 never records a passive fill.
    ev = adapter.evaluate_sip_trades(
        plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 1 * _NS, price=Decimal("18.00"), size=Decimal("500")
            )
        ],
    )
    assert ev.status == "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
    assert ev.strict_through.filled is False
    assert ev.at_or_through.filled is False
    assert ev.queue_priority_fill_delta == 0

    # Default config is opt-out (shadow_opt_in=False) so production defaults stay untouched.
    default_adapter = mps.MidpointPassiveShadowAdapter()
    disabled_plan = default_adapter.build_shadow_plan(_make_alert())
    assert disabled_plan.status == "SHADOW_OPT_IN_DISABLED"
    assert disabled_plan.passive_mode_allowed is False
    assert disabled_plan.limit_price is None

    # Config locks reject Track 1 passive, A1/A2 exits, non-15s TTL, rebates, or live toggles.
    bad_kwargs_list: list[dict[str, Any]] = [
        {"track1_passive_mode_allowed": True},
        {"exit_mode": "A1"},
        {"exit_mode": "A2"},
        {"ttl_seconds": 30},
        {"maker_rebate_assumed": True},
        {"paper_only": False},
        {"live_execution_enabled": True},
        {"order_eligible": True},
        {"semi_auto_confirmed": True},
        {"mac_broker_ports": 4001},
        {"unexpected_extra_field": 1},
    ]
    for bad_kwargs in bad_kwargs_list:
        with pytest.raises(ValidationError):
            mps.MidpointShadowConfig(**bad_kwargs)


def test_track2_rule612_penny_and_subpenny_midpoint_quantization_and_stops() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))

    # 1. >= $1.00 even-cent spread -> exact midpoint
    p_even = adapter.build_shadow_plan(_make_alert(bid="5.10", ask="5.14"))
    assert p_even.status == "TRACK2_SHADOW_PLAN_READY"
    assert p_even.passive_mode_allowed is True
    assert p_even.ttl_seconds == 15
    assert p_even.exit_mode == "B0"
    assert p_even.t1_arm_bps == 10
    assert p_even.t1_lock_bps == 10
    assert p_even.maker_rebate_assumed is False
    assert p_even.limit_price == Decimal("5.12")
    assert p_even.stop_price == _risk.compute_capped_stop_price(Decimal("5.12"), "LONG")
    assert p_even.stop_price == Decimal("5.02")
    assert p_even.limit_price is not None and p_even.stop_price is not None
    assert (p_even.limit_price - p_even.stop_price) / p_even.limit_price <= _risk.MAX_STOP_LOSS_PCT
    assert p_even.effective_rt_cost_bps is not None
    assert p_even.rt_cost_savings_bps is not None
    assert (
        p_even.effective_rt_cost_bps + p_even.rt_cost_savings_bps
        == p_even.aggressive_e0_rt_cost_bps
    )

    # 2. >= $1.00 odd-cent spread -> Reg-NMS Rule-612 ROUND_FLOOR (18.375 -> 18.37)
    p_odd = adapter.build_shadow_plan(_make_alert(bid="18.37", ask="18.38"))
    assert p_odd.limit_price == Decimal("18.37")
    assert p_odd.limit_price == _risk.quantize_rule_612(
        Decimal("18.375"), side="LONG", is_stop=False
    )
    assert p_odd.stop_price == _risk.compute_capped_stop_price(Decimal("18.37"), "LONG")

    # 3. < $1.00 sub-dollar stock ($0.0001 tick, exact midpoint & odd half-tick ROUND_FLOOR)
    p_sub_even = adapter.build_shadow_plan(_make_alert(bid="0.8010", ask="0.8030"))
    assert p_sub_even.limit_price == Decimal("0.8020")
    assert p_sub_even.stop_price == _risk.compute_capped_stop_price(Decimal("0.8020"), "LONG")
    assert p_sub_even.limit_price is not None and p_sub_even.stop_price is not None
    assert (
        p_sub_even.limit_price - p_sub_even.stop_price
    ) / p_sub_even.limit_price <= _risk.MAX_STOP_LOSS_PCT

    p_sub_odd = adapter.build_shadow_plan(_make_alert(bid="0.8010", ask="0.8011"))
    assert p_sub_odd.limit_price == Decimal("0.8010")
    assert p_sub_odd.limit_price == _risk.quantize_rule_612(
        Decimal("0.80105"), side="LONG", is_stop=False
    )
    assert p_sub_odd.stop_price == _risk.compute_capped_stop_price(Decimal("0.8010"), "LONG")


def test_strict_through_vs_at_or_through_and_rivn_subpenny_regression() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))

    # RIVN $18.37/$18.38 regression: Rule-612 ROUND_FLOOR=$18.37 vs sub-penny tape min $18.3701
    # Must remain UNFILLED under BOTH strict_through AND at_or_through!
    rivn_geom_plan = adapter.build_shadow_plan(
        _make_alert(event_id="ev-rivn-geom", symbol="RIVN", bid="18.37", ask="18.38")
    )
    assert rivn_geom_plan.limit_price == Decimal("18.37")
    rivn_ev = adapter.evaluate_sip_trades(
        rivn_geom_plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 2 * _NS, price=Decimal("18.3701"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 6 * _NS, price=Decimal("18.3750"), size=Decimal("200")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("18.3800"), size=Decimal("300")
            ),
        ],
    )
    assert rivn_ev.strict_through.filled is False
    assert rivn_ev.at_or_through.filled is False
    assert rivn_ev.queue_priority_fill_delta == 0
    assert rivn_ev.full_ttl_tape_covered is True
    assert rivn_ev.qualifying_trades_in_ttl == 3

    # Queue-priority illusion case: exact touch at $5.12 without ever printing strictly below $5.12
    plan = adapter.build_shadow_plan(_make_alert(event_id="ev-touch-only", bid="5.10", ask="5.14"))
    assert plan.limit_price == Decimal("5.12")
    touch_only = adapter.evaluate_sip_trades(
        plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 1 * _NS, price=Decimal("5.13"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 3 * _NS, price=Decimal("5.12"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.15"), size=Decimal("100")
            ),
        ],
    )
    assert touch_only.strict_through.filled is False
    assert touch_only.at_or_through.filled is True
    assert touch_only.at_or_through.fill_price == Decimal("5.12")
    assert touch_only.at_or_through.fill_latency_ms == 3000.0
    assert touch_only.queue_priority_fill_delta == 1
    assert touch_only.queue_priority_latency_delta_ms is None

    # Touch at +2s then strict through ($5.09) at +5s: fill_price stays conservatively at $5.12!
    both_ev = adapter.evaluate_sip_trades(
        plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 2 * _NS, price=Decimal("5.12"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 5 * _NS, price=Decimal("5.09"), size=Decimal("200")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 16 * _NS, price=Decimal("5.20"), size=Decimal("100")
            ),
        ],
    )
    assert both_ev.at_or_through.filled is True
    assert both_ev.at_or_through.fill_latency_ms == 2000.0
    assert both_ev.strict_through.filled is True
    assert both_ev.strict_through.fill_latency_ms == 5000.0
    assert both_ev.strict_through.fill_price == Decimal("5.12")
    assert both_ev.strict_through.trigger_trade_price == Decimal("5.09")
    assert both_ev.queue_priority_fill_delta == 0
    assert both_ev.queue_priority_latency_delta_ms == 3000.0
    assert both_ev.post_ttl_trades_ignored == 1


def test_sip_excluded_conditions_and_polars_ingestion() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))
    plan = adapter.build_shadow_plan(_make_alert(event_id="ev-conds", bid="5.10", ask="5.14"))

    df = pl.DataFrame(
        {
            "ts_ns": [
                _BASE_ALERT_NS + 1 * _NS,
                _BASE_ALERT_NS + 2 * _NS,
                _BASE_ALERT_NS + 3 * _NS,
                _BASE_ALERT_NS + 4 * _NS,
                _BASE_ALERT_NS + 5 * _NS,
                _BASE_ALERT_NS + 6 * _NS,
                _BASE_ALERT_NS + 7 * _NS,
                _BASE_ALERT_NS + 15 * _NS,
            ],
            "price": ["5.05", "5.05", "5.05", "5.05", "5.05", "0.00", "5.05", "5.14"],
            "size": ["100", "100", "100", "100", "100", "100", "0", "100"],
            "conditions": [["Z"], ["U"], ["W"], ["4"], ["9"], ["@"], ["@"], ["@"]],
        }
    )
    ev = adapter.evaluate_sip_trades_polars(plan, df)
    assert ev.excluded_condition_trades == 5
    assert ev.invalid_price_or_size_trades == 2
    assert ev.qualifying_trades_in_ttl == 1
    assert ev.strict_through.filled is False
    assert ev.at_or_through.filled is False
    assert ev.full_ttl_tape_covered is True


def test_causality_plus_1ns_pre_alert_post_ttl_and_unsorted_rejection() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))

    # 1. NBBO == alert_ts_ns or +1ns after alert_ts_ns MUST fail closed!
    with pytest.raises(ValidationError, match="Strict causality violation"):
        _make_alert(nbbo_ts_ns=_BASE_ALERT_NS)
    with pytest.raises(ValidationError, match="Strict causality violation"):
        _make_alert(nbbo_ts_ns=_BASE_ALERT_NS + 1)

    plan = adapter.build_shadow_plan(_make_alert(event_id="ev-causal", bid="5.10", ask="5.14"))

    # 2. Pre-alert (-1ns) & exact-alert (0ns) & post-TTL (+15s + 1ns) NEVER fill!
    ev_boundary = adapter.evaluate_sip_trades(
        plan,
        [
            mps.SipTradeEvent(ts_ns=_BASE_ALERT_NS - 1, price=Decimal("5.00"), size=Decimal("100")),
            mps.SipTradeEvent(ts_ns=_BASE_ALERT_NS, price=Decimal("5.00"), size=Decimal("100")),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS + 1, price=Decimal("5.00"), size=Decimal("100")
            ),
        ],
    )
    assert ev_boundary.strict_through.filled is False
    assert ev_boundary.at_or_through.filled is False
    assert ev_boundary.pre_alert_trades_ignored == 2
    assert ev_boundary.post_ttl_trades_ignored == 1

    # 3. With reject_pre_alert_trades=True, pre-alert/equal-ts trade raises ValueError
    with pytest.raises(ValueError, match="Strict causality violation"):
        adapter.evaluate_sip_trades(
            plan,
            [mps.SipTradeEvent(ts_ns=_BASE_ALERT_NS, price=Decimal("5.00"), size=Decimal("100"))],
            reject_pre_alert_trades=True,
        )

    # 4. +1ns strictly after alert_ts_ns IS valid and fills; exact +15s boundary also fills
    ev_plus1ns = adapter.evaluate_sip_trades(
        plan,
        [mps.SipTradeEvent(ts_ns=_BASE_ALERT_NS + 1, price=Decimal("5.11"), size=Decimal("100"))],
    )
    assert ev_plus1ns.strict_through.filled is True
    assert ev_plus1ns.strict_through.fill_ts_ns == _BASE_ALERT_NS + 1

    ev_exact_ttl = adapter.evaluate_sip_trades(
        plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.11"), size=Decimal("100")
            )
        ],
    )
    assert ev_exact_ttl.strict_through.filled is True
    assert ev_exact_ttl.strict_through.fill_latency_ms == 15000.0

    # 5. Unsorted trade timestamps or pre-alert tape_end_ts_ns fail closed
    with pytest.raises(ValueError, match="non-decreasing"):
        adapter.evaluate_sip_trades(
            plan,
            [
                mps.SipTradeEvent(
                    ts_ns=_BASE_ALERT_NS + 5 * _NS, price=Decimal("5.13"), size=Decimal("10")
                ),
                mps.SipTradeEvent(
                    ts_ns=_BASE_ALERT_NS + 4 * _NS, price=Decimal("5.11"), size=Decimal("10")
                ),
            ],
        )
    with pytest.raises(ValueError, match="cannot precede alert_ts_ns"):
        adapter.evaluate_sip_trades(plan, [], tape_end_ts_ns=_BASE_ALERT_NS - 1)


def test_polars_adverse_selection_and_queue_illusion_summary() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))

    # Track 1 blocked
    ev_t1 = adapter.evaluate_sip_trades(
        adapter.build_shadow_plan(
            _make_alert(
                event_id="b-t1",
                symbol="RIVN",
                track=mps.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                bid="18.37",
                ask="18.38",
            )
        ),
        [],
        e0_baseline_net_bps=647.99,
        e0_baseline_classification="TRUE_EARLY_META_TREND",
    )

    # Track 2 filled strict_through
    p_s = adapter.build_shadow_plan(_make_alert(event_id="b-t2-strict", bid="5.10", ask="5.14"))
    ev_s = adapter.evaluate_sip_trades(
        p_s,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 2 * _NS, price=Decimal("5.11"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.20"), size=Decimal("100")
            ),
        ],
        e0_baseline_net_bps=-10.0,
        e0_baseline_classification="FALSE_ALARM_NOISE",
        strict_realized_net_bps=8.0,
        touch_realized_net_bps=8.0,
    )

    # Track 2 touch-only (queue priority illusion!)
    p_t = adapter.build_shadow_plan(_make_alert(event_id="b-t2-touch", bid="5.10", ask="5.14"))
    ev_t = adapter.evaluate_sip_trades(
        p_t,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 4 * _NS, price=Decimal("5.12"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.30"), size=Decimal("100")
            ),
        ],
        e0_baseline_net_bps=20.0,
        e0_baseline_classification="TRUE_EARLY_META_TREND",
        strict_realized_net_bps=None,
        touch_realized_net_bps=32.0,
    )

    # Track 2 completely unfilled runner
    p_u = adapter.build_shadow_plan(_make_alert(event_id="b-t2-unfilled", bid="5.10", ask="5.14"))
    ev_u = adapter.evaluate_sip_trades(
        p_u,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.35"), size=Decimal("100")
            )
        ],
        e0_baseline_net_bps=40.0,
        e0_baseline_classification="TRUE_EARLY_META_TREND",
    )

    summary = mps.summarize_shadow_batch_polars([ev_t1, ev_s, ev_t, ev_u])
    assert summary.total_events == 4
    assert summary.track1_blocked_n == 1
    assert summary.track2_evaluated_n == 3
    assert summary.strict_through_filled_n == 1
    assert summary.at_or_through_filled_n == 2
    assert summary.strict_through_fill_rate == pytest.approx(1 / 3, abs=1e-4)
    assert summary.at_or_through_fill_rate == pytest.approx(2 / 3, abs=1e-4)
    assert summary.queue_priority_fill_rate_illusion == pytest.approx(1 / 3, abs=1e-4)
    assert summary.strict_filled_e0_mean_net_bps == -10.0
    assert summary.strict_unfilled_e0_mean_net_bps == 30.0
    assert summary.strict_adverse_selection_gap_b0_bps == -40.0
    assert summary.strict_unfilled_true_early_missed_n == 2
    assert summary.at_or_through_unfilled_true_early_missed_n == 1
    assert summary.queue_priority_realized_net_bps_illusion == 12.0  # mean(8,32)=20 vs 8


def test_sealed_holdout_utc_and_america_new_york_boundaries() -> None:
    # Pre-wall last second (UTC 2026-10-01, ET 2026-10-01 19:59:59) -> ALLOWED
    pre_ok = datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC)
    assert mps.is_in_sealed_holdout(pre_ok) is False
    mps.validate_not_in_sealed_holdout(pre_ok)

    # Holdout start UTC (UTC 2026-10-02, ET 2026-10-01 20:00:00) -> BLOCKED
    ho_utc = datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC)
    assert mps.is_in_sealed_holdout(ho_utc) is True
    with pytest.raises(ValueError, match="Sealed holdout firewall violation"):
        mps.validate_not_in_sealed_holdout(ho_utc)

    # Holdout end ET boundary (UTC 2026-10-16 03:59:59 == ET 2026-10-15 23:59:59 EDT) -> BLOCKED
    ho_et = datetime(2026, 10, 16, 3, 59, 59, tzinfo=UTC)
    assert mps.is_in_sealed_holdout(ho_et) is True
    with pytest.raises(ValueError, match="Sealed holdout firewall violation"):
        _make_alert(
            alert_ts_ns=mps.utc_datetime_to_ns(ho_et),
            nbbo_ts_ns=mps.utc_datetime_to_ns(ho_et) - _NS,
        )

    # Post-holdout first second in UTC & ET (2026-10-16 04:00:00Z == ET 2026-10-16 00:00:00) -> OK
    post_ok = datetime(2026, 10, 16, 4, 0, 0, tzinfo=UTC)
    assert mps.is_in_sealed_holdout(post_ok) is False

    # Naive datetime fails closed
    with pytest.raises(ValueError, match="timezone-aware"):
        mps.is_in_sealed_holdout(datetime(2026, 7, 2, 13, 35, 0))


def test_duckdb_lockdown_sql_check_constraints_and_polars_roundtrip(tmp_path: Path) -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))
    db_file = tmp_path / "w39_shadow.duckdb"

    ev_t1 = adapter.evaluate_sip_trades(
        adapter.build_shadow_plan(
            _make_alert(
                event_id="db-t1",
                symbol="NVDA",
                track=mps.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                bid="120.00",
                ask="120.05",
            )
        ),
        [],
    )
    ev_t2 = adapter.evaluate_sip_trades(
        adapter.build_shadow_plan(
            _make_alert(event_id="db-t2", symbol="SMCP", bid="5.10", ask="5.14")
        ),
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 1 * _NS, price=Decimal("5.11"), size=Decimal("200")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.20"), size=Decimal("100")
            ),
        ],
    )

    with mps.MidpointShadowTelemetryStore(db_file) as store:
        # 1. Verify _DUCKDB_SESSION_LOCKDOWN is enforced (cannot unlock config or read host files)
        with pytest.raises(duckdb.InvalidInputException):
            store.connection.execute("SET enable_external_access = true")
        with pytest.raises(duckdb.PermissionException):
            store.connection.execute("SELECT * FROM read_csv_auto('/etc/hosts')")

        # 2. Record both Track 1 blocked & Track 2 evaluated rows and roundtrip via Polars
        store.record(ev_t1)
        store.record(ev_t2)
        out_df = store.read_as_polars()
        assert out_df.height == 2
        t2_row = out_df.filter(pl.col("event_id") == "db-t2").to_dicts()[0]
        assert t2_row["strict_through_filled"] is True
        assert t2_row["at_or_through_filled"] is True
        assert t2_row["exit_mode"] == "B0"
        assert t2_row["paper_only"] is True
        assert t2_row["live_execution_enabled"] is False
        assert t2_row["order_eligible"] is False
        assert t2_row["semi_auto_confirmed"] is False
        assert t2_row["mac_broker_ports"] == 0
        assert t2_row["risk_kernel_sha256"] == mps.EXPECTED_RISK_KERNEL_SHA256

        # 3. Direct raw SQL mutations attempting to breach EVERY safety/holdout CHECK MUST fail!
        base_vals: dict[str, Any] = {
            "event_id": "sql-base",
            "schema_version": mps.SCHEMA_VERSION,
            "symbol": "SMCP",
            "side": "LONG",
            "track": mps.TRACK_2_SMALL_CAP_EARLY_EXTREME,
            "status": "TRACK2_SHADOW_EVALUATED",
            "passive_mode_allowed": True,
            "policy_id": "E2_MID_15S_B0",
            "exit_mode": "B0",
            "ttl_seconds": 15,
            "maker_rebate_assumed": False,
            "alert_ts_ns": _BASE_ALERT_NS,
            "alert_ts_utc": _BASE_ALERT_DT,
            "nbbo_ts_ns": _BASE_NBBO_NS,
            "nbbo_bid": "5.10",
            "nbbo_ask": "5.14",
            "nbbo_spread_bps": 78.125,
            "limit_price": "5.12",
            "stop_price": "5.02",
            "entry_improvement_vs_ask_bps": 39.0625,
            "effective_rt_cost_bps": 43.0625,
            "aggressive_e0_rt_cost_bps": 82.125,
            "strict_through_filled": False,
            "strict_fill_ts_ns": None,
            "strict_fill_ts_utc": None,
            "strict_fill_latency_ms": None,
            "at_or_through_filled": False,
            "touch_fill_ts_ns": None,
            "touch_fill_ts_utc": None,
            "touch_fill_latency_ms": None,
            "queue_priority_fill_delta": 0,
            "queue_priority_latency_delta_ms": None,
            "tape_coverage_sec": 15.0,
            "full_ttl_tape_covered": True,
            "qualifying_trades_in_ttl": 1,
            "excluded_condition_trades": 0,
            "invalid_price_or_size_trades": 0,
            "pre_alert_trades_ignored": 0,
            "post_ttl_trades_ignored": 0,
            "e0_baseline_net_bps": None,
            "e0_baseline_classification": None,
            "strict_realized_net_bps": None,
            "touch_realized_net_bps": None,
            "block_reason": None,
            "paper_only": True,
            "live_execution_enabled": False,
            "order_eligible": False,
            "semi_auto_confirmed": False,
            "mac_broker_ports": 0,
            "risk_kernel_sha256": mps.EXPECTED_RISK_KERNEL_SHA256,
        }
        cols = list(base_vals.keys())
        insert_sql = """
            INSERT INTO w39_midpoint_passive_shadow_telemetry (
                event_id, schema_version, symbol, side, track, status, passive_mode_allowed,
                policy_id, exit_mode, ttl_seconds, maker_rebate_assumed, alert_ts_ns,
                alert_ts_utc, nbbo_ts_ns, nbbo_bid, nbbo_ask, nbbo_spread_bps, limit_price,
                stop_price, entry_improvement_vs_ask_bps, effective_rt_cost_bps,
                aggressive_e0_rt_cost_bps, strict_through_filled, strict_fill_ts_ns,
                strict_fill_ts_utc, strict_fill_latency_ms, at_or_through_filled,
                touch_fill_ts_ns, touch_fill_ts_utc, touch_fill_latency_ms,
                queue_priority_fill_delta, queue_priority_latency_delta_ms, tape_coverage_sec,
                full_ttl_tape_covered, qualifying_trades_in_ttl, excluded_condition_trades,
                invalid_price_or_size_trades, pre_alert_trades_ignored, post_ttl_trades_ignored,
                e0_baseline_net_bps, e0_baseline_classification, strict_realized_net_bps,
                touch_realized_net_bps, block_reason, paper_only, live_execution_enabled,
                order_eligible, semi_auto_confirmed, mac_broker_ports, risk_kernel_sha256
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """
        violations: list[tuple[str, dict[str, Any]]] = [
            ("paper_only_false", {"paper_only": False}),
            ("live_exec_true", {"live_execution_enabled": True}),
            ("order_eligible_true", {"order_eligible": True}),
            ("semi_auto_true", {"semi_auto_confirmed": True}),
            ("broker_port_nonzero", {"mac_broker_ports": 4001}),
            ("exit_mode_a2", {"exit_mode": "A2"}),
            ("maker_rebate_true", {"maker_rebate_assumed": True}),
            ("risk_sha_tamper", {"risk_kernel_sha256": "0" * 64}),
            ("nbbo_not_causal", {"nbbo_ts_ns": _BASE_ALERT_NS}),
            (
                "track1_passive_allowed",
                {
                    "track": mps.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
                    "status": "TRACK2_SHADOW_EVALUATED",
                    "passive_mode_allowed": True,
                },
            ),
            (
                "holdout_utc",
                {
                    "alert_ts_utc": datetime(2026, 10, 2, 0, 0, 0, tzinfo=UTC),
                },
            ),
            (
                "holdout_et",
                {
                    "alert_ts_utc": datetime(2026, 10, 16, 3, 59, 59, tzinfo=UTC),
                },
            ),
        ]
        for tag, overrides in violations:
            row = dict(base_vals)
            row["event_id"] = f"viol-{tag}"
            row.update(overrides)
            with pytest.raises(duckdb.ConstraintException):
                store.connection.execute(insert_sql, [row[c] for c in cols])


def test_risk_kernel_sha256_tamper_block_and_zero_asserts_in_src(tmp_path: Path) -> None:
    assert mps.verify_risk_kernel_sha256() == mps.EXPECTED_RISK_KERNEL_SHA256

    tampered = tmp_path / "risk.py"
    tampered.write_bytes(Path(_risk.__file__).read_bytes() + b"\n# tamper\n")

    with pytest.raises(RuntimeError, match="SHA-256 tamper detected"):
        mps.verify_risk_kernel_sha256(tampered)
    with pytest.raises(RuntimeError, match="SHA-256 tamper detected"):
        mps.MidpointPassiveShadowAdapter(risk_path=tampered)
    with pytest.raises(RuntimeError, match="SHA-256 tamper detected"):
        mps.MidpointShadowTelemetryStore(":memory:", risk_path=tampered)

    # Zero ast.Assert statements inside src/tier0_sota/tv/midpoint_passive_shadow.py (-O safe!)
    src_path = Path(mps.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_nodes == [], f"Found forbidden assert statements in {src_path}: {assert_nodes}"


def test_pandera_polars_schema_validation_fail_closed() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))
    plan = adapter.build_shadow_plan(_make_alert(event_id="ev-pa", bid="5.10", ask="5.14"))

    # Missing required column -> Pandera SchemaError wrapped as ValueError
    with pytest.raises(ValueError, match="Pandera SIP trades DataFrame schema validation failed"):
        adapter.evaluate_sip_trades_polars(
            plan,
            pl.DataFrame({"ts_ns": [_BASE_ALERT_NS + _NS], "price": [5.11]}),
        )

    # Null price -> Pandera nullable=False rejection
    with pytest.raises(ValueError, match="Pandera SIP trades DataFrame schema validation failed"):
        adapter.evaluate_sip_trades_polars(
            plan,
            pl.DataFrame({"ts_ns": [_BASE_ALERT_NS + _NS], "price": [None], "size": [100]}),
        )

    # Non-positive ts_ns -> Pandera Check.gt(0) rejection
    with pytest.raises(ValueError, match="Pandera SIP trades DataFrame schema validation failed"):
        adapter.evaluate_sip_trades_polars(
            plan,
            pl.DataFrame({"ts_ns": [0], "price": [5.11], "size": [100]}),
        )


def test_hftbacktest_rust_queue_latency_and_subpenny_reconciliation() -> None:
    adapter = mps.MidpointPassiveShadowAdapter(mps.MidpointShadowConfig(shadow_opt_in=True))

    # 1. Track 1 blocked & opt-in disabled NEVER submit or fill in Rust hftbacktest
    t1_plan = adapter.build_shadow_plan(
        _make_alert(
            event_id="hft-t1",
            symbol="RIVN",
            track=mps.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            bid="18.37",
            ask="18.38",
        )
    )
    t1_res = adapter.evaluate_sip_trades_hftbacktest(
        t1_plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + _NS, price=Decimal("18.00"), size=Decimal("500")
            )
        ],
    )
    assert t1_res.engine == "hftbacktest"
    assert t1_res.status == "TRACK1_AGGRESSIVE_ONLY_PASSIVE_BLOCKED"
    assert t1_res.order_submitted is False
    assert t1_res.filled is False
    assert t1_res.events_replayed == 0
    assert t1_res.paper_only is True
    assert t1_res.order_eligible is False

    disabled_plan = mps.MidpointPassiveShadowAdapter().build_shadow_plan(
        _make_alert(event_id="hft-disabled", bid="5.10", ask="5.14")
    )
    dis_res = adapter.evaluate_sip_trades_hftbacktest(disabled_plan, [])
    assert dis_res.status == "SHADOW_OPT_IN_DISABLED"
    assert dis_res.order_submitted is False
    assert dis_res.filled is False

    # 2. RIVN sub-penny 18.3701 AND 5-decimal 18.37001 MUST NOT alias onto limit 18.37
    rivn_plan = adapter.build_shadow_plan(
        _make_alert(event_id="hft-rivn-sub", symbol="RIVN", bid="18.37", ask="18.38")
    )
    rivn_res = adapter.evaluate_sip_trades_hftbacktest(
        rivn_plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 2 * _NS, price=Decimal("18.3701"), size=Decimal("500")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 4 * _NS, price=Decimal("18.37001"), size=Decimal("500")
            ),
        ],
    )
    assert rivn_res.filled is False
    assert rivn_res.reconciles_with_strict_through is True
    assert rivn_res.reconciles_with_at_or_through is True
    assert rivn_res.tick_size == mps.HFTBACKTEST_SUBPENNY_TICK_SIZE

    # 3. Odd-cent bid touch (limit=18.37 == bid, initial_bid_qty=100 ahead):
    #    100-share print is blocked by queue ahead (RiskAdverseQueueModel); 200-share print fills!
    touch_blocked = adapter.evaluate_sip_trades_hftbacktest(
        rivn_plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 3 * _NS, price=Decimal("18.37"), size=Decimal("100")
            )
        ],
        queue_model="risk_adverse",
        initial_bid_qty=100.0,
        order_qty=100.0,
    )
    assert touch_blocked.filled is False
    assert touch_blocked.reconciles_with_strict_through is True
    assert touch_blocked.reconciles_with_at_or_through is False
    assert touch_blocked.divergence_reason == "HFTBACKTEST_QUEUE_AHEAD_BLOCKED_TOUCH"

    touch_consumed = adapter.evaluate_sip_trades_hftbacktest(
        rivn_plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 3 * _NS, price=Decimal("18.37"), size=Decimal("200")
            )
        ],
        queue_model="risk_adverse",
        initial_bid_qty=100.0,
        order_qty=100.0,
    )
    assert touch_consumed.filled is True
    assert touch_consumed.exec_qty == 100.0
    assert touch_consumed.fill_price == Decimal("18.37")
    assert touch_consumed.fill_latency_ms == 3000.0
    assert touch_consumed.reconciles_with_strict_through is False
    assert touch_consumed.reconciles_with_at_or_through is True
    assert touch_consumed.divergence_reason == "HFTBACKTEST_QUEUE_CONSUMED_AT_TOUCH"

    # 4. Strict-through fill via Polars DataFrame across queue models & exact +15s TTL boundary
    t2_plan = adapter.build_shadow_plan(_make_alert(event_id="hft-t2", bid="5.10", ask="5.14"))
    df_through = pl.DataFrame(
        {
            "ts_ns": [_BASE_ALERT_NS + 15 * _NS],
            "price": ["5.11"],
            "size": ["100"],
            "conditions": [["@"]],
        }
    )
    queue_models: tuple[mps.HftBacktestQueueModel, ...] = ("risk_adverse", "power_prob", "log_prob")
    for qm in queue_models:
        res = adapter.evaluate_sip_trades_hftbacktest(
            t2_plan,
            df_through,
            queue_model=qm,
            use_intp_order_latency=(qm == "risk_adverse"),
        )
        assert res.filled is True
        assert res.exec_qty == 100.0
        assert res.fill_ratio == 1.0
        assert res.fill_price == Decimal("5.12")
        assert res.fill_latency_ms == 15000.0
        assert res.reconciles_with_strict_through is True
        assert res.reconciles_with_at_or_through is True
        assert res.divergence_reason is None
        assert res.hftbacktest_version != "unknown"

    # 5. Latency physics: trade at +50us arrives BEFORE 100us order entry latency -> unfilled!
    too_early = adapter.evaluate_sip_trades_hftbacktest(
        t2_plan,
        [
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 50_000, price=Decimal("5.11"), size=Decimal("100")
            ),
            mps.SipTradeEvent(
                ts_ns=_BASE_ALERT_NS + 15 * _NS, price=Decimal("5.20"), size=Decimal("100")
            ),
        ],
        order_entry_latency_ns=100_000,
        order_resp_latency_ns=100_000,
    )
    assert too_early.filled is False
    assert too_early.baseline_evaluation.strict_through.filled is True
    assert too_early.divergence_reason == "HFTBACKTEST_LATENCY_OR_QUEUE_MISSED_THROUGH"

    # 6. Zero maker rebate lock & invalid params fail closed
    with pytest.raises(ValueError, match="Zero maker rebate lock violated"):
        adapter.evaluate_sip_trades_hftbacktest(t2_plan, [], maker_fee_rate=-0.0001)
    with pytest.raises(ValueError, match="Unsupported hftbacktest queue_model"):
        adapter.evaluate_sip_trades_hftbacktest(
            t2_plan,
            [],
            queue_model=cast(Any, "custom_fake"),
        )


def test_adr0026_cold_import_stays_free_of_hftbacktest_and_pandera() -> None:
    """ADR-0026: importing midpoint_passive_shadow must not eagerly load hftbacktest or pandera."""
    code = (
        "import sys; "
        "import tier0_sota.tv.midpoint_passive_shadow; "
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('hftbacktest', 'pandera')); "
        "print(','.join(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""
