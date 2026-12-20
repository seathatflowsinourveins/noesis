"""M4 integration tests: LiveMTFSyncBuffer -> Guard lossless trailing, auto-leverage & TV/MCP."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
from alpaca.common.exceptions import APIError
from alpaca.data.enums import DataFeed
from tests.alpaca_sim import MOVER_ADMISSION_EVIDENCE
from tests.tv_pack_fixtures import refresh_with_payload, scan_json

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import nautilus_mcp_server as mcp_srv  # noqa: E402

from tier0_sota import conviction, discovery  # noqa: E402
from tier0_sota.live import execution, paper_farm  # noqa: E402
from tier0_sota.tv import tickets as tv_tix  # noqa: E402

EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"


def _make_fake_broker(
    *,
    account_id: str = "00000000-0000-4000-8000-000000000001",
    positions: list[Any] | None = None,
    open_orders: list[Any] | None = None,
    etb_symbols: set[str] | None = None,
    clock_open: bool = True,
) -> Any:
    pos_list = list(positions or [])
    ord_list = list(open_orders or [])
    etb_set = {s.upper() for s in (etb_symbols or set())}
    submitted: list[Any] = []
    canceled: list[str] = []

    class _Broker:
        def __init__(self) -> None:
            self.positions = pos_list
            self.open_orders = ord_list
            self.submitted_requests = submitted
            self.canceled_ids = canceled
            self._orders_by_id: dict[str, Any] = {}
            self._orders_by_cid: dict[str, Any] = {}

        def get_account(self) -> Any:
            return SimpleNamespace(
                id=uuid.UUID(account_id),
                status="ACTIVE",
                trading_blocked=False,
                account_blocked=False,
                transfers_blocked=False,
                equity="100000",
                last_equity="100000",
                cash="100000",
                buying_power="400000",
                daytrading_buying_power="400000",
                regt_buying_power="200000",
                initial_margin="0",
                maintenance_margin="0",
                multiplier="4",
                pattern_day_trader=True,
                shorting_enabled=True,
            )

        def get_all_positions(self) -> list[Any]:
            return list(self.positions)

        def get_open_position(self, symbol: str) -> Any:
            sym = symbol.strip().upper()
            for p in self.positions:
                if str(getattr(p, "symbol", "")).strip().upper() == sym:
                    return p
            raise KeyError(sym)

        def get_orders(self, *_args: Any, **_kwargs: Any) -> list[Any]:
            return list(self.open_orders)

        def get_order_by_id(self, oid: str, *_args: Any, **_kwargs: Any) -> Any:
            if str(oid) in self._orders_by_id:
                return self._orders_by_id[str(oid)]
            for o in self.open_orders:
                if str(getattr(o, "id", "")) == str(oid):
                    return o
            return SimpleNamespace(
                id=str(oid),
                status=SimpleNamespace(value="filled"),
                filled_qty="10",
                filled_avg_price="100.00",
            )

        def get_order_by_client_id(self, cid: str) -> Any:
            if str(cid) in self._orders_by_cid:
                return self._orders_by_cid[str(cid)]
            err = APIError(json.dumps({"code": 40410000, "message": "not found"}))
            err._http_error = SimpleNamespace(response=SimpleNamespace(status_code=404))
            raise err

        def get_clock(self) -> Any:
            return SimpleNamespace(is_open=clock_open)

        def get_asset(self, symbol: str) -> Any:
            sym = symbol.strip().upper()
            return SimpleNamespace(
                symbol=sym,
                tradable=True,
                shortable=sym in etb_set,
                easy_to_borrow=sym in etb_set,
                marginable=sym not in {"SOXL", "SOXS", "SQQQ", "TQQQ"},
                attributes=["overnight_tradable"],
                maintenance_margin_requirement="0.25",
            )

        def submit_order(self, req: Any) -> Any:
            submitted.append(req)
            oid = f"ord-{len(submitted)}"
            side_val = str(getattr(getattr(req, "side", None), "value", "buy")).lower()
            cid = str(getattr(req, "client_order_id", "") or oid)
            stop_loss = getattr(req, "stop_loss", None)
            legs: list[Any] = []
            if stop_loss is not None and getattr(stop_loss, "stop_price", None) is not None:
                child = SimpleNamespace(
                    id=f"child-{oid}",
                    symbol=getattr(req, "symbol", ""),
                    side=SimpleNamespace(value="sell" if side_val == "buy" else "buy"),
                    order_type=SimpleNamespace(value="stop"),
                    time_in_force=SimpleNamespace(value="gtc"),
                    qty=str(getattr(req, "qty", "1")),
                    remaining_qty=str(getattr(req, "qty", "1")),
                    stop_price=str(stop_loss.stop_price),
                    status=SimpleNamespace(value="new"),
                    replaced_by=None,
                    filled_qty="0",
                )
                legs.append(child)
                self.open_orders.append(child)
            st = "filled" if getattr(req, "time_in_force", None) is not None else "accepted"
            fill_px = str(
                getattr(req, "limit_price", None) or getattr(req, "stop_price", None) or "100.00"
            )
            now_fill = datetime.now(UTC)
            ord_obj = SimpleNamespace(
                id=oid,
                client_order_id=cid,
                symbol=getattr(req, "symbol", ""),
                side=SimpleNamespace(value=side_val),
                order_type=SimpleNamespace(
                    value="stop" if getattr(req, "stop_price", None) is not None else "limit"
                ),
                qty=str(getattr(req, "qty", "1")),
                filled_qty=str(getattr(req, "qty", "1")) if st == "filled" else "0",
                filled_avg_price=fill_px,
                stop_price=(
                    str(getattr(req, "stop_price", ""))
                    if getattr(req, "stop_price", None) is not None
                    else None
                ),
                status=SimpleNamespace(value=st),
                legs=legs,
                replaced_by=None,
                submitted_at=now_fill,
                filled_at=now_fill - timedelta(seconds=30),
            )
            if getattr(req, "stop_price", None) is not None:
                ord_obj.status = SimpleNamespace(value="new")
                self.open_orders.append(ord_obj)
            elif legs and st == "filled":
                # The OTO parent filled and its child reserves the entire position.
                qty = Decimal(ord_obj.filled_qty)
                self.positions.append(
                    SimpleNamespace(
                        symbol=ord_obj.symbol,
                        side="short" if side_val == "sell" else "long",
                        qty=str(-qty if side_val == "sell" else qty),
                        qty_available="0",
                        avg_entry_price=fill_px,
                        current_price=fill_px,
                    )
                )
            self._orders_by_id[oid] = ord_obj
            self._orders_by_cid[cid] = ord_obj
            return ord_obj

        def cancel_order_by_id(self, oid: str) -> None:
            canceled.append(str(oid))
            self.open_orders = [
                o for o in self.open_orders if str(getattr(o, "id", "")) != str(oid)
            ]

    return _Broker()


def _make_farm(
    root: Path, *, broker: Any | None = None
) -> tuple[paper_farm.PaperFarmCoordinator, Any]:
    br = broker or _make_fake_broker(etb_symbols={"MRNA", "NVDA", "SLGL"})
    root.mkdir(parents=True, exist_ok=True)
    (root / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration.v1",
                "generated_at_utc": "2026-10-15T14:30:00Z",
                "recalibration_required": False,
                "entries_allowed": True,
                "max_live_slippage_bps": 25.0,
            }
        ),
        encoding="utf-8",
    )
    farm = paper_farm.PaperFarmCoordinator(
        root,
        alpaca_clients={
            acct: (
                br
                if acct == "ALPACA_PA1"
                else _make_fake_broker(account_id=f"00000000-0000-4000-8000-{idx:012d}")
            )
            for idx, acct in enumerate(paper_farm.ALPACA_LANE_PROFILES, start=2)
        },
    )
    for acct, lane in farm.lanes.items():
        if acct == "ALPACA_PA1":
            lane.margin_snapshot = conviction.BrokerMarginSnapshot(
                equity_usd=Decimal("100000"),
                buying_power_usd=Decimal("400000"),
                effective_buying_power_usd=Decimal("400000"),
                regt_buying_power_usd=Decimal("200000"),
                initial_margin_usd=Decimal("0"),
                maintenance_margin_usd=Decimal("0"),
                multiplier=Decimal("4"),
                intraday_margin_active=True,
            )
    return farm, br


def _populate_buffer_for_spike(
    buf: execution.LiveMTFSyncBuffer,
    *,
    symbol: str,
    base_dt: datetime,
    base_px: float,
    spike_px: float,
) -> int:
    # Emit 25 quiet 1s trades, then a strong 1s/5s/1m volume + price impulse.
    last_ns = 0
    for i in range(25):
        ts = datetime.fromtimestamp(base_dt.timestamp() + i, tz=UTC)
        px = base_px + (i * 0.002 if base_px >= 1.0 else i * 0.0002)
        buf.on_trade(
            SimpleNamespace(symbol=symbol, price=px, size=100, timestamp=ts),
            feed=DataFeed.SIP,
        )
        last_ns = int(ts.timestamp() * 1_000_000_000)
    for j in range(5):
        ts = datetime.fromtimestamp(base_dt.timestamp() + 25 + j, tz=UTC)
        px = spike_px + (j * 0.05 if spike_px >= 1.0 else j * 0.02)
        buf.on_trade(
            SimpleNamespace(symbol=symbol, price=px, size=5000, timestamp=ts),
            feed=DataFeed.SIP,
        )
        last_ns = int(ts.timestamp() * 1_000_000_000)
    buf.on_quote(
        SimpleNamespace(
            symbol=symbol,
            bid_price=round(spike_px * 0.9995, 4),
            ask_price=round(spike_px * 1.0005, 4),
            timestamp=datetime.fromtimestamp(last_ns / 1_000_000_000, tz=UTC),
        ),
        feed=DataFeed.SIP,
    )
    return last_ns


def test_m4_risk_kernel_sha256_preserved() -> None:
    """Immutable risk.py SHA-256 digest stays byte-identical after M4 changes."""
    import hashlib

    actual = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert actual == EXPECTED_RISK_SHA256


def test_evaluate_live_mtf_early_second_signals_bridges_buffer_to_auto_leverage() -> None:
    """LiveMTFSyncBuffer -> detect_early_second_breaking_points -> AutoLeverageDecision."""
    prewall_dt = datetime(2026, 8, 19, 13, 35, 0, tzinfo=UTC)
    buf = execution.LiveMTFSyncBuffer(max_bars_per_interval=120)
    mrna_ns = _populate_buffer_for_spike(
        buf, symbol="MRNA", base_dt=prewall_dt, base_px=150.0, spike_px=154.5
    )
    slgl_ns = _populate_buffer_for_spike(
        buf, symbol="SLGL", base_dt=prewall_dt, base_px=0.90, spike_px=1.08
    )
    as_of_ns = max(mrna_ns, slgl_ns) + 1_000_000_000

    mrna_fund = conviction.FundamentalQualityProfile(
        float_shares=Decimal("380000000"),
        shares_outstanding=Decimal("399235889"),
        market_cap_usd=Decimal("58000000000"),
        short_interest_ratio=Decimal("0.04"),
        sec_pit_filings_count=12,
        sec_accepted_ns=as_of_ns - 86_400_000_000_000,
        known_from_date="2026-08-18",
        as_of_date="2026-08-19",
        as_of_ns=as_of_ns,
        dilution_risk_flag=False,
        fundamental_quality_score=Decimal("94.00"),
    )
    mrna_liq = conviction.LiquidityQualityProfile(
        dollar_vol_20d_usd=Decimal("850000000"),
        spread_bps=Decimal("3.0"),
        l1_depth_usd=Decimal("250000"),
        liquidity_quality_score=Decimal("96.00"),
    )
    slgl_fund = conviction.FundamentalQualityProfile(
        float_shares=Decimal("1800000"),
        shares_outstanding=Decimal("2786158"),
        market_cap_usd=Decimal("12000000"),
        short_interest_ratio=Decimal("0.18"),
        sec_pit_filings_count=2,
        sec_accepted_ns=as_of_ns - 86_400_000_000_000,
        known_from_date="2026-08-18",
        as_of_date="2026-08-19",
        as_of_ns=as_of_ns,
        dilution_risk_flag=True,
        fundamental_quality_score=Decimal("22.00"),
    )
    slgl_liq = conviction.LiquidityQualityProfile(
        dollar_vol_20d_usd=Decimal("1200000"),
        spread_bps=Decimal("45.0"),
        l1_depth_usd=Decimal("4000"),
        liquidity_quality_score=Decimal("28.00"),
    )

    res = execution.evaluate_live_mtf_early_second_signals(
        buf,
        symbols=["MRNA", "SLGL"],
        as_of_ns=as_of_ns,
        enforce_prewall=True,
        fundamental_quality_by_symbol={"MRNA": mrna_fund, "SLGL": slgl_fund},
        liquidity_quality_by_symbol={"MRNA": mrna_liq, "SLGL": slgl_liq},
        session_count_by_symbol={"MRNA": 500, "SLGL": 40},
        equity_usd=Decimal("100000"),
    )
    assert set(res.keys()) == {"MRNA", "SLGL"}
    mrna_dec: conviction.MaxAutoLeverageDecision = res["MRNA"]["decision"]
    slgl_dec: conviction.MaxAutoLeverageDecision = res["SLGL"]["decision"]
    assert res["MRNA"]["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert mrna_dec.initial_tranche_leverage <= Decimal("1.00")
    assert mrna_dec.max_permitted_leverage > slgl_dec.max_permitted_leverage
    assert slgl_dec.tier == "SCARCE_OR_LOW_CONFIDENCE"
    assert slgl_dec.max_permitted_leverage <= Decimal("0.50")

    # Post-wall live WS ticks must fail-closed under enforce_prewall=True and succeed with False.
    live_buf = execution.LiveMTFSyncBuffer(max_bars_per_interval=120)
    live_dt = datetime(2026, 12, 7, 14, 35, 0, tzinfo=UTC)
    live_ns = _populate_buffer_for_spike(
        live_buf, symbol="MRNA", base_dt=live_dt, base_px=160.0, spike_px=164.0
    )
    with pytest.raises(discovery.PreWallViolationError):
        execution.evaluate_live_mtf_early_second_signals(
            live_buf,
            symbols=["MRNA"],
            as_of_ns=live_ns + 1_000_000_000,
            enforce_prewall=True,
        )
    live_res = execution.evaluate_live_mtf_early_second_signals(
        live_buf,
        symbols=["MRNA"],
        as_of_ns=live_ns + 1_000_000_000,
        enforce_prewall=False,
    )
    assert "MRNA" in live_res
    assert live_res["MRNA"]["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"


def test_guard_lossless_trailing_4_session_stops_and_snapshot_serialization(
    tmp_path: Path,
) -> None:
    """Guard serializes 4_TIER_LOSSLESS_PROGRESSIVE, MTF stage, and 4-session stop profiles."""
    farm, broker = _make_farm(tmp_path)
    lane = farm.lanes["ALPACA_PA1"]
    opp_dec = conviction.resolve_quality_confidence_auto_leverage(
        conviction.ConvictionSignalInput(
            symbol="MRNA",
            as_of_ns=1787148000000000000,
            research_conviction_score=Decimal("90.00"),
            side="LONG",
            macro_regime=1,
            session="RTH",
            natr_pct=Decimal("0.015"),
            entry_price=Decimal("150.00"),
            equity_usd=Decimal("100000"),
            realized_vol_annual=Decimal("0.15"),
            target_vol_annual=Decimal("0.30"),
        ),
        conviction.SymbolOpportunityConfidence(
            symbol="MRNA",
            side="LONG",
            session="RTH",
            confidence_score=Decimal("0.9200"),
            symbol_quality_score=Decimal("94.00"),
            fundamental_score=Decimal("93.00"),
            liquidity_score=Decimal("95.00"),
            technical_score=Decimal("92.00"),
            playback_edge_confidence=Decimal("0.7200"),
            opportunity_quality_score=Decimal("93.50"),
            scarcity_weight=Decimal("1.0000"),
            interval_coverage=Decimal("1.0000"),
            scarcity_penalized=False,
            n_ignition_events=1350,
            n_reconcile_events=24,
            early_extreme_volume_confirmed=True,
            dilution_risk_flag=False,
            leverage_tier="MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
            reasons=("HIGH_CONFIDENCE_MRNA_CALIBER",),
        ),
        margin_snapshot=lane.margin_snapshot,
        asset_policy=conviction.extract_asset_margin_policy(broker.get_asset("MRNA"), side="LONG"),
    )
    plan = paper_farm.PaperLaneEntryPlan(
        account="ALPACA_PA1",
        lane_id="ALPACA_PAPER_MAIN",
        source_symbol="MRNA",
        symbol="MRNA",
        side="LONG",
        session="RTH",
        origin="EARLY_SECOND_IGNITION",
        archetype="EARLY_EP_MOMENTUM_BURST",
        conviction_stage="STAGE2_VOL_MARGIN",
        ref_price=Decimal("150.00"),
        limit_price=Decimal("150.15"),
        stop_price=Decimal("147.00"),
        natr_pct=Decimal("0.015"),
        min_trailing_pct=Decimal("0.0050"),
        qty=200,
        auto_leverage=opp_dec.base_resolution,
        opportunity_leverage=opp_dec,
    )
    stop_ord = SimpleNamespace(
        id="stop-mrna-1",
        symbol="MRNA",
        side=SimpleNamespace(value="sell"),
        order_type=SimpleNamespace(value="stop"),
        time_in_force=SimpleNamespace(value="gtc"),
        qty="200",
        remaining_qty="200",
        stop_price="147.00",
        status=SimpleNamespace(value="new"),
    )
    broker.positions = [
        SimpleNamespace(
            symbol="MRNA",
            qty="200",
            qty_available="200",
            side="long",
            avg_entry_price="150.00",
            current_price="153.50",
        )
    ]
    broker.open_orders = [stop_ord]
    parent = SimpleNamespace(
        id="parent-mrna-1",
        client_order_id="cid-mrna-1",
        symbol="MRNA",
        status=SimpleNamespace(value="filled"),
        filled_qty="200",
        filled_avg_price="150.00",
        legs=[stop_ord],
    )
    guard = execution.Guard(
        lane,
        "cid-mrna-1",
        "MRNA",
        "LONG",
        Decimal("147.00"),
        Decimal("147.00"),
        Decimal("0.015"),
        "RTH",
        False,
        parent,
        child=stop_ord,
        strategy_assignment=plan,
        early_second_stage="EARLY_IGNITION",
        mtf_sync_score=Decimal("96.00"),
    )
    assert guard.lossless_trailing_profile == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert guard.auto_leverage_decision == opp_dec
    assert guard.conviction_score == Decimal("92.00")

    snap_rth = guard.to_position_snapshot("RTH")
    assert snap_rth["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert snap_rth["early_second_stage"] == "EARLY_IGNITION"
    assert snap_rth["mtf_sync_score"] == pytest.approx(96.0)
    assert snap_rth["auto_leverage_tier"] == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
    assert snap_rth["max_permitted_leverage"] == pytest.approx(4.0)
    assert snap_rth["order_mode"] == "STOP_MARKET" and snap_rth["outside_rth"] is False

    for ext_sess, exp_bps in (("PRE_MARKET", 35.0), ("AFTER_HOURS", 35.0), ("OVERNIGHT", 50.0)):
        snap_ext = guard.to_position_snapshot(ext_sess)
        assert snap_ext["order_mode"] == "STOP_LIMIT"
        assert snap_ext["collar_bps"] == pytest.approx(exp_bps)
        assert snap_ext["outside_rth"] is True

    cov_now = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    cov = execution.build_lossless_coverage_record(
        farm,
        guards={"MRNA": guard},
        positions=execution.refresh_accounts(farm, cov_now, "RTH", publish=False),
        session="RTH",
        now_utc=cov_now,
        last_feed_trade={DataFeed.SIP: cov_now},
    )
    assert cov["unprotected_shares_count"] == 0
    assert cov["all_shares_protected"] is True


def test_guard_pyramid_arming_mrna_vs_slgl_and_climax_reverse_provenance(
    tmp_path: Path,
) -> None:
    """AutoLeverageDecision gates RTH pyramid (MRNA armed, SLGL disarmed) & reverse provenance."""
    farm, broker = _make_farm(tmp_path)
    lane = farm.lanes["ALPACA_PA1"]
    now_utc = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    as_of_ns = int(now_utc.timestamp() * 1_000_000_000)

    def _decision_for(
        sym: str, *, tier: Any, conf: str, qual: str, session: Any = "RTH"
    ) -> conviction.MaxAutoLeverageDecision:
        return conviction.resolve_quality_confidence_auto_leverage(
            conviction.ConvictionSignalInput(
                symbol=sym,
                as_of_ns=as_of_ns,
                research_conviction_score=Decimal(qual),
                side="LONG",
                macro_regime=1,
                session=session,
                natr_pct=Decimal("0.015"),
                entry_price=Decimal("100.00"),
                equity_usd=Decimal("100000"),
                realized_vol_annual=Decimal("0.15"),
                target_vol_annual=Decimal("0.30"),
            ),
            conviction.SymbolOpportunityConfidence(
                symbol=sym,
                side="LONG",
                session=session,
                confidence_score=Decimal(conf),
                symbol_quality_score=Decimal(qual),
                fundamental_score=Decimal(qual),
                liquidity_score=Decimal(qual),
                technical_score=Decimal(qual),
                playback_edge_confidence=(
                    Decimal("0.6500") if sym == "MRNA" else Decimal("0.2000")
                ),
                opportunity_quality_score=Decimal(qual),
                scarcity_weight=Decimal("1.0000") if sym == "MRNA" else Decimal("0.3000"),
                interval_coverage=Decimal("1.0000") if sym == "MRNA" else Decimal("0.6000"),
                scarcity_penalized=(sym != "MRNA"),
                n_ignition_events=1350 if sym == "MRNA" else 10,
                n_reconcile_events=24 if sym == "MRNA" else 0,
                early_extreme_volume_confirmed=(sym == "MRNA"),
                dilution_risk_flag=(sym == "SLGL"),
                leverage_tier=tier,
                reasons=("TEST_CAL",),
            ),
            margin_snapshot=lane.margin_snapshot,
        )

    slgl_dec = _decision_for(
        "SLGL", tier="SCARCE_OR_LOW_CONFIDENCE", conf="0.3500", qual="30.00", session="RTH"
    )
    slgl_guard = execution.Guard(
        lane,
        "cid-slgl-pyr",
        "SLGL",
        "LONG",
        Decimal("98.00"),
        Decimal("100.50"),
        Decimal("0.015"),
        "RTH",
        False,
        SimpleNamespace(
            id="p-slgl",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="100.00",
        ),
        lock_tier=1,
        macro_regime=1,
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
        auto_leverage_decision=slgl_dec,
    )
    reason_slgl, _ = execution._pyramid_in_memory_preflight_reason(
        lane,
        slgl_guard,
        session="RTH",
        minute_et=630,
        now_s=now_utc.timestamp(),
    )
    assert reason_slgl == "AUTO_LEVERAGE_PYRAMID_DISARMED"

    mrna_pm_dec = _decision_for(
        "MRNA",
        tier="MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
        conf="0.9300",
        qual="95.00",
        session="PRE_MARKET",
    )
    assert mrna_pm_dec.arm_rth_pyramid_on_open is True
    mrna_guard = execution.Guard(
        lane,
        "cid-mrna-pyr",
        "MRNA",
        "LONG",
        Decimal("98.50"),
        Decimal("100.50"),
        Decimal("0.015"),
        "PRE_MARKET",
        False,
        SimpleNamespace(
            id="p-mrna",
            status=SimpleNamespace(value="filled"),
            filled_qty="100",
            filled_avg_price="100.00",
        ),
        lock_tier=1,
        macro_regime=1,
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
        early_second_stage="EARLY_IGNITION",
        mtf_sync_score=Decimal("96.00"),
        auto_leverage_decision=mrna_pm_dec,
    )
    reason_mrna, _ = execution._pyramid_in_memory_preflight_reason(
        lane,
        mrna_guard,
        session="RTH",
        minute_et=630,
        now_s=now_utc.timestamp(),
    )
    assert reason_mrna is None

    # Verify PendingReverseCandidate forwards M4 fields onto reversed Guard cleanly.
    mrna_guard.reverse_flatten = True
    mrna_guard.triggered = True
    mrna_guard.parent.status = SimpleNamespace(value="filled")
    mrna_guard.child = SimpleNamespace(id="c-mrna", status=SimpleNamespace(value="filled"))
    broker.positions = []
    pending_revs: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"MRNA": mrna_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending_revs,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now_utc,
    )
    assert rec["enqueued_reverses"] == ["MRNA"]
    assert pending_revs["MRNA"].early_second_stage == "EARLY_IGNITION"
    assert pending_revs["MRNA"].mtf_sync_score == Decimal("96.00")
    assert pending_revs["MRNA"].lossless_trailing_profile == "4_TIER_LOSSLESS_PROGRESSIVE"


def test_tv_watchlist_7_field_ranking_and_legacy_order_preservation(tmp_path: Path) -> None:
    """MRNA-caliber ranks ahead of SLGL with all 7 M4 fields; legacy lists keep exact order."""
    now_utc = datetime(2026, 10, 15, 14, 30, 5, tzinfo=UTC)
    bar_close = "2026-10-15T14:30:00Z"
    # Deliberately list SLGL first to prove M4 priority sorting places MRNA #1.
    movers = {
        "schema_version": "tier0.whole-market-movers.v2",
        "generated_at_utc": now_utc.isoformat(),
        "macro_regime": {"regime": 1},
        "entries": [
            {
                "symbol": "SLGL",
                "exchange": "NASDAQ",
                "last_price": 4.40,
                "prior_close": 3.90,
                "score": 88.0,
                "rvol": 25.0,
                "natr_pct": 0.03,
                "extreme_mover_eligible": True,
                "early_second_stage": "POST_CRITICAL_CONTINUATION",
                "mtf_sync_score": 68.0,
                "symbol_quality_score": 43.4,
                "confidence_score": 0.38,
                "auto_leverage_tier": "SCARCE_OR_LOW_CONFIDENCE",
                "max_permitted_leverage": 0.5,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "bar_close_utc": bar_close,
            },
            {
                "symbol": "MRNA",
                "exchange": "NASDAQ",
                "last_price": 174.38,
                "prior_close": 116.02,
                "score": 85.0,
                "rvol": 37.12,
                "natr_pct": 0.015,
                "extreme_mover_eligible": True,
                "early_second_stage": "EARLY_IGNITION",
                "mtf_sync_score": 96.0,
                "symbol_quality_score": 95.76,
                "confidence_score": 0.934,
                "auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
                "max_permitted_leverage": 4.0,
                "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
                "bar_close_utc": bar_close,
            },
        ],
    }
    movers_path = tmp_path / "manifests" / "live_whole_market_movers_manifest.json"
    movers_path.parent.mkdir(parents=True, exist_ok=True)
    movers_path.write_text(scan_json(movers), encoding="utf-8")
    out_dir = tmp_path / "manifests" / "tv_sota_pack"

    doc, sync_payload = refresh_with_payload(
        movers_path=movers_path,
        out_dir=out_dir,
        venue="ALPACA",
        venue_profile="ALPACA_PAPER_1000",
        now_utc=now_utc,
    )
    assert doc["tickets"][0]["symbol"] == "MRNA"
    assert doc["tickets"][1]["symbol"] == "SLGL"
    for field in (
        "early_second_stage",
        "mtf_sync_score",
        "symbol_quality_score",
        "confidence_score",
        "auto_leverage_tier",
        "max_permitted_leverage",
        "lossless_trailing_profile",
    ):
        assert field in doc["tickets"][0]

    wl_txt = (out_dir / "tier0_sota_tv_movers_first_live.txt").read_text(encoding="utf-8")
    sym_lines = [ln for ln in wl_txt.splitlines() if ln.strip() and not ln.startswith("###")]
    assert all(":" in ln for ln in sym_lines)
    assert wl_txt.index("NASDAQ:MRNA") < wl_txt.index("NASDAQ:SLGL")
    assert sync_payload["zero_cdp"] is True
    assert sync_payload["qty"] == 1
    assert sync_payload["semi_auto_confirmed"] is False
    assert sync_payload["live_execution_enabled"] is False
    assert sync_payload["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert sync_payload["early_mover_rankings"][0]["symbol"] == "MRNA"
    assert sync_payload["categorized_symbols"][0]["symbol"] == "MRNA"

    # Legacy lists without M4 priority fields preserve insertion order.
    legacy_full = [
        {
            "symbol": "POM",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:POM",
            "daily_change_pct": 83.8,
        },
        {
            "symbol": "UFG",
            "exchange": "NASDAQ",
            "tv_symbol": "NASDAQ:UFG",
            "daily_change_pct": 56.6,
        },
    ]
    legacy_doc = {
        "generated_at_et": "2026-11-27T10:00:00-05:00",
        "active_session": "RTH",
        "venue": "ALPACA",
        "venue_profile": "ALPACA_PAPER_1000",
        "tickets": [],
        "standby_presets": [],
    }
    legacy_payload = tv_tix.build_tv_watchlist_sync_payload(
        legacy_doc, movers={"entries": [], "full_market_top_movers": legacy_full}
    )
    assert legacy_payload["watchlists"]["active"]["symbols"][0] == "NASDAQ:POM"


def test_submit_confirmed_tv_preset_and_mcp_surfacing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """submit_confirmed_tv_preset_paper dry_run and nautilus_mcp_server expose M4 fields safely."""
    from tier0_sota.tv.bridge import stage_tv_alert_preset

    farm, broker = _make_farm(tmp_path)
    staged_path = tmp_path / "tv_sota_pack" / "staged_tv_presets.json"
    alert_preset: dict[str, Any] = {
        "schema_version": "tier0.tv-alert.v1",
        "symbol": "MRNA",
        "ts_utc_ms": int(datetime(2026, 10, 15, 14, 30, tzinfo=UTC).timestamp() * 1000),
        "bar_confirmed": True,
        "side": "BUY",
        "qty": 1,
        "venue": "ALPACA",
        "session": "RTH",
        "order_type": "STOP_MARKET",
        "trigger_price": 150.0,
        "stop_price": 147.10,
        "limit_collar_bps": 0.0,
        "trailing_schedule": "tight_near_lossless",
        "natr_pct": 0.015,
        "auto_reverse": True,
        "auto_reentry": True,
        "reentry_cooldown_secs": 60,
        "strategy_id": "SignalExecutionStrategy",
        "semi_auto_confirmed": False,
        "data_source": "alpaca_sip",
    }
    staged = stage_tv_alert_preset(
        alert_preset,
        staged_path=staged_path,
        watchlist_path=tmp_path / "missing_wl.json",
        venue="ALPACA",
        expected_source="alpaca_sip",
        live_intake=False,
    )
    alert_id = str(staged["alert_id"])
    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "cost_calibration_allows_entry", lambda _dir: True)
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: farm)
    now_utc = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    data_client = SimpleNamespace(
        get_stock_latest_quote=lambda *_a, **_kw: {
            "MRNA": SimpleNamespace(bid_price=149.98, ask_price=150.02, timestamp=now_utc)
        }
    )
    monkeypatch.setattr(
        execution.ExtremeMoverScanner,
        "from_env",
        lambda: SimpleNamespace(data_client=data_client),
    )
    preview = execution.submit_confirmed_tv_preset_paper(
        tmp_path,
        alert_id=alert_id,
        qty=1,
        dry_run=True,
        now_utc=now_utc,
    )
    assert preview["ok"] is True
    assert preview["qty"] == 1
    assert preview["semi_auto_confirmed_in_stage"] is False
    assert preview["live_execution_enabled"] is False
    assert preview["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert broker.submitted_requests == []

    # Verify MCP server surfacing
    st = mcp_srv.get_engine_backbone_status("ALPACA_PAPER_1000")
    assert st["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert st["live_execution_enabled"] is False

    # Minimal synthetic lake for rank_symbols_advisory graceful enrichment
    lake_root = tmp_path / "lake"
    bars_dir = lake_root / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15"
    bars_dir.mkdir(parents=True, exist_ok=True)
    t0 = int(datetime(2026, 10, 15, 13, 30, tzinfo=UTC).timestamp()) * 1_000_000_000
    pl.DataFrame(
        [
            {
                "symbol": "MRNA",
                "t_ns": t0,
                "o": 150.0,
                "h": 175.0,
                "l": 149.5,
                "c": 174.0,
                "v": 200_000.0,
            },
            {
                "symbol": "SLGL",
                "t_ns": t0,
                "o": 4.2,
                "h": 4.6,
                "l": 4.1,
                "c": 4.5,
                "v": 80_000.0,
            },
        ]
    ).write_parquet(bars_dir / "part-0.parquet")

    adv = mcp_srv.rank_symbols_advisory(
        day="2026-10-15", top_k=5, min_dollar_volume=100_000.0, root=str(lake_root)
    )
    assert adv["ok"] is True and adv["advisory_only"] is True
    assert adv["entries"][0]["symbol"] == "MRNA"
    assert adv["entries"][0]["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert "auto_leverage_tier" in adv["entries"][0]

    staged_mcp = mcp_srv.stage_semi_auto_order_preset(
        symbol="MRNA",
        side="BUY",
        session="RTH",
        preset={
            "early_second_stage": "EARLY_IGNITION",
            "auto_leverage_tier": "MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
            "max_permitted_leverage": 4.0,
        },
        staged_path=str(tmp_path / "mcp_staged.json"),
    )
    assert staged_mcp["ok"] is True
    assert staged_mcp["qty"] == 1
    assert staged_mcp["semi_auto_confirmed"] is False
    assert staged_mcp["lossless_trailing_profile"] == "4_TIER_LOSSLESS_PROGRESSIVE"
    assert staged_mcp["auto_leverage_tier"] == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"


def _write_clean_tca_manifest(manifest_dir: Path) -> None:
    manifest_dir.mkdir(parents=True, exist_ok=True)
    (manifest_dir / "tca_calibration_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "tier0.tca-calibration-manifest.v1",
                "paper_only": True,
                "live_execution_enabled": False,
                "duckdb_errors": [],
                "parity_within_2x_envelope": True,
                "liquid_ge10_within_2x_envelope": True,
                "liquid_ge10_tca_rows": 25,
                "min_liquid_entry_price_usd": 10.0,
            }
        ),
        encoding="utf-8",
    )


def _build_auto_lev_decision(
    *,
    symbol: str,
    side: Any,
    session: Any,
    margin_snapshot: conviction.BrokerMarginSnapshot | None,
    as_of_ns: int = 1787148000000000000,
) -> tuple[
    conviction.EarlySecondBreakingPointSignal,
    conviction.SymbolOpportunityConfidence,
    conviction.ConvictionSignalInput,
    conviction.MaxAutoLeverageDecision,
]:
    sig = conviction.EarlySecondBreakingPointSignal(
        symbol=symbol,
        side=side,
        session=session,
        trigger_interval="1s",
        breaking_point_stage="EARLY_IGNITION",
        volume_impulse_ratio=Decimal("8.5"),
        mtf_alignment_count=5,
        intervals_available_count=5,
        n_ignition_events=1350,
        hit_1r_rate=Decimal("0.72"),
        hit_2r_rate=Decimal("0.58"),
        stop_survival_rate=Decimal("0.80"),
        liquidity_quality=conviction.compute_liquidity_quality_profile(
            dollar_vol_20d_usd=Decimal("500000000"),
            spread_bps=Decimal("4.0"),
            l1_depth_usd=Decimal("250000"),
            session=session,
        ),
        natr_pct=Decimal("0.015"),
        research_conviction_score=Decimal("92.00"),
        as_of_ns=as_of_ns,
        as_of_date="2026-08-19",
    )
    opp = conviction.SymbolOpportunityConfidence(
        symbol=symbol,
        side=side,
        session=session,
        confidence_score=Decimal("0.9300"),
        symbol_quality_score=Decimal("95.00"),
        fundamental_score=Decimal("94.00"),
        liquidity_score=Decimal("96.00"),
        technical_score=Decimal("93.00"),
        playback_edge_confidence=Decimal("0.7200"),
        opportunity_quality_score=Decimal("94.50"),
        scarcity_weight=Decimal("1.0000"),
        interval_coverage=Decimal("1.0000"),
        scarcity_penalized=False,
        n_ignition_events=1350,
        n_reconcile_events=24,
        early_extreme_volume_confirmed=True,
        dilution_risk_flag=False,
        leverage_tier="MAX_AUTO_LEVERAGE_EXTREME_VOLUME",
        reasons=("REGRESSION_TEST_CAL",),
    )
    conv_sig = conviction.ConvictionSignalInput(
        symbol=symbol,
        as_of_ns=as_of_ns,
        research_conviction_score=Decimal("92.00"),
        side=side,
        macro_regime=1 if side == "LONG" else -1,
        session=session,
        natr_pct=Decimal("0.015"),
        entry_price=Decimal("150.00"),
        equity_usd=Decimal("100000"),
        realized_vol_annual=Decimal("0.15"),
        target_vol_annual=Decimal("0.30"),
    )
    dec = conviction.resolve_quality_confidence_auto_leverage(
        conv_sig,
        opp,
        margin_snapshot=margin_snapshot,
    )
    return sig, opp, conv_sig, dec


def test_inverse_etf_reroute_clears_auto_leverage_decision(tmp_path: Path) -> None:
    """Tick-time AFTER_HOURS->OVERNIGHT and RTH HTB reroutes to SQQQ clear MRNA auto_leverage."""
    now = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)

    class _Quotes:
        def __init__(self, quotes: dict[str, tuple[float, float]]) -> None:
            self.quotes = quotes

        def get_stock_latest_quote(self, req: Any) -> dict[str, Any]:
            sym = str(req.symbol_or_symbols).strip().upper()
            bid, ask = self.quotes[sym]
            return {sym: SimpleNamespace(bid_price=bid, ask_price=ask, timestamp=now)}

    # Case A: AFTER_HOURS -> OVERNIGHT reroute (MRNA -> SQQQ)
    dir_a = tmp_path / "case_a"
    broker_a = _make_fake_broker(etb_symbols={"MRNA", "SQQQ"}, clock_open=True)
    farm_a, _ = _make_farm(dir_a, broker=broker_a)
    _write_clean_tca_manifest(dir_a)
    lane_a = farm_a.lanes["ALPACA_PA1"]
    _, _, _, mrna_ah_dec = _build_auto_lev_decision(
        symbol="MRNA",
        side="LONG",
        session="AFTER_HOURS",
        margin_snapshot=lane_a.margin_snapshot,
    )
    assert mrna_ah_dec.symbol == "MRNA"
    assert mrna_ah_dec.is_leveraged_or_inverse is False

    pending_a: dict[str, execution.PendingReverseCandidate] = {
        "MRNA": execution.PendingReverseCandidate(
            source_symbol="MRNA",
            source_side="LONG",
            source_client_id="cid-mrna-ah",
            reverse_symbol="MRNA",
            reverse_side="SHORT",
            reverse_origin="DIRECT_SHORT_ETB",
            fallback_inverse_symbol="SQQQ",
            session="AFTER_HOURS",
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("150.00"),
            armed_at_utc=now.isoformat(),
            enqueued_at_utc=now.isoformat(),
            preferred_account="ALPACA_PA1",
            early_second_stage="EARLY_IGNITION",
            mtf_sync_score=Decimal("96.00"),
            lossless_trailing_profile="4_TIER_LOSSLESS_PROGRESSIVE",
            auto_leverage_decision=mrna_ah_dec,
        )
    }
    guards_a: dict[str, execution.Guard] = {}
    cooldowns_a: dict[str, execution.RapidReentryCooldown] = {}
    quotes_a = _Quotes({"MRNA": (149.98, 150.02), "SQQQ": (12.99, 13.01)})

    ok_reroute_a, reason_reroute_a = execution.admit_pending_reverse_on_tick(
        farm=farm_a,
        manifest_dir=dir_a,
        data=quotes_a,
        trade=SimpleNamespace(symbol="MRNA", price=150.00, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=guards_a,
        pending_reverses=pending_a,
        reentry_cooldowns=cooldowns_a,
        now_utc=now,
    )
    assert ok_reroute_a is False and reason_reroute_a == "REROUTED_TO_SQQQ"
    assert "MRNA" not in pending_a and "SQQQ" in pending_a
    assert pending_a["SQQQ"].auto_leverage_decision is None
    assert pending_a["SQQQ"].lossless_trailing_profile == "4_TIER_LOSSLESS_PROGRESSIVE"

    ok_disp_a, reason_disp_a = execution.admit_pending_reverse_on_tick(
        farm=farm_a,
        manifest_dir=dir_a,
        data=quotes_a,
        trade=SimpleNamespace(symbol="SQQQ", price=13.00, timestamp=now),
        feed=DataFeed.BOATS,
        session="OVERNIGHT",
        guards=guards_a,
        pending_reverses=pending_a,
        reentry_cooldowns=cooldowns_a,
        now_utc=now,
    )
    assert ok_disp_a is True and reason_disp_a == "AUTO_REVERSE_DISPATCHED"
    assert guards_a["SQQQ"].auto_leverage_decision is None
    snap_a = guards_a["SQQQ"].to_position_snapshot("OVERNIGHT")
    assert snap_a["auto_leverage"] is None
    assert snap_a["opportunity_leverage"] is None
    assert "auto_leverage_tier" not in snap_a

    # Case B: RTH HTB reroute (MRNA -> SQQQ)
    dir_b = tmp_path / "case_b"
    broker_b = _make_fake_broker(etb_symbols=set(), clock_open=True)
    farm_b, _ = _make_farm(dir_b, broker=broker_b)
    _write_clean_tca_manifest(dir_b)
    lane_b = farm_b.lanes["ALPACA_PA1"]
    _, _, _, mrna_rth_dec = _build_auto_lev_decision(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        margin_snapshot=lane_b.margin_snapshot,
    )

    pending_b: dict[str, execution.PendingReverseCandidate] = {
        "MRNA": execution.PendingReverseCandidate(
            source_symbol="MRNA",
            source_side="LONG",
            source_client_id="cid-mrna-rth",
            reverse_symbol="MRNA",
            reverse_side="SHORT",
            reverse_origin="DIRECT_SHORT_ETB",
            fallback_inverse_symbol="SQQQ",
            session="RTH",
            natr_pct=Decimal("0.015"),
            spread_bps=Decimal("4"),
            trigger_px=Decimal("150.00"),
            armed_at_utc=now.isoformat(),
            enqueued_at_utc=now.isoformat(),
            preferred_account="ALPACA_PA1",
            early_second_stage="EARLY_IGNITION",
            mtf_sync_score=Decimal("96.00"),
            lossless_trailing_profile="4_TIER_LOSSLESS_PROGRESSIVE",
            auto_leverage_decision=mrna_rth_dec,
        )
    }
    guards_b: dict[str, execution.Guard] = {}
    cooldowns_b: dict[str, execution.RapidReentryCooldown] = {}
    quotes_b = _Quotes({"MRNA": (149.98, 150.02), "SQQQ": (12.995, 13.005)})

    ok_reroute_b, reason_reroute_b = execution.admit_pending_reverse_on_tick(
        farm=farm_b,
        manifest_dir=dir_b,
        data=quotes_b,
        trade=SimpleNamespace(symbol="MRNA", price=150.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards_b,
        pending_reverses=pending_b,
        reentry_cooldowns=cooldowns_b,
        now_utc=now,
    )
    assert ok_reroute_b is False and reason_reroute_b == "HTB_REROUTED_TO_SQQQ"
    assert pending_b["SQQQ"].auto_leverage_decision is None
    assert pending_b["SQQQ"].lossless_trailing_profile == "4_TIER_LOSSLESS_PROGRESSIVE"

    ok_disp_b, reason_disp_b = execution.admit_pending_reverse_on_tick(
        farm=farm_b,
        manifest_dir=dir_b,
        data=quotes_b,
        trade=SimpleNamespace(symbol="SQQQ", price=13.00, timestamp=now),
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards_b,
        pending_reverses=pending_b,
        reentry_cooldowns=cooldowns_b,
        now_utc=now,
    )
    assert ok_disp_b is True and reason_disp_b == "AUTO_REVERSE_DISPATCHED"
    assert guards_b["SQQQ"].auto_leverage_decision is None
    snap_b = guards_b["SQQQ"].to_position_snapshot("RTH")
    assert snap_b["auto_leverage"] is None
    assert snap_b["opportunity_leverage"] is None
    assert "auto_leverage_tier" not in snap_b


def test_run_execution_and_guard_side_parity_prevents_cross_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_execution refresh/handle & Guard refuse LONG AutoLeverageDecision on SHORT row."""
    stop = threading.Event()
    farm, _ = _make_farm(tmp_path)
    for idx, ln in enumerate(farm.lanes.values(), start=1):
        ln.trading_client = _make_fake_broker(
            account_id=f"00000000-0000-4000-8000-{idx:012d}",
            etb_symbols={"MRNA"},
            clock_open=True,
        )
        if ln.margin_snapshot is None:
            ln.margin_snapshot = farm.lanes["ALPACA_PA1"].margin_snapshot
    _write_clean_tca_manifest(tmp_path)
    lane = farm.lanes["ALPACA_PA1"]

    long_sig, long_opp, long_conv, long_dec = _build_auto_lev_decision(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        margin_snapshot=lane.margin_snapshot,
    )
    long_bundle = {
        "symbol": "MRNA",
        "signal": long_sig,
        "opportunity": long_opp,
        "decision": long_dec,
        "conviction_signal": long_conv,
        "early_second_stage": "EARLY_IGNITION",
        "mtf_sync_score": Decimal("96.00"),
        "lossless_trailing_profile": "4_TIER_LOSSLESS_PROGRESSIVE",
    }

    # Direct metadata sync defense-in-depth check: LONG AutoLeverageDecision ignored on SHORT Guard.
    short_guard = execution.Guard(
        lane,
        "cid-mrna-short-parity",
        "MRNA",
        "SHORT",
        Decimal("152.00"),
        Decimal("152.00"),
        Decimal("0.015"),
        "RTH",
        False,
        SimpleNamespace(
            id="p-short",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="150.00",
        ),
    )
    execution._sync_guard_pyramid_metadata(
        short_guard,
        row_meta={"auto_leverage_decision": long_dec},
    )
    assert short_guard.auto_leverage_decision is None

    # Force plan.opportunity_leverage=None so Guard instantiation exercises raw_auto_dec fallback.
    orig_route = farm.route_situations

    def _route_no_opp(*args: Any, **kwargs: Any) -> Any:
        plan = orig_route(*args, **kwargs)
        if not isinstance(plan, paper_farm.PaperLaneEntryPlan):
            return plan
        return plan.model_copy(update={"opportunity_leverage": None})

    monkeypatch.setattr(farm, "route_situations", _route_no_opp)

    refresh_eval_seen = threading.Event()
    handle_eval_seen = threading.Event()

    def _fake_eval_mtf(*_args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
        if kwargs.get("ref_price_by_symbol") is None:
            refresh_eval_seen.set()
        else:
            handle_eval_seen.set()
        return {"MRNA": long_bundle}

    monkeypatch.setattr(execution, "evaluate_live_mtf_early_second_signals", _fake_eval_mtf)

    manifest_path = tmp_path / "live_whole_market_movers_manifest.json"
    now_iso = datetime.now(UTC).isoformat()

    def _write_movers(gen_iso: str) -> None:
        manifest_path.write_text(
            json.dumps(
                {
                    "generated_at_utc": gen_iso,
                    "macro_regime": {"regime": -1},
                    "entries": [
                        {
                            **MOVER_ADMISSION_EVIDENCE,
                            "symbol": "MRNA",
                            "extreme_mover_eligible": True,
                            "side": "SELL",
                            "session": "RTH",
                            "bar_close_utc": datetime.now(UTC).isoformat(),
                            "natr_pct": 0.015,
                            "last_price": 150.0,
                            "rvol": 20.0,
                            "peak_confirmed": True,
                            "shortable": True,
                            "easy_to_borrow": True,
                            "borrow_source": "alpaca_paper_asset",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    _write_movers(now_iso)

    class _Quotes:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {
                "MRNA": SimpleNamespace(
                    bid_price=149.98, ask_price=150.02, timestamp=datetime.now(UTC)
                )
            }

    class _Stream:
        def __init__(self, *args: Any, feed: DataFeed) -> None:
            self.feed = feed
            self.subscribed = threading.Event()
            self.callback: Any = None

        def subscribe_trades(self, callback: Any, *symbols: str) -> None:
            self.callback = callback
            if "MRNA" in symbols:
                self.subscribed.set()

        def run(self) -> None:
            assert self.subscribed.wait(15)
            if self.feed == DataFeed.SIP:
                # Keep the warm-up print subscribed across stream reconciliation.
                asyncio.run(
                    self.callback(
                        SimpleNamespace(
                            symbol="SPY", price=50.0, size=100, timestamp=datetime.now(UTC)
                        )
                    )
                )
                _write_movers((datetime.now(UTC) - timedelta(milliseconds=50)).isoformat())
                assert refresh_eval_seen.wait(15)
                # 2) Fire MRNA trade tick to exercise handle() and Guard instantiation.
                asyncio.run(
                    self.callback(
                        SimpleNamespace(
                            symbol="MRNA", price=150.0, size=100, timestamp=datetime.now(UTC)
                        )
                    )
                )
                assert handle_eval_seen.wait(15)
                stop.set()
            assert stop.wait(15)

        def stop(self) -> None:
            stop.set()

    monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
    monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
    monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: farm)
    monkeypatch.setattr(execution, "StockDataStream", _Stream)
    monkeypatch.setattr(
        execution.ExtremeMoverScanner, "from_env", lambda: SimpleNamespace(data_client=_Quotes())
    )
    monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _dt: "RTH")

    execution.run_execution(tmp_path, stop=stop)

    submitted = [r for ln in farm.lanes.values() for r in ln.trading_client.submitted_requests]
    assert len(submitted) == 1
    assert submitted[0].side.value == "sell"
    _assert_short_fill(farm, submitted[0])

    status_doc = json.loads((tmp_path / "paper_farm_execution_status.json").read_text("utf-8"))
    mrna_snaps = [
        s for s in (status_doc.get("active_positions") or []) if s.get("symbol") == "MRNA"
    ]
    assert len(mrna_snaps) >= 1
    snap = mrna_snaps[-1]
    assert snap["side"] == "SHORT"
    assert snap["auto_leverage"] is None
    assert snap["opportunity_leverage"] is None
    assert "auto_leverage_tier" not in snap
    assert snap["early_second_stage"] is None
    assert snap["mtf_sync_score"] is None


def test_same_symbol_reversal_does_not_leak_opposite_side_auto_leverage_decision(
    tmp_path: Path,
) -> None:
    """Same-symbol LONG->SHORT reversal clears prior LONG AutoLeverageDecision."""
    now = datetime(2026, 10, 15, 14, 30, tzinfo=UTC)
    broker = _make_fake_broker(etb_symbols={"MRNA"}, clock_open=True)
    farm, _ = _make_farm(tmp_path, broker=broker)
    _write_clean_tca_manifest(tmp_path)
    lane = farm.lanes["ALPACA_PA1"]

    _, _, _, mrna_long_dec = _build_auto_lev_decision(
        symbol="MRNA",
        side="LONG",
        session="RTH",
        margin_snapshot=lane.margin_snapshot,
    )
    prev_guard = execution.Guard(
        lane,
        "cid-mrna-long-rev",
        "MRNA",
        "LONG",
        Decimal("148.50"),
        Decimal("151.00"),
        Decimal("0.015"),
        "RTH",
        True,
        SimpleNamespace(
            id="p-mrna-rev",
            status=SimpleNamespace(value="filled"),
            filled_qty="10",
            filled_avg_price="150.00",
        ),
        child=SimpleNamespace(id="c-mrna-rev", status=SimpleNamespace(value="filled")),
        reverse_flatten=True,
        early_second_stage="EARLY_IGNITION",
        mtf_sync_score=Decimal("96.00"),
        auto_leverage_decision=mrna_long_dec,
    )
    pending: dict[str, execution.PendingReverseCandidate] = {}
    cooldowns: dict[str, execution.RapidReentryCooldown] = {}
    rec = execution.reconcile_closed_guards_for_reverse_and_reentry(
        farm,
        prev_guards={"MRNA": prev_guard},
        active_guards={},
        positions={"ALPACA_PA1": {}, "ALPACA_PA2": {}, "ALPACA_PA3": {}},
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        session="RTH",
        now_utc=now,
    )
    assert rec["enqueued_reverses"] == ["MRNA"]
    assert pending["MRNA"].reverse_side == "SHORT"
    assert pending["MRNA"].auto_leverage_decision is None
    assert pending["MRNA"].early_second_stage == "EARLY_IGNITION"
    assert pending["MRNA"].mtf_sync_score == Decimal("96.00")
    assert pending["MRNA"].lossless_trailing_profile == "4_TIER_LOSSLESS_PROGRESSIVE"

    # Also verify admit_pending_reverse_on_tick defense-in-depth if opposite-side dec is staged.
    pending["MRNA"] = replace(pending["MRNA"], auto_leverage_decision=mrna_long_dec)

    now_rev = now + timedelta(seconds=61)

    class _Quotes:
        def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
            return {"MRNA": SimpleNamespace(bid_price=150.98, ask_price=151.02, timestamp=now_rev)}

    guards: dict[str, execution.Guard] = {}
    ok_rev, reason_rev = execution.admit_pending_reverse_on_tick(
        farm=farm,
        manifest_dir=tmp_path,
        data=_Quotes(),
        trade=SimpleNamespace(symbol="MRNA", price=151.00, timestamp=now_rev),
        feed=DataFeed.SIP,
        session="RTH",
        guards=guards,
        pending_reverses=pending,
        reentry_cooldowns=cooldowns,
        now_utc=now_rev,
    )
    assert ok_rev is True and reason_rev == "AUTO_REVERSE_DISPATCHED"
    assert guards["MRNA"].side == "SHORT"
    assert guards["MRNA"].auto_leverage_decision is None
    assert guards["MRNA"].early_second_stage == "EARLY_IGNITION"
    assert guards["MRNA"].mtf_sync_score == Decimal("96.00")
    snap = guards["MRNA"].to_position_snapshot("RTH")
    assert snap["auto_leverage"] is None
    assert "auto_leverage_tier" not in snap


def test_rank_symbols_advisory_pit_scoring_mode_and_fallback_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """rank_symbols_advisory reports pit_scoring_mode and logs warning on PIT fallback."""
    t0 = int(datetime(2026, 10, 15, 13, 30, tzinfo=UTC).timestamp()) * 1_000_000_000
    bars_df = pl.DataFrame(
        [
            {
                "symbol": "MRNA",
                "t_ns": t0,
                "o": 150.0,
                "h": 175.0,
                "l": 149.5,
                "c": 174.0,
                "v": 200_000.0,
            }
        ]
    )

    # 1) No PIT tables -> bar_heuristic_fallback
    lake_no_pit = tmp_path / "lake_no_pit"
    bars_dir_a = lake_no_pit / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15"
    bars_dir_a.mkdir(parents=True, exist_ok=True)
    bars_df.write_parquet(bars_dir_a / "part-0.parquet")

    res_no_pit = mcp_srv.rank_symbols_advisory(
        day="2026-10-15", top_k=5, min_dollar_volume=100_000.0, root=str(lake_no_pit)
    )
    assert res_no_pit["ok"] is True
    assert res_no_pit["entries"][0]["pit_scoring_mode"] == "bar_heuristic_fallback"

    # 2) Valid PIT tables -> pit_confidence
    lake_pit = tmp_path / "lake_pit"
    bars_dir_b = lake_pit / "alpaca-sip" / "raw" / "bars-1min" / "2026-10-15"
    pub_dir = lake_pit / "public-tables"
    bars_dir_b.mkdir(parents=True, exist_ok=True)
    pub_dir.mkdir(parents=True, exist_ok=True)
    bars_df.write_parquet(bars_dir_b / "part-0.parquet")
    pl.DataFrame(
        {
            "cik": [1682852],
            "symbol": ["MRNA"],
            "exchange": ["Nasdaq"],
            "name": ["Moderna, Inc."],
            "sic": ["2836"],
            "category": ["Large accelerated filer"],
            "entity_type": ["operating"],
        }
    ).write_parquet(pub_dir / "sec_symbols.parquet")
    pl.DataFrame(
        {
            "cik": [1682852],
            "end": ["2025-06-30"],
            "value": [9_900_000_000.0],
            "filed": ["2026-02-20"],
            "form": ["10-K"],
            "accn": ["0001682852-26-000011"],
        }
    ).write_parquet(pub_dir / "sec_float.parquet")
    pl.DataFrame(
        {
            "cik": [1682852],
            "end": ["2026-06-30"],
            "value": [399_235_889.0],
            "filed": ["2026-08-05"],
            "form": ["10-Q"],
            "accn": ["0001682852-26-000045"],
        }
    ).write_parquet(pub_dir / "sec_shares.parquet")
    pl.DataFrame(
        {
            "cik": [1682852],
            "filed": ["2026-08-19"],
            "accepted": ["2026-08-19T12:05:10.000Z"],
            "form": ["8-K"],
            "items": ["2.02,8.01"],
        }
    ).write_parquet(pub_dir / "sec_filings.parquet")

    res_pit = mcp_srv.rank_symbols_advisory(
        day="2026-10-15", top_k=5, min_dollar_volume=100_000.0, root=str(lake_pit)
    )
    assert res_pit["ok"] is True
    assert res_pit["entries"][0]["pit_scoring_mode"] == "pit_confidence"

    # 3) PIT enrichment raises exception -> LOG.warning + bar_heuristic_fallback
    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("synthetic pit failure")

    monkeypatch.setattr(mcp_srv.conviction, "evaluate_symbol_opportunity_confidence", _boom)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=mcp_srv.__name__):
        res_err = mcp_srv.rank_symbols_advisory(
            day="2026-10-15", top_k=5, min_dollar_volume=100_000.0, root=str(lake_pit)
        )
    assert res_err["ok"] is True
    assert res_err["entries"][0]["pit_scoring_mode"] == "bar_heuristic_fallback"
    assert "PIT opportunity confidence fallback to bar heuristic for MRNA" in caplog.text


# --- Post-wall live MTF bundle on paper rows (paper reconcile abort, manifest DEGRADED) ---------

_POSTWALL_RTH = datetime(2026, 11, 30, 15, 35, 0, tzinfo=UTC)  # Monday 10:35 ET, past the wall
_PAPER_ROUTE_NOW_S = _POSTWALL_RTH.timestamp() + 60.0
_PREWALL_PLAYBACK_KEYS: dict[str, Any] = {
    "playback_event_count": 1350,
    "symbol_quality_score": 88.0,
    "opportunity_confidence": 0.62,
    "recommended_auto_leverage_tier": "STANDARD_CONVICTION",
    "historical_context": {
        "n_ignition_events": 1350,
        "n_reconcile_events": 400,
        "ignition_1r_hit_rate": 0.55,
        "ignition_stop_survival_rate": 0.70,
        "reconcile_reversal_hit_rate": 0.50,
        "intervals_available_count": 5,
        "dollar_vol_20d_usd": 500000000.0,
        "spread_bps_est": 4.0,
        "historical_edge_tier": "PROVEN_POSITIVE_EDGE",
        "prewall_cutoff_date": "2026-10-15",
        "prewall_cutoff_iso": "2026-10-15",
    },
}


def _postwall_live_bundle(
    monkeypatch: pytest.MonkeyPatch,
    *,
    side: Any,
    strong: bool = False,
    rule612: bool = False,
    symbol: str = "NVDA",
) -> dict[str, Any]:
    """The bundle ``run_execution`` builds for a row: the real bridge, ``enforce_prewall=False``.

    The plain call uses the unmodified detector on post-wall ticks. ``strong`` and ``rule612``
    need a signal those few ticks cannot produce, so the detector's output is supplied and the
    conviction signal, opportunity and decision still come from the production bridge.
    """
    buf = execution.LiveMTFSyncBuffer(max_bars_per_interval=120)
    last_ns = _populate_buffer_for_spike(
        buf,
        symbol=symbol,
        base_dt=_POSTWALL_RTH,
        base_px=150.0,
        spike_px=154.5 if side == "LONG" else 145.5,
    )
    as_of_ns = last_ns + 1_000_000_000
    if strong or rule612:
        observed = conviction.EarlySecondBreakingPointSignal(
            symbol=symbol,
            side=side,
            session="RTH",
            trigger_interval="1s",
            breaking_point_stage="EARLY_IGNITION",
            volume_impulse_ratio=Decimal("8.5"),
            mtf_alignment_count=5,
            intervals_available_count=5,
            n_ignition_events=1350 if strong else 3,
            hit_1r_rate=Decimal("0.72") if strong else Decimal("0.45"),
            hit_2r_rate=Decimal("0.58") if strong else Decimal("0.20"),
            stop_survival_rate=Decimal("0.80") if strong else Decimal("0.55"),
            liquidity_quality=(
                conviction.compute_liquidity_quality_profile(
                    dollar_vol_20d_usd=Decimal("500000000"),
                    spread_bps=Decimal("4.0"),
                    l1_depth_usd=Decimal("250000"),
                    session="RTH",
                )
                if strong
                else None
            ),
            natr_pct=Decimal("0.015"),
            rule612_boundary_crossed=rule612,
            research_conviction_score=Decimal("92.00") if strong else Decimal("75.00"),
            macro_regime=1 if side == "LONG" else -1,
            as_of_ns=as_of_ns,
            as_of_date="2026-11-30",
            enforce_prewall=False,
        )
        monkeypatch.setattr(
            discovery, "detect_early_second_breaking_points", lambda *_a, **_k: [observed]
        )
    bundle = execution.evaluate_live_mtf_early_second_signals(
        buf,
        symbols=[symbol],
        as_of_ns=as_of_ns,
        enforce_prewall=False,
        macro_regime=1 if side == "LONG" else -1,
        equity_usd=Decimal("100000"),
        now_s=as_of_ns / 1e9,
    )[symbol]
    # What made the paper planner raise in production: a post-wall, non-pre-wall signal.
    assert bundle["signal"].side == side
    assert bundle["signal"].enforce_prewall is False
    assert bundle["conviction_signal"].enforce_prewall is False
    assert bundle["conviction_signal"].as_of_ns > conviction.PREWALL_CUTOFF_UTC_NS
    return bundle


def _paper_mover_rows(side: Any, *, enriched: bool) -> dict[str, dict[str, Any]]:
    row: dict[str, Any] = {
        **MOVER_ADMISSION_EVIDENCE,
        "symbol": "NVDA",
        "side": "BUY" if side == "LONG" else "SELL",
        "session": "RTH",
        "extreme_mover_eligible": True,
        "last_price": 150.0,
        "natr_pct": 0.015,
        "spread_bps": 4.0,
        "rvol": 20.0,
        "shortable": True,
        "easy_to_borrow": True,
        "borrow_source": "alpaca_paper_asset",
    }
    if enriched:
        row |= _PREWALL_PLAYBACK_KEYS
    return {
        "NVDA": row,
        "NVDS": {"symbol": "NVDS", "session": "RTH", "last_price": 23.0, "natr_pct": 0.03},
        "NVDL": {"symbol": "NVDL", "session": "RTH", "last_price": 60.0, "natr_pct": 0.03},
    }


def _attach_bundle_unfiltered(rows: dict[str, dict[str, Any]], bundle: dict[str, Any]) -> None:
    """Every key the supervisor took from the bundle before the fix, conviction signal included.

    ``route_situations`` is the trust boundary, so it is tested against the worst row it can be
    handed, not against the row today's supervisor happens to build.
    """
    row = dict(rows["NVDA"])
    row.setdefault("early_second_signal", bundle["signal"])
    row.setdefault("opportunity", bundle["opportunity"])
    row.setdefault("auto_leverage_decision", bundle["decision"])
    row.setdefault("early_second_stage", bundle["early_second_stage"])
    row.setdefault("mtf_sync_score", float(bundle["mtf_sync_score"]))
    row.setdefault("lossless_trailing_profile", bundle["lossless_trailing_profile"])
    row.setdefault("conviction_signal", bundle["conviction_signal"])
    rows["NVDA"] = row


def _route_paper_row(
    farm: paper_farm.PaperFarmCoordinator, rows: dict[str, dict[str, Any]], side: Any
) -> paper_farm.PaperLaneEntryPlan | None:
    plan = farm.route_situations(
        rows["NVDA"],
        rows,
        session="RTH",
        macro_regime=1 if side == "LONG" else -1,
        now_s=_PAPER_ROUTE_NOW_S,
    )
    assert not isinstance(plan, paper_farm.RouteHold)
    return plan


@pytest.mark.parametrize("strong", [False, True], ids=["detector-bundle", "strong-bundle"])
@pytest.mark.parametrize("enriched", [True, False], ids=["playback-row", "minimal-row"])
@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_postwall_live_bundle_never_sizes_or_levers_a_paper_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, side: Any, enriched: bool, strong: bool
) -> None:
    """A paper row carrying the live post-wall MTF bundle plans exactly like the row without it.

    Before the fix this raised ``PermissionError("Paper leverage requires a pre-wall paper-only
    conviction signal")`` out of the reconcile pass, which then wrote no status.
    """
    farm, _ = _make_farm(tmp_path)
    bundle = _postwall_live_bundle(monkeypatch, side=side, strong=strong)
    assert paper_farm.is_prewall_paper_only_signal(bundle["conviction_signal"]) is False

    baseline = _route_paper_row(farm, _paper_mover_rows(side, enriched=enriched), side)
    rows = _paper_mover_rows(side, enriched=enriched)
    _attach_bundle_unfiltered(rows, bundle)
    plan = _route_paper_row(farm, rows, side)

    assert baseline is not None
    assert plan == baseline
    if not enriched:
        # No pre-wall evidence on the row: ordinary lane sizing, whatever the bundle claims.
        assert plan.auto_leverage is None
        assert plan.opportunity_leverage is None
    if strong:
        assert bundle["opportunity"].leverage_tier == "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
        assert plan.opportunity_leverage is None or (
            plan.opportunity_leverage.tier != "MAX_AUTO_LEVERAGE_EXTREME_VOLUME"
        )


def test_prewall_rank_signal_keeps_its_plan_next_to_a_postwall_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pre-wall rank evidence still levers the entry; the live bundle beside it changes nothing."""
    farm, _ = _make_farm(tmp_path)
    rank_signal = conviction.ConvictionSignalInput.model_validate(
        {
            "symbol": "NVDA",
            "as_of_ns": conviction.PREWALL_CUTOFF_UTC_NS,
            "entry_price": "150",
            "research_conviction_score": 95,
            "realized_vol_annual": "0.10",
            "target_vol_annual": "0.35",
        }
    )
    prior = conviction.resolve_two_stage_auto_leverage(rank_signal)

    def ranked_rows() -> dict[str, dict[str, Any]]:
        rows = _paper_mover_rows("LONG", enriched=True)
        # Only playback supplies liquidity here. This marginal setup clears the score
        # threshold with the liquid playback and falls below it on thin current volume.
        del rows["NVDA"]["dollar_vol"]
        rows["NVDA"] |= {
            "mtf_aligned_count": 4,
            "vol_buildup_ratio": 1.4,
            "conviction_signal": rank_signal,
            "conviction_stage": prior.leverage_stage,
            "conviction_leverage_ceiling": prior.leverage_factor,
        }
        return rows

    baseline = _route_paper_row(farm, ranked_rows(), "LONG")
    rows = ranked_rows()
    _attach_bundle_unfiltered(rows, _postwall_live_bundle(monkeypatch, side="LONG", strong=True))
    plan = _route_paper_row(farm, rows, "LONG")

    assert rows["NVDA"]["conviction_signal"] is rank_signal
    assert baseline is not None and baseline.auto_leverage is not None
    assert baseline.auto_leverage.leverage_factor > Decimal("1")
    assert plan == baseline

    # A measured low current volume cannot be overwritten by the liquid playback history.
    thin_rows = ranked_rows()
    thin_rows["NVDA"]["dollar_vol"] = 100_000
    assert _route_paper_row(farm, thin_rows, "LONG") is None


def test_observed_rule612_crossing_still_caps_the_paper_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one thing a post-wall observation may do to a paper plan is restrict it."""
    farm, _ = _make_farm(tmp_path)
    baseline = _route_paper_row(farm, _paper_mover_rows("LONG", enriched=True), "LONG")
    rows = _paper_mover_rows("LONG", enriched=True)
    _attach_bundle_unfiltered(rows, _postwall_live_bundle(monkeypatch, side="LONG", rule612=True))
    plan = _route_paper_row(farm, rows, "LONG")

    assert baseline is not None and baseline.qty > 1
    assert plan is not None
    assert plan.qty == 1
    assert plan.auto_leverage == baseline.auto_leverage
    assert plan.opportunity_leverage == baseline.opportunity_leverage


def test_planner_still_refuses_postwall_evidence_handed_to_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boundary moved to ``route_situations``; the planner's own refusals are unchanged."""
    farm, _ = _make_farm(tmp_path)
    bundle = _postwall_live_bundle(monkeypatch, side="LONG", strong=True)
    rows = _paper_mover_rows("LONG", enriched=False)

    with pytest.raises(
        PermissionError, match="^Paper leverage requires a pre-wall paper-only conviction signal$"
    ):
        paper_farm.resolve_lane_entry_plan(
            farm.lanes,
            symbol="NVDA",
            side="LONG",
            session="RTH",
            market_rows=rows,
            signal=bundle["conviction_signal"].model_copy(update={"session": "RTH"}),
            now_s=_PAPER_ROUTE_NOW_S,
        )
    with pytest.raises(ValueError, match="Post-wall as_of_ns refused"):
        paper_farm.resolve_lane_entry_plan(
            farm.lanes,
            symbol="NVDA",
            side="LONG",
            session="RTH",
            market_rows=rows,
            early_second_signal=bundle["signal"],
            now_s=_PAPER_ROUTE_NOW_S,
        )


def _wait_for_execution_status(path: Path, predicate: Any, *, timeout: float = 20.0) -> Any:
    """Poll the supervisor's status file until ``predicate`` accepts it."""
    deadline = time.monotonic() + timeout
    doc: Any = None
    while time.monotonic() < deadline:
        try:
            doc = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            doc = None
        if isinstance(doc, dict) and predicate(doc):
            return doc
        time.sleep(0.05)
    seen = None if doc is None else (doc.get("status"), doc.get("reconcile_health"))
    raise AssertionError(f"execution status never matched; last seen: {seen}")


class _PaperSupervisorHarness:
    """``run_execution`` on the paper farm with fake brokers and scripted market streams."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scenario: Any) -> None:
        self.root = tmp_path
        self.stop = threading.Event()
        self.scenario_error: Exception | None = None
        self.scan_path = tmp_path / "live_whole_market_movers_manifest.json"
        self.status_path = tmp_path / "paper_farm_execution_status.json"
        self.farm, _ = _make_farm(tmp_path)
        for idx, ln in enumerate(self.farm.lanes.values(), start=1):
            ln.trading_client = _make_fake_broker(
                account_id=f"00000000-0000-4000-8000-{idx:012d}",
                etb_symbols={"MRNA"},
                clock_open=True,
            )
            if ln.margin_snapshot is None:
                ln.margin_snapshot = self.farm.lanes["ALPACA_PA1"].margin_snapshot
        _write_clean_tca_manifest(tmp_path)
        harness = self

        class _Quotes:
            def get_stock_latest_quote(self, _req: Any) -> dict[str, Any]:
                return {
                    "MRNA": SimpleNamespace(
                        bid_price=149.98, ask_price=150.02, timestamp=datetime.now(UTC)
                    )
                }

        class _Stream:
            def __init__(self, *args: Any, feed: DataFeed) -> None:
                self.feed = feed
                self.callback: Any = None

            def subscribe_trades(self, callback: Any, *symbols: str) -> None:
                self.callback = callback

            def run(self) -> None:
                if self.feed == DataFeed.SIP:
                    try:
                        # Base subscriptions are set before the streams start. A failed
                        # routing pass never subscribes to a candidate.
                        assert self.callback is not None
                        scenario(harness, self.callback)
                    except Exception as exc:
                        harness.scenario_error = exc
                    finally:
                        harness.stop.set()
                assert harness.stop.wait(90)

            def stop(self) -> None:
                harness.stop.set()

        monkeypatch.setattr(execution, "verify_paper_environment", lambda: None)
        monkeypatch.setattr(execution, "resolve_alpaca_env_creds", lambda: ("", ""))
        monkeypatch.setattr(execution, "PaperFarmCoordinator", lambda _dir: self.farm)
        monkeypatch.setattr(execution, "StockDataStream", _Stream)
        monkeypatch.setattr(
            execution.ExtremeMoverScanner,
            "from_env",
            lambda: SimpleNamespace(data_client=_Quotes()),
        )
        monkeypatch.setattr(execution.engine, "classify_us_equity_session_et", lambda _dt: "RTH")

    def write_scan(self) -> str:
        """Publish a new scanner generation with one shortable MRNA row; returns its id."""
        generation = datetime.now(UTC).isoformat()
        self.scan_path.write_text(
            json.dumps(
                {
                    "generated_at_utc": generation,
                    "macro_regime": {"regime": -1},
                    "entries": [
                        {
                            "symbol": "MRNA",
                            "extreme_mover_eligible": True,
                            **MOVER_ADMISSION_EVIDENCE,
                            "side": "SELL",
                            "session": "RTH",
                            "bar_close_utc": datetime.now(UTC).isoformat(),
                            "natr_pct": 0.015,
                            "last_price": 150.0,
                            "rvol": 20.0,
                            "peak_confirmed": True,
                            "shortable": True,
                            "easy_to_borrow": True,
                            "borrow_source": "alpaca_paper_asset",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        return generation

    def wait_status(self, predicate: Any, *, timeout: float = 20.0) -> Any:
        return _wait_for_execution_status(self.status_path, predicate, timeout=timeout)

    def run(self) -> Any:
        self.write_scan()
        execution.run_execution(self.root, stop=self.stop)
        if self.scenario_error is not None:
            raise self.scenario_error
        return json.loads(self.status_path.read_text("utf-8"))

    def submitted_orders(self) -> list[Any]:
        return [r for ln in self.farm.lanes.values() for r in ln.trading_client.submitted_requests]


@pytest.mark.parametrize("bundle_on_refresh", [True, False], ids=["refresh", "trade"])
def test_run_execution_paper_reconcile_completes_with_a_postwall_live_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bundle_on_refresh: bool
) -> None:
    """The production failure, end to end: live MTF bundle on a paper row, refresh then handle.

    Before the fix the refresh pass raised the planner's PermissionError on every scan
    generation, built no candidates and wrote no status.
    """
    bundle = _postwall_live_bundle(monkeypatch, side="SHORT", strong=True, symbol="MRNA")
    refresh_eval_seen = threading.Event()
    handle_eval_seen = threading.Event()

    def _live_eval(*_args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
        assert kwargs["enforce_prewall"] is False
        if kwargs.get("ref_price_by_symbol"):
            handle_eval_seen.set()
        else:
            refresh_eval_seen.set()
            if not bundle_on_refresh:
                return {}
        return {"MRNA": bundle}

    monkeypatch.setattr(execution, "evaluate_live_mtf_early_second_signals", _live_eval)

    def scenario(harness: _PaperSupervisorHarness, on_trade: Any) -> None:
        harness.wait_status(lambda d: d["reconcile_health"]["last_completed_pass_utc"])
        # SPY stays subscribed, so the buffer retains the print until the next generation.
        asyncio.run(on_trade(SimpleNamespace(symbol="SPY", price=50.0, size=100, timestamp=_now())))
        generation = harness.write_scan()
        assert refresh_eval_seen.wait(15)
        harness.wait_status(
            lambda d: (
                d["reconcile_health"]["last_completed_pass_utc"] is not None
                and d["reconcile_health"]["last_completed_pass_utc"] >= generation
            )
        )
        asyncio.run(
            on_trade(SimpleNamespace(symbol="MRNA", price=150.0, size=100, timestamp=_now()))
        )
        # A trade evaluates the buffer only if its refresh did not already attach a signal.
        assert handle_eval_seen.is_set() == (not bundle_on_refresh)

    harness = _PaperSupervisorHarness(tmp_path, monkeypatch, scenario)
    status_doc = harness.run()

    assert status_doc["supervision_faults"]["reconcile"] == 0
    assert status_doc["supervision_faults"]["process"] == 0
    assert status_doc["reconcile_health"]["status"] == "OK"
    assert status_doc["reconcile_health"]["failures_total"] == 0
    submitted = harness.submitted_orders()
    assert len(submitted) == 1
    assert submitted[0].side.value == "sell"
    _assert_short_fill(harness.farm, submitted[0])
    snap = next(s for s in status_doc["active_positions"] if s["symbol"] == "MRNA")
    assert snap["side"] == "SHORT"
    # Ordinary lane sizing: the post-wall bundle levered nothing.
    assert snap["auto_leverage"] is None
    assert snap["opportunity_leverage"] is None


def _assert_short_fill(farm: paper_farm.PaperFarmCoordinator, request: Any) -> None:
    (position,) = [
        p for lane in farm.lanes.values() for p in lane.trading_client.get_all_positions()
    ]
    assert position.symbol == request.symbol
    assert Decimal(position.qty) == -Decimal(str(request.qty))


def _now() -> datetime:
    return datetime.now(UTC)


def test_run_execution_reports_a_failing_reconcile_instead_of_going_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reconcile pass that raises keeps the status current and says so in ``reconcile_health``.

    Covers both failure classes: a pass that fails after claiming its scan generation (retried
    on the next generation) and one that never reaches a generation (retried every tick).
    """
    monkeypatch.setattr(execution, "RECONCILE_FAILING_AFTER_GENERATIONS", 2)
    monkeypatch.setattr(execution, "RECONCILE_FAILING_AFTER_SECS", 3600.0)
    monkeypatch.setattr(execution, "STATUS_HEARTBEAT_SECS", 0.5)
    route_fails = threading.Event()
    route_fails.set()
    seen: dict[str, Any] = {}

    def health(doc: Any) -> Any:
        return doc.get("reconcile_health") or {}

    def scenario(harness: _PaperSupervisorHarness, _on_trade: Any) -> None:
        # 1. First generation raises in routing: recorded at once, not yet FAILING.
        first = harness.wait_status(lambda d: health(d).get("status") == "RETRYING")
        seen["first"] = first
        # The loop keeps ticking on the same generation. Those ticks are not passes: they must
        # neither clear the failure nor let the status file age.
        time.sleep(2.2)
        later = harness.wait_status(
            lambda d: d["generated_at_utc"] > first["generated_at_utc"], timeout=5.0
        )
        seen["same_generation"] = later
        # 2. Second failed generation in a row: FAILING.
        harness.write_scan()
        seen["failing"] = harness.wait_status(lambda d: health(d).get("status") == "FAILING")
        # 3. A pass completes: healthy again.
        route_fails.clear()
        harness.write_scan()
        seen["recovered"] = harness.wait_status(lambda d: health(d).get("status") == "OK")
        # 4. The scan file disappears: no generation to count, so time decides.
        monkeypatch.setattr(execution, "RECONCILE_FAILING_AFTER_SECS", 1.5)
        harness.scan_path.unlink()
        seen["missing"] = harness.wait_status(lambda d: health(d).get("status") == "RETRYING")
        seen["missing_failing"] = harness.wait_status(
            lambda d: health(d).get("status") == "FAILING"
        )
        # 5. It comes back.
        harness.write_scan()
        seen["back"] = harness.wait_status(lambda d: health(d).get("status") == "OK")

    harness = _PaperSupervisorHarness(tmp_path, monkeypatch, scenario)
    real_route = harness.farm.route_situations

    def _route(*args: Any, **kwargs: Any) -> Any:
        if route_fails.is_set():
            raise RuntimeError("synthetic routing failure\nsecond line")
        return real_route(*args, **kwargs)

    monkeypatch.setattr(harness.farm, "route_situations", _route)
    harness.run()

    first = seen["first"]
    assert health(first) | {"first_failure_utc": None, "last_failure_utc": None} == {
        "status": "RETRYING",
        "consecutive_failures": 1,
        "failed_generations": 1,
        "failures_total": 1,
        "first_failure_utc": None,
        "last_failure_utc": None,
        "last_error_type": "RuntimeError",
        "last_error": "synthetic routing failure second line",
        "last_completed_pass_utc": None,
    }
    assert health(first)["first_failure_utc"] == health(first)["last_failure_utc"] is not None
    assert first["supervision_faults"]["reconcile"] == 1
    # The base status is kept: positions stay supervised while candidates are not being built.
    assert first["status"] in {"AWAITING_MARKET_DATA", "SUPERVISING"}
    assert health(seen["same_generation"]) == health(first)

    failing = seen["failing"]
    assert health(failing)["failed_generations"] == 2
    assert health(failing)["consecutive_failures"] == 2
    assert failing["supervision_faults"]["reconcile"] == 2
    assert failing["status"] in {"AWAITING_MARKET_DATA", "SUPERVISING"}

    recovered = seen["recovered"]
    assert health(recovered)["consecutive_failures"] == 0
    assert health(recovered)["failed_generations"] == 0
    assert health(recovered)["first_failure_utc"] is None
    assert health(recovered)["failures_total"] == 2
    assert health(recovered)["last_completed_pass_utc"] is not None
    assert health(recovered)["last_error_type"] == "RuntimeError"

    missing_failing = seen["missing_failing"]
    assert health(seen["missing"])["last_error_type"] == "FileNotFoundError"
    assert health(missing_failing)["last_error_type"] == "FileNotFoundError"
    assert health(missing_failing)["failed_generations"] == 0
    assert health(missing_failing)["consecutive_failures"] >= 2
    # A missing scan file is expected now and then: recorded, but not a counted fault.
    assert missing_failing["supervision_faults"]["reconcile"] == 2
    assert health(seen["back"])["status"] == "OK"
    assert seen["back"]["supervision_faults"]["report"] == 0
