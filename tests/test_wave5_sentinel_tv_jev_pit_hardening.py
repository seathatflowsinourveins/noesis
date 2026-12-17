"""Wave 5 Sentinel PR A regression tests: P1 #1-#13 TV / JEV / PIT-holdout hardening.

Every test directly reproduces and verifies closure of a GPT-6.3 Astra (high) Sentinel P1
finding across #468, #469, #470, #474, and #479 without touching immutable src/tier0_sota/risk.py.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any, cast

import polars as pl
import pytest
from pydantic import ValidationError

from tier0_sota import paper_jev_shadow_advisor as jev
from tier0_sota.live.ranking_contract import compute_tv_alert_event_id
from tier0_sota.tv import alert_after_compounding_optimizer as opt
from tier0_sota.tv import post_alert_grader as pag
from tier0_sota.tv import post_alert_performance_monitor as mon
from tier0_sota.tv import sip_alert_outcome_capture as sip
from tier0_sota.tv.publisher import build_subminute_alert_receipt


class _IdentityCalibrator:
    """Minimal duck-typed JEV calibrator satisfying JevCalibratorProtocol."""

    def calibrate(self, raw_prob: Decimal, *, as_of_utc: datetime | None = None) -> Decimal:
        return raw_prob


class _StubObj:
    def __init__(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            setattr(self, k, v)


class _StubDataClient:
    def __init__(
        self,
        *,
        quotes: dict[str, list[Any]] | None = None,
        trades: dict[str, list[Any]] | None = None,
        daily_bars: dict[str, list[Any]] | None = None,
        bars: dict[str, list[Any]] | None = None,
    ) -> None:
        self.quotes = quotes or {}
        self.trades = trades or {}
        self.daily_bars = daily_bars or {}
        self.bars = bars or {}

    def get_stock_quotes(self, req: Any) -> Any:
        sym = req.symbol_or_symbols
        return _StubObj(data={sym: list(self.quotes.get(sym, ()))})

    def get_stock_trades(self, req: Any) -> Any:
        sym = req.symbol_or_symbols
        return _StubObj(data={sym: list(self.trades.get(sym, ()))})

    def get_stock_bars(self, req: Any) -> Any:
        sym = req.symbol_or_symbols
        tf = str(req.timeframe).lower()
        if "day" in tf:
            return _StubObj(data={sym: list(self.daily_bars.get(sym, ()))})
        return _StubObj(data={sym: list(self.bars.get(sym, ()))})


class _StubTradingClient:
    def __init__(self, assets: dict[str, Any]) -> None:
        self.assets = assets
        self.calls: list[str] = []

    def get_asset(self, symbol: str) -> Any:
        self.calls.append(symbol)
        return self.assets[symbol]


def test_p1_01_jev_advisor_enforces_fit_cutoff_and_sealed_holdout_exclusion() -> None:
    """P1 #1 (#479): Oct 6 holdout & post-Oct-1 timestamps cannot yield valid or eligible."""
    cal = _IdentityCalibrator()
    ev = jev.StatisticalPromotionEvidence(
        track_id=jev.TRACK_1_CATALYST_IGNITION,
        cpcv_pbo=Decimal("0.15"),
        dsr=Decimal("0.98"),
        sample_count=50,
    )

    # Sealed holdout (Oct 6) and post-FIT (Dec 1) last_calibration_utc MUST raise fail-closed!
    for bad_cal_ts in (
        datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
        datetime(2026, 10, 2, 0, 1, tzinfo=UTC),
        datetime(2026, 12, 1, 14, 0, tzinfo=UTC),
    ):
        with pytest.raises(ValueError, match="holdout|FIT cutoff"):
            jev.PaperJevShadowAdvisor(
                track_id=jev.TRACK_1_CATALYST_IGNITION,
                calibrator=cal,
                last_calibration_utc=bad_cal_ts,
                promotion_evidence=ev,
            )

    # CalibrationObservation inside Oct 2..15 or post-FIT MUST also raise fail-closed!
    with pytest.raises(ValueError, match="holdout"):
        jev.CalibrationObservation(
            observation_id="obs_oct6",
            track_id=jev.TRACK_1_CATALYST_IGNITION,
            observed_at_utc=datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
            predicted_prob=Decimal("0.75"),
            outcome=True,
        )

    # Valid pre-wall advisor (FIT <= 2026-10-01) evaluating an Oct 6 signal MUST NOT pass!
    advisor = jev.PaperJevShadowAdvisor(
        track_id=jev.TRACK_1_CATALYST_IGNITION,
        calibrator=cal,
        last_calibration_utc=datetime(2026, 10, 1, 20, 0, tzinfo=UTC),
        promotion_evidence=ev,
    )
    oct6_signal = jev.PaperJevSignalInput(
        signal_id="sig_oct6",
        symbol="NVDA",
        track_id=jev.TRACK_1_CATALYST_IGNITION,
        as_of_utc=datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
        raw_prob=Decimal("0.85"),
    )
    dec = advisor.evaluate_signal(oct6_signal)
    assert dec.causal_pit_valid is False
    assert dec.action == "NO_TRADE"
    assert dec.abstained is True
    assert "SEALED_HOLDOUT_WINDOW_VIOLATION" in dec.abstention_reasons
    assert dec.promotion_status == "PAPER_SHADOW_ONLY"
    assert "SEALED_HOLDOUT_WINDOW_VIOLATION" in dec.promotion_blocking_reasons

    with pytest.raises(ValueError, match="holdout"):
        advisor.evaluate_signal(oct6_signal, strict_causal_raise=True)


def test_p1_02_post_alert_performance_monitor_excludes_sealed_holdout_from_optuna_ready() -> None:
    """P1 #2 (#469): Oct 6 holdout alerts/snapshots MUST NEVER yield optuna_ready=True."""
    oct6_alerts = [
        mon.AlertEventRecord(
            alert_id=f"oct6_{i}",
            symbol="NVDA",
            tv_symbol="NASDAQ:NVDA",
            alert_ts_utc=datetime(2026, 10, 6, 14, 30, tzinfo=UTC) + timedelta(minutes=i),
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("98.50"),
            source="tv_webhook",
            session="RTH",
        )
        for i in range(6)
    ]
    oct6_snaps = [
        mon.ForwardPriceSnapshot(
            symbol="NVDA",
            eval_ts_utc=datetime(2026, 10, 6, 14, 35, tzinfo=UTC) + timedelta(minutes=i),
            price=Decimal("104.00"),
            high=Decimal("104.50"),
            low=Decimal("99.80"),
            bar_open_ts_utc=datetime(2026, 10, 6, 14, 34, tzinfo=UTC) + timedelta(minutes=i),
        )
        for i in range(6)
    ]
    manifest = mon.build_post_alert_performance_manifest(
        alerts=oct6_alerts,
        forward_snapshots=oct6_snaps,
        generated_at_utc=datetime(2026, 10, 20, 20, 0, tzinfo=UTC),
        min_optuna_sample_size=2,
    )
    assert manifest["usable_denominator"] == 0
    assert manifest["causal_rejected_alerts_count"] == 6
    assert manifest["compounding_tuning_signals"]["optuna_ready"] is False
    assert all(r["pending_reason"] == "SEALED_HOLDOUT_WINDOW_REJECTED" for r in manifest["records"])

    # Even if mixed with valid pre-wall alerts, any Oct 6 holdout contamination blocks optuna_ready!
    prewall_alerts = [
        mon.AlertEventRecord(
            alert_id=f"fit_{i}",
            symbol="AMD",
            tv_symbol="NASDAQ:AMD",
            alert_ts_utc=datetime(2026, 9, 25, 14, 30, tzinfo=UTC) + timedelta(minutes=i * 5),
            side="LONG",
            entry_price=Decimal("100.00"),
            stop_price=Decimal("98.50"),
            source="tv_webhook",
            session="RTH",
        )
        for i in range(4)
    ]
    prewall_snaps = [
        mon.ForwardPriceSnapshot(
            symbol="AMD",
            eval_ts_utc=datetime(2026, 9, 25, 14, 35, tzinfo=UTC) + timedelta(minutes=i * 5),
            price=Decimal("103.00"),
            high=Decimal("103.50"),
            low=Decimal("99.80"),
            bar_open_ts_utc=datetime(2026, 9, 25, 14, 34, tzinfo=UTC) + timedelta(minutes=i * 5),
        )
        for i in range(4)
    ]
    mixed = mon.build_post_alert_performance_manifest(
        alerts=[*prewall_alerts, oct6_alerts[0]],
        forward_snapshots=[*prewall_snaps, oct6_snaps[0]],
        generated_at_utc=datetime(2026, 10, 20, 20, 0, tzinfo=UTC),
        min_optuna_sample_size=2,
    )
    assert mixed["compounding_tuning_signals"]["optuna_ready"] is False


def test_p1_03_and_04_grader_empty_records_and_hard_threshold_floors() -> None:
    """P1 #3 & #4 (#468/#474): Empty return series never promotes; callers cannot relax floors."""
    t1 = pag.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    t2 = pag.TRACK_2_SMALL_CAP_EARLY_EXTREME
    forged_empty = pag.PostAlertGraderManifest(
        mode="FIT_PREWALL",
        by_track={
            t1: pag.TrackGradeSummary(
                track=t1,
                total_alerts=30,
                usable_denominator=30,
                nyse_sessions_observed=22,
                classification_counts={
                    "TRUE_EARLY_META_TREND": 30,
                    "POST_INCENTIVE_CHASE_TRAP": 0,
                    "FALSE_ALARM_NOISE": 0,
                    "PENDING_OUTCOME": 0,
                },
                mean_net_bps="120.0000",
                mean_mfe_bps="150.0000",
                mean_mae_bps="-20.0000",
                mean_r_multiple="0.6000",
                promotion_gate_status="ELIGIBLE_FOR_AB_EVALUATION",
            ),
            t2: pag.TrackGradeSummary(
                track=t2,
                total_alerts=0,
                usable_denominator=0,
                nyse_sessions_observed=0,
                classification_counts={
                    "TRUE_EARLY_META_TREND": 0,
                    "POST_INCENTIVE_CHASE_TRAP": 0,
                    "FALSE_ALARM_NOISE": 0,
                    "PENDING_OUTCOME": 0,
                },
                mean_net_bps=None,
                mean_mfe_bps=None,
                mean_mae_bps=None,
                mean_r_multiple=None,
                promotion_gate_status="INSUFFICIENT_SAMPLE",
            ),
        },
        records=[],
    )
    payload = pag.build_compounding_tuner_payload(forged_empty, cpcv_pbo_by_track={t1: 0.10})
    assert payload.by_track[t1].promotion_authorized is False
    assert payload.by_track[t1].skfolio_return_series == []
    assert "INVALID_SAMPLE_COUNTS" in payload.by_track[t1].promotion_refusal_reasons
    assert "EMPTY_RETURN_SERIES" in payload.by_track[t1].promotion_refusal_reasons

    # P1 #4a: build_compounding_tuner_payload MUST reject relaxed min_coverage_ratio & max_cpcv_pbo
    with pytest.raises(ValueError, match="min_coverage_ratio"):
        pag.build_compounding_tuner_payload(forged_empty, min_coverage_ratio=0.10)
    with pytest.raises(ValueError, match="max_cpcv_pbo"):
        pag.build_compounding_tuner_payload(forged_empty, max_cpcv_pbo=0.95)

    # P1 #4b: OosFalsificationConfig MUST reject every attempt to relax mandatory floors/ceilings
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_trades=10)
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_consensus_oos_trades=5)
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_nyse_sessions=5)
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(min_oos_coverage_ratio=Decimal("0.30"))
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(max_cpcv_pbo=0.80)
    with pytest.raises(ValidationError):
        opt.OosFalsificationConfig(allow_pbo_unavailable=cast(Any, True))


def test_p1_05_06_07_optimizer_causal_receipt_no_future_chase_leak_and_full_horizon() -> None:
    """P1 #5, #6, #7 (#474): Causal emitted_at, no future chase feedback, full horizon coverage."""
    alert_ts = datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC)
    early_ts = alert_ts - timedelta(seconds=20)

    # P1 #5: Receipt emitted AFTER alert_ts MUST NOT match!
    post_decision_receipt = build_subminute_alert_receipt(
        symbol="NVDA",
        side="BUY",
        alert_type="EARLY_IGNITION",
        bar_timeframe="5s",
        bar_close_utc=early_ts,
        emitted_at_utc=alert_ts + timedelta(seconds=15),
        session_bucket="RTH",
        rvol_at_time=4.0,
        quote_book_state="TWO_SIDED_VALID",
    )
    matched = opt._match_subminute_receipt(
        "NVDA", "LONG", alert_ts, {("NVDA", "BUY"): [post_decision_receipt]}
    )
    assert matched is None

    # P1 #6: Future POST_INCENTIVE_CHASE_TRAP outcome MUST NOT set replay chase_flagged
    # when pre-decision alert input had chase_flagged=False!
    ts_ns = int(alert_ts.timestamp() * 1_000_000_000)
    alerts = [
        pag.AlertRecordInput(
            alert_id="no_pre_chase",
            symbol="NVDA",
            track=pag.TRACK_1_TECHNICAL_SECTOR_MID_LARGE,
            side="LONG",
            alert_ts_ns=ts_ns,
            entry_price=Decimal("100.00"),
            chase_flagged=False,
        )
    ]
    bars_df = pl.DataFrame(
        [
            {
                "symbol": "NVDA",
                "ts_ns": int((alert_ts + timedelta(minutes=m)).timestamp() * 1_000_000_000),
                "high": 100.05,
                "low": 97.00,
                "close": 97.50,
            }
            for m in (1, 5, 15, 60)
        ]
    )
    manifest = pag.grade_post_alerts_duckdb(alerts, bars_df, mode="FIT_PREWALL")
    assert manifest.records[0].chase_flagged is False
    # Even if future classification were POST_INCENTIVE_CHASE_TRAP, replay flag stays causal False!
    forced_trap_manifest = manifest.model_copy(
        update={
            "records": [
                manifest.records[0].model_copy(
                    update={"classification": "POST_INCENTIVE_CHASE_TRAP"}
                )
            ]
        }
    )
    playback = opt.build_playback_records_from_manifest(
        forced_trap_manifest, track=pag.TRACK_1_TECHNICAL_SECTOR_MID_LARGE
    )
    assert len(playback) == 1
    assert playback[0].chase_flagged is False

    # P1 #7: 60m horizon with only 1 observed minute (no stop hit) MUST NOT count as mature!
    ev_id = compute_tv_alert_event_id(
        alert_type="HORIZON_TEST",
        symbol="NVDA",
        side="BUY",
        bar_timeframe="1m",
        bar_close_utc_ms=int(alert_ts.timestamp() * 1000),
        event_disposition="DIAGNOSTIC",
    )
    rec60 = opt.AlertAfterPlaybackRecord(
        case_id="H60_ONLY_1M",
        event_id=ev_id,
        symbol="NVDA",
        side="LONG",
        early_alert_ts_utc=early_ts,
        alert_after_ts_utc=alert_ts,
        entry_price=Decimal("100.00"),
        max_hold_minutes=60,
    )
    one_min_bar = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_ts_utc=alert_ts + timedelta(minutes=1),
        bar_interval_sec=60,
        open=Decimal("100.10"),
        high=Decimal("100.50"),
        low=Decimal("99.90"),
        close=Decimal("100.30"),
    )
    res_immature = opt.simulate_record_with_tiered_params(
        rec60,
        [one_min_bar],
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=alert_ts + timedelta(minutes=65),
    )
    assert res_immature is None

    full_60m_bar = opt.AlertBarSnapshot(
        symbol="NVDA",
        bar_ts_utc=alert_ts + timedelta(minutes=60),
        bar_interval_sec=60,
        open=Decimal("100.30"),
        high=Decimal("100.80"),
        low=Decimal("100.00"),
        close=Decimal("100.60"),
    )
    res_mature = opt.simulate_record_with_tiered_params(
        rec60,
        [one_min_bar, full_60m_bar],
        opt.DEFAULT_STATIC_TRAILING_PARAMS,
        observation_cutoff_utc=alert_ts + timedelta(minutes=65),
    )
    assert res_mature is not None
    assert res_mature.exit_reason == "HOLD_HORIZON_CLOSE"


def test_p1_08_to_13_sip_capture_simulator_ssr_borrow_bools_cutoff_and_classification() -> None:
    """P1 #8-#13 (#470): Bars bounds, SSR, PIT borrow, strict bools, graded_at, classification."""
    alert_ts = datetime(2026, 9, 15, 14, 30, 0, tzinfo=UTC)  # 10:30 EDT RTH
    entry_q = sip.NbboQuote(bid=Decimal("99.98"), ask=Decimal("100.02"))

    # P1 #8: Pre-alert bar and post-horizon bar MUST be rejected by collared-stop simulator!
    pre_bar = sip.ForwardSipBar(
        symbol="NVDA",
        bar_open_ts_utc=alert_ts - timedelta(minutes=1),
        open=Decimal("100.00"),
        high=Decimal("100.20"),
        low=Decimal("99.80"),
        close=Decimal("100.10"),
        volume=10_000,
        feed="sip",
        attested=True,
        exit_bid=Decimal("100.08"),
        exit_ask=Decimal("100.12"),
    )
    with pytest.raises(ValueError, match="Pre-alert forward bar refused"):
        sip.simulate_collared_stop_execution(
            symbol="NVDA",
            side="LONG",
            track=1,
            session="RTH",
            entry_price=Decimal("100.00"),
            stop_price=None,
            qty=10,
            forward_bars=[pre_bar],
            entry_quote=entry_q,
            natr_pct=Decimal("0.02"),
            alert_ts_utc=alert_ts,
            horizon_end_ts_utc=alert_ts + timedelta(minutes=1),
        )

    post_bar = sip.ForwardSipBar(
        symbol="NVDA",
        bar_open_ts_utc=alert_ts + timedelta(minutes=10),
        open=Decimal("100.00"),
        high=Decimal("100.20"),
        low=Decimal("99.80"),
        close=Decimal("100.10"),
        volume=10_000,
        feed="sip",
        attested=True,
        exit_bid=Decimal("100.08"),
        exit_ask=Decimal("100.12"),
    )
    with pytest.raises(ValueError, match="Post-horizon forward bar refused"):
        sip.simulate_collared_stop_execution(
            symbol="NVDA",
            side="LONG",
            track=1,
            session="RTH",
            entry_price=Decimal("100.00"),
            stop_price=None,
            qty=10,
            forward_bars=[post_bar],
            entry_quote=entry_q,
            natr_pct=Decimal("0.02"),
            alert_ts_utc=alert_ts,
            horizon_end_ts_utc=alert_ts + timedelta(minutes=1),
        )

    # P1 #9 & #10: Empty same-day RTH bars -> ssr_active=None; historical alert MUST NOT stamp
    # current live get_asset() shortable/ETB without PIT provenance!
    daily_bars = [
        _StubObj(
            timestamp=datetime(2026, 9, d, 20, 0, tzinfo=UTC),
            open=100.0,
            high=101.0,
            low=99.0,
            close=100.0,
            volume=1_000_000,
        )
        for d in (1, 2, 3, 4, 8, 9, 10, 11, 14)
    ]
    data_stub = _StubDataClient(
        quotes={
            "NVDA": [
                _StubObj(
                    bid_price=99.98,
                    ask_price=100.02,
                    timestamp=alert_ts - timedelta(seconds=2),
                )
            ]
        },
        trades={"NVDA": [_StubObj(price=100.00, timestamp=alert_ts - timedelta(seconds=1))]},
        daily_bars={"NVDA": daily_bars},
        bars={"NVDA": []},
    )
    trading_stub = _StubTradingClient(
        {"NVDA": _StubObj(symbol="NVDA", shortable=True, easy_to_borrow=True)}
    )
    clock_t = [1000.0]
    adapter = sip.AlpacaSipCaptureAdapter(
        data_client=data_stub,
        trading_client=trading_stub,
        token_bucket=sip.AlpacaReadTokenBucket(
            max_rpm=Decimal("10"),
            clock_fn=lambda: clock_t[0],
            sleep_fn=lambda s: clock_t.__setitem__(0, clock_t[0] + s),
        ),
    )
    hist_quote = adapter.capture_entry_sip_quote(
        event_id=sip.compute_canonical_event_id(
            source="tv_webhook", symbol="NVDA", side="SHORT", fired_at_utc=alert_ts
        ),
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        include_daily_context=True,
        include_same_day_ssr=True,
        include_borrow_status=True,
    )
    assert hist_quote.ssr_active is None  # P1 #9: empty same-day bars -> fail closed None
    assert hist_quote.shortable is None  # P1 #10: no live get_asset() stamped on historical alert
    assert hist_quote.easy_to_borrow is None
    assert trading_stub.calls == []

    # With explicit PIT borrow provider, historical borrow provenance IS populated cleanly:
    pit_quote = adapter.capture_entry_sip_quote(
        event_id=sip.compute_canonical_event_id(
            source="tv_webhook", symbol="NVDA", side="SHORT", fired_at_utc=alert_ts
        ),
        symbol="NVDA",
        alert_ts_utc=alert_ts,
        include_daily_context=False,
        include_borrow_status=True,
        pit_borrow_provider=lambda _sym, _dt: (True, False),
    )
    assert pit_quote.shortable is True
    assert pit_quote.easy_to_borrow is False

    # P1 #11: Strict bool validation in validate_short_eligibility (reject int 0/1 & string flags!)
    for bad_shortable in (1, 0, "true", "false"):
        with pytest.raises(sip.ShortEligibilityError, match="INVALID_TYPE"):
            sip.validate_short_eligibility(
                shortable=cast(Any, bad_shortable),
                ssr_active=False,
                easy_to_borrow=True,
                htb_borrow_bps=Decimal("30"),
            )
    for bad_ssr in (0, 1, "false", "true"):
        with pytest.raises(sip.ShortEligibilityError, match="INVALID_TYPE"):
            sip.validate_short_eligibility(
                shortable=True,
                ssr_active=cast(Any, bad_ssr),
                easy_to_borrow=True,
                htb_borrow_bps=Decimal("30"),
            )
    for bad_etb in (1, 0, "true", "false"):
        with pytest.raises(sip.ShortEligibilityError, match="INVALID_TYPE"):
            sip.validate_short_eligibility(
                shortable=True,
                ssr_active=False,
                easy_to_borrow=cast(Any, bad_etb),
                htb_borrow_bps=Decimal("30"),
            )

    # P1 #12: Filter BOTH firing timestamp AND grading/horizon timestamp against holdout & cutoff!
    oct1_row_oct6_graded = {
        "event_id": "a" * 64,
        "horizon": "15m",
        "track": 1,
        "fired_at_utc": datetime(2026, 10, 1, 15, 0, tzinfo=UTC),
        "graded_at": datetime(2026, 10, 6, 15, 0, tzinfo=UTC),
        "maturity_state": "MATURE_GRADED",
        "net_return_bps": Decimal("50"),
        "classification": "TRUE_EARLY_META_TREND",
    }
    with pytest.raises(sip.SealedHoldoutViolationError):
        sip.evaluate_per_track_readiness(
            [oct1_row_oct6_graded],
            horizon="15m",
            track_baselines_sec={1: 80, 2: 75},
            window_end_utc=datetime(2026, 10, 1, 23, 59, tzinfo=UTC),
        )

    # Post-cutoff grading (e.g. Oct 19 grading for Oct 1 firing) excluded from Oct 1 window_end_utc!
    oct1_row_post_cutoff_graded = {
        **oct1_row_oct6_graded,
        "graded_at": datetime(2026, 10, 19, 15, 0, tzinfo=UTC),
    }
    verdict_cut = sip.evaluate_per_track_readiness(
        [oct1_row_post_cutoff_graded],
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        window_end_utc=datetime(2026, 10, 1, 23, 59, tzinfo=UTC),
    )
    assert verdict_cut[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE].mature_n == 0

    # P1 #13: Missing classification in outcomes MUST fail closed (never default to 0 chase traps!)
    # AND evaluate_horizon_outcome MUST populate canonical classification on mature outcomes!
    missing_cls_rows = [
        {
            "event_id": f"{i:064x}",
            "horizon": "15m",
            "track": 1,
            "fired_at_utc": datetime(2026, 8, 3, 15, 0, tzinfo=UTC) + timedelta(days=i),
            "graded_at": datetime(2026, 8, 3, 15, 20, tzinfo=UTC) + timedelta(days=i),
            "maturity_state": "MATURE_GRADED",
            "net_return_bps": Decimal("120"),
            # intentionally omit classification!
        }
        for i in range(30)
        if (datetime(2026, 8, 3, tzinfo=UTC) + timedelta(days=i)).weekday() < 5
    ]
    verdict_no_cls = sip.evaluate_per_track_readiness(
        missing_cls_rows,
        horizon="15m",
        track_baselines_sec={1: 80, 2: 75},
        cpcv_pbo_by_track={1: 0.15},
    )
    t1_v = verdict_no_cls[sip.TRACK_1_TECHNICAL_SECTOR_MID_LARGE]
    assert t1_v.optuna_ready is False
    assert t1_v.chase_rate is None
    assert "MISSING_OR_INVALID_CLASSIFICATION" in t1_v.failure_reasons
