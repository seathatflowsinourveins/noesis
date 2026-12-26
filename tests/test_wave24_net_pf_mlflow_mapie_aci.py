"""Offline replay, account ledger and ADR-0045 evidence contracts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from uuid import UUID

import numpy as np
import polars as pl
import pytest
from alpaca.trading.models import NonTradeActivity
from mapie.regression import TimeSeriesRegressor
from mapie.subsample import BlockBootstrap

from tier0_sota.live import conformal_sector_risk as risk
from tier0_sota.live import tca_parity as tca
from tier0_sota.live.all_market_sector_ranker import GICS_SECTORS
from tier0_sota.live.stage_manifest import Evidence

pytestmark = pytest.mark.usefixtures("no_live_broker_access")
WALL = datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC)
START = WALL - timedelta(hours=1)
LATE = WALL + timedelta(microseconds=1)


def _history() -> list[risk.BreakoutObservation]:
    rng = np.random.default_rng(24)
    return [
        risk.BreakoutObservation(
            START - timedelta(minutes=64 - i), (float(x),), float(40 * x + noise)
        )
        for i, (x, noise) in enumerate(rng.normal(size=(64, 2)))
    ]


def test_sequential_aci_matches_upstream_before_and_after_miss() -> None:
    rows = _history()
    engine = risk.TimeSeriesConformalDisarmer(gamma=0.05).fit(rows)
    threshold = risk.TimeSeriesConformalDisarmer(gamma=0.05).fit(rows)
    reference = TimeSeriesRegressor(
        method="aci",
        cv=BlockBootstrap(n_resamplings=60, length=8, overlapping=True, random_state=24),
    )
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        reference.fit(np.array([r.features for r in rows]), np.array([r.target_bps for r in rows]))
        previous = None
        for i in range(2):
            now = START + timedelta(minutes=i)
            point, limits = reference.predict(np.array([[2.0]]), confidence_level=0.8)
            verdict = engine.evaluate_candidate((2.0,), as_of_utc=now, roundtrip_cost_bps=4)
            assert verdict.point_pred_bps == point[0]
            assert verdict.lower_bound_bps is not None
            assert verdict.lower_bound_bps == limits[0, 0, 0]
            assert verdict.upper_bound_bps == limits[0, 1, 0]
            assert not verdict.disarmed and verdict.order_eligible is False
            if previous is not None:
                assert verdict.lower_bound_bps < previous
            previous = verdict.lower_bound_bps
            edge = threshold.evaluate_candidate(
                (2.0,), as_of_utc=now, roundtrip_cost_bps=previous / 2
            )
            assert edge.disarmed and edge.order_eligible is False
            reference.adapt_conformal_inference(
                np.array([[2.0]]), np.array([-100.0]), gamma=0.05, confidence_level=0.8
            )
            outcome = risk.BreakoutObservation(now + timedelta(seconds=30), (2.0,), -100.0)
            engine.update(outcome)
            threshold.update(outcome)


def test_aci_disarms_an_unbounded_forecast_and_recovers() -> None:
    engine = risk.TimeSeriesConformalDisarmer(gamma=0.25).fit(_history())
    engine.evaluate_candidate((2.0,), as_of_utc=START, roundtrip_cost_bps=1)
    engine.update(risk.BreakoutObservation(START + timedelta(seconds=30), (2.0,), -100))
    later = START + timedelta(minutes=1)
    verdict = engine.evaluate_candidate((2.0,), as_of_utc=later, roundtrip_cost_bps=1)
    assert verdict.disarmed and not verdict.order_eligible
    assert verdict.disarm_reason == "CONFORMAL_UNBOUNDED_INTERVAL"
    assert verdict.point_pred_bps is not None and math.isfinite(verdict.point_pred_bps)
    engine.update(risk.BreakoutObservation(later + timedelta(seconds=30), (2.0,), 80))
    assert not engine.evaluate_candidate(
        (2.0,), as_of_utc=WALL - timedelta(seconds=1), roundtrip_cost_bps=1
    ).disarmed


def test_cost_bridge_matches_per_side_tca_and_weak_gate() -> None:
    cost = risk.roundtrip_cost_from_per_side_bps(float(tca.TCA_CALIBRATED_COST_BPS_1X))
    assert cost == 13.74
    engine = risk.TimeSeriesConformalDisarmer().fit(_history())
    weak = engine.evaluate_candidate((0.5,), as_of_utc=START, roundtrip_cost_bps=cost)
    assert weak.disarmed and weak.cost_floor_bps == 27.48 and not weak.order_eligible
    assert weak.disarm_reason == "CONFORMAL_LOWER_BOUND_BELOW_COST"
    for invalid in (-1, math.nan, math.inf, 1e308):
        with pytest.raises(ValueError):
            risk.roundtrip_cost_from_per_side_bps(invalid)


def test_sequential_clocks_fail_closed_and_reject_refit_leakage() -> None:
    rows = _history()
    with pytest.raises(ValueError):
        risk.TimeSeriesConformalDisarmer(fit_cutoff_utc=LATE)
    engine = risk.TimeSeriesConformalDisarmer().fit(rows)
    engine.evaluate_candidate(
        rows[-1].features, as_of_utc=START - timedelta(seconds=1), roundtrip_cost_bps=1
    )
    for invalid in (LATE, rows[-1].ts_utc, rows[0].ts_utc, START.replace(tzinfo=None)):
        with pytest.raises(ValueError):
            engine.update(replace(rows[-1], ts_utc=invalid))
    with pytest.raises(ValueError):
        engine.update(risk.BreakoutObservation(START, (0.0,), math.nan))
    engine.update(replace(rows[-1], ts_utc=START))
    with pytest.raises(ValueError):
        engine.evaluate_candidate((2.0,), as_of_utc=START, roundtrip_cost_bps=1)
    for bad in (LATE, rows[-2].ts_utc):
        with pytest.raises(ValueError):
            engine.fit([*rows[:-1], replace(rows[-1], ts_utc=bad)])
        result = engine.evaluate_candidate((2.0,), as_of_utc=WALL, roundtrip_cost_bps=1)
        assert result.disarmed and result.calibration_samples == 0 and not result.order_eligible


def _panel() -> pl.DataFrame:
    returns = np.random.default_rng(42).normal(size=(128, 11)) * 0.005
    return pl.DataFrame(returns, schema=[code for code, _, _ in GICS_SECTORS]).with_columns(
        ts_utc=pl.Series([START - timedelta(days=128 - i) for i in range(128)])
    )


def _shadow() -> list[risk.ShadowObservation]:
    # Realized net bps +6, -5, +12, +38. Only the third hits the gross limit.
    return [
        risk.ShadowObservation(
            as_of_utc=START + timedelta(minutes=i),
            outcome=risk.BreakoutObservation(START + timedelta(minutes=i, seconds=30), (x,), gross),
            sector=sector,
            per_side_bps=1.0,
            live_sector_gross_pct=Decimal(exposure),
        )
        for i, (x, gross, sector, exposure) in enumerate(
            [(0.0, 8, "XLK", 0), (1.0, -3, "XLE", 0), (1.0, 14, "XLK", 99), (1.0, 40, "XLK", 0)]
        )
    ]


def test_four_arm_walk_forward_metrics_and_digest() -> None:
    report = risk.run_four_arm_shadow_ablation(_history(), _shadow(), sector_returns=_panel())
    repeat = risk.run_four_arm_shadow_ablation(_history(), _shadow(), sector_returns=_panel())
    assert report == repeat and not report.order_eligible
    assert report.unconditional_interval_coverage == 1 / 4
    assert report.bounded_hits == 1 and report.bounded_count == 4
    assert report.bounded_coverage == 0.25 and report.unbounded_count == 0
    assert report.config == {
        "gamma": 0.02,
        "confidence_level": 0.8,
        "n_resamplings": 60,
        "random_state": 24,
        "fit_cutoff_utc": WALL.isoformat(),
        "mapie_version": version("mapie"),
    }
    data = asdict(report)
    digest = data.pop("report_sha256")
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    assert digest == hashlib.sha256(raw).hexdigest()
    expected = {
        # count, mean net, coverage, missed gains, largest sector share
        "baseline": (4, 12.75, 1 / 4, 0, 3 / 4),
        "mapie_only": (3, 15, 1 / 3, 6, 2 / 3),
        "sector_cap_only": (3, 13, 1 / 3, 12, 2 / 3),
        "combined": (2, 16.5, 1 / 2, 18, 1 / 2),
    }
    assert report.arms.keys() == expected.keys()
    for name, arm in report.arms.items():
        count, mean, coverage, rejected, concentration = expected[name]
        assert arm.accepted_count == count and not arm.order_eligible
        assert arm.net_expectancy_bps == mean
        assert arm.size_weighted_expectancy_bps == mean
        assert arm.empirical_coverage == pytest.approx(coverage)
        assert arm.false_rejection_cost_bps == rejected
        assert arm.max_drawdown_bps == 5
        assert arm.sector_concentration == pytest.approx(concentration)


def test_report_binds_inputs_and_config_even_with_identical_metrics() -> None:
    history, rows, panel = _history(), _shadow()[:1], _panel().head(1)
    replay = risk.run_four_arm_shadow_ablation
    base = replay(history, rows, sector_returns=panel)
    shifted = replace(history[0], ts_utc=history[0].ts_utc - timedelta(seconds=1))
    variants = [
        replay([shifted, *history[1:]], rows, sector_returns=panel),
        replay(history, [replace(rows[0], sector="XLE")], sector_returns=panel),
        replay(history, rows, sector_returns=panel.with_columns(XLK=pl.lit(0.0))),
    ]
    assert len(bytes.fromhex(base.input_digest_sha256)) == 32
    for other in variants:
        assert other.arms == base.arms
        assert other.input_digest_sha256 != base.input_digest_sha256
        assert other.report_sha256 != base.report_sha256
    changed = replay(history, rows, sector_returns=panel, gamma=0.05)
    assert changed.arms == base.arms and changed.config["gamma"] == 0.05
    assert changed.input_digest_sha256 == base.input_digest_sha256
    assert changed.report_sha256 != base.report_sha256


@pytest.mark.parametrize("bound", ["lower_bound_bps", "upper_bound_bps"])
def test_shadow_interval_endpoints_are_misses(bound: str) -> None:
    row = _shadow()[1]
    forecast = (
        risk.TimeSeriesConformalDisarmer()
        .fit(_history())
        .evaluate_candidate(row.outcome.features, as_of_utc=row.as_of_utc, roundtrip_cost_bps=2)
    )
    endpoint = getattr(forecast, bound)
    assert endpoint is not None
    row = replace(row, outcome=replace(row.outcome, target_bps=endpoint))
    report = risk.run_four_arm_shadow_ablation(_history(), [row], sector_returns=_panel().head(1))
    assert report.arms["mapie_only"].accepted_count == 1
    assert report.arms["mapie_only"].empirical_coverage == 0
    assert report.unconditional_interval_coverage == 0


def test_shadow_fractional_size_normalizes_expectancy() -> None:
    report = risk.run_four_arm_shadow_ablation(
        _history(), _shadow()[:1], sector_returns=_panel(), proposed_gross_pct=Decimal(100)
    )
    capped = report.arms["sector_cap_only"]
    assert capped.net_expectancy_bps is not None and 0 < capped.net_expectancy_bps < 6
    assert capped.size_weighted_expectancy_bps == 6


@pytest.mark.parametrize("size", ["-0.01", "1.01", "NaN"])
def test_shadow_rejects_invalid_size(size: str) -> None:
    with pytest.raises(ValueError, match="size"):
        risk._ShadowTotals().observe("XLK", Decimal(size), Decimal(1), True)


def test_shadow_rejects_future_labels_and_sector_data() -> None:
    rows = _shadow()
    first = rows[0]
    for bad in (first.as_of_utc - timedelta(seconds=1), first.as_of_utc, rows[1].as_of_utc, LATE):
        rows[0] = replace(first, outcome=replace(first.outcome, ts_utc=bad))
        with pytest.raises(ValueError):
            risk.run_four_arm_shadow_ablation(_history(), rows, sector_returns=_panel())
    with pytest.raises(ValueError):
        risk.run_four_arm_shadow_ablation(
            _history(), _shadow(), sector_returns=_panel().with_columns(ts_utc=pl.lit(WALL))
        )


def test_shadow_counts_unbounded_coverage_without_admitting_orders() -> None:
    # Eleven consecutive misses at gamma=.02 put MAPIE's next interval at (-inf, inf).
    rows = [
        risk.ShadowObservation(
            as_of_utc=START + timedelta(minutes=i),
            outcome=risk.BreakoutObservation(
                START + timedelta(minutes=i, seconds=30), (2.0,), -100
            ),
            sector="XLK",
            per_side_bps=1.0,
        )
        for i in range(12)
    ]
    report = risk.run_four_arm_shadow_ablation(_history(), rows, sector_returns=_panel().head(1))
    baseline = report.arms["baseline"]
    assert baseline.accepted_count == report.observation_count == 12
    assert report.unbounded_count == 1
    assert baseline.bounded_count == report.bounded_count == 11
    assert baseline.bounded_hits == report.bounded_hits == 0
    assert baseline.empirical_coverage == report.bounded_coverage == 0.0
    assert report.arms["mapie_only"].bounded_count == 11
    assert report.unconditional_interval_coverage == 1 / 12
    assert report.arms["mapie_only"].accepted_count == 11
    assert report.arms["mapie_only"].max_drawdown_bps == 1122
    assert report.arms["combined"].accepted_count == 0
    assert report.arms["combined"].net_expectancy_bps is None
    assert report.arms["combined"].size_weighted_expectancy_bps is None
    valid = risk.run_four_arm_shadow_ablation(_history(), rows, sector_returns=_panel())
    assert valid.sector_fit_available
    assert valid.arms["combined"].accepted_count == 11
    for arm in valid.arms.values():
        assert arm.bounded_hits == 0 and arm.bounded_count == 11
        assert arm.empirical_coverage == 0 and not arm.order_eligible


def test_aci_forecast_and_outcome_pairing() -> None:
    with pytest.raises(ValueError):
        risk.TimeSeriesConformalDisarmer(gamma=True)
    cutoff = START + timedelta(minutes=1)
    offset = timezone(timedelta(hours=3))
    engine = risk.TimeSeriesConformalDisarmer(fit_cutoff_utc=cutoff)
    rows = _history()
    for fitted in (False, True):
        if fitted:
            engine.fit(rows)
        for invalid in (START.replace(tzinfo=None), WALL, LATE):
            with pytest.raises(ValueError):
                engine.evaluate_candidate((2.0,), as_of_utc=invalid, roundtrip_cost_bps=1)
    with pytest.raises(ValueError):
        engine.evaluate_candidate((2.0,), as_of_utc=cutoff, roundtrip_cost_bps=1)
    bad_forecast = engine.evaluate_candidate((math.nan,), as_of_utc=START, roundtrip_cost_bps=1)
    assert bad_forecast.disarmed and not bad_forecast.order_eligible
    label = risk.BreakoutObservation(cutoff.astimezone(offset), (2.0,), 80.0)
    with pytest.raises(ValueError):
        engine.update(label)
    verdict = engine.evaluate_candidate(
        (2.0,), as_of_utc=START.astimezone(offset), roundtrip_cost_bps=1
    )
    assert verdict.as_of_utc.tzinfo is UTC and verdict.last_label_utc == rows[-1].ts_utc
    for bad in (START, START - timedelta(seconds=1), START + timedelta(seconds=1)):
        with pytest.raises(ValueError):
            engine.evaluate_candidate((2.0,), as_of_utc=bad, roundtrip_cost_bps=1)
    for invalid_label in (
        replace(label, features=(1.0,)),
        replace(label, ts_utc=START.astimezone(offset)),
        replace(label, ts_utc=START - timedelta(seconds=1)),
        replace(label, ts_utc=WALL),
        replace(label, ts_utc=cutoff.replace(tzinfo=None)),
    ):
        with pytest.raises(ValueError):
            engine.update(invalid_label)
    engine.update(label)
    with pytest.raises(ValueError):
        engine.update(label)
    engine.fit(rows).evaluate_candidate((2.0,), as_of_utc=START, roundtrip_cost_bps=1)
    engine.fit(rows)
    with pytest.raises(ValueError):
        engine.update(label)


def test_aci_adaptation_error_clears_state(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("interrupted adaptation")

    engine = risk.TimeSeriesConformalDisarmer().fit(_history())
    engine.evaluate_candidate((2.0,), as_of_utc=START, roundtrip_cost_bps=1)
    monkeypatch.setattr(TimeSeriesRegressor, "adapt_conformal_inference", fail)
    outcome = risk.BreakoutObservation(START + timedelta(seconds=1), (2.0,), 80.0)
    with pytest.raises(RuntimeError, match="interrupted"):
        engine.update(outcome)
    with pytest.raises(ValueError):
        engine.update(outcome)
    verdict = engine.evaluate_candidate((2.0,), as_of_utc=START, roundtrip_cost_bps=1)
    assert verdict.disarmed and verdict.disarm_reason == "CONFORMAL_UNCALIBRATED"
    assert verdict.last_label_utc is None and verdict.calibration_samples == 0


def test_shadow_empty_arm_is_not_an_observed_miss() -> None:
    only_unbounded = risk._ShadowTotals()
    only_unbounded.observe("XLK", Decimal(1), Decimal(-1), None)
    metrics = only_unbounded.metrics()
    assert metrics.accepted_count == 1 and metrics.bounded_count == 0
    assert metrics.empirical_coverage is None
    for n in (1, 128):
        report = risk.run_four_arm_shadow_ablation(
            _history(), _shadow()[:1], sector_returns=_panel().head(n)
        )
        assert report.sector_fit_available is (n == 128)
        assert report.observation_count == report.bounded_count == 1
        assert report.bounded_hits == report.unbounded_count == 0
        assert report.arms["baseline"].empirical_coverage == 0.0
        assert report.arms["sector_cap_only"].accepted_count == int(n == 128)
        for name in ("mapie_only", "combined"):
            arm = report.arms[name]
            assert arm.accepted_count == arm.bounded_count == arm.bounded_hits == 0
            assert arm.net_expectancy_bps is arm.size_weighted_expectancy_bps is None
            assert arm.empirical_coverage is arm.sector_concentration is None
            assert not arm.order_eligible


def _trades() -> list[dict[str, object]]:
    return [
        dict(
            roundtrip_id="a",
            origin="scanner",
            symbol="ABC",
            side="SHORT",
            realized_pnl_usd="11",
            notional_usd=6000,
        ),
        dict(
            roundtrip_id="b",
            origin="owner",
            symbol="DEF",
            side="LONG",
            realized_pnl_usd=-10,
            notional_usd=4000,
        ),
    ]


def _scope() -> tca.LedgerScope:
    return tca.LedgerScope(
        account_sha256=hashlib.sha256(str(UUID(int=1)).encode()).hexdigest(),
        start=START,
        end=WALL,
    )


def _receipt(*, empty: bool = False) -> tca.LedgerReceipt:
    # Build the expected export independently of the computed metrics and counts.
    trades = [] if empty else _trades()
    rows = (
        []
        if empty
        else [
            row.model_dump(mode="json") if isinstance(row, NonTradeActivity) else row
            for row in _activities()
        ]
    )
    raw = json.dumps(
        {"scope": _scope().model_dump(mode="json"), "roundtrips": trades, "activities": rows},
        sort_keys=True,
        separators=(",", ":"),
    )
    return tca.LedgerReceipt(
        scope=_scope(),
        captured_at=datetime.now(UTC),
        complete=True,
        input_digest_sha256=hashlib.sha256(raw.encode()).hexdigest(),
        roundtrip_count=len(trades),
        activity_count=len(rows),
    )


def test_export_receipt_reconciliation(tmp_path: Path) -> None:
    compute = tca.compute_gross_and_net_profit_factor
    scope = _scope()
    empty = compute([], [], scope=scope)
    receipt = _receipt(empty=True)
    other = scope.model_copy(update={"account_sha256": "a" * 64})
    shorter = scope.model_copy(update={"start": START + timedelta(seconds=1)})
    assert len({compute([], [], scope=s).input_digest_sha256 for s in (scope, other, shorter)}) == 3
    with pytest.raises(ValueError, match="outside"):
        compute(_trades(), [_posting("PTC", -1)], scope=other)
    with pytest.raises(ValueError, match="outside"):
        compute(_trades(), [{"activity_type": "CSD", "date": "2026-09-30"}], scope=scope)
    for change in (
        {"scope": other},
        {"scope": shorter},
        {"complete": False},
        {"activity_count": 1},
        {"roundtrip_count": 1},
        {"input_digest_sha256": _accounting().input_digest_sha256},
        {"captured_at": datetime.now(UTC) - timedelta(hours=1)},
        {"captured_at": datetime.now(UTC) + timedelta(hours=1)},
    ):
        with pytest.raises(ValueError, match="unavailable"):
            tca.log_adr0045_mlflow_evidence(
                empty,
                ledger_receipt=receipt.model_copy(update=change),
                tracking_uri=(tmp_path / "tracker").as_uri(),
                experiment_name="invalid",
                run_name="invalid",
                artifact_dir=tmp_path / "stage",
            )
    assert not list(tmp_path.iterdir())


def test_mlflow_unverified_destinations(tmp_path: Path) -> None:
    for uri in ("mlflow-artifacts:/proxy", "http://127.0.0.1:5000/artifacts"):
        with pytest.raises(ValueError, match="artifact URI"):
            tca._require_local_mlflow_uri(uri, artifact=True)
    for uri in ("file:///mnt/z/stage", "file:///mnt/%63/stage", "/mnt/d/tracker"):
        with pytest.raises(ValueError, match="native"):
            tca._require_local_mlflow_uri(uri)
    with pytest.raises(ValueError, match="native"):
        tca.log_adr0045_mlflow_evidence(
            _accounting(),
            tracking_uri=(tmp_path / "tracker").as_uri(),
            experiment_name="invalid",
            run_name="invalid",
            artifact_dir=Path("//host/share"),
        )
    assert not list(tmp_path.iterdir())


def test_run_artifact_redirect_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient
    from mlflow.entities import RunInfo

    uri = (tmp_path / "tracker").as_uri()
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("redirect")
    with monkeypatch.context() as patch:
        patch.setattr(RunInfo, "artifact_uri", property(lambda _: "mlflow-artifacts:/redirect"))
        with pytest.raises(ValueError, match="artifact URI"):
            tca.log_adr0045_mlflow_evidence(
                _accounting(),
                ledger_receipt=_receipt(),
                tracking_uri=uri,
                experiment_name="redirect",
                run_name="redirect",
                artifact_dir=tmp_path / "stage",
            )
    [run] = client.search_runs([experiment_id])
    assert run.info.status == "FAILED" and not run.data.metrics


def _activities() -> list[dict[str, object] | NonTradeActivity]:
    etb = NonTradeActivity(
        id="etb",
        account_id=UUID(int=1),
        activity_type="FEE",
        date=START.date(),
        net_amount=-1.5,
        description="ETB stock borrow fee",
        symbol="ABC",
    )
    return [
        etb,
        {"activity_type": "INT", "net_amount": "-0.25"},
        {"activity_type": "BORROW", "net_amount": "-0.25", "origin": "scanner"},
        {"activity_type": "SEC", "net_amount": "-0.40", "roundtrip_id": "b"},
        {"activity_type": "TAF", "net_amount": "-0.10", "origin": "owner"},
        {"activity_type": "CFEE", "net_amount": "-0.55", "symbol": "ABC"},
        {"activity_type": "FEE", "net_amount": "+0.05", "symbol": "ABC"},
        {"activity_type": "FILL", "net_amount": "-6000"},
    ]


def _accounting() -> tca.NetProfitFactorSummary:
    return tca.compute_gross_and_net_profit_factor(_trades(), _activities(), scope=_scope())


def _posting(kind: str, cash: float, description: str = "") -> NonTradeActivity:
    return NonTradeActivity(
        id=f"{kind}-{cash}",
        account_id=UUID(int=1),
        activity_type=kind,
        date=START.date(),
        net_amount=cash,
        description=description,
    )


@pytest.mark.parametrize("kind", ["PTC", "PTR", "DIVFEE", "INTNRA", "INTTW"])
def test_signed_alpaca_posting(kind: str) -> None:
    trades = _trades()
    trades[0]["realized_pnl_usd"] = 20
    cash = 2.5 if kind == "PTR" else -2.5
    result = tca.compute_gross_and_net_profit_factor(trades, [_posting(kind, cash)])
    assert result.gross_pf == 2
    assert result.total_fees_usd == -cash
    assert result.net_pf == pytest.approx((20 + cash * 0.6) / (10 - cash * 0.4))
    assert result.by_origin["owner"].total_fees_usd == -cash * 0.4


@pytest.mark.parametrize(
    "description", ["HTB locate / short loan fee", "Hard-to-borrow", "Stock loan reversal"]
)
def test_short_fee_and_reversal(description: str) -> None:
    compute = tca.compute_gross_and_net_profit_factor
    debit = _posting("FEE", -2.5, description)
    credit = _posting("FEE", 0.5, description)
    result = compute(_trades(), [debit, credit, _posting("FEE", -1, "regulatory fee")])
    assert result.total_borrow_usd == result.by_origin["scanner"].total_borrow_usd == 2
    assert result.by_origin["owner"].total_fees_usd == 0.4
    with pytest.raises(ValueError, match="attributed"):
        compute([_trades()[1]], [credit])
    with pytest.raises(ValueError, match="attributed"):
        compute(_trades(), [debit.model_copy(update={"symbol": "DEF"})])


@pytest.mark.parametrize("kind", ["MISC", "JNLC", "UNMAPPED"])
def test_uncertain_cash_flow(kind: str) -> None:
    compute = tca.compute_gross_and_net_profit_factor
    with pytest.raises(ValueError, match="activity"):
        compute(_trades(), [{"activity_type": kind, "net_amount": -1}])
    result = compute(_trades(), [_posting("CSD", 100), _posting("DIV", 2)])
    assert result.total_fees_usd == 0 and result.net_pf == result.gross_pf


def test_unconfirmed_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    with pytest.raises(ValueError, match="unavailable"):
        tca.log_adr0045_mlflow_evidence(
            tca.compute_gross_and_net_profit_factor([], []),
            tracking_uri=(tmp_path / "tracker").as_uri(),
            experiment_name="missing",
            run_name="empty",
            artifact_dir=tmp_path / "stage",
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("target", ["stage", "tracker", "experiment"])
@pytest.mark.parametrize("redirect", [False, True])
def test_mlflow_mount_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str, redirect: bool
) -> None:
    from mlflow import MlflowClient

    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    foreign = tmp_path / "foreign mount"
    foreign.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(foreign, target_is_directory=True)
    root = alias if redirect else foreign
    stage = (root if target == "stage" else tmp_path) / "stage"
    tracker = (root if target == "tracker" else tmp_path) / "tracker"
    uri = tracker.as_uri()
    if target == "experiment":
        client = MlflowClient(tracking_uri=uri)
        experiment = client.create_experiment("test", artifact_location=(root / "art").as_uri())

    read = Path.read_text

    def mounts(path: Path, *, encoding: str | None = None, errors: str | None = None) -> str:
        if path == Path("/proc/self/mountinfo"):
            mount = str(foreign.resolve()).replace(" ", r"\040")
            return f"1 0 0:0 / / rw - ext4 dev rw\n2 1 0:1 / {mount} rw - 9p drvfs rw\n"
        return read(path, encoding=encoding, errors=errors)

    # Explicit mountinfo selects this Linux fixture on Darwin as well.
    monkeypatch.setenv("TIER0_MOUNTINFO_PATH", "/proc/self/mountinfo")
    monkeypatch.setattr(Path, "read_text", mounts)
    with pytest.raises(ValueError, match="native"):
        tca.log_adr0045_mlflow_evidence(
            _accounting(),
            ledger_receipt=_receipt(),
            tracking_uri=uri,
            experiment_name="test",
            run_name="test",
            artifact_dir=stage,
        )
    assert not stage.exists() and not list(foreign.iterdir())
    if target == "experiment":
        assert not client.search_runs([experiment])
    else:
        assert not tracker.exists()


def test_net_pf_etb_regulatory_fees_and_origin_reconciliation() -> None:
    result = _accounting()
    assert result.roundtrip_count == 2 and not result.order_eligible
    assert (result.gross_profit_usd, result.gross_loss_usd, result.gross_pf) == (11, 10, 1.1)
    # The $0.25 interest debit splits $0.15 / $0.10 by entry notional.
    assert (result.total_fees_usd, result.total_borrow_usd, result.fee_drag_bps) == (1.25, 1.75, 3)
    assert (result.net_profit_usd, result.net_loss_usd) == (8.6, 10.6)
    assert result.net_pf == pytest.approx(8.6 / 10.6)
    assert result.by_origin["scanner"].net_profit_usd == 8.6
    assert result.by_origin["scanner"].total_borrow_usd == 1.75
    assert result.by_origin["owner"].net_loss_usd == 10.6
    assert result.by_origin["owner"].total_fees_usd == 0.6


def test_all_long_interest_and_stock_borrow_attribution() -> None:
    trades = [{**row, "side": "LONG"} for row in _trades()]
    compute = tca.compute_gross_and_net_profit_factor
    result = compute(
        trades,
        [
            {"activity_type": "INT", "net_amount": "-1.25"},
            {"activity_type": "INT", "net_amount": "0.25"},
        ],
    )
    assert result.total_borrow_usd == 0
    assert result.by_origin["scanner"].total_fees_usd == 0.6
    assert result.by_origin["owner"].total_fees_usd == 0.4
    for side in ("LONG", "BUY", "UNKNOWN"):
        with pytest.raises(ValueError, match="attributed"):
            compute([{**trades[0], "side": side}], [{"activity_type": "BORROW", "amount": 1}])


@pytest.mark.parametrize("field", ["amount_usd", "amount"])
def test_signed_charge_reversals_and_in_kind_cfee(field: str) -> None:
    result = tca.compute_gross_and_net_profit_factor(
        _trades(),
        [
            {"activity_type": "FEE", field: "-1.5"},
            {"activity_type": "BORROW", field: "-0.25"},
            {"activity_type": "CFEE", "net_amount": None, "amount_usd": 0.5},
            {"activity_type": "CFEE", "net_amount": None, "qty": "-0.1", "symbol": "ETHUSD"},
        ],
    )
    assert result.total_fees_usd == -1
    assert result.total_borrow_usd == -0.25
    assert result.net_profit_usd == 11.85 and result.net_loss_usd == 9.6


def test_pf_zero_denominators_and_costs_crossing_zero() -> None:
    compute = tca.compute_gross_and_net_profit_factor
    empty = compute([], [])
    assert empty.roundtrip_count == 0 and empty.by_origin == {}
    assert empty.gross_pf is empty.net_pf is None
    assert empty.fee_drag_bps is None and not empty.order_eligible
    trades = _trades()
    trades[1]["realized_pnl_usd"] = "0.10"
    result = compute(trades, [{"activity_type": "FEE", "net_amount": "-1"}])
    assert result.gross_pf is None
    assert result.net_profit_usd == 10.4 and result.net_loss_usd == 0.3
    assert result.net_pf == pytest.approx(10.4 / 0.3)
    assert result.by_origin["owner"].total_fees_usd == 0.4
    assert compute([{"realized_pnl_usd": 2}], []).net_pf is None


def test_bad_accounting_evidence_is_rejected() -> None:
    fee = {"activity_type": "SEC", "net_amount": "-1", "id": "once"}
    for bad in ({}, {"realized_pnl_usd": math.inf}, {"realized_pnl_usd": True}):
        with pytest.raises(ValueError):
            tca.compute_gross_and_net_profit_factor([bad], [])
    for invalid in (
        [fee, fee],
        [dict(fee, net_amount="NaN")],
        [dict(fee, roundtrip_id="unknown")],
        [{"activity_type": "TAF"}],
    ):
        with pytest.raises(ValueError):
            tca.compute_gross_and_net_profit_factor(_trades(), invalid)


def test_account_costs_without_notionals_and_invalid_attribution() -> None:
    compute = tca.compute_gross_and_net_profit_factor
    trades = [{"entry_origin": "test", "realized_pnl_usd": pnl} for pnl in ("1.2", "-2")]
    result = compute(trades, [{"activity_type": "CFEE", "amount_usd": 1}])
    assert result.by_origin["test"].fee_drag_bps is None
    assert (result.net_profit_usd, result.net_loss_usd) == (0.7, 2.5)
    with pytest.raises(ValueError):
        compute(_trades() * 2, [])
    with pytest.raises(ValueError):
        compute(_trades(), [{"activity_type": "BORROW", "net_amount": -10, "origin": "owner"}])
    with pytest.raises(ValueError):
        compute([{**_trades()[0], "notional_usd": 0}], [])


@pytest.mark.parametrize(
    "uri",
    [
        "https://example.invalid/mlflow",
        "http://localhost.example.invalid",
        "http://127.0.0.1@example.invalid",
        "https://example.invalid@localhost",
        "file://example.invalid/mlruns",
        "//example.invalid/mlruns",
        r"\\example.invalid\mlruns",
        "databricks",
        "s3://bucket/mlruns",
    ],
)
def test_mlflow_refuses_remote_tracking_before_staging(
    uri: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_client(*args: object, **kwargs: object) -> None:
        pytest.fail("untrusted URI reached MLflow")

    monkeypatch.setattr("mlflow.MlflowClient", unexpected_client)
    with pytest.raises(ValueError, match="tracking URI"):
        tca.log_adr0045_mlflow_evidence(
            _accounting(),
            ledger_receipt=_receipt(),
            tracking_uri=uri,
            experiment_name="test",
            run_name="test",
            artifact_dir=tmp_path / "evidence",
        )
    assert not (tmp_path / "evidence").exists()


@pytest.mark.parametrize("uri", ["http://127.0.0.1:5000", "https://localhost/mlflow", "./mlruns"])
def test_mlflow_permits_local_tracking(uri: str) -> None:
    tca._require_local_mlflow_uri(uri)


def test_mlflow_refuses_remote_artifact_store_on_local_tracker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient

    uri = (tmp_path / "mlruns").as_uri()
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment(
        "remote", artifact_location="https://example.invalid/data"
    )

    def unexpected_upload(*args: object, **kwargs: object) -> None:
        pytest.fail("off-host artifact upload attempted")

    monkeypatch.setattr(MlflowClient, "log_artifact", unexpected_upload)
    with pytest.raises(ValueError, match="artifact URI"):
        tca.log_adr0045_mlflow_evidence(
            _accounting(),
            ledger_receipt=_receipt(),
            tracking_uri=uri,
            experiment_name="remote",
            run_name="test",
            artifact_dir=tmp_path / "evidence",
        )
    assert not (tmp_path / "evidence").exists()
    assert not client.search_runs([experiment_id])


def test_mlflow_refuses_deleted_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient

    uri = str(tmp_path / "mlruns")
    client = MlflowClient(tracking_uri=uri)
    client.delete_experiment(client.create_experiment("deleted"))
    with pytest.raises(ValueError, match="deleted"):
        tca.log_adr0045_mlflow_evidence(
            _accounting(),
            ledger_receipt=_receipt(),
            tracking_uri=uri,
            experiment_name="deleted",
            run_name="test",
            artifact_dir=tmp_path / "evidence",
        )
    assert not (tmp_path / "evidence").exists()


def test_mlflow_fails_run_on_artifact_corruption(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient

    uri = (tmp_path / "mlruns").as_uri()
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment("corrupt")
    download = MlflowClient.download_artifacts

    def corrupted_download(
        self: MlflowClient, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        artifact = download(self, run_id, path, dst_path)
        Path(artifact).write_bytes(Path(artifact).read_bytes() + b" ")
        return artifact

    monkeypatch.setattr(MlflowClient, "download_artifacts", corrupted_download)
    with pytest.raises(ValueError, match="digest"):
        tca.log_adr0045_mlflow_evidence(
            _accounting(),
            ledger_receipt=_receipt(),
            tracking_uri=uri,
            experiment_name="corrupt",
            run_name="test",
            artifact_dir=tmp_path / "evidence",
        )
    [run] = client.search_runs([experiment_id])
    assert run.info.status == "FAILED"


def test_account_input_fingerprint_distinguishes_equal_summaries() -> None:
    compute = tca.compute_gross_and_net_profit_factor
    fee = {"activity_type": "FEE", "amount": 1, "id": "first"}
    a = compute(_trades(), [fee])
    b = compute(_trades(), [dict(fee, id="second")])
    assert a.by_origin == b.by_origin and a.input_digest_sha256 != b.input_digest_sha256
    assert compute(_trades(), [dict(reversed(fee.items()))]) == a


def test_local_mlflow_run_and_manifest_artifact_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient, get_tracking_uri

    previous = get_tracking_uri()
    uri = (tmp_path / "mlruns").as_uri()
    summary = _accounting()
    client = MlflowClient(tracking_uri=uri)
    for name in ("first", "repeat"):
        receipt = tca.log_adr0045_mlflow_evidence(
            summary,
            ledger_receipt=_receipt(),
            tracking_uri=uri,
            experiment_name="wave24",
            run_name=name,
            artifact_dir=tmp_path / "evidence",
        )
        assert receipt.schema_version == "tier0.adr0045-evidence.v1" and not receipt.order_eligible
        run = client.get_run(receipt.mlflow_run_id)
        assert run.info.status == "FINISHED" and run.info.run_name == name
        assert run.data.metrics == pytest.approx(
            {"roundtrip_count": 2, "gross_pf": 1.1, "net_pf": 8.6 / 10.6, "fee_drag_bps": 3}
        )
        artifact = client.download_artifacts(receipt.mlflow_run_id, receipt.artifact_path)
        raw = Path(artifact).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == receipt.artifact_sha256
        assert (tmp_path / "evidence" / receipt.artifact_path).read_bytes() == raw
        payload = json.loads(raw)
        assert payload["ledger_receipt"] == receipt.ledger_receipt.model_dump(mode="json")
        assert str(UUID(int=1)).encode() not in raw
        assert payload["schema_version"] == receipt.schema_version
        assert payload["order_eligible"] is payload["live_execution_enabled"] is False
        assert payload["summary"]["by_origin"]["scanner"]["net_profit_usd"] == 8.6
        assert payload["experiment_id"] == receipt.experiment_id == run.info.experiment_id
        assert payload["tracking_uri"] == receipt.tracking_uri == uri
        assert (
            payload["input_digest_sha256"]
            == receipt.input_digest_sha256
            == summary.input_digest_sha256
        )
        assert len(bytes.fromhex(receipt.input_digest_sha256)) == 32
        assert receipt.artifact_path == f"adr0045-{receipt.artifact_sha256}.json"
        assert (
            json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
        ).encode() == raw
        Evidence(kind="mlflow_run", ref=receipt.mlflow_run_id)
        Evidence(kind="artifact", ref=receipt.artifact_path, sha256=receipt.artifact_sha256)
    assert get_tracking_uri() == previous


def test_mlflow_undefined_pf_remains_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient

    uri = str(tmp_path / "mlruns")
    receipt = tca.log_adr0045_mlflow_evidence(
        tca.compute_gross_and_net_profit_factor([], [], scope=_scope()),
        ledger_receipt=_receipt(empty=True),
        tracking_uri=uri,
        experiment_name="empty",
        run_name="empty",
        artifact_dir=tmp_path,
    )
    run = MlflowClient(tracking_uri=uri).get_run(receipt.mlflow_run_id)
    assert run.data.metrics == {"roundtrip_count": 0}
    summary = json.loads((tmp_path / receipt.artifact_path).read_bytes())["summary"]
    assert summary["gross_pf"] is summary["net_pf"] is summary["fee_drag_bps"] is None
    assert receipt.ledger_receipt.complete and receipt.ledger_receipt.activity_count == 0


def test_risk_kernel_sha256() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
