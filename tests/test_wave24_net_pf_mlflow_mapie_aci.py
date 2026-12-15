"""Offline replay, account ledger and ADR-0045 evidence contracts."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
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
            edge = engine.evaluate_candidate((2.0,), as_of_utc=now, roundtrip_cost_bps=previous / 2)
            assert edge.disarmed and edge.order_eligible is False
            reference.adapt_conformal_inference(
                np.array([[2.0]]), np.array([-100.0]), gamma=0.05, confidence_level=0.8
            )
            engine.update(risk.BreakoutObservation(now, (2.0,), -100.0))


def test_aci_disarms_an_unbounded_forecast_and_recovers() -> None:
    engine = risk.TimeSeriesConformalDisarmer(gamma=0.25).fit(_history())
    engine.update(risk.BreakoutObservation(START, (2.0,), -100))
    later = START + timedelta(minutes=1)
    verdict = engine.evaluate_candidate((2.0,), as_of_utc=later, roundtrip_cost_bps=1)
    assert verdict.disarmed and not verdict.order_eligible
    assert verdict.disarm_reason == "CONFORMAL_UNBOUNDED_INTERVAL"
    engine.update(risk.BreakoutObservation(later, (2.0,), 80))
    assert not engine.evaluate_candidate((2.0,), as_of_utc=WALL, roundtrip_cost_bps=1).disarmed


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
        assert arm.empirical_coverage == pytest.approx(coverage)
        assert arm.false_rejection_cost_bps == rejected
        assert arm.max_drawdown_bps == 5
        assert arm.sector_concentration == pytest.approx(concentration)


def test_shadow_rejects_future_labels_and_sector_data() -> None:
    rows = _shadow()
    first = rows[0]
    for bad in (first.as_of_utc - timedelta(seconds=1), rows[1].as_of_utc, LATE):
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
            outcome=risk.BreakoutObservation(START + timedelta(minutes=i), (2.0,), -100),
            sector="XLK",
            per_side_bps=1.0,
        )
        for i in range(12)
    ]
    report = risk.run_four_arm_shadow_ablation(_history(), rows, sector_returns=_panel().head(1))
    assert report.arms["baseline"].empirical_coverage == 1 / 12
    assert report.arms["mapie_only"].accepted_count == 11
    assert report.arms["mapie_only"].max_drawdown_bps == 1122
    assert report.arms["combined"].accepted_count == 0
    assert report.arms["combined"].net_expectancy_bps == 0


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


def _accounting() -> tca.NetProfitFactorSummary:
    etb = NonTradeActivity(
        id="etb",
        account_id=UUID(int=1),
        activity_type="FEE",
        date=START.date(),
        net_amount=-1.5,
        description="ETB stock borrow fee",
        symbol="ABC",
    )
    return tca.compute_gross_and_net_profit_factor(
        _trades(),
        [
            etb,
            {"activity_type": "INT", "net_amount": "-0.25"},
            {"activity_type": "BORROW", "net_amount": "-0.25", "origin": "scanner"},
            {"activity_type": "SEC", "net_amount": "-0.40", "roundtrip_id": "b"},
            {"activity_type": "TAF", "net_amount": "-0.10", "origin": "owner"},
            {"activity_type": "CFEE", "net_amount": "-0.55", "symbol": "ABC"},
            {"activity_type": "FEE", "net_amount": "+0.05", "symbol": "ABC"},
            {"activity_type": "FILL", "net_amount": "-6000"},
        ],
    )


def test_net_pf_etb_regulatory_fees_and_origin_reconciliation() -> None:
    result = _accounting()
    assert result.roundtrip_count == 2 and not result.order_eligible
    assert (result.gross_profit_usd, result.gross_loss_usd, result.gross_pf) == (11, 10, 1.1)
    assert (result.total_fees_usd, result.total_borrow_usd, result.fee_drag_bps) == (1, 2, 3)
    assert (result.net_profit_usd, result.net_loss_usd) == (8.5, 10.5)
    assert result.net_pf == pytest.approx(8.5 / 10.5)
    assert result.by_origin["scanner"].net_profit_usd == 8.5
    assert result.by_origin["scanner"].total_borrow_usd == 2
    assert result.by_origin["owner"].net_loss_usd == 10.5
    assert result.by_origin["owner"].total_fees_usd == 0.5


def test_pf_zero_denominators_and_costs_crossing_zero() -> None:
    compute = tca.compute_gross_and_net_profit_factor
    empty = compute([], [])
    assert empty.roundtrip_count == 0 and empty.by_origin == {}
    assert empty.gross_pf is empty.net_pf is None
    assert empty.fee_drag_bps == 0 and not empty.order_eligible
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
            tracking_uri=uri,
            experiment_name="wave24",
            run_name=name,
            artifact_dir=tmp_path / "evidence",
        )
        assert receipt.schema_version == "tier0.adr0045-evidence.v1" and not receipt.order_eligible
        run = client.get_run(receipt.mlflow_run_id)
        assert run.info.status == "FINISHED" and run.info.run_name == name
        assert run.data.metrics == pytest.approx(
            {"roundtrip_count": 2, "gross_pf": 1.1, "net_pf": 8.5 / 10.5, "fee_drag_bps": 3}
        )
        artifact = client.download_artifacts(receipt.mlflow_run_id, receipt.artifact_path)
        raw = Path(artifact).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == receipt.artifact_sha256
        assert (tmp_path / "evidence" / receipt.artifact_path).read_bytes() == raw
        payload = json.loads(raw)
        assert payload["schema_version"] == receipt.schema_version
        assert payload["order_eligible"] is payload["live_execution_enabled"] is False
        assert payload["summary"]["by_origin"]["scanner"]["net_profit_usd"] == 8.5
        assert (
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            == raw
        )
        Evidence(kind="mlflow_run", ref=receipt.mlflow_run_id)
        Evidence(kind="artifact", ref=receipt.artifact_path, sha256=receipt.artifact_sha256)
    assert get_tracking_uri() == previous


def test_mlflow_undefined_pf_remains_null(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    from mlflow import MlflowClient

    uri = (tmp_path / "mlruns").as_uri()
    receipt = tca.log_adr0045_mlflow_evidence(
        tca.compute_gross_and_net_profit_factor([], []),
        tracking_uri=uri,
        experiment_name="empty",
        run_name="empty",
        artifact_dir=tmp_path,
    )
    run = MlflowClient(tracking_uri=uri).get_run(receipt.mlflow_run_id)
    assert run.data.metrics == {"roundtrip_count": 0, "fee_drag_bps": 0.0}
    summary = json.loads((tmp_path / receipt.artifact_path).read_bytes())["summary"]
    assert summary["gross_pf"] is summary["net_pf"] is None


def test_risk_kernel_sha256() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
