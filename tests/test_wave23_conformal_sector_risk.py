"""Offline, seeded Wave 23 contracts. No credentials, feeds, brokers or order paths."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from arch import arch_model
from mapie.regression import SplitConformalRegressor
from skfolio.optimization import HierarchicalRiskParity

from tier0_sota.live.all_market_sector_ranker import GICS_SECTORS
from tier0_sota.live.conformal_sector_risk import (
    BreakoutObservation,
    ConformalBreakoutDisarmer,
    SectorRiskCapEngine,
    aggregate_sector_returns_and_exposure,
)

WALL = datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC)
AFTER = WALL + timedelta(microseconds=1)
SECTORS = [code for code, _, _ in GICS_SECTORS]
ZERO = Decimal("0")
ONE = Decimal("1")


def _samples() -> tuple[list[BreakoutObservation], list[BreakoutObservation]]:
    rng = np.random.default_rng(23)
    rows = [
        BreakoutObservation(
            ts_utc=WALL - timedelta(minutes=128 - i),
            features=(float(x), float(y)),
            target_bps=float(40 * x + 3 * y + noise),
        )
        for i, (x, y, noise) in enumerate(rng.normal(size=(128, 3)))
    ]
    return rows[:80], rows[80:]


def test_exact_mapie_interval_and_cost_gate() -> None:
    train, cal = _samples()
    engine = ConformalBreakoutDisarmer(confidence_level=0.84).fit(train, cal)
    reference = SplitConformalRegressor(confidence_level=0.84, prefit=False)
    reference.fit(
        np.array([r.features for r in train]), np.array([r.target_bps for r in train])
    ).conformalize(np.array([r.features for r in cal]), np.array([r.target_bps for r in cal]))
    for features, weak in [((0.2, 0.0), True), ((2.0, 0.0), False)]:
        point, interval = reference.predict_interval(np.array([features]))
        result = engine.evaluate_candidate(features, as_of_utc=WALL, roundtrip_cost_bps=4.0)
        assert result.point_pred_bps == point[0]
        assert result.lower_bound_bps == interval[0, 0, 0]
        assert result.upper_bound_bps == interval[0, 1, 0]
        assert result.disarmed is weak
        assert result.disarm_reason == ("CONFORMAL_LOWER_BOUND_BELOW_COST" if weak else None)
        assert result.cost_floor_bps == 8.0
        assert result.calibration_samples == 48
        assert result.fit_cutoff_utc == WALL
        assert result.order_eligible is False

    # Strict inequality at the threshold, even for a strong candidate.
    edge = engine.evaluate_candidate(
        (2.0, 0.0), as_of_utc=WALL, roundtrip_cost_bps=float(interval[0, 0, 0]) / 2
    )
    assert edge.disarmed and edge.disarm_reason == "CONFORMAL_LOWER_BOUND_BELOW_COST"


@pytest.mark.parametrize("which", ["fit", "calibration"])
@pytest.mark.parametrize("invalid", ["late", "naive", "nan", "inf", "short", "ragged"])
def test_bad_fit_disarms_even_after_a_valid_fit(which: str, invalid: str) -> None:
    train, cal = _samples()
    engine = ConformalBreakoutDisarmer(min_samples=32).fit(train, cal)
    rows = train if which == "fit" else cal
    if invalid == "short":
        del rows[31:]
    else:
        row = rows[7]
        rows[7] = {
            "late": replace(row, ts_utc=AFTER),
            "naive": replace(row, ts_utc=row.ts_utc.replace(tzinfo=None)),
            "nan": replace(row, features=(1.0, math.nan)),
            "inf": replace(row, target_bps=math.inf),
            "ragged": replace(row, features=(1.0,)),
        }[invalid]
    with pytest.raises(ValueError):
        engine.fit(train, cal)
    result = engine.evaluate_candidate((2.0, 0.0), as_of_utc=WALL, roundtrip_cost_bps=4.0)
    assert result.disarmed and result.disarm_reason == "CONFORMAL_UNCALIBRATED"
    assert result.calibration_samples == 0 and result.lower_bound_bps is None
    assert result.last_label_utc is None
    assert result.order_eligible is False
    with pytest.raises(ValueError):
        engine.export_artifact()


def test_wall_cannot_be_relaxed_or_splits_overlap() -> None:
    train, cal = _samples()
    with pytest.raises(ValueError):
        ConformalBreakoutDisarmer(fit_cutoff_utc=AFTER)
    with pytest.raises(ValueError, match="cutoff"):
        ConformalBreakoutDisarmer(fit_cutoff_utc=cal[-2].ts_utc).fit(train, cal)
    with pytest.raises(ValueError, match="cutoff"):
        ConformalBreakoutDisarmer().fit(train, [*cal[:-1], replace(cal[-1], ts_utc=AFTER)])
    with pytest.raises(ValueError, match="cutoff"):
        ConformalBreakoutDisarmer().fit([*train[:-1], replace(train[-1], ts_utc=AFTER)], cal)
    with pytest.raises(ValueError, match="chronological"):
        ConformalBreakoutDisarmer().fit(train, [train[-1], *cal])
    with pytest.raises(ValueError, match="chronological"):
        ConformalBreakoutDisarmer().fit(train, [train[-3], *cal])
    with pytest.raises(ValueError):
        ConformalBreakoutDisarmer(confidence_level=0.999).fit(train, cal)


def test_earlier_cutoff_is_inclusive_and_checks_split_order() -> None:
    train, cal = _samples()
    cutoff = cal[-1].ts_utc
    engine = ConformalBreakoutDisarmer(fit_cutoff_utc=cutoff).fit(train, cal[:-1])
    assert (
        engine.evaluate_candidate((2.0, 0.0), as_of_utc=cutoff, roundtrip_cost_bps=1).fit_cutoff_utc
        == cutoff
    )
    train[3], train[4] = train[4], train[3]
    with pytest.raises(ValueError, match="chronological"):
        engine.fit(train, cal[:-1])


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_non_finite_candidates_and_costs_are_disarmed(value: float) -> None:
    engine = ConformalBreakoutDisarmer()
    unfit = engine.evaluate_candidate((1.0, 2.0), as_of_utc=WALL, roundtrip_cost_bps=1.0)
    assert unfit.disarmed and unfit.disarm_reason == "CONFORMAL_UNCALIBRATED"
    engine.fit(*_samples())
    for features, cost in [((value, 0.0), 1.0), ((1.0, 2.0), value)]:
        result = engine.evaluate_candidate(features, as_of_utc=WALL, roundtrip_cost_bps=cost)
        assert result.disarmed and result.disarm_reason == "CONFORMAL_NON_FINITE_FEATURES"
        assert result.point_pred_bps is result.lower_bound_bps is result.upper_bound_bps is None
        assert result.order_eligible is False
    with pytest.raises(ValueError):
        engine.evaluate_candidate((1.0, 2.0), as_of_utc=WALL, roundtrip_cost_bps=-1.0)


def _digest(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def test_artifact_replays_and_checks_provenance_and_clocks() -> None:
    train, cal = _samples()
    model = ConformalBreakoutDisarmer(confidence_level=0.84).fit(train, cal)
    artifact = json.loads(json.dumps(model.export_artifact(), allow_nan=False))
    assert artifact["schema_version"] == "tier0.conformal-sector-risk.v1"
    assert artifact["live_execution_enabled"] is artifact["order_eligible"] is False
    assert (
        artifact
        == ConformalBreakoutDisarmer(confidence_level=0.84).fit(train, cal).export_artifact()
    )
    restored = ConformalBreakoutDisarmer.from_artifact(artifact)
    assert restored.export_artifact() == artifact
    assert restored.evaluate_candidate((1.0, 2.0), as_of_utc=WALL, roundtrip_cost_bps=4.0) == (
        model.evaluate_candidate((1.0, 2.0), as_of_utc=WALL, roundtrip_cost_bps=4.0)
    )
    digest = artifact.pop("provenance_sha256")
    assert digest == _digest(artifact)
    artifact["fit"][0]["target_bps"] += 1.0
    with pytest.raises(ValueError, match="digest"):
        ConformalBreakoutDisarmer.from_artifact({**artifact, "provenance_sha256": digest})
    for key, value in [
        ("schema_version", "tier0.conformal-sector-risk.v2"),
        ("order_eligible", True),
        ("fit_cutoff_utc", AFTER.isoformat()),
    ]:
        altered = {**artifact, key: value}
        with pytest.raises(ValueError):
            ConformalBreakoutDisarmer.from_artifact(
                {**altered, "provenance_sha256": _digest(altered)}
            )
    artifact["calibration"][-1]["ts_utc"] = AFTER.isoformat()
    with pytest.raises(ValueError, match="cutoff"):
        ConformalBreakoutDisarmer.from_artifact(
            {**artifact, "provenance_sha256": _digest(artifact)}
        )


@pytest.fixture(scope="module")
def panel() -> pl.DataFrame:
    # Two separated tails and a middle band, in the ranker's canonical GICS order.
    scales = [0.005, 0.01, 0.016, 0.012, 0.013, 0.019, 0.014, 0.016, 0.011, 0.018, 0.04]
    returns = np.random.default_rng(42).normal(size=(256, 11)) * scales
    return pl.DataFrame(returns, schema=SECTORS).with_columns(
        ts_utc=pl.Series([WALL - timedelta(days=i) for i in reversed(range(256))])
    )


@pytest.fixture(scope="module")
def fitted(panel: pl.DataFrame) -> SectorRiskCapEngine:
    return SectorRiskCapEngine(min_weight=0.02, max_weight=0.22).fit(panel, as_of_utc=WALL)


def test_hrp_matches_bounded_upstream_and_is_column_order_independent(
    panel: pl.DataFrame, fitted: SectorRiskCapEngine
) -> None:
    weights = fitted.sector_weights
    assert set(weights) == set(SECTORS) and len(weights) == 11
    assert math.fsum(weights.values()) == pytest.approx(1.0, abs=1e-12)
    assert all(math.isfinite(w) and 0.02 <= w <= 0.22 for w in weights.values())
    assert weights["XLK"] > weights["XLE"] > weights["XLC"]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        reference = HierarchicalRiskParity(min_weights=0.02, max_weights=0.22).fit(
            panel.select(SECTORS).to_numpy()
        )
    np.testing.assert_allclose(
        [weights[k] for k in SECTORS],
        np.asarray(reference.weights_, dtype=float),
        rtol=0,
        atol=1e-12,
    )
    permuted = panel.select("ts_utc", *reversed(SECTORS))
    other = SectorRiskCapEngine(min_weight=0.02, max_weight=0.22).fit(permuted, as_of_utc=WALL)
    assert other.sector_weights == weights
    with pytest.raises(ValueError):
        SectorRiskCapEngine(max_weight=0.09)
    with pytest.raises(ValueError):
        SectorRiskCapEngine(min_weight=0.1)


@pytest.mark.parametrize(
    ("sector", "regime"), [("XLK", "CALM"), ("XLE", "ELEVATED"), ("XLC", "STRESS")]
)
def test_garch_volatility_and_cap(
    panel: pl.DataFrame, fitted: SectorRiskCapEngine, sector: str, regime: str
) -> None:
    result = fitted.evaluate_sector(sector, live_sector_gross_pct=ZERO, proposed_gross_pct=ONE)
    reference = arch_model(
        panel[sector].to_numpy() * 100,
        mean="zero",
        vol="garch",
        p=1,
        q=1,
        dist="normal",
        rescale=False,
    ).fit(disp="off")
    expected = (
        math.sqrt(reference.forecast(horizon=1, method="analytic").variance.iat[0, 0] * 252) / 100
    )
    assert result.garch_ann_vol == pytest.approx(expected, abs=1e-12)
    assert result.sector == sector and result.hrp_weight == fitted.sector_weights[sector]
    assert result.vol_regime == regime
    assert ZERO < result.max_sector_gross_pct <= Decimal(str(result.hrp_weight)) * 100
    assert isinstance(result.proposed_size_multiplier, Decimal)
    assert ZERO < result.proposed_size_multiplier <= ONE
    assert result.order_eligible is False
    if regime == "CALM":
        assert result.proposed_size_multiplier == ONE
        assert not result.capped and result.cap_reason is None
    else:
        assert result.proposed_size_multiplier < ONE
        assert result.capped and result.cap_reason


def test_live_exposure_clips_to_remaining_headroom(fitted: SectorRiskCapEngine) -> None:
    cap = fitted.evaluate_sector("XLK", live_sector_gross_pct=ZERO, proposed_gross_pct=ONE)
    for gap, expected in [("0.5", "0.25"), ("0", "0"), ("-0.01", "0")]:
        result = fitted.evaluate_sector(
            "XLK",
            live_sector_gross_pct=cap.max_sector_gross_pct - Decimal(gap),
            proposed_gross_pct=Decimal("2"),
        )
        assert result.capped and result.cap_reason and result.order_eligible is False
        assert result.proposed_size_multiplier == Decimal(expected)


def test_aggregated_exposure_feeds_cap_without_rounding_above_headroom(
    fitted: SectorRiskCapEngine,
) -> None:
    rows = pl.DataFrame(
        {
            "ts_utc": [WALL, WALL],
            "sector": ["XLK", "XLK"],
            "daily_return": [0.01, 0.02],
            "exposure_pct": [10.0, -10.0],
        }
    )
    gross = aggregate_sector_returns_and_exposure(rows, as_of_utc=WALL)["gross_pct"].item()
    result = fitted.evaluate_sector("XLK", live_sector_gross_pct=gross, proposed_gross_pct=3.0)
    assert result.capped and result.cap_reason == "SECTOR_GROSS_LIMIT"
    assert ZERO < result.proposed_size_multiplier < ONE
    assert Decimal("20") + 3 * result.proposed_size_multiplier <= result.max_sector_gross_pct


@pytest.mark.parametrize(
    ("sector", "gross", "size"),
    [
        ("UNMAPPED", ZERO, ONE),
        ("XLK", -ONE, ONE),
        ("XLK", Decimal("NaN"), ONE),
        ("XLK", ZERO, ZERO),
        ("XLK", ZERO, Decimal("Infinity")),
    ],
)
def test_invalid_sizing_inputs_block(
    fitted: SectorRiskCapEngine, sector: str, gross: Decimal, size: Decimal
) -> None:
    result = fitted.evaluate_sector(sector, live_sector_gross_pct=gross, proposed_gross_pct=size)
    assert result.capped and result.proposed_size_multiplier == ZERO
    assert result.cap_reason and result.order_eligible is False


def test_invalid_panels_never_reuse_previous_budgets(panel: pl.DataFrame) -> None:
    engine = SectorRiskCapEngine().fit(panel, as_of_utc=WALL)
    assert engine.sector_weights
    for frame in [
        panel.head(12),
        panel.drop("XLK"),
        panel.with_columns(XLE=math.nan),
        panel.with_columns(XLE=math.inf),
        panel.with_columns(XLE=0.0),
    ]:
        engine.fit(frame, as_of_utc=WALL)
        result = engine.evaluate_sector("XLK", live_sector_gross_pct=ZERO, proposed_gross_pct=ONE)
        assert result.vol_regime == "STRESS"
        assert result.capped and result.cap_reason and result.order_eligible is False
        assert result.proposed_size_multiplier == result.max_sector_gross_pct == ZERO
        assert not engine.sector_weights


def test_nonconvergent_garch_blocks_new_size(
    panel: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    from arch.univariate.base import ARCHModelResult

    # Force optimizer failure status even though the fitted series has finite volatility.
    monkeypatch.setattr(ARCHModelResult, "convergence_flag", property(lambda self: 1))
    engine = SectorRiskCapEngine().fit(panel, as_of_utc=WALL)
    result = engine.evaluate_sector("XLK", live_sector_gross_pct=ZERO, proposed_gross_pct=ONE)
    assert result.capped and result.cap_reason == "GARCH_UNAVAILABLE"
    assert result.proposed_size_multiplier == result.max_sector_gross_pct == ZERO
    assert result.order_eligible is False


def test_sector_panel_clocks_enforce_both_walls_and_one_row_per_day(panel: pl.DataFrame) -> None:
    engine = SectorRiskCapEngine().fit(panel, as_of_utc=WALL)
    with pytest.raises(ValueError):
        engine.fit(panel, as_of_utc=WALL - timedelta(seconds=1))
    assert not engine.sector_weights
    with pytest.raises(ValueError):
        engine.fit(
            panel.with_columns(pl.col("ts_utc").dt.cast_time_unit("ns").dt.offset_by("1ns")),
            as_of_utc=AFTER,
        )
    with pytest.raises(ValueError):
        SectorRiskCapEngine(fit_cutoff_utc=WALL - timedelta(days=1)).fit(panel, as_of_utc=WALL)
    with pytest.raises(ValueError):
        engine.fit(panel.with_columns(pl.col("ts_utc").dt.replace_time_zone(None)), as_of_utc=WALL)
    with pytest.raises(ValueError):
        engine.fit(pl.concat([panel, panel.tail(1)]), as_of_utc=WALL)


def test_polars_duckdb_parity_includes_short_gross_and_separate_dates() -> None:
    earlier = WALL - timedelta(days=1)
    rows = pl.DataFrame(
        {
            "ts_utc": [WALL, earlier, WALL, WALL],
            "sector": ["XLK", "XLK", "XLC", "XLK"],
            "daily_return": [0.03, -0.05, 0.015, -0.01],
            "exposure_pct": [2.5, -4.0, 1.0, -0.5],
        }
    )
    result = aggregate_sector_returns_and_exposure(rows, as_of_utc=WALL)
    assert result.select("ts_utc", "sector").rows() == [
        (earlier, "XLK"),
        (WALL, "XLC"),
        (WALL, "XLK"),
    ]
    assert result["daily_return"].to_list() == pytest.approx([-0.05, 0.015, 0.01], abs=1e-12)
    assert result["gross_pct"].to_list() == [4.0, 1.0, 3.0]
    for column in ("daily_return", "exposure_pct"):
        with pytest.raises(ValueError):
            aggregate_sector_returns_and_exposure(
                rows.with_columns(pl.lit(math.nan).alias(column)), as_of_utc=WALL
            )
    with pytest.raises(ValueError):
        aggregate_sector_returns_and_exposure(rows, as_of_utc=earlier)


def test_split_replay_clock_and_threshold() -> None:
    train, cal = _samples()
    last = cal[-1].ts_utc
    cutoff = last + timedelta(seconds=30)
    direct = ConformalBreakoutDisarmer(fit_cutoff_utc=cutoff).fit(train, cal)
    artifact = direct.export_artifact()
    offset = timezone(timedelta(hours=-4))
    row = max(train, key=lambda r: r.target_bps)
    for model in (direct, ConformalBreakoutDisarmer.from_artifact(artifact)):
        with pytest.raises(TypeError):
            model.evaluate_candidate(row.features, roundtrip_cost_bps=1)  # ty: ignore[missing-argument]
        for invalid in (
            row.ts_utc,
            last,
            last.astimezone(offset),
            last.replace(tzinfo=None),
            WALL,
            AFTER,
        ):
            with pytest.raises(ValueError):
                model.evaluate_candidate(row.features, as_of_utc=invalid, roundtrip_cost_bps=1)
        ok = model.evaluate_candidate(
            row.features, as_of_utc=cutoff.astimezone(offset), roundtrip_cost_bps=1
        )
        assert not ok.disarmed and not ok.order_eligible
        assert ok.last_label_utc == last and ok.fit_cutoff_utc == cutoff
        assert ok.as_of_utc == cutoff and ok.as_of_utc.tzinfo is UTC
        assert ok.lower_bound_bps is not None
        edge = model.evaluate_candidate(
            row.features, as_of_utc=cutoff, roundtrip_cost_bps=ok.lower_bound_bps / 2
        )
        assert edge.disarm_reason == "CONFORMAL_LOWER_BOUND_BELOW_COST"

    del artifact["provenance_sha256"]
    artifact["last_label_utc"] = row.ts_utc.isoformat()
    with pytest.raises(ValueError, match="metadata"):
        ConformalBreakoutDisarmer.from_artifact(
            {**artifact, "provenance_sha256": _digest(artifact)}
        )


def test_last_shock_changes_next_sector_budget(panel: pl.DataFrame) -> None:
    daily = np.random.default_rng(3).normal(0, 0.005, 256)
    for shock in (False, True):
        if shock:
            daily[-1] = -0.08
        fit = arch_model(daily * 100, mean="zero", vol="garch", p=1, q=1, rescale=False).fit(
            disp="off"
        )
        omega, alpha, beta = fit.params
        variance = (
            omega + alpha * (100 * daily[-1]) ** 2 + beta * fit.conditional_volatility[-1] ** 2
        )
        engine = SectorRiskCapEngine().fit(panel.with_columns(XLK=pl.Series(daily)), as_of_utc=WALL)
        decision = engine.evaluate_sector("XLK", live_sector_gross_pct=ZERO, proposed_gross_pct=ONE)
        assert decision.garch_ann_vol == pytest.approx(math.sqrt(252 * variance) / 100, abs=1e-12)
        assert decision.vol_regime == ("STRESS" if shock else "CALM")
        assert decision.capped is shock and not decision.order_eligible


@pytest.mark.parametrize(
    "variance",
    [
        None,
        [],
        [[1, 2]],
        [[0]],
        [[-1]],
        [[math.nan]],
        [[math.inf]],
        RuntimeError("forecast unavailable"),
    ],
    ids=["missing", "empty", "shape", "zero", "negative", "nan", "inf", "unavailable"],
)
def test_invalid_variance_blocks_sizing(
    panel: pl.DataFrame, monkeypatch: pytest.MonkeyPatch, variance: object
) -> None:
    from types import SimpleNamespace

    from arch.univariate.base import ARCHModelResult

    def forecast(*args: object, **kwargs: object) -> SimpleNamespace:
        if isinstance(variance, RuntimeError):
            raise variance
        return SimpleNamespace(variance=variance)

    monkeypatch.setattr(ARCHModelResult, "forecast", forecast)
    engine = SectorRiskCapEngine().fit(panel, as_of_utc=WALL)
    decision = engine.evaluate_sector("XLK", live_sector_gross_pct=ZERO, proposed_gross_pct=ONE)
    assert decision.cap_reason == "GARCH_UNAVAILABLE" and decision.proposed_size_multiplier == ZERO


def _positions(exposures: list[Decimal]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ts_utc": [WALL] * len(exposures),
            "sector": ["XLK"] * len(exposures),
            "daily_return": [0.01] * len(exposures),
            "exposure_pct": exposures,
        }
    )


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["0.3"] * 3, "0.9"),
        (["21.9", "0.000000000000001"], "21.900000000000001"),
        (["0.022"] * 1000, "22"),
        (["-1e-38"], "1e-38"),
        (
            ["21.9", "-0.099999999999999999999999999999999999"],
            "21.999999999999999999999999999999999999",
        ),
    ],
    ids=["tenths", "fraction", "full", "scale38", "tiny-headroom"],
)
def test_exact_sector_gross(values: list[str], expected: str, fitted: SectorRiskCapEngine) -> None:
    frame = _positions(list(map(Decimal, values)))
    result = aggregate_sector_returns_and_exposure(frame, as_of_utc=WALL)
    gross = result["gross_pct"].item()
    assert isinstance(gross, Decimal) and gross == Decimal(expected)
    assert result["daily_return"].item() == pytest.approx(0.01, abs=1e-12)
    for sector in SECTORS:
        decision = fitted.evaluate_sector(
            sector, live_sector_gross_pct=gross, proposed_gross_pct=Decimal("3")
        )
        cap = decision.max_sector_gross_pct
        if sector == "XLK":
            assert cap == 22
        size = decision.proposed_size_multiplier
        if gross >= cap:
            assert size == 0
        else:
            assert size > 0 and Fraction(gross) + Fraction(size) * 3 <= Fraction(cap)


def test_decimal_limits_fail_closed(fitted: SectorRiskCapEngine) -> None:
    rows = _positions([Decimal("9e37")] * 2)
    for bad in (
        rows,
        rows.drop("exposure_pct"),
        rows.drop("sector"),
        rows.drop("daily_return"),
        rows.with_columns(exposure_pct=math.inf),
        rows.with_columns(exposure_pct=None),
        rows.with_columns(exposure_pct=pl.lit("0.1")),
        rows.with_columns(exposure_pct=1e-39),
    ):
        with pytest.raises(ValueError):
            aggregate_sector_returns_and_exposure(bad, as_of_utc=WALL)
    for invalid in (Decimal("1e-39"), Decimal("1e38")):
        decision = fitted.evaluate_sector(
            "XLK", live_sector_gross_pct=invalid, proposed_gross_pct=ONE
        )
        assert decision.cap_reason == "INVALID_EXPOSURE" and not decision.proposed_size_multiplier


def test_immutable_risk_kernel() -> None:
    path = Path(__file__).resolve().parents[1] / "src/tier0_sota/risk.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
