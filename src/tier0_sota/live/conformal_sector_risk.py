"""Offline, advisory-only breakout and GICS risk checks. No order or broker interface.

Clocks denote when the entire observation (including its label) became available.
Daily returns and annualized volatility are fractions. Gross exposure and proposed
increments are percentage points of equity, so Decimal("1") means one percent.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_DOWN, Decimal, InvalidOperation, localcontext
from importlib.metadata import version
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Final, Literal, Self

import duckdb
import numpy as np
import polars as pl

from tier0_sota.live.all_market_sector_ranker import GICS_SECTORS

if TYPE_CHECKING:
    from mapie.regression import SplitConformalRegressor, TimeSeriesRegressor

SCHEMA_VERSION: Final = "tier0.conformal-sector-risk.v1"
FIT_CUTOFF_UTC: Final = datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC)
_SECTORS: Final = tuple(code for code, _, _ in GICS_SECTORS)
_ZERO: Final = Decimal("0")
_ONE: Final = Decimal("1")
_ACI_RESAMPLINGS: Final = 60
_ACI_RANDOM_STATE: Final = 24


def _utc(ts: datetime) -> datetime:
    if not isinstance(ts, datetime) or ts.utcoffset() is None:
        raise ValueError("expected a timezone-aware timestamp")
    return ts.astimezone(UTC)


def _cutoff(value: datetime) -> datetime:
    cutoff = _utc(value)
    if cutoff > FIT_CUTOFF_UTC:
        raise ValueError("fit cutoff exceeds the pre-wall limit")
    return cutoff


def _canonical(data: Mapping[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def roundtrip_cost_from_per_side_bps(per_side_bps: float) -> float:
    """TCA charges each leg. The conformal hurdle is twice this round trip (4x per side)."""
    cost = 2 * float(per_side_bps)
    if isinstance(per_side_bps, bool) or cost < 0 or not math.isfinite(2 * cost):
        raise ValueError("expected finite non-negative per-side cost and hurdle")
    return cost


@dataclass(frozen=True, slots=True)
class BreakoutObservation:
    ts_utc: datetime
    features: tuple[float, ...]
    target_bps: float


@dataclass(frozen=True, slots=True)
class ConformalDisarmVerdict:
    lower_bound_bps: float | None
    upper_bound_bps: float | None
    point_pred_bps: float | None
    cost_floor_bps: float | None
    disarmed: bool
    disarm_reason: str | None
    fit_cutoff_utc: datetime
    calibration_samples: int
    last_label_utc: datetime | None
    as_of_utc: datetime
    order_eligible: Literal[False] = field(default=False, init=False)


class _ConformalDisarmer:
    """Shared input validation and advisory cost gate for both MAPIE estimators."""

    def __init__(
        self,
        *,
        fit_cutoff_utc: datetime = FIT_CUTOFF_UTC,
        confidence_level: float = 0.80,
        min_samples: int = 32,
    ) -> None:
        if type(min_samples) is not int or min_samples < 2 or not 0 < confidence_level < 1:
            raise ValueError("invalid minimum sample count or confidence level")
        self._cutoff = _cutoff(fit_cutoff_utc)
        self._confidence = float(confidence_level)
        self._minimum = min_samples
        self._calibration_samples = 0
        self._last_label: datetime | None = None

    def _forecast_clock(self, as_of_utc: datetime) -> datetime:
        clock = _utc(as_of_utc)
        if clock > self._cutoff:
            raise ValueError("forecast after fit cutoff")
        if self._last_label is not None and clock <= self._last_label:
            raise ValueError("forecast must follow the last known label")
        return clock

    def _arrays(
        self, rows: Sequence[BreakoutObservation], *, strict_clocks: bool = False
    ) -> tuple[np.ndarray, np.ndarray, list[datetime]]:
        if len(rows) < self._minimum:
            raise ValueError("insufficient fit or calibration samples")
        clocks = [_utc(row.ts_utc) for row in rows]
        if max(clocks) > self._cutoff:
            raise ValueError("observation after fit cutoff")
        if any(a > b or (strict_clocks and a == b) for a, b in pairwise(clocks)):
            raise ValueError("observations must be chronological")
        x = np.asarray([row.features for row in rows], dtype=float)
        y = np.asarray([row.target_bps for row in rows], dtype=float)
        if x.ndim != 2 or not x.shape[1] or y.ndim != 1:
            raise ValueError("expected feature vectors and scalar targets")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite fit or calibration observation")
        return x, y, clocks

    def _evaluate(
        self,
        model: SplitConformalRegressor | TimeSeriesRegressor | None,
        features: Sequence[float],
        roundtrip_cost_bps: float,
        clock: datetime,
    ) -> ConformalDisarmVerdict:
        floor = 2 * float(roundtrip_cost_bps)
        x = np.asarray(features, dtype=float)
        lower = upper = point = None
        reason = None
        if not math.isfinite(floor) or not np.isfinite(x).all():
            reason = "CONFORMAL_NON_FINITE_FEATURES"
        elif floor < 0:
            raise ValueError("roundtrip cost must be non-negative")
        elif model is None:
            reason = "CONFORMAL_UNCALIBRATED"
        else:
            from mapie.regression import TimeSeriesRegressor

            if isinstance(model, TimeSeriesRegressor):
                # ACI can legitimately widen to an unbounded interval after misses.
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    prediction, bounds = model.predict(
                        x[None, :], confidence_level=self._confidence, allow_infinite_bounds=True
                    )
            else:
                prediction, bounds = model.predict_interval(x[None, :])
            if np.isfinite(prediction).all():
                point = float(prediction[0])
            if bounds[0, 0, 0] == -math.inf and bounds[0, 1, 0] == math.inf:
                reason = "CONFORMAL_UNBOUNDED_INTERVAL"
            elif not np.isfinite(prediction).all() or not np.isfinite(bounds).all():
                reason = "CONFORMAL_NON_FINITE_FEATURES"
            else:
                lower, upper = float(bounds[0, 0, 0]), float(bounds[0, 1, 0])
                if lower <= floor:
                    reason = "CONFORMAL_LOWER_BOUND_BELOW_COST"
        return ConformalDisarmVerdict(
            lower,
            upper,
            point,
            floor if math.isfinite(floor) else None,
            reason is not None,
            reason,
            self._cutoff,
            self._calibration_samples,
            self._last_label,
            clock,
        )


class ConformalBreakoutDisarmer(_ConformalDisarmer):
    """Split conformal regression on disjoint, ordered FIT and calibration observations."""

    _model: SplitConformalRegressor | None = None
    _payload: bytes | None = None

    def _split(
        self, rows: Sequence[BreakoutObservation]
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        x, y, clocks = self._arrays(rows)
        records = [
            {"ts_utc": t.isoformat(), "features": features.tolist(), "target_bps": float(target)}
            for t, features, target in zip(clocks, x, y, strict=True)
        ]
        return x, y, records

    def fit(
        self, fit: Sequence[BreakoutObservation], calibration: Sequence[BreakoutObservation]
    ) -> Self:
        from mapie.regression import SplitConformalRegressor

        self._model = self._payload = self._last_label = None
        self._calibration_samples = 0
        x, y, train = self._split(fit)
        xc, yc, cal = self._split(calibration)
        if _utc(fit[-1].ts_utc) >= _utc(calibration[0].ts_utc):
            raise ValueError("calibration must be strictly chronological after fit")

        # MAPIE clones and fits its deterministic sklearn LinearRegression default.
        model = SplitConformalRegressor(confidence_level=self._confidence, prefit=False)
        model.fit(x, y).conformalize(xc, yc)
        # MAPIE enforces the confidence-dependent calibration count at prediction time.
        point, bounds = model.predict_interval(xc[:1])
        if not np.isfinite(point).all() or not np.isfinite(bounds).all():
            raise ValueError("non-finite calibration interval")
        self._payload = _canonical(
            {
                "schema_version": SCHEMA_VERSION,
                "mapie": version("mapie"),
                "scikit_learn": version("scikit-learn"),
                "confidence_level": self._confidence,
                "min_samples": self._minimum,
                "fit_cutoff_utc": self._cutoff.isoformat(),
                "fit": train,
                "calibration": cal,
                "live_execution_enabled": False,
                "order_eligible": False,
            }
        )
        self._last_label = datetime.fromisoformat(cal[-1]["ts_utc"])
        self._calibration_samples = len(cal)
        self._model = model
        return self

    def evaluate_candidate(
        self, features: Sequence[float], *, as_of_utc: datetime, roundtrip_cost_bps: float
    ) -> ConformalDisarmVerdict:
        return self._evaluate(
            self._model, features, roundtrip_cost_bps, self._forecast_clock(as_of_utc)
        )

    def export_artifact(self) -> dict[str, Any]:
        """Hash canonical JSON replay inputs. No pickle or private MAPIE state."""
        if self._payload is None:
            raise ValueError("uncalibrated model")
        return {
            **json.loads(self._payload),
            "provenance_sha256": hashlib.sha256(self._payload).hexdigest(),
        }

    @classmethod
    def from_artifact(cls, artifact: Mapping[str, Any]) -> Self:
        """Revalidate all rows through fit, including a correctly rehashed artifact."""
        data = dict(artifact)
        digest = data.pop("provenance_sha256", None)
        if digest != hashlib.sha256(_canonical(data)).hexdigest():
            raise ValueError("artifact digest mismatch")
        if data.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unknown artifact schema")

        def observations(key: str) -> list[BreakoutObservation]:
            return [
                BreakoutObservation(
                    datetime.fromisoformat(row["ts_utc"]), tuple(row["features"]), row["target_bps"]
                )
                for row in data[key]
            ]

        try:
            instance = cls(
                fit_cutoff_utc=datetime.fromisoformat(data["fit_cutoff_utc"]),
                confidence_level=data["confidence_level"],
                min_samples=data["min_samples"],
            ).fit(observations("fit"), observations("calibration"))
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("invalid artifact") from exc
        if instance.export_artifact()["provenance_sha256"] != digest:
            raise ValueError("incompatible artifact metadata or noncanonical observations")
        return instance


class TimeSeriesConformalDisarmer(_ConformalDisarmer):
    """Block-bootstrap historical scores with MAPIE adaptive conformal inference (ACI).

    Label timestamps are availability times. Each forecast must be strictly later
    than the last label used. Only update after the new outcome becomes observable.
    """

    def __init__(
        self,
        *,
        fit_cutoff_utc: datetime = FIT_CUTOFF_UTC,
        confidence_level: float = 0.80,
        min_samples: int = 32,
        gamma: float = 0.02,
    ) -> None:
        super().__init__(
            fit_cutoff_utc=fit_cutoff_utc,
            confidence_level=confidence_level,
            min_samples=min_samples,
        )
        # MAPIE 1.6 indexes ACI state by alpha rounded to two decimal places.
        if (
            isinstance(gamma, bool)
            or not 0 < gamma <= 1
            or round(self._confidence, 2) != self._confidence
        ):
            raise ValueError("expected positive ACI rate <= 1 and whole-percent confidence")
        self._gamma = gamma
        self._model: TimeSeriesRegressor | None = None
        self._pending: tuple[datetime, tuple[float, ...]] | None = None

    @property
    def config(self) -> dict[str, float | str]:
        """Return the effective ACI configuration used for replay."""
        return {
            "gamma": self._gamma,
            "confidence_level": self._confidence,
            "n_resamplings": _ACI_RESAMPLINGS,
            "random_state": _ACI_RANDOM_STATE,
            "fit_cutoff_utc": self._cutoff.isoformat(),
            "mapie_version": version("mapie"),
        }

    def fit(self, history: Sequence[BreakoutObservation]) -> Self:
        from mapie.regression import TimeSeriesRegressor
        from mapie.subsample import BlockBootstrap

        self._model = self._last_label = self._pending = None
        self._calibration_samples = 0
        x, y, clocks = self._arrays(history, strict_clocks=True)
        cv = BlockBootstrap(
            n_resamplings=_ACI_RESAMPLINGS,
            length=math.isqrt(len(history)),
            overlapping=True,
            random_state=_ACI_RANDOM_STATE,
        )
        model = TimeSeriesRegressor(method="aci", cv=cv)
        # As with HRP, Accelerate may raise spurious matmul flags. Check actual outputs.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model.fit(x, y)
            point, bounds = model.predict(x[:1], confidence_level=self._confidence)
        if not all(np.isfinite(a).all() for a in (model.conformity_scores, point, bounds)):
            raise ValueError("non-finite time-series calibration")
        self._model = model
        self._last_label = clocks[-1]
        self._calibration_samples = len(history)
        return self

    def evaluate_candidate(
        self, features: Sequence[float], *, as_of_utc: datetime, roundtrip_cost_bps: float
    ) -> ConformalDisarmVerdict:
        clock = self._forecast_clock(as_of_utc)
        if self._pending is not None:
            raise ValueError("previous forecast still awaits its outcome")
        if self._model is not None and clock == self._cutoff:
            raise ValueError("no time for an outcome before fit cutoff")
        inputs = tuple(features)
        verdict = self._evaluate(self._model, inputs, roundtrip_cost_bps, clock)
        # Cost rejections and infinite intervals still need their matching ACI update.
        if (
            verdict.point_pred_bps is not None
            and verdict.disarm_reason != "CONFORMAL_NON_FINITE_FEATURES"
        ):
            self._pending = clock, inputs
        return verdict

    def update(self, observation: BreakoutObservation) -> Self:
        """Adapt coverage once, with a single newly available label. Never refit on it."""
        if self._model is None or self._pending is None:
            raise ValueError("expected a pending forecast")
        forecast, features = self._pending
        ts = _utc(observation.ts_utc)
        if not forecast < ts <= self._cutoff or tuple(observation.features) != features:
            raise ValueError("expected a matching later label at or before fit cutoff")
        x = np.asarray([observation.features], dtype=float)
        y = np.asarray([observation.target_bps], dtype=float)
        if x.ndim != 2 or y.ndim != 1 or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("invalid sequential observation")
        # Never reuse partially adapted state if upstream raises.
        model = self._model
        self._model = self._pending = self._last_label = None
        samples, self._calibration_samples = self._calibration_samples, 0
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            model.adapt_conformal_inference(
                x, y, gamma=self._gamma, confidence_level=self._confidence
            )
        self._model = model
        self._calibration_samples = samples
        self._last_label = ts
        return self


def _check_clocks(frame: pl.DataFrame, limit: datetime) -> None:
    dtype = frame.schema.get("ts_utc")
    if (
        not isinstance(dtype, pl.Datetime)
        or dtype.time_zone != "UTC"
        or frame["ts_utc"].null_count()
    ):
        raise ValueError("expected non-null UTC timestamps")
    # Match the column precision. Polars can otherwise truncate nanoseconds to microseconds.
    if frame.select((pl.col("ts_utc") > pl.lit(limit).cast(dtype)).any()).item():
        raise ValueError("sector data after as-of time or fit cutoff")


def _annual_vol(returns: np.ndarray) -> float | None:
    try:
        from arch import arch_model

        # Fit in percentage points, then convert daily sigma back to fractional annual vol.
        model = arch_model(
            returns * 100, mean="zero", vol="garch", p=1, q=1, dist="normal", rescale=False
        )
        result = model.fit(disp="off", show_warning=False)
        if result.convergence_flag != 0:
            return None
        # In-sample sigma[t] uses errors through t-1. Size against t+1 instead.
        variance = np.asarray(result.forecast(horizon=1, method="analytic", reindex=False).variance)
        if variance.shape != (1, 1) or variance.dtype.kind not in "fiu":
            return None
        next_variance = float(variance[0, 0])
        if not math.isfinite(next_variance) or next_variance <= 0:
            return None
        sigma = math.sqrt(next_variance) * math.sqrt(252) / 100
        return sigma if math.isfinite(sigma) and sigma > 0 else None
    except (
        AttributeError,
        ImportError,
        TypeError,
        ValueError,
        ArithmeticError,
        RuntimeError,
        np.linalg.LinAlgError,
    ):
        return None


@dataclass(frozen=True, slots=True)
class SectorCapDecision:
    sector: str
    hrp_weight: float
    garch_ann_vol: float | None
    vol_regime: Literal["CALM", "ELEVATED", "STRESS"]
    max_sector_gross_pct: Decimal
    proposed_size_multiplier: Decimal
    capped: bool
    cap_reason: str | None
    order_eligible: Literal[False] = field(default=False, init=False)


def _exposure_scale(value: Decimal) -> int:
    """Polars Decimal128 and DuckDB DECIMAL share a 38-digit limit."""
    if not value.is_finite():
        raise ValueError("expected finite exposure")
    scale = max(0, -int(value.as_tuple().exponent))
    if scale > 38 or value.adjusted() >= 38 - scale:
        raise ValueError("unsupported exposure precision")
    return scale


class SectorRiskCapEngine:
    """Fit one complete daily panel, then evaluate new gross increments without refitting.

    The advisory baseline is 100% gross allocated by bounded HRP. Above target annual
    volatility, target/sigma limits both the sector budget and any new increment.
    Stress starts at twice target. Missing evidence allows zero additional gross.
    """

    def __init__(
        self,
        *,
        min_weight: float = 0.02,
        max_weight: float = 0.22,
        min_samples: int = 60,
        target_ann_vol: float = 0.15,
        fit_cutoff_utc: datetime = FIT_CUTOFF_UTC,
    ) -> None:
        if not 0 <= min_weight <= 1 / len(_SECTORS) <= max_weight <= 1:
            raise ValueError("infeasible sector weight bounds")
        if type(min_samples) is not int or min_samples < 2:
            raise ValueError("invalid sample count")
        if not math.isfinite(target_ann_vol) or target_ann_vol <= 0:
            raise ValueError("expected positive finite target volatility")
        self._cutoff = _cutoff(fit_cutoff_utc)
        self._minimum = min_samples
        self._min_weight = min_weight
        self._max_weight = max_weight
        self._target = target_ann_vol
        self._weights: dict[str, float] = {}
        self._vol: dict[str, float | None] = {}

    @property
    def sector_weights(self) -> dict[str, float]:
        """Return a snapshot of the upstream HRP allocation, empty if unavailable."""
        return self._weights.copy()

    def fit(self, returns: pl.DataFrame, *, as_of_utc: datetime) -> Self:
        """Require ts_utc plus one daily fractional return column per GICS sector code."""
        from skfolio.exceptions import SkfolioError
        from skfolio.optimization import HierarchicalRiskParity

        self._weights.clear()
        self._vol.clear()
        _check_clocks(returns, min(_utc(as_of_utc), self._cutoff))
        days = returns["ts_utc"].dt.date()
        if not days.is_sorted() or days.n_unique() != returns.height:
            raise ValueError("expected one chronological observation per UTC day")
        if returns.height < self._minimum or set(returns.columns) != {"ts_utc", *_SECTORS}:
            return self
        frame = returns.select(_SECTORS)
        if not all(dtype.is_numeric() for dtype in frame.dtypes):
            return self
        panel = frame.cast(pl.Float64).to_numpy()
        if not np.isfinite(panel).all() or np.any(np.ptp(panel, axis=0) == 0):
            return self

        optimizer = HierarchicalRiskParity(
            min_weights=self._min_weight, max_weights=self._max_weight
        )
        try:
            # Accelerate can raise spurious matmul flags. Validate the result explicitly.
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                weights = np.asarray(optimizer.fit(panel).weights_, dtype=float)
        except (SkfolioError, ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
            return self
        if (
            weights.shape != (len(_SECTORS),)
            or not np.isfinite(weights).all()
            or np.any(weights < self._min_weight - 1e-12)
            or np.any(weights > self._max_weight + 1e-12)
        ):
            return self
        # Only correct floating point excursions at active constraints.
        weights = np.clip(weights, self._min_weight, self._max_weight)
        if abs(math.fsum(weights) - 1) > 1e-12:
            return self
        self._vol = {code: _annual_vol(panel[:, i]) for i, code in enumerate(_SECTORS)}
        self._weights = dict(zip(_SECTORS, weights.tolist(), strict=True))
        return self

    def evaluate_sector(
        self,
        sector: str,
        *,
        live_sector_gross_pct: Decimal | float,
        proposed_gross_pct: Decimal | float,
    ) -> SectorCapDecision:
        weight = self._weights.get(sector, 0.0)
        sigma = self._vol.get(sector)

        def block(reason: str) -> SectorCapDecision:
            return SectorCapDecision(sector, weight, sigma, "STRESS", _ZERO, _ZERO, True, reason)

        if sector not in _SECTORS:
            return block("UNMAPPED_SECTOR")
        if not self._weights:
            return block("SECTOR_BUDGET_UNAVAILABLE")
        if sigma is None:
            return block("GARCH_UNAVAILABLE")
        try:
            gross = Decimal(str(live_sector_gross_pct))
            proposed = Decimal(str(proposed_gross_pct))
            _exposure_scale(gross)
            _exposure_scale(proposed)
        except (InvalidOperation, ValueError):
            return block("INVALID_EXPOSURE")
        if gross < 0 or proposed <= 0:
            return block("INVALID_EXPOSURE")

        regime: Literal["CALM", "ELEVATED", "STRESS"] = "CALM"
        if sigma > self._target:
            regime = "STRESS" if sigma >= 2 * self._target else "ELEVATED"
        with localcontext() as ctx:
            ctx.rounding = ROUND_DOWN
            vol_cap = min(_ONE, Decimal(str(self._target)) / Decimal(str(sigma)))
            budget = Decimal(str(weight)) * 100 * vol_cap
            # Preserve even the smallest supported gross increment during subtraction.
            ctx.prec = max(ctx.prec, 76)
            remaining = max(_ZERO, budget - gross)
            multiplier = vol_cap if remaining >= proposed else min(vol_cap, remaining / proposed)
        reason = None
        if multiplier < vol_cap:
            reason = "SECTOR_GROSS_LIMIT"
        elif multiplier < _ONE:
            reason = "SECTOR_VOLATILITY_LIMIT"
        return SectorCapDecision(
            sector, weight, sigma, regime, budget, multiplier, multiplier < _ONE, reason
        )


def aggregate_sector_returns_and_exposure(
    rows: pl.DataFrame, *, as_of_utc: datetime
) -> pl.DataFrame:
    """Cross-check equal-weight returns and absolute gross per timestamp and sector."""
    _check_clocks(rows, _utc(as_of_utc))
    if (
        rows.is_empty()
        or "sector" not in rows.columns
        or not rows["sector"].is_in(_SECTORS).fill_null(False).all()
    ):
        raise ValueError("expected mapped sector observations")
    keys = ["ts_utc", "sector"]
    if not {"daily_return", "exposure_pct"} <= set(rows.columns):
        raise ValueError("missing return or exposure")
    exposures = rows["exposure_pct"]
    if (
        not exposures.dtype.is_numeric()
        or exposures.null_count()
        or not rows.schema["daily_return"].is_numeric()
    ):
        raise ValueError("expected numeric returns and non-null numeric exposures")
    if isinstance(exposures.dtype, pl.Decimal):
        scale = exposures.dtype.scale
    else:
        # Use the same decimal interpretation of legacy floats as evaluate_sector.
        decimals = [Decimal(str(value)) for value in exposures]
        scale = max(map(_exposure_scale, decimals))
        if any(value and value.adjusted() >= 38 - scale for value in decimals):
            raise ValueError("exposures cannot share a lossless decimal scale")
        exposures = pl.Series("exposure_pct", decimals, dtype=pl.Decimal(38, scale))
    values = rows.select(
        *keys, pl.col("daily_return").cast(pl.Float64), exposures.cast(pl.Decimal(38, scale))
    )
    if not np.isfinite(values["daily_return"].to_numpy()).all():
        raise ValueError("expected finite returns")
    try:
        result = (
            values.group_by(keys)
            .agg(
                pl.col("daily_return").mean(), pl.col("exposure_pct").abs().sum().alias("gross_pct")
            )
            .sort(keys)
        )
        # Keep full clock precision across DuckDB's TIMESTAMPTZ conversion boundary.
        with duckdb.connect(":memory:", config={"threads": 1}) as db:
            db.register("positions", values.with_columns(pl.col("ts_utc").cast(pl.Int64)))
            reference = db.sql("""
                SELECT ts_utc, sector, avg(daily_return) AS daily_return,
                       sum(abs(exposure_pct)) AS gross_pct
                FROM positions GROUP BY ts_utc, sector ORDER BY ts_utc, sector
            """).pl()
    except (pl.exceptions.PolarsError, duckdb.Error, OverflowError) as exc:
        raise ValueError("sector aggregate unavailable or overflowing") from exc
    actual = result["daily_return"].to_numpy()
    if (
        not result.select(pl.col("ts_utc").cast(pl.Int64), "sector").equals(reference.select(keys))
        or result["gross_pct"].null_count()
        or not result["gross_pct"].equals(reference["gross_pct"], check_dtypes=True)
        or not np.isfinite(actual).all()
        or not np.allclose(actual, reference["daily_return"].to_numpy(), rtol=0, atol=1e-12)
    ):
        raise ValueError("Polars and DuckDB sector aggregates disagree")
    return result


@dataclass(frozen=True, slots=True)
class ShadowObservation:
    """One equal-size proposal with features/exposure known at decision time.

    Only outcome.target_bps (gross realized return) is withheld until outcome.ts_utc.
    """

    as_of_utc: datetime
    outcome: BreakoutObservation
    sector: str
    per_side_bps: float
    live_sector_gross_pct: Decimal = _ZERO


@dataclass(frozen=True, slots=True)
class ShadowArmMetrics:
    accepted_count: int
    net_expectancy_bps: float | None
    size_weighted_expectancy_bps: float | None
    bounded_count: int
    bounded_hits: int
    empirical_coverage: float | None
    false_rejection_cost_bps: float
    max_drawdown_bps: float
    sector_concentration: float | None
    order_eligible: Literal[False] = field(default=False, init=False)


@dataclass(frozen=True, slots=True)
class FourArmAblationReport:
    observation_count: int
    unconditional_interval_coverage: float
    unbounded_count: int
    bounded_count: int
    bounded_hits: int
    bounded_coverage: float | None
    sector_fit_available: bool
    arms: dict[str, ShadowArmMetrics]
    input_digest_sha256: str
    config: dict[str, float | str]
    report_sha256: str = field(default="", init=False)
    live_execution_enabled: Literal[False] = field(default=False, init=False)
    order_eligible: Literal[False] = field(default=False, init=False)

    def __post_init__(self) -> None:
        payload = asdict(self)
        del payload["report_sha256"]
        object.__setattr__(self, "report_sha256", hashlib.sha256(_canonical(payload)).hexdigest())


def _replay_input_digest(
    history: Sequence[BreakoutObservation],
    observations: Sequence[ShadowObservation],
    sector_returns: pl.DataFrame,
    proposed_gross_pct: Decimal,
) -> str:
    def record(row: BreakoutObservation) -> dict[str, Any]:
        return {
            "ts_utc": _utc(row.ts_utc).isoformat(),
            "features": [float(x) for x in row.features],
            "target_bps": float(row.target_bps),
        }

    # Preserve row order and Polars timestamp precision, independent of column order.
    panel = sector_returns.select(sorted(sector_returns.columns)).write_json()
    inputs = {
        "history": [record(row) for row in history],
        "observations": [
            {
                "as_of_utc": _utc(row.as_of_utc).isoformat(),
                "outcome": record(row.outcome),
                "sector": row.sector,
                "per_side_bps": float(row.per_side_bps),
                "live_sector_gross_pct": str(row.live_sector_gross_pct),
            }
            for row in observations
        ],
        "sector_returns_sha256": hashlib.sha256(panel.encode()).hexdigest(),
        "proposed_gross_pct": str(proposed_gross_pct),
    }
    return hashlib.sha256(_canonical(inputs)).hexdigest()


@dataclass(slots=True)
class _ShadowTotals:
    accepted: int = 0
    bounded: int = 0
    covered: int = 0
    pnl: Decimal = _ZERO
    peak: Decimal = _ZERO
    drawdown: Decimal = _ZERO
    missed: Decimal = _ZERO
    size_by_sector: dict[str, Decimal] = field(default_factory=dict)

    def observe(self, sector: str, size: Decimal, net: Decimal, covered: bool | None) -> None:
        if not size.is_finite() or not _ZERO <= size <= _ONE:
            raise ValueError("expected a finite size in [0, 1]")
        self.missed += max(_ZERO, net) * (_ONE - size)
        if not size:
            return
        self.accepted += 1
        if covered is not None:
            self.bounded += 1
            self.covered += int(covered)
        self.pnl += size * net
        self.peak = max(self.peak, self.pnl)
        self.drawdown = max(self.drawdown, self.peak - self.pnl)
        self.size_by_sector[sector] = self.size_by_sector.get(sector, _ZERO) + size

    def metrics(self) -> ShadowArmMetrics:
        sizes = self.size_by_sector.values()
        sum_size = sum(sizes, _ZERO)
        return ShadowArmMetrics(
            accepted_count=self.accepted,
            net_expectancy_bps=float(self.pnl / self.accepted) if self.accepted else None,
            size_weighted_expectancy_bps=float(self.pnl / sum_size) if sum_size else None,
            bounded_count=self.bounded,
            bounded_hits=self.covered,
            empirical_coverage=self.covered / self.bounded if self.bounded else None,
            false_rejection_cost_bps=float(self.missed),
            max_drawdown_bps=float(self.drawdown),
            sector_concentration=float(max(sizes) / sum_size) if sum_size else None,
        )


def run_four_arm_shadow_ablation(
    history: Sequence[BreakoutObservation],
    observations: Sequence[ShadowObservation],
    *,
    sector_returns: pl.DataFrame,
    proposed_gross_pct: Decimal = _ONE,
    fit_cutoff_utc: datetime = FIT_CUTOFF_UTC,
    gamma: float = 0.02,
    confidence_level: float = 0.80,
) -> FourArmAblationReport:
    """Walk forward once, freezing HRP/GARCH at the first decision and sharing forecasts.

    FIT_CUTOFF_UTC bounds the configured cutoff for history, sector data and every
    ACI update, including the final outcome. Each label must arrive strictly after
    its decision and before the next. The exogenous live_sector_gross_pct overlay
    is shared by all arms. Simulated acceptances do not change subsequent exposure.

    Raw unconditional coverage includes MAPIE's infinite intervals. Usable coverage
    counts strict hits over bounded intervals only, per arm over accepted rows.
    Net expectancy divides P&L by accepted count, size-weighted expectancy by total
    accepted size. Ratios with no denominator are undefined (None).
    P&L and additive peak-to-trough drawdown are bps of a full proposal, after one
    round-trip cost and fractional sizing. Missed gains include partial reductions.
    Concentration is the largest sector's share of total accepted gross.
    """
    if not observations or not proposed_gross_pct.is_finite() or proposed_gross_pct <= 0:
        raise ValueError("expected observations and a positive finite proposal")
    model = TimeSeriesConformalDisarmer(
        fit_cutoff_utc=fit_cutoff_utc, gamma=gamma, confidence_level=confidence_level
    ).fit(history)
    caps = SectorRiskCapEngine(fit_cutoff_utc=fit_cutoff_utc).fit(
        sector_returns, as_of_utc=observations[0].as_of_utc
    )
    totals = {k: _ShadowTotals() for k in ("baseline", "mapie_only", "sector_cap_only", "combined")}
    unbounded = 0
    sector_fit_available = bool(caps.sector_weights)
    for row in observations:
        outcome = row.outcome
        if _utc(outcome.ts_utc) <= _utc(row.as_of_utc):
            raise ValueError("label must strictly follow decision")
        cost = roundtrip_cost_from_per_side_bps(row.per_side_bps)
        verdict = model.evaluate_candidate(
            outcome.features, as_of_utc=row.as_of_utc, roundtrip_cost_bps=cost
        )
        decision = caps.evaluate_sector(
            row.sector,
            live_sector_gross_pct=row.live_sector_gross_pct,
            proposed_gross_pct=proposed_gross_pct,
        )
        if decision.cap_reason == "GARCH_UNAVAILABLE":
            sector_fit_available = False
        cap = decision.proposed_size_multiplier
        # No arm can condition on the outcome. Even rejected proposals update ACI.
        gate = _ZERO if verdict.disarmed else _ONE
        model.update(outcome)
        net = Decimal(str(outcome.target_bps)) - Decimal(str(cost))
        covered = None
        if verdict.disarm_reason == "CONFORMAL_UNBOUNDED_INTERVAL":
            unbounded += 1
        elif verdict.lower_bound_bps is not None and verdict.upper_bound_bps is not None:
            covered = verdict.lower_bound_bps < outcome.target_bps < verdict.upper_bound_bps
        else:
            raise ValueError("unavailable shadow interval")
        totals["baseline"].observe(row.sector, _ONE, net, covered)
        totals["mapie_only"].observe(row.sector, gate, net, covered)
        totals["sector_cap_only"].observe(row.sector, cap, net, covered)
        totals["combined"].observe(row.sector, cap if gate else _ZERO, net, covered)

    # The baseline observes every proposal at full size, including every ACI rejection.
    baseline = totals["baseline"]
    return FourArmAblationReport(
        observation_count=len(observations),
        unconditional_interval_coverage=(baseline.covered + unbounded) / len(observations),
        unbounded_count=unbounded,
        bounded_count=baseline.bounded,
        bounded_hits=baseline.covered,
        bounded_coverage=baseline.covered / baseline.bounded if baseline.bounded else None,
        sector_fit_available=sector_fit_available,
        arms={name: arm.metrics() for name, arm in totals.items()},
        input_digest_sha256=_replay_input_digest(
            history, observations, sector_returns, proposed_gross_pct
        ),
        config=model.config,
    )
