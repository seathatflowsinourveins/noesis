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
from dataclasses import dataclass, field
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
    from mapie.regression import SplitConformalRegressor

SCHEMA_VERSION: Final = "tier0.conformal-sector-risk.v1"
FIT_CUTOFF_UTC: Final = datetime(2026, 10, 1, 23, 59, 59, tzinfo=UTC)
_SECTORS: Final = tuple(code for code, _, _ in GICS_SECTORS)
_ZERO: Final = Decimal("0")
_ONE: Final = Decimal("1")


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
    order_eligible: Literal[False] = field(default=False, init=False)


class ConformalBreakoutDisarmer:
    """Split conformal regression on disjoint, ordered FIT and calibration observations."""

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
        self._model: SplitConformalRegressor | None = None
        self._payload: bytes | None = None
        self._calibration_samples = 0

    def _split(
        self, rows: Sequence[BreakoutObservation]
    ) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if len(rows) < self._minimum:
            raise ValueError("insufficient fit or calibration samples")
        clocks = [_utc(row.ts_utc) for row in rows]
        if max(clocks) > self._cutoff:
            raise ValueError("observation after fit cutoff")
        if any(a > b for a, b in pairwise(clocks)):
            raise ValueError("observations must be chronological")
        x = np.asarray([row.features for row in rows], dtype=float)
        y = np.asarray([row.target_bps for row in rows], dtype=float)
        if x.ndim != 2 or not x.shape[1] or y.ndim != 1:
            raise ValueError("expected feature vectors and scalar targets")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite fit or calibration observation")
        records = [
            {"ts_utc": t.isoformat(), "features": features.tolist(), "target_bps": float(target)}
            for t, features, target in zip(clocks, x, y, strict=True)
        ]
        return x, y, records

    def fit(
        self, fit: Sequence[BreakoutObservation], calibration: Sequence[BreakoutObservation]
    ) -> Self:
        from mapie.regression import SplitConformalRegressor

        self._model = self._payload = None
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
        self._calibration_samples = len(cal)
        self._model = model
        return self

    def evaluate_candidate(
        self, features: Sequence[float], *, roundtrip_cost_bps: float
    ) -> ConformalDisarmVerdict:
        floor = 2 * float(roundtrip_cost_bps)
        x = np.asarray(features, dtype=float)
        lower = upper = point = None
        reason = None
        if not math.isfinite(floor) or not np.isfinite(x).all():
            reason = "CONFORMAL_NON_FINITE_FEATURES"
        elif floor < 0:
            raise ValueError("roundtrip cost must be non-negative")
        elif self._model is None:
            reason = "CONFORMAL_UNCALIBRATED"
        else:
            prediction, bounds = self._model.predict_interval(x[None, :])
            if not np.isfinite(prediction).all() or not np.isfinite(bounds).all():
                reason = "CONFORMAL_NON_FINITE_FEATURES"
            else:
                point = float(prediction[0])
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
    from arch import arch_model

    try:
        # Fit in percentage points, then convert daily sigma back to fractional annual vol.
        model = arch_model(
            returns * 100, mean="zero", vol="garch", p=1, q=1, dist="normal", rescale=False
        )
        result = model.fit(disp="off", show_warning=False)
        if result.convergence_flag != 0:
            return None
        sigma = float(result.conditional_volatility[-1]) * math.sqrt(252) / 100
        return sigma if math.isfinite(sigma) and sigma > 0 else None
    except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError):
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
        except InvalidOperation:
            return block("INVALID_EXPOSURE")
        if not gross.is_finite() or gross < 0 or not proposed.is_finite() or proposed <= 0:
            return block("INVALID_EXPOSURE")

        regime: Literal["CALM", "ELEVATED", "STRESS"] = "CALM"
        if sigma > self._target:
            regime = "STRESS" if sigma >= 2 * self._target else "ELEVATED"
        with localcontext() as ctx:
            ctx.rounding = ROUND_DOWN
            vol_cap = min(_ONE, Decimal(str(self._target)) / Decimal(str(sigma)))
            budget = Decimal(str(weight)) * 100 * vol_cap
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
    if rows.is_empty() or not rows["sector"].is_in(_SECTORS).fill_null(False).all():
        raise ValueError("expected mapped sector observations")
    metrics = ["daily_return", "exposure_pct"]
    values = rows.select("ts_utc", "sector", *metrics).cast(dict.fromkeys(metrics, pl.Float64))
    if not np.isfinite(values.select(metrics).to_numpy()).all():
        raise ValueError("expected finite returns and exposures")
    keys = ["ts_utc", "sector"]
    result = (
        values.group_by(keys)
        .agg(pl.col("daily_return").mean(), pl.col("exposure_pct").abs().sum().alias("gross_pct"))
        .sort(keys)
    )
    # Keep full clock precision across DuckDB's TIMESTAMPTZ conversion boundary.
    with duckdb.connect(":memory:") as db:
        db.register("positions", values.with_columns(pl.col("ts_utc").cast(pl.Int64)))
        reference = db.sql("""
            SELECT ts_utc, sector, avg(daily_return) AS daily_return,
                   sum(abs(exposure_pct)) AS gross_pct
            FROM positions GROUP BY ts_utc, sector ORDER BY ts_utc, sector
        """).pl()
    columns = ["daily_return", "gross_pct"]
    actual = result.select(columns).to_numpy()
    if (
        not result.select(pl.col("ts_utc").cast(pl.Int64), "sector").equals(reference.select(keys))
        or not np.isfinite(actual).all()
        or not np.allclose(actual, reference.select(columns).to_numpy(), rtol=0, atol=1e-12)
    ):
        raise ValueError("Polars and DuckDB sector aggregates disagree")
    return result
