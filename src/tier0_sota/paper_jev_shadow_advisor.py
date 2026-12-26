"""Designated Paper-Lane JEV / Decision-Model Shadow Calibration Advisor (ADR-0048).

Pure-stdlib exact-``Decimal`` calibration (prior-shift, temperature/Platt, isotonic, and
duck-typed PR #465 ``evals/jev_decision_engine.py`` protocol), ``NO_TRADE`` abstention,
statistical promotion lock, and descriptor-pinned atomic secret-scrubbed JSONL persistence
bound strictly to ``paper_jev_shadow_v1`` (``paper_only=True``, ``live_execution_enabled=False``,
``order_eligible=False``, ``semi_auto_confirmed=False``).

Official ADR-0048 provenance: ``github.com/typesafe-ai`` ONLY (``arXiv:2611.26716v1``,
``OpenReview:H4YwGrbqLN``, ``arXiv:2612.04322v1``). Zero ``assert`` runtime guards.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import re
import secrets
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_EVEN, Context, Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Final, Literal, Protocol, runtime_checkable
from zoneinfo import ZoneInfo

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

RECEIPT_SCHEMA_VERSION: Final[str] = "tier0.paper-jev-shadow-receipt.v1"
DESIGNATED_PAPER_LANE_ID: Final[Literal["paper_jev_shadow_v1"]] = "paper_jev_shadow_v1"
OFFICIAL_JEV_UPSTREAM_ORG: Final[str] = "github.com/typesafe-ai"
ADR0048_OFFICIAL_REFERENCES: Final[tuple[str, ...]] = (
    "arXiv:2611.26716v1",
    "OpenReview:H4YwGrbqLN",
    "arXiv:2612.04322v1",
)
TRACK_1_CATALYST_IGNITION: Final[Literal["H-W35-01"]] = "H-W35-01"
TRACK_2_TECHNICAL_IGNITION: Final[Literal["H-W35-02"]] = "H-W35-02"
TrackId = Literal["H-W35-01", "H-W35-02"]
PromotionStatus = Literal["PAPER_SHADOW_ONLY", "PAPER_PROMOTION_ELIGIBLE"]
ShadowAction = Literal["PAPER_SHADOW_SIGNAL", "NO_TRADE"]
NumericInput = Decimal | int | float | str

MAX_CPCV_PBO_EXCLUSIVE: Final[Decimal] = Decimal("0.50")
MIN_DSR_INCLUSIVE: Final[Decimal] = Decimal("0.95")
DEFAULT_MIN_CONFIDENCE: Final[Decimal] = Decimal("0.60")
DEFAULT_MAX_ENTROPY_BITS: Final[Decimal] = Decimal("0.85")
FIT_CUTOFF_DATE_INCLUSIVE: Final[date] = date(2026, 10, 1)
SEALED_HOLDOUT_START_DATE: Final[date] = date(2026, 10, 2)
SEALED_HOLDOUT_END_DATE: Final[date] = date(2026, 10, 15)
_NY_TZ: Final[ZoneInfo] = ZoneInfo("America/New_York")
FORBIDDEN_LANE_TOKENS: Final[tuple[str, ...]] = ("live", "funded", "prod", "real", "mainnet")

_Z, _H, _O, _T, _CLAMP = Decimal("0"), Decimal("0.5"), Decimal("1"), Decimal("2"), Decimal("500")
_CTX, _Q = Context(prec=50), Decimal("0.000000000001")
_NOFOLLOW: Final[int] = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY: Final[int] = getattr(os, "O_DIRECTORY", 0)
_REPO_RE = re.compile(r"^github\.com/typesafe-ai(?:/[A-Za-z0-9._-]+)?$")
_SYM_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,14}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")
_SEC_KEY_RE = re.compile(r"(?i)(?:api_?key|secret|token|password|private_?key|authorization)$")
_SEC_VAL_RE = re.compile(
    r"(?i)(?:\bsk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}\b|\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b"
    r"|\bAKIA[0-9A-Z]{16}\b|\bAIza[0-9A-Za-z_\-]{35}\b|\b(?:PK|AK)[A-Z0-9]{18,}\b"
    r"|\bbearer\s+[A-Za-z0-9._\-]{16,}|-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"
    r"|\b(?:api_?key|secret|token|password)\s*[:=]\s*\S{8,})"
)
_REQUIRED_ENV_LOCKS: Final[tuple[tuple[str, str], ...]] = (
    ("LIVE_EXECUTION_ENABLED", "false"),
    ("SEMI_AUTO_CONFIRMED", "false"),
    ("PAPER_ONLY", "true"),
    ("ORDER_ELIGIBLE", "false"),
)


def to_exact_decimal(value: Any, *, field_name: str) -> Decimal:
    """Convert finite numeric input to exact ``Decimal`` (rejects ``bool`` and NaN/Inf)."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} rejects bool")
    if isinstance(value, Decimal):
        d = value
    elif isinstance(value, int):
        d = Decimal(value)
    elif isinstance(value, float) and math.isfinite(value):
        d = Decimal(str(value))
    elif isinstance(value, str) and value.strip() and "_" not in value:
        try:
            d = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValueError(f"{field_name} invalid Decimal") from exc
    else:
        raise ValueError(f"{field_name} invalid/non-finite numeric")
    if not d.is_finite():
        raise ValueError(f"{field_name} non-finite")
    return _Z if d == _Z else d


def _prob(v: Any, n: str, *, strict_open: bool = False) -> Decimal:
    d = to_exact_decimal(v, field_name=n)
    if not ((_Z < d < _O) if strict_open else (_Z <= d <= _O)):
        raise ValueError(f"{n} out of probability range")
    return d


def _bool(v: Any, n: str) -> bool:
    if type(v) is not bool:
        raise ValueError(f"{n} must be strict bool")
    return v


def _str(v: Any, n: str) -> str:
    if not isinstance(v, str) or not v.strip() or any(c in v for c in "\n\r\x00"):
        raise ValueError(f"{n} must be clean non-empty str")
    return v.strip()


def _int(v: Any, n: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise ValueError(f"{n} must be int >= {lo}")
    return v


def _utc(v: Any, n: str) -> datetime:
    if not isinstance(v, datetime) or v.tzinfo is None or v.utcoffset() is None:
        raise ValueError(f"{n} must be timezone-aware datetime")
    return v.astimezone(UTC)


def _q(v: Decimal) -> Decimal:
    q = _Z if v <= _Z else (_O if v >= _O else v.quantize(_Q, rounding=ROUND_HALF_EVEN))
    return _Z if q <= _Z else (_O if q >= _O else q)


def format_exact_decimal(v: Decimal) -> str:
    """Lossless context-independent ``Decimal`` serialization (never rounds via ``normalize``)."""
    d = to_exact_decimal(v, field_name="decimal")
    if d == _Z:
        return "0"
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def compute_receipt_sha256(body: Mapping[str, Any]) -> str:
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def validate_track_id(track_id: Any) -> TrackId:
    """Enforce Track-1 (``H-W35-01``) or Track-2 (``H-W35-02``) strictly."""
    if track_id in (TRACK_1_CATALYST_IGNITION, TRACK_2_TECHNICAL_IGNITION):
        return track_id
    raise ValueError(f"Unsupported track_id {track_id!r}")


def validate_official_jev_source(source: Any) -> str:
    """Enforce ADR-0048 provenance: ``github.com/typesafe-ai`` ONLY."""
    raw = _str(source, "upstream_source").lower()
    if raw.startswith("http://"):
        raise ValueError(f"Insecure source rejected: {source!r}")
    norm = raw.removeprefix("https://").removesuffix(".git").rstrip("/")
    if any(c in norm for c in ("..", "@", "?", "#")) or not _REPO_RE.fullmatch(norm):
        raise ValueError(f"Unofficial source rejected: {source!r}")
    return norm


def validate_lane_id(lane_id: Any) -> Literal["paper_jev_shadow_v1"]:
    """Require designated paper lane and reject live/funded/prod/real tokens."""
    if not isinstance(lane_id, str) or not lane_id:
        raise ValueError("lane_id required")
    if any(t in lane_id.lower() for t in FORBIDDEN_LANE_TOKENS):
        raise ValueError(f"Forbidden live/funded/prod/real lane: {lane_id!r}")
    if lane_id != DESIGNATED_PAPER_LANE_ID:
        raise ValueError(f"Undesignated lane_id: {lane_id!r}")
    return DESIGNATED_PAPER_LANE_ID


def verify_paper_lane_safety(
    *,
    lane_id: Any = DESIGNATED_PAPER_LANE_ID,
    paper_only: Any = True,
    order_eligible: Any = False,
    live_execution_enabled: Any = False,
    semi_auto_confirmed: Any = False,
    upstream_source: Any = OFFICIAL_JEV_UPSTREAM_ORG,
    env: Mapping[str, str] | None = None,
) -> str:
    """Fail closed on live/funded/order-eligible flags, process env, overrides, or unofficial repo.

    Always validates ``os.environ`` independently of any caller-supplied ``env`` mapping so
    passing ``env={}`` can never bypass host live-execution safety locks.
    """
    validate_lane_id(lane_id)
    if not (
        _bool(paper_only, "paper_only") is True
        and _bool(order_eligible, "order_eligible") is False
        and _bool(live_execution_enabled, "live_execution_enabled") is False
        and _bool(semi_auto_confirmed, "semi_auto_confirmed") is False
    ):
        raise ValueError("Paper-only / non-order-eligible invariant violated")
    sources: tuple[Mapping[str, str], ...] = (os.environ,) if env is None else (os.environ, env)
    for src in sources:
        if not isinstance(src, Mapping):
            raise ValueError("env must be a Mapping[str, str]")
        for ek, req in _REQUIRED_ENV_LOCKS:
            if (val := src.get(ek)) is not None and (
                not isinstance(val, str) or val.strip().lower() != req
            ):
                raise ValueError(f"{ek} must remain {req!r}")
    return validate_official_jev_source(upstream_source)


@runtime_checkable
class JevCalibratorProtocol(Protocol):
    """Duck-typed protocol plug-compatible with local & PR #465 JEV calibrators."""

    def calibrate(self, raw_prob: Decimal, /) -> Any: ...


def _log_odds_shift(hist: Decimal, model: Decimal) -> Decimal:
    """Use the caller's isolated Decimal context for both calibration paths."""
    return (hist / (_O - hist)).ln() - (model / (_O - model)).ln()


class PlattCalibrator:
    """Exact-``Decimal`` Platt, temperature (T=1/slope), & ADR-0048 prior-shift calibrator."""

    __slots__ = ("intercept", "slope")

    def __init__(self, slope: NumericInput = _O, intercept: NumericInput = _Z) -> None:
        s = to_exact_decimal(slope, field_name="slope")
        if s <= _Z:
            raise ValueError("slope must be > 0")
        self.slope = s
        self.intercept = to_exact_decimal(intercept, field_name="intercept")

    @classmethod
    def from_temperature(cls, temperature: NumericInput) -> PlattCalibrator:
        t = to_exact_decimal(temperature, field_name="temperature")
        if t <= _Z:
            raise ValueError("temperature must be > 0")
        with localcontext(_CTX):
            return cls(_O / t, _Z)

    @classmethod
    def from_prior_shift(cls, hist_rate: NumericInput, model_rate: NumericInput) -> PlattCalibrator:
        h = _prob(hist_rate, "hist", strict_open=True)
        m = _prob(model_rate, "model", strict_open=True)
        with localcontext(_CTX):
            return cls(_O, _log_odds_shift(h, m))

    def calibrate(self, raw_prob: NumericInput, *, as_of_utc: datetime | None = None) -> Decimal:
        if as_of_utc is not None:
            _utc(as_of_utc, "as_of_utc")
        p = _prob(raw_prob, "raw_prob")
        if p in (_Z, _O):
            return p
        with localcontext(_CTX):
            z = self.slope * (p / (_O - p)).ln() + self.intercept
            if abs(z) > _CLAMP:
                return _O if z > _Z else _Z
            return _q(_O / (_O + (-z).exp()) if z >= _Z else z.exp() / (_O + z.exp()))


class IsotonicCalibrator:
    """Exact-``Decimal`` monotone piecewise-linear isotonic calibrator."""

    __slots__ = ("knots",)

    def __init__(self, knots: Sequence[Sequence[NumericInput]]) -> None:
        if not isinstance(knots, Sequence) or isinstance(knots, (str, bytes)) or len(knots) < 2:
            raise ValueError("IsotonicCalibrator requires >= 2 knots")
        pts: list[tuple[Decimal, Decimal]] = []
        for i, pair in enumerate(knots):
            if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
                raise ValueError(f"knots[{i}] must be 2-tuple")
            x, y = _prob(pair[0], f"x[{i}]"), _prob(pair[1], f"y[{i}]")
            if pts and (x <= pts[-1][0] or y < pts[-1][1]):
                raise ValueError(f"knots non-monotonic at {i}")
            pts.append((x, y))
        self.knots: tuple[tuple[Decimal, Decimal], ...] = tuple(pts)

    def calibrate(self, raw_prob: NumericInput, *, as_of_utc: datetime | None = None) -> Decimal:
        if as_of_utc is not None:
            _utc(as_of_utc, "as_of_utc")
        p = _prob(raw_prob, "raw_prob")
        if p <= self.knots[0][0]:
            return self.knots[0][1]
        for (x0, y0), (x1, y1) in zip(self.knots, self.knots[1:], strict=False):
            if p <= x1:
                with localcontext(_CTX):
                    return _q(y0 + ((p - x0) / (x1 - x0)) * (y1 - y0))
        return self.knots[-1][1]


def invoke_jev_calibrator(
    calibrator: JevCalibratorProtocol, raw_prob: NumericInput, *, as_of_utc: datetime | None = None
) -> Decimal:
    """Invoke duck-typed JEV calibrator (incl. PR #465) and return exact ``Decimal`` in [0,1]."""
    if not isinstance(calibrator, JevCalibratorProtocol):
        raise ValueError("calibrator must satisfy JevCalibratorProtocol")
    p_raw = _prob(raw_prob, "raw_prob")
    ts = _utc(as_of_utc, "as_of_utc") if as_of_utc is not None else None
    fn: Any = calibrator.calibrate
    ps = inspect.signature(fn).parameters
    kw = (
        {"as_of_utc": ts}
        if ts is not None and "as_of_utc" in ps
        else ({"decision_ts_utc": ts} if ts is not None and "decision_ts_utc" in ps else {})
    )
    res = fn(p_raw, **kw)
    if isinstance(res, Decimal):
        val: Any = res
    elif isinstance(res, Mapping):
        if "prior_shifted" in res and res["prior_shifted"] is not True:
            raise ValueError("Calibrator returned prior_shifted != True")
        val = res.get("calibrated_p", res.get("calibrated_prob"))
    elif hasattr(res, "calibrated_p") or hasattr(res, "calibrated_prob"):
        if hasattr(res, "prior_shifted") and res.prior_shifted is not True:
            raise ValueError("Calibrator returned prior_shifted != True")
        val = getattr(res, "calibrated_p", getattr(res, "calibrated_prob", None))
    else:
        raise ValueError(f"Unsupported calibrator return {type(res).__name__}")
    if isinstance(val, bool) or not isinstance(val, Decimal):
        raise ValueError(f"Calibrator must yield exact Decimal, got {type(val).__name__}")
    return _prob(val, "calibrated_prob")


def compute_binary_entropy(prob: NumericInput) -> Decimal:
    """Exact-``Decimal`` binary Shannon entropy in bits ``H(p) in [0, 1]``."""
    p = _prob(prob, "prob")
    if p in (_Z, _O):
        return _Z
    if p == _H:
        return _O
    with localcontext(_CTX):
        ln2 = _T.ln()
        return _q(-(p * (p.ln() / ln2) + (_O - p) * ((_O - p).ln() / ln2)))


def is_sealed_holdout_timestamp(value: datetime) -> bool:
    """Return ``True`` if ``value`` is in sealed holdout ``2026-10-02..2026-10-15`` (UTC/ET)."""
    dt = _utc(value, "timestamp")
    utc_d = dt.date()
    ny_d = dt.astimezone(_NY_TZ).date()
    return (SEALED_HOLDOUT_START_DATE <= utc_d <= SEALED_HOLDOUT_END_DATE) or (
        SEALED_HOLDOUT_START_DATE <= ny_d <= SEALED_HOLDOUT_END_DATE
    )


def is_prewall_fit_timestamp(value: datetime) -> bool:
    """Return ``True`` iff ``value`` satisfies ``FIT <= 2026-10-01`` (UTC & ET), non-holdout."""
    dt = _utc(value, "timestamp")
    if is_sealed_holdout_timestamp(dt):
        return False
    return (
        dt.date() <= FIT_CUTOFF_DATE_INCLUSIVE
        and dt.astimezone(_NY_TZ).date() <= FIT_CUTOFF_DATE_INCLUSIVE
    )


def enforce_calibration_pit_wall(value: datetime, *, field_name: str) -> datetime:
    """Enforce ``FIT <= 2026-10-01`` and unconditional sealed-holdout exclusion."""
    dt = _utc(value, field_name)
    if is_sealed_holdout_timestamp(dt):
        raise ValueError(
            f"Sealed holdout violation in {field_name}: {dt.isoformat()} falls inside "
            f"{SEALED_HOLDOUT_START_DATE.isoformat()}..{SEALED_HOLDOUT_END_DATE.isoformat()}"
        )
    if not is_prewall_fit_timestamp(dt):
        raise ValueError(
            f"Pre-wall FIT cutoff violation in {field_name}: {dt.isoformat()} exceeds "
            f"FIT <= {FIT_CUTOFF_DATE_INCLUSIVE.isoformat()}"
        )
    return dt


def enforce_causal_clock(as_of_utc: datetime, last_calibration_utc: datetime) -> None:
    """Raise ``ValueError`` when ``as_of_utc <= last_calibration_utc`` or PIT wall is violated."""
    a = _utc(as_of_utc, "as_of_utc")
    c = enforce_calibration_pit_wall(last_calibration_utc, field_name="last_calibration_utc")
    if is_sealed_holdout_timestamp(a):
        raise ValueError(
            f"Sealed holdout violation in as_of_utc: {a.isoformat()} falls inside "
            f"{SEALED_HOLDOUT_START_DATE.isoformat()}..{SEALED_HOLDOUT_END_DATE.isoformat()}"
        )
    if a <= c:
        raise ValueError(f"Causal lookahead violation: {a.isoformat()} <= {c.isoformat()}")


@dataclass(frozen=True, slots=True)
class CalibrationObservation:
    observation_id: str
    track_id: TrackId
    observed_at_utc: datetime
    predicted_prob: Decimal
    outcome: bool
    trap_flag: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "observation_id", _str(self.observation_id, "observation_id"))
        object.__setattr__(self, "track_id", validate_track_id(self.track_id))
        object.__setattr__(
            self,
            "observed_at_utc",
            enforce_calibration_pit_wall(self.observed_at_utc, field_name="observed_at_utc"),
        )
        object.__setattr__(self, "predicted_prob", _prob(self.predicted_prob, "predicted_prob"))
        _bool(self.outcome, "outcome")
        _bool(self.trap_flag, "trap_flag")


@dataclass(frozen=True, slots=True)
class CalibrationMetricsReport:
    track_id: TrackId
    sample_count: int
    num_bins: int
    brier_score: Decimal
    ece: Decimal
    mean_entropy_bits: Decimal
    trap_count: int


def _decimal_calibration_metrics(
    probabilities: Sequence[Decimal], outcomes: Sequence[Decimal], num_bins: int
) -> tuple[Decimal, Decimal, list[tuple[int, Decimal | None, Decimal | None, Decimal]]]:
    """Score validated pairs before any lane-specific rounding, in the caller's context."""
    n = Decimal(len(probabilities))
    counts = [0] * num_bins
    predictions = [_Z] * num_bins
    positives = [_Z] * num_bins
    brier = _Z
    for p, y in zip(probabilities, outcomes, strict=True):
        i = min(int(p * num_bins), num_bins - 1)
        counts[i] += 1
        predictions[i] += p
        positives[i] += y
        error = p - y
        brier += error * error

    ece = _Z
    bins: list[tuple[int, Decimal | None, Decimal | None, Decimal]] = []
    for count, predicted, positive in zip(counts, predictions, positives, strict=True):
        if not count:
            bins.append((0, None, None, _Z))
            continue
        confidence, accuracy = predicted / count, positive / count
        gap = abs(accuracy - confidence)
        ece += (Decimal(count) / n) * gap
        bins.append((count, confidence, accuracy, gap))
    return brier / n, ece, bins


def compute_calibration_metrics(
    observations: Sequence[CalibrationObservation],
    *,
    num_bins: int = 10,
    expected_track_id: TrackId | None = None,
    calibration_cutoff_utc: datetime | None = None,
) -> CalibrationMetricsReport:
    """Exact-``Decimal`` track-isolated Brier score, ECE, and mean entropy."""
    m = _int(num_bins, "num_bins", 1)
    if (
        not isinstance(observations, Sequence)
        or isinstance(observations, (str, bytes))
        or len(observations) == 0
    ):
        raise ValueError("observations must be non-empty sequence")
    track = validate_track_id(expected_track_id) if expected_track_id is not None else None
    cut = (
        enforce_calibration_pit_wall(calibration_cutoff_utc, field_name="calibration_cutoff_utc")
        if calibration_cutoff_utc
        else None
    )
    n_d = Decimal(len(observations))
    for i, o in enumerate(observations):
        if not isinstance(o, CalibrationObservation):
            raise ValueError(f"observations[{i}] invalid")
        enforce_calibration_pit_wall(o.observed_at_utc, field_name=f"observations[{i}]")
        track = o.track_id if track is None else track
        if o.track_id != track:
            raise ValueError(f"Cross-track blending forbidden: {track!r} vs {o.track_id!r}")
        if cut is not None and o.observed_at_utc > cut:
            raise ValueError(f"Causal lookahead violation in observations[{i}]")
    if track is None:  # pragma: no cover
        raise ValueError("Missing track_id")
    with localcontext(_CTX):
        brier, ece, _ = _decimal_calibration_metrics(
            [o.predicted_prob for o in observations],
            [_O if o.outcome else _Z for o in observations],
            m,
        )
        ent = sum((compute_binary_entropy(o.predicted_prob) for o in observations), _Z)
        return CalibrationMetricsReport(
            track,
            len(observations),
            m,
            _q(brier),
            _q(ece),
            _q(ent / n_d),
            sum(o.trap_flag for o in observations),
        )


@dataclass(frozen=True, slots=True)
class StatisticalPromotionEvidence:
    """Validated, track-bound CPCV PBO & DSR statistical evidence for paper-lane promotion."""

    track_id: TrackId
    cpcv_pbo: Decimal | None
    dsr: Decimal | None
    sample_count: int
    min_sample_count: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "track_id", validate_track_id(self.track_id))
        if self.cpcv_pbo is not None:
            object.__setattr__(self, "cpcv_pbo", _prob(self.cpcv_pbo, "cpcv_pbo"))
        if self.dsr is not None:
            object.__setattr__(self, "dsr", _prob(self.dsr, "dsr"))
        object.__setattr__(self, "sample_count", _int(self.sample_count, "sample_count", 0))
        object.__setattr__(
            self, "min_sample_count", _int(self.min_sample_count, "min_sample_count", 1)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "cpcv_pbo": None if self.cpcv_pbo is None else format_exact_decimal(self.cpcv_pbo),
            "dsr": None if self.dsr is None else format_exact_decimal(self.dsr),
            "sample_count": self.sample_count,
            "min_sample_count": self.min_sample_count,
        }


def _compute_promotion_verdict(
    evidence: StatisticalPromotionEvidence,
) -> tuple[PromotionStatus, bool, tuple[str, ...]]:
    pbo, dsr = evidence.cpcv_pbo, evidence.dsr
    reasons = tuple(
        r
        for cond, r in (
            (pbo is None, "MISSING_CPCV_PBO"),
            (pbo is not None and pbo >= MAX_CPCV_PBO_EXCLUSIVE, "CPCV_PBO_AT_OR_ABOVE_0_50"),
            (dsr is None, "MISSING_DSR"),
            (dsr is not None and dsr < MIN_DSR_INCLUSIVE, "DSR_BELOW_0_95"),
            (evidence.sample_count < evidence.min_sample_count, "INSUFFICIENT_CALIBRATION_SAMPLES"),
        )
        if cond
    )
    ok = not reasons
    return ("PAPER_PROMOTION_ELIGIBLE" if ok else "PAPER_SHADOW_ONLY"), ok, reasons


@dataclass(frozen=True, slots=True)
class PromotionGateResult:
    """Self-verifying promotion gate bound to ``StatisticalPromotionEvidence`` (unforgeable)."""

    evidence: StatisticalPromotionEvidence
    track_id: TrackId
    promotion_status: PromotionStatus
    paper_promotion_eligible: bool
    blocking_reasons: tuple[str, ...]
    paper_only: Literal[True] = True
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, StatisticalPromotionEvidence):
            raise ValueError("evidence must be StatisticalPromotionEvidence")
        verify_paper_lane_safety(
            paper_only=self.paper_only,
            order_eligible=self.order_eligible,
            live_execution_enabled=self.live_execution_enabled,
            semi_auto_confirmed=self.semi_auto_confirmed,
        )
        expected_status, expected_ok, expected_reasons = _compute_promotion_verdict(self.evidence)
        if (
            self.track_id != self.evidence.track_id
            or self.promotion_status != expected_status
            or _bool(self.paper_promotion_eligible, "paper_promotion_eligible") is not expected_ok
            or self.blocking_reasons != expected_reasons
        ):
            raise ValueError("PromotionGateResult disagrees with underlying statistical evidence")


def evaluate_paper_promotion_gate(
    evidence: StatisticalPromotionEvidence, *, expected_track_id: TrackId | None = None
) -> PromotionGateResult:
    """Enforce CPCV PBO < 0.50 & DSR >= 0.95 (never LIVE_ELIGIBLE, always order_eligible=False)."""
    if not isinstance(evidence, StatisticalPromotionEvidence):
        raise ValueError("evidence must be StatisticalPromotionEvidence")
    if expected_track_id is not None and evidence.track_id != validate_track_id(expected_track_id):
        raise ValueError("Cross-track promotion evidence rejected")
    status, ok, reasons = _compute_promotion_verdict(evidence)
    return PromotionGateResult(evidence, evidence.track_id, status, ok, reasons)


@dataclass(frozen=True, slots=True)
class PaperJevSignalInput:
    signal_id: str
    symbol: str
    track_id: TrackId
    as_of_utc: datetime
    raw_prob: Decimal
    trap_flag: bool = False
    cannot_tell: bool = False
    lane_id: Literal["paper_jev_shadow_v1"] = DESIGNATED_PAPER_LANE_ID
    paper_only: Literal[True] = True
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False

    def __post_init__(self) -> None:
        verify_paper_lane_safety(
            lane_id=self.lane_id,
            paper_only=self.paper_only,
            order_eligible=self.order_eligible,
            live_execution_enabled=self.live_execution_enabled,
            semi_auto_confirmed=self.semi_auto_confirmed,
        )
        sym = _str(self.symbol, "symbol").upper()
        if not _SYM_RE.fullmatch(sym):
            raise ValueError(f"Invalid symbol {self.symbol!r}")
        object.__setattr__(self, "signal_id", _str(self.signal_id, "signal_id"))
        object.__setattr__(self, "symbol", sym)
        object.__setattr__(self, "track_id", validate_track_id(self.track_id))
        object.__setattr__(self, "as_of_utc", _utc(self.as_of_utc, "as_of_utc"))
        object.__setattr__(self, "raw_prob", _prob(self.raw_prob, "raw_prob"))
        _bool(self.trap_flag, "trap_flag")
        _bool(self.cannot_tell, "cannot_tell")


@dataclass(frozen=True, slots=True)
class PaperJevShadowDecision:
    signal_id: str
    symbol: str
    track_id: TrackId
    as_of_utc: datetime
    last_calibration_utc: datetime
    causal_pit_valid: bool
    raw_prob: Decimal
    calibrated_prob: Decimal | None
    entropy_bits: Decimal | None
    trap_flag: bool
    cannot_tell: bool
    action: ShadowAction
    abstained: bool
    abstention_reasons: tuple[str, ...]
    promotion_evidence: StatisticalPromotionEvidence
    promotion_status: PromotionStatus
    promotion_blocking_reasons: tuple[str, ...]
    upstream_source: str = OFFICIAL_JEV_UPSTREAM_ORG
    receipt_sha256: str = ""
    lane_id: Literal["paper_jev_shadow_v1"] = DESIGNATED_PAPER_LANE_ID
    paper_only: Literal[True] = True
    order_eligible: Literal[False] = False
    live_execution_enabled: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False

    def _receipt_body(self) -> dict[str, Any]:
        return {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "adr_references": list(ADR0048_OFFICIAL_REFERENCES),
            "lane_id": self.lane_id,
            "upstream_source": self.upstream_source,
            "signal_id": self.signal_id,
            "symbol": self.symbol,
            "track_id": self.track_id,
            "as_of_utc": self.as_of_utc.isoformat(),
            "last_calibration_utc": self.last_calibration_utc.isoformat(),
            "causal_pit_valid": self.causal_pit_valid,
            "raw_prob": format_exact_decimal(self.raw_prob),
            "calibrated_prob": (
                None if self.calibrated_prob is None else format_exact_decimal(self.calibrated_prob)
            ),
            "entropy_bits": (
                None if self.entropy_bits is None else format_exact_decimal(self.entropy_bits)
            ),
            "trap_flag": self.trap_flag,
            "cannot_tell": self.cannot_tell,
            "action": self.action,
            "abstained": self.abstained,
            "abstention_reasons": list(self.abstention_reasons),
            "promotion_evidence": self.promotion_evidence.to_dict(),
            "promotion_status": self.promotion_status,
            "promotion_blocking_reasons": list(self.promotion_blocking_reasons),
            "paper_only": self.paper_only,
            "order_eligible": self.order_eligible,
            "live_execution_enabled": self.live_execution_enabled,
            "semi_auto_confirmed": self.semi_auto_confirmed,
        }

    def to_receipt_dict(self) -> dict[str, Any]:
        body = self._receipt_body()
        return {**body, "receipt_sha256": self.receipt_sha256 or compute_receipt_sha256(body)}

    def __post_init__(self) -> None:
        src = verify_paper_lane_safety(
            lane_id=self.lane_id,
            paper_only=self.paper_only,
            order_eligible=self.order_eligible,
            live_execution_enabled=self.live_execution_enabled,
            semi_auto_confirmed=self.semi_auto_confirmed,
            upstream_source=self.upstream_source,
        )
        sid = _str(self.signal_id, "signal_id")
        if not isinstance(self.symbol, str) or not _SYM_RE.fullmatch(self.symbol):
            raise ValueError(f"Invalid symbol {self.symbol!r}")
        tid = validate_track_id(self.track_id)
        a = _utc(self.as_of_utc, "as_of_utc")
        c = enforce_calibration_pit_wall(self.last_calibration_utc, field_name="last_cal")
        in_holdout = is_sealed_holdout_timestamp(a)
        causal = _bool(self.causal_pit_valid, "causal_pit_valid")
        if causal != ((a > c) and not in_holdout):
            raise ValueError("causal_pit_valid disagrees with timestamps or sealed holdout wall")
        raw_p = _prob(self.raw_prob, "raw_prob")
        trap = _bool(self.trap_flag, "trap_flag")
        cant = _bool(self.cannot_tell, "cannot_tell")
        if not causal:
            if (
                self.calibrated_prob is not None
                or self.entropy_bits is not None
                or self.action != "NO_TRADE"
            ):
                raise ValueError("Causal lookahead must emit NO_TRADE with null prob/entropy")
            cal_p: Decimal | None = None
            ent_b: Decimal | None = None
        else:
            if self.calibrated_prob is None or self.entropy_bits is None:
                raise ValueError("Causal decision requires calibrated_prob and entropy_bits")
            cal_p = _prob(self.calibrated_prob, "calibrated_prob")
            ent_b = _prob(self.entropy_bits, "entropy_bits")
        if not isinstance(self.abstention_reasons, tuple) or not isinstance(
            self.promotion_blocking_reasons, tuple
        ):
            raise ValueError("reasons must be tuple[str, ...]")
        ar = tuple(_str(x, "abstention_reasons") for x in self.abstention_reasons)
        pr = tuple(_str(x, "promotion_blocking_reasons") for x in self.promotion_blocking_reasons)
        abstained = _bool(self.abstained, "abstained")
        if (
            self.action not in ("PAPER_SHADOW_SIGNAL", "NO_TRADE")
            or abstained != (self.action == "NO_TRADE")
            or abstained != (len(ar) > 0)
        ):
            raise ValueError("Invalid action/abstained/abstention_reasons consistency")
        if not causal and not in_holdout and "CAUSAL_LOOKAHEAD_CLOCK_VIOLATION" not in ar:
            raise ValueError(
                "Non-causal out-of-holdout decision must cite CAUSAL_LOOKAHEAD_CLOCK_VIOLATION"
            )
        if in_holdout and (
            self.action != "NO_TRADE"
            or "SEALED_HOLDOUT_WINDOW_VIOLATION" not in ar
            or self.promotion_status != "PAPER_SHADOW_ONLY"
        ):
            raise ValueError(
                "Sealed holdout decision must abstain with SEALED_HOLDOUT_WINDOW_VIOLATION "
                "and PAPER_SHADOW_ONLY"
            )
        if trap and (self.action != "NO_TRADE" or "POST_INCENTIVE_CHASE_TRAP" not in ar):
            raise ValueError("trap_flag=True must abstain with POST_INCENTIVE_CHASE_TRAP")
        if cant and (self.action != "NO_TRADE" or "CANNOT_TELL_ABSTENTION" not in ar):
            raise ValueError("cannot_tell=True must abstain with CANNOT_TELL_ABSTENTION")
        gate = evaluate_paper_promotion_gate(self.promotion_evidence, expected_track_id=tid)
        expected_promo_status: PromotionStatus = (
            "PAPER_SHADOW_ONLY" if in_holdout else gate.promotion_status
        )
        expected_promo_reasons = (
            (*gate.blocking_reasons, "SEALED_HOLDOUT_WINDOW_VIOLATION")
            if in_holdout
            else gate.blocking_reasons
        )
        if self.promotion_status != expected_promo_status or pr != expected_promo_reasons:
            raise ValueError("Decision promotion fields disagree with StatisticalPromotionEvidence")
        object.__setattr__(self, "upstream_source", src)
        object.__setattr__(self, "signal_id", sid)
        object.__setattr__(self, "track_id", tid)
        object.__setattr__(self, "as_of_utc", a)
        object.__setattr__(self, "last_calibration_utc", c)
        object.__setattr__(self, "raw_prob", raw_p)
        object.__setattr__(self, "calibrated_prob", cal_p)
        object.__setattr__(self, "entropy_bits", ent_b)
        object.__setattr__(self, "abstention_reasons", ar)
        object.__setattr__(self, "promotion_blocking_reasons", pr)
        expected = compute_receipt_sha256(self._receipt_body())
        if not self.receipt_sha256:
            object.__setattr__(self, "receipt_sha256", expected)
        elif not _SHA_RE.fullmatch(self.receipt_sha256) or self.receipt_sha256 != expected:
            raise ValueError("receipt_sha256 integrity mismatch")


class PaperJevShadowAdvisor:
    """Designated paper-lane JEV shadow calibration, abstention, and promotion-lock advisor."""

    def __init__(
        self,
        *,
        track_id: TrackId,
        calibrator: JevCalibratorProtocol,
        last_calibration_utc: datetime,
        promotion_evidence: StatisticalPromotionEvidence | None = None,
        min_confidence: NumericInput = DEFAULT_MIN_CONFIDENCE,
        max_entropy_bits: NumericInput = DEFAULT_MAX_ENTROPY_BITS,
        lane_id: Literal["paper_jev_shadow_v1"] = DESIGNATED_PAPER_LANE_ID,
        paper_only: Literal[True] = True,
        order_eligible: Literal[False] = False,
        live_execution_enabled: Literal[False] = False,
        semi_auto_confirmed: Literal[False] = False,
        upstream_source: str = OFFICIAL_JEV_UPSTREAM_ORG,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.upstream_source = verify_paper_lane_safety(
            lane_id=lane_id,
            paper_only=paper_only,
            order_eligible=order_eligible,
            live_execution_enabled=live_execution_enabled,
            semi_auto_confirmed=semi_auto_confirmed,
            upstream_source=upstream_source,
            env=env,
        )
        if not isinstance(calibrator, JevCalibratorProtocol):
            raise ValueError("calibrator must satisfy JevCalibratorProtocol")
        self.track_id: TrackId = validate_track_id(track_id)
        self._calibrator = calibrator
        self.last_calibration_utc = enforce_calibration_pit_wall(
            last_calibration_utc, field_name="last_calibration_utc"
        )
        self.min_confidence = _prob(min_confidence, "min_confidence")
        self.max_entropy_bits = _prob(max_entropy_bits, "max_entropy_bits")
        ev = (
            StatisticalPromotionEvidence(self.track_id, None, None, 0)
            if promotion_evidence is None
            else promotion_evidence
        )
        self.promotion_gate = evaluate_paper_promotion_gate(ev, expected_track_id=self.track_id)

    def evaluate_calibration_window(
        self, observations: Sequence[CalibrationObservation], *, num_bins: int = 10
    ) -> CalibrationMetricsReport:
        return compute_calibration_metrics(
            observations,
            num_bins=num_bins,
            expected_track_id=self.track_id,
            calibration_cutoff_utc=self.last_calibration_utc,
        )

    def evaluate_signal(
        self,
        signal: PaperJevSignalInput,
        *,
        strict_causal_raise: bool = False,
        env: Mapping[str, str] | None = None,
    ) -> PaperJevShadowDecision:
        verify_paper_lane_safety(upstream_source=self.upstream_source, env=env)
        strict_raise = _bool(strict_causal_raise, "strict_causal_raise")
        if not isinstance(signal, PaperJevSignalInput) or signal.track_id != self.track_id:
            raise ValueError(
                f"Cross-track or invalid signal: {getattr(signal, 'track_id', None)!r}"
            )
        in_holdout = is_sealed_holdout_timestamp(signal.as_of_utc)
        causal_ok = (signal.as_of_utc > self.last_calibration_utc) and not in_holdout
        reasons: list[str] = []
        cal_p: Decimal | None = None
        ent: Decimal | None = None
        if in_holdout:
            if strict_raise:
                enforce_causal_clock(signal.as_of_utc, self.last_calibration_utc)
            reasons.append("SEALED_HOLDOUT_WINDOW_VIOLATION")
        elif not causal_ok:
            if strict_raise:
                enforce_causal_clock(signal.as_of_utc, self.last_calibration_utc)
            reasons.append("CAUSAL_LOOKAHEAD_CLOCK_VIOLATION")
        else:
            cal_p = invoke_jev_calibrator(
                self._calibrator, signal.raw_prob, as_of_utc=signal.as_of_utc
            )
            ent = compute_binary_entropy(cal_p)
        for cond, tag in (
            (signal.trap_flag, "POST_INCENTIVE_CHASE_TRAP"),
            (signal.cannot_tell, "CANNOT_TELL_ABSTENTION"),
            (cal_p is not None and cal_p < self.min_confidence, "BELOW_MIN_CONFIDENCE"),
            (ent is not None and ent > self.max_entropy_bits, "ABOVE_MAX_ENTROPY"),
        ):
            if cond:
                reasons.append(tag)
        abstained = bool(reasons)
        promo_status: PromotionStatus = (
            "PAPER_SHADOW_ONLY" if in_holdout else self.promotion_gate.promotion_status
        )
        promo_reasons = (
            (*self.promotion_gate.blocking_reasons, "SEALED_HOLDOUT_WINDOW_VIOLATION")
            if in_holdout
            else self.promotion_gate.blocking_reasons
        )
        return PaperJevShadowDecision(
            signal_id=signal.signal_id,
            symbol=signal.symbol,
            track_id=signal.track_id,
            as_of_utc=signal.as_of_utc,
            last_calibration_utc=self.last_calibration_utc,
            causal_pit_valid=causal_ok,
            raw_prob=signal.raw_prob,
            calibrated_prob=cal_p,
            entropy_bits=ent,
            trap_flag=signal.trap_flag,
            cannot_tell=signal.cannot_tell,
            action="NO_TRADE" if abstained else "PAPER_SHADOW_SIGNAL",
            abstained=abstained,
            abstention_reasons=tuple(reasons),
            promotion_evidence=self.promotion_gate.evidence,
            promotion_status=promo_status,
            promotion_blocking_reasons=promo_reasons,
            upstream_source=self.upstream_source,
        )


def assert_no_secrets_in_receipt(payload: Mapping[str, Any], serialized_line: str) -> None:
    """Fail closed if any secret key or credential pattern appears in a shadow receipt."""
    hits: list[str] = ["line:secret"] if _SEC_VAL_RE.search(serialized_line) else []
    stack: list[tuple[str, Any]] = [("$", payload)]
    while stack:
        p, obj = stack.pop()
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if _SEC_KEY_RE.search(str(k).strip()):
                    hits.append(f"key:{p}.{k}")
                stack.append((f"{p}.{k}", v))
        elif isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
            stack.extend((f"{p}[{i}]", x) for i, x in enumerate(obj))
        elif isinstance(obj, str) and _SEC_VAL_RE.search(obj):
            hits.append(f"val@{p}")
    if hits:
        raise ValueError("Secret-scrubbing verification failed: " + ", ".join(sorted(set(hits))))


def _open_pinned_dir_fd(parent: Path) -> int:
    """Traverse ``parent`` component-by-component with ``O_NOFOLLOW | O_DIRECTORY``."""
    parts = parent.parts
    if ".." in parts:
        raise ValueError(f"Parent traversal '..' forbidden: {parent}")
    if parent.is_absolute():
        cur_fd = os.open("/", os.O_RDONLY | _O_DIRECTORY)
        rel_parts = parts[1:]
    else:
        cur_fd = os.open(".", os.O_RDONLY | _O_DIRECTORY)
        rel_parts = parts
    try:
        for part in rel_parts:
            if part in ("", "."):
                continue
            try:
                nxt = os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=cur_fd)
            except FileNotFoundError:
                with contextlib.suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=cur_fd)
                try:
                    nxt = os.open(part, os.O_RDONLY | _O_DIRECTORY | _NOFOLLOW, dir_fd=cur_fd)
                except OSError as exc:
                    raise ValueError(
                        f"Refusing symlink or invalid ancestor directory {part!r}"
                    ) from exc
            except OSError as exc:
                raise ValueError(
                    f"Refusing symlink or invalid ancestor directory {part!r}"
                ) from exc
            os.close(cur_fd)
            cur_fd = nxt
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _open_pinned_lock_fd(lock_name: str, dir_fd: int) -> int:
    """Open or atomically create a descriptor-relative sibling lock file with ``O_NOFOLLOW``."""
    for _ in range(8):
        try:
            return os.open(lock_name, os.O_RDWR | _NOFOLLOW, dir_fd=dir_fd)
        except FileNotFoundError:
            try:
                return os.open(
                    lock_name, os.O_CREAT | os.O_EXCL | os.O_RDWR | _NOFOLLOW, 0o600, dir_fd=dir_fd
                )
            except FileExistsError:
                continue
    return os.open(lock_name, os.O_RDWR | _NOFOLLOW, dir_fd=dir_fd)


def write_shadow_decision_receipt(
    decision: PaperJevShadowDecision, output_path: Path | str
) -> Path:
    """Atomically append one verified, secret-free canonical JSONL receipt via pinned ``dir_fd``.

    Rejects ancestor symlinks, leaf symlinks, and non-regular files via ``O_NOFOLLOW`` traversal,
    serializes concurrent appends with ``flock`` on a descriptor-relative sibling lock file, and
    atomically commits with ``fsync`` + ``os.replace(..., src_dir_fd, dst_dir_fd)`` + dir ``fsync``.
    """
    verify_paper_lane_safety()
    if not isinstance(decision, PaperJevShadowDecision):
        raise ValueError("decision must be PaperJevShadowDecision")
    payload = decision.to_receipt_dict()
    if payload["receipt_sha256"] != compute_receipt_sha256(decision._receipt_body()):
        raise ValueError("receipt_sha256 verification failed before write")
    line = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )
    assert_no_secrets_in_receipt(payload, line)
    if not isinstance(output_path, (Path, str)) or not str(output_path).strip():
        raise ValueError("output_path must be non-empty Path or str")
    if any(c in str(output_path) for c in "\n\r\x00"):
        raise ValueError("output_path contains control characters")
    raw = Path(output_path)
    name = raw.name
    if raw.parts[-2:] != ("receipts", "shadow.jsonl") or ".." in raw.parts:
        raise ValueError("Shadow receipt must be written to receipts/shadow.jsonl")
    dir_fd = _open_pinned_dir_fd(raw.parent)
    lock_fd = -1
    try:
        lock_name = f".{name}.lock"
        try:
            lock_fd = _open_pinned_lock_fd(lock_name, dir_fd)
        except OSError as exc:
            raise ValueError(f"Refusing symlink or invalid lock path: {lock_name}") from exc
        if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
            raise ValueError(f"Lock path is not a regular file: {lock_name}")
        if fcntl is not None:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing = b""
        try:
            rfd = os.open(name, os.O_RDONLY | _NOFOLLOW, dir_fd=dir_fd)
        except FileNotFoundError:
            rfd = -1
        except OSError as exc:
            raise ValueError(f"Refusing symlink or invalid receipt path: {raw}") from exc
        if rfd >= 0:
            with os.fdopen(rfd, "rb") as fh:
                info = os.fstat(fh.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError(f"Receipt path is not a regular file: {raw}")
                existing = fh.read()
        if existing and not existing.endswith(b"\n"):
            existing += b"\n"
        tmp_name = f".{name}.{secrets.token_hex(8)}.tmp"
        tmp_created = False
        try:
            tfd = os.open(
                tmp_name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600, dir_fd=dir_fd
            )
            tmp_created = True
            with os.fdopen(tfd, "wb") as tfh:
                tfh.write(existing + line.encode("utf-8") + b"\n")
                tfh.flush()
                os.fsync(tfh.fileno())
                os.fchmod(tfh.fileno(), 0o600)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            tmp_created = False
        finally:
            if tmp_created:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=dir_fd)
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        if lock_fd >= 0:
            if fcntl is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)
        os.close(dir_fd)
    return raw.resolve()
