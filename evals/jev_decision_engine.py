"""Wave 36 ADR-0048 System-One / JEV Decision-Model Calibration, Blind Label-Audit
& Strict-PIT Trading Decision-Card Engine.

Strictly off the synchronous execution hot path (``paper_only=True``,
``LIVE_EXECUTION_ENABLED=false``, ``order_eligible=False``,
``semi_auto_confirmed=False``, ``MAC_BROKER_PORTS=0``) with zero new runtime
dependencies and zero ``assert`` statements (identical runtime behavior under
``python -O``).

Implements all five ADR-0048 System-One Golden Law pillars
(*"System-One/Jev judges, deterministic code computes and executes,
System-2 LLMs synthesize"*):

1. **Historical Base-Rate Prior Shift Calibrator** (``arXiv:2611.26716v1``):
   Bayes odds / log-odds prior shift in a fully self-contained 50-digit
   ``Decimal`` context with strict ``(0, 1)`` open-interval guards, PIT-sealed
   ``HistoricalBaseRateEvidence`` (with mandatory ``label_horizon_seconds``
   embargo bound to ``calibration_horizon_seconds``) & ``ModelBaseRateEvidence``
   (cross-bound to the firewall ``org/repo`` or ``weight_integrity_receipt.model_id``)
   embedded directly in ``CalibratedProbability``, ECE / Brier reporting, and a
   fail-closed EV & bounded risk/notional fractional-Kelly guard requiring BOTH
   attested evidence records on every EV computation (identity or non-identity)
   unless ``allow_unattested_shift=True`` is explicitly opted in for offline study.
   *Modeling assumption:* EV treats the prior-shifted ignition-class
   probability as the trade-win probability over the symmetric payoff horizon.
2. **Explicit Key-Value Tabular Serialization & Bidirectional Option-Order
   Averaging** (``OpenReview:H4YwGrbqLN``, ``arXiv:2611.01015v1``,
   ``OpenReview:cqPqHklE8k``):
   Serializes every cell explicitly as ``row_label | column_header: value``
   with Unicode-safe delimiter guards, mandatory ``cannot_tell`` abstention,
   timestamp-driven FIT-window salted anonymization (``<= FIT_END_CUTOFF_NY``),
   question-fingerprint binding, and symmetric bidirectional option-order
   averaging with standalone verification failing closed on flip delta, argmax
   flip, sum tolerance, or abstention threshold.
3. **Blind Label-Audit Wrapper** (``arXiv:2612.04322v1`` — Vanguard
   FinQA/TAT-QA, ``arXiv:2610.08675``):
   Enforces a mandatory flat scalar/enum feature allowlist with per-key closed
   enum vocabularies (``DEFAULT_CONTEXT_METADATA_ENUMS``) on the decision bridge,
   value-level label/outcome/date/ticker leakage screening in strict mode, plus
   a layered NFKC + strict-ASCII + camelCase/digit/stem/pair/string denylist,
   emits strictly zero-leak ``BlindAuditPayload`` records (storing zero stripped
   key names, values, OR cardinality counts — eliminating asymmetric drop-count
   side channels), and deterministically recomputes ``net_bps``, ``spread_bps``
   (NBBO midpoint basis matching ``tier0_sota.live.execution``),
   ``risk_reward_r``, and ``pct_change`` in ``Decimal``.
4. **Official-Org & Weight-Integrity Firewall** (``arXiv:2610.04985`` +
   ``ADR-0048``):
   Enforces strict HTTPS ``github.com/typesafe-ai`` for Jev sources,
   hard-blocks unofficial ``github.com/jev-ai`` / ``thejevai.com`` and all
   ADR-0048 blocklisted repos, and requires an explicit caller/verifier-supplied
   trusted ``pinned_digest_registry`` with ``O_NOFOLLOW`` artifact verification
   bound directly to the firewall receipt and ``ModelBaseRateEvidence.model_id``
   for any ``local_calibrated_runtime`` (``ollaya`` / ``batch_invariant_kernel``).
5. **Strict-PIT Early-Ignition Meta-Trend Decision-Card Bridge**:
   Ingests Track 1 (Tech/Mid-Large) and Track 2 (Small-Cap Early Extreme)
   microstructure signals under ``evals.pit_seal`` holdout/causality locks,
   strict non-loosening policy/gate bounds, mandatory signal-staleness &
   horizon embargoes, sealed predictor-bound ``CalibrationTradeRow`` cohorts
   evaluated through the exact same prior-shift EV predictor, a finite-sample
   joint one-sided Azuma-Hoeffding ``MeanEdgeConfidenceBound`` gating
   ``DECIDE_EARLY_IGNITION`` (*statistical assumption:* strict-PIT sequential
   non-overlapping horizon outcomes with exchangeable calibration bias), plus
   payoff-aligned finite-sample ``(1 - alpha)`` ``SplitConformalInterval``
   single-trade uncertainty reporting with sealed sorted residuals and lazy
   upstream ``mapie`` cross-check (*statistical assumption:* exchangeability of
   embargoed payoff-normalized residuals), on-disk ``tier0_sota.risk`` SHA-256
   verification, and canonical SHA-256 + fail-closed HMAC-SHA256 sealed
   ``JevDecisionReceipt``.
   Per ADR-0041 / Wave 35, ``mtf_agreement`` is strictly optional corroborating
   metadata and never delays early ignition or overrides ``REJECT_CHASE_TRAP``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import stat
import sys
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import (
    ROUND_CEILING,
    ROUND_HALF_EVEN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final, Literal, Self, cast
from urllib.parse import unquote, urlsplit

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evals.pit_seal import (
    FIT_END_CUTOFF_NY,
    POSTWALL_START_NY,
    SealedHoldoutViolationError,
    assert_no_sealed_holdout_evidence,
    assert_pit_holdout_seal,
)

# ---------------------------------------------------------------------------
# Immutable Safety Locks & ADR-0048 Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Final[str] = "tier0.jev-decision-engine.v1"
PAPER_ONLY: Final[Literal[True]] = True
LIVE_EXECUTION_ENABLED: Final[Literal[False]] = False
ORDER_ELIGIBLE: Final[Literal[False]] = False
SEMI_AUTO_CONFIRMED: Final[Literal[False]] = False
MAC_BROKER_PORTS: Final[Literal[0]] = 0
IMMUTABLE_RISK_PY_SHA256: Final[str] = (
    "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
)

ABSTAIN_OPTION: Final[Literal["cannot_tell"]] = "cannot_tell"
EARLY_IGNITION_OPTIONS: Final[tuple[str, str, str]] = (
    "DECIDE_EARLY_IGNITION",
    "REJECT_CHASE_TRAP",
    ABSTAIN_OPTION,
)

OFFICIAL_JEV_ORG: Final[str] = "github.com/typesafe-ai"
BLOCKLISTED_PROXY_ORG: Final[str] = "github.com/jev-ai"
BLOCKLISTED_PROXY_DOMAIN: Final[str] = "thejevai.com"

ALLOWED_CALIBRATED_LOCAL_RUNTIME_REPOS: Final[frozenset[str]] = frozenset(
    {
        "ollaya-dev/ollaya",
        "nexus-syntegra/nexus-smalldecision-26b-a4b-v2.0-systemone-jev",
    }
)

# ADR-0048 lines 762-764 explicit rejections & blocklisted raw-candle/lagging-RSS bots
BANNED_TDM_REPOS: Final[frozenset[str]] = frozenset(
    {
        "openbyteinc/quantdinger",
        "tauricresearch/tradingagents",
        "virattt/ai-hedge-fund",
        "fw-ai-external/cookbook",
        "ruyianry/jevgym",
        "jarrodwatts/jev-trader",
        "aowang-ai/jev-trade",
        "imikerussell/beebots",
        "0xnairb/research_desk",
        "tradermonty/claude-trading-skills",
        "langfuse/langfuse",
        "arize-ai/phoenix",
        "confident-ai/deepeval",
        "langwatch/langwatch",
        "openlit/openlit",
        "patchy631/jev-as-judge",
        "openlayer-ai/jevals",
        "openclaw/openclaw",
        "coldteadotai/abide",
        "devmortimer/pi-warden",
        "thruwire/foreman",
        "agentgateway/agentgateway",
        "uestc1010/secjev",
    }
)

# Strict per-key closed enum vocabularies for the default context-metadata allowlist (P1-B)
DEFAULT_CONTEXT_METADATA_ENUMS: Final[Mapping[str, frozenset[str]]] = MappingProxyType(
    {
        "sector": frozenset(
            {
                "TECHNOLOGY",
                "TECH",
                "XLK",
                "COMMUNICATION_SERVICES",
                "XLC",
                "CONSUMER_DISCRETIONARY",
                "XLY",
                "CONSUMER_STAPLES",
                "XLP",
                "ENERGY",
                "XLE",
                "FINANCIALS",
                "XLF",
                "HEALTH_CARE",
                "HEALTHCARE",
                "XLV",
                "INDUSTRIALS",
                "XLI",
                "MATERIALS",
                "XLB",
                "REAL_ESTATE",
                "XLRE",
                "UTILITIES",
                "XLU",
                "BROAD_MARKET",
                "OTHER",
                "UNKNOWN",
            }
        ),
        "industry": frozenset(
            {
                "SEMICONDUCTORS",
                "SOFTWARE",
                "HARDWARE",
                "CLOUD",
                "BIOTECH",
                "PHARMA",
                "MEDTECH",
                "BANKS",
                "INSURANCE",
                "ASSET_MGMT",
                "OIL_GAS",
                "RENEWABLES",
                "AEROSPACE",
                "DEFENSE",
                "RETAIL",
                "AUTOS",
                "MEDIA",
                "TELECOM",
                "MINING",
                "CHEMICALS",
                "REIT",
                "UTILITY",
                "TRANSPORT",
                "OTHER",
                "UNKNOWN",
            }
        ),
        "venue": frozenset(
            {
                "NASDAQ",
                "NYSE",
                "NYSE_ARCA",
                "ARCA",
                "BATS",
                "CBOE",
                "IEX",
                "EDGX",
                "EDGA",
                "MEMX",
                "MIAX",
                "OTC",
                "DARK",
                "CONSOLIDATED",
                "UNKNOWN",
            }
        ),
        "session": frozenset(
            {
                "PREMARKET",
                "RTH",
                "REGULAR",
                "OPEN_DRIVE",
                "MIDDAY",
                "POWER_HOUR",
                "CLOSE",
                "AFTERHOURS",
                "OVERNIGHT",
                "EXTENDED",
                "UNKNOWN",
            }
        ),
        "liquidity_tier": frozenset(
            {
                "TIER_1",
                "TIER_2",
                "TIER_3",
                "TIER_4",
                "ULTRA_HIGH",
                "HIGH",
                "MEDIUM",
                "LOW",
                "THIN",
                "UNKNOWN",
            }
        ),
        "catalyst_kind": frozenset(
            {
                "EARNINGS",
                "GUIDANCE",
                "FDA",
                "CLINICAL",
                "M_AND_A",
                "UPGRADE",
                "DOWNGRADE",
                "MACRO",
                "PRODUCT",
                "CONTRACT",
                "SEC_FILING",
                "TECHNICAL",
                "FLOW",
                "NONE",
                "OTHER",
                "UNKNOWN",
            }
        ),
        "universe_bucket": frozenset(
            {
                "TRACK_1",
                "TRACK_2",
                "TRACK_1_TECH_MID_LARGE",
                "TRACK_2_SMALL_CAP_EARLY_EXTREME",
                "SP500",
                "NASDAQ100",
                "RUSSELL_2K",
                "TECH_LEADERS",
                "SMALL_CAP_MOVERS",
                "BROAD_EQUITIES",
                "OTHER",
                "UNKNOWN",
            }
        ),
        "market_cap_bucket": frozenset(
            {
                "MEGA_CAP",
                "LARGE_CAP",
                "MID_CAP",
                "SMALL_CAP",
                "MICRO_CAP",
                "NANO_CAP",
                "UNKNOWN",
            }
        ),
        "regime_tag": frozenset(
            {
                "TRENDING_UP",
                "TRENDING_DOWN",
                "MEAN_REVERTING",
                "RANGE_BOUND",
                "HIGH_VOL",
                "LOW_VOL",
                "NORMAL_VOL",
                "RISK_ON",
                "RISK_OFF",
                "NEUTRAL",
                "EXPANSION",
                "CONTRACTION",
                "UNKNOWN",
            }
        ),
        "desk_tag": frozenset(
            {
                "SYSTEM_ONE",
                "DESK_TRACK_1",
                "DESK_TRACK_2",
                "META_TREND",
                "MOMENTUM",
                "EVENT_DRIVEN",
                "STAT_ARB",
                "RESEARCH",
                "PAPER_SHADOW",
                "GENERAL",
                "UNKNOWN",
            }
        ),
    }
)

# Strict default context-metadata allowlist for the decision-card bridge (flat scalars/enums only)
DEFAULT_CONTEXT_METADATA_ALLOWLIST: Final[frozenset[str]] = frozenset(
    DEFAULT_CONTEXT_METADATA_ENUMS.keys()
)

# Fully self-contained 50-digit Decimal context (independent of mutable DefaultContext)
_DEC_CTX: Final[Context] = Context(
    prec=50,
    rounding=ROUND_HALF_EVEN,
    Emin=-999999,
    Emax=999999,
    capitals=1,
    clamp=0,
    flags=[],
    traps=[InvalidOperation, DivisionByZero, Overflow],
)
_ZERO: Final[Decimal] = Decimal("0")
_ONE: Final[Decimal] = Decimal("1")
_TWO: Final[Decimal] = Decimal("2")
_HUNDRED: Final[Decimal] = Decimal("100")
_BPS_SCALE: Final[Decimal] = Decimal("10000")
_MAX_DECIMAL_EXPONENT: Final[int] = 1000
_MAX_DECIMAL_SIGNIFICANT_DIGITS: Final[int] = 40

# Hard gate ceilings/floors (callers may tighten but NEVER loosen past these ADR-0048 bounds)
DEFAULT_MAX_FLIP_DELTA: Final[Decimal] = Decimal("0.15")
DEFAULT_ABSTENTION_THRESHOLD: Final[Decimal] = Decimal("0.30")
DEFAULT_PROB_SUM_TOLERANCE: Final[Decimal] = Decimal("1e-6")
DEFAULT_FRACTIONAL_KELLY_SCALE: Final[Decimal] = Decimal("0.25")
MAX_FRACTIONAL_KELLY_CAP: Final[Decimal] = Decimal("0.50")
DEFAULT_MAX_RISK_FRACTION: Final[Decimal] = Decimal("0.01")
MAX_ALLOWED_RISK_FRACTION: Final[Decimal] = Decimal("0.02")
DEFAULT_MAX_NOTIONAL_FRACTION: Final[Decimal] = Decimal("0.25")
MAX_ALLOWED_NOTIONAL_FRACTION: Final[Decimal] = Decimal("0.25")
MAX_CONFORMAL_ALPHA: Final[Decimal] = Decimal("0.20")
MIN_CALIBRATION_HORIZON_SECONDS: Final[int] = 60
DEFAULT_CALIBRATION_HORIZON_SECONDS: Final[int] = 300
MIN_BASE_RATE_OBSERVATIONS: Final[int] = 20
MAX_PAYOFF_BPS: Final[Decimal] = Decimal("10000")

MAX_CARD_MATH_TOLERANCE_BPS: Final[Decimal] = Decimal("10.0")
MAX_CARD_MATH_TOLERANCE_R: Final[Decimal] = Decimal("0.1")
MAX_CARD_MATH_TOLERANCE_PCT: Final[Decimal] = Decimal("1.0")

_DEFAULT_FIT_ANONYMIZATION_SALT: Final[str] = "tier0-adr0048-fit-anon-salt-v1"

_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_SYMBOL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Z][A-Z0-9.-]{0,11}$")
_SCALAR_ENUM_STR_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._/-]{1,64}$")
_GITHUB_ORG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,37}[a-z0-9])?$")
_GITHUB_REPO_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9._-]{1,100}$")
_CAMEL_OR_DIGIT_BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(
    r"([a-z])([A-Z])|([A-Z]+)([A-Z][a-z])|([A-Za-z])([0-9])|([0-9])([A-Za-z])"
)
_KEY_SEP_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_EMBEDDED_KV_LINE_RE: Final[re.Pattern[str]] = re.compile(r"[^|\n]+\|\s*([^:\n]+):")
_EMBEDDED_COLON_OR_EQ_RE: Final[re.Pattern[str]] = re.compile(
    r'["\']?([A-Za-z_][A-Za-z0-9_.-]{0,40})["\']?\s*[:=]'
)

_FORBIDDEN_AUDIT_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "answer",
        "label",
        "expected",
        "groundtruth",
        "verdict",
        "pnl",
        "pl",
        "outcome",
        "target",
        "oracle",
        "gold",
        "solution",
        "ytrue",
        "correct",
        "resolution",
        "result",
        "realized",
        "future",
        "postevent",
        "y",
        "win",
        "loss",
        "mfe",
        "mae",
        "fwd",
        "exit",
    }
)
_FORBIDDEN_AUDIT_EXACT: Final[frozenset[str]] = frozenset(
    {
        "gt",
        "p_and_l",
        "ground_truth",
        "true_value",
        "y_true",
        "is_correct",
        "profit_loss",
        "forward_return",
        "fwd_return",
        "fwd_ret",
        "future_return",
        "future_bps",
        "realized_return",
        "realized_bps",
        "post_event_return",
        "post_event_bps",
        "next_day_return",
        "exit_price",
        "mfe_bps",
        "mae_bps",
    }
)
_FORBIDDEN_AUDIT_BIGRAMS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("ground", "truth"),
        ("true", "value"),
        ("true", "label"),
        ("y", "true"),
        ("is", "correct"),
        ("correct", "option"),
        ("correct", "choice"),
        ("p", "l"),
        ("profit", "loss"),
        ("forward", "return"),
        ("forward", "ret"),
        ("fwd", "return"),
        ("fwd", "ret"),
        ("ret", "fwd"),
        ("return", "fwd"),
        ("next", "day"),
        ("future", "return"),
        ("future", "ret"),
        ("realized", "return"),
        ("realized", "ret"),
        ("realized", "bps"),
        ("post", "event"),
        ("exit", "price"),
        ("mfe", "bps"),
        ("mae", "bps"),
    }
)
_FORBIDDEN_COMPACT_STEMS: Final[tuple[str, ...]] = (
    "answer",
    "label",
    "groundtruth",
    "verdict",
    "outcome",
    "pnl",
    "profitloss",
    "ytrue",
    "iscorrect",
    "forwardreturn",
    "fwdreturn",
    "fwdret",
    "retfwd",
    "futurereturn",
    "futurebps",
    "realizedreturn",
    "realizedbps",
    "posteventreturn",
    "nextdayreturn",
    "exitprice",
    "mfebps",
    "maebps",
    "oracle",
    "solution",
    "resolution",
)
# Value-level outcome/verdict/label tokens blocked in strict_scalar_allowlist mode (P1-B)
_FORBIDDEN_VALUE_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "win",
        "winner",
        "won",
        "loss",
        "loser",
        "lost",
        "profit",
        "profitable",
        "unprofitable",
        "decide",
        "decided",
        "reject",
        "rejected",
        "abstain",
        "abstained",
        "cannot_tell",
        "cannottell",
        "pass",
        "passed",
        "fail",
        "failed",
        "hit",
        "miss",
        "missed",
        "tp",
        "sl",
        "stopout",
        "stopped",
        "takeprofit",
        "stoploss",
        "true",
        "false",
        "yes",
        "no",
        "correct",
        "incorrect",
        "exited",
        "filled",
        "payoff",
        "realized",
        "drawdown",
    }
)
_FORBIDDEN_ALLOWLIST_METADATA_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "symbol",
        "ticker",
        "cusip",
        "isin",
        "figi",
        "sedol",
        "cik",
        "date",
        "day",
        "time",
        "ts",
        "dt",
        "epoch",
        "year",
        "month",
        "asof",
        "timestamp",
        "datetime",
    }
)
_DATE_OR_YEAR_LEAK_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-/_](?:0?[1-9]|1[0-2])[-/_](?:0?[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(
        r"(?<!\d)(?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])[-/.](?:(?:19|20)?\d{2})(?!\d)"
    ),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-/_](?:0[1-9]|1[0-2])(?!\d)"),
    re.compile(r"(?:^|[^A-Za-z0-9])(?:19|20)\d{2}(?:$|[^A-Za-z0-9])"),
    re.compile(r"(?i)(?:^|[^A-Za-z0-9])(?:FY|Q[1-4])[._/-]?(?:19|20)\d{2}(?:$|[^A-Za-z0-9])"),
    re.compile(r"(?i)(?:^|[^A-Za-z0-9])(?:19|20)\d{2}[._/-]?Q[1-4](?:$|[^A-Za-z0-9])"),
    re.compile(
        r"(?i)(?:^|[^A-Za-z])(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)"
        r"[._/-]?\d{1,4}(?:$|[^A-Za-z0-9])"
    ),
    re.compile(
        r"(?i)(?:^|[^A-Za-z0-9])\d{1,2}[._/-]?"
        r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)(?:$|[^A-Za-z])"
    ),
    # Unix epoch timestamps in seconds (10d), ms (13d), us (16d), or ns (19d)
    re.compile(r"(?<!\d)(?:1[5-9]\d{8}|20\d{8})(?:\d{3}){0,3}(?!\d)"),
)

_MAX_RECURSION_DEPTH: Final[int] = 64

NumericInput = Decimal | int | str | float
TrackName = Literal["TRACK_1_TECH_MID_LARGE", "TRACK_2_SMALL_CAP_EARLY_EXTREME"]
TradeDirection = Literal["LONG", "SHORT"]
MtfAgreementTag = Literal["ALIGNED", "NEUTRAL", "OPPOSED", "UNAVAILABLE"]
OrderAggregationStatus = Literal["DECIDED", "ABSTAIN_ORDER_UNSTABLE", "ABSTAIN_CANNOT_TELL"]
DecisionVerdict = Literal["DECIDE_EARLY_IGNITION", "REJECT_CHASE_TRAP", "ABSTAIN_UNCERTAIN"]
CalibratedRuntimeProfile = Literal["ollaya", "batch_invariant_kernel"]
FirewallSourceKind = Literal["jev_official", "local_calibrated_runtime"]
ConformalBackend = Literal["mapie_split_conformal", "stdlib_exact_split_conformal"]
WeightEvidenceMode = Literal["artifact_path", "artifact_bytes", "claimed_digest"]


# ---------------------------------------------------------------------------
# Fail-Closed Exception Hierarchy
# ---------------------------------------------------------------------------


class JevDecisionEngineError(ValueError):
    """Base fail-closed error for the ADR-0048 JEV decision engine."""


class PriorShiftCalibrationError(JevDecisionEngineError):
    """Raised on invalid prior-shift calibration inputs or numerical underflow."""


class UnshiftedProbabilityError(PriorShiftCalibrationError):
    """Raised when EV/Kelly sizing receives a raw, unattested, or forged probability."""


class TabularSerializationError(JevDecisionEngineError):
    """Raised on invalid tabular structure or delimiter injection in KV serialization."""


class OrderAggregationError(JevDecisionEngineError):
    """Raised on invalid bidirectional option-order probability distributions."""


class BlindAuditError(JevDecisionEngineError):
    """Raised on malformed blind-audit inputs or residual leakage violations."""


class DeterministicMathMismatchError(BlindAuditError):
    """Raised when deterministic Decimal card math disagrees with claimed values."""


class FirewallViolationError(JevDecisionEngineError):
    """Raised when an unofficial proxy, banned repo, or invalid source URL is supplied."""


class WeightIntegrityError(FirewallViolationError):
    """Raised when weight/runtime SHA-256 verification or runtime profile fails."""


class PitIntegrityError(JevDecisionEngineError):
    """Raised on strict-PIT causality, staleness, embargo, or naive-timestamp violations."""


class ReceiptVerificationError(JevDecisionEngineError):
    """Raised when a sealed JevDecisionReceipt fails integrity or invariant checks."""


# ---------------------------------------------------------------------------
# Shared Numeric, Canonical Serialization, & Safety Utilities
# ---------------------------------------------------------------------------


def _safe_compare_digest(observed: Any, expected: str) -> bool:
    """Constant-time ASCII digest comparison that returns False instead of raising TypeError."""
    if not isinstance(observed, str) or not isinstance(expected, str):
        return False
    if not observed.isascii() or not expected.isascii():
        return False
    return hmac.compare_digest(observed, expected)


def _extract_model_fields(
    model: BaseModel,
    model_cls: type[BaseModel],
    *,
    exc_cls: type[JevDecisionEngineError],
) -> dict[str, Any]:
    """Safely extract declared fields from a model (defeats partial model_construct)."""
    out: dict[str, Any] = {}
    for field_name in model_cls.model_fields:
        if not hasattr(model, field_name):
            raise exc_cls(f"{model_cls.__name__} missing required field {field_name!r}")
        out[field_name] = getattr(model, field_name)
    return out


def _has_prohibited_unicode(text: str) -> bool:
    """Return True if any character is a Unicode control/format/bidi/line/paragraph separator."""
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("C") or cat in {"Zl", "Zp"}:
            return True
    return False


def _to_finite_decimal(
    value: Any,
    *,
    field_name: str,
    exc_cls: type[JevDecisionEngineError] = JevDecisionEngineError,
    max_sig_digits: int = _MAX_DECIMAL_SIGNIFICANT_DIGITS,
) -> Decimal:
    """Strictly parse a finite Decimal, rejecting bools, NaNs, infinities, and excess precision."""
    if isinstance(value, bool) or value is None:
        raise exc_cls(f"{field_name} must be a finite number, got {value!r}")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise exc_cls(f"{field_name} must be finite, got {value!r}")
        dec = Decimal(str(value))
    elif isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise exc_cls(f"{field_name} must be a non-empty numeric string")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as err:
            raise exc_cls(f"{field_name} is not a valid decimal: {value!r}") from err
    else:
        raise exc_cls(f"{field_name} must be Decimal/int/float/str, got {type(value).__name__}")

    if not dec.is_finite():
        raise exc_cls(f"{field_name} must be finite, got {value!r}")
    if dec == _ZERO:
        return _ZERO
    if abs(dec.adjusted()) > _MAX_DECIMAL_EXPONENT:
        raise exc_cls(f"{field_name} exponent out of safe bounds (|exp| > {_MAX_DECIMAL_EXPONENT})")
    sig_digits = len(dec.as_tuple().digits)
    if sig_digits > max_sig_digits:
        raise exc_cls(
            f"{field_name} exceeds maximum input precision ({sig_digits} > {max_sig_digits} digits)"
        )
    return dec


def _format_decimal_canonical(value: Decimal) -> str:
    """Format a finite Decimal deterministically without scientific notation or -0."""
    if not value.is_finite():
        raise JevDecisionEngineError(f"Cannot serialize non-finite Decimal: {value!r}")
    if value == _ZERO:
        return "0"
    if abs(value.adjusted()) > _MAX_DECIMAL_EXPONENT:
        raise JevDecisionEngineError(
            f"Decimal exponent out of safe bounds for canonical serialization: {value!r}"
        )
    if len(value.as_tuple().digits) > 50:
        raise JevDecisionEngineError("Decimal exceeds 50-digit canonical serialization bound")
    with localcontext(_DEC_CTX):
        normalized = value.normalize()
        rendered = format(normalized, "f")
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    return "0" if rendered in {"", "-0"} else rendered


def _format_utc_datetime(dt: datetime) -> str:
    """Require timezone-aware datetime and render canonical UTC ISO-8601 Z string."""
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise PitIntegrityError("Timezone-aware datetime required (naive datetime forbidden)")
    return dt.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _is_fit_window(decision_ts_utc: datetime) -> bool:
    """Determine FIT anonymization strictly from timestamp vs FIT_END_CUTOFF_NY."""
    _format_utc_datetime(decision_ts_utc)
    return decision_ts_utc.astimezone(UTC) <= FIT_END_CUTOFF_NY.astimezone(UTC)


def _assert_window_excludes_sealed_holdout(
    start_utc: datetime, end_utc: datetime, *, allow_postwall_live: bool, label: str
) -> None:
    """Enforce endpoints pass PIT seal AND the [start, end] span never straddles the holdout."""
    assert_pit_holdout_seal(start_utc, allow_postwall_live=allow_postwall_live)
    assert_pit_holdout_seal(end_utc, allow_postwall_live=allow_postwall_live)
    start_u = start_utc.astimezone(UTC)
    end_u = end_utc.astimezone(UTC)
    if start_u > end_u:
        raise PitIntegrityError(f"{label} start > end")
    if start_u <= FIT_END_CUTOFF_NY.astimezone(UTC) and end_u >= POSTWALL_START_NY.astimezone(UTC):
        raise SealedHoldoutViolationError(
            f"{label} spans across the forbidden sealed holdout 2026-10-02..2026-10-15"
        )


def canonical_serialize(obj: Any) -> str:
    """Deterministic compact UTF-8-safe canonical JSON over fixed-schema engine records."""

    def _normalize(value: Any, depth: int) -> Any:
        if depth > _MAX_RECURSION_DEPTH:
            raise JevDecisionEngineError(
                f"Maximum canonicalization depth ({_MAX_RECURSION_DEPTH}) exceeded"
            )
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise JevDecisionEngineError(f"Non-finite float prohibited: {value!r}")
            return 0.0 if value == 0.0 else value
        if isinstance(value, Decimal):
            return _format_decimal_canonical(value)
        if isinstance(value, datetime):
            return _format_utc_datetime(value)
        if isinstance(value, BaseModel):
            return _normalize(value.model_dump(mode="python"), depth + 1)
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for k, v in value.items():
                if not isinstance(k, str):
                    raise JevDecisionEngineError(
                        f"Canonical mapping keys must be str, got {type(k).__name__}"
                    )
                out[k] = _normalize(v, depth + 1)
            return out
        if isinstance(value, (list, tuple)):
            return [_normalize(item, depth + 1) for item in value]
        raise TypeError(f"Unsupported type for canonical_serialize: {type(value).__name__}")

    normalized = _normalize(obj, 0)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_sha256(obj: Any) -> str:
    """Return 64-hex lowercase SHA-256 over deterministic canonical JSON."""
    return hashlib.sha256(canonical_serialize(obj).encode("utf-8")).hexdigest()


def assert_paper_only_environment() -> None:
    """Fail closed if LIVE_EXECUTION_ENABLED is truthy or MAC_BROKER_PORTS is non-zero."""
    raw_live = os.environ.get("LIVE_EXECUTION_ENABLED")
    if raw_live is not None:
        cleaned = raw_live.strip().lower()
        if cleaned not in {"", "0", "false", "no", "off"}:
            raise JevDecisionEngineError(
                "ADR-0048 paper-only safety violation: LIVE_EXECUTION_ENABLED must remain false"
            )
    raw_ports = os.environ.get("MAC_BROKER_PORTS")
    if raw_ports is not None and raw_ports.strip() not in {"", "0"}:
        raise JevDecisionEngineError(
            "ADR-0048 workstation safety violation: MAC_BROKER_PORTS must remain 0"
        )


def _hash_regular_file_nofollow(path: Path, *, label: str) -> str:
    """Stream-hash a non-empty regular file with O_NOFOLLOW + O_NONBLOCK + fstat(S_ISREG)."""
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    if o_nofollow is None:
        raise WeightIntegrityError(
            f"{label}: platform lacks O_NOFOLLOW; refusing symlink-vulnerable file open"
        )
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(path), os.O_RDONLY | o_nofollow | o_nonblock)
    except OSError as err:
        raise WeightIntegrityError(f"{label} missing, symlink, or unreadable: {path}") from err
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise WeightIntegrityError(f"{label} is not a regular file: {path}")
        if st.st_size <= 0:
            raise WeightIntegrityError(f"{label} is empty (0 bytes): {path}")
        hasher = hashlib.sha256()
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            while chunk := fh.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()
    finally:
        if fd >= 0:
            os.close(fd)


def verify_risk_py_integrity(risk_path: Path | str | None = None) -> str:
    """Verify immutable on-disk src/tier0_sota/risk.py SHA-256 (and imported __file__ if loaded).

    Uses ``O_NOFOLLOW | O_NONBLOCK`` on the target leaf path. Note: on-disk file hashing detects
    file tampering or alternate module paths, not in-memory Python attribute monkeypatching.
    """
    if risk_path is None:
        repo_root = Path(__file__).resolve().parent.parent
        target = repo_root / "src" / "tier0_sota" / "risk.py"
        loaded_mod = sys.modules.get("tier0_sota.risk")
        if loaded_mod is not None:
            mod_file = getattr(loaded_mod, "__file__", None)
            if not isinstance(mod_file, str) or not mod_file:
                raise WeightIntegrityError("Loaded tier0_sota.risk module lacks __file__")
            loaded_digest = _hash_regular_file_nofollow(
                Path(mod_file), label="Loaded tier0_sota.risk"
            )
            if not _safe_compare_digest(loaded_digest, IMMUTABLE_RISK_PY_SHA256):
                raise WeightIntegrityError(
                    f"Loaded tier0_sota.risk SHA-256 mismatch: {loaded_digest}"
                )
    else:
        target = Path(risk_path)
    digest = _hash_regular_file_nofollow(target, label="Immutable risk.py")
    if not _safe_compare_digest(digest, IMMUTABLE_RISK_PY_SHA256):
        raise WeightIntegrityError(
            f"Immutable risk.py SHA-256 mismatch: expected {IMMUTABLE_RISK_PY_SHA256}, got {digest}"
        )
    return digest


# ---------------------------------------------------------------------------
# Pillar 1: Historical Base-Rate Prior Shift Calibrator (arXiv:2611.26716v1)
# ---------------------------------------------------------------------------


def _require_open_unit_interval(
    value: Any,
    *,
    field_name: str,
    exc_cls: type[JevDecisionEngineError] = PriorShiftCalibrationError,
    max_sig_digits: int = _MAX_DECIMAL_SIGNIFICANT_DIGITS,
) -> Decimal:
    dec = _to_finite_decimal(
        value, field_name=field_name, exc_cls=exc_cls, max_sig_digits=max_sig_digits
    )
    if not (_ZERO < dec < _ONE):
        raise exc_cls(f"{field_name} must lie strictly inside open interval (0, 1), got {dec}")
    return dec


def _require_canonical_sha256(
    value: Any,
    *,
    field_name: str,
    exc_cls: type[JevDecisionEngineError] = WeightIntegrityError,
) -> str:
    if not isinstance(value, str) or not _SHA256_HEX_RE.fullmatch(value):
        raise exc_cls(
            f"{field_name} must be a 64-character lowercase hex SHA-256 digest, got {value!r}"
        )
    return value


class HistoricalBaseRateEvidence(BaseModel):
    """PIT-sealed empirical provenance record with mandatory label-horizon embargo."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.historical-base-rate-evidence.v1"] = (
        "tier0.historical-base-rate-evidence.v1"
    )
    track: TrackName
    window_start_utc: datetime
    window_end_utc: datetime
    label_horizon_seconds: int = Field(ge=MIN_CALIBRATION_HORIZON_SECONDS)
    allow_postwall_live: bool = False
    n_observations: int = Field(ge=MIN_BASE_RATE_OBSERVATIONS)
    n_positives: int = Field(ge=1)
    empirical_base_rate: Decimal
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_evidence(self) -> Self:
        verify_historical_base_rate_evidence(self)
        return self


def _base_rate_evidence_payload(
    *,
    schema_version: str,
    track: str,
    window_start_utc: datetime,
    window_end_utc: datetime,
    label_horizon_seconds: int,
    allow_postwall_live: bool,
    n_observations: int,
    n_positives: int,
    empirical_base_rate: Decimal,
    dataset_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "track": track,
        "window_start_utc": window_start_utc,
        "window_end_utc": window_end_utc,
        "label_horizon_seconds": label_horizon_seconds,
        "allow_postwall_live": allow_postwall_live,
        "n_observations": n_observations,
        "n_positives": n_positives,
        "empirical_base_rate": empirical_base_rate,
        "dataset_sha256": dataset_sha256,
    }


def verify_historical_base_rate_evidence(
    evidence: HistoricalBaseRateEvidence,
    *,
    decision_ts_utc: datetime | None = None,
    expected_track: TrackName | None = None,
) -> bool:
    """Re-verify PIT window, label-horizon embargo, holdout seal, ratio exactness, & digest."""
    if not isinstance(evidence, HistoricalBaseRateEvidence):
        raise PriorShiftCalibrationError("Expected HistoricalBaseRateEvidence")
    if evidence.schema_version != "tier0.historical-base-rate-evidence.v1":
        raise PriorShiftCalibrationError("Invalid HistoricalBaseRateEvidence.schema_version")
    if evidence.track not in {"TRACK_1_TECH_MID_LARGE", "TRACK_2_SMALL_CAP_EARLY_EXTREME"}:
        raise PriorShiftCalibrationError(f"Unsupported track: {evidence.track!r}")
    if expected_track is not None and evidence.track != expected_track:
        raise PriorShiftCalibrationError(
            f"Base-rate evidence track {evidence.track!r} != expected {expected_track!r}"
        )
    if type(evidence.allow_postwall_live) is not bool:
        raise PitIntegrityError("allow_postwall_live must be a strict bool")
    if (
        type(evidence.label_horizon_seconds) is not int
        or evidence.label_horizon_seconds < MIN_CALIBRATION_HORIZON_SECONDS
    ):
        raise PitIntegrityError(
            f"label_horizon_seconds must be an int >= {MIN_CALIBRATION_HORIZON_SECONDS}"
        )
    if type(evidence.n_observations) is not int or type(evidence.n_positives) is not int:
        raise PriorShiftCalibrationError("n_observations and n_positives must be strict ints")
    if evidence.n_observations < MIN_BASE_RATE_OBSERVATIONS or not (
        0 < evidence.n_positives < evidence.n_observations
    ):
        raise PriorShiftCalibrationError(
            f"Require 0 < n_positives ({evidence.n_positives}) < "
            f"n_observations ({evidence.n_observations}) >= {MIN_BASE_RATE_OBSERVATIONS}"
        )

    _format_utc_datetime(evidence.window_start_utc)
    _format_utc_datetime(evidence.window_end_utc)
    realized_end_utc = evidence.window_end_utc.astimezone(UTC) + timedelta(
        seconds=evidence.label_horizon_seconds
    )
    _assert_window_excludes_sealed_holdout(
        evidence.window_start_utc,
        evidence.window_end_utc,
        allow_postwall_live=evidence.allow_postwall_live,
        label="Base-rate evidence window",
    )
    # P0-3: Realized label horizon end MUST also clear & never straddle the sealed holdout!
    _assert_window_excludes_sealed_holdout(
        evidence.window_start_utc,
        realized_end_utc,
        allow_postwall_live=evidence.allow_postwall_live,
        label="Base-rate evidence realized horizon window",
    )
    if decision_ts_utc is not None:
        _format_utc_datetime(decision_ts_utc)
        if realized_end_utc >= decision_ts_utc.astimezone(UTC):
            raise PitIntegrityError(
                f"Base-rate label-horizon embargo violated: window_end + horizon "
                f"({_format_utc_datetime(realized_end_utc)}) >= "
                f"decision_ts ({_format_utc_datetime(decision_ts_utc)})"
            )

    _require_canonical_sha256(
        evidence.dataset_sha256,
        field_name="dataset_sha256",
        exc_cls=PriorShiftCalibrationError,
    )
    stored_rate = _require_open_unit_interval(
        evidence.empirical_base_rate,
        field_name="empirical_base_rate",
        max_sig_digits=50,
    )
    with localcontext(_DEC_CTX):
        expected_rate = Decimal(evidence.n_positives) / Decimal(evidence.n_observations)
        if abs(stored_rate - expected_rate) > Decimal("1e-30"):
            raise PriorShiftCalibrationError(
                f"empirical_base_rate mismatch: expected {expected_rate}, got {stored_rate}"
            )
    expected_sha = canonical_sha256(
        _base_rate_evidence_payload(
            schema_version=evidence.schema_version,
            track=evidence.track,
            window_start_utc=evidence.window_start_utc,
            window_end_utc=evidence.window_end_utc,
            label_horizon_seconds=evidence.label_horizon_seconds,
            allow_postwall_live=evidence.allow_postwall_live,
            n_observations=evidence.n_observations,
            n_positives=evidence.n_positives,
            empirical_base_rate=stored_rate,
            dataset_sha256=evidence.dataset_sha256,
        )
    )
    if not _safe_compare_digest(evidence.evidence_sha256, expected_sha):
        raise PriorShiftCalibrationError("HistoricalBaseRateEvidence SHA-256 mismatch")
    return True


def build_historical_base_rate_evidence(
    *,
    track: TrackName,
    window_start_utc: datetime,
    window_end_utc: datetime,
    n_observations: int,
    n_positives: int,
    dataset_sha256: str,
    label_horizon_seconds: int = DEFAULT_CALIBRATION_HORIZON_SECONDS,
    allow_postwall_live: bool = False,
) -> HistoricalBaseRateEvidence:
    """Construct a PIT-sealed HistoricalBaseRateEvidence record with label-horizon embargo."""
    if type(allow_postwall_live) is not bool:
        raise PitIntegrityError("allow_postwall_live must be a strict bool")
    if (
        type(label_horizon_seconds) is not int
        or label_horizon_seconds < MIN_CALIBRATION_HORIZON_SECONDS
    ):
        raise PitIntegrityError(
            f"label_horizon_seconds must be an int >= {MIN_CALIBRATION_HORIZON_SECONDS}"
        )
    if type(n_observations) is not int or type(n_positives) is not int:
        raise PriorShiftCalibrationError("n_observations and n_positives must be strict ints")
    if n_observations < MIN_BASE_RATE_OBSERVATIONS or not (0 < n_positives < n_observations):
        raise PriorShiftCalibrationError(
            f"Require 0 < n_positives ({n_positives}) < n_observations ({n_observations}) "
            f">= {MIN_BASE_RATE_OBSERVATIONS}"
        )
    _format_utc_datetime(window_start_utc)
    _format_utc_datetime(window_end_utc)
    realized_end_utc = window_end_utc.astimezone(UTC) + timedelta(seconds=label_horizon_seconds)
    _assert_window_excludes_sealed_holdout(
        window_start_utc,
        window_end_utc,
        allow_postwall_live=allow_postwall_live,
        label="Base-rate window",
    )
    _assert_window_excludes_sealed_holdout(
        window_start_utc,
        realized_end_utc,
        allow_postwall_live=allow_postwall_live,
        label="Base-rate realized horizon window",
    )
    ds_sha = _require_canonical_sha256(
        dataset_sha256, field_name="dataset_sha256", exc_cls=PriorShiftCalibrationError
    )
    with localcontext(_DEC_CTX):
        empirical_rate = Decimal(n_positives) / Decimal(n_observations)
    ev_sha = canonical_sha256(
        _base_rate_evidence_payload(
            schema_version="tier0.historical-base-rate-evidence.v1",
            track=track,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            label_horizon_seconds=label_horizon_seconds,
            allow_postwall_live=allow_postwall_live,
            n_observations=n_observations,
            n_positives=n_positives,
            empirical_base_rate=empirical_rate,
            dataset_sha256=ds_sha,
        )
    )
    return HistoricalBaseRateEvidence(
        track=track,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
        label_horizon_seconds=label_horizon_seconds,
        allow_postwall_live=allow_postwall_live,
        n_observations=n_observations,
        n_positives=n_positives,
        empirical_base_rate=empirical_rate,
        dataset_sha256=ds_sha,
        evidence_sha256=ev_sha,
    )


class ModelBaseRateEvidence(BaseModel):
    """PIT-sealed provenance record backing the model's implicit base rate pi_model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.model-base-rate-evidence.v1"] = (
        "tier0.model-base-rate-evidence.v1"
    )
    track: TrackName
    model_id: str = Field(min_length=1)
    window_start_utc: datetime
    window_end_utc: datetime
    allow_postwall_live: bool = False
    n_predictions: int = Field(ge=MIN_BASE_RATE_OBSERVATIONS)
    empirical_model_base_rate: Decimal
    predictions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_model_evidence(self) -> Self:
        verify_model_base_rate_evidence(self)
        return self


def _model_base_rate_evidence_payload(
    *,
    schema_version: str,
    track: str,
    model_id: str,
    window_start_utc: datetime,
    window_end_utc: datetime,
    allow_postwall_live: bool,
    n_predictions: int,
    empirical_model_base_rate: Decimal,
    predictions_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "track": track,
        "model_id": model_id,
        "window_start_utc": window_start_utc,
        "window_end_utc": window_end_utc,
        "allow_postwall_live": allow_postwall_live,
        "n_predictions": n_predictions,
        "empirical_model_base_rate": empirical_model_base_rate,
        "predictions_sha256": predictions_sha256,
    }


def verify_model_base_rate_evidence(
    evidence: ModelBaseRateEvidence,
    *,
    decision_ts_utc: datetime | None = None,
    expected_track: TrackName | None = None,
    expected_model_id: str | None = None,
) -> bool:
    """Re-verify PIT window, track, model_id binding, sample floor, rate, and SHA-256 digest."""
    if not isinstance(evidence, ModelBaseRateEvidence):
        raise PriorShiftCalibrationError("Expected ModelBaseRateEvidence")
    if evidence.schema_version != "tier0.model-base-rate-evidence.v1":
        raise PriorShiftCalibrationError("Invalid ModelBaseRateEvidence.schema_version")
    if evidence.track not in {"TRACK_1_TECH_MID_LARGE", "TRACK_2_SMALL_CAP_EARLY_EXTREME"}:
        raise PriorShiftCalibrationError(f"Unsupported track: {evidence.track!r}")
    if expected_track is not None and evidence.track != expected_track:
        raise PriorShiftCalibrationError(
            f"Model base-rate evidence track {evidence.track!r} != expected {expected_track!r}"
        )
    if not isinstance(evidence.model_id, str) or not evidence.model_id.strip():
        raise PriorShiftCalibrationError("model_id must be non-empty str")
    if expected_model_id is not None and evidence.model_id != expected_model_id:
        raise PriorShiftCalibrationError(
            f"ModelBaseRateEvidence.model_id {evidence.model_id!r} != expected "
            f"{expected_model_id!r}"
        )
    if type(evidence.allow_postwall_live) is not bool:
        raise PitIntegrityError("allow_postwall_live must be strict bool")
    if (
        type(evidence.n_predictions) is not int
        or evidence.n_predictions < MIN_BASE_RATE_OBSERVATIONS
    ):
        raise PriorShiftCalibrationError(
            f"n_predictions must be an int >= {MIN_BASE_RATE_OBSERVATIONS}"
        )
    _format_utc_datetime(evidence.window_start_utc)
    _format_utc_datetime(evidence.window_end_utc)
    _assert_window_excludes_sealed_holdout(
        evidence.window_start_utc,
        evidence.window_end_utc,
        allow_postwall_live=evidence.allow_postwall_live,
        label="Model base-rate evidence window",
    )
    if decision_ts_utc is not None:
        _format_utc_datetime(decision_ts_utc)
        if evidence.window_end_utc.astimezone(UTC) >= decision_ts_utc.astimezone(UTC):
            raise PitIntegrityError(
                "Model base-rate window_end_utc must strictly precede decision_ts_utc"
            )
    _require_canonical_sha256(
        evidence.predictions_sha256,
        field_name="predictions_sha256",
        exc_cls=PriorShiftCalibrationError,
    )
    rate = _require_open_unit_interval(
        evidence.empirical_model_base_rate,
        field_name="empirical_model_base_rate",
        max_sig_digits=50,
    )
    expected_sha = canonical_sha256(
        _model_base_rate_evidence_payload(
            schema_version=evidence.schema_version,
            track=evidence.track,
            model_id=evidence.model_id,
            window_start_utc=evidence.window_start_utc,
            window_end_utc=evidence.window_end_utc,
            allow_postwall_live=evidence.allow_postwall_live,
            n_predictions=evidence.n_predictions,
            empirical_model_base_rate=rate,
            predictions_sha256=evidence.predictions_sha256,
        )
    )
    if not _safe_compare_digest(evidence.evidence_sha256, expected_sha):
        raise PriorShiftCalibrationError("ModelBaseRateEvidence SHA-256 mismatch")
    return True


def build_model_base_rate_evidence(
    *,
    track: TrackName,
    model_id: str,
    window_start_utc: datetime,
    window_end_utc: datetime,
    unlabelled_raw_predictions: Sequence[NumericInput],
    allow_postwall_live: bool = False,
) -> ModelBaseRateEvidence:
    """Build a PIT-sealed ModelBaseRateEvidence from unlabelled raw TDM predictions."""
    if not isinstance(model_id, str) or not model_id.strip():
        raise PriorShiftCalibrationError("model_id must be a non-empty string")
    if type(allow_postwall_live) is not bool:
        raise PitIntegrityError("allow_postwall_live must be strict bool")
    if len(unlabelled_raw_predictions) < MIN_BASE_RATE_OBSERVATIONS:
        raise PriorShiftCalibrationError(
            f"unlabelled_raw_predictions requires >= {MIN_BASE_RATE_OBSERVATIONS} samples"
        )
    _format_utc_datetime(window_start_utc)
    _format_utc_datetime(window_end_utc)
    _assert_window_excludes_sealed_holdout(
        window_start_utc,
        window_end_utc,
        allow_postwall_live=allow_postwall_live,
        label="Model base-rate window",
    )

    parsed = [
        _require_open_unit_interval(v, field_name=f"unlabelled_raw_predictions[{i}]")
        for i, v in enumerate(unlabelled_raw_predictions)
    ]
    with localcontext(_DEC_CTX):
        mean_p = sum(parsed, _ZERO) / Decimal(len(parsed))
    _require_open_unit_interval(mean_p, field_name="empirical_model_base_rate", max_sig_digits=50)
    preds_sha = canonical_sha256(parsed)
    cleaned_model = model_id.strip()
    ev_sha = canonical_sha256(
        _model_base_rate_evidence_payload(
            schema_version="tier0.model-base-rate-evidence.v1",
            track=track,
            model_id=cleaned_model,
            window_start_utc=window_start_utc,
            window_end_utc=window_end_utc,
            allow_postwall_live=allow_postwall_live,
            n_predictions=len(parsed),
            empirical_model_base_rate=mean_p,
            predictions_sha256=preds_sha,
        )
    )
    return ModelBaseRateEvidence(
        track=track,
        model_id=cleaned_model,
        window_start_utc=window_start_utc,
        window_end_utc=window_end_utc,
        allow_postwall_live=allow_postwall_live,
        n_predictions=len(parsed),
        empirical_model_base_rate=mean_p,
        predictions_sha256=preds_sha,
        evidence_sha256=ev_sha,
    )


def _compute_prior_shift_50d(
    raw_p: Decimal,
    model_base_rate: Decimal,
    historical_base_rate: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute (calibrated_p, log_odds_shift) in isolated 50-digit Decimal arithmetic."""
    with localcontext(_DEC_CTX):
        num = raw_p * historical_base_rate * (_ONE - model_base_rate)
        den_other = (_ONE - raw_p) * (_ONE - historical_base_rate) * model_base_rate
        denom = num + den_other
        if denom <= _ZERO:
            raise PriorShiftCalibrationError(
                "Prior shift denominator collapsed to zero under extreme probabilities"
            )
        calibrated_p = num / denom
        if not (_ZERO < calibrated_p < _ONE):
            raise PriorShiftCalibrationError(
                f"Calibrated probability collapsed outside (0, 1): {calibrated_p}"
            )
        hist_odds = historical_base_rate / (_ONE - historical_base_rate)
        model_odds = model_base_rate / (_ONE - model_base_rate)
        log_odds_shift = hist_odds.ln() - model_odds.ln()
        if not log_odds_shift.is_finite():
            raise PriorShiftCalibrationError("Non-finite log_odds_shift computed")
        return calibrated_p, log_odds_shift


def _calibrated_prob_digest_payload(
    *,
    schema_version: str,
    prior_shifted: bool,
    identity_shift: bool,
    raw_p: Decimal,
    model_base_rate: Decimal,
    historical_base_rate: Decimal,
    calibrated_p: Decimal,
    log_odds_shift: Decimal,
    source_id: str,
    calibration_regime: str,
    base_rate_evidence_sha256: str | None,
    model_base_rate_evidence_sha256: str | None,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "prior_shifted": prior_shifted,
        "identity_shift": identity_shift,
        "raw_p": raw_p,
        "model_base_rate": model_base_rate,
        "historical_base_rate": historical_base_rate,
        "calibrated_p": calibrated_p,
        "log_odds_shift": log_odds_shift,
        "source_id": source_id,
        "calibration_regime": calibration_regime,
        "base_rate_evidence_sha256": base_rate_evidence_sha256,
        "model_base_rate_evidence_sha256": model_base_rate_evidence_sha256,
    }


class CalibratedProbability(BaseModel):
    """Tamper-evident prior-shifted probability receipt embedding PIT base-rate evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.calibrated-probability.v1"] = "tier0.calibrated-probability.v1"
    prior_shifted: Literal[True] = True
    identity_shift: bool = False
    raw_p: Decimal
    model_base_rate: Decimal
    historical_base_rate: Decimal
    calibrated_p: Decimal
    log_odds_shift: Decimal
    source_id: str = Field(min_length=1)
    calibration_regime: str = Field(min_length=1)
    base_rate_evidence: HistoricalBaseRateEvidence | None = None
    model_base_rate_evidence: ModelBaseRateEvidence | None = None
    base_rate_evidence_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    model_base_rate_evidence_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    calibration_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_exact_prior_shift(self) -> Self:
        verify_calibrated_probability(self)
        return self


def verify_calibrated_probability(receipt: CalibratedProbability) -> bool:
    """Recompute 50-digit Bayes prior shift, embedded evidence bindings, & SHA-256."""
    if not isinstance(receipt, CalibratedProbability):
        raise UnshiftedProbabilityError(
            "Expected CalibratedProbability receipt; raw/unshifted probabilities are forbidden"
        )
    if receipt.schema_version != "tier0.calibrated-probability.v1":
        raise UnshiftedProbabilityError("Invalid CalibratedProbability.schema_version")
    if receipt.prior_shifted is not True:
        raise UnshiftedProbabilityError("CalibratedProbability.prior_shifted must be True")
    if type(receipt.identity_shift) is not bool:
        raise UnshiftedProbabilityError("CalibratedProbability.identity_shift must be strict bool")
    if not isinstance(receipt.source_id, str) or not receipt.source_id.strip():
        raise PriorShiftCalibrationError("source_id must be a non-empty string")
    if not isinstance(receipt.calibration_regime, str) or not receipt.calibration_regime.strip():
        raise PriorShiftCalibrationError("calibration_regime must be a non-empty string")

    raw_p = _require_open_unit_interval(receipt.raw_p, field_name="raw_p", max_sig_digits=50)
    pi_model = _require_open_unit_interval(
        receipt.model_base_rate, field_name="model_base_rate", max_sig_digits=50
    )
    pi_hist = _require_open_unit_interval(
        receipt.historical_base_rate, field_name="historical_base_rate", max_sig_digits=50
    )
    cal_p = _require_open_unit_interval(
        receipt.calibrated_p, field_name="calibrated_p", max_sig_digits=50
    )
    log_shift = _to_finite_decimal(
        receipt.log_odds_shift,
        field_name="log_odds_shift",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )

    # P0-4: Enforce direct equality between pi_hist/pi_model and embedded evidence records!
    if receipt.base_rate_evidence is not None:
        verify_historical_base_rate_evidence(receipt.base_rate_evidence)
        if not _safe_compare_digest(
            receipt.base_rate_evidence_sha256, receipt.base_rate_evidence.evidence_sha256
        ):
            raise UnshiftedProbabilityError(
                "base_rate_evidence_sha256 disagrees with embedded base_rate_evidence"
            )
        with localcontext(_DEC_CTX):
            if abs(pi_hist - receipt.base_rate_evidence.empirical_base_rate) > Decimal("1e-24"):
                raise UnshiftedProbabilityError(
                    "historical_base_rate disagrees with embedded base_rate_evidence"
                )
    elif receipt.base_rate_evidence_sha256 is not None:
        raise UnshiftedProbabilityError(
            "base_rate_evidence_sha256 present without embedded base_rate_evidence"
        )

    if receipt.model_base_rate_evidence is not None:
        verify_model_base_rate_evidence(receipt.model_base_rate_evidence)
        if not _safe_compare_digest(
            receipt.model_base_rate_evidence_sha256,
            receipt.model_base_rate_evidence.evidence_sha256,
        ):
            raise UnshiftedProbabilityError(
                "model_base_rate_evidence_sha256 disagrees with embedded model_base_rate_evidence"
            )
        with localcontext(_DEC_CTX):
            if abs(pi_model - receipt.model_base_rate_evidence.empirical_model_base_rate) > Decimal(
                "1e-24"
            ):
                raise UnshiftedProbabilityError(
                    "model_base_rate disagrees with embedded model_base_rate_evidence"
                )
    elif receipt.model_base_rate_evidence_sha256 is not None:
        raise UnshiftedProbabilityError(
            "model_base_rate_evidence_sha256 present without embedded model_base_rate_evidence"
        )

    expected_identity = pi_model == pi_hist
    if receipt.identity_shift is not expected_identity:
        raise UnshiftedProbabilityError(
            f"identity_shift mismatch: expected {expected_identity}, got {receipt.identity_shift}"
        )

    expected_cal_p, expected_log_shift = _compute_prior_shift_50d(raw_p, pi_model, pi_hist)
    tol = Decimal("1e-24")
    with localcontext(_DEC_CTX):
        if abs(cal_p - expected_cal_p) > tol:
            raise UnshiftedProbabilityError(
                f"calibrated_p mismatch: expected {expected_cal_p}, got {cal_p}"
            )
        if abs(log_shift - expected_log_shift) > tol:
            raise UnshiftedProbabilityError(
                f"log_odds_shift mismatch: expected {expected_log_shift}, got {log_shift}"
            )

    expected_sha = canonical_sha256(
        _calibrated_prob_digest_payload(
            schema_version=receipt.schema_version,
            prior_shifted=receipt.prior_shifted,
            identity_shift=receipt.identity_shift,
            raw_p=raw_p,
            model_base_rate=pi_model,
            historical_base_rate=pi_hist,
            calibrated_p=cal_p,
            log_odds_shift=log_shift,
            source_id=receipt.source_id,
            calibration_regime=receipt.calibration_regime,
            base_rate_evidence_sha256=receipt.base_rate_evidence_sha256,
            model_base_rate_evidence_sha256=receipt.model_base_rate_evidence_sha256,
        )
    )
    if not _safe_compare_digest(receipt.calibration_receipt_sha256, expected_sha):
        raise UnshiftedProbabilityError(
            "CalibratedProbability SHA-256 receipt mismatch (possible tampering)"
        )
    return True


def prior_shift_probability(
    p_raw: NumericInput,
    *,
    pi_model: NumericInput | None = None,
    pi_hist: NumericInput | None = None,
    base_rate_evidence: HistoricalBaseRateEvidence | None = None,
    model_base_rate_evidence: ModelBaseRateEvidence | None = None,
    source_id: str = "jev-system-one",
    calibration_regime: str = "historical_base_rate",
) -> CalibratedProbability:
    """Apply 1-parameter Bayes odds/log-odds prior shift in 50-digit Decimal (arXiv:2611.26716)."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise PriorShiftCalibrationError("source_id must be a non-empty string")
    if not isinstance(calibration_regime, str) or not calibration_regime.strip():
        raise PriorShiftCalibrationError("calibration_regime must be a non-empty string")

    raw_dec = _require_open_unit_interval(p_raw, field_name="p_raw", max_sig_digits=50)

    model_ev_sha: str | None = None
    if model_base_rate_evidence is not None:
        verify_model_base_rate_evidence(model_base_rate_evidence)
        model_ev_sha = model_base_rate_evidence.evidence_sha256
        if pi_model is None:
            model_dec = model_base_rate_evidence.empirical_model_base_rate
        else:
            model_dec = _require_open_unit_interval(
                pi_model, field_name="pi_model", max_sig_digits=50
            )
            with localcontext(_DEC_CTX):
                if abs(model_dec - model_base_rate_evidence.empirical_model_base_rate) > Decimal(
                    "1e-24"
                ):
                    raise PriorShiftCalibrationError(
                        "pi_model disagrees with model_base_rate_evidence"
                    )
    else:
        if pi_model is None:
            raise PriorShiftCalibrationError("Provide pi_model or model_base_rate_evidence")
        model_dec = _require_open_unit_interval(pi_model, field_name="pi_model", max_sig_digits=50)

    hist_ev_sha: str | None = None
    if base_rate_evidence is not None:
        verify_historical_base_rate_evidence(base_rate_evidence)
        hist_ev_sha = base_rate_evidence.evidence_sha256
        if pi_hist is None:
            hist_dec = base_rate_evidence.empirical_base_rate
        else:
            hist_dec = _require_open_unit_interval(pi_hist, field_name="pi_hist", max_sig_digits=50)
            with localcontext(_DEC_CTX):
                if abs(hist_dec - base_rate_evidence.empirical_base_rate) > Decimal("1e-24"):
                    raise PriorShiftCalibrationError(
                        "pi_hist disagrees with base_rate_evidence.empirical_base_rate"
                    )
    else:
        if pi_hist is None:
            raise PriorShiftCalibrationError("Provide pi_hist or base_rate_evidence")
        hist_dec = _require_open_unit_interval(pi_hist, field_name="pi_hist", max_sig_digits=50)

    if (
        base_rate_evidence is not None
        and model_base_rate_evidence is not None
        and base_rate_evidence.track != model_base_rate_evidence.track
    ):
        raise PriorShiftCalibrationError(
            f"base_rate_evidence.track ({base_rate_evidence.track!r}) != "
            f"model_base_rate_evidence.track ({model_base_rate_evidence.track!r})"
        )

    calibrated_p, log_odds_shift = _compute_prior_shift_50d(raw_dec, model_dec, hist_dec)
    identity_shift = model_dec == hist_dec
    cleaned_source = source_id.strip()
    cleaned_regime = calibration_regime.strip()
    digest = canonical_sha256(
        _calibrated_prob_digest_payload(
            schema_version="tier0.calibrated-probability.v1",
            prior_shifted=True,
            identity_shift=identity_shift,
            raw_p=raw_dec,
            model_base_rate=model_dec,
            historical_base_rate=hist_dec,
            calibrated_p=calibrated_p,
            log_odds_shift=log_odds_shift,
            source_id=cleaned_source,
            calibration_regime=cleaned_regime,
            base_rate_evidence_sha256=hist_ev_sha,
            model_base_rate_evidence_sha256=model_ev_sha,
        )
    )
    return CalibratedProbability(
        prior_shifted=True,
        identity_shift=identity_shift,
        raw_p=raw_dec,
        model_base_rate=model_dec,
        historical_base_rate=hist_dec,
        calibrated_p=calibrated_p,
        log_odds_shift=log_odds_shift,
        source_id=cleaned_source,
        calibration_regime=cleaned_regime,
        base_rate_evidence=base_rate_evidence,
        model_base_rate_evidence=model_base_rate_evidence,
        base_rate_evidence_sha256=hist_ev_sha,
        model_base_rate_evidence_sha256=model_ev_sha,
        calibration_receipt_sha256=digest,
    )


class CalibrationBin(BaseModel):
    """Single equal-width calibration bin summary for ECE diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bin_index: int = Field(ge=0)
    lower_bound: Decimal
    upper_bound: Decimal
    count: int = Field(ge=0)
    mean_confidence: Decimal | None
    empirical_accuracy: Decimal | None
    abs_gap: Decimal


class EceReport(BaseModel):
    """50-digit Decimal Expected Calibration Error (ECE) & Brier Score report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_samples: int = Field(ge=1)
    n_bins: int = Field(ge=1)
    ece: Decimal = Field(ge=_ZERO, le=_ONE)
    brier_score: Decimal = Field(ge=_ZERO, le=_ONE)
    mean_predicted_prob: Decimal = Field(ge=_ZERO, le=_ONE)
    empirical_base_rate: Decimal = Field(ge=_ZERO, le=_ONE)
    bins: tuple[CalibrationBin, ...]


def compute_ece(
    probabilities: Sequence[NumericInput],
    outcomes: Sequence[int | bool],
    *,
    n_bins: int = 10,
) -> EceReport:
    """Compute 50-digit Decimal Expected Calibration Error (ECE) and Brier score."""
    if type(n_bins) is not int or n_bins < 1 or n_bins > 1000:
        raise PriorShiftCalibrationError(f"n_bins must be an int in [1, 1000], got {n_bins!r}")
    if len(probabilities) == 0 or len(probabilities) != len(outcomes):
        raise PriorShiftCalibrationError(
            "probabilities and outcomes must be non-empty sequences of identical length"
        )

    parsed_probs: list[Decimal] = []
    parsed_outcomes: list[Decimal] = []
    for idx, (p_val, y_val) in enumerate(zip(probabilities, outcomes, strict=True)):
        p_dec = _to_finite_decimal(
            p_val,
            field_name=f"probabilities[{idx}]",
            exc_cls=PriorShiftCalibrationError,
            max_sig_digits=50,
        )
        if not (_ZERO <= p_dec <= _ONE):
            raise PriorShiftCalibrationError(
                f"probabilities[{idx}] must lie in [0, 1], got {p_dec}"
            )
        if isinstance(y_val, (bool, np.bool_)):
            y_dec = _ONE if bool(y_val) else _ZERO
        elif isinstance(y_val, (int, np.integer)) and int(y_val) in {0, 1}:
            y_dec = _ONE if int(y_val) == 1 else _ZERO
        else:
            raise PriorShiftCalibrationError(
                f"outcomes[{idx}] must be binary int (0/1) or bool, got {y_val!r}"
            )
        parsed_probs.append(p_dec)
        parsed_outcomes.append(y_dec)

    n = len(parsed_probs)
    n_dec = Decimal(n)
    n_bins_dec = Decimal(n_bins)
    bucket_probs: list[list[Decimal]] = [[] for _ in range(n_bins)]
    bucket_outcomes: list[list[Decimal]] = [[] for _ in range(n_bins)]

    with localcontext(_DEC_CTX):
        for p_dec, y_dec in zip(parsed_probs, parsed_outcomes, strict=True):
            b_idx = n_bins - 1 if p_dec == _ONE else min(int(p_dec * n_bins_dec), n_bins - 1)
            bucket_probs[b_idx].append(p_dec)
            bucket_outcomes[b_idx].append(y_dec)

        ece = _ZERO
        bins_out: list[CalibrationBin] = []
        for idx in range(n_bins):
            lower = Decimal(idx) / n_bins_dec
            upper = Decimal(idx + 1) / n_bins_dec
            cnt = len(bucket_probs[idx])
            if cnt == 0:
                bins_out.append(
                    CalibrationBin(
                        bin_index=idx,
                        lower_bound=lower,
                        upper_bound=upper,
                        count=0,
                        mean_confidence=None,
                        empirical_accuracy=None,
                        abs_gap=_ZERO,
                    )
                )
            else:
                cnt_dec = Decimal(cnt)
                conf = sum(bucket_probs[idx], _ZERO) / cnt_dec
                acc = sum(bucket_outcomes[idx], _ZERO) / cnt_dec
                gap = abs(acc - conf)
                ece += (cnt_dec / n_dec) * gap
                bins_out.append(
                    CalibrationBin(
                        bin_index=idx,
                        lower_bound=lower,
                        upper_bound=upper,
                        count=cnt,
                        mean_confidence=conf,
                        empirical_accuracy=acc,
                        abs_gap=gap,
                    )
                )

        brier = (
            sum(
                ((p - y) * (p - y) for p, y in zip(parsed_probs, parsed_outcomes, strict=True)),
                _ZERO,
            )
            / n_dec
        )
        mean_pred = sum(parsed_probs, _ZERO) / n_dec
        emp_rate = sum(parsed_outcomes, _ZERO) / n_dec

    return EceReport(
        n_samples=n,
        n_bins=n_bins,
        ece=ece,
        brier_score=brier,
        mean_predicted_prob=mean_pred,
        empirical_base_rate=emp_rate,
        bins=tuple(bins_out),
    )


class HistoricalPriorShiftCalibrator:
    """Zero-outcome historical base-rate prior shift calibrator (arXiv:2611.26716v1)."""

    def __init__(
        self,
        *,
        base_rate_evidence: HistoricalBaseRateEvidence,
        model_base_rate_evidence: ModelBaseRateEvidence,
        source_id: str = "jev-system-one",
        calibration_regime: str = "historical_base_rate",
        decision_ts_utc: datetime | None = None,
    ) -> None:
        verify_historical_base_rate_evidence(base_rate_evidence, decision_ts_utc=decision_ts_utc)
        verify_model_base_rate_evidence(
            model_base_rate_evidence,
            decision_ts_utc=decision_ts_utc,
            expected_track=base_rate_evidence.track,
        )
        if not isinstance(source_id, str) or not source_id.strip():
            raise PriorShiftCalibrationError("source_id must be a non-empty string")
        if not isinstance(calibration_regime, str) or not calibration_regime.strip():
            raise PriorShiftCalibrationError("calibration_regime must be a non-empty string")
        self._base_rate_evidence = base_rate_evidence
        self._model_base_rate_evidence = model_base_rate_evidence
        self._source_id = source_id.strip()
        self._calibration_regime = calibration_regime.strip()
        self._decision_ts_utc = decision_ts_utc

    @property
    def historical_base_rate(self) -> Decimal:
        return self._base_rate_evidence.empirical_base_rate

    @property
    def model_base_rate(self) -> Decimal:
        return self._model_base_rate_evidence.empirical_model_base_rate

    def calibrate(
        self, p_raw: NumericInput, *, decision_ts_utc: datetime | None = None
    ) -> CalibratedProbability:
        effective_ts = decision_ts_utc if decision_ts_utc is not None else self._decision_ts_utc
        if effective_ts is not None:
            verify_historical_base_rate_evidence(
                self._base_rate_evidence, decision_ts_utc=effective_ts
            )
            verify_model_base_rate_evidence(
                self._model_base_rate_evidence,
                decision_ts_utc=effective_ts,
                expected_track=self._base_rate_evidence.track,
            )
        return prior_shift_probability(
            p_raw,
            base_rate_evidence=self._base_rate_evidence,
            model_base_rate_evidence=self._model_base_rate_evidence,
            source_id=self._source_id,
            calibration_regime=self._calibration_regime,
        )

    def calibrate_batch(
        self,
        raw_probabilities: Sequence[NumericInput],
        *,
        decision_ts_utc: datetime | None = None,
    ) -> tuple[CalibratedProbability, ...]:
        if len(raw_probabilities) == 0:
            raise PriorShiftCalibrationError("raw_probabilities must be non-empty")
        return tuple(self.calibrate(p, decision_ts_utc=decision_ts_utc) for p in raw_probabilities)


class CalibratedDecisionEv(BaseModel):
    """Deterministic Python-computed EV & separate risk/notional fractional Kelly caps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.calibrated-decision-ev.v1"] = "tier0.calibrated-decision-ev.v1"
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    calibrated_probability: CalibratedProbability
    win_payoff_bps: Decimal
    loss_payoff_bps: Decimal
    roundtrip_cost_bps: Decimal
    net_win_bps: Decimal
    net_loss_bps: Decimal
    gross_ev_bps: Decimal
    net_ev_bps: Decimal
    net_payoff_ratio_b: Decimal
    full_kelly_risk_fraction: Decimal = Field(ge=_ZERO, lt=_ONE)
    kelly_fraction_scale: Decimal = Field(gt=_ZERO, le=MAX_FRACTIONAL_KELLY_CAP)
    max_risk_fraction: Decimal = Field(gt=_ZERO, le=MAX_ALLOWED_RISK_FRACTION)
    max_notional_fraction: Decimal = Field(gt=_ZERO, le=MAX_ALLOWED_NOTIONAL_FRACTION)
    bounded_risk_fraction: Decimal = Field(ge=_ZERO, le=MAX_ALLOWED_RISK_FRACTION)
    bounded_notional_fraction: Decimal = Field(ge=_ZERO, le=MAX_ALLOWED_NOTIONAL_FRACTION)
    allow_unattested_shift: bool = False
    edge_positive: bool
    ev_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _verify_ev_receipt(self) -> Self:
        verify_calibrated_decision_ev(self)
        return self


def _ev_digest_payload(ev_fields: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": ev_fields["schema_version"],
        "paper_only": ev_fields["paper_only"],
        "live_execution_enabled": ev_fields["live_execution_enabled"],
        "order_eligible": ev_fields["order_eligible"],
        "semi_auto_confirmed": ev_fields["semi_auto_confirmed"],
        "calibration_receipt_sha256": ev_fields["calibration_receipt_sha256"],
        "win_payoff_bps": ev_fields["win_payoff_bps"],
        "loss_payoff_bps": ev_fields["loss_payoff_bps"],
        "roundtrip_cost_bps": ev_fields["roundtrip_cost_bps"],
        "net_win_bps": ev_fields["net_win_bps"],
        "net_loss_bps": ev_fields["net_loss_bps"],
        "gross_ev_bps": ev_fields["gross_ev_bps"],
        "net_ev_bps": ev_fields["net_ev_bps"],
        "net_payoff_ratio_b": ev_fields["net_payoff_ratio_b"],
        "full_kelly_risk_fraction": ev_fields["full_kelly_risk_fraction"],
        "kelly_fraction_scale": ev_fields["kelly_fraction_scale"],
        "max_risk_fraction": ev_fields["max_risk_fraction"],
        "max_notional_fraction": ev_fields["max_notional_fraction"],
        "bounded_risk_fraction": ev_fields["bounded_risk_fraction"],
        "bounded_notional_fraction": ev_fields["bounded_notional_fraction"],
        "allow_unattested_shift": ev_fields["allow_unattested_shift"],
        "edge_positive": ev_fields["edge_positive"],
    }


def _compute_ev_values(
    calibrated_prob: CalibratedProbability,
    *,
    win_payoff_bps: Decimal,
    loss_payoff_bps: Decimal,
    roundtrip_cost_bps: Decimal,
    kelly_fraction_scale: Decimal,
    max_risk_fraction: Decimal,
    max_notional_fraction: Decimal,
    allow_unattested_shift: bool,
) -> dict[str, Any]:
    with localcontext(_DEC_CTX):
        p = calibrated_prob.calibrated_p
        q = _ONE - p
        net_win_bps = win_payoff_bps - roundtrip_cost_bps
        net_loss_bps = loss_payoff_bps + roundtrip_cost_bps
        gross_ev_bps = p * win_payoff_bps - q * loss_payoff_bps
        net_ev_bps = gross_ev_bps - roundtrip_cost_bps
        if net_win_bps > _ZERO:
            net_payoff_ratio_b = net_win_bps / net_loss_bps
            raw_kelly_risk = net_ev_bps / net_win_bps
            full_kelly_risk = raw_kelly_risk if raw_kelly_risk > _ZERO else _ZERO
        else:
            net_payoff_ratio_b = _ZERO
            full_kelly_risk = _ZERO

        net_loss_frac = net_loss_bps / _BPS_SCALE
        scaled_risk = full_kelly_risk * kelly_fraction_scale
        risk_capped = min(scaled_risk, max_risk_fraction)
        raw_notional = risk_capped / net_loss_frac if risk_capped > _ZERO else _ZERO
        bounded_notional = min(raw_notional, max_notional_fraction)
        bounded_risk = bounded_notional * net_loss_frac
        edge_positive = net_ev_bps > _ZERO

    return {
        "schema_version": "tier0.calibrated-decision-ev.v1",
        "paper_only": True,
        "live_execution_enabled": False,
        "order_eligible": False,
        "semi_auto_confirmed": False,
        "calibration_receipt_sha256": calibrated_prob.calibration_receipt_sha256,
        "win_payoff_bps": win_payoff_bps,
        "loss_payoff_bps": loss_payoff_bps,
        "roundtrip_cost_bps": roundtrip_cost_bps,
        "net_win_bps": net_win_bps,
        "net_loss_bps": net_loss_bps,
        "gross_ev_bps": gross_ev_bps,
        "net_ev_bps": net_ev_bps,
        "net_payoff_ratio_b": net_payoff_ratio_b,
        "full_kelly_risk_fraction": full_kelly_risk,
        "kelly_fraction_scale": kelly_fraction_scale,
        "max_risk_fraction": max_risk_fraction,
        "max_notional_fraction": max_notional_fraction,
        "bounded_risk_fraction": bounded_risk,
        "bounded_notional_fraction": bounded_notional,
        "allow_unattested_shift": allow_unattested_shift,
        "edge_positive": edge_positive,
    }


def _require_attested_shift_evidence(
    calibrated_prob: CalibratedProbability, *, allow_unattested_shift: bool
) -> None:
    """P1-C: Require BOTH bound evidence records for ANY EV shift unless explicitly opted in."""
    has_both_evidence = (
        calibrated_prob.base_rate_evidence is not None
        and calibrated_prob.base_rate_evidence_sha256 is not None
        and calibrated_prob.model_base_rate_evidence is not None
        and calibrated_prob.model_base_rate_evidence_sha256 is not None
    )
    if not has_both_evidence and not allow_unattested_shift:
        raise UnshiftedProbabilityError(
            "Unattested prior shift rejected; bind both HistoricalBaseRateEvidence and "
            "ModelBaseRateEvidence (or pass allow_unattested_shift=True explicitly)"
        )


def verify_calibrated_decision_ev(ev: CalibratedDecisionEv) -> bool:
    """Recompute deterministic EV/Kelly math, attested evidence guard, strict caps, & SHA-256."""
    if not isinstance(ev, CalibratedDecisionEv):
        raise UnshiftedProbabilityError("Expected CalibratedDecisionEv receipt")
    if ev.schema_version != "tier0.calibrated-decision-ev.v1":
        raise ReceiptVerificationError("Invalid CalibratedDecisionEv.schema_version")
    if (
        ev.paper_only is not True
        or ev.live_execution_enabled is not False
        or ev.order_eligible is not False
        or ev.semi_auto_confirmed is not False
    ):
        raise ReceiptVerificationError("CalibratedDecisionEv paper-only safety locks violated")
    if type(ev.allow_unattested_shift) is not bool:
        raise ReceiptVerificationError("allow_unattested_shift must be strict bool")

    verify_calibrated_probability(ev.calibrated_probability)
    _require_attested_shift_evidence(
        ev.calibrated_probability, allow_unattested_shift=ev.allow_unattested_shift
    )

    win_bps = _to_finite_decimal(
        ev.win_payoff_bps,
        field_name="win_payoff_bps",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )
    loss_bps = _to_finite_decimal(
        ev.loss_payoff_bps,
        field_name="loss_payoff_bps",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )
    cost_bps = _to_finite_decimal(
        ev.roundtrip_cost_bps,
        field_name="roundtrip_cost_bps",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )
    k_scale = _to_finite_decimal(
        ev.kelly_fraction_scale,
        field_name="kelly_fraction_scale",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )
    max_risk = _to_finite_decimal(
        ev.max_risk_fraction,
        field_name="max_risk_fraction",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )
    max_notional = _to_finite_decimal(
        ev.max_notional_fraction,
        field_name="max_notional_fraction",
        exc_cls=PriorShiftCalibrationError,
        max_sig_digits=50,
    )
    if not (_ZERO < win_bps <= MAX_PAYOFF_BPS) or not (_ZERO < loss_bps <= MAX_PAYOFF_BPS):
        raise PriorShiftCalibrationError(
            f"win_payoff_bps and loss_payoff_bps must lie in (0, {MAX_PAYOFF_BPS}]"
        )
    if cost_bps < _ZERO:
        raise PriorShiftCalibrationError("roundtrip_cost_bps must be >= 0")
    if not (_ZERO < k_scale <= MAX_FRACTIONAL_KELLY_CAP):
        raise PriorShiftCalibrationError(
            f"kelly_fraction_scale must lie in (0, {MAX_FRACTIONAL_KELLY_CAP}]"
        )
    if not (_ZERO < max_risk <= MAX_ALLOWED_RISK_FRACTION):
        raise PriorShiftCalibrationError(
            f"max_risk_fraction must lie in (0, {MAX_ALLOWED_RISK_FRACTION}]"
        )
    if not (_ZERO < max_notional <= MAX_ALLOWED_NOTIONAL_FRACTION):
        raise PriorShiftCalibrationError(
            f"max_notional_fraction must lie in (0, {MAX_ALLOWED_NOTIONAL_FRACTION}]"
        )

    expected = _compute_ev_values(
        ev.calibrated_probability,
        win_payoff_bps=win_bps,
        loss_payoff_bps=loss_bps,
        roundtrip_cost_bps=cost_bps,
        kelly_fraction_scale=k_scale,
        max_risk_fraction=max_risk,
        max_notional_fraction=max_notional,
        allow_unattested_shift=ev.allow_unattested_shift,
    )
    tol = Decimal("1e-24")
    with localcontext(_DEC_CTX):
        for key in (
            "net_win_bps",
            "net_loss_bps",
            "gross_ev_bps",
            "net_ev_bps",
            "net_payoff_ratio_b",
            "full_kelly_risk_fraction",
            "bounded_risk_fraction",
            "bounded_notional_fraction",
        ):
            actual = _to_finite_decimal(
                getattr(ev, key),
                field_name=key,
                exc_cls=PriorShiftCalibrationError,
                max_sig_digits=50,
            )
            if abs(actual - expected[key]) > tol:
                raise ReceiptVerificationError(
                    f"CalibratedDecisionEv.{key} mismatch: expected {expected[key]}, got {actual}"
                )
    if ev.edge_positive is not expected["edge_positive"]:
        raise ReceiptVerificationError("CalibratedDecisionEv.edge_positive mismatch")

    expected_sha = canonical_sha256(
        _ev_digest_payload(
            {
                "schema_version": ev.schema_version,
                "paper_only": ev.paper_only,
                "live_execution_enabled": ev.live_execution_enabled,
                "order_eligible": ev.order_eligible,
                "semi_auto_confirmed": ev.semi_auto_confirmed,
                "calibration_receipt_sha256": ev.calibrated_probability.calibration_receipt_sha256,
                "win_payoff_bps": ev.win_payoff_bps,
                "loss_payoff_bps": ev.loss_payoff_bps,
                "roundtrip_cost_bps": ev.roundtrip_cost_bps,
                "net_win_bps": ev.net_win_bps,
                "net_loss_bps": ev.net_loss_bps,
                "gross_ev_bps": ev.gross_ev_bps,
                "net_ev_bps": ev.net_ev_bps,
                "net_payoff_ratio_b": ev.net_payoff_ratio_b,
                "full_kelly_risk_fraction": ev.full_kelly_risk_fraction,
                "kelly_fraction_scale": ev.kelly_fraction_scale,
                "max_risk_fraction": ev.max_risk_fraction,
                "max_notional_fraction": ev.max_notional_fraction,
                "bounded_risk_fraction": ev.bounded_risk_fraction,
                "bounded_notional_fraction": ev.bounded_notional_fraction,
                "allow_unattested_shift": ev.allow_unattested_shift,
                "edge_positive": ev.edge_positive,
            }
        )
    )
    if not _safe_compare_digest(ev.ev_receipt_sha256, expected_sha):
        raise ReceiptVerificationError("CalibratedDecisionEv SHA-256 mismatch")
    return True


def compute_calibrated_decision_ev(
    calibrated_prob: CalibratedProbability,
    *,
    win_payoff_bps: NumericInput,
    loss_payoff_bps: NumericInput,
    roundtrip_cost_bps: NumericInput = _ZERO,
    kelly_fraction_scale: NumericInput = DEFAULT_FRACTIONAL_KELLY_SCALE,
    max_risk_fraction: NumericInput = DEFAULT_MAX_RISK_FRACTION,
    max_notional_fraction: NumericInput = DEFAULT_MAX_NOTIONAL_FRACTION,
    allow_unattested_shift: bool = False,
) -> CalibratedDecisionEv:
    """Compute deterministic EV & bounded Kelly from an attested prior-shifted receipt."""
    assert_paper_only_environment()
    if type(allow_unattested_shift) is not bool:
        raise UnshiftedProbabilityError("allow_unattested_shift must be a strict bool")
    verify_calibrated_probability(calibrated_prob)
    _require_attested_shift_evidence(calibrated_prob, allow_unattested_shift=allow_unattested_shift)

    win_bps = _to_finite_decimal(
        win_payoff_bps, field_name="win_payoff_bps", exc_cls=PriorShiftCalibrationError
    )
    loss_bps = _to_finite_decimal(
        loss_payoff_bps, field_name="loss_payoff_bps", exc_cls=PriorShiftCalibrationError
    )
    cost_bps = _to_finite_decimal(
        roundtrip_cost_bps, field_name="roundtrip_cost_bps", exc_cls=PriorShiftCalibrationError
    )
    k_scale = _to_finite_decimal(
        kelly_fraction_scale,
        field_name="kelly_fraction_scale",
        exc_cls=PriorShiftCalibrationError,
    )
    max_risk = _to_finite_decimal(
        max_risk_fraction,
        field_name="max_risk_fraction",
        exc_cls=PriorShiftCalibrationError,
    )
    max_notional = _to_finite_decimal(
        max_notional_fraction,
        field_name="max_notional_fraction",
        exc_cls=PriorShiftCalibrationError,
    )

    if not (_ZERO < win_bps <= MAX_PAYOFF_BPS):
        raise PriorShiftCalibrationError(
            f"win_payoff_bps must lie in (0, {MAX_PAYOFF_BPS}], got {win_bps}"
        )
    if not (_ZERO < loss_bps <= MAX_PAYOFF_BPS):
        raise PriorShiftCalibrationError(
            f"loss_payoff_bps must lie in (0, {MAX_PAYOFF_BPS}], got {loss_bps}"
        )
    if cost_bps < _ZERO:
        raise PriorShiftCalibrationError(f"roundtrip_cost_bps must be >= 0, got {cost_bps}")
    if not (_ZERO < k_scale <= MAX_FRACTIONAL_KELLY_CAP):
        raise PriorShiftCalibrationError(
            f"kelly_fraction_scale must lie in (0, {MAX_FRACTIONAL_KELLY_CAP}], got {k_scale}"
        )
    if not (_ZERO < max_risk <= MAX_ALLOWED_RISK_FRACTION):
        raise PriorShiftCalibrationError(
            f"max_risk_fraction must lie in (0, {MAX_ALLOWED_RISK_FRACTION}], got {max_risk}"
        )
    if not (_ZERO < max_notional <= MAX_ALLOWED_NOTIONAL_FRACTION):
        raise PriorShiftCalibrationError(
            f"max_notional_fraction must lie in (0, {MAX_ALLOWED_NOTIONAL_FRACTION}], "
            f"got {max_notional}"
        )

    vals = _compute_ev_values(
        calibrated_prob,
        win_payoff_bps=win_bps,
        loss_payoff_bps=loss_bps,
        roundtrip_cost_bps=cost_bps,
        kelly_fraction_scale=k_scale,
        max_risk_fraction=max_risk,
        max_notional_fraction=max_notional,
        allow_unattested_shift=allow_unattested_shift,
    )
    digest = canonical_sha256(_ev_digest_payload(vals))
    return CalibratedDecisionEv(
        calibrated_probability=calibrated_prob,
        win_payoff_bps=vals["win_payoff_bps"],
        loss_payoff_bps=vals["loss_payoff_bps"],
        roundtrip_cost_bps=vals["roundtrip_cost_bps"],
        net_win_bps=vals["net_win_bps"],
        net_loss_bps=vals["net_loss_bps"],
        gross_ev_bps=vals["gross_ev_bps"],
        net_ev_bps=vals["net_ev_bps"],
        net_payoff_ratio_b=vals["net_payoff_ratio_b"],
        full_kelly_risk_fraction=vals["full_kelly_risk_fraction"],
        kelly_fraction_scale=vals["kelly_fraction_scale"],
        max_risk_fraction=vals["max_risk_fraction"],
        max_notional_fraction=vals["max_notional_fraction"],
        bounded_risk_fraction=vals["bounded_risk_fraction"],
        bounded_notional_fraction=vals["bounded_notional_fraction"],
        allow_unattested_shift=vals["allow_unattested_shift"],
        edge_positive=vals["edge_positive"],
        ev_receipt_sha256=digest,
    )


# ---------------------------------------------------------------------------
# Pillar 3 Core Key Normalization (Shared with Pillar 2 Serialization Guard)
# ---------------------------------------------------------------------------


def _singularize_token(token: str) -> str:
    if len(token) > 3 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _normalize_audit_key_strict(key: str) -> tuple[str, tuple[str, ...], str, tuple[str, ...], str]:
    """NFKC-normalize and enforce strict ASCII keys, returning camel/simple/compact forms."""
    nfkc = unicodedata.normalize("NFKC", key)
    if _has_prohibited_unicode(nfkc):
        raise BlindAuditError(f"Key contains prohibited Unicode control/format chars: {key!r}")
    if not nfkc.isascii():
        raise BlindAuditError(
            f"Non-ASCII / homoglyph key prohibited in blind-audit firewall: {key!r}"
        )
    stripped = nfkc.strip()
    if not stripped:
        raise BlindAuditError("Empty/whitespace-only key prohibited in blind-audit firewall")

    camel_raw = _CAMEL_OR_DIGIT_BOUNDARY_RE.sub(r"\1\3\5\7_\2\4\6\8", stripped)
    camel_norm = _KEY_SEP_RE.sub("_", camel_raw.lower()).strip("_")
    simple_norm = _KEY_SEP_RE.sub("_", stripped.lower()).strip("_")
    if not camel_norm and not simple_norm:
        raise BlindAuditError(f"Key normalizes to empty token set: {key!r}")

    camel_tokens = tuple(_singularize_token(t) for t in camel_norm.split("_") if t)
    simple_tokens = tuple(_singularize_token(t) for t in simple_norm.split("_") if t)
    compact_alpha = re.sub(r"[^a-z]", "", stripped.lower())
    return camel_norm, camel_tokens, simple_norm, simple_tokens, compact_alpha


def _matches_forbidden_tokens(
    normalized: str,
    tokens: tuple[str, ...],
    extra_tokens: frozenset[str],
) -> bool:
    if not normalized:
        return False
    if normalized in _FORBIDDEN_AUDIT_EXACT or normalized in extra_tokens:
        return True
    if any(tok in _FORBIDDEN_AUDIT_TOKENS or tok in extra_tokens for tok in tokens):
        return True
    for left, right in zip(tokens, tokens[1:], strict=False):
        if (left, right) in _FORBIDDEN_AUDIT_BIGRAMS:
            return True
    return False


def _is_forbidden_audit_key(key: str, extra_tokens: frozenset[str] = frozenset()) -> bool:
    camel_norm, camel_tokens, simple_norm, simple_tokens, compact = _normalize_audit_key_strict(key)
    if _matches_forbidden_tokens(camel_norm, camel_tokens, extra_tokens):
        return True
    if _matches_forbidden_tokens(simple_norm, simple_tokens, extra_tokens):
        return True
    if compact in _FORBIDDEN_AUDIT_EXACT or compact in _FORBIDDEN_AUDIT_TOKENS:
        return True
    if any(stem in compact for stem in _FORBIDDEN_COMPACT_STEMS):
        return True
    pnl_norm = _KEY_SEP_RE.sub(
        "_", re.sub(r"p&?nl", "_pnl_", unicodedata.normalize("NFKC", key), flags=re.IGNORECASE)
    ).strip("_")
    pnl_tokens = tuple(_singularize_token(t) for t in pnl_norm.lower().split("_") if t)
    return _matches_forbidden_tokens(pnl_norm.lower(), pnl_tokens, extra_tokens)


# ---------------------------------------------------------------------------
# Pillar 2: Explicit KV Tabular Serialization & Bidirectional Option-Order Avg
# ---------------------------------------------------------------------------


def _validate_kv_token(
    raw: Any,
    *,
    field_name: str,
    forbid_pipe_colon: bool = True,
    forbid_comma: bool = False,
) -> str:
    if not isinstance(raw, str):
        raise TabularSerializationError(f"{field_name} must be a str, got {type(raw).__name__}")
    normalized = unicodedata.normalize("NFKC", raw)
    if _has_prohibited_unicode(normalized):
        raise TabularSerializationError(
            f"{field_name} contains prohibited Unicode control/line/bidi characters: {raw!r}"
        )
    cleaned = normalized.strip()
    if not cleaned:
        raise TabularSerializationError(f"{field_name} must be a non-empty string")
    if forbid_pipe_colon and ("|" in cleaned or ":" in cleaned):
        raise TabularSerializationError(
            f"{field_name} cannot contain delimiter characters '|' or ':': {raw!r}"
        )
    if forbid_comma and "," in cleaned:
        raise TabularSerializationError(
            f"{field_name} cannot contain render delimiter ',': {raw!r}"
        )
    return cleaned


def _format_kv_cell_value(value: Any, *, row_label: str, column_header: str) -> str:
    if value is None:
        return "MISSING"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Decimal):
        return _format_decimal_canonical(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TabularSerializationError(
                f"Non-finite float at ({row_label!r}, {column_header!r}): {value!r}"
            )
        return _format_decimal_canonical(Decimal(str(value)))
    if isinstance(value, datetime):
        return _format_utc_datetime(value)
    if isinstance(value, str):
        normalized = unicodedata.normalize("NFKC", value)
        if _has_prohibited_unicode(normalized):
            raise TabularSerializationError(
                f"Cell value at ({row_label!r}, {column_header!r}) has prohibited Unicode char"
            )
        cleaned = normalized.strip()
        if "|" in cleaned:
            raise TabularSerializationError(
                f"Cell value at ({row_label!r}, {column_header!r}) cannot contain '|' delimiter"
            )
        return cleaned if cleaned else "MISSING"
    raise TabularSerializationError(
        f"Unsupported cell value type at ({row_label!r}, {column_header!r}): {type(value).__name__}"
    )


class KvDecisionCardPayload(BaseModel):
    """Explicit key-value serialized financial table with mandatory `cannot_tell` abstention."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.kv-decision-card.v1"] = "tier0.kv-decision-card.v1"
    serialization_format: Literal["explicit_row_col_kv"] = "explicit_row_col_kv"
    question: str = Field(min_length=1)
    columns: tuple[str, ...]
    row_labels: tuple[str, ...]
    cell_lines: tuple[str, ...]
    rendered_text: str = Field(min_length=1)
    forward_options: tuple[str, ...]
    reverse_options: tuple[str, ...]
    mandatory_abstention_option: Literal["cannot_tell"] = ABSTAIN_OPTION
    forward_question_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    reverse_question_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    serialized_kv_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("forward_options", "reverse_options")
    @classmethod
    def _validate_options_contain_abstain(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(value) < 2 or len(set(value)) != len(value):
            raise TabularSerializationError("options must contain >= 2 unique entries")
        if ABSTAIN_OPTION not in value:
            raise TabularSerializationError(f"options must include mandatory {ABSTAIN_OPTION!r}")
        return value


def _question_fingerprint(question: str, ordered_options: Sequence[str]) -> str:
    """Matches evals/t4_promptfoo/README.md: SHA-256 of compact UTF-8 JSON [question, options]."""
    payload = json.dumps(
        [question, list(ordered_options)],
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _kv_card_digest_payload(
    *,
    schema_version: str,
    serialization_format: str,
    question: str,
    columns: Sequence[str],
    row_labels: Sequence[str],
    cell_lines: Sequence[str],
    rendered_text: str,
    forward_options: Sequence[str],
    reverse_options: Sequence[str],
    mandatory_abstention_option: str,
    forward_question_fingerprint: str,
    reverse_question_fingerprint: str,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "serialization_format": serialization_format,
        "question": question,
        "columns": list(columns),
        "row_labels": list(row_labels),
        "cell_lines": list(cell_lines),
        "rendered_text": rendered_text,
        "forward_options": list(forward_options),
        "reverse_options": list(reverse_options),
        "mandatory_abstention_option": mandatory_abstention_option,
        "forward_question_fingerprint": forward_question_fingerprint,
        "reverse_question_fingerprint": reverse_question_fingerprint,
    }


def serialize_kv_decision_card(
    rows: Mapping[str, Mapping[str, Any]] | Sequence[tuple[str, Mapping[str, Any]]],
    columns: Sequence[str],
    *,
    question: str = "Evaluate the explicit key-value financial state and select one option.",
    options: Sequence[str] = ("yes", "no"),
) -> KvDecisionCardPayload:
    """Serialize every financial table cell explicitly as `row_label | column_header: value`."""
    cleaned_question = _validate_kv_token(question, field_name="question", forbid_pipe_colon=False)

    if not isinstance(columns, Sequence) or isinstance(columns, (str, bytes)) or len(columns) == 0:
        raise TabularSerializationError("columns must be a non-empty sequence of column headers")
    cleaned_cols: list[str] = []
    seen_cols: set[str] = set()
    for idx, col in enumerate(columns):
        c_clean = _validate_kv_token(col, field_name=f"columns[{idx}]", forbid_pipe_colon=True)
        try:
            is_forbidden = _is_forbidden_audit_key(c_clean)
        except BlindAuditError as err:
            raise TabularSerializationError(
                f"Invalid column header {c_clean!r} rejected by blind-audit guard: {err}"
            ) from err
        if is_forbidden:
            raise TabularSerializationError(
                f"Forbidden answer/outcome/label column header {c_clean!r} prohibited in KV card"
            )
        if c_clean in seen_cols:
            raise TabularSerializationError(f"Duplicate column header: {c_clean!r}")
        seen_cols.add(c_clean)
        cleaned_cols.append(c_clean)

    if isinstance(rows, Mapping):
        row_items: list[tuple[Any, Any]] = list(rows.items())
    elif isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
        row_items = []
        for idx, entry in enumerate(rows):
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TabularSerializationError(f"rows[{idx}] must be a (row_label, mapping) tuple")
            row_items.append((entry[0], entry[1]))
    else:
        raise TabularSerializationError(
            "rows must be a mapping or sequence of (row_label, mapping) pairs"
        )

    if len(row_items) == 0:
        raise TabularSerializationError("rows must be non-empty")

    cleaned_row_labels: list[str] = []
    seen_rows: set[str] = set()
    cell_lines: list[str] = []
    expected_col_set = set(cleaned_cols)

    for r_idx, (raw_label, row_map) in enumerate(row_items):
        r_label = _validate_kv_token(
            raw_label, field_name=f"row_label[{r_idx}]", forbid_pipe_colon=True
        )
        if r_label in seen_rows:
            raise TabularSerializationError(f"Duplicate row label: {r_label!r}")
        seen_rows.add(r_label)
        cleaned_row_labels.append(r_label)

        if not isinstance(row_map, Mapping):
            raise TabularSerializationError(f"Row {r_label!r} must be a mapping of column -> value")
        row_keys = set(row_map.keys())
        missing = sorted(expected_col_set - row_keys)
        extra = sorted(str(k) for k in (row_keys - expected_col_set))
        if missing or extra:
            raise TabularSerializationError(
                f"Row {r_label!r} column mismatch (missing={missing}, extra={extra})"
            )

        for col_name in cleaned_cols:
            formatted = _format_kv_cell_value(
                row_map[col_name], row_label=r_label, column_header=col_name
            )
            cell_lines.append(f"{r_label} | {col_name}: {formatted}")

    if not isinstance(options, Sequence) or isinstance(options, (str, bytes)) or len(options) == 0:
        raise TabularSerializationError("options must be a non-empty sequence of option strings")
    cleaned_opts: list[str] = []
    seen_opts: set[str] = set()
    seen_norm_opts: set[str] = set()
    for idx, opt in enumerate(options):
        o_clean = _validate_kv_token(
            opt, field_name=f"options[{idx}]", forbid_pipe_colon=True, forbid_comma=True
        )
        norm_opt = _KEY_SEP_RE.sub("_", o_clean.lower()).strip("_")
        if norm_opt == ABSTAIN_OPTION and o_clean != ABSTAIN_OPTION:
            raise TabularSerializationError(
                f"Option {o_clean!r} collides with canonical abstention option {ABSTAIN_OPTION!r}"
            )
        if o_clean in seen_opts or norm_opt in seen_norm_opts:
            raise TabularSerializationError(f"Duplicate or colliding option: {o_clean!r}")
        seen_opts.add(o_clean)
        seen_norm_opts.add(norm_opt)
        cleaned_opts.append(o_clean)
    if ABSTAIN_OPTION not in seen_opts:
        cleaned_opts.append(ABSTAIN_OPTION)
    if len(cleaned_opts) < 2:
        raise TabularSerializationError(
            f"At least one substantive option is required alongside {ABSTAIN_OPTION!r}"
        )

    forward_options = tuple(cleaned_opts)
    reverse_options = tuple(reversed(forward_options))
    rendered_lines = [
        *cell_lines,
        f"OPTIONS | forward: {', '.join(forward_options)}",
        f"OPTIONS | reverse: {', '.join(reverse_options)}",
        f"ABSTENTION_REQUIRED | option: {ABSTAIN_OPTION}",
    ]
    rendered_text = "\n".join(rendered_lines)
    fwd_fp = _question_fingerprint(cleaned_question, forward_options)
    rev_fp = _question_fingerprint(cleaned_question, reverse_options)
    kv_sha = canonical_sha256(
        _kv_card_digest_payload(
            schema_version="tier0.kv-decision-card.v1",
            serialization_format="explicit_row_col_kv",
            question=cleaned_question,
            columns=cleaned_cols,
            row_labels=cleaned_row_labels,
            cell_lines=cell_lines,
            rendered_text=rendered_text,
            forward_options=forward_options,
            reverse_options=reverse_options,
            mandatory_abstention_option=ABSTAIN_OPTION,
            forward_question_fingerprint=fwd_fp,
            reverse_question_fingerprint=rev_fp,
        )
    )
    return KvDecisionCardPayload(
        question=cleaned_question,
        columns=tuple(cleaned_cols),
        row_labels=tuple(cleaned_row_labels),
        cell_lines=tuple(cell_lines),
        rendered_text=rendered_text,
        forward_options=forward_options,
        reverse_options=reverse_options,
        forward_question_fingerprint=fwd_fp,
        reverse_question_fingerprint=rev_fp,
        serialized_kv_sha256=kv_sha,
    )


def _validate_probability_distribution(
    probs: Mapping[str, NumericInput],
    *,
    label: str,
    sum_tolerance: Decimal,
) -> dict[str, Decimal]:
    if not isinstance(probs, Mapping) or len(probs) < 2:
        raise OrderAggregationError(f"{label} must be a mapping with >= 2 options")
    parsed: dict[str, Decimal] = {}
    for raw_k, raw_v in probs.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise OrderAggregationError(f"{label} contains invalid option key: {raw_k!r}")
        key = raw_k.strip()
        if key in parsed:
            raise OrderAggregationError(f"{label} duplicate normalized option key: {key!r}")
        p_dec = _to_finite_decimal(
            raw_v, field_name=f"{label}[{key!r}]", exc_cls=OrderAggregationError
        )
        if not (_ZERO <= p_dec <= _ONE):
            raise OrderAggregationError(f"{label}[{key!r}] must lie in [0, 1], got {p_dec}")
        parsed[key] = p_dec
    if ABSTAIN_OPTION not in parsed:
        raise OrderAggregationError(f"{label} must include mandatory {ABSTAIN_OPTION!r} option")
    with localcontext(_DEC_CTX):
        total = sum(parsed.values(), _ZERO)
        if abs(total - _ONE) > sum_tolerance:
            raise OrderAggregationError(
                f"{label} probabilities must sum to 1 within {sum_tolerance}, got {total}"
            )
    return parsed


def _unique_argmax(dist: Mapping[str, Decimal]) -> str | None:
    max_val = max(dist.values())
    winners = [k for k, v in dist.items() if v == max_val]
    return winners[0] if len(winners) == 1 else None


class BidirectionalOrderAggregation(BaseModel):
    """Symmetric bidirectional option-order aggregation with standalone self-verification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.bidirectional-order-aggregation.v1"] = (
        "tier0.bidirectional-order-aggregation.v1"
    )
    status: OrderAggregationStatus
    selected_option: str = Field(min_length=1)
    abstained: bool
    forward_probs: dict[str, Decimal]
    reverse_probs: dict[str, Decimal]
    averaged_probs: dict[str, Decimal]
    abs_deltas: dict[str, Decimal]
    max_abs_delta: Decimal = Field(ge=_ZERO, le=_ONE)
    max_flip_delta: Decimal = Field(gt=_ZERO, le=_ONE)
    p_cannot_tell: Decimal = Field(ge=_ZERO, le=_ONE)
    abstention_threshold: Decimal = Field(gt=_ZERO, le=_ONE)
    sum_tolerance: Decimal = Field(ge=_ZERO, le=Decimal("0.01"))
    fail_on_argmax_flip: bool = True
    forward_question_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    reverse_question_fingerprint: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    order_unstable: bool
    abstention_triggered: bool
    argmax_flipped: bool
    reasons: tuple[str, ...]
    aggregation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_aggregation_seal(self) -> Self:
        verify_bidirectional_order_aggregation(self)
        return self


def _compute_bidirectional_aggregation(
    forward_probs: Mapping[str, NumericInput],
    reverse_probs: Mapping[str, NumericInput],
    *,
    max_flip_delta: NumericInput,
    abstention_threshold: NumericInput,
    sum_tolerance: NumericInput,
    fail_on_argmax_flip: bool,
    forward_question_fingerprint: str | None,
    reverse_question_fingerprint: str | None,
) -> dict[str, Any]:
    if type(fail_on_argmax_flip) is not bool:
        raise OrderAggregationError("fail_on_argmax_flip must be a strict bool")
    if (forward_question_fingerprint is None) != (reverse_question_fingerprint is None):
        raise OrderAggregationError(
            "Provide both forward_question_fingerprint and reverse_question_fingerprint, or neither"
        )
    if forward_question_fingerprint is not None and reverse_question_fingerprint is not None:
        _require_canonical_sha256(
            forward_question_fingerprint,
            field_name="forward_question_fingerprint",
            exc_cls=OrderAggregationError,
        )
        _require_canonical_sha256(
            reverse_question_fingerprint,
            field_name="reverse_question_fingerprint",
            exc_cls=OrderAggregationError,
        )
        if forward_question_fingerprint == reverse_question_fingerprint:
            raise OrderAggregationError(
                "forward_question_fingerprint and reverse_question_fingerprint must differ"
            )

    tol = _to_finite_decimal(
        sum_tolerance, field_name="sum_tolerance", exc_cls=OrderAggregationError
    )
    if not (_ZERO <= tol <= Decimal("0.01")):
        raise OrderAggregationError(f"sum_tolerance must lie in [0, 0.01], got {tol}")
    flip_cap = _to_finite_decimal(
        max_flip_delta, field_name="max_flip_delta", exc_cls=OrderAggregationError
    )
    if not (_ZERO < flip_cap <= _ONE):
        raise OrderAggregationError(f"max_flip_delta must lie in (0, 1], got {flip_cap}")
    abstain_cap = _to_finite_decimal(
        abstention_threshold, field_name="abstention_threshold", exc_cls=OrderAggregationError
    )
    if not (_ZERO < abstain_cap <= _ONE):
        raise OrderAggregationError(f"abstention_threshold must lie in (0, 1], got {abstain_cap}")

    fwd = _validate_probability_distribution(
        forward_probs, label="forward_probs", sum_tolerance=tol
    )
    rev = _validate_probability_distribution(
        reverse_probs, label="reverse_probs", sum_tolerance=tol
    )
    if set(fwd.keys()) != set(rev.keys()):
        raise OrderAggregationError(
            f"Option key mismatch between forward {sorted(fwd)} and reverse {sorted(rev)}"
        )

    averaged: dict[str, Decimal] = {}
    abs_deltas: dict[str, Decimal] = {}
    with localcontext(_DEC_CTX):
        for key in sorted(fwd.keys()):
            averaged[key] = (fwd[key] + rev[key]) / _TWO
            abs_deltas[key] = abs(fwd[key] - rev[key])
        max_delta = max(abs_deltas.values())

    p_abstain = averaged[ABSTAIN_OPTION]
    fwd_top = _unique_argmax(fwd)
    rev_top = _unique_argmax(rev)
    avg_top = _unique_argmax(averaged)
    argmax_flipped = fwd_top is None or rev_top is None or fwd_top != rev_top

    order_unstable = (max_delta > flip_cap) or (fail_on_argmax_flip and argmax_flipped)
    abstention_triggered = p_abstain >= abstain_cap or avg_top is None or avg_top == ABSTAIN_OPTION

    reasons: list[str] = []
    if max_delta > flip_cap:
        reasons.append(
            f"max_abs_delta={_format_decimal_canonical(max_delta)} "
            f"exceeds max_flip_delta={_format_decimal_canonical(flip_cap)}"
        )
    if fail_on_argmax_flip and argmax_flipped:
        reasons.append(f"argmax_flipped(forward={fwd_top!r},reverse={rev_top!r})")
    if p_abstain >= abstain_cap:
        reasons.append(
            f"p_cannot_tell={_format_decimal_canonical(p_abstain)} >= "
            f"abstention_threshold={_format_decimal_canonical(abstain_cap)}"
        )
    if avg_top is None:
        reasons.append("averaged_distribution_has_non_unique_argmax")
    elif avg_top == ABSTAIN_OPTION:
        reasons.append("cannot_tell_is_highest_probability_option")

    if order_unstable:
        status: OrderAggregationStatus = "ABSTAIN_ORDER_UNSTABLE"
        selected = ABSTAIN_OPTION
        abstained = True
    elif abstention_triggered:
        status = "ABSTAIN_CANNOT_TELL"
        selected = ABSTAIN_OPTION
        abstained = True
    else:
        if avg_top is None:
            raise OrderAggregationError("Internal state invariant: expected unique argmax")
        status = "DECIDED"
        selected = avg_top
        abstained = False

    payload: dict[str, Any] = {
        "schema_version": "tier0.bidirectional-order-aggregation.v1",
        "status": status,
        "selected_option": selected,
        "abstained": abstained,
        "forward_probs": fwd,
        "reverse_probs": rev,
        "averaged_probs": averaged,
        "abs_deltas": abs_deltas,
        "max_abs_delta": max_delta,
        "max_flip_delta": flip_cap,
        "p_cannot_tell": p_abstain,
        "abstention_threshold": abstain_cap,
        "sum_tolerance": tol,
        "fail_on_argmax_flip": fail_on_argmax_flip,
        "forward_question_fingerprint": forward_question_fingerprint,
        "reverse_question_fingerprint": reverse_question_fingerprint,
        "order_unstable": order_unstable,
        "abstention_triggered": abstention_triggered,
        "argmax_flipped": argmax_flipped,
        "reasons": tuple(reasons),
    }
    payload["aggregation_sha256"] = canonical_sha256(payload)
    return payload


def verify_bidirectional_order_aggregation(agg: BidirectionalOrderAggregation) -> bool:
    """Recompute symmetric aggregation from stored forward/reverse probs & check full equality."""
    if not isinstance(agg, BidirectionalOrderAggregation):
        raise OrderAggregationError("Expected BidirectionalOrderAggregation")
    if agg.schema_version != "tier0.bidirectional-order-aggregation.v1":
        raise OrderAggregationError("Invalid BidirectionalOrderAggregation.schema_version")
    expected = _compute_bidirectional_aggregation(
        agg.forward_probs,
        agg.reverse_probs,
        max_flip_delta=agg.max_flip_delta,
        abstention_threshold=agg.abstention_threshold,
        sum_tolerance=agg.sum_tolerance,
        fail_on_argmax_flip=agg.fail_on_argmax_flip,
        forward_question_fingerprint=agg.forward_question_fingerprint,
        reverse_question_fingerprint=agg.reverse_question_fingerprint,
    )
    for key, exp_val in expected.items():
        if key == "aggregation_sha256":
            if not _safe_compare_digest(agg.aggregation_sha256, exp_val):
                raise OrderAggregationError("BidirectionalOrderAggregation SHA-256 mismatch")
        elif getattr(agg, key) != exp_val:
            raise OrderAggregationError(
                f"BidirectionalOrderAggregation.{key} mismatch: expected {exp_val!r}, "
                f"got {getattr(agg, key)!r}"
            )
    return True


def aggregate_bidirectional_order(
    forward_probs: Mapping[str, NumericInput],
    reverse_probs: Mapping[str, NumericInput],
    *,
    max_flip_delta: NumericInput = DEFAULT_MAX_FLIP_DELTA,
    abstention_threshold: NumericInput = DEFAULT_ABSTENTION_THRESHOLD,
    sum_tolerance: NumericInput = DEFAULT_PROB_SUM_TOLERANCE,
    fail_on_argmax_flip: bool = True,
    forward_question_fingerprint: str | None = None,
    reverse_question_fingerprint: str | None = None,
) -> BidirectionalOrderAggregation:
    """Symmetrically average forward & reversed option-order probability distributions."""
    computed = _compute_bidirectional_aggregation(
        forward_probs,
        reverse_probs,
        max_flip_delta=max_flip_delta,
        abstention_threshold=abstention_threshold,
        sum_tolerance=sum_tolerance,
        fail_on_argmax_flip=fail_on_argmax_flip,
        forward_question_fingerprint=forward_question_fingerprint,
        reverse_question_fingerprint=reverse_question_fingerprint,
    )
    return BidirectionalOrderAggregation(**computed)


# ---------------------------------------------------------------------------
# Pillar 3: Blind Label-Audit Wrapper (arXiv:2612.04322v1, arXiv:2610.08675)
# ---------------------------------------------------------------------------


def _scan_string_for_label_smuggling(text: str, *, path: str, extra: frozenset[str]) -> None:
    """Reject string values embedding `row | col:`, `key: val`, `key=val`, or JSON label blobs."""
    for line in text.splitlines():
        for match in _EMBEDDED_KV_LINE_RE.finditer(line):
            col_candidate = match.group(1).strip()
            if col_candidate and _is_forbidden_audit_key(col_candidate, extra):
                raise BlindAuditError(
                    f"Value-encoded forbidden KV column {col_candidate!r} detected at {path}"
                )
        for match in _EMBEDDED_COLON_OR_EQ_RE.finditer(line):
            key_candidate = match.group(1).strip()
            if key_candidate and _is_forbidden_audit_key(key_candidate, extra):
                raise BlindAuditError(
                    f"Value-encoded forbidden label token {key_candidate!r} detected at {path}"
                )


def _is_forbidden_pair_mapping(obj: Mapping[Any, Any], extra: frozenset[str]) -> bool:
    """Detect pair-encoded label dicts like {'k': 'label', 'v': 1} or {'metric': 'pnl', ...}."""
    if len(obj) == 2:
        for val in obj.values():
            if isinstance(val, str) and val.strip():
                try:
                    if _is_forbidden_audit_key(val, extra):
                        return True
                except BlindAuditError:
                    return True
    return False


def _is_forbidden_positional_pair(obj: Any, extra: frozenset[str]) -> bool:
    """Detect positional label pairs like ['outcome', 'WIN']."""
    if (
        isinstance(obj, (list, tuple))
        and len(obj) == 2
        and isinstance(obj[0], str)
        and obj[0].strip()
    ):
        try:
            return _is_forbidden_audit_key(obj[0], extra)
        except BlindAuditError:
            return True
    return False


def _is_forbidden_audit_value(text: str, extra_tokens: frozenset[str] = frozenset()) -> bool:
    """Detect label/outcome/verdict/result tokens inside strict allowlisted string values (P1-B)."""
    if _is_forbidden_audit_key(text, extra_tokens):
        return True
    if _INDEPENDENT_FORBIDDEN_KEY_RE.search(text):
        return True
    camel_norm, camel_tokens, simple_norm, simple_tokens, compact = _normalize_audit_key_strict(
        text
    )
    if camel_norm in _FORBIDDEN_VALUE_TOKENS or simple_norm in _FORBIDDEN_VALUE_TOKENS:
        return True
    if compact in _FORBIDDEN_VALUE_TOKENS:
        return True
    if any(tok in _FORBIDDEN_VALUE_TOKENS for tok in camel_tokens):
        return True
    return any(tok in _FORBIDDEN_VALUE_TOKENS for tok in simple_tokens)


def _is_forbidden_allowlist_metadata_key(key: str) -> bool:
    """Reject forbidden audit/label/outcome/verdict keys and identifier/date metadata keys."""
    if not isinstance(key, str) or not key.strip():
        return True
    if _is_forbidden_audit_value(key):
        return True
    _, camel_tokens, _, simple_tokens, _ = _normalize_audit_key_strict(key)
    return any(
        tok in _FORBIDDEN_ALLOWLIST_METADATA_TOKENS for tok in (*camel_tokens, *simple_tokens)
    )


def _has_date_or_year_leak(text: str) -> bool:
    """Detect absolute calendar dates, years (including letter-glued), month-days, or epochs."""
    camel_split = _CAMEL_OR_DIGIT_BOUNDARY_RE.sub(r"\1\3\5\7_\2\4\6\8", text)
    return any(
        pat.search(text) is not None or pat.search(camel_split) is not None
        for pat in _DATE_OR_YEAR_LEAK_RES
    )


def _is_numeric_date_or_epoch_leak(num_dec: Decimal) -> bool:
    """Detect YYYYMMDD integers, 4-digit years, or unix epochs (s/ms/us/ns) in strict mode."""
    if num_dec == num_dec.to_integral_value():
        iv = int(num_dec)
        if 1900 <= iv <= 2099:
            return True
        if 19000101 <= iv <= 20991231:
            mm = (iv // 100) % 100
            dd = iv % 100
            if 1 <= mm <= 12 and 1 <= dd <= 31:
                return True
    for lo_str, hi_str in (
        ("1500000000", "2100000000"),
        ("1500000000000", "2100000000000"),
        ("1500000000000000", "2100000000000000"),
        ("1500000000000000000", "2100000000000000000"),
    ):
        if Decimal(lo_str) <= num_dec <= Decimal(hi_str):
            return True
    return False


def _contains_symbol_token(text: str, symbol: str) -> bool:
    """Token-boundary symbol leak check (fixes single-letter false positives like T in TECH)."""
    sym = symbol.strip().upper()
    if not sym:
        return False
    upper = text.strip().upper()
    if upper == sym:
        return True
    camel_split = _CAMEL_OR_DIGIT_BOUNDARY_RE.sub(r"\1\3\5\7_\2\4\6\8", text.strip()).upper()
    tokens = [t for t in re.split(r"[^A-Z0-9.-]+", upper) if t]
    if sym in tokens:
        return True
    camel_tokens = [t for t in re.split(r"[^A-Z0-9.-]+", camel_split) if t]
    if sym in camel_tokens:
        return True
    if len(sym) >= 2:
        sub_tokens = [t for t in re.split(r"[^A-Z0-9]+", camel_split) if t]
        if sym in sub_tokens:
            return True
    return False


def _validate_strict_scalar_value(
    value: Any,
    *,
    key: str,
    path: str,
    extra_tokens: frozenset[str] = frozenset(),
    allowed_value_enums: Mapping[str, frozenset[str]] | None = None,
    forbid_dates: bool = True,
    fit_window: bool = False,
    forbidden_symbol: str | None = None,
) -> Any:
    """Enforce flat finite scalar / closed enum value with label, date, & FIT ticker screening."""
    enum_vocab = allowed_value_enums.get(key) if allowed_value_enums is not None else None
    if enum_vocab is not None and not isinstance(value, str):
        raise BlindAuditError(
            f"Non-string value type {type(value).__name__} at {path} rejected for closed enum "
            f"key {key!r}"
        )

    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)):
        num_dec = _to_finite_decimal(
            value, field_name=path, exc_cls=BlindAuditError, max_sig_digits=50
        )
        if (forbid_dates or fit_window) and _is_numeric_date_or_epoch_leak(num_dec):
            raise BlindAuditError(
                f"Date/year/epoch-like numeric value at {path} rejected in strict blind audit"
            )
        return value
    if isinstance(value, str):
        nfkc = unicodedata.normalize("NFKC", value).strip()
        if (
            not nfkc
            or not nfkc.isascii()
            or _has_prohibited_unicode(nfkc)
            or not _SCALAR_ENUM_STR_RE.fullmatch(nfkc)
        ):
            raise BlindAuditError(
                f"Free-text or non-enum string at {path} rejected under strict_scalar_allowlist"
            )
        _scan_string_for_label_smuggling(nfkc, path=path, extra=extra_tokens)
        if _is_forbidden_audit_value(nfkc, extra_tokens):
            raise BlindAuditError(
                f"Value-level label/outcome/verdict token at {path} rejected under "
                "strict_scalar_allowlist"
            )
        if forbid_dates and _has_date_or_year_leak(nfkc):
            raise BlindAuditError(
                f"Date/year/timestamp-like value at {path} rejected under strict_scalar_allowlist"
            )
        if (
            fit_window
            and forbidden_symbol is not None
            and _contains_symbol_token(nfkc, forbidden_symbol)
        ):
            raise BlindAuditError(f"FIT-mode memorization leak: signal symbol detected at {path}")
        if enum_vocab is not None:
            if nfkc not in enum_vocab:
                raise BlindAuditError(
                    f"Value at {path} is not in closed enum vocabulary for key {key!r}"
                )
            return nfkc
        if fit_window and _SYMBOL_RE.fullmatch(nfkc):
            raise BlindAuditError(
                f"FIT-mode ticker-like value rejected for non-enum key {key!r} at {path}"
            )
        return nfkc
    raise BlindAuditError(
        f"Non-scalar value type {type(value).__name__} at {path} rejected under "
        "strict_scalar_allowlist"
    )


def _strip_blind_recursive(
    obj: Any,
    *,
    path: str,
    extra_tokens: frozenset[str],
    allowed_keys: frozenset[str] | None,
    strict_scalar_allowlist: bool,
    allowed_value_enums: Mapping[str, frozenset[str]] | None,
    forbid_dates: bool,
    fit_window: bool,
    forbidden_symbol: str | None,
    active_ids: set[int],
    depth: int,
) -> Any:
    if depth > _MAX_RECURSION_DEPTH:
        raise BlindAuditError(f"Blind audit recursion depth exceeded ({_MAX_RECURSION_DEPTH})")
    if isinstance(obj, KvDecisionCardPayload):
        raise BlindAuditError(
            "KvDecisionCardPayload refused in prepare_blind_audit_payload; "
            "blind-strip raw feature dicts BEFORE serializing KV cards"
        )
    if isinstance(obj, BaseModel):
        obj = obj.model_dump(mode="python")
    if isinstance(obj, Mapping):
        oid = id(obj)
        if oid in active_ids:
            raise BlindAuditError(f"Cyclic mapping detected at {path}")
        active_ids.add(oid)
        try:
            sanitized: dict[str, Any] = {}
            for raw_k, raw_v in obj.items():
                if not isinstance(raw_k, str):
                    raise BlindAuditError(
                        f"Non-string mapping key {raw_k!r} at {path} forbidden in blind audit"
                    )
                child_path = f"{path}.{raw_k}"
                if _is_forbidden_audit_key(raw_k, extra_tokens):
                    continue
                # Allowlist is enforced fail-closed at every depth when provided.
                if allowed_keys is not None and raw_k not in allowed_keys:
                    continue
                if strict_scalar_allowlist:
                    # R4-P2-1: In strict mode, fail closed on non-scalar/pair values for
                    # allowlisted keys instead of silently dropping (avoids presence channel).
                    clean_scalar = _validate_strict_scalar_value(
                        raw_v,
                        key=raw_k,
                        path=child_path,
                        extra_tokens=extra_tokens,
                        allowed_value_enums=allowed_value_enums,
                        forbid_dates=forbid_dates,
                        fit_window=fit_window,
                        forbidden_symbol=forbidden_symbol,
                    )
                    sanitized[raw_k] = clean_scalar
                else:
                    if isinstance(raw_v, Mapping) and _is_forbidden_pair_mapping(
                        raw_v, extra_tokens
                    ):
                        continue
                    if _is_forbidden_positional_pair(raw_v, extra_tokens):
                        continue
                    sanitized[raw_k] = _strip_blind_recursive(
                        raw_v,
                        path=child_path,
                        extra_tokens=extra_tokens,
                        allowed_keys=allowed_keys,
                        strict_scalar_allowlist=False,
                        allowed_value_enums=allowed_value_enums,
                        forbid_dates=forbid_dates,
                        fit_window=fit_window,
                        forbidden_symbol=forbidden_symbol,
                        active_ids=active_ids,
                        depth=depth + 1,
                    )
            return sanitized
        finally:
            active_ids.remove(oid)
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in active_ids:
            raise BlindAuditError(f"Cyclic sequence detected at {path}")
        active_ids.add(oid)
        try:
            out_list: list[Any] = []
            for idx, item in enumerate(obj):
                item_path = f"{path}[{idx}]"
                if isinstance(item, Mapping) and _is_forbidden_pair_mapping(item, extra_tokens):
                    continue
                if _is_forbidden_positional_pair(item, extra_tokens):
                    continue
                out_list.append(
                    _strip_blind_recursive(
                        item,
                        path=item_path,
                        extra_tokens=extra_tokens,
                        allowed_keys=allowed_keys,
                        strict_scalar_allowlist=False,
                        allowed_value_enums=allowed_value_enums,
                        forbid_dates=forbid_dates,
                        fit_window=fit_window,
                        forbidden_symbol=forbidden_symbol,
                        active_ids=active_ids,
                        depth=depth + 1,
                    )
                )
            return out_list
        finally:
            active_ids.remove(oid)
    if isinstance(obj, str):
        _scan_string_for_label_smuggling(obj, path=path, extra=extra_tokens)
        return obj
    if isinstance(obj, float) and not math.isfinite(obj):
        raise BlindAuditError(f"Non-finite float at {path} forbidden in blind audit")
    if isinstance(obj, Decimal) and not obj.is_finite():
        raise BlindAuditError(f"Non-finite Decimal at {path} forbidden in blind audit")
    return obj


_INDEPENDENT_FORBIDDEN_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:^|[^a-z])(?:answers?|labels?|expected|ground[_ -]?truth|verdicts?|p&?n?l|"
    r"outcomes?|targets?|oracles?|gold|solutions?|y[_ -]?true|is[_ -]?correct|y|wins?|"
    r"loss(?:es)?|mfe|mae|fwd|exit[_ -]?price|next[_ -]?day|"
    r"profit[_ -]?loss|(?:forward|fwd|future|realized)[_ -]?(?:returns?|ret|bps))(?:[^a-z]|$)"
)


def _independent_post_strip_scan(obj: Any, *, path: str = "$", depth: int = 0) -> None:
    """Independent regex + ASCII + value-smuggling post-strip check."""
    if depth > _MAX_RECURSION_DEPTH:
        raise BlindAuditError("Blind audit verification depth exceeded")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str) or not unicodedata.normalize("NFKC", k).isascii():
                raise BlindAuditError(f"Invalid key {k!r} survived blind strip at {path}")
            if _INDEPENDENT_FORBIDDEN_KEY_RE.search(k):
                raise BlindAuditError(f"Forbidden key {k!r} survived blind strip at {path}.{k}")
            _independent_post_strip_scan(v, path=f"{path}.{k}", depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _independent_post_strip_scan(item, path=f"{path}[{idx}]", depth=depth + 1)
    elif isinstance(obj, str):
        _scan_string_for_label_smuggling(obj, path=path, extra=frozenset())


class BlindAuditPayload(BaseModel):
    """Zero-leak blind-audit payload (stores zero stripped names, values, OR cardinality counts)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.blind-audit-payload.v1"] = "tier0.blind-audit-payload.v1"
    blind_verified: Literal[True] = True
    allowlist_enforced: bool = False
    strict_scalar_allowlist: bool = False
    sanitized_payload: dict[str, Any]
    sanitized_payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    blind_audit_provenance_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_blind_payload(self) -> Self:
        verify_blind_audit_payload(
            self,
            require_strict_scalar=self.strict_scalar_allowlist,
        )
        return self


def verify_blind_audit_payload(
    payload: BlindAuditPayload,
    *,
    required_allowlist: frozenset[str] | None = None,
    require_strict_scalar: bool = False,
    allowed_value_enums: Mapping[str, frozenset[str]] | None = None,
    forbid_dates: bool = True,
    fit_window: bool = False,
    forbidden_symbol: str | None = None,
) -> bool:
    """Re-verify sanitized payload hashes, allowlist/enum/scalar locks, and zero-leakage scan."""
    if not isinstance(payload, BlindAuditPayload) or payload.blind_verified is not True:
        raise BlindAuditError("Invalid BlindAuditPayload")
    if payload.schema_version != "tier0.blind-audit-payload.v1":
        raise BlindAuditError("Invalid BlindAuditPayload.schema_version")
    if (
        type(payload.allowlist_enforced) is not bool
        or type(payload.strict_scalar_allowlist) is not bool
        or type(require_strict_scalar) is not bool
        or type(forbid_dates) is not bool
        or type(fit_window) is not bool
    ):
        raise BlindAuditError("BlindAuditPayload flags must be strict bools")
    if required_allowlist is not None:
        if not payload.allowlist_enforced:
            raise BlindAuditError("BlindAuditPayload missing required allowlist enforcement")
        for k in payload.sanitized_payload:
            if k not in required_allowlist:
                raise BlindAuditError(f"Key {k!r} outside required blind-audit allowlist")
    if require_strict_scalar:
        if not payload.strict_scalar_allowlist:
            raise BlindAuditError("BlindAuditPayload missing strict_scalar_allowlist enforcement")
        for k, v in payload.sanitized_payload.items():
            _validate_strict_scalar_value(
                v,
                key=k,
                path=f"$.{k}",
                allowed_value_enums=allowed_value_enums,
                forbid_dates=forbid_dates,
                fit_window=fit_window,
                forbidden_symbol=forbidden_symbol,
            )

    _independent_post_strip_scan(payload.sanitized_payload)
    recomp_sanitized_sha = canonical_sha256(payload.sanitized_payload)
    if not _safe_compare_digest(payload.sanitized_payload_sha256, recomp_sanitized_sha):
        raise BlindAuditError("BlindAuditPayload sanitized_payload_sha256 mismatch")
    recomp_prov_sha = canonical_sha256(
        {
            "schema_version": payload.schema_version,
            "blind_verified": True,
            "allowlist_enforced": payload.allowlist_enforced,
            "strict_scalar_allowlist": payload.strict_scalar_allowlist,
            "sanitized_payload_sha256": recomp_sanitized_sha,
        }
    )
    if not _safe_compare_digest(payload.blind_audit_provenance_sha256, recomp_prov_sha):
        raise BlindAuditError("BlindAuditPayload blind_audit_provenance_sha256 mismatch")
    return True


def prepare_blind_audit_payload(
    card: Mapping[str, Any] | BaseModel,
    *,
    extra_forbidden_keys: Iterable[str] = (),
    allowed_feature_keys: Iterable[str] | None = None,
    strict_scalar_allowlist: bool = False,
    allowed_value_enums: Mapping[str, frozenset[str]] | None = None,
    forbid_dates: bool = True,
    fit_window: bool = False,
    forbidden_symbol: str | None = None,
) -> BlindAuditPayload:
    """Recursively strip all answer/label/target/ground-truth/verdict/pnl/outcome keys.

    Stores ZERO stripped key names, values, OR drop counts (eliminating asymmetric
    presence/cardinality side channels such as closed-trade ``exit_price``/``mfe_bps`` keys).
    In standalone denylist mode, conservative tokens (e.g. ``future``, ``exit``, ``y``) fail
    closed and may strip benign feature names such as ``futures_basis`` or ``y_axis``; prefer
    explicit ``allowed_feature_keys`` + ``strict_scalar_allowlist=True`` on decision cards.
    """
    if (
        type(strict_scalar_allowlist) is not bool
        or type(forbid_dates) is not bool
        or type(fit_window) is not bool
    ):
        raise BlindAuditError("Boolean flags on prepare_blind_audit_payload must be strict bools")
    if strict_scalar_allowlist and allowed_feature_keys is None:
        raise BlindAuditError("strict_scalar_allowlist=True requires explicit allowed_feature_keys")
    if isinstance(card, KvDecisionCardPayload):
        raise BlindAuditError(
            "KvDecisionCardPayload refused in prepare_blind_audit_payload; "
            "blind-strip raw feature dicts BEFORE serializing KV cards"
        )
    if isinstance(card, BaseModel):
        source: Any = card.model_dump(mode="python")
    elif isinstance(card, Mapping):
        source = card
    else:
        raise BlindAuditError(f"card must be a mapping or BaseModel, got {type(card).__name__}")

    if isinstance(extra_forbidden_keys, (str, bytes)):
        raise BlindAuditError("extra_forbidden_keys must be an iterable of key names, not str")
    extra_norm: set[str] = set()
    for raw_extra in extra_forbidden_keys:
        if not isinstance(raw_extra, str) or not raw_extra.strip():
            raise BlindAuditError(f"Invalid extra_forbidden_keys entry: {raw_extra!r}")
        c_norm, _, s_norm, _, _ = _normalize_audit_key_strict(raw_extra)
        if c_norm:
            extra_norm.add(c_norm)
        if s_norm:
            extra_norm.add(s_norm)
    extra_frozen = frozenset(extra_norm)

    allowed_frozen: frozenset[str] | None = None
    if allowed_feature_keys is not None:
        if isinstance(allowed_feature_keys, (str, bytes)):
            raise BlindAuditError("allowed_feature_keys must be an iterable of key names, not str")
        allowed_set: set[str] = set()
        for raw_ok in allowed_feature_keys:
            if not isinstance(raw_ok, str) or not raw_ok.strip():
                raise BlindAuditError(f"Invalid allowed_feature_keys entry: {raw_ok!r}")
            if _is_forbidden_audit_key(raw_ok, extra_frozen) or (
                strict_scalar_allowlist and _is_forbidden_allowlist_metadata_key(raw_ok)
            ):
                raise BlindAuditError(
                    f"Forbidden audit key {raw_ok!r} cannot be placed in allowed_feature_keys"
                )
            allowed_set.add(raw_ok)
        allowed_frozen = frozenset(allowed_set)

    sanitized = _strip_blind_recursive(
        source,
        path="$",
        extra_tokens=extra_frozen,
        allowed_keys=allowed_frozen,
        strict_scalar_allowlist=strict_scalar_allowlist,
        allowed_value_enums=allowed_value_enums,
        forbid_dates=forbid_dates,
        fit_window=fit_window,
        forbidden_symbol=forbidden_symbol,
        active_ids=set(),
        depth=0,
    )
    if not isinstance(sanitized, dict):
        raise BlindAuditError("Sanitized blind payload must be a top-level mapping")
    _independent_post_strip_scan(sanitized)

    try:
        sanitized_sha = canonical_sha256(sanitized)
    except TypeError as err:
        raise BlindAuditError(f"Unsupported value type in blind audit payload: {err}") from err
    allowlist_enforced = allowed_frozen is not None
    provenance_sha = canonical_sha256(
        {
            "schema_version": "tier0.blind-audit-payload.v1",
            "blind_verified": True,
            "allowlist_enforced": allowlist_enforced,
            "strict_scalar_allowlist": strict_scalar_allowlist,
            "sanitized_payload_sha256": sanitized_sha,
        }
    )
    return BlindAuditPayload(
        allowlist_enforced=allowlist_enforced,
        strict_scalar_allowlist=strict_scalar_allowlist,
        sanitized_payload=sanitized,
        sanitized_payload_sha256=sanitized_sha,
        blind_audit_provenance_sha256=provenance_sha,
    )


class MetricVerificationItem(BaseModel):
    """Single deterministic Decimal arithmetic check against a judge card metric."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric_name: Literal["net_bps", "spread_bps", "risk_reward_r", "pct_change"]
    claimed: Decimal
    recomputed: Decimal
    abs_diff: Decimal
    tolerance: Decimal
    passed: bool


class DeterministicMathAudit(BaseModel):
    """Deterministic Decimal audit receipt over card financial ratios and deltas."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.deterministic-card-math.v1"] = "tier0.deterministic-card-math.v1"
    passed: Literal[True] = True
    checks: tuple[MetricVerificationItem, ...]
    audit_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _normalize_card_math_keys(card: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize card keys case-insensitively (camelCase/UPPER -> snake_case); forbid collisions."""
    out: dict[str, Any] = {}
    for raw_k, raw_v in card.items():
        if not isinstance(raw_k, str) or not raw_k.strip():
            raise DeterministicMathMismatchError(f"Card key must be non-empty str, got {raw_k!r}")
        nfkc = unicodedata.normalize("NFKC", raw_k).strip()
        if not nfkc.isascii() or _has_prohibited_unicode(nfkc):
            raise DeterministicMathMismatchError(f"Illegal non-ASCII/control card key: {raw_k!r}")
        snake = _CAMEL_OR_DIGIT_BOUNDARY_RE.sub(r"\1\3\5\7_\2\4\6\8", nfkc)
        norm = _KEY_SEP_RE.sub("_", snake.lower()).strip("_")
        if norm == "r_multiple":
            norm = "risk_reward_r"
        if norm in out:
            raise DeterministicMathMismatchError(
                f"Conflicting duplicate normalized card key {norm!r} (from {raw_k!r})"
            )
        out[norm] = raw_v
    return out


def _resolve_trade_side(card: Mapping[str, Any]) -> TradeDirection | None:
    if "side" in card and "direction" in card:
        s1 = _resolve_trade_side({"side": card["side"]})
        s2 = _resolve_trade_side({"direction": card["direction"]})
        if s1 != s2:
            raise DeterministicMathMismatchError(
                f"Conflicting side={card['side']!r} and direction={card['direction']!r}"
            )
        return s1
    raw = card.get("side") if "side" in card else card.get("direction")
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise DeterministicMathMismatchError(
            f"side/direction must be str, got {type(raw).__name__}"
        )
    upper = raw.strip().upper()
    if upper in {"LONG", "BUY"}:
        return "LONG"
    if upper in {"SHORT", "SELL"}:
        return "SHORT"
    raise DeterministicMathMismatchError(f"Unrecognized trade side/direction: {raw!r}")


def verify_deterministic_card_math(
    card: Mapping[str, Any],
    *,
    tolerance_bps: NumericInput = Decimal("0.01"),
    tolerance_r: NumericInput = Decimal("0.001"),
    tolerance_pct: NumericInput = Decimal("0.01"),
) -> DeterministicMathAudit:
    """Recompute ``net_bps``, ``spread_bps``, ``risk_reward_r``, & ``pct_change`` in Decimal."""
    if not isinstance(card, Mapping):
        raise DeterministicMathMismatchError(f"card must be a mapping, got {type(card).__name__}")

    tol_bps = _to_finite_decimal(
        tolerance_bps, field_name="tolerance_bps", exc_cls=DeterministicMathMismatchError
    )
    tol_r = _to_finite_decimal(
        tolerance_r, field_name="tolerance_r", exc_cls=DeterministicMathMismatchError
    )
    tol_pct = _to_finite_decimal(
        tolerance_pct, field_name="tolerance_pct", exc_cls=DeterministicMathMismatchError
    )
    if not (_ZERO <= tol_bps <= MAX_CARD_MATH_TOLERANCE_BPS):
        raise DeterministicMathMismatchError(
            f"tolerance_bps must lie in [0, {MAX_CARD_MATH_TOLERANCE_BPS}], got {tol_bps}"
        )
    if not (_ZERO <= tol_r <= MAX_CARD_MATH_TOLERANCE_R):
        raise DeterministicMathMismatchError(
            f"tolerance_r must lie in [0, {MAX_CARD_MATH_TOLERANCE_R}], got {tol_r}"
        )
    if not (_ZERO <= tol_pct <= MAX_CARD_MATH_TOLERANCE_PCT):
        raise DeterministicMathMismatchError(
            f"tolerance_pct must lie in [0, {MAX_CARD_MATH_TOLERANCE_PCT}], got {tol_pct}"
        )

    norm_card = _normalize_card_math_keys(card)
    side = _resolve_trade_side(norm_card)
    checks: list[MetricVerificationItem] = []

    with localcontext(_DEC_CTX):
        if "net_bps" in norm_card:
            claimed_net = _to_finite_decimal(
                norm_card["net_bps"],
                field_name="net_bps",
                exc_cls=DeterministicMathMismatchError,
            )
            has_cost = "cost_bps" in norm_card
            has_components = "fee_bps" in norm_card or "slippage_bps" in norm_card
            cost_bps = _ZERO
            if has_cost:
                cost_bps = _to_finite_decimal(
                    norm_card["cost_bps"],
                    field_name="cost_bps",
                    exc_cls=DeterministicMathMismatchError,
                )
            if has_components:
                fee = _to_finite_decimal(
                    norm_card.get("fee_bps", _ZERO),
                    field_name="fee_bps",
                    exc_cls=DeterministicMathMismatchError,
                )
                slip = _to_finite_decimal(
                    norm_card.get("slippage_bps", _ZERO),
                    field_name="slippage_bps",
                    exc_cls=DeterministicMathMismatchError,
                )
                if fee < _ZERO or slip < _ZERO:
                    raise DeterministicMathMismatchError("fee_bps and slippage_bps must be >= 0")
                comp_cost = fee + slip
                if has_cost and abs(cost_bps - comp_cost) > tol_bps:
                    raise DeterministicMathMismatchError(
                        f"cost_bps ({cost_bps}) disagrees with fee_bps + slippage_bps ({comp_cost})"
                    )
                if not has_cost:
                    cost_bps = comp_cost
            if cost_bps < _ZERO:
                raise DeterministicMathMismatchError(f"cost_bps must be >= 0, got {cost_bps}")

            recomputed_candidates: list[Decimal] = []
            if "gross_bps" in norm_card:
                gross = _to_finite_decimal(
                    norm_card["gross_bps"],
                    field_name="gross_bps",
                    exc_cls=DeterministicMathMismatchError,
                )
                recomputed_candidates.append(gross - cost_bps)
            if "entry_price" in norm_card and "exit_price" in norm_card:
                if side is None:
                    raise DeterministicMathMismatchError(
                        "entry_price/exit_price net_bps check requires explicit side/direction"
                    )
                entry = _to_finite_decimal(
                    norm_card["entry_price"],
                    field_name="entry_price",
                    exc_cls=DeterministicMathMismatchError,
                )
                exit_px = _to_finite_decimal(
                    norm_card["exit_price"],
                    field_name="exit_price",
                    exc_cls=DeterministicMathMismatchError,
                )
                if entry <= _ZERO or exit_px <= _ZERO:
                    raise DeterministicMathMismatchError("entry_price and exit_price must be > 0")
                raw_ret_bps = (
                    ((exit_px - entry) / entry) * _BPS_SCALE
                    if side == "LONG"
                    else ((entry - exit_px) / entry) * _BPS_SCALE
                )
                recomputed_candidates.append(raw_ret_bps - cost_bps)

            if not recomputed_candidates:
                raise DeterministicMathMismatchError(
                    "net_bps present without required gross_bps or (entry_price, exit_price, side)"
                )
            for cand in recomputed_candidates:
                diff = abs(claimed_net - cand)
                if diff > tol_bps:
                    raise DeterministicMathMismatchError(
                        f"net_bps arithmetic mismatch: claimed={claimed_net}, "
                        f"recomputed={cand}, diff={diff} > tol={tol_bps}"
                    )
            recomp_net = recomputed_candidates[0]
            checks.append(
                MetricVerificationItem(
                    metric_name="net_bps",
                    claimed=claimed_net,
                    recomputed=recomp_net,
                    abs_diff=abs(claimed_net - recomp_net),
                    tolerance=tol_bps,
                    passed=True,
                )
            )

        if "spread_bps" in norm_card:
            claimed_spread = _to_finite_decimal(
                norm_card["spread_bps"],
                field_name="spread_bps",
                exc_cls=DeterministicMathMismatchError,
            )
            if "bid" not in norm_card or "ask" not in norm_card:
                raise DeterministicMathMismatchError(
                    "spread_bps present without required bid and ask quotes"
                )
            bid = _to_finite_decimal(
                norm_card["bid"], field_name="bid", exc_cls=DeterministicMathMismatchError
            )
            ask = _to_finite_decimal(
                norm_card["ask"], field_name="ask", exc_cls=DeterministicMathMismatchError
            )
            if bid <= _ZERO or ask <= _ZERO or ask < bid:
                raise DeterministicMathMismatchError(
                    f"Invalid or crossed NBBO quotes for spread_bps: bid={bid}, ask={ask}"
                )
            mid = (bid + ask) / _TWO
            recomp_spread = ((ask - bid) / mid) * _BPS_SCALE
            diff = abs(claimed_spread - recomp_spread)
            if diff > tol_bps:
                raise DeterministicMathMismatchError(
                    f"spread_bps arithmetic mismatch: claimed={claimed_spread}, "
                    f"recomputed={recomp_spread}, diff={diff} > tol={tol_bps}"
                )
            checks.append(
                MetricVerificationItem(
                    metric_name="spread_bps",
                    claimed=claimed_spread,
                    recomputed=recomp_spread,
                    abs_diff=diff,
                    tolerance=tol_bps,
                    passed=True,
                )
            )

        if "risk_reward_r" in norm_card:
            claimed_rr = _to_finite_decimal(
                norm_card["risk_reward_r"],
                field_name="risk_reward_r",
                exc_cls=DeterministicMathMismatchError,
            )
            present_reward_keys = [
                k for k in ("take_profit_price", "reward_price", "profit_price") if k in norm_card
            ]
            if (
                "entry_price" not in norm_card
                or "stop_price" not in norm_card
                or not present_reward_keys
            ):
                raise DeterministicMathMismatchError(
                    "risk_reward_r requires entry_price, stop_price, and "
                    "take_profit_price/reward_price/profit_price"
                )
            entry = _to_finite_decimal(
                norm_card["entry_price"],
                field_name="entry_price",
                exc_cls=DeterministicMathMismatchError,
            )
            stop = _to_finite_decimal(
                norm_card["stop_price"],
                field_name="stop_price",
                exc_cls=DeterministicMathMismatchError,
            )
            if entry <= _ZERO or stop <= _ZERO:
                raise DeterministicMathMismatchError("entry_price and stop_price must be > 0")
            recomp_rr_list: list[Decimal] = []
            for reward_key in present_reward_keys:
                reward_px = _to_finite_decimal(
                    norm_card[reward_key],
                    field_name=reward_key,
                    exc_cls=DeterministicMathMismatchError,
                )
                if reward_px <= _ZERO:
                    raise DeterministicMathMismatchError(f"{reward_key} must be > 0")
                if side == "LONG":
                    risk_dist = entry - stop
                    reward_dist = reward_px - entry
                elif side == "SHORT":
                    risk_dist = stop - entry
                    reward_dist = entry - reward_px
                else:
                    if stop < entry < reward_px:
                        risk_dist = entry - stop
                        reward_dist = reward_px - entry
                    elif reward_px < entry < stop:
                        risk_dist = stop - entry
                        reward_dist = entry - reward_px
                    else:
                        raise DeterministicMathMismatchError(
                            f"Inverted or degenerate stop/reward geometry: "
                            f"entry={entry}, stop={stop}, {reward_key}={reward_px}"
                        )
                if risk_dist <= _ZERO or reward_dist <= _ZERO:
                    raise DeterministicMathMismatchError(
                        f"Invalid {side or 'inferred'} risk/reward distances: "
                        f"risk={risk_dist}, reward={reward_dist}"
                    )
                cand_rr = reward_dist / risk_dist
                if abs(claimed_rr - cand_rr) > tol_r:
                    raise DeterministicMathMismatchError(
                        f"risk_reward_r arithmetic mismatch ({reward_key}): claimed={claimed_rr}, "
                        f"recomputed={cand_rr}, diff={abs(claimed_rr - cand_rr)} > tol={tol_r}"
                    )
                recomp_rr_list.append(cand_rr)
            recomp_rr = recomp_rr_list[0]
            checks.append(
                MetricVerificationItem(
                    metric_name="risk_reward_r",
                    claimed=claimed_rr,
                    recomputed=recomp_rr,
                    abs_diff=abs(claimed_rr - recomp_rr),
                    tolerance=tol_r,
                    passed=True,
                )
            )

        if "pct_change" in norm_card:
            claimed_pct = _to_finite_decimal(
                norm_card["pct_change"],
                field_name="pct_change",
                exc_cls=DeterministicMathMismatchError,
            )
            pair_keys = (
                ("initial_value", "final_value"),
                ("base_price", "current_price"),
                ("open_price", "close_price"),
                ("prev_price", "price"),
            )
            matched_pairs = [
                (k0, k1) for k0, k1 in pair_keys if k0 in norm_card and k1 in norm_card
            ]
            if not matched_pairs:
                raise DeterministicMathMismatchError(
                    "pct_change requires (initial_value, final_value), "
                    "(base_price, current_price), (open_price, close_price), or (prev_price, price)"
                )
            recomp_pct_list: list[Decimal] = []
            for k0, k1 in matched_pairs:
                init_val = _to_finite_decimal(
                    norm_card[k0],
                    field_name=k0,
                    exc_cls=DeterministicMathMismatchError,
                )
                final_val = _to_finite_decimal(
                    norm_card[k1],
                    field_name=k1,
                    exc_cls=DeterministicMathMismatchError,
                )
                if init_val <= _ZERO:
                    raise DeterministicMathMismatchError(
                        f"{k0} must be strictly > 0 for pct_change, got {init_val}"
                    )
                cand_pct = ((final_val - init_val) / init_val) * _HUNDRED
                if abs(claimed_pct - cand_pct) > tol_pct:
                    raise DeterministicMathMismatchError(
                        f"pct_change arithmetic mismatch ({k0}/{k1}): claimed={claimed_pct}, "
                        f"recomputed={cand_pct}, diff={abs(claimed_pct - cand_pct)} > tol={tol_pct}"
                    )
                recomp_pct_list.append(cand_pct)
            recomp_pct = recomp_pct_list[0]
            checks.append(
                MetricVerificationItem(
                    metric_name="pct_change",
                    claimed=claimed_pct,
                    recomputed=recomp_pct,
                    abs_diff=abs(claimed_pct - recomp_pct),
                    tolerance=tol_pct,
                    passed=True,
                )
            )

    if not checks:
        raise DeterministicMathMismatchError(
            "No verifiable financial metrics (net_bps, spread_bps, risk_reward_r, pct_change) "
            "found in card"
        )

    audit_sha = canonical_sha256(
        {
            "schema_version": "tier0.deterministic-card-math.v1",
            "passed": True,
            "checks": checks,
        }
    )
    return DeterministicMathAudit(checks=tuple(checks), audit_sha256=audit_sha)


# ---------------------------------------------------------------------------
# Pillar 4: Official-Org & Weight-Integrity Firewall (arXiv:2610.04985 + ADR-0048)
# ---------------------------------------------------------------------------


class TdmFirewallReceipt(BaseModel):
    """Verified TDM source-origin receipt under ADR-0048 official-org & blocklist firewall."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.tdm-firewall-receipt.v1"] = "tier0.tdm-firewall-receipt.v1"
    admitted: Literal[True] = True
    source_kind: FirewallSourceKind
    canonical_url: str = Field(min_length=1)
    host: str = Field(min_length=1)
    org: str = Field(min_length=1)
    repo: str = Field(min_length=1)
    official_jev_org: Literal["github.com/typesafe-ai"] = OFFICIAL_JEV_ORG
    firewall_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _parse_and_normalize_repo_ref(raw_source: str) -> tuple[str, str, str]:
    """Parse an HTTPS GitHub repo URL fail-closed into (host, org, repo) with blocklist checks."""
    if not isinstance(raw_source, str):
        raise FirewallViolationError(
            f"TDM source reference must be str, got {type(raw_source).__name__}"
        )
    cleaned = raw_source.strip()
    if not cleaned:
        raise FirewallViolationError("TDM source reference must be non-empty")
    if (
        _has_prohibited_unicode(cleaned)
        or not cleaned.isascii()
        or any(ch.isspace() for ch in cleaned)
        or "\\" in cleaned
    ):
        raise FirewallViolationError(
            f"TDM source reference has illegal whitespace/backslash/non-ASCII chars: {raw_source!r}"
        )

    scp_match = re.fullmatch(r"git@([A-Za-z0-9.-]+):(.+)", cleaned, flags=re.IGNORECASE)
    has_explicit_https = False
    if scp_match is not None:
        host = scp_match.group(1).lower().rstrip(".")
        raw_path = scp_match.group(2)
        scheme = "ssh"
    elif "://" in cleaned:
        parsed = urlsplit(cleaned)
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise FirewallViolationError(
                f"Userinfo '@' spoofing prohibited in TDM source URL: {raw_source!r}"
            )
        try:
            port = parsed.port
        except ValueError as err:
            raise FirewallViolationError(
                f"Malformed port in TDM source URL: {raw_source!r}"
            ) from err
        if port is not None:
            raise FirewallViolationError(
                f"Explicit port prohibited in TDM source URL: {raw_source!r}"
            )
        if parsed.query or parsed.fragment:
            raise FirewallViolationError(
                f"Query strings and fragments prohibited in TDM source URL: {raw_source!r}"
            )
        scheme = parsed.scheme.lower()
        has_explicit_https = scheme == "https"
        if parsed.hostname is None:
            raise FirewallViolationError(f"Missing hostname in TDM source URL: {raw_source!r}")
        host = parsed.hostname.lower().rstrip(".")
        raw_path = parsed.path
    else:
        parsed = urlsplit(f"https://{cleaned}")
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise FirewallViolationError(
                f"Userinfo '@' spoofing prohibited in TDM source URL: {raw_source!r}"
            )
        try:
            port = parsed.port
        except ValueError as err:
            raise FirewallViolationError(
                f"Malformed port in TDM source URL: {raw_source!r}"
            ) from err
        if port is not None:
            raise FirewallViolationError(
                f"Explicit port prohibited in TDM source URL: {raw_source!r}"
            )
        if parsed.query or parsed.fragment:
            raise FirewallViolationError(
                f"Query strings and fragments prohibited in TDM source URL: {raw_source!r}"
            )
        scheme = "schemeless"
        host = (parsed.hostname or "").lower().rstrip(".")
        raw_path = parsed.path

    if host == BLOCKLISTED_PROXY_DOMAIN or host.endswith(f".{BLOCKLISTED_PROXY_DOMAIN}"):
        raise FirewallViolationError(
            f"Hard-blocked unofficial proxy domain {BLOCKLISTED_PROXY_DOMAIN!r} "
            f"(sole official org is {OFFICIAL_JEV_ORG!r})"
        )

    decoded_path = unquote(raw_path)
    if (
        "%" in decoded_path
        or "\\" in decoded_path
        or ":" in decoded_path
        or _has_prohibited_unicode(decoded_path)
    ):
        raise FirewallViolationError(
            f"Double-encoded or illegal path characters prohibited in TDM source: {raw_source!r}"
        )
    segments = [seg for seg in decoded_path.split("/") if seg]
    if any(seg in {".", ".."} for seg in segments):
        raise FirewallViolationError(
            f"Path traversal segments prohibited in TDM source URL: {raw_source!r}"
        )

    if host != "github.com":
        if scheme == "schemeless" and len(segments) >= 1 and "." not in host:
            bare_org = host.lower()
            bare_repo = segments[0].lower().removesuffix(".git")
            if bare_org == "jev-ai":
                raise FirewallViolationError(
                    f"Hard-blocked unofficial proxy org {BLOCKLISTED_PROXY_ORG!r}; "
                    f"sole official org is {OFFICIAL_JEV_ORG!r}"
                )
            if f"{bare_org}/{bare_repo}" in BANNED_TDM_REPOS:
                raise FirewallViolationError(
                    f"Hard-blocked ADR-0048 banned repo '{bare_org}/{bare_repo}'"
                )
        raise FirewallViolationError(
            f"Unsupported TDM source {raw_source!r}; require full https://github.com/<org>/<repo>"
        )

    if len(segments) < 2:
        raise FirewallViolationError(
            f"GitHub TDM source must specify https://github.com/<org>/<repo>, got {raw_source!r}"
        )

    org = segments[0].lower()
    repo = segments[1].lower()
    if repo.endswith(".git"):
        repo = repo[:-4]
        if repo.endswith(".git"):
            raise FirewallViolationError(
                f"Ambiguous repeated '.git' suffix in repo name: {segments[1]!r}"
            )
    if not _GITHUB_ORG_RE.fullmatch(org):
        raise FirewallViolationError(f"Invalid GitHub org identifier: {org!r}")
    if not _GITHUB_REPO_RE.fullmatch(repo) or set(repo) <= {"."}:
        raise FirewallViolationError(f"Invalid GitHub repo identifier: {repo!r}")

    if org == "jev-ai":
        raise FirewallViolationError(
            f"Hard-blocked unofficial proxy org {BLOCKLISTED_PROXY_ORG!r}; "
            f"sole official org is {OFFICIAL_JEV_ORG!r}"
        )

    repo_slug = f"{org}/{repo}"
    if repo_slug in BANNED_TDM_REPOS:
        raise FirewallViolationError(
            f"Hard-blocked ADR-0048 banned repo {repo_slug!r} "
            "(raw-candle/lagging-RSS bot, quarantined skill pack, or overlapping platform)"
        )

    if not has_explicit_https:
        raise FirewallViolationError(
            f"Explicit HTTPS GitHub URL required (https://github.com/<org>/<repo>), "
            f"got scheme={scheme!r}"
        )

    return host, org, repo


def validate_tdm_source_firewall(
    source_ref: str,
    *,
    source_kind: FirewallSourceKind = "jev_official",
) -> TdmFirewallReceipt:
    """Enforce ADR-0048 official-org & blocklist firewall for Jev/TDM HTTPS sources."""
    if source_kind not in {"jev_official", "local_calibrated_runtime"}:
        raise FirewallViolationError(f"Unsupported source_kind: {source_kind!r}")

    host, org, repo = _parse_and_normalize_repo_ref(source_ref)
    repo_slug = f"{org}/{repo}"

    if source_kind == "jev_official":
        if org != "typesafe-ai":
            raise FirewallViolationError(
                f"Unofficial Jev org 'github.com/{org}' rejected; "
                f"sole official org is {OFFICIAL_JEV_ORG!r}"
            )
    else:
        if org != "typesafe-ai" and repo_slug not in ALLOWED_CALIBRATED_LOCAL_RUNTIME_REPOS:
            raise FirewallViolationError(
                f"Local TDM runtime repo {repo_slug!r} is not an admitted calibration-preserving "
                f"runtime (allowed: {sorted(ALLOWED_CALIBRATED_LOCAL_RUNTIME_REPOS)} or "
                f"{OFFICIAL_JEV_ORG}/*)"
            )

    canonical_url = f"https://{host}/{org}/{repo}"
    receipt_sha = canonical_sha256(
        {
            "schema_version": "tier0.tdm-firewall-receipt.v1",
            "admitted": True,
            "source_kind": source_kind,
            "canonical_url": canonical_url,
            "host": host,
            "org": org,
            "repo": repo,
            "official_jev_org": OFFICIAL_JEV_ORG,
        }
    )
    return TdmFirewallReceipt(
        source_kind=source_kind,
        canonical_url=canonical_url,
        host=host,
        org=org,
        repo=repo,
        firewall_receipt_sha256=receipt_sha,
    )


def verify_tdm_firewall_receipt(receipt: TdmFirewallReceipt) -> bool:
    """Re-verify TdmFirewallReceipt by full content equality against live firewall rules."""
    if not isinstance(receipt, TdmFirewallReceipt) or receipt.admitted is not True:
        raise FirewallViolationError("Invalid TdmFirewallReceipt")
    if receipt.schema_version != "tier0.tdm-firewall-receipt.v1":
        raise FirewallViolationError("Invalid TdmFirewallReceipt.schema_version")
    recomputed = validate_tdm_source_firewall(
        receipt.canonical_url, source_kind=receipt.source_kind
    )
    if recomputed != receipt or not _safe_compare_digest(
        receipt.firewall_receipt_sha256, recomputed.firewall_receipt_sha256
    ):
        raise FirewallViolationError("TdmFirewallReceipt content or SHA-256 mismatch")
    return True


class WeightIntegrityReceipt(BaseModel):
    """Pinned 64-hex lowercase SHA-256 digest receipt for calibration-preserving TDM runtimes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.tdm-weight-integrity.v1"] = "tier0.tdm-weight-integrity.v1"
    verified: Literal[True] = True
    model_id: str = Field(min_length=1)
    runtime_profile: CalibratedRuntimeProfile
    evidence_mode: WeightEvidenceMode
    pinned_registry_verified: bool = False
    expected_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    observed_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    firewall_receipt: TdmFirewallReceipt
    weight_receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _weight_receipt_digest_payload(
    *,
    schema_version: str,
    verified: bool,
    model_id: str,
    runtime_profile: str,
    evidence_mode: str,
    pinned_registry_verified: bool,
    expected_sha256: str,
    observed_sha256: str,
    firewall_receipt_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "verified": verified,
        "model_id": model_id,
        "runtime_profile": runtime_profile,
        "evidence_mode": evidence_mode,
        "pinned_registry_verified": pinned_registry_verified,
        "expected_sha256": expected_sha256,
        "observed_sha256": observed_sha256,
        "firewall_receipt_sha256": firewall_receipt_sha256,
    }


def verify_tdm_weight_integrity(
    *,
    model_id: str,
    runtime_profile: CalibratedRuntimeProfile,
    source_url: str,
    expected_sha256: str,
    artifact_path: Path | str | None = None,
    artifact_bytes: bytes | None = None,
    observed_sha256: str | None = None,
    pinned_digest_registry: Mapping[str, str] | None = None,
    allow_claimed_digest: bool = False,
) -> WeightIntegrityReceipt:
    """Verify pinned 64-hex lowercase SHA-256 weight/runtime digest for calibrated local TDMs."""
    if type(allow_claimed_digest) is not bool:
        raise WeightIntegrityError("allow_claimed_digest must be a strict bool")
    if not isinstance(model_id, str) or not model_id.strip():
        raise WeightIntegrityError("model_id must be a non-empty string")
    if runtime_profile not in {"ollaya", "batch_invariant_kernel"}:
        raise WeightIntegrityError(
            f"Uncalibrated or unsupported TDM runtime_profile {runtime_profile!r}; "
            "ADR-0048 requires 'ollaya' or 'batch_invariant_kernel'"
        )
    cleaned_model = model_id.strip()
    expected_clean = _require_canonical_sha256(expected_sha256, field_name="expected_sha256")
    firewall = validate_tdm_source_firewall(source_url, source_kind="local_calibrated_runtime")

    registry_verified = False
    if pinned_digest_registry is not None:
        if not isinstance(pinned_digest_registry, Mapping):
            raise WeightIntegrityError("pinned_digest_registry must be a mapping")
        if cleaned_model not in pinned_digest_registry:
            raise WeightIntegrityError(
                f"model_id {cleaned_model!r} is absent from pinned_digest_registry"
            )
        pinned_sha = _require_canonical_sha256(
            pinned_digest_registry[cleaned_model],
            field_name=f"pinned_digest_registry[{cleaned_model!r}]",
        )
        if not _safe_compare_digest(expected_clean, pinned_sha):
            raise WeightIntegrityError(
                f"expected_sha256 disagrees with pinned registry digest for {cleaned_model!r}"
            )
        registry_verified = True

    provided_sources = sum(
        1 for item in (observed_sha256, artifact_path, artifact_bytes) if item is not None
    )
    if provided_sources != 1:
        raise WeightIntegrityError(
            "Provide exactly one of artifact_path, artifact_bytes, or observed_sha256"
        )

    evidence_mode: WeightEvidenceMode
    if artifact_path is not None:
        observed_clean = _hash_regular_file_nofollow(
            Path(artifact_path), label="TDM weight/runtime artifact"
        )
        evidence_mode = "artifact_path"
    elif artifact_bytes is not None:
        if not isinstance(artifact_bytes, bytes) or len(artifact_bytes) == 0:
            raise WeightIntegrityError("artifact_bytes must be non-empty bytes")
        observed_clean = hashlib.sha256(artifact_bytes).hexdigest()
        evidence_mode = "artifact_bytes"
    else:
        if not allow_claimed_digest:
            raise WeightIntegrityError(
                "Self-attested observed_sha256 rejected by default; supply artifact_path or "
                "artifact_bytes (or pass allow_claimed_digest=True explicitly)"
            )
        observed_clean = _require_canonical_sha256(observed_sha256, field_name="observed_sha256")
        evidence_mode = "claimed_digest"

    if not _safe_compare_digest(observed_clean, expected_clean):
        raise WeightIntegrityError(
            f"TDM weight/runtime SHA-256 mismatch for {cleaned_model!r}: "
            f"expected {expected_clean}, observed {observed_clean}"
        )

    receipt_sha = canonical_sha256(
        _weight_receipt_digest_payload(
            schema_version="tier0.tdm-weight-integrity.v1",
            verified=True,
            model_id=cleaned_model,
            runtime_profile=runtime_profile,
            evidence_mode=evidence_mode,
            pinned_registry_verified=registry_verified,
            expected_sha256=expected_clean,
            observed_sha256=observed_clean,
            firewall_receipt_sha256=firewall.firewall_receipt_sha256,
        )
    )
    return WeightIntegrityReceipt(
        model_id=cleaned_model,
        runtime_profile=runtime_profile,
        evidence_mode=evidence_mode,
        pinned_registry_verified=registry_verified,
        expected_sha256=expected_clean,
        observed_sha256=observed_clean,
        firewall_receipt=firewall,
        weight_receipt_sha256=receipt_sha,
    )


def verify_weight_integrity_receipt(
    receipt: WeightIntegrityReceipt,
    *,
    pinned_digest_registry: Mapping[str, str] | None = None,
    artifact_path: Path | str | None = None,
    artifact_bytes: bytes | None = None,
    allow_claimed_digest: bool = False,
    require_pinned_registry: bool = False,
) -> bool:
    """Verify WeightIntegrityReceipt invariants, digest, and trusted pinned registry."""
    if not isinstance(receipt, WeightIntegrityReceipt) or receipt.verified is not True:
        raise WeightIntegrityError("Invalid WeightIntegrityReceipt")
    if type(allow_claimed_digest) is not bool or type(require_pinned_registry) is not bool:
        raise WeightIntegrityError(
            "allow_claimed_digest and require_pinned_registry must be strict bools"
        )
    if receipt.schema_version != "tier0.tdm-weight-integrity.v1":
        raise WeightIntegrityError("Invalid WeightIntegrityReceipt.schema_version")
    if receipt.runtime_profile not in {"ollaya", "batch_invariant_kernel"}:
        raise WeightIntegrityError(f"Unsupported runtime_profile: {receipt.runtime_profile!r}")
    if receipt.evidence_mode not in {"artifact_path", "artifact_bytes", "claimed_digest"}:
        raise WeightIntegrityError(f"Unsupported evidence_mode: {receipt.evidence_mode!r}")
    if receipt.evidence_mode == "claimed_digest" and not allow_claimed_digest:
        raise WeightIntegrityError(
            "WeightIntegrityReceipt uses claimed_digest without allow_claimed_digest=True"
        )
    if type(receipt.pinned_registry_verified) is not bool:
        raise WeightIntegrityError("pinned_registry_verified must be strict bool")
    if require_pinned_registry:
        if not receipt.pinned_registry_verified:
            raise WeightIntegrityError(
                "Local calibrated runtime requires pinned_registry_verified=True"
            )
        if pinned_digest_registry is None:
            raise WeightIntegrityError(
                "require_pinned_registry=True requires an explicit trusted pinned_digest_registry"
            )

    verify_tdm_firewall_receipt(receipt.firewall_receipt)
    if receipt.firewall_receipt.source_kind != "local_calibrated_runtime":
        raise WeightIntegrityError("WeightIntegrityReceipt requires local_calibrated_runtime")
    exp = _require_canonical_sha256(receipt.expected_sha256, field_name="expected_sha256")
    obs = _require_canonical_sha256(receipt.observed_sha256, field_name="observed_sha256")
    if not _safe_compare_digest(exp, obs):
        raise WeightIntegrityError("WeightIntegrityReceipt expected_sha256 != observed_sha256")

    if pinned_digest_registry is not None:
        if not isinstance(pinned_digest_registry, Mapping):
            raise WeightIntegrityError("pinned_digest_registry must be a mapping")
        if receipt.model_id not in pinned_digest_registry:
            raise WeightIntegrityError(
                f"model_id {receipt.model_id!r} absent from pinned_digest_registry"
            )
        pinned_sha = _require_canonical_sha256(
            pinned_digest_registry[receipt.model_id], field_name="pinned_digest"
        )
        if not _safe_compare_digest(exp, pinned_sha):
            raise WeightIntegrityError("WeightIntegrityReceipt disagrees with pinned registry")
    if artifact_path is not None:
        live_sha = _hash_regular_file_nofollow(Path(artifact_path), label="TDM weight artifact")
        if not _safe_compare_digest(live_sha, exp):
            raise WeightIntegrityError("Live artifact_path SHA-256 mismatch against receipt")
    if artifact_bytes is not None:
        if not isinstance(artifact_bytes, bytes) or len(artifact_bytes) == 0:
            raise WeightIntegrityError("artifact_bytes must be non-empty bytes")
        live_sha = hashlib.sha256(artifact_bytes).hexdigest()
        if not _safe_compare_digest(live_sha, exp):
            raise WeightIntegrityError("Live artifact_bytes SHA-256 mismatch against receipt")

    expected_receipt_sha = canonical_sha256(
        _weight_receipt_digest_payload(
            schema_version=receipt.schema_version,
            verified=receipt.verified,
            model_id=receipt.model_id,
            runtime_profile=receipt.runtime_profile,
            evidence_mode=receipt.evidence_mode,
            pinned_registry_verified=receipt.pinned_registry_verified,
            expected_sha256=exp,
            observed_sha256=obs,
            firewall_receipt_sha256=receipt.firewall_receipt.firewall_receipt_sha256,
        )
    )
    if not _safe_compare_digest(receipt.weight_receipt_sha256, expected_receipt_sha):
        raise WeightIntegrityError("WeightIntegrityReceipt SHA-256 mismatch")
    return True


# ---------------------------------------------------------------------------
# Pillar 5: Strict-PIT Early-Ignition Meta-Trend Decision-Card Bridge
# ---------------------------------------------------------------------------


class _IdentityPointPredictor:
    """Zero-sklearn-import identity predictor for upstream MAPIE SplitConformalRegressor."""

    def __init__(self) -> None:
        self.n_features_in_ = 1
        self.fitted_ = True

    def __sklearn_is_fitted__(self) -> bool:
        return True

    def fit(self, X: Any, y: Any = None) -> Self:  # noqa: N803
        return self

    def predict(self, X: Any) -> np.ndarray:  # noqa: N803
        return np.asarray(X, dtype=float)[:, 0]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {}

    def set_params(self, **params: Any) -> Self:
        return self


class SplitConformalInterval(BaseModel):
    """Finite-sample (1 - alpha) split-conformal interval with sealed sorted residuals.

    ``interval_sha256`` seals the deterministic mathematical quantities, sorted residuals,
    and PIT calibration window (excluding runtime ``backend``/``mapie_version``), while
    ``JevDecisionReceipt.receipt_sha256`` seals the full model including attestation fields.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.split-conformal-interval.v1"] = (
        "tier0.split-conformal-interval.v1"
    )
    track: TrackName | None = None
    backend: ConformalBackend
    mapie_version: str | None
    mapie_cross_checked: bool
    alpha: Decimal
    target_coverage: Decimal
    n_calibration: int = Field(ge=2)
    order_statistic_rank: int = Field(ge=1)
    point_pred_bps: Decimal
    conformal_quantile_bps: Decimal = Field(ge=_ZERO)
    lower_bps: Decimal
    upper_bps: Decimal
    interval_width_bps: Decimal = Field(ge=_ZERO)
    decision_ts_utc: datetime
    allow_postwall_live: bool = False
    calibration_horizon_seconds: int = Field(ge=0)
    calibration_window_start_utc: datetime
    calibration_window_end_utc: datetime
    calibration_timestamps_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_predictions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_outcomes_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_sorted_residuals_bps: tuple[Decimal, ...]
    calibration_residuals_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    interval_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def _conformal_seal_payload(ci: Mapping[str, Any]) -> dict[str, Any]:
    """Environment-independent canonical digest payload (excludes backend/mapie_version)."""
    return {
        "schema_version": ci["schema_version"],
        "track": ci["track"],
        "alpha": ci["alpha"],
        "target_coverage": ci["target_coverage"],
        "n_calibration": ci["n_calibration"],
        "order_statistic_rank": ci["order_statistic_rank"],
        "point_pred_bps": ci["point_pred_bps"],
        "conformal_quantile_bps": ci["conformal_quantile_bps"],
        "lower_bps": ci["lower_bps"],
        "upper_bps": ci["upper_bps"],
        "interval_width_bps": ci["interval_width_bps"],
        "decision_ts_utc": ci["decision_ts_utc"],
        "allow_postwall_live": ci["allow_postwall_live"],
        "calibration_horizon_seconds": ci["calibration_horizon_seconds"],
        "calibration_window_start_utc": ci["calibration_window_start_utc"],
        "calibration_window_end_utc": ci["calibration_window_end_utc"],
        "calibration_timestamps_sha256": ci["calibration_timestamps_sha256"],
        "calibration_predictions_sha256": ci["calibration_predictions_sha256"],
        "calibration_outcomes_sha256": ci["calibration_outcomes_sha256"],
        "calibration_residuals_sha256": ci["calibration_residuals_sha256"],
    }


def verify_split_conformal_interval(
    ci: SplitConformalInterval,
    *,
    expected_point_pred_bps: Decimal | None = None,
    expected_decision_ts_utc: datetime | None = None,
    expected_allow_postwall_live: bool | None = None,
    expected_track: TrackName | None = None,
    max_alpha: Decimal | None = None,
    min_horizon_seconds: int = 0,
    forbid_zero_quantile: bool = False,
) -> bool:
    """Re-verify finite-sample rank, sealed residuals, quantile, attestation consistency, & PIT."""
    if not isinstance(ci, SplitConformalInterval):
        raise ReceiptVerificationError("Expected SplitConformalInterval")
    if ci.schema_version != "tier0.split-conformal-interval.v1":
        raise ReceiptVerificationError("Invalid SplitConformalInterval.schema_version")
    if type(ci.allow_postwall_live) is not bool or type(ci.mapie_cross_checked) is not bool:
        raise ReceiptVerificationError("SplitConformalInterval boolean fields must be strict bool")
    if type(ci.n_calibration) is not int or type(ci.order_statistic_rank) is not int:
        raise ReceiptVerificationError("SplitConformalInterval counts must be strict ints")
    if type(ci.calibration_horizon_seconds) is not int or (
        ci.calibration_horizon_seconds < min_horizon_seconds
    ):
        raise PitIntegrityError(
            f"calibration_horizon_seconds must be an int >= {min_horizon_seconds}"
        )

    # P1-3: Mutual consistency of MAPIE attestation fields
    is_mapie = ci.backend == "mapie_split_conformal"
    if ci.backend not in {"mapie_split_conformal", "stdlib_exact_split_conformal"}:
        raise ReceiptVerificationError(f"Unsupported conformal backend: {ci.backend!r}")
    if (ci.mapie_cross_checked is not is_mapie) or ((ci.mapie_version is not None) is not is_mapie):
        raise ReceiptVerificationError(
            "Inconsistent MAPIE attestation fields (backend, mapie_version, mapie_cross_checked)"
        )

    if expected_track is not None and ci.track != expected_track:
        raise ReceiptVerificationError(
            f"SplitConformalInterval.track {ci.track!r} != expected {expected_track!r}"
        )

    alpha = _require_open_unit_interval(ci.alpha, field_name="alpha", max_sig_digits=50)
    if max_alpha is not None and alpha > max_alpha:
        raise ReceiptVerificationError(f"SplitConformalInterval alpha={alpha} > cap {max_alpha}")

    # P1-2: Re-verify sorted residuals digest & recompute conformal_quantile_bps directly!
    if len(ci.calibration_sorted_residuals_bps) != ci.n_calibration:
        raise ReceiptVerificationError("calibration_sorted_residuals_bps length != n_calibration")
    prev_res = _ZERO
    for idx, r_val in enumerate(ci.calibration_sorted_residuals_bps):
        r_dec = _to_finite_decimal(
            r_val,
            field_name=f"calibration_sorted_residuals_bps[{idx}]",
            exc_cls=ReceiptVerificationError,
            max_sig_digits=50,
        )
        if r_dec < _ZERO or (idx > 0 and r_dec < prev_res):
            raise ReceiptVerificationError(
                "calibration_sorted_residuals_bps must be sorted non-negative Decimals"
            )
        prev_res = r_dec
    recomp_res_sha = canonical_sha256(ci.calibration_sorted_residuals_bps)
    if not _safe_compare_digest(ci.calibration_residuals_sha256, recomp_res_sha):
        raise ReceiptVerificationError("calibration_residuals_sha256 mismatch")

    with localcontext(_DEC_CTX):
        expected_cov = _ONE - alpha
        if ci.target_coverage != expected_cov:
            raise ReceiptVerificationError("SplitConformalInterval target_coverage != 1 - alpha")
        expected_rank = int(
            (Decimal(ci.n_calibration + 1) * expected_cov).to_integral_value(rounding=ROUND_CEILING)
        )
        if not (1 <= expected_rank <= ci.n_calibration) or ci.order_statistic_rank != expected_rank:
            raise ReceiptVerificationError(
                f"SplitConformalInterval rank mismatch: expected {expected_rank}, "
                f"got {ci.order_statistic_rank}"
            )
        recomp_quantile = ci.calibration_sorted_residuals_bps[expected_rank - 1]
        if ci.conformal_quantile_bps != recomp_quantile:
            raise ReceiptVerificationError(
                f"conformal_quantile_bps mismatch: expected {recomp_quantile}, "
                f"got {ci.conformal_quantile_bps}"
            )
        if forbid_zero_quantile and ci.conformal_quantile_bps <= _ZERO:
            raise ReceiptVerificationError(
                "Degenerate zero conformal quantile rejected (predictions == outcomes)"
            )
        expected_lo = ci.point_pred_bps - ci.conformal_quantile_bps
        expected_hi = ci.point_pred_bps + ci.conformal_quantile_bps
        expected_w = expected_hi - expected_lo
        if (
            ci.conformal_quantile_bps < _ZERO
            or ci.lower_bps != expected_lo
            or ci.upper_bps != expected_hi
            or ci.interval_width_bps != expected_w
        ):
            raise ReceiptVerificationError("SplitConformalInterval geometry mismatch")

    _format_utc_datetime(ci.decision_ts_utc)
    _format_utc_datetime(ci.calibration_window_start_utc)
    _format_utc_datetime(ci.calibration_window_end_utc)
    assert_pit_holdout_seal(ci.decision_ts_utc, allow_postwall_live=ci.allow_postwall_live)
    _assert_window_excludes_sealed_holdout(
        ci.calibration_window_start_utc,
        ci.calibration_window_end_utc,
        allow_postwall_live=ci.allow_postwall_live,
        label="Split-conformal calibration window",
    )
    min_realized_end = ci.calibration_window_start_utc.astimezone(UTC) + timedelta(
        seconds=ci.calibration_horizon_seconds
    )
    if ci.calibration_window_end_utc.astimezone(UTC) < min_realized_end:
        raise PitIntegrityError(
            "calibration_window_end_utc < calibration_window_start_utc + horizon"
        )
    if ci.calibration_window_end_utc.astimezone(UTC) >= ci.decision_ts_utc.astimezone(UTC):
        raise PitIntegrityError(
            "calibration_window_end_utc must strictly precede decision_ts_utc (horizon embargo)"
        )

    if expected_point_pred_bps is not None and ci.point_pred_bps != expected_point_pred_bps:
        raise ReceiptVerificationError("SplitConformalInterval point_pred_bps not bound to net_ev")
    if expected_decision_ts_utc is not None and ci.decision_ts_utc.astimezone(
        UTC
    ) != expected_decision_ts_utc.astimezone(UTC):
        raise ReceiptVerificationError("SplitConformalInterval decision_ts_utc mismatch")
    if (
        expected_allow_postwall_live is not None
        and ci.allow_postwall_live is not expected_allow_postwall_live
    ):
        raise ReceiptVerificationError("SplitConformalInterval allow_postwall_live mismatch")

    expected_sha = canonical_sha256(
        _conformal_seal_payload(
            _extract_model_fields(ci, SplitConformalInterval, exc_cls=ReceiptVerificationError)
        )
    )
    if not _safe_compare_digest(ci.interval_sha256, expected_sha):
        raise ReceiptVerificationError("SplitConformalInterval SHA-256 mismatch")
    return True


def compute_split_conformal_interval(
    *,
    point_pred_bps: NumericInput,
    calibration_predictions_bps: Sequence[NumericInput],
    calibration_outcomes_bps: Sequence[NumericInput],
    calibration_timestamps_utc: Sequence[datetime],
    decision_ts_utc: datetime,
    alpha: NumericInput = Decimal("0.10"),
    calibration_horizon_seconds: int = DEFAULT_CALIBRATION_HORIZON_SECONDS,
    track: TrackName | None = None,
    allow_postwall_live: bool = False,
    allow_zero_quantile: bool = False,
    use_mapie: bool = True,
) -> SplitConformalInterval:
    """Compute finite-sample (1 - alpha) split-conformal interval in bps with mandatory PIT seal.

    Seals the exact order statistic ``X_(ceil((n+1)*(1-alpha)))`` and sorted residuals.
    When ``use_mapie=True`` and ``n > max(1/alpha, 1/(1-alpha))``, lazily runs upstream
    ``mapie.regression.SplitConformalRegressor`` as a cross-check (accepting either exact
    ``X_(k)`` or conservative ``method="higher"`` ``X_(k+1)`` across MAPIE versions, while
    wrapping MAPIE/sklearn errors cleanly into ``JevDecisionEngineError``).
    """
    if type(use_mapie) is not bool or type(allow_zero_quantile) is not bool:
        raise JevDecisionEngineError("use_mapie and allow_zero_quantile must be strict bools")
    if type(allow_postwall_live) is not bool:
        raise PitIntegrityError("allow_postwall_live must be a strict bool")
    if type(calibration_horizon_seconds) is not int or calibration_horizon_seconds < 0:
        raise PitIntegrityError("calibration_horizon_seconds must be a non-negative int")

    point_dec = _to_finite_decimal(point_pred_bps, field_name="point_pred_bps", max_sig_digits=50)
    alpha_dec = _require_open_unit_interval(
        alpha, field_name="alpha", exc_cls=JevDecisionEngineError
    )
    if len(calibration_predictions_bps) != len(calibration_outcomes_bps):
        raise JevDecisionEngineError(
            "calibration_predictions_bps and calibration_outcomes_bps must have equal length"
        )
    n = len(calibration_predictions_bps)
    if n < 2:
        raise JevDecisionEngineError(
            f"Split-conformal requires n >= 2 calibration samples, got {n}"
        )
    if len(calibration_timestamps_utc) != n:
        raise PitIntegrityError(
            "Mandatory calibration_timestamps_utc length must match calibration samples"
        )

    with localcontext(_DEC_CTX):
        coverage_dec = _ONE - alpha_dec
        rank_k = int((Decimal(n + 1) * coverage_dec).to_integral_value(rounding=ROUND_CEILING))
        if not (1 <= rank_k <= n):
            raise JevDecisionEngineError(
                f"Insufficient calibration samples n={n} for split-conformal alpha={alpha_dec} "
                f"(ceil((n+1)*(1-alpha))={rank_k} > n)"
            )
        mapie_domain_ok = (Decimal(n) > (_ONE / alpha_dec)) and (Decimal(n) > (_ONE / coverage_dec))

    _format_utc_datetime(decision_ts_utc)
    assert_pit_holdout_seal(decision_ts_utc, allow_postwall_live=allow_postwall_live)
    decision_utc = decision_ts_utc.astimezone(UTC)
    horizon_delta = timedelta(seconds=calibration_horizon_seconds)

    cal_start_utcs: list[datetime] = []
    cal_realized_utcs: list[datetime] = []
    for idx, cal_ts in enumerate(calibration_timestamps_utc):
        _format_utc_datetime(cal_ts)
        assert_pit_holdout_seal(cal_ts, allow_postwall_live=allow_postwall_live)
        realized_ts = cal_ts.astimezone(UTC) + horizon_delta
        assert_pit_holdout_seal(realized_ts, allow_postwall_live=allow_postwall_live)
        if realized_ts >= decision_utc:
            raise PitIntegrityError(
                f"Embargo/causality leakage in calibration_timestamps_utc[{idx}]: "
                f"realized={_format_utc_datetime(realized_ts)} >= "
                f"decision={_format_utc_datetime(decision_utc)}"
            )
        cal_start_utcs.append(cal_ts.astimezone(UTC))
        cal_realized_utcs.append(realized_ts)

    window_start = min(cal_start_utcs)
    window_end = max(cal_realized_utcs)
    _assert_window_excludes_sealed_holdout(
        window_start,
        window_end,
        allow_postwall_live=allow_postwall_live,
        label="Split-conformal calibration window",
    )
    cal_ts_sha = canonical_sha256([_format_utc_datetime(ts) for ts in cal_start_utcs])

    pred_decs = [
        _to_finite_decimal(v, field_name=f"calibration_predictions_bps[{i}]", max_sig_digits=50)
        for i, v in enumerate(calibration_predictions_bps)
    ]
    out_decs = [
        _to_finite_decimal(v, field_name=f"calibration_outcomes_bps[{i}]", max_sig_digits=50)
        for i, v in enumerate(calibration_outcomes_bps)
    ]
    preds_sha = canonical_sha256(pred_decs)
    outs_sha = canonical_sha256(out_decs)

    with localcontext(_DEC_CTX):
        residuals = tuple(
            sorted(abs(y - y_hat) for y, y_hat in zip(out_decs, pred_decs, strict=True))
        )
        exact_quantile = residuals[rank_k - 1]
    if not allow_zero_quantile and exact_quantile <= _ZERO:
        raise JevDecisionEngineError(
            "Degenerate zero conformal quantile rejected (calibration predictions == outcomes)"
        )
    res_sha = canonical_sha256(residuals)

    backend: ConformalBackend = "stdlib_exact_split_conformal"
    mapie_ver: str | None = None
    mapie_cross_checked = False

    if use_mapie and mapie_domain_ok:
        try:
            from mapie.regression import SplitConformalRegressor
        except ImportError:
            SplitConformalRegressor = None  # type: ignore[assignment]
        except Exception as err:
            raise JevDecisionEngineError(f"MAPIE import failed unexpectedly: {err}") from err

        if SplitConformalRegressor is not None:
            try:
                try:
                    mapie_ver = pkg_version("mapie")
                except PackageNotFoundError:
                    mapie_ver = "installed"

                x_cal = np.array([float(v) for v in pred_decs], dtype=float).reshape(-1, 1)
                y_cal = np.array([float(v) for v in out_decs], dtype=float)
                scr = SplitConformalRegressor(
                    estimator=cast("Any", _IdentityPointPredictor()),
                    confidence_level=float(coverage_dec),
                    conformity_score="absolute",
                    prefit=True,
                )
                scr.conformalize(x_cal, y_cal)
                _, y_pis = scr.predict_interval(np.array([[float(point_dec)]], dtype=float))
                mapie_lo = float(y_pis[0, 0, 0])
                mapie_hi = float(y_pis[0, 1, 0])
            except (
                ValueError,
                TypeError,
                RuntimeError,
                AttributeError,
                IndexError,
                KeyError,
                ArithmeticError,
            ) as err:
                raise JevDecisionEngineError(f"MAPIE cross-check failed: {err}") from err

            if not (math.isfinite(mapie_lo) and math.isfinite(mapie_hi) and mapie_hi >= mapie_lo):
                raise JevDecisionEngineError("MAPIE returned non-finite or inverted interval")
            with localcontext(_DEC_CTX):
                mapie_halfwidth = (Decimal(str(mapie_hi)) - Decimal(str(mapie_lo))) / _TWO
                tol = Decimal("1e-6") * max(_ONE, abs(exact_quantile))
                allowed_targets = [exact_quantile]
                if rank_k < n:
                    allowed_targets.append(residuals[rank_k])  # conservative method="higher"
                if not any(abs(mapie_halfwidth - tgt) <= tol for tgt in allowed_targets):
                    raise JevDecisionEngineError(
                        f"MAPIE cross-check diverged from valid finite-sample quantiles "
                        f"{allowed_targets}: got mapie={mapie_halfwidth}"
                    )
            backend = "mapie_split_conformal"
            mapie_cross_checked = True

    with localcontext(_DEC_CTX):
        lower_bps = point_dec - exact_quantile
        upper_bps = point_dec + exact_quantile
        width_bps = upper_bps - lower_bps

    interval_sha = canonical_sha256(
        _conformal_seal_payload(
            {
                "schema_version": "tier0.split-conformal-interval.v1",
                "track": track,
                "alpha": alpha_dec,
                "target_coverage": coverage_dec,
                "n_calibration": n,
                "order_statistic_rank": rank_k,
                "point_pred_bps": point_dec,
                "conformal_quantile_bps": exact_quantile,
                "lower_bps": lower_bps,
                "upper_bps": upper_bps,
                "interval_width_bps": width_bps,
                "decision_ts_utc": decision_utc,
                "allow_postwall_live": allow_postwall_live,
                "calibration_horizon_seconds": calibration_horizon_seconds,
                "calibration_window_start_utc": window_start,
                "calibration_window_end_utc": window_end,
                "calibration_timestamps_sha256": cal_ts_sha,
                "calibration_predictions_sha256": preds_sha,
                "calibration_outcomes_sha256": outs_sha,
                "calibration_residuals_sha256": res_sha,
            }
        )
    )
    return SplitConformalInterval(
        track=track,
        backend=backend,
        mapie_version=mapie_ver,
        mapie_cross_checked=mapie_cross_checked,
        alpha=alpha_dec,
        target_coverage=coverage_dec,
        n_calibration=n,
        order_statistic_rank=rank_k,
        point_pred_bps=point_dec,
        conformal_quantile_bps=exact_quantile,
        lower_bps=lower_bps,
        upper_bps=upper_bps,
        interval_width_bps=width_bps,
        decision_ts_utc=decision_utc,
        allow_postwall_live=allow_postwall_live,
        calibration_horizon_seconds=calibration_horizon_seconds,
        calibration_window_start_utc=window_start,
        calibration_window_end_utc=window_end,
        calibration_timestamps_sha256=cal_ts_sha,
        calibration_predictions_sha256=preds_sha,
        calibration_outcomes_sha256=outs_sha,
        calibration_sorted_residuals_bps=residuals,
        calibration_residuals_sha256=res_sha,
        interval_sha256=interval_sha,
    )


class CalibrationTradeRow(BaseModel):
    """Strict-PIT historical binary trade row bound to the prior-shift EV predictor (P1-F)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    timestamp_utc: datetime
    raw_p: Decimal
    realized_win: bool
    win_payoff_bps: Decimal
    loss_payoff_bps: Decimal
    roundtrip_cost_bps: Decimal = _ZERO

    @field_validator("realized_win", mode="before")
    @classmethod
    def _require_strict_bool_win(cls, value: Any) -> bool:
        if type(value) is not bool:
            raise PriorShiftCalibrationError(
                f"CalibrationTradeRow.realized_win must be a strict bool, got {value!r}"
            )
        return value

    @model_validator(mode="after")
    def _validate_row(self) -> Self:
        _format_utc_datetime(self.timestamp_utc)
        _require_open_unit_interval(self.raw_p, field_name="CalibrationTradeRow.raw_p")
        win_bps = _to_finite_decimal(
            self.win_payoff_bps,
            field_name="CalibrationTradeRow.win_payoff_bps",
            exc_cls=PriorShiftCalibrationError,
        )
        loss_bps = _to_finite_decimal(
            self.loss_payoff_bps,
            field_name="CalibrationTradeRow.loss_payoff_bps",
            exc_cls=PriorShiftCalibrationError,
        )
        cost_bps = _to_finite_decimal(
            self.roundtrip_cost_bps,
            field_name="CalibrationTradeRow.roundtrip_cost_bps",
            exc_cls=PriorShiftCalibrationError,
        )
        if not (_ZERO < win_bps <= MAX_PAYOFF_BPS) or not (_ZERO < loss_bps <= MAX_PAYOFF_BPS):
            raise PriorShiftCalibrationError(
                f"CalibrationTradeRow payoffs must lie in (0, {MAX_PAYOFF_BPS}]"
            )
        if cost_bps < _ZERO:
            raise PriorShiftCalibrationError("CalibrationTradeRow.roundtrip_cost_bps must be >= 0")
        return self


class MeanEdgeConfidenceBound(BaseModel):
    """Finite-sample joint one-sided Azuma-Hoeffding mean-edge LCB gating DECIDE_EARLY_IGNITION.

    Combines two one-sided Azuma-Hoeffding bounds at ``component_alpha = alpha / 2`` (union bound
    giving simultaneous finite-sample confidence ``>= 1 - alpha``):
    1. ``cohort_realized_lcb_bps``: one-sided LCB on the historical calibration cohort's mean
       realized net trade edge (with predictable per-trade payoff spans ``W_i + L_i``), blocking
       zero-win or negative-edge calibration histories.
    2. ``bias_adjusted_lcb_bps``: current trade's prior-shifted ``net_ev_bps`` penalized by the
       one-sided worst-case probability calibration bias ``min(mean_prob_bias, 0) - radius``
       scaled by the current trade's payoff span ``W_new + L_new``, preventing weak current
       signals or underconfident histories from inflating the bound.

    *Statistical assumption:* strict-PIT sequential non-overlapping horizon outcomes conditional
    on pre-entry payoffs ``(W_i, L_i)`` with exchangeable probability calibration bias.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.mean-edge-lcb.v1"] = "tier0.mean-edge-lcb.v1"
    method: Literal["azuma_hoeffding_joint_one_sided_lcb"] = "azuma_hoeffding_joint_one_sided_lcb"
    track: TrackName
    alpha: Decimal
    component_alpha: Decimal
    target_confidence: Decimal
    n_calibration: int = Field(ge=2)
    empirical_win_rate: Decimal = Field(ge=_ZERO, le=_ONE)
    mean_predicted_prob: Decimal
    mean_prob_bias: Decimal
    prob_bias_radius: Decimal = Field(gt=_ZERO)
    mean_predicted_ev_bps: Decimal
    mean_realized_edge_bps: Decimal
    cohort_realized_radius_bps: Decimal = Field(gt=_ZERO)
    cohort_realized_lcb_bps: Decimal
    current_point_ev_bps: Decimal
    current_payoff_span_bps: Decimal = Field(gt=_ZERO)
    bias_adjusted_lcb_bps: Decimal
    mean_edge_lcb_bps: Decimal
    decision_ts_utc: datetime
    allow_postwall_live: bool = False
    calibration_horizon_seconds: int = Field(ge=MIN_CALIBRATION_HORIZON_SECONDS)
    calibration_window_start_utc: datetime
    calibration_window_end_utc: datetime
    calibration_rows_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bound_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _validate_mean_edge_bound(self) -> Self:
        verify_mean_edge_confidence_bound(self)
        return self


def _mean_edge_seal_payload(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": fields["schema_version"],
        "method": fields["method"],
        "track": fields["track"],
        "alpha": fields["alpha"],
        "component_alpha": fields["component_alpha"],
        "target_confidence": fields["target_confidence"],
        "n_calibration": fields["n_calibration"],
        "empirical_win_rate": fields["empirical_win_rate"],
        "mean_predicted_prob": fields["mean_predicted_prob"],
        "mean_prob_bias": fields["mean_prob_bias"],
        "prob_bias_radius": fields["prob_bias_radius"],
        "mean_predicted_ev_bps": fields["mean_predicted_ev_bps"],
        "mean_realized_edge_bps": fields["mean_realized_edge_bps"],
        "cohort_realized_radius_bps": fields["cohort_realized_radius_bps"],
        "cohort_realized_lcb_bps": fields["cohort_realized_lcb_bps"],
        "current_point_ev_bps": fields["current_point_ev_bps"],
        "current_payoff_span_bps": fields["current_payoff_span_bps"],
        "bias_adjusted_lcb_bps": fields["bias_adjusted_lcb_bps"],
        "mean_edge_lcb_bps": fields["mean_edge_lcb_bps"],
        "decision_ts_utc": fields["decision_ts_utc"],
        "allow_postwall_live": fields["allow_postwall_live"],
        "calibration_horizon_seconds": fields["calibration_horizon_seconds"],
        "calibration_window_start_utc": fields["calibration_window_start_utc"],
        "calibration_window_end_utc": fields["calibration_window_end_utc"],
        "calibration_rows_sha256": fields["calibration_rows_sha256"],
    }


def verify_mean_edge_confidence_bound(
    bound: MeanEdgeConfidenceBound,
    *,
    expected_track: TrackName | None = None,
    expected_decision_ts_utc: datetime | None = None,
    expected_allow_postwall_live: bool | None = None,
    expected_point_ev_bps: Decimal | None = None,
    expected_payoff_span_bps: Decimal | None = None,
    max_alpha: Decimal | None = MAX_CONFORMAL_ALPHA,
    min_horizon_seconds: int = MIN_CALIBRATION_HORIZON_SECONDS,
) -> bool:
    """Re-verify MeanEdgeConfidenceBound structural arithmetic, union-bound radius, PIT, & SHA-256.

    Note: standalone calls verify internal arithmetic consistency and SHA-256 integrity; full
    re-derivation of ``cohort_realized_radius_bps`` and empirical means against the raw sealed
    ``CalibrationTradeRow`` records is enforced end-to-end by ``verify_decision_receipt``.
    """
    if not isinstance(bound, MeanEdgeConfidenceBound):
        raise ReceiptVerificationError("Expected MeanEdgeConfidenceBound")
    if bound.schema_version != "tier0.mean-edge-lcb.v1":
        raise ReceiptVerificationError("Invalid MeanEdgeConfidenceBound.schema_version")
    if bound.method != "azuma_hoeffding_joint_one_sided_lcb":
        raise ReceiptVerificationError(
            f"Unsupported MeanEdgeConfidenceBound method: {bound.method!r}"
        )
    if type(bound.allow_postwall_live) is not bool:
        raise ReceiptVerificationError("MeanEdgeConfidenceBound.allow_postwall_live must be bool")
    if type(bound.n_calibration) is not int or bound.n_calibration < 2:
        raise ReceiptVerificationError("MeanEdgeConfidenceBound.n_calibration must be int >= 2")
    if (
        type(bound.calibration_horizon_seconds) is not int
        or bound.calibration_horizon_seconds < min_horizon_seconds
    ):
        raise PitIntegrityError(
            f"MeanEdgeConfidenceBound.calibration_horizon_seconds must be >= {min_horizon_seconds}"
        )
    if expected_track is not None and bound.track != expected_track:
        raise ReceiptVerificationError(
            f"MeanEdgeConfidenceBound.track {bound.track!r} != expected {expected_track!r}"
        )

    alpha = _require_open_unit_interval(bound.alpha, field_name="alpha", max_sig_digits=50)
    if max_alpha is not None and alpha > max_alpha:
        raise ReceiptVerificationError(
            f"MeanEdgeConfidenceBound alpha={alpha} exceeds cap {max_alpha}"
        )

    comp_alpha = _require_open_unit_interval(
        bound.component_alpha, field_name="component_alpha", max_sig_digits=50
    )
    target_conf = _require_open_unit_interval(
        bound.target_confidence, field_name="target_confidence", max_sig_digits=50
    )
    emp_win = _to_finite_decimal(
        bound.empirical_win_rate,
        field_name="empirical_win_rate",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    if not (_ZERO <= emp_win <= _ONE):
        raise ReceiptVerificationError("empirical_win_rate must lie in [0, 1]")
    mean_pred_p = _require_open_unit_interval(
        bound.mean_predicted_prob,
        field_name="mean_predicted_prob",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    mean_bias = _to_finite_decimal(
        bound.mean_prob_bias,
        field_name="mean_prob_bias",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    bias_rad = _to_finite_decimal(
        bound.prob_bias_radius,
        field_name="prob_bias_radius",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    _to_finite_decimal(
        bound.mean_predicted_ev_bps,
        field_name="mean_predicted_ev_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    mean_realized = _to_finite_decimal(
        bound.mean_realized_edge_bps,
        field_name="mean_realized_edge_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    cohort_rad = _to_finite_decimal(
        bound.cohort_realized_radius_bps,
        field_name="cohort_realized_radius_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    cohort_lcb = _to_finite_decimal(
        bound.cohort_realized_lcb_bps,
        field_name="cohort_realized_lcb_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    curr_ev = _to_finite_decimal(
        bound.current_point_ev_bps,
        field_name="current_point_ev_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    curr_span = _to_finite_decimal(
        bound.current_payoff_span_bps,
        field_name="current_payoff_span_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    bias_lcb = _to_finite_decimal(
        bound.bias_adjusted_lcb_bps,
        field_name="bias_adjusted_lcb_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    final_lcb = _to_finite_decimal(
        bound.mean_edge_lcb_bps,
        field_name="mean_edge_lcb_bps",
        exc_cls=ReceiptVerificationError,
        max_sig_digits=50,
    )
    if cohort_rad <= _ZERO or bias_rad <= _ZERO or curr_span <= _ZERO:
        raise ReceiptVerificationError("MeanEdgeConfidenceBound radii and payoff span must be > 0")

    tol = Decimal("1e-24")
    with localcontext(_DEC_CTX):
        n_dec = Decimal(bound.n_calibration)
        exp_comp_alpha = alpha / _TWO
        exp_target = _ONE - alpha
        exp_bias = emp_win - mean_pred_p
        exp_bias_rad = ((_TWO / alpha).ln() / (_TWO * n_dec)).sqrt()
        exp_cohort_lcb = mean_realized - cohort_rad
        capped_bias = min(exp_bias, _ZERO)
        exp_bias_lcb = curr_ev + (capped_bias - exp_bias_rad) * curr_span
        exp_final_lcb = min(exp_cohort_lcb, exp_bias_lcb)

        if abs(comp_alpha - exp_comp_alpha) > tol or abs(target_conf - exp_target) > tol:
            raise ReceiptVerificationError("MeanEdgeConfidenceBound alpha/confidence mismatch")
        if abs(mean_bias - exp_bias) > tol:
            raise ReceiptVerificationError("MeanEdgeConfidenceBound mean_prob_bias mismatch")
        if abs(bias_rad - exp_bias_rad) > tol:
            raise ReceiptVerificationError("MeanEdgeConfidenceBound prob_bias_radius mismatch")
        if abs(cohort_lcb - exp_cohort_lcb) > tol:
            raise ReceiptVerificationError("MeanEdgeConfidenceBound cohort_realized_lcb mismatch")
        if abs(bias_lcb - exp_bias_lcb) > tol:
            raise ReceiptVerificationError("MeanEdgeConfidenceBound bias_adjusted_lcb mismatch")
        if abs(final_lcb - exp_final_lcb) > tol:
            raise ReceiptVerificationError("MeanEdgeConfidenceBound mean_edge_lcb_bps mismatch")

    _format_utc_datetime(bound.decision_ts_utc)
    _format_utc_datetime(bound.calibration_window_start_utc)
    _format_utc_datetime(bound.calibration_window_end_utc)
    assert_pit_holdout_seal(bound.decision_ts_utc, allow_postwall_live=bound.allow_postwall_live)
    _assert_window_excludes_sealed_holdout(
        bound.calibration_window_start_utc,
        bound.calibration_window_end_utc,
        allow_postwall_live=bound.allow_postwall_live,
        label="Mean-edge calibration window",
    )
    min_realized_end = bound.calibration_window_start_utc.astimezone(UTC) + timedelta(
        seconds=bound.calibration_horizon_seconds
    )
    if bound.calibration_window_end_utc.astimezone(UTC) < min_realized_end:
        raise PitIntegrityError(
            "MeanEdgeConfidenceBound calibration_window_end_utc < start + horizon"
        )
    if bound.calibration_window_end_utc.astimezone(UTC) >= bound.decision_ts_utc.astimezone(UTC):
        raise PitIntegrityError(
            "MeanEdgeConfidenceBound calibration_window_end_utc >= decision_ts_utc"
        )

    if expected_decision_ts_utc is not None and bound.decision_ts_utc.astimezone(
        UTC
    ) != expected_decision_ts_utc.astimezone(UTC):
        raise ReceiptVerificationError("MeanEdgeConfidenceBound decision_ts_utc mismatch")
    if (
        expected_allow_postwall_live is not None
        and bound.allow_postwall_live is not expected_allow_postwall_live
    ):
        raise ReceiptVerificationError("MeanEdgeConfidenceBound allow_postwall_live mismatch")
    if expected_point_ev_bps is not None and abs(curr_ev - expected_point_ev_bps) > tol:
        raise ReceiptVerificationError("MeanEdgeConfidenceBound current_point_ev_bps mismatch")
    if expected_payoff_span_bps is not None and abs(curr_span - expected_payoff_span_bps) > tol:
        raise ReceiptVerificationError("MeanEdgeConfidenceBound current_payoff_span_bps mismatch")

    _require_canonical_sha256(
        bound.calibration_rows_sha256,
        field_name="calibration_rows_sha256",
        exc_cls=ReceiptVerificationError,
    )
    expected_sha = canonical_sha256(
        _mean_edge_seal_payload(
            _extract_model_fields(bound, MeanEdgeConfidenceBound, exc_cls=ReceiptVerificationError)
        )
    )
    if not _safe_compare_digest(bound.bound_sha256, expected_sha):
        raise ReceiptVerificationError("MeanEdgeConfidenceBound SHA-256 mismatch")
    return True


def _evaluate_calibration_trade_rows(
    calibration_rows: Sequence[CalibrationTradeRow],
    *,
    model_base_rate: Decimal,
    historical_base_rate: Decimal,
    decision_ts_utc: datetime,
    calibration_horizon_seconds: int,
    allow_postwall_live: bool,
    current_win_payoff_bps: Decimal,
    current_loss_payoff_bps: Decimal,
    current_roundtrip_cost_bps: Decimal,
) -> dict[str, Any]:
    """Recompute predictor-bound EV predictions, two-point outcomes, & PIT from sealed rows."""
    if (
        not isinstance(calibration_rows, Sequence)
        or isinstance(calibration_rows, (str, bytes))
        or len(calibration_rows) < 2
    ):
        raise JevDecisionEngineError(
            "calibration_rows must be a sequence of >= 2 CalibrationTradeRow"
        )
    if type(allow_postwall_live) is not bool:
        raise PitIntegrityError("allow_postwall_live must be a strict bool")
    if (
        type(calibration_horizon_seconds) is not int
        or calibration_horizon_seconds < MIN_CALIBRATION_HORIZON_SECONDS
    ):
        raise PitIntegrityError(
            f"calibration_horizon_seconds must be an int >= {MIN_CALIBRATION_HORIZON_SECONDS}"
        )

    _format_utc_datetime(decision_ts_utc)
    assert_pit_holdout_seal(decision_ts_utc, allow_postwall_live=allow_postwall_live)
    decision_utc = decision_ts_utc.astimezone(UTC)
    horizon_delta = timedelta(seconds=calibration_horizon_seconds)

    validated_rows: list[CalibrationTradeRow] = []
    start_utcs: list[datetime] = []
    realized_utcs: list[datetime] = []
    cal_probs: list[Decimal] = []
    indicators: list[Decimal] = []
    hist_pred_evs: list[Decimal] = []
    hist_outcomes: list[Decimal] = []
    hist_spans: list[Decimal] = []
    aligned_preds: list[Decimal] = []
    aligned_outcomes: list[Decimal] = []

    for idx, raw_row in enumerate(calibration_rows):
        if not isinstance(raw_row, CalibrationTradeRow):
            raise JevDecisionEngineError(
                f"calibration_rows[{idx}] must be CalibrationTradeRow, got {type(raw_row).__name__}"
            )
        row = CalibrationTradeRow.model_validate(
            _extract_model_fields(raw_row, CalibrationTradeRow, exc_cls=JevDecisionEngineError)
        )
        assert_pit_holdout_seal(row.timestamp_utc, allow_postwall_live=allow_postwall_live)
        row_start = row.timestamp_utc.astimezone(UTC)
        row_realized = row_start + horizon_delta
        assert_pit_holdout_seal(row_realized, allow_postwall_live=allow_postwall_live)
        if row_realized >= decision_utc:
            raise PitIntegrityError(
                f"Embargo/causality leakage in calibration_rows[{idx}]: "
                f"realized={_format_utc_datetime(row_realized)} >= "
                f"decision={_format_utc_datetime(decision_utc)}"
            )
        validated_rows.append(row)
        start_utcs.append(row_start)
        realized_utcs.append(row_realized)

        cal_p, _ = _compute_prior_shift_50d(row.raw_p, model_base_rate, historical_base_rate)
        with localcontext(_DEC_CTX):
            q_p = _ONE - cal_p
            ind = _ONE if row.realized_win else _ZERO
            hist_pred = (
                cal_p * row.win_payoff_bps - q_p * row.loss_payoff_bps - row.roundtrip_cost_bps
            )
            hist_out = (
                (row.win_payoff_bps - row.roundtrip_cost_bps)
                if row.realized_win
                else -(row.loss_payoff_bps + row.roundtrip_cost_bps)
            )
            hist_span = row.win_payoff_bps + row.loss_payoff_bps
            aligned_pred = (
                cal_p * current_win_payoff_bps
                - q_p * current_loss_payoff_bps
                - current_roundtrip_cost_bps
            )
            aligned_out = (
                (current_win_payoff_bps - current_roundtrip_cost_bps)
                if row.realized_win
                else -(current_loss_payoff_bps + current_roundtrip_cost_bps)
            )
        cal_probs.append(cal_p)
        indicators.append(ind)
        hist_pred_evs.append(hist_pred)
        hist_outcomes.append(hist_out)
        hist_spans.append(hist_span)
        aligned_preds.append(aligned_pred)
        aligned_outcomes.append(aligned_out)

    # Enforce strict non-overlapping martingale windows (blocks duplicate/cloned-trade inflation)
    sorted_starts = sorted(start_utcs)
    for prev_ts, curr_ts in zip(sorted_starts, sorted_starts[1:], strict=False):
        if curr_ts < prev_ts + horizon_delta:
            raise PitIntegrityError(
                "calibration_rows timestamps must be non-overlapping by at least "
                f"calibration_horizon_seconds ({calibration_horizon_seconds}s) for valid "
                "sequential martingale-difference LCB"
            )

    window_start = min(start_utcs)
    window_end = max(realized_utcs)
    _assert_window_excludes_sealed_holdout(
        window_start,
        window_end,
        allow_postwall_live=allow_postwall_live,
        label="Calibration rows window",
    )
    rows_tuple = tuple(validated_rows)
    return {
        "rows": rows_tuple,
        "rows_sha256": canonical_sha256(rows_tuple),
        "start_utcs": tuple(start_utcs),
        "window_start": window_start,
        "window_end": window_end,
        "cal_probs": tuple(cal_probs),
        "indicators": tuple(indicators),
        "hist_pred_evs": tuple(hist_pred_evs),
        "hist_outcomes": tuple(hist_outcomes),
        "hist_spans": tuple(hist_spans),
        "aligned_preds": tuple(aligned_preds),
        "aligned_outcomes": tuple(aligned_outcomes),
    }


def compute_mean_edge_confidence_bound(
    *,
    calibration_rows: Sequence[CalibrationTradeRow],
    model_base_rate_evidence: ModelBaseRateEvidence,
    historical_base_rate_evidence: HistoricalBaseRateEvidence,
    current_point_ev_bps: NumericInput,
    current_win_payoff_bps: NumericInput,
    current_loss_payoff_bps: NumericInput,
    current_roundtrip_cost_bps: NumericInput,
    decision_ts_utc: datetime,
    track: TrackName,
    alpha: NumericInput = Decimal("0.10"),
    calibration_horizon_seconds: int = DEFAULT_CALIBRATION_HORIZON_SECONDS,
    allow_postwall_live: bool = False,
) -> MeanEdgeConfidenceBound:
    """Compute a finite-sample joint one-sided Azuma-Hoeffding mean-edge LCB from sealed rows."""
    verify_historical_base_rate_evidence(
        historical_base_rate_evidence,
        decision_ts_utc=decision_ts_utc,
        expected_track=track,
    )
    verify_model_base_rate_evidence(
        model_base_rate_evidence,
        decision_ts_utc=decision_ts_utc,
        expected_track=track,
    )
    if historical_base_rate_evidence.label_horizon_seconds != calibration_horizon_seconds:
        raise PitIntegrityError(
            f"HistoricalBaseRateEvidence.label_horizon_seconds "
            f"({historical_base_rate_evidence.label_horizon_seconds}s) must match "
            f"calibration_horizon_seconds ({calibration_horizon_seconds}s)"
        )
    if (
        historical_base_rate_evidence.allow_postwall_live
        or model_base_rate_evidence.allow_postwall_live
    ) and not allow_postwall_live:
        raise PitIntegrityError(
            "Post-wall base-rate evidence cannot be used for FIT MeanEdgeConfidenceBound"
        )
    alpha_dec = _require_open_unit_interval(
        alpha, field_name="alpha", exc_cls=JevDecisionEngineError
    )
    if alpha_dec > MAX_CONFORMAL_ALPHA:
        raise JevDecisionEngineError(
            f"Mean-edge LCB alpha must be <= {MAX_CONFORMAL_ALPHA}, got {alpha_dec}"
        )
    curr_ev = _to_finite_decimal(
        current_point_ev_bps, field_name="current_point_ev_bps", max_sig_digits=50
    )
    curr_win = _to_finite_decimal(
        current_win_payoff_bps, field_name="current_win_payoff_bps", max_sig_digits=50
    )
    curr_loss = _to_finite_decimal(
        current_loss_payoff_bps, field_name="current_loss_payoff_bps", max_sig_digits=50
    )
    curr_cost = _to_finite_decimal(
        current_roundtrip_cost_bps, field_name="current_roundtrip_cost_bps", max_sig_digits=50
    )
    if not (_ZERO < curr_win <= MAX_PAYOFF_BPS) or not (_ZERO < curr_loss <= MAX_PAYOFF_BPS):
        raise PriorShiftCalibrationError(f"Current payoffs must lie in (0, {MAX_PAYOFF_BPS}]")
    if curr_cost < _ZERO:
        raise PriorShiftCalibrationError("current_roundtrip_cost_bps must be >= 0")

    evaluated = _evaluate_calibration_trade_rows(
        calibration_rows,
        model_base_rate=model_base_rate_evidence.empirical_model_base_rate,
        historical_base_rate=historical_base_rate_evidence.empirical_base_rate,
        decision_ts_utc=decision_ts_utc,
        calibration_horizon_seconds=calibration_horizon_seconds,
        allow_postwall_live=allow_postwall_live,
        current_win_payoff_bps=curr_win,
        current_loss_payoff_bps=curr_loss,
        current_roundtrip_cost_bps=curr_cost,
    )
    n = len(evaluated["rows"])
    decision_utc = decision_ts_utc.astimezone(UTC)

    with localcontext(_DEC_CTX):
        n_dec = Decimal(n)
        comp_alpha = alpha_dec / _TWO
        target_conf = _ONE - alpha_dec
        log_term = (_TWO / alpha_dec).ln()
        emp_win_rate = sum(evaluated["indicators"], _ZERO) / n_dec
        mean_pred_prob = sum(evaluated["cal_probs"], _ZERO) / n_dec
        mean_prob_bias = emp_win_rate - mean_pred_prob
        prob_bias_radius = (log_term / (_TWO * n_dec)).sqrt()
        mean_pred_ev = sum(evaluated["hist_pred_evs"], _ZERO) / n_dec
        mean_realized = sum(evaluated["hist_outcomes"], _ZERO) / n_dec
        sum_sq_spans = sum((s * s for s in evaluated["hist_spans"]), _ZERO)
        cohort_rad = (sum_sq_spans.sqrt() / n_dec) * (log_term / _TWO).sqrt()
        cohort_lcb = mean_realized - cohort_rad
        curr_span = curr_win + curr_loss
        capped_bias = min(mean_prob_bias, _ZERO)
        bias_lcb = curr_ev + (capped_bias - prob_bias_radius) * curr_span
        # Load-bearing joint minimum: cohort_lcb blocks 0-win / negative-edge histories that
        # have near-zero calibration bias (e.g., raw_p=0.01 with 0/20 wins) from passing bias_lcb.
        final_lcb = min(cohort_lcb, bias_lcb)

    fields: dict[str, Any] = {
        "schema_version": "tier0.mean-edge-lcb.v1",
        "method": "azuma_hoeffding_joint_one_sided_lcb",
        "track": track,
        "alpha": alpha_dec,
        "component_alpha": comp_alpha,
        "target_confidence": target_conf,
        "n_calibration": n,
        "empirical_win_rate": emp_win_rate,
        "mean_predicted_prob": mean_pred_prob,
        "mean_prob_bias": mean_prob_bias,
        "prob_bias_radius": prob_bias_radius,
        "mean_predicted_ev_bps": mean_pred_ev,
        "mean_realized_edge_bps": mean_realized,
        "cohort_realized_radius_bps": cohort_rad,
        "cohort_realized_lcb_bps": cohort_lcb,
        "current_point_ev_bps": curr_ev,
        "current_payoff_span_bps": curr_span,
        "bias_adjusted_lcb_bps": bias_lcb,
        "mean_edge_lcb_bps": final_lcb,
        "decision_ts_utc": decision_utc,
        "allow_postwall_live": allow_postwall_live,
        "calibration_horizon_seconds": calibration_horizon_seconds,
        "calibration_window_start_utc": evaluated["window_start"],
        "calibration_window_end_utc": evaluated["window_end"],
        "calibration_rows_sha256": evaluated["rows_sha256"],
    }
    fields["bound_sha256"] = canonical_sha256(_mean_edge_seal_payload(fields))
    return MeanEdgeConfidenceBound(**fields)


def _expected_model_id_for_tdm(
    firewall_receipt: TdmFirewallReceipt,
    weight_integrity_receipt: WeightIntegrityReceipt | None,
) -> str:
    """Resolve the canonical TDM identity bound to ModelBaseRateEvidence.model_id (P1-D)."""
    if firewall_receipt.source_kind == "local_calibrated_runtime":
        if weight_integrity_receipt is None:
            raise WeightIntegrityError(
                "local_calibrated_runtime requires a WeightIntegrityReceipt for model_id binding"
            )
        return weight_integrity_receipt.model_id
    return f"{firewall_receipt.org}/{firewall_receipt.repo}"


class TrackMicrostructurePolicy(BaseModel):
    """Track-specific early-ignition vs. chase-trap gating thresholds (tighter-only overrides)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track: TrackName
    min_signed_ofi_5s: Decimal = Field(gt=_ZERO)
    min_one_sided_vol_ratio: Decimal = Field(gt=_ZERO, le=_ONE)
    min_rvol_5s: Decimal = Field(gt=_ZERO)
    min_vwap_dist_natr: Decimal
    max_vwap_dist_natr: Decimal = Field(gt=_ZERO)
    min_loo_centroid_margin: Decimal = Field(ge=_ZERO)
    max_entry_spread_bps: Decimal = Field(gt=_ZERO)
    max_signal_age_seconds: int = Field(ge=1, le=300)

    @model_validator(mode="after")
    def _validate_bounds(self) -> Self:
        if type(self.max_signal_age_seconds) is not int:
            raise JevDecisionEngineError("max_signal_age_seconds must be a strict int")
        for fname in (
            "min_signed_ofi_5s",
            "min_one_sided_vol_ratio",
            "min_rvol_5s",
            "min_vwap_dist_natr",
            "max_vwap_dist_natr",
            "min_loo_centroid_margin",
            "max_entry_spread_bps",
        ):
            _to_finite_decimal(getattr(self, fname), field_name=fname)
        if self.min_vwap_dist_natr >= self.max_vwap_dist_natr:
            raise JevDecisionEngineError(
                "min_vwap_dist_natr must be strictly less than max_vwap_dist_natr"
            )
        return self


TRACK_1_DEFAULT_POLICY: Final[TrackMicrostructurePolicy] = TrackMicrostructurePolicy(
    track="TRACK_1_TECH_MID_LARGE",
    min_signed_ofi_5s=Decimal("0.25"),
    min_one_sided_vol_ratio=Decimal("0.65"),
    min_rvol_5s=Decimal("2.0"),
    min_vwap_dist_natr=Decimal("-0.30"),
    max_vwap_dist_natr=Decimal("2.00"),
    min_loo_centroid_margin=Decimal("0.10"),
    max_entry_spread_bps=Decimal("25.0"),
    max_signal_age_seconds=60,
)

TRACK_2_DEFAULT_POLICY: Final[TrackMicrostructurePolicy] = TrackMicrostructurePolicy(
    track="TRACK_2_SMALL_CAP_EARLY_EXTREME",
    min_signed_ofi_5s=Decimal("0.35"),
    min_one_sided_vol_ratio=Decimal("0.70"),
    min_rvol_5s=Decimal("2.5"),
    min_vwap_dist_natr=Decimal("-0.30"),
    max_vwap_dist_natr=Decimal("2.00"),
    min_loo_centroid_margin=Decimal("0.15"),
    max_entry_spread_bps=Decimal("60.0"),
    max_signal_age_seconds=30,
)


def default_policy_for_track(track: TrackName) -> TrackMicrostructurePolicy:
    if track == "TRACK_1_TECH_MID_LARGE":
        return TRACK_1_DEFAULT_POLICY
    if track == "TRACK_2_SMALL_CAP_EARLY_EXTREME":
        return TRACK_2_DEFAULT_POLICY
    raise JevDecisionEngineError(f"Unsupported track: {track!r}")


def _assert_policy_no_looser_than_default(policy: TrackMicrostructurePolicy) -> None:
    """Callers may tighten track thresholds but NEVER loosen chase/ignition/staleness gates."""
    baseline = default_policy_for_track(policy.track)
    if policy.min_signed_ofi_5s < baseline.min_signed_ofi_5s:
        raise JevDecisionEngineError("Policy loosens min_signed_ofi_5s below track floor")
    if policy.min_one_sided_vol_ratio < baseline.min_one_sided_vol_ratio:
        raise JevDecisionEngineError("Policy loosens min_one_sided_vol_ratio below track floor")
    if policy.min_rvol_5s < baseline.min_rvol_5s:
        raise JevDecisionEngineError("Policy loosens min_rvol_5s below track floor")
    if policy.min_vwap_dist_natr < baseline.min_vwap_dist_natr:
        raise JevDecisionEngineError("Policy loosens min_vwap_dist_natr below track floor")
    if policy.max_vwap_dist_natr > baseline.max_vwap_dist_natr:
        raise JevDecisionEngineError("Policy loosens max_vwap_dist_natr above chase-trap ceiling")
    if policy.min_loo_centroid_margin < baseline.min_loo_centroid_margin:
        raise JevDecisionEngineError("Policy loosens min_loo_centroid_margin below track floor")
    if policy.max_entry_spread_bps > baseline.max_entry_spread_bps:
        raise JevDecisionEngineError("Policy loosens max_entry_spread_bps above chase-trap ceiling")
    if policy.max_signal_age_seconds > baseline.max_signal_age_seconds:
        raise JevDecisionEngineError(
            "Policy loosens max_signal_age_seconds above staleness ceiling"
        )


class EarlyIgnitionSignal(BaseModel):
    """Strict-PIT microstructure signal input for Track 1 & Track 2 decision-card bridging."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=1)
    track: TrackName
    direction: TradeDirection = "LONG"
    decision_ts_utc: datetime
    signal_ts_utc: datetime
    ofi_5s: Decimal
    one_sided_vol_ratio: Decimal
    rvol_5s: Decimal
    vwap_dist_natr: Decimal
    loo_centroid_margin: Decimal
    entry_spread_bps: Decimal
    mtf_agreement: MtfAgreementTag | None = None
    allow_postwall_live: bool = False

    @field_validator("symbol")
    @classmethod
    def _validate_symbol(cls, value: str) -> str:
        cleaned = value.strip().upper()
        if not _SYMBOL_RE.fullmatch(cleaned):
            raise JevDecisionEngineError(f"Invalid equity symbol: {value!r}")
        return cleaned

    @model_validator(mode="after")
    def _validate_pit_and_fields(self) -> Self:
        if type(self.allow_postwall_live) is not bool:
            raise PitIntegrityError("allow_postwall_live must be a strict bool")
        _format_utc_datetime(self.decision_ts_utc)
        _format_utc_datetime(self.signal_ts_utc)
        assert_pit_holdout_seal(self.decision_ts_utc, allow_postwall_live=self.allow_postwall_live)
        assert_pit_holdout_seal(self.signal_ts_utc, allow_postwall_live=self.allow_postwall_live)
        if self.signal_ts_utc.astimezone(UTC) > self.decision_ts_utc.astimezone(UTC):
            raise PitIntegrityError(
                f"Strict-PIT causality violated: signal_ts_utc "
                f"({_format_utc_datetime(self.signal_ts_utc)}) > decision_ts_utc "
                f"({_format_utc_datetime(self.decision_ts_utc)})"
            )

        _to_finite_decimal(self.ofi_5s, field_name="ofi_5s")
        ratio = _to_finite_decimal(self.one_sided_vol_ratio, field_name="one_sided_vol_ratio")
        if not (_ZERO <= ratio <= _ONE):
            raise JevDecisionEngineError(f"one_sided_vol_ratio must lie in [0, 1], got {ratio}")
        rvol = _to_finite_decimal(self.rvol_5s, field_name="rvol_5s")
        if rvol < _ZERO:
            raise JevDecisionEngineError(f"rvol_5s must be >= 0, got {rvol}")
        _to_finite_decimal(self.vwap_dist_natr, field_name="vwap_dist_natr")
        _to_finite_decimal(self.loo_centroid_margin, field_name="loo_centroid_margin")
        spread = _to_finite_decimal(self.entry_spread_bps, field_name="entry_spread_bps")
        if spread < _ZERO:
            raise JevDecisionEngineError(f"entry_spread_bps must be >= 0, got {spread}")
        return self


def _signal_age_seconds(signal: EarlyIgnitionSignal) -> Decimal:
    delta = signal.decision_ts_utc.astimezone(UTC) - signal.signal_ts_utc.astimezone(UTC)
    with localcontext(_DEC_CTX):
        return Decimal(str(delta.total_seconds()))


def _build_signal_kv_card(
    signal: EarlyIgnitionSignal, *, anonymization_salt: str
) -> KvDecisionCardPayload:
    """Build deterministic KV card; timestamp-driven FIT anonymization (<= FIT_END_CUTOFF_NY)."""
    age_sec = _signal_age_seconds(signal)
    if not _is_fit_window(signal.decision_ts_utc):
        display_row = signal.symbol
        kv_columns: tuple[str, ...] = (
            "track",
            "direction",
            "decision_ts_utc",
            "signal_ts_utc",
            "signal_age_seconds",
            "ofi_5s",
            "one_sided_vol_ratio",
            "rvol_5s",
            "vwap_dist_natr",
            "loo_centroid_margin",
            "entry_spread_bps",
            "mtf_agreement",
        )
        kv_row: dict[str, Any] = {
            "track": signal.track,
            "direction": signal.direction,
            "decision_ts_utc": signal.decision_ts_utc,
            "signal_ts_utc": signal.signal_ts_utc,
            "signal_age_seconds": age_sec,
            "ofi_5s": signal.ofi_5s,
            "one_sided_vol_ratio": signal.one_sided_vol_ratio,
            "rvol_5s": signal.rvol_5s,
            "vwap_dist_natr": signal.vwap_dist_natr,
            "loo_centroid_margin": signal.loo_centroid_margin,
            "entry_spread_bps": signal.entry_spread_bps,
            "mtf_agreement": signal.mtf_agreement,
        }
    else:
        # Pre-wall FIT mode: keyed-salt HMAC ticker anonymization + relative age only
        anon_tag = (
            hmac.new(
                anonymization_salt.encode("utf-8"),
                signal.symbol.encode("utf-8"),
                hashlib.sha256,
            )
            .hexdigest()[:12]
            .upper()
        )
        display_row = f"ISSUER_{anon_tag}"
        kv_columns = (
            "track",
            "direction",
            "signal_age_seconds",
            "ofi_5s",
            "one_sided_vol_ratio",
            "rvol_5s",
            "vwap_dist_natr",
            "loo_centroid_margin",
            "entry_spread_bps",
            "mtf_agreement",
        )
        kv_row = {
            "track": signal.track,
            "direction": signal.direction,
            "signal_age_seconds": age_sec,
            "ofi_5s": signal.ofi_5s,
            "one_sided_vol_ratio": signal.one_sided_vol_ratio,
            "rvol_5s": signal.rvol_5s,
            "vwap_dist_natr": signal.vwap_dist_natr,
            "loo_centroid_margin": signal.loo_centroid_margin,
            "entry_spread_bps": signal.entry_spread_bps,
            "mtf_agreement": signal.mtf_agreement,
        }

    return serialize_kv_decision_card(
        {display_row: kv_row},
        kv_columns,
        question=(
            f"Classify {display_row} ({signal.track}, {signal.direction}) as "
            "early-ignition meta-trend vs chase trap using strictly causal microstructure state."
        ),
        options=EARLY_IGNITION_OPTIONS,
    )


def _derive_early_ignition_verdict(
    signal: EarlyIgnitionSignal,
    policy: TrackMicrostructurePolicy,
    order_agg: BidirectionalOrderAggregation,
    calibrated_ev: CalibratedDecisionEv,
    mean_edge_bound: MeanEdgeConfidenceBound,
) -> tuple[DecisionVerdict, tuple[str, ...], Decimal, Decimal]:
    """Pure deterministic verdict derivation shared by builder and verifier."""
    with localcontext(_DEC_CTX):
        signed_ofi_5s = signal.ofi_5s if signal.direction == "LONG" else -signal.ofi_5s
        signed_vwap_dist_natr = (
            signal.vwap_dist_natr if signal.direction == "LONG" else -signal.vwap_dist_natr
        )

    chase_reasons: list[str] = []
    if signed_vwap_dist_natr > policy.max_vwap_dist_natr:
        chase_reasons.append(
            f"chase_vwap_overextended(signed_vwap_dist_natr="
            f"{_format_decimal_canonical(signed_vwap_dist_natr)} > "
            f"{_format_decimal_canonical(policy.max_vwap_dist_natr)})"
        )
    if signal.entry_spread_bps > policy.max_entry_spread_bps:
        chase_reasons.append(
            f"chase_spread_blowout(entry_spread_bps="
            f"{_format_decimal_canonical(signal.entry_spread_bps)} > "
            f"{_format_decimal_canonical(policy.max_entry_spread_bps)})"
        )
    if order_agg.status == "DECIDED" and order_agg.selected_option == "REJECT_CHASE_TRAP":
        chase_reasons.append("tdm_decided_reject_chase_trap")

    abstain_reasons: list[str] = []
    if order_agg.status != "DECIDED":
        abstain_reasons.append(f"order_aggregation_{order_agg.status.lower()}")
    if signed_ofi_5s < policy.min_signed_ofi_5s:
        abstain_reasons.append(
            f"insufficient_signed_ofi_5s({_format_decimal_canonical(signed_ofi_5s)} < "
            f"{_format_decimal_canonical(policy.min_signed_ofi_5s)})"
        )
    if signal.one_sided_vol_ratio < policy.min_one_sided_vol_ratio:
        abstain_reasons.append(
            f"insufficient_one_sided_vol_ratio("
            f"{_format_decimal_canonical(signal.one_sided_vol_ratio)} < "
            f"{_format_decimal_canonical(policy.min_one_sided_vol_ratio)})"
        )
    if signal.rvol_5s < policy.min_rvol_5s:
        abstain_reasons.append(
            f"insufficient_rvol_5s({_format_decimal_canonical(signal.rvol_5s)} < "
            f"{_format_decimal_canonical(policy.min_rvol_5s)})"
        )
    if signed_vwap_dist_natr < policy.min_vwap_dist_natr:
        abstain_reasons.append(
            f"below_vwap_ignition_floor({_format_decimal_canonical(signed_vwap_dist_natr)} < "
            f"{_format_decimal_canonical(policy.min_vwap_dist_natr)})"
        )
    if signal.loo_centroid_margin < policy.min_loo_centroid_margin:
        abstain_reasons.append(
            f"insufficient_loo_centroid_margin("
            f"{_format_decimal_canonical(signal.loo_centroid_margin)} < "
            f"{_format_decimal_canonical(policy.min_loo_centroid_margin)})"
        )
    if not calibrated_ev.edge_positive or calibrated_ev.bounded_risk_fraction <= _ZERO:
        abstain_reasons.append(
            f"non_positive_prior_shifted_ev(net_ev_bps="
            f"{_format_decimal_canonical(calibrated_ev.net_ev_bps)})"
        )
    if mean_edge_bound.mean_edge_lcb_bps <= _ZERO:
        abstain_reasons.append(
            f"mean_edge_lcb_non_positive(mean_edge_lcb_bps="
            f"{_format_decimal_canonical(mean_edge_bound.mean_edge_lcb_bps)})"
        )

    if chase_reasons:
        return "REJECT_CHASE_TRAP", tuple(chase_reasons), _ZERO, _ZERO
    if abstain_reasons:
        return "ABSTAIN_UNCERTAIN", tuple(abstain_reasons), _ZERO, _ZERO
    return (
        "DECIDE_EARLY_IGNITION",
        (
            f"qualified_{signal.track.lower()}_early_ignition",
            f"mean_edge_lcb_bps_positive({_format_decimal_canonical(mean_edge_bound.mean_edge_lcb_bps)})",
            f"prior_shifted_net_ev_bps_positive({_format_decimal_canonical(calibrated_ev.net_ev_bps)})",
        ),
        calibrated_ev.bounded_risk_fraction,
        calibrated_ev.bounded_notional_fraction,
    )


class JevDecisionReceipt(BaseModel):
    """Canonical SHA-256 + optional HMAC-SHA256 sealed paper-only Early-Ignition Receipt.

    Note: ``anonymization_salt`` is stored in the receipt for deterministic KV-card re-verification;
    FIT pseudonyms prevent LLM pretraining memorization, not adversarial reversal given the receipt.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.jev-decision-receipt.v1"] = "tier0.jev-decision-receipt.v1"
    paper_only: Literal[True] = True
    live_execution_enabled: Literal[False] = False
    order_eligible: Literal[False] = False
    semi_auto_confirmed: Literal[False] = False
    mac_broker_ports: Literal[0] = 0
    risk_py_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    symbol: str = Field(min_length=1)
    track: TrackName
    direction: TradeDirection
    decision_ts_utc: datetime
    signal_ts_utc: datetime
    allow_postwall_live: bool = False
    anonymization_salt: str = Field(min_length=16)
    extra_roundtrip_cost_bps: Decimal = Field(ge=_ZERO)
    verdict: DecisionVerdict
    verdict_reasons: tuple[str, ...]
    mtf_agreement: MtfAgreementTag | None
    advisory_risk_fraction: Decimal = Field(ge=_ZERO, le=MAX_ALLOWED_RISK_FRACTION)
    advisory_notional_fraction: Decimal = Field(ge=_ZERO, le=MAX_ALLOWED_NOTIONAL_FRACTION)
    signal: EarlyIgnitionSignal
    policy: TrackMicrostructurePolicy
    historical_base_rate_evidence: HistoricalBaseRateEvidence
    model_base_rate_evidence: ModelBaseRateEvidence
    kv_decision_card: KvDecisionCardPayload
    order_aggregation: BidirectionalOrderAggregation
    calibrated_probability: CalibratedProbability
    calibrated_ev: CalibratedDecisionEv
    calibration_rows: tuple[CalibrationTradeRow, ...]
    mean_edge_bound: MeanEdgeConfidenceBound
    conformal_interval: SplitConformalInterval
    context_metadata_allowlist: tuple[str, ...]
    blind_audit_payload: BlindAuditPayload | None = None
    blind_audit_provenance_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    tdm_firewall_receipt: TdmFirewallReceipt
    weight_integrity_receipt: WeightIntegrityReceipt | None = None
    receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    receipt_hmac_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _self_verify_structural_seal(self) -> Self:
        _verify_receipt_core(
            self,
            verify_live_risk_py=False,
            pinned_digest_registry=None,
            require_trusted_registry=False,
        )
        return self


def _receipt_seal_payload(receipt_fields: Mapping[str, Any]) -> dict[str, Any]:
    """Seal EVERY receipt field including calibration rows, LCB, & conformal attestation."""
    return {
        "schema_version": receipt_fields["schema_version"],
        "paper_only": receipt_fields["paper_only"],
        "live_execution_enabled": receipt_fields["live_execution_enabled"],
        "order_eligible": receipt_fields["order_eligible"],
        "semi_auto_confirmed": receipt_fields["semi_auto_confirmed"],
        "mac_broker_ports": receipt_fields["mac_broker_ports"],
        "risk_py_sha256": receipt_fields["risk_py_sha256"],
        "symbol": receipt_fields["symbol"],
        "track": receipt_fields["track"],
        "direction": receipt_fields["direction"],
        "decision_ts_utc": receipt_fields["decision_ts_utc"],
        "signal_ts_utc": receipt_fields["signal_ts_utc"],
        "allow_postwall_live": receipt_fields["allow_postwall_live"],
        "anonymization_salt": receipt_fields["anonymization_salt"],
        "extra_roundtrip_cost_bps": receipt_fields["extra_roundtrip_cost_bps"],
        "verdict": receipt_fields["verdict"],
        "verdict_reasons": receipt_fields["verdict_reasons"],
        "mtf_agreement": receipt_fields["mtf_agreement"],
        "advisory_risk_fraction": receipt_fields["advisory_risk_fraction"],
        "advisory_notional_fraction": receipt_fields["advisory_notional_fraction"],
        "signal": receipt_fields["signal"],
        "policy": receipt_fields["policy"],
        "historical_base_rate_evidence": receipt_fields["historical_base_rate_evidence"],
        "model_base_rate_evidence": receipt_fields["model_base_rate_evidence"],
        "kv_decision_card": receipt_fields["kv_decision_card"],
        "order_aggregation": receipt_fields["order_aggregation"],
        "calibrated_probability": receipt_fields["calibrated_probability"],
        "calibrated_ev": receipt_fields["calibrated_ev"],
        "calibration_rows": receipt_fields["calibration_rows"],
        "mean_edge_bound": receipt_fields["mean_edge_bound"],
        "conformal_interval": receipt_fields["conformal_interval"],
        "context_metadata_allowlist": receipt_fields["context_metadata_allowlist"],
        "blind_audit_payload": receipt_fields["blind_audit_payload"],
        "blind_audit_provenance_sha256": receipt_fields["blind_audit_provenance_sha256"],
        "tdm_firewall_receipt": receipt_fields["tdm_firewall_receipt"],
        "weight_integrity_receipt": receipt_fields["weight_integrity_receipt"],
    }


def _normalize_hmac_key(hmac_key: bytes | str) -> bytes:
    if isinstance(hmac_key, bytes):
        key_bytes = hmac_key
    elif isinstance(hmac_key, str):
        key_bytes = hmac_key.encode("utf-8")
    else:
        raise ReceiptVerificationError(
            f"hmac_key must be bytes or str, got {type(hmac_key).__name__}"
        )
    if len(key_bytes) < 16:
        raise ReceiptVerificationError("hmac_key must be at least 16 bytes")
    return key_bytes


def build_early_ignition_decision_card(
    signal: EarlyIgnitionSignal,
    *,
    forward_probs: Mapping[str, NumericInput],
    reverse_probs: Mapping[str, NumericInput],
    model_base_rate_evidence: ModelBaseRateEvidence,
    historical_base_rate_evidence: HistoricalBaseRateEvidence,
    win_payoff_bps: NumericInput,
    loss_payoff_bps: NumericInput,
    calibration_rows: Sequence[CalibrationTradeRow],
    calibration_horizon_seconds: int = DEFAULT_CALIBRATION_HORIZON_SECONDS,
    alpha: NumericInput = Decimal("0.10"),
    extra_roundtrip_cost_bps: NumericInput = _ZERO,
    max_flip_delta: NumericInput = DEFAULT_MAX_FLIP_DELTA,
    abstention_threshold: NumericInput = DEFAULT_ABSTENTION_THRESHOLD,
    kelly_fraction_scale: NumericInput = DEFAULT_FRACTIONAL_KELLY_SCALE,
    max_risk_fraction: NumericInput = DEFAULT_MAX_RISK_FRACTION,
    max_notional_fraction: NumericInput = DEFAULT_MAX_NOTIONAL_FRACTION,
    policy: TrackMicrostructurePolicy | None = None,
    tdm_source_url: str = "https://github.com/typesafe-ai/jev",
    tdm_source_kind: FirewallSourceKind = "jev_official",
    weight_integrity_receipt: WeightIntegrityReceipt | None = None,
    pinned_digest_registry: Mapping[str, str] | None = None,
    raw_context_metadata: Mapping[str, Any] | None = None,
    context_metadata_allowlist: Iterable[str] | None = None,
    anonymization_salt: str = _DEFAULT_FIT_ANONYMIZATION_SALT,
    use_mapie: bool = True,
    hmac_key: bytes | str | None = None,
) -> JevDecisionReceipt:
    """Build & seal a strict-PIT ADR-0048 Early-Ignition Meta-Trend Decision Receipt.

    Enforces non-loosening ADR-0048 ceilings/floors on every gate (policy, flip delta,
    abstention threshold, argmax-flip rejection, conformal/LCB alpha & horizon embargo,
    Kelly risk/notional caps), mandatory ``HistoricalBaseRateEvidence`` +
    ``ModelBaseRateEvidence`` cross-bound to the TDM identity and horizon, mandatory
    flat scalar/closed-enum allowlist with value-level label/date/FIT-ticker screening on
    ``raw_context_metadata``, mandatory caller-supplied trusted ``pinned_digest_registry``
    on ``local_calibrated_runtime``, predictor-bound sealed ``CalibrationTradeRow`` cohorts
    with finite-sample Azuma-Hoeffding ``MeanEdgeConfidenceBound`` gating + single-trade
    ``SplitConformalInterval`` reporting, and on-disk ``tier0_sota.risk`` SHA-256 integrity.
    """
    assert_paper_only_environment()
    risk_sha = verify_risk_py_integrity()

    if not isinstance(anonymization_salt, str) or len(anonymization_salt.strip()) < 16:
        raise JevDecisionEngineError("anonymization_salt must be a string of >= 16 characters")
    cleaned_salt = anonymization_salt.strip()

    if not isinstance(signal, EarlyIgnitionSignal):
        raise JevDecisionEngineError(
            f"signal must be an EarlyIgnitionSignal, got {type(signal).__name__}"
        )
    signal = EarlyIgnitionSignal.model_validate(
        _extract_model_fields(signal, EarlyIgnitionSignal, exc_cls=JevDecisionEngineError)
    )

    active_policy = default_policy_for_track(signal.track) if policy is None else policy
    if not isinstance(active_policy, TrackMicrostructurePolicy):
        raise JevDecisionEngineError("policy must be a TrackMicrostructurePolicy")
    active_policy = TrackMicrostructurePolicy.model_validate(
        _extract_model_fields(
            active_policy, TrackMicrostructurePolicy, exc_cls=JevDecisionEngineError
        )
    )
    if active_policy.track != signal.track:
        raise JevDecisionEngineError(
            f"Policy track {active_policy.track!r} does not match signal track {signal.track!r}"
        )
    _assert_policy_no_looser_than_default(active_policy)

    # Enforce strict non-loosening ceilings/floors on all bridge gates (P1-1)
    flip_dec = _to_finite_decimal(
        max_flip_delta, field_name="max_flip_delta", exc_cls=OrderAggregationError
    )
    if not (_ZERO < flip_dec <= DEFAULT_MAX_FLIP_DELTA):
        raise OrderAggregationError(
            f"max_flip_delta must lie in (0, {DEFAULT_MAX_FLIP_DELTA}], got {flip_dec}"
        )
    abstain_dec = _to_finite_decimal(
        abstention_threshold, field_name="abstention_threshold", exc_cls=OrderAggregationError
    )
    if not (_ZERO < abstain_dec <= DEFAULT_ABSTENTION_THRESHOLD):
        raise OrderAggregationError(
            f"abstention_threshold must lie in (0, {DEFAULT_ABSTENTION_THRESHOLD}], "
            f"got {abstain_dec}"
        )
    alpha_dec = _require_open_unit_interval(
        alpha, field_name="alpha", exc_cls=JevDecisionEngineError
    )
    if alpha_dec > MAX_CONFORMAL_ALPHA:
        raise JevDecisionEngineError(
            f"Conformal alpha must be <= {MAX_CONFORMAL_ALPHA} (>= 80% coverage), got {alpha_dec}"
        )
    if (
        type(calibration_horizon_seconds) is not int
        or calibration_horizon_seconds < MIN_CALIBRATION_HORIZON_SECONDS
    ):
        raise PitIntegrityError(
            f"calibration_horizon_seconds must be an int >= {MIN_CALIBRATION_HORIZON_SECONDS}"
        )

    age_sec = _signal_age_seconds(signal)
    if age_sec > Decimal(active_policy.max_signal_age_seconds):
        raise PitIntegrityError(
            f"Stale microstructure signal: age={_format_decimal_canonical(age_sec)}s > "
            f"max_signal_age_seconds={active_policy.max_signal_age_seconds}s"
        )

    # P1-E: Enforce official-org firewall + trusted pinned_digest_registry for local runtimes
    firewall_receipt = validate_tdm_source_firewall(tdm_source_url, source_kind=tdm_source_kind)
    if tdm_source_kind == "local_calibrated_runtime":
        if weight_integrity_receipt is None:
            raise WeightIntegrityError(
                "local_calibrated_runtime requires a pinned WeightIntegrityReceipt"
            )
        if pinned_digest_registry is None:
            raise WeightIntegrityError(
                "local_calibrated_runtime requires an explicit trusted pinned_digest_registry"
            )
        verify_weight_integrity_receipt(
            weight_integrity_receipt,
            pinned_digest_registry=pinned_digest_registry,
            require_pinned_registry=True,
        )
        if weight_integrity_receipt.firewall_receipt != firewall_receipt:
            raise WeightIntegrityError(
                "weight_integrity_receipt.firewall_receipt must match tdm_firewall_receipt"
            )
    elif weight_integrity_receipt is not None:
        if weight_integrity_receipt.firewall_receipt != firewall_receipt:
            raise WeightIntegrityError(
                "weight_integrity_receipt.firewall_receipt must match tdm_firewall_receipt"
            )
        verify_weight_integrity_receipt(
            weight_integrity_receipt,
            pinned_digest_registry=pinned_digest_registry,
            require_pinned_registry=True,
        )

    # P0-3, P1-2, P1-D, P2-4: Verify mandatory PIT historical & model base-rate evidence
    # with TDM model_id cross-binding and matched label/calibration horizon!
    expected_model_id = _expected_model_id_for_tdm(firewall_receipt, weight_integrity_receipt)
    verify_historical_base_rate_evidence(
        historical_base_rate_evidence,
        decision_ts_utc=signal.decision_ts_utc,
        expected_track=signal.track,
    )
    if historical_base_rate_evidence.label_horizon_seconds != calibration_horizon_seconds:
        raise PitIntegrityError(
            f"HistoricalBaseRateEvidence.label_horizon_seconds "
            f"({historical_base_rate_evidence.label_horizon_seconds}s) must match "
            f"calibration_horizon_seconds ({calibration_horizon_seconds}s)"
        )
    verify_model_base_rate_evidence(
        model_base_rate_evidence,
        decision_ts_utc=signal.decision_ts_utc,
        expected_track=signal.track,
        expected_model_id=expected_model_id,
    )
    if (
        historical_base_rate_evidence.allow_postwall_live
        or model_base_rate_evidence.allow_postwall_live
    ) and not signal.allow_postwall_live:
        raise PitIntegrityError("Post-wall base-rate evidence cannot be used for FIT decision")

    # P0-2, P1-A, P1-B, R4-P1-1: Mandatory closed-vocabulary string allowlist (subset of
    # DEFAULT_CONTEXT_METADATA_ALLOWLIST) + FIT-safe screening (closes custom-key/bool/int leaks)
    if context_metadata_allowlist is not None and isinstance(
        context_metadata_allowlist, (str, bytes)
    ):
        raise BlindAuditError(
            "context_metadata_allowlist must be an iterable of key names, not str/bytes"
        )
    eff_allowlist_set = (
        DEFAULT_CONTEXT_METADATA_ALLOWLIST
        if context_metadata_allowlist is None
        else frozenset(context_metadata_allowlist)
    )
    if not eff_allowlist_set:
        raise BlindAuditError("context_metadata_allowlist must be non-empty")
    for key_ok in eff_allowlist_set:
        if _is_forbidden_allowlist_metadata_key(key_ok):
            raise BlindAuditError(
                f"Forbidden/identifier/date key in context_metadata_allowlist: {key_ok!r}"
            )
        if key_ok not in DEFAULT_CONTEXT_METADATA_ENUMS:
            raise BlindAuditError(
                f"Key {key_ok!r} lacks a closed string enum vocabulary in "
                "DEFAULT_CONTEXT_METADATA_ENUMS"
            )
    sorted_allowlist = tuple(sorted(eff_allowlist_set))

    is_fit = _is_fit_window(signal.decision_ts_utc)
    blind_payload: BlindAuditPayload | None = None
    blind_provenance_sha: str | None = None
    if raw_context_metadata is not None:
        blind_payload = prepare_blind_audit_payload(
            raw_context_metadata,
            allowed_feature_keys=sorted_allowlist,
            strict_scalar_allowlist=True,
            allowed_value_enums=DEFAULT_CONTEXT_METADATA_ENUMS,
            forbid_dates=True,
            fit_window=is_fit,
            forbidden_symbol=signal.symbol if is_fit else None,
        )
        assert_no_sealed_holdout_evidence(
            blind_payload.sanitized_payload,
            allow_postwall_live=signal.allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"EarlyIgnitionDecisionCard[{signal.symbol}]",
        )
        blind_provenance_sha = blind_payload.blind_audit_provenance_sha256

    if not isinstance(forward_probs, Mapping) or not isinstance(reverse_probs, Mapping):
        raise OrderAggregationError("forward_probs and reverse_probs must be mappings")
    expected_opts = set(EARLY_IGNITION_OPTIONS)
    if set(forward_probs.keys()) != expected_opts or set(reverse_probs.keys()) != expected_opts:
        raise OrderAggregationError(
            f"forward_probs and reverse_probs must have exact keys {sorted(expected_opts)}"
        )

    kv_card = _build_signal_kv_card(signal, anonymization_salt=cleaned_salt)
    order_agg = aggregate_bidirectional_order(
        forward_probs,
        reverse_probs,
        max_flip_delta=flip_dec,
        abstention_threshold=abstain_dec,
        fail_on_argmax_flip=True,
        forward_question_fingerprint=kv_card.forward_question_fingerprint,
        reverse_question_fingerprint=kv_card.reverse_question_fingerprint,
    )

    extra_cost = _to_finite_decimal(
        extra_roundtrip_cost_bps,
        field_name="extra_roundtrip_cost_bps",
        exc_cls=PriorShiftCalibrationError,
    )
    if extra_cost < _ZERO:
        raise PriorShiftCalibrationError(f"extra_roundtrip_cost_bps must be >= 0, got {extra_cost}")
    with localcontext(_DEC_CTX):
        total_cost_bps = signal.entry_spread_bps + extra_cost

    raw_ignition_p = order_agg.averaged_probs["DECIDE_EARLY_IGNITION"]
    calibrated_prob = prior_shift_probability(
        raw_ignition_p,
        base_rate_evidence=historical_base_rate_evidence,
        model_base_rate_evidence=model_base_rate_evidence,
        source_id=f"{firewall_receipt.org}/{firewall_receipt.repo}",
        calibration_regime=f"{signal.track.lower()}_historical_base_rate",
    )
    calibrated_ev = compute_calibrated_decision_ev(
        calibrated_prob,
        win_payoff_bps=win_payoff_bps,
        loss_payoff_bps=loss_payoff_bps,
        roundtrip_cost_bps=total_cost_bps,
        kelly_fraction_scale=kelly_fraction_scale,
        max_risk_fraction=max_risk_fraction,
        max_notional_fraction=max_notional_fraction,
    )

    # P1-F: Evaluate predictor-bound sealed CalibrationTradeRow cohort once for BOTH
    # MeanEdgeConfidenceBound (DECIDE gate) and payoff-aligned SplitConformalInterval (report)!
    evaluated_cal = _evaluate_calibration_trade_rows(
        calibration_rows,
        model_base_rate=model_base_rate_evidence.empirical_model_base_rate,
        historical_base_rate=historical_base_rate_evidence.empirical_base_rate,
        decision_ts_utc=signal.decision_ts_utc,
        calibration_horizon_seconds=calibration_horizon_seconds,
        allow_postwall_live=signal.allow_postwall_live,
        current_win_payoff_bps=calibrated_ev.win_payoff_bps,
        current_loss_payoff_bps=calibrated_ev.loss_payoff_bps,
        current_roundtrip_cost_bps=calibrated_ev.roundtrip_cost_bps,
    )
    mean_edge_bound = compute_mean_edge_confidence_bound(
        calibration_rows=evaluated_cal["rows"],
        model_base_rate_evidence=model_base_rate_evidence,
        historical_base_rate_evidence=historical_base_rate_evidence,
        current_point_ev_bps=calibrated_ev.net_ev_bps,
        current_win_payoff_bps=calibrated_ev.win_payoff_bps,
        current_loss_payoff_bps=calibrated_ev.loss_payoff_bps,
        current_roundtrip_cost_bps=calibrated_ev.roundtrip_cost_bps,
        decision_ts_utc=signal.decision_ts_utc,
        track=signal.track,
        alpha=alpha_dec,
        calibration_horizon_seconds=calibration_horizon_seconds,
        allow_postwall_live=signal.allow_postwall_live,
    )
    conformal_interval = compute_split_conformal_interval(
        point_pred_bps=calibrated_ev.net_ev_bps,
        calibration_predictions_bps=evaluated_cal["aligned_preds"],
        calibration_outcomes_bps=evaluated_cal["aligned_outcomes"],
        calibration_timestamps_utc=evaluated_cal["start_utcs"],
        decision_ts_utc=signal.decision_ts_utc,
        alpha=alpha_dec,
        calibration_horizon_seconds=calibration_horizon_seconds,
        track=signal.track,
        allow_postwall_live=signal.allow_postwall_live,
        allow_zero_quantile=False,
        use_mapie=use_mapie,
    )

    verdict, verdict_reasons, advisory_risk, advisory_notional = _derive_early_ignition_verdict(
        signal, active_policy, order_agg, calibrated_ev, mean_edge_bound
    )

    seal_fields: dict[str, Any] = {
        "schema_version": "tier0.jev-decision-receipt.v1",
        "paper_only": True,
        "live_execution_enabled": False,
        "order_eligible": False,
        "semi_auto_confirmed": False,
        "mac_broker_ports": 0,
        "risk_py_sha256": risk_sha,
        "symbol": signal.symbol,
        "track": signal.track,
        "direction": signal.direction,
        "decision_ts_utc": signal.decision_ts_utc,
        "signal_ts_utc": signal.signal_ts_utc,
        "allow_postwall_live": signal.allow_postwall_live,
        "anonymization_salt": cleaned_salt,
        "extra_roundtrip_cost_bps": extra_cost,
        "verdict": verdict,
        "verdict_reasons": verdict_reasons,
        "mtf_agreement": signal.mtf_agreement,
        "advisory_risk_fraction": advisory_risk,
        "advisory_notional_fraction": advisory_notional,
        "signal": signal,
        "policy": active_policy,
        "historical_base_rate_evidence": historical_base_rate_evidence,
        "model_base_rate_evidence": model_base_rate_evidence,
        "kv_decision_card": kv_card,
        "order_aggregation": order_agg,
        "calibrated_probability": calibrated_prob,
        "calibrated_ev": calibrated_ev,
        "calibration_rows": evaluated_cal["rows"],
        "mean_edge_bound": mean_edge_bound,
        "conformal_interval": conformal_interval,
        "context_metadata_allowlist": sorted_allowlist,
        "blind_audit_payload": blind_payload,
        "blind_audit_provenance_sha256": blind_provenance_sha,
        "tdm_firewall_receipt": firewall_receipt,
        "weight_integrity_receipt": weight_integrity_receipt,
    }
    receipt_sha = canonical_sha256(_receipt_seal_payload(seal_fields))
    receipt_hmac: str | None = None
    if hmac_key is not None:
        key_bytes = _normalize_hmac_key(hmac_key)
        receipt_hmac = hmac.new(key_bytes, receipt_sha.encode("utf-8"), hashlib.sha256).hexdigest()

    return JevDecisionReceipt(
        risk_py_sha256=risk_sha,
        symbol=signal.symbol,
        track=signal.track,
        direction=signal.direction,
        decision_ts_utc=signal.decision_ts_utc,
        signal_ts_utc=signal.signal_ts_utc,
        allow_postwall_live=signal.allow_postwall_live,
        anonymization_salt=cleaned_salt,
        extra_roundtrip_cost_bps=extra_cost,
        verdict=verdict,
        verdict_reasons=verdict_reasons,
        mtf_agreement=signal.mtf_agreement,
        advisory_risk_fraction=advisory_risk,
        advisory_notional_fraction=advisory_notional,
        signal=signal,
        policy=active_policy,
        historical_base_rate_evidence=historical_base_rate_evidence,
        model_base_rate_evidence=model_base_rate_evidence,
        kv_decision_card=kv_card,
        order_aggregation=order_agg,
        calibrated_probability=calibrated_prob,
        calibrated_ev=calibrated_ev,
        calibration_rows=evaluated_cal["rows"],
        mean_edge_bound=mean_edge_bound,
        conformal_interval=conformal_interval,
        context_metadata_allowlist=sorted_allowlist,
        blind_audit_payload=blind_payload,
        blind_audit_provenance_sha256=blind_provenance_sha,
        tdm_firewall_receipt=firewall_receipt,
        weight_integrity_receipt=weight_integrity_receipt,
        receipt_sha256=receipt_sha,
        receipt_hmac_sha256=receipt_hmac,
    )


def _verify_receipt_core(
    receipt: JevDecisionReceipt,
    *,
    verify_live_risk_py: bool,
    pinned_digest_registry: Mapping[str, str] | None = None,
    require_trusted_registry: bool = False,
) -> str:
    """Re-verify every sub-receipt, non-loosening gate bound, predictor-bound LCB, & SHA-256."""
    if not isinstance(receipt, JevDecisionReceipt):
        raise ReceiptVerificationError(f"Expected JevDecisionReceipt, got {type(receipt).__name__}")
    if receipt.schema_version != "tier0.jev-decision-receipt.v1":
        raise ReceiptVerificationError("Invalid JevDecisionReceipt.schema_version")
    if (
        receipt.paper_only is not True
        or receipt.live_execution_enabled is not False
        or receipt.order_eligible is not False
        or receipt.semi_auto_confirmed is not False
        or type(receipt.mac_broker_ports) is not int
        or receipt.mac_broker_ports != 0
    ):
        raise ReceiptVerificationError("JevDecisionReceipt paper-only safety locks violated")

    if not _safe_compare_digest(receipt.risk_py_sha256, IMMUTABLE_RISK_PY_SHA256):
        raise ReceiptVerificationError("JevDecisionReceipt.risk_py_sha256 mismatch")
    if verify_live_risk_py:
        verify_risk_py_integrity()

    if (
        not isinstance(receipt.anonymization_salt, str)
        or len(receipt.anonymization_salt.strip()) < 16
    ):
        raise ReceiptVerificationError("JevDecisionReceipt.anonymization_salt invalid")

    if not isinstance(receipt.signal, EarlyIgnitionSignal):
        raise ReceiptVerificationError("JevDecisionReceipt.signal must be EarlyIgnitionSignal")
    recomp_signal = EarlyIgnitionSignal.model_validate(
        _extract_model_fields(receipt.signal, EarlyIgnitionSignal, exc_cls=ReceiptVerificationError)
    )
    if recomp_signal != receipt.signal:
        raise ReceiptVerificationError("JevDecisionReceipt.signal normalization/content mismatch")

    if not isinstance(receipt.policy, TrackMicrostructurePolicy):
        raise ReceiptVerificationError(
            "JevDecisionReceipt.policy must be TrackMicrostructurePolicy"
        )
    recomp_policy = TrackMicrostructurePolicy.model_validate(
        _extract_model_fields(
            receipt.policy, TrackMicrostructurePolicy, exc_cls=ReceiptVerificationError
        )
    )
    if recomp_policy != receipt.policy or recomp_policy.track != recomp_signal.track:
        raise ReceiptVerificationError("JevDecisionReceipt.policy mismatch with signal track")
    _assert_policy_no_looser_than_default(recomp_policy)

    if (
        receipt.symbol != recomp_signal.symbol
        or receipt.track != recomp_signal.track
        or receipt.direction != recomp_signal.direction
        or receipt.decision_ts_utc.astimezone(UTC) != recomp_signal.decision_ts_utc.astimezone(UTC)
        or receipt.signal_ts_utc.astimezone(UTC) != recomp_signal.signal_ts_utc.astimezone(UTC)
        or receipt.allow_postwall_live is not recomp_signal.allow_postwall_live
        or receipt.mtf_agreement != recomp_signal.mtf_agreement
    ):
        raise ReceiptVerificationError(
            "JevDecisionReceipt top-level metadata disagrees with signal"
        )

    if _signal_age_seconds(recomp_signal) > Decimal(recomp_policy.max_signal_age_seconds):
        raise PitIntegrityError("JevDecisionReceipt signal exceeds policy max_signal_age_seconds")

    # P1-E: Verify firewall & mandatory trusted pinned_digest_registry binding for local runtimes
    verify_tdm_firewall_receipt(receipt.tdm_firewall_receipt)
    if receipt.tdm_firewall_receipt.source_kind == "local_calibrated_runtime":
        if receipt.weight_integrity_receipt is None:
            raise WeightIntegrityError(
                "local_calibrated_runtime receipt missing WeightIntegrityReceipt"
            )
        if not receipt.weight_integrity_receipt.pinned_registry_verified:
            raise WeightIntegrityError(
                "local_calibrated_runtime receipt requires pinned_registry_verified=True"
            )
        verify_weight_integrity_receipt(
            receipt.weight_integrity_receipt,
            pinned_digest_registry=pinned_digest_registry,
            require_pinned_registry=require_trusted_registry,
        )
        if receipt.weight_integrity_receipt.firewall_receipt != receipt.tdm_firewall_receipt:
            raise WeightIntegrityError(
                "weight_integrity_receipt.firewall_receipt != tdm_firewall_receipt"
            )
    elif receipt.weight_integrity_receipt is not None:
        raise WeightIntegrityError(
            "weight_integrity_receipt.firewall_receipt != tdm_firewall_receipt"
        )

    # P0-3, P0-4, P1-2, P1-D: Verify mandatory historical & model base-rate evidence + model_id
    expected_model_id = _expected_model_id_for_tdm(
        receipt.tdm_firewall_receipt, receipt.weight_integrity_receipt
    )
    verify_historical_base_rate_evidence(
        receipt.historical_base_rate_evidence,
        decision_ts_utc=recomp_signal.decision_ts_utc,
        expected_track=recomp_signal.track,
    )
    verify_model_base_rate_evidence(
        receipt.model_base_rate_evidence,
        decision_ts_utc=recomp_signal.decision_ts_utc,
        expected_track=recomp_signal.track,
        expected_model_id=expected_model_id,
    )
    if (
        receipt.historical_base_rate_evidence.allow_postwall_live
        or receipt.model_base_rate_evidence.allow_postwall_live
    ) and not recomp_signal.allow_postwall_live:
        raise PitIntegrityError("Post-wall base-rate evidence bound to FIT receipt")

    expected_kv = _build_signal_kv_card(
        recomp_signal, anonymization_salt=receipt.anonymization_salt.strip()
    )
    if not isinstance(receipt.kv_decision_card, KvDecisionCardPayload) or (
        receipt.kv_decision_card != expected_kv
    ):
        raise ReceiptVerificationError("JevDecisionReceipt kv_decision_card content mismatch")

    agg = receipt.order_aggregation
    if not isinstance(agg, BidirectionalOrderAggregation):
        raise ReceiptVerificationError("Invalid order_aggregation type")
    if set(agg.forward_probs.keys()) != set(EARLY_IGNITION_OPTIONS):
        raise ReceiptVerificationError("order_aggregation options mismatch")
    # P1-1 & P2-3: Verify non-loosening aggregation gate caps (including sum_tolerance)!
    if agg.max_flip_delta > DEFAULT_MAX_FLIP_DELTA:
        raise ReceiptVerificationError("order_aggregation loosens max_flip_delta")
    if agg.abstention_threshold > DEFAULT_ABSTENTION_THRESHOLD:
        raise ReceiptVerificationError("order_aggregation loosens abstention_threshold")
    if agg.sum_tolerance > DEFAULT_PROB_SUM_TOLERANCE:
        raise ReceiptVerificationError("order_aggregation loosens sum_tolerance")
    if agg.fail_on_argmax_flip is not True:
        raise ReceiptVerificationError("order_aggregation disables fail_on_argmax_flip")

    recomp_agg = aggregate_bidirectional_order(
        agg.forward_probs,
        agg.reverse_probs,
        max_flip_delta=agg.max_flip_delta,
        abstention_threshold=agg.abstention_threshold,
        sum_tolerance=agg.sum_tolerance,
        fail_on_argmax_flip=agg.fail_on_argmax_flip,
        forward_question_fingerprint=expected_kv.forward_question_fingerprint,
        reverse_question_fingerprint=expected_kv.reverse_question_fingerprint,
    )
    if recomp_agg != agg:
        raise ReceiptVerificationError("JevDecisionReceipt order_aggregation content mismatch")

    verify_calibrated_probability(receipt.calibrated_probability)
    verify_calibrated_decision_ev(receipt.calibrated_ev)
    if receipt.calibrated_ev.allow_unattested_shift is not False:
        raise ReceiptVerificationError("JevDecisionReceipt forbids allow_unattested_shift=True")

    expected_source_id = f"{receipt.tdm_firewall_receipt.org}/{receipt.tdm_firewall_receipt.repo}"
    expected_regime = f"{recomp_signal.track.lower()}_historical_base_rate"
    if (
        receipt.calibrated_probability.raw_p != recomp_agg.averaged_probs["DECIDE_EARLY_IGNITION"]
        or receipt.calibrated_probability.base_rate_evidence
        != receipt.historical_base_rate_evidence
        or receipt.calibrated_probability.model_base_rate_evidence
        != receipt.model_base_rate_evidence
        or receipt.calibrated_probability.historical_base_rate
        != receipt.historical_base_rate_evidence.empirical_base_rate
        or receipt.calibrated_probability.model_base_rate
        != receipt.model_base_rate_evidence.empirical_model_base_rate
        or receipt.calibrated_probability.source_id != expected_source_id
        or receipt.calibrated_probability.calibration_regime != expected_regime
    ):
        raise ReceiptVerificationError(
            "JevDecisionReceipt calibrated_probability cross-pillar binding mismatch"
        )

    extra_cost = _to_finite_decimal(
        receipt.extra_roundtrip_cost_bps,
        field_name="extra_roundtrip_cost_bps",
        exc_cls=ReceiptVerificationError,
    )
    if extra_cost < _ZERO:
        raise ReceiptVerificationError("extra_roundtrip_cost_bps must be >= 0")
    with localcontext(_DEC_CTX):
        expected_total_cost = recomp_signal.entry_spread_bps + extra_cost
        expected_payoff_span = (
            receipt.calibrated_ev.win_payoff_bps + receipt.calibrated_ev.loss_payoff_bps
        )
    if (
        receipt.calibrated_ev.calibrated_probability != receipt.calibrated_probability
        or receipt.calibrated_ev.roundtrip_cost_bps != expected_total_cost
    ):
        raise ReceiptVerificationError(
            "JevDecisionReceipt calibrated_ev cost or probability binding mismatch"
        )

    # P1-F & P2-4: Re-verify sealed CalibrationTradeRow cohort, horizon binding, MeanEdgeLCB,
    # AND exact binding of SplitConformalInterval predictions/outcomes/residuals to the predictor!
    verify_split_conformal_interval(
        receipt.conformal_interval,
        expected_point_pred_bps=receipt.calibrated_ev.net_ev_bps,
        expected_decision_ts_utc=recomp_signal.decision_ts_utc,
        expected_allow_postwall_live=recomp_signal.allow_postwall_live,
        expected_track=recomp_signal.track,
        max_alpha=MAX_CONFORMAL_ALPHA,
        min_horizon_seconds=MIN_CALIBRATION_HORIZON_SECONDS,
        forbid_zero_quantile=True,
    )
    verify_mean_edge_confidence_bound(
        receipt.mean_edge_bound,
        expected_track=recomp_signal.track,
        expected_decision_ts_utc=recomp_signal.decision_ts_utc,
        expected_allow_postwall_live=recomp_signal.allow_postwall_live,
        expected_point_ev_bps=receipt.calibrated_ev.net_ev_bps,
        expected_payoff_span_bps=expected_payoff_span,
        max_alpha=MAX_CONFORMAL_ALPHA,
        min_horizon_seconds=MIN_CALIBRATION_HORIZON_SECONDS,
    )
    cal_horizon = receipt.conformal_interval.calibration_horizon_seconds
    if (
        receipt.mean_edge_bound.calibration_horizon_seconds != cal_horizon
        or receipt.historical_base_rate_evidence.label_horizon_seconds != cal_horizon
    ):
        raise PitIntegrityError(
            "Horizon mismatch across HistoricalBaseRateEvidence, MeanEdgeConfidenceBound, "
            "and SplitConformalInterval"
        )
    if receipt.mean_edge_bound.alpha != receipt.conformal_interval.alpha:
        raise ReceiptVerificationError(
            "MeanEdgeConfidenceBound.alpha must equal SplitConformalInterval.alpha"
        )

    evaluated_cal = _evaluate_calibration_trade_rows(
        receipt.calibration_rows,
        model_base_rate=receipt.model_base_rate_evidence.empirical_model_base_rate,
        historical_base_rate=receipt.historical_base_rate_evidence.empirical_base_rate,
        decision_ts_utc=recomp_signal.decision_ts_utc,
        calibration_horizon_seconds=cal_horizon,
        allow_postwall_live=recomp_signal.allow_postwall_live,
        current_win_payoff_bps=receipt.calibrated_ev.win_payoff_bps,
        current_loss_payoff_bps=receipt.calibrated_ev.loss_payoff_bps,
        current_roundtrip_cost_bps=receipt.calibrated_ev.roundtrip_cost_bps,
    )
    recomp_mean_edge = compute_mean_edge_confidence_bound(
        calibration_rows=evaluated_cal["rows"],
        model_base_rate_evidence=receipt.model_base_rate_evidence,
        historical_base_rate_evidence=receipt.historical_base_rate_evidence,
        current_point_ev_bps=receipt.calibrated_ev.net_ev_bps,
        current_win_payoff_bps=receipt.calibrated_ev.win_payoff_bps,
        current_loss_payoff_bps=receipt.calibrated_ev.loss_payoff_bps,
        current_roundtrip_cost_bps=receipt.calibrated_ev.roundtrip_cost_bps,
        decision_ts_utc=recomp_signal.decision_ts_utc,
        track=recomp_signal.track,
        alpha=receipt.mean_edge_bound.alpha,
        calibration_horizon_seconds=cal_horizon,
        allow_postwall_live=recomp_signal.allow_postwall_live,
    )
    if recomp_mean_edge != receipt.mean_edge_bound:
        raise ReceiptVerificationError(
            "JevDecisionReceipt mean_edge_bound disagrees with sealed calibration_rows"
        )

    exp_ts_sha = canonical_sha256([_format_utc_datetime(ts) for ts in evaluated_cal["start_utcs"]])
    exp_preds_sha = canonical_sha256(evaluated_cal["aligned_preds"])
    exp_outs_sha = canonical_sha256(evaluated_cal["aligned_outcomes"])
    with localcontext(_DEC_CTX):
        exp_sorted_res = tuple(
            sorted(
                abs(y - y_hat)
                for y, y_hat in zip(
                    evaluated_cal["aligned_outcomes"],
                    evaluated_cal["aligned_preds"],
                    strict=True,
                )
            )
        )
    if (
        receipt.conformal_interval.n_calibration != len(evaluated_cal["rows"])
        or receipt.conformal_interval.calibration_window_start_utc.astimezone(UTC)
        != evaluated_cal["window_start"]
        or receipt.conformal_interval.calibration_window_end_utc.astimezone(UTC)
        != evaluated_cal["window_end"]
        or not _safe_compare_digest(
            receipt.conformal_interval.calibration_timestamps_sha256, exp_ts_sha
        )
        or not _safe_compare_digest(
            receipt.conformal_interval.calibration_predictions_sha256, exp_preds_sha
        )
        or not _safe_compare_digest(
            receipt.conformal_interval.calibration_outcomes_sha256, exp_outs_sha
        )
        or receipt.conformal_interval.calibration_sorted_residuals_bps != exp_sorted_res
    ):
        raise ReceiptVerificationError(
            "SplitConformalInterval is not bound to sealed predictor calibration_rows"
        )

    if not receipt.context_metadata_allowlist:
        raise ReceiptVerificationError("context_metadata_allowlist must be non-empty")
    allowlist_frozen = frozenset(receipt.context_metadata_allowlist)
    for k_ok in allowlist_frozen:
        if _is_forbidden_allowlist_metadata_key(k_ok):
            raise ReceiptVerificationError(
                f"Forbidden/identifier/date key in context_metadata_allowlist: {k_ok!r}"
            )
        if k_ok not in DEFAULT_CONTEXT_METADATA_ENUMS:
            raise ReceiptVerificationError(
                f"Key {k_ok!r} in context_metadata_allowlist lacks a closed enum vocabulary in "
                "DEFAULT_CONTEXT_METADATA_ENUMS"
            )

    is_fit = _is_fit_window(recomp_signal.decision_ts_utc)
    if receipt.blind_audit_payload is not None:
        verify_blind_audit_payload(
            receipt.blind_audit_payload,
            required_allowlist=allowlist_frozen,
            require_strict_scalar=True,
            allowed_value_enums=DEFAULT_CONTEXT_METADATA_ENUMS,
            forbid_dates=True,
            fit_window=is_fit,
            forbidden_symbol=recomp_signal.symbol if is_fit else None,
        )
        assert_no_sealed_holdout_evidence(
            receipt.blind_audit_payload.sanitized_payload,
            allow_postwall_live=recomp_signal.allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"VerifyReceipt[{recomp_signal.symbol}]",
        )
        if not _safe_compare_digest(
            receipt.blind_audit_provenance_sha256,
            receipt.blind_audit_payload.blind_audit_provenance_sha256,
        ):
            raise ReceiptVerificationError("blind_audit_provenance_sha256 disagrees with payload")
    elif receipt.blind_audit_provenance_sha256 is not None:
        raise ReceiptVerificationError(
            "blind_audit_provenance_sha256 present without stored blind_audit_payload"
        )

    exp_verdict, exp_reasons, exp_risk, exp_notional = _derive_early_ignition_verdict(
        recomp_signal,
        recomp_policy,
        recomp_agg,
        receipt.calibrated_ev,
        receipt.mean_edge_bound,
    )
    if (
        receipt.verdict != exp_verdict
        or receipt.verdict_reasons != exp_reasons
        or receipt.advisory_risk_fraction != exp_risk
        or receipt.advisory_notional_fraction != exp_notional
    ):
        raise ReceiptVerificationError(
            f"JevDecisionReceipt derived verdict mismatch: expected "
            f"({exp_verdict}, risk={exp_risk}, notional={exp_notional}), got "
            f"({receipt.verdict}, risk={receipt.advisory_risk_fraction}, "
            f"notional={receipt.advisory_notional_fraction})"
        )

    expected_sha = canonical_sha256(
        _receipt_seal_payload(
            _extract_model_fields(receipt, JevDecisionReceipt, exc_cls=ReceiptVerificationError)
        )
    )
    if not _safe_compare_digest(receipt.receipt_sha256, expected_sha):
        raise ReceiptVerificationError("JevDecisionReceipt SHA-256 seal mismatch")
    return expected_sha


def verify_decision_receipt(
    receipt: JevDecisionReceipt,
    *,
    hmac_key: bytes | str | None = None,
    require_hmac: bool = False,
    verify_live_risk_py: bool = True,
    pinned_digest_registry: Mapping[str, str] | None = None,
) -> bool:
    """Verify full cryptographic, PIT, trusted weight-registry, LCB, & verdict invariants."""
    assert_paper_only_environment()
    if type(require_hmac) is not bool or type(verify_live_risk_py) is not bool:
        raise ReceiptVerificationError("require_hmac and verify_live_risk_py must be strict bools")

    expected_sha = _verify_receipt_core(
        receipt,
        verify_live_risk_py=verify_live_risk_py,
        pinned_digest_registry=pinned_digest_registry,
        require_trusted_registry=True,
    )

    if receipt.receipt_hmac_sha256 is not None and hmac_key is None:
        raise ReceiptVerificationError(
            "Receipt carries an HMAC-SHA256 seal; hmac_key is required for verification"
        )
    if require_hmac and hmac_key is None:
        raise ReceiptVerificationError("require_hmac=True requires a non-None hmac_key")
    if hmac_key is not None:
        key_bytes = _normalize_hmac_key(hmac_key)
        expected_hmac = hmac.new(
            key_bytes, expected_sha.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not _safe_compare_digest(receipt.receipt_hmac_sha256, expected_hmac):
            raise ReceiptVerificationError("JevDecisionReceipt HMAC-SHA256 seal mismatch")
    return True


__all__ = [
    "ABSTAIN_OPTION",
    "ALLOWED_CALIBRATED_LOCAL_RUNTIME_REPOS",
    "BANNED_TDM_REPOS",
    "BLOCKLISTED_PROXY_DOMAIN",
    "BLOCKLISTED_PROXY_ORG",
    "BidirectionalOrderAggregation",
    "BlindAuditError",
    "BlindAuditPayload",
    "CalibratedDecisionEv",
    "CalibratedProbability",
    "CalibratedRuntimeProfile",
    "CalibrationBin",
    "CalibrationTradeRow",
    "ConformalBackend",
    "DEFAULT_ABSTENTION_THRESHOLD",
    "DEFAULT_CALIBRATION_HORIZON_SECONDS",
    "DEFAULT_CONTEXT_METADATA_ALLOWLIST",
    "DEFAULT_CONTEXT_METADATA_ENUMS",
    "DEFAULT_FRACTIONAL_KELLY_SCALE",
    "DEFAULT_MAX_FLIP_DELTA",
    "DEFAULT_MAX_NOTIONAL_FRACTION",
    "DEFAULT_MAX_RISK_FRACTION",
    "DEFAULT_PROB_SUM_TOLERANCE",
    "DecisionVerdict",
    "DeterministicMathAudit",
    "DeterministicMathMismatchError",
    "EARLY_IGNITION_OPTIONS",
    "EarlyIgnitionSignal",
    "EceReport",
    "FirewallSourceKind",
    "FirewallViolationError",
    "HistoricalBaseRateEvidence",
    "HistoricalPriorShiftCalibrator",
    "IMMUTABLE_RISK_PY_SHA256",
    "JevDecisionEngineError",
    "JevDecisionReceipt",
    "KvDecisionCardPayload",
    "LIVE_EXECUTION_ENABLED",
    "MAC_BROKER_PORTS",
    "MAX_ALLOWED_NOTIONAL_FRACTION",
    "MAX_ALLOWED_RISK_FRACTION",
    "MAX_CARD_MATH_TOLERANCE_BPS",
    "MAX_CARD_MATH_TOLERANCE_PCT",
    "MAX_CARD_MATH_TOLERANCE_R",
    "MAX_CONFORMAL_ALPHA",
    "MAX_FRACTIONAL_KELLY_CAP",
    "MAX_PAYOFF_BPS",
    "MIN_BASE_RATE_OBSERVATIONS",
    "MIN_CALIBRATION_HORIZON_SECONDS",
    "MeanEdgeConfidenceBound",
    "MetricVerificationItem",
    "ModelBaseRateEvidence",
    "MtfAgreementTag",
    "OFFICIAL_JEV_ORG",
    "ORDER_ELIGIBLE",
    "OrderAggregationError",
    "OrderAggregationStatus",
    "PAPER_ONLY",
    "PitIntegrityError",
    "PriorShiftCalibrationError",
    "ReceiptVerificationError",
    "SCHEMA_VERSION",
    "SEMI_AUTO_CONFIRMED",
    "SplitConformalInterval",
    "TRACK_1_DEFAULT_POLICY",
    "TRACK_2_DEFAULT_POLICY",
    "TabularSerializationError",
    "TdmFirewallReceipt",
    "TrackMicrostructurePolicy",
    "TrackName",
    "TradeDirection",
    "UnshiftedProbabilityError",
    "WeightEvidenceMode",
    "WeightIntegrityError",
    "WeightIntegrityReceipt",
    "aggregate_bidirectional_order",
    "assert_paper_only_environment",
    "build_early_ignition_decision_card",
    "build_historical_base_rate_evidence",
    "build_model_base_rate_evidence",
    "canonical_serialize",
    "canonical_sha256",
    "compute_calibrated_decision_ev",
    "compute_ece",
    "compute_mean_edge_confidence_bound",
    "compute_split_conformal_interval",
    "default_policy_for_track",
    "prepare_blind_audit_payload",
    "prior_shift_probability",
    "serialize_kv_decision_card",
    "validate_tdm_source_firewall",
    "verify_bidirectional_order_aggregation",
    "verify_blind_audit_payload",
    "verify_calibrated_decision_ev",
    "verify_calibrated_probability",
    "verify_decision_receipt",
    "verify_deterministic_card_math",
    "verify_historical_base_rate_evidence",
    "verify_mean_edge_confidence_bound",
    "verify_model_base_rate_evidence",
    "verify_risk_py_integrity",
    "verify_split_conformal_interval",
    "verify_tdm_firewall_receipt",
    "verify_tdm_weight_integrity",
    "verify_weight_integrity_receipt",
]
