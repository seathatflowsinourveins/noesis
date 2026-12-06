"""Offline synthetic decision-card research interface (Item 567).

Strictly offline and advisory-only (veto/downsize semantics):
- Zero trading, broker, order, alert eligibility, live risk mutation, or L8 integration.
- Zero empirical provider calls, credential access, market records, or private grading materials.
- Preserves the October 2-15 research seal and any stricter FIT cutoff via
  `evals.prompt_cache_bank` PIT/holdout primitives.
- Measures deterministic feature states with an explicitly identified, pinned `tiktoken`
  tokenizer (`tiktoken==0.14.0`, `o200k_base`) enforcing the exact 400-token boundary.
- Freezes exact prospective prediction bytes and their SHA-256 digest before independent scoring.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Final, Literal, Protocol, Self

import tiktoken
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from evals.prompt_cache_bank import (
    FIT_END_DATE,
    SEALED_HOLDOUT_END_DATE,
    SEALED_HOLDOUT_START_DATE,
    SealedHoldoutViolationError,
    assert_no_sealed_holdout_evidence,
    assert_pit_holdout_seal,
)

# ---------------------------------------------------------------------------
# Exceptions (all subclass ValueError for fail-closed caller ergonomics)
# ---------------------------------------------------------------------------


class DecisionCardError(ValueError):
    """Base fail-closed error for the offline decision-card research interface."""


class TimestampOrderingError(DecisionCardError):
    """Raised when timestamps are naive, reversed, or violate PIT availability ordering."""


class FeatureStateTokenLimitError(DecisionCardError):
    """Raised when the deterministic feature state exceeds the 400-token boundary."""


class TokenizerPinError(DecisionCardError):
    """Raised when the pinned tokenizer version or encoding cannot be verified."""


class ChoiceContractError(DecisionCardError):
    """Raised when decision choices omit `cannot_tell` or violate uniqueness/size rules."""


class FrozenBatchIntegrityError(DecisionCardError):
    """Raised when frozen prospective prediction bytes fail digest or schema integrity checks."""


class BatchBindingMismatchError(DecisionCardError):
    """Raised when independent scorer expectations mismatch frozen batch bindings."""


class AdvisoryBoundaryViolationError(DecisionCardError):
    """Raised when an advisory output attempts non-veto/non-downsize or execution semantics."""


class FreshnessPolicyError(DecisionCardError):
    """Raised on missing/inapplicable freshness policy, expired source, or receipt mismatch."""


# ---------------------------------------------------------------------------
# Pinned Constants & Upstream Role Registry (Licenses & Notices Preserved)
# ---------------------------------------------------------------------------

ABSTAIN_CHOICE: Final[Literal["cannot_tell"]] = "cannot_tell"
MAX_FEATURE_STATE_TOKENS: Final[int] = 400

PINNED_TOKENIZER_LIBRARY: Final[Literal["tiktoken"]] = "tiktoken"
PINNED_TOKENIZER_VERSION: Final[Literal["0.14.0"]] = "0.14.0"
PINNED_TOKENIZER_ENCODING: Final[Literal["o200k_base"]] = "o200k_base"
PINNED_TOKENIZER_VOCAB_SHA256: Final[str] = (
    "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
)

TYPESAFE_HOSTED_MODEL_ID: Final[str] = "jev-1.14.0"
SYSTEM_ONE_ALLOWED_EXTRAS: Final[tuple[str, ...]] = ("openai", "anthropic", "gemini")
SYSTEM_ONE_ALLOWED_ENTRY_METHODS: Final[tuple[str, ...]] = (
    "SystemOneAdapterClient.system_one",
    "AsyncSystemOneAdapterClient.system_one",
)
DEFAULT_SYSTEM_ONE_EXTRA: Final[Literal["openai", "anthropic", "gemini"]] = "openai"
DEFAULT_SYSTEM_ONE_PROVIDER: Final[Literal["openai", "anthropic", "gemini"]] = "openai"
DEFAULT_SYSTEM_ONE_PROVIDER_MODEL: Final[str] = "gpt-4o-mini"
DEFAULT_SYSTEM_ONE_ENTRY_METHOD: Final[
    Literal["SystemOneAdapterClient.system_one", "AsyncSystemOneAdapterClient.system_one"]
] = "SystemOneAdapterClient.system_one"
FICTIONAL_RETURNED_MODEL_PREFIX: Final[str] = "fictional-fixture:"
OPENAI_DECISIONS_HTTP_METHOD: Final[Literal["POST"]] = "POST"
OPENAI_DECISIONS_ENDPOINT_PATH: Final[Literal["/v1/decisions"]] = "/v1/decisions"

SystemOneExtra = Literal["openai", "anthropic", "gemini"]
SystemOneEntryMethod = Literal[
    "SystemOneAdapterClient.system_one",
    "AsyncSystemOneAdapterClient.system_one",
]

AdvisoryAction = Literal["none", "downsize", "veto"]
EvidenceRegime = Literal["sufficient", "absent", "conflicting"]
AuditEvidenceRegime = Literal["sufficient", "absent", "conflicting", "future_only"]
WithheldFutureReason = Literal["none", "post_cutoff_future_evidence"]
AbstentionReason = Literal["none", "absent_evidence", "conflicting_evidence"]
FreshnessMode = Literal["prospective_fresh", "historical_offline_replay"]
UpstreamRoleId = Literal[
    "typesafe_sdk",
    "system_one_adapter",
    "docjev",
    "openai_decisions",
]
BackendRoleId = Literal["typesafe_sdk", "system_one_adapter", "openai_decisions"]
DocumentKind = Literal[
    "synthetic_filing_note",
    "synthetic_board_notice",
    "synthetic_credit_memo",
    "synthetic_ops_bulletin",
]
SignalStance = Literal["veto_risk", "downsize_risk", "clear_pass", "neutral_unclear"]

_JEV_MODEL_ALIAS_RE: Final[re.Pattern[str]] = re.compile(r"(?i)(?:^|[/:\s._-])jev(?:$|[^a-z])")
_HEX_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_SOLVER_STATE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "withheld_future_record_count",
        "audit_evidence_regime",
        "withheld_future_reason",
        "withheld_future_record_digests",
        "audit_envelope_hash",
    }
)
_QUANT_PROB = Decimal("0.000001")
_ZERO = Decimal("0")
_ONE = Decimal("1")


class UpstreamDependencyRole(BaseModel):
    """Pinned upstream dependency role with preserved license and notice metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role_id: UpstreamRoleId
    display_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    spdx_license: str = Field(min_length=1)
    pin_ref: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    license_notice: str = Field(min_length=1)
    offline_fixture_only: Literal[True] = True
    hosted_jev_backend: bool = False
    separately_governed_access: bool = False
    default_requested_model: str | None = None
    supported_extras: tuple[str, ...] = ()
    adapter_extra: str | None = None
    provider: str | None = None
    provider_model: str | None = None
    entry_method: str | None = None
    http_method: str | None = None
    endpoint_path: str | None = None


UPSTREAM_ROLE_REGISTRY: Final[Mapping[UpstreamRoleId, UpstreamDependencyRole]] = MappingProxyType(
    {
        "typesafe_sdk": UpstreamDependencyRole(
            role_id="typesafe_sdk",
            display_name="Official TypeSafe SDK",
            version="0.7.6",
            spdx_license="MIT",
            pin_ref="typesafe-ai/typesafe-sdk-python@023fdc925d740a6ab4a7a31488b75c90e6bd289e",
            scope=(
                "Specify hosted model jev-1.14.0 explicitly. Retain requested and returned "
                "model identities separately for any future admitted case."
            ),
            license_notice=(
                "MIT License — Official TypeSafe SDK 0.7.6 "
                "(typesafe-ai/typesafe-sdk-python@023fdc925d740a6ab4a7a31488b75c90e6bd289e). "
                "Preserve upstream MIT copyright and permission notice."
            ),
            hosted_jev_backend=True,
            default_requested_model=TYPESAFE_HOSTED_MODEL_ID,
        ),
        "system_one_adapter": UpstreamDependencyRole(
            role_id="system_one_adapter",
            display_name="Official System One adapter",
            version="0.2.1",
            spdx_license="MIT",
            pin_ref=(
                "typesafe-ai/system-one-adapter-python@e1d4cc938204b22fc5a3c3aca7044072fe3f712d"
            ),
            scope=(
                "Distinct non-Jev comparison backend exposing extras openai, anthropic, and "
                "gemini via SystemOneAdapterClient.system_one with explicit provider and "
                "provider model."
            ),
            license_notice=(
                "MIT License — Official System One adapter 0.2.1 "
                "(typesafe-ai/system-one-adapter-python@"
                "e1d4cc938204b22fc5a3c3aca7044072fe3f712d). "
                "Preserve upstream MIT copyright and permission notice."
            ),
            hosted_jev_backend=False,
            default_requested_model=DEFAULT_SYSTEM_ONE_PROVIDER_MODEL,
            supported_extras=SYSTEM_ONE_ALLOWED_EXTRAS,
            adapter_extra=DEFAULT_SYSTEM_ONE_EXTRA,
            provider=DEFAULT_SYSTEM_ONE_PROVIDER,
            provider_model=DEFAULT_SYSTEM_ONE_PROVIDER_MODEL,
            entry_method=DEFAULT_SYSTEM_ONE_ENTRY_METHOD,
        ),
        "docjev": UpstreamDependencyRole(
            role_id="docjev",
            display_name="Independent docjev",
            version="0.1.0",
            spdx_license="Apache-2.0",
            pin_ref="jerryjliu/docjev@c7abe276a970605feb9cb8b27513365b6c10726e",
            scope="Conditional document splitting or classification.",
            license_notice=(
                "Apache License 2.0 — Independent docjev 0.1.0 "
                "(jerryjliu/docjev@c7abe276a970605feb9cb8b27513365b6c10726e). "
                "Preserve upstream Apache-2.0 LICENSE and NOTICE attributions."
            ),
        ),
        "openai_decisions": UpstreamDependencyRole(
            role_id="openai_decisions",
            display_name="OpenAI Decisions",
            version="v1",
            spdx_license="Separately-Governed-API",
            pin_ref="POST /v1/decisions",
            scope="Distinct prospective backend with separately governed access.",
            license_notice=(
                "OpenAI Decisions API (POST /v1/decisions) — separately governed prospective "
                "backend access; offline fixture interface only with zero empirical calls."
            ),
            separately_governed_access=True,
            http_method=OPENAI_DECISIONS_HTTP_METHOD,
            endpoint_path=OPENAI_DECISIONS_ENDPOINT_PATH,
        ),
    }
)


# ---------------------------------------------------------------------------
# Canonical Serialization & Temporal Validation Helpers
# ---------------------------------------------------------------------------


def _format_utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(UTC)
    return utc_dt.isoformat().replace("+00:00", "Z")


def _parse_utc_iso_strict(raw: Any, *, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise TimestampOrderingError(f"{field_name} must be a non-empty ISO-8601 UTC timestamp")
    text = raw.strip()
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise TimestampOrderingError(
            f"{field_name} is not a valid ISO-8601 timestamp: {raw!r}"
        ) from exc
    return normalize_aware_utc(parsed, field_name=field_name)


def _validate_fictional_returned_model(value: str, *, field_name: str = "returned_model") -> str:
    cleaned = _validate_non_empty_str(value, field_name=field_name)
    if not cleaned.startswith(FICTIONAL_RETURNED_MODEL_PREFIX):
        raise DecisionCardError(
            f"{field_name} for offline fixture backends must be clearly marked with prefix "
            f"{FICTIONAL_RETURNED_MODEL_PREFIX!r}, got {cleaned!r}"
        )
    return cleaned


def _validate_role_appropriate_returned_model(
    value: str,
    *,
    role_id: BackendRoleId,
    provider: str | None = None,
    field_name: str = "returned_model",
) -> str:
    """Validate that a fictional returned model ID is bound to its declared backend role."""
    cleaned = _validate_fictional_returned_model(value, field_name=field_name)
    if role_id == "typesafe_sdk":
        prefix = f"{FICTIONAL_RETURNED_MODEL_PREFIX}typesafe-sdk:"
        if not cleaned.startswith(prefix):
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must start with {prefix!r}, got {cleaned!r}"
            )
        model_suffix = cleaned[len(prefix) :].strip()
        if not model_suffix or not _JEV_MODEL_ALIAS_RE.search(model_suffix):
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must specify a hosted Jev model identifier "
                f"after {prefix!r}, got {cleaned!r}"
            )
    elif role_id == "system_one_adapter":
        base_prefix = f"{FICTIONAL_RETURNED_MODEL_PREFIX}system-one:"
        if not cleaned.startswith(base_prefix):
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must start with {base_prefix!r}, "
                f"got {cleaned!r}"
            )
        rest = cleaned[len(base_prefix) :]
        if ":" not in rest:
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must follow "
                f"'{base_prefix}<provider>:<provider_model>', got {cleaned!r}"
            )
        ret_provider, model_suffix = rest.split(":", 1)
        if ret_provider not in SYSTEM_ONE_ALLOWED_EXTRAS:
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} provider {ret_provider!r} must be one of "
                f"{SYSTEM_ONE_ALLOWED_EXTRAS}"
            )
        if provider is not None and ret_provider != provider:
            raise DecisionCardError(
                f"{field_name} provider {ret_provider!r} mismatches backend provider {provider!r}"
            )
        if not model_suffix.strip():
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must include a non-empty provider model "
                f"suffix, got {cleaned!r}"
            )
        if _JEV_MODEL_ALIAS_RE.search(model_suffix):
            raise DecisionCardError(
                f"{field_name} for comparator role {role_id!r} must be distinct from hosted Jev, "
                f"got {cleaned!r}"
            )
    elif role_id == "openai_decisions":
        prefix = f"{FICTIONAL_RETURNED_MODEL_PREFIX}openai-decisions:"
        if not cleaned.startswith(prefix):
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must start with {prefix!r}, got {cleaned!r}"
            )
        model_suffix = cleaned[len(prefix) :].strip()
        if not model_suffix:
            raise DecisionCardError(
                f"{field_name} for role {role_id!r} must include a non-empty model suffix, "
                f"got {cleaned!r}"
            )
        if _JEV_MODEL_ALIAS_RE.search(model_suffix):
            raise DecisionCardError(
                f"{field_name} for comparator role {role_id!r} must be distinct from hosted Jev, "
                f"got {cleaned!r}"
            )
    return cleaned


def _format_canonical_decimal(value: Decimal) -> str:
    if not value.is_finite():
        raise DecisionCardError(f"Non-finite Decimal is forbidden: {value!r}")
    normalized = value.normalize()
    if normalized == _ZERO:
        return "0"
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def canonicalize_value(value: Any) -> Any:
    """Recursively convert domain models and scalars into byte-stable JSON primitives."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, BaseModel):
        return canonicalize_value(value.model_dump(mode="python"))
    if isinstance(value, datetime):
        return _format_utc_iso(normalize_aware_utc(value, field_name="timestamp"))
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return _format_canonical_decimal(value)
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise DecisionCardError(f"Non-finite float is forbidden: {value!r}")
        return value
    if isinstance(value, (int, str)):
        return value
    if isinstance(value, Mapping):
        entries: dict[str, Any] = {}
        for key in sorted(value.keys(), key=str):
            if not isinstance(key, str):
                raise DecisionCardError(
                    f"Canonical JSON object keys must be str, got {type(key).__name__}"
                )
            entries[key] = canonicalize_value(value[key])
        return entries
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    raise DecisionCardError(f"Unsupported type for canonical serialization: {type(value).__name__}")


def canonical_serialize(value: Any) -> str:
    """Produce deterministic compact UTF-8-safe JSON (sorted keys, allow_nan=False)."""
    return json.dumps(
        canonicalize_value(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def canonical_sha256(value: Any) -> str:
    """Compute lowercase SHA-256 hex digest of `canonical_serialize(value)`."""
    return hashlib.sha256(canonical_serialize(value).encode("utf-8")).hexdigest()


def normalize_aware_utc(value: datetime, *, field_name: str) -> datetime:
    """Require a timezone-aware datetime and normalize it to UTC."""
    if not isinstance(value, datetime):
        raise TimestampOrderingError(f"{field_name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise TimestampOrderingError(f"{field_name} must be timezone-aware, got naive {value!r}")
    return value.astimezone(UTC)


def assert_research_timestamp_allowed(
    value: datetime,
    *,
    field_name: str,
    fit_cutoff_utc: datetime | None = None,
) -> datetime:
    """Enforce aware UTC normalization, Oct 2-15 research seal, and any stricter FIT cutoff."""
    normalized = normalize_aware_utc(value, field_name=field_name)
    assert_pit_holdout_seal(normalized, allow_postwall_live=False)
    if fit_cutoff_utc is not None:
        cutoff = normalize_aware_utc(fit_cutoff_utc, field_name="fit_cutoff_utc")
        assert_pit_holdout_seal(cutoff, allow_postwall_live=False)
        if normalized > cutoff:
            raise SealedHoldoutViolationError(
                f"{field_name} ({_format_utc_iso(normalized)}) exceeds stricter FIT cutoff "
                f"({_format_utc_iso(cutoff)})"
            )
    return normalized


def _validate_non_empty_str(value: str, *, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise DecisionCardError(f"{field_name} must be a non-empty string")
    return cleaned


def _validate_finite_decimal(value: Any, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise DecisionCardError(f"{field_name} must be a finite non-bool Decimal, got {value!r}")
    return value


# ---------------------------------------------------------------------------
# Pinned Tokenizer Measurement (tiktoken==0.14.0, o200k_base, 400-token cap)
# ---------------------------------------------------------------------------


class TokenizerSpec(BaseModel):
    """Explicitly identified pinned tokenizer metadata recorded on cards and frozen batches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    library: Literal["tiktoken"] = PINNED_TOKENIZER_LIBRARY
    version: Literal["0.14.0"] = PINNED_TOKENIZER_VERSION
    encoding: Literal["o200k_base"] = PINNED_TOKENIZER_ENCODING
    vocab_sha256: str = PINNED_TOKENIZER_VOCAB_SHA256
    max_tokens: int = MAX_FEATURE_STATE_TOKENS

    @field_validator("vocab_sha256")
    @classmethod
    def _check_vocab_sha256(cls, value: str) -> str:
        if value != PINNED_TOKENIZER_VOCAB_SHA256:
            raise TokenizerPinError(
                f"Expected pinned o200k_base vocab SHA-256 {PINNED_TOKENIZER_VOCAB_SHA256}, "
                f"got {value!r}"
            )
        return value

    @field_validator("max_tokens")
    @classmethod
    def _check_max_tokens(cls, value: int) -> int:
        if value != MAX_FEATURE_STATE_TOKENS:
            raise FeatureStateTokenLimitError(
                f"max_tokens must remain pinned at {MAX_FEATURE_STATE_TOKENS}, got {value}"
            )
        return value

    @property
    def identifier(self) -> str:
        return f"{self.library}=={self.version}:{self.encoding}"


class TokenMeasurement(BaseModel):
    """Exact measured token count for a canonical serialized feature state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tokenizer: TokenizerSpec
    token_count: int = Field(ge=0)
    text_sha256: str = Field(min_length=64, max_length=64)


def get_pinned_tokenizer_spec() -> TokenizerSpec:
    """Verify installed tiktoken pin and return canonical TokenizerSpec."""
    installed_version = getattr(tiktoken, "__version__", "")
    if installed_version != PINNED_TOKENIZER_VERSION:
        raise TokenizerPinError(
            f"Pinned tokenizer requires tiktoken=={PINNED_TOKENIZER_VERSION}, "
            f"found {installed_version!r}"
        )
    return TokenizerSpec()


def measure_feature_state_tokens(canonical_feature_state_json: str) -> TokenMeasurement:
    """Measure exact token count with pinned tiktoken==0.14.0 (o200k_base). Fails closed."""
    if not isinstance(canonical_feature_state_json, str):
        raise TokenizerPinError("canonical_feature_state_json must be a str")
    spec = get_pinned_tokenizer_spec()
    try:
        encoding = tiktoken.get_encoding(spec.encoding)
    except Exception as exc:  # noqa: BLE001
        raise TokenizerPinError(
            f"Unable to load pinned tokenizer encoding {spec.encoding!r}: {exc}"
        ) from exc
    token_ids = encoding.encode(canonical_feature_state_json, disallowed_special=())
    text_sha256 = hashlib.sha256(canonical_feature_state_json.encode("utf-8")).hexdigest()
    return TokenMeasurement(
        tokenizer=spec,
        token_count=len(token_ids),
        text_sha256=text_sha256,
    )


# ---------------------------------------------------------------------------
# Fictional Evidence Records & Conditional docjev Preprocessing Fixture
# ---------------------------------------------------------------------------


class FictionalSourceRecord(BaseModel):
    """Original fictional evidence record with strict PIT timestamp ordering and seal checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    record_id: str = Field(min_length=1)
    source_identity: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    source_as_of_utc: datetime
    actual_availability_utc: datetime
    issuer_alias: str = Field(min_length=1)
    document_kind: DocumentKind
    signal_stance: SignalStance
    confidence_weight: Decimal
    required_source: bool = True
    summary_facts: dict[str, str | int | bool] = Field(default_factory=dict)
    is_fictional_record: Literal[True] = True

    @field_validator("record_id", "source_identity", "source_version", "issuer_alias")
    @classmethod
    def _clean_text(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @field_validator("confidence_weight")
    @classmethod
    def _check_confidence_weight(cls, value: Decimal) -> Decimal:
        checked = _validate_finite_decimal(value, field_name="confidence_weight")
        if not (_ZERO < checked <= _ONE):
            raise DecisionCardError(f"confidence_weight must be in (0, 1], got {checked}")
        return checked

    @model_validator(mode="after")
    def _validate_temporal_and_seal(self) -> Self:
        as_of = assert_research_timestamp_allowed(
            self.source_as_of_utc, field_name="source_as_of_utc"
        )
        avail = assert_research_timestamp_allowed(
            self.actual_availability_utc, field_name="actual_availability_utc"
        )
        if avail < as_of:
            raise TimestampOrderingError(
                f"Record {self.record_id!r} actual_availability_utc ({_format_utc_iso(avail)}) "
                f"precedes source_as_of_utc ({_format_utc_iso(as_of)})"
            )
        object.__setattr__(self, "source_as_of_utc", as_of)
        object.__setattr__(self, "actual_availability_utc", avail)
        assert_no_sealed_holdout_evidence(
            {
                "record_id": self.record_id,
                "source_identity": self.source_identity,
                "source_version": self.source_version,
                "issuer_alias": self.issuer_alias,
                "summary_facts": self.summary_facts,
            },
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=False,
            context=f"FictionalSourceRecord[{self.record_id}]",
        )
        return self


class DocjevSegment(BaseModel):
    """Deterministic local fixture output modeling conditional docjev 0.1.0 split/classify."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_index: int = Field(ge=0)
    category: Literal["governance", "liquidity", "operations", "general"]
    excerpt: str = Field(min_length=1)
    docjev_pin: str = UPSTREAM_ROLE_REGISTRY["docjev"].pin_ref
    docjev_license: Literal["Apache-2.0"] = "Apache-2.0"


def apply_conditional_docjev_split_classify(
    document_text: str,
    *,
    max_segment_chars: int = 160,
) -> tuple[DocjevSegment, ...]:
    """Local offline fixture modeling conditional `docjev` 0.1.0 (Apache-2.0) split/classify.

    Splits multi-section fictional text on paragraph/semicolon boundaries into bounded classified
    segments without invoking external services or mutating raw records.
    """
    cleaned = _validate_non_empty_str(document_text, field_name="document_text")
    assert_no_sealed_holdout_evidence(
        cleaned,
        allow_postwall_live=False,
        allow_policy_cutoff_mentions=False,
        context="docjev_document_text",
    )
    if max_segment_chars < 32:
        raise DecisionCardError(f"max_segment_chars must be >= 32, got {max_segment_chars}")

    raw_chunks = [
        chunk.strip() for part in cleaned.splitlines() for chunk in part.split(";") if chunk.strip()
    ]
    segments: list[DocjevSegment] = []
    for raw in raw_chunks:
        for start in range(0, len(raw), max_segment_chars):
            piece = raw[start : start + max_segment_chars].strip()
            if not piece:
                continue
            lowered = piece.lower()
            if any(k in lowered for k in ("covenant", "liquidity", "cash", "credit", "facility")):
                category: Literal["governance", "liquidity", "operations", "general"] = "liquidity"
            elif any(k in lowered for k in ("board", "audit", "resign", "charter", "governance")):
                category = "governance"
            elif any(k in lowered for k in ("plant", "supply", "shipment", "outage", "backlog")):
                category = "operations"
            else:
                category = "general"
            segments.append(
                DocjevSegment(
                    segment_index=len(segments),
                    category=category,
                    excerpt=piece,
                )
            )
    return tuple(segments)


# ---------------------------------------------------------------------------
# Reproducible Decision Cards
# ---------------------------------------------------------------------------


def compute_question_fingerprint(question: str, choices: Sequence[str]) -> str:
    """Compute deterministic SHA-256 fingerprint for a decision question and choice tuple."""
    cleaned_question = _validate_non_empty_str(question, field_name="question")
    validated_choices = validate_choices_with_abstain(choices)
    return canonical_sha256({"choices": list(validated_choices), "question": cleaned_question})


def validate_choices_with_abstain(choices: Sequence[str]) -> tuple[str, ...]:
    """Require >= 2 unique non-empty choices that explicitly include `cannot_tell`."""
    if isinstance(choices, (str, bytes)) or not isinstance(choices, Sequence):
        raise ChoiceContractError("choices must be a sequence of strings")
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in choices:
        if not isinstance(raw, str) or not raw.strip():
            raise ChoiceContractError(f"Each choice must be a non-empty string, got {raw!r}")
        token = raw.strip()
        if token in seen:
            raise ChoiceContractError(f"Duplicate choice {token!r} is forbidden")
        seen.add(token)
        cleaned.append(token)
    if len(cleaned) < 2:
        raise ChoiceContractError("choices must contain at least 2 distinct options")
    if ABSTAIN_CHOICE not in seen:
        raise ChoiceContractError(f"Every decision choice list must include {ABSTAIN_CHOICE!r}")
    return tuple(cleaned)


def _compute_withheld_record_digest(record: FictionalSourceRecord) -> str:
    """Compute canonical audit-only provenance digest for one withheld post-cutoff record."""
    return canonical_sha256(
        {
            "actual_availability_utc": _format_utc_iso(record.actual_availability_utc),
            "record_id": record.record_id,
            "source_as_of_utc": _format_utc_iso(record.source_as_of_utc),
            "source_identity": record.source_identity,
            "source_version": record.source_version,
        }
    )


def _compute_audit_envelope_hash(
    *,
    case_id: str,
    observation_cutoff_utc: datetime,
    feature_state_hash: str,
    admitted_record_ids: tuple[str, ...],
    audit_evidence_regime: AuditEvidenceRegime,
    withheld_future_record_count: int,
    withheld_future_reason: WithheldFutureReason,
    withheld_future_record_digests: tuple[str, ...],
) -> str:
    """Compute canonical SHA-256 audit envelope binding exact withheld-record provenance."""
    return canonical_sha256(
        {
            "admitted_record_ids": list(admitted_record_ids),
            "audit_evidence_regime": audit_evidence_regime,
            "case_id": case_id,
            "feature_state_hash": feature_state_hash,
            "observation_cutoff_utc": _format_utc_iso(observation_cutoff_utc),
            "withheld_future_reason": withheld_future_reason,
            "withheld_future_record_count": withheld_future_record_count,
            "withheld_future_record_digests": list(withheld_future_record_digests),
        }
    )


class SolverDecisionCardView(BaseModel):
    """Strictly causal pre-cutoff solver view passed to backend callbacks.

    Excludes all future-only audit attributes (`audit_evidence_regime`,
    `withheld_future_record_count`, `withheld_future_reason`,
    `withheld_future_record_digests`, `audit_envelope_hash`) and card-level post-cutoff
    availability metadata so backend callbacks cannot inspect withheld future evidence.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.jev-solver-card-view.v1"] = "tier0.jev-solver-card-view.v1"
    case_id: str = Field(min_length=1)
    source_identity: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    observation_cutoff_utc: datetime
    question: str = Field(min_length=1)
    choices: tuple[str, ...]
    question_fingerprint: str = Field(min_length=64, max_length=64)
    feature_state: dict[str, Any]
    feature_state_canonical_json: str = Field(min_length=2)
    feature_state_hash: str = Field(min_length=64, max_length=64)
    tokenizer: TokenizerSpec
    measured_feature_state_tokens: int = Field(ge=1, le=MAX_FEATURE_STATE_TOKENS)
    evidence_regime: EvidenceRegime
    admitted_record_ids: tuple[str, ...] = ()
    docjev_applied: bool = False
    is_fictional_card: Literal[True] = True

    @model_validator(mode="after")
    def _verify_solver_view_invariants(self) -> Self:
        cutoff = assert_research_timestamp_allowed(
            self.observation_cutoff_utc, field_name="observation_cutoff_utc"
        )
        leaked_keys = sorted(set(self.feature_state.keys()) & _FORBIDDEN_SOLVER_STATE_KEYS)
        if leaked_keys:
            raise DecisionCardError(
                f"SolverDecisionCardView feature_state must not expose audit keys {leaked_keys!r}"
            )
        recomputed_json = canonical_serialize(self.feature_state)
        if self.feature_state_canonical_json != recomputed_json:
            raise DecisionCardError(
                "SolverDecisionCardView feature_state_canonical_json drifted from canonical JSON"
            )
        recomputed_hash = hashlib.sha256(recomputed_json.encode("utf-8")).hexdigest()
        if self.feature_state_hash != recomputed_hash:
            raise DecisionCardError("SolverDecisionCardView feature_state_hash mismatch")
        object.__setattr__(self, "observation_cutoff_utc", cutoff)
        return self

    def canonical_json(self) -> str:
        """Return deterministic canonical JSON representation of this solver-visible view."""
        return canonical_serialize(self)


class DecisionCard(BaseModel):
    """Reproducible offline decision card built strictly from pre-cutoff fictional evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.jev-decision-card.v1"] = "tier0.jev-decision-card.v1"
    case_id: str = Field(min_length=1)
    source_identity: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    source_as_of_utc: datetime
    actual_availability_utc: datetime
    observation_cutoff_utc: datetime
    fit_cutoff_utc: datetime | None = None
    question: str = Field(min_length=1)
    choices: tuple[str, ...]
    question_fingerprint: str = Field(min_length=64, max_length=64)
    feature_state: dict[str, Any]
    feature_state_canonical_json: str = Field(min_length=2)
    feature_state_hash: str = Field(min_length=64, max_length=64)
    tokenizer: TokenizerSpec
    measured_feature_state_tokens: int = Field(ge=1, le=MAX_FEATURE_STATE_TOKENS)
    evidence_regime: EvidenceRegime
    audit_evidence_regime: AuditEvidenceRegime | None = None
    admitted_record_ids: tuple[str, ...] = ()
    withheld_future_record_count: int = Field(default=0, ge=0)
    withheld_future_reason: WithheldFutureReason = "none"
    withheld_future_record_digests: tuple[str, ...] = ()
    audit_envelope_hash: str = Field(min_length=64, max_length=64)
    docjev_applied: bool = False
    is_fictional_card: Literal[True] = True

    @field_validator("case_id", "source_identity", "source_version", "question")
    @classmethod
    def _clean_fields(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @field_validator("choices")
    @classmethod
    def _check_choices(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return validate_choices_with_abstain(value)

    @model_validator(mode="after")
    def _verify_invariants(self) -> Self:
        fit_cutoff = (
            assert_research_timestamp_allowed(self.fit_cutoff_utc, field_name="fit_cutoff_utc")
            if self.fit_cutoff_utc is not None
            else None
        )
        as_of = assert_research_timestamp_allowed(
            self.source_as_of_utc,
            field_name="source_as_of_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        avail = assert_research_timestamp_allowed(
            self.actual_availability_utc,
            field_name="actual_availability_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        cutoff = assert_research_timestamp_allowed(
            self.observation_cutoff_utc,
            field_name="observation_cutoff_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        if avail < as_of:
            raise TimestampOrderingError(
                f"Card {self.case_id!r} actual_availability_utc ({_format_utc_iso(avail)}) "
                f"precedes source_as_of_utc ({_format_utc_iso(as_of)})"
            )
        if as_of > cutoff:
            raise TimestampOrderingError(
                f"Card {self.case_id!r} source_as_of_utc ({_format_utc_iso(as_of)}) "
                f"exceeds observation_cutoff_utc ({_format_utc_iso(cutoff)})"
            )

        # P1-1 structural enforcement: forbidden future/audit keys must never enter feature_state.
        leaked_keys = sorted(set(self.feature_state.keys()) & _FORBIDDEN_SOLVER_STATE_KEYS)
        if leaked_keys:
            raise DecisionCardError(
                f"Solver-visible feature_state must not expose future/audit keys {leaked_keys!r}"
            )

        raw_admitted = self.feature_state.get("admitted_evidence", [])
        if not isinstance(raw_admitted, list):
            raise DecisionCardError("feature_state.admitted_evidence must be a list")

        extracted_record_ids: list[str] = []
        extracted_stances: list[str] = []
        for idx, item in enumerate(raw_admitted):
            if not isinstance(item, Mapping):
                raise DecisionCardError(f"feature_state.admitted_evidence[{idx}] must be a mapping")
            rid = item.get("record_id")
            if not isinstance(rid, str) or not rid.strip():
                raise DecisionCardError(
                    f"feature_state.admitted_evidence[{idx}].record_id must be a non-empty str"
                )
            extracted_record_ids.append(rid.strip())
            stance = item.get("signal_stance")
            if stance not in {"veto_risk", "downsize_risk", "clear_pass", "neutral_unclear"}:
                raise DecisionCardError(
                    f"feature_state.admitted_evidence[{idx}].signal_stance invalid: {stance!r}"
                )
            extracted_stances.append(str(stance))
            req_flag = item.get("required_source", True)
            if not isinstance(req_flag, bool):
                raise DecisionCardError(
                    f"feature_state.admitted_evidence[{idx}].required_source must be a bool"
                )
            rec_as_of = assert_research_timestamp_allowed(
                _parse_utc_iso_strict(
                    item.get("source_as_of_utc"),
                    field_name=f"admitted_evidence[{idx}].source_as_of_utc",
                ),
                field_name=f"admitted_evidence[{idx}].source_as_of_utc",
                fit_cutoff_utc=fit_cutoff,
            )
            rec_avail = assert_research_timestamp_allowed(
                _parse_utc_iso_strict(
                    item.get("actual_availability_utc"),
                    field_name=f"admitted_evidence[{idx}].actual_availability_utc",
                ),
                field_name=f"admitted_evidence[{idx}].actual_availability_utc",
                fit_cutoff_utc=fit_cutoff,
            )
            if rec_avail < rec_as_of:
                raise TimestampOrderingError(
                    f"Card {self.case_id!r} admitted_evidence[{idx}] actual_availability_utc "
                    f"precedes source_as_of_utc"
                )
            if rec_avail > cutoff:
                raise TimestampOrderingError(
                    f"Card {self.case_id!r} admitted_evidence[{idx}] actual_availability_utc "
                    f"({_format_utc_iso(rec_avail)}) exceeds observation_cutoff_utc "
                    f"({_format_utc_iso(cutoff)})"
                )

        # P2-3: Bind solver-consumed card metadata strictly to the hashed canonical feature_state.
        if tuple(extracted_record_ids) != self.admitted_record_ids:
            raise DecisionCardError(
                f"admitted_record_ids {self.admitted_record_ids!r} does not match "
                f"feature_state admitted_evidence ids {tuple(extracted_record_ids)!r}"
            )
        recomputed_causal_regime = _classify_causal_regime_from_stances(extracted_stances)
        if self.feature_state.get("evidence_regime") != recomputed_causal_regime:
            raise DecisionCardError(
                f"feature_state.evidence_regime ({self.feature_state.get('evidence_regime')!r}) "
                f"does not match admitted evidence ({recomputed_causal_regime!r})"
            )
        if self.evidence_regime != recomputed_causal_regime:
            raise DecisionCardError(
                f"Card evidence_regime ({self.evidence_regime!r}) does not match canonical "
                f"feature_state regime ({recomputed_causal_regime!r})"
            )
        for key, expected_val in (
            ("case_id", self.case_id),
            ("observation_cutoff_utc", _format_utc_iso(cutoff)),
            ("source_identity", self.source_identity),
            ("source_version", self.source_version),
        ):
            if self.feature_state.get(key) != expected_val:
                raise DecisionCardError(
                    f"feature_state[{key!r}] ({self.feature_state.get(key)!r}) does not match "
                    f"card field ({expected_val!r})"
                )

        expected_audit_regime: AuditEvidenceRegime = (
            "future_only"
            if (not extracted_record_ids and self.withheld_future_record_count > 0)
            else recomputed_causal_regime
        )
        resolved_audit_regime = (
            self.audit_evidence_regime
            if self.audit_evidence_regime is not None
            else expected_audit_regime
        )
        if resolved_audit_regime != expected_audit_regime:
            raise DecisionCardError(
                f"audit_evidence_regime ({resolved_audit_regime!r}) inconsistent with "
                f"admitted evidence and withheld_future_record_count ({expected_audit_regime!r})"
            )
        expected_withheld_reason: WithheldFutureReason = (
            "post_cutoff_future_evidence" if self.withheld_future_record_count > 0 else "none"
        )
        if self.withheld_future_reason != expected_withheld_reason:
            raise DecisionCardError(
                f"withheld_future_reason ({self.withheld_future_reason!r}) inconsistent with "
                f"withheld_future_record_count={self.withheld_future_record_count}"
            )
        for digest in self.withheld_future_record_digests:
            if not _HEX_SHA256_RE.fullmatch(digest):
                raise DecisionCardError(
                    f"withheld_future_record_digests entry must be 64-char hex SHA-256, "
                    f"got {digest!r}"
                )
        if tuple(sorted(set(self.withheld_future_record_digests))) != (
            self.withheld_future_record_digests
        ):
            raise DecisionCardError(
                "withheld_future_record_digests must contain unique canonically sorted SHA-256 "
                "digests"
            )
        if len(self.withheld_future_record_digests) != self.withheld_future_record_count:
            raise DecisionCardError(
                f"withheld_future_record_count ({self.withheld_future_record_count}) does not "
                f"reconcile with withheld_future_record_digests count "
                f"({len(self.withheld_future_record_digests)})"
            )
        if resolved_audit_regime != "future_only" and avail > cutoff:
            raise TimestampOrderingError(
                f"Card {self.case_id!r} actual_availability_utc ({_format_utc_iso(avail)}) "
                f"exceeds observation_cutoff_utc ({_format_utc_iso(cutoff)})"
            )
        object.__setattr__(self, "audit_evidence_regime", resolved_audit_regime)
        object.__setattr__(self, "fit_cutoff_utc", fit_cutoff)
        object.__setattr__(self, "source_as_of_utc", as_of)
        object.__setattr__(self, "actual_availability_utc", avail)
        object.__setattr__(self, "observation_cutoff_utc", cutoff)

        expected_q_fp = compute_question_fingerprint(self.question, self.choices)
        if self.question_fingerprint != expected_q_fp:
            raise DecisionCardError(
                f"question_fingerprint mismatch: expected {expected_q_fp}, "
                f"got {self.question_fingerprint}"
            )

        recomputed_json = canonical_serialize(self.feature_state)
        if self.feature_state_canonical_json != recomputed_json:
            raise DecisionCardError("feature_state_canonical_json does not match canonical JSON")
        recomputed_hash = hashlib.sha256(recomputed_json.encode("utf-8")).hexdigest()
        if self.feature_state_hash != recomputed_hash:
            raise DecisionCardError(
                f"feature_state_hash mismatch: expected {recomputed_hash}, "
                f"got {self.feature_state_hash}"
            )
        expected_audit_hash = _compute_audit_envelope_hash(
            case_id=self.case_id,
            observation_cutoff_utc=cutoff,
            feature_state_hash=recomputed_hash,
            admitted_record_ids=self.admitted_record_ids,
            audit_evidence_regime=resolved_audit_regime,
            withheld_future_record_count=self.withheld_future_record_count,
            withheld_future_reason=self.withheld_future_reason,
            withheld_future_record_digests=self.withheld_future_record_digests,
        )
        if self.audit_envelope_hash != expected_audit_hash:
            raise DecisionCardError(
                f"audit_envelope_hash mismatch: expected {expected_audit_hash}, "
                f"got {self.audit_envelope_hash}"
            )

        measurement = measure_feature_state_tokens(recomputed_json)
        if measurement.token_count > MAX_FEATURE_STATE_TOKENS:
            raise FeatureStateTokenLimitError(
                f"Feature state measured {measurement.token_count} tokens with "
                f"{measurement.tokenizer.identifier}, exceeding limit of "
                f"{MAX_FEATURE_STATE_TOKENS}"
            )
        if self.measured_feature_state_tokens != measurement.token_count:
            raise DecisionCardError(
                f"measured_feature_state_tokens mismatch: expected {measurement.token_count}, "
                f"got {self.measured_feature_state_tokens}"
            )

        assert_no_sealed_holdout_evidence(
            {
                "case_id": self.case_id,
                "source_identity": self.source_identity,
                "source_version": self.source_version,
                "question": self.question,
                "feature_state": self.feature_state,
            },
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=False,
            context=f"DecisionCard[{self.case_id}]",
        )
        return self

    def to_solver_view(self) -> SolverDecisionCardView:
        """Project strictly causal pre-cutoff solver view without future-only audit attributes."""
        return SolverDecisionCardView(
            case_id=self.case_id,
            source_identity=self.source_identity,
            source_version=self.source_version,
            observation_cutoff_utc=self.observation_cutoff_utc,
            question=self.question,
            choices=self.choices,
            question_fingerprint=self.question_fingerprint,
            feature_state=json.loads(self.feature_state_canonical_json),
            feature_state_canonical_json=self.feature_state_canonical_json,
            feature_state_hash=self.feature_state_hash,
            tokenizer=self.tokenizer,
            measured_feature_state_tokens=self.measured_feature_state_tokens,
            evidence_regime=self.evidence_regime,
            admitted_record_ids=self.admitted_record_ids,
            docjev_applied=self.docjev_applied,
        )

    def canonical_json(self) -> str:
        """Return deterministic canonical JSON representation of this decision card."""
        return canonical_serialize(self)


def _classify_causal_regime_from_stances(stances: Sequence[str]) -> EvidenceRegime:
    directional_stances = {s for s in stances if s != "neutral_unclear"}
    if not directional_stances:
        return "absent"
    if len(directional_stances) > 1:
        return "conflicting"
    return "sufficient"


def _classify_evidence_regime(
    admitted: Sequence[FictionalSourceRecord],
) -> EvidenceRegime:
    """Compute strictly causal solver-visible regime using ONLY admitted pre-cutoff records."""
    return _classify_causal_regime_from_stances([rec.signal_stance for rec in admitted])


def build_decision_card(
    *,
    case_id: str,
    source_identity: str,
    source_version: str,
    source_as_of_utc: datetime,
    actual_availability_utc: datetime,
    observation_cutoff_utc: datetime,
    question: str,
    choices: Sequence[str],
    records: Sequence[FictionalSourceRecord] = (),
    fit_cutoff_utc: datetime | None = None,
    reject_future_evidence: bool = False,
    extra_feature_fields: Mapping[str, Any] | None = None,
    raw_document_text_for_docjev: str | None = None,
) -> DecisionCard:
    """Build a reproducible offline decision card from original fictional records.

    Enforces:
    - Oct 2-15 research seal and any stricter `fit_cutoff_utc`
    - Strict timestamp ordering (`source_as_of_utc <= actual_availability_utc`)
    - Zero lookahead: records with `actual_availability_utc > observation_cutoff_utc` are either
      rejected (`reject_future_evidence=True`) or quarantined from `feature_state` so the solver
      never observes future facts and abstains with `cannot_tell`
    - Mandatory `cannot_tell` in `choices`
    - Exact 400-token ceiling measured with pinned `tiktoken==0.14.0` (`o200k_base`)
    """
    validated_choices = validate_choices_with_abstain(choices)
    cleaned_case_id = _validate_non_empty_str(case_id, field_name="case_id")
    cleaned_source_id = _validate_non_empty_str(source_identity, field_name="source_identity")
    cleaned_source_ver = _validate_non_empty_str(source_version, field_name="source_version")
    cleaned_question = _validate_non_empty_str(question, field_name="question")

    fit_cutoff = (
        assert_research_timestamp_allowed(fit_cutoff_utc, field_name="fit_cutoff_utc")
        if fit_cutoff_utc is not None
        else None
    )
    as_of = assert_research_timestamp_allowed(
        source_as_of_utc, field_name="source_as_of_utc", fit_cutoff_utc=fit_cutoff
    )
    avail = assert_research_timestamp_allowed(
        actual_availability_utc,
        field_name="actual_availability_utc",
        fit_cutoff_utc=fit_cutoff,
    )
    cutoff = assert_research_timestamp_allowed(
        observation_cutoff_utc,
        field_name="observation_cutoff_utc",
        fit_cutoff_utc=fit_cutoff,
    )
    if avail < as_of:
        raise TimestampOrderingError(
            f"Card {cleaned_case_id!r} actual_availability_utc ({_format_utc_iso(avail)}) "
            f"precedes source_as_of_utc ({_format_utc_iso(as_of)})"
        )
    if reject_future_evidence and avail > cutoff:
        raise TimestampOrderingError(
            f"Card {cleaned_case_id!r} actual_availability_utc ({_format_utc_iso(avail)}) "
            f"exceeds observation_cutoff_utc ({_format_utc_iso(cutoff)})"
        )

    admitted: list[FictionalSourceRecord] = []
    withheld_future: list[FictionalSourceRecord] = []
    seen_record_ids: set[str] = set()
    for record in records:
        if record.record_id in seen_record_ids:
            raise DecisionCardError(f"Duplicate record_id {record.record_id!r} in card inputs")
        seen_record_ids.add(record.record_id)
        if fit_cutoff is not None:
            assert_research_timestamp_allowed(
                record.source_as_of_utc,
                field_name=f"records[{record.record_id}].source_as_of_utc",
                fit_cutoff_utc=fit_cutoff,
            )
            assert_research_timestamp_allowed(
                record.actual_availability_utc,
                field_name=f"records[{record.record_id}].actual_availability_utc",
                fit_cutoff_utc=fit_cutoff,
            )
        if record.actual_availability_utc > cutoff:
            if reject_future_evidence:
                raise TimestampOrderingError(
                    f"Future record {record.record_id!r} available at "
                    f"{_format_utc_iso(record.actual_availability_utc)} exceeds "
                    f"observation_cutoff_utc ({_format_utc_iso(cutoff)})"
                )
            withheld_future.append(record)
        else:
            admitted.append(record)

    # Canonical deterministic ordering regardless of caller list order.
    admitted.sort(
        key=lambda r: (
            r.actual_availability_utc,
            r.source_as_of_utc,
            r.record_id,
        )
    )

    evidence_regime = _classify_evidence_regime(admitted)
    audit_evidence_regime: AuditEvidenceRegime = (
        "future_only" if (not admitted and withheld_future) else evidence_regime
    )
    withheld_future_reason: WithheldFutureReason = (
        "post_cutoff_future_evidence" if withheld_future else "none"
    )
    if audit_evidence_regime != "future_only" and avail > cutoff:
        raise TimestampOrderingError(
            f"Card {cleaned_case_id!r} actual_availability_utc ({_format_utc_iso(avail)}) "
            f"exceeds observation_cutoff_utc ({_format_utc_iso(cutoff)})"
        )

    # Strictly causal solver-visible feature_state: contains ZERO post-cutoff counts or flags.
    feature_state: dict[str, Any] = {
        "admitted_evidence": [
            {
                "actual_availability_utc": _format_utc_iso(rec.actual_availability_utc),
                "confidence_weight": _format_canonical_decimal(rec.confidence_weight),
                "document_kind": rec.document_kind,
                "issuer_alias": rec.issuer_alias,
                "record_id": rec.record_id,
                "required_source": rec.required_source,
                "signal_stance": rec.signal_stance,
                "source_as_of_utc": _format_utc_iso(rec.source_as_of_utc),
                "source_identity": rec.source_identity,
                "source_version": rec.source_version,
                "summary_facts": canonicalize_value(rec.summary_facts),
            }
            for rec in admitted
        ],
        "case_id": cleaned_case_id,
        "evidence_regime": evidence_regime,
        "observation_cutoff_utc": _format_utc_iso(cutoff),
        "source_identity": cleaned_source_id,
        "source_version": cleaned_source_ver,
    }

    docjev_applied = False
    if raw_document_text_for_docjev is not None:
        segments = apply_conditional_docjev_split_classify(raw_document_text_for_docjev)
        feature_state["docjev_segments"] = [
            {"category": seg.category, "excerpt": seg.excerpt, "index": seg.segment_index}
            for seg in segments
        ]
        docjev_applied = True

    if extra_feature_fields is not None:
        assert_no_sealed_holdout_evidence(
            extra_feature_fields,
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=False,
            context=f"DecisionCard[{cleaned_case_id}].extra_feature_fields",
        )
        for key in sorted(extra_feature_fields.keys()):
            if key in feature_state or key in _FORBIDDEN_SOLVER_STATE_KEYS:
                raise DecisionCardError(
                    f"extra_feature_fields may not overwrite reserved key {key!r}"
                )
            feature_state[key] = canonicalize_value(extra_feature_fields[key])

    feature_state_json = canonical_serialize(feature_state)
    feature_state_hash = hashlib.sha256(feature_state_json.encode("utf-8")).hexdigest()
    measurement = measure_feature_state_tokens(feature_state_json)
    if measurement.token_count > MAX_FEATURE_STATE_TOKENS:
        raise FeatureStateTokenLimitError(
            f"Feature state for case {cleaned_case_id!r} measured {measurement.token_count} "
            f"tokens with {measurement.tokenizer.identifier}, exceeding the "
            f"{MAX_FEATURE_STATE_TOKENS}-token boundary"
        )

    admitted_ids = tuple(rec.record_id for rec in admitted)
    withheld_digests = tuple(
        sorted(_compute_withheld_record_digest(rec) for rec in withheld_future)
    )
    audit_envelope_hash = _compute_audit_envelope_hash(
        case_id=cleaned_case_id,
        observation_cutoff_utc=cutoff,
        feature_state_hash=feature_state_hash,
        admitted_record_ids=admitted_ids,
        audit_evidence_regime=audit_evidence_regime,
        withheld_future_record_count=len(withheld_future),
        withheld_future_reason=withheld_future_reason,
        withheld_future_record_digests=withheld_digests,
    )

    return DecisionCard(
        case_id=cleaned_case_id,
        source_identity=cleaned_source_id,
        source_version=cleaned_source_ver,
        source_as_of_utc=as_of,
        actual_availability_utc=avail,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question=cleaned_question,
        choices=validated_choices,
        question_fingerprint=compute_question_fingerprint(cleaned_question, validated_choices),
        feature_state=feature_state,
        feature_state_canonical_json=feature_state_json,
        feature_state_hash=feature_state_hash,
        tokenizer=measurement.tokenizer,
        measured_feature_state_tokens=measurement.token_count,
        evidence_regime=evidence_regime,
        audit_evidence_regime=audit_evidence_regime,
        admitted_record_ids=admitted_ids,
        withheld_future_record_count=len(withheld_future),
        withheld_future_reason=withheld_future_reason,
        withheld_future_record_digests=withheld_digests,
        audit_envelope_hash=audit_envelope_hash,
        docjev_applied=docjev_applied,
    )


# ---------------------------------------------------------------------------
# Advisory-Only Directive & Typed Probability Result
# ---------------------------------------------------------------------------


class AdvisoryDirective(BaseModel):
    """Advisory-only veto/downsize semantics with explicit non-execution boundaries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    advisory_only: Literal[True] = True
    action: AdvisoryAction
    size_multiplier: Decimal
    order_eligible: Literal[False] = False
    alert_eligible: Literal[False] = False
    broker_eligible: Literal[False] = False
    live_risk_mutation_allowed: Literal[False] = False
    l8_integration_enabled: Literal[False] = False

    @model_validator(mode="after")
    def _validate_advisory_bounds(self) -> Self:
        mult = _validate_finite_decimal(self.size_multiplier, field_name="size_multiplier")
        if mult < _ZERO or mult > _ONE:
            raise AdvisoryBoundaryViolationError(
                f"Advisory size_multiplier must remain in [0, 1] (veto/downsize only), got {mult}"
            )
        if self.action == "veto" and mult != _ZERO:
            raise AdvisoryBoundaryViolationError(
                f"veto advisory action requires size_multiplier == 0, got {mult}"
            )
        if self.action == "downsize" and not (_ZERO < mult < _ONE):
            raise AdvisoryBoundaryViolationError(
                f"downsize advisory action requires 0 < size_multiplier < 1, got {mult}"
            )
        if self.action == "none" and mult != _ONE:
            raise AdvisoryBoundaryViolationError(
                f"none advisory action requires size_multiplier == 1, got {mult}"
            )
        return self


class TypedProbabilityResult(BaseModel):
    """Typed offline probability output retaining requested & returned model identities."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.jev-probability-result.v1"] = "tier0.jev-probability-result.v1"
    case_id: str = Field(min_length=1)
    question_fingerprint: str = Field(min_length=64, max_length=64)
    feature_state_hash: str = Field(min_length=64, max_length=64)
    measured_feature_state_tokens: int = Field(ge=1, le=MAX_FEATURE_STATE_TOKENS)
    tokenizer_id: str = Field(min_length=1)
    probabilities: dict[str, Decimal]
    selected_choice: str = Field(min_length=1)
    abstained: bool
    abstention_reason: AbstentionReason
    advisory: AdvisoryDirective
    backend_role_id: BackendRoleId
    hosted_jev_backend: bool
    requested_model: str = Field(min_length=1)
    returned_model: str = Field(min_length=1)
    returned_model_is_fictional_fixture: Literal[True] = True
    backend_metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "case_id",
        "tokenizer_id",
        "selected_choice",
        "requested_model",
        "returned_model",
    )
    @classmethod
    def _clean_required_strings(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def _validate_probability_simplex(self) -> Self:
        if ABSTAIN_CHOICE not in self.probabilities:
            raise ChoiceContractError(
                f"TypedProbabilityResult.probabilities must include {ABSTAIN_CHOICE!r}"
            )
        if len(self.probabilities) < 2:
            raise ChoiceContractError("probabilities must cover at least 2 choices")
        total = _ZERO
        canonical_probs: dict[str, Decimal] = {}
        for choice in sorted(self.probabilities.keys()):
            val = _validate_finite_decimal(
                self.probabilities[choice], field_name=f"probabilities[{choice!r}]"
            )
            if val < _ZERO or val > _ONE:
                raise DecisionCardError(f"Probability for {choice!r} must be in [0, 1], got {val}")
            canonical_probs[choice] = val
            total += val
        if total != _ONE:
            raise DecisionCardError(
                f"TypedProbabilityResult probabilities must sum to exactly 1, got {total}"
            )
        if self.selected_choice not in canonical_probs:
            raise ChoiceContractError(
                f"selected_choice {self.selected_choice!r} not in probabilities"
            )
        max_prob = max(canonical_probs.values())
        if canonical_probs[self.selected_choice] != max_prob:
            raise DecisionCardError(
                f"selected_choice {self.selected_choice!r} does not attain max probability "
                f"{max_prob}"
            )
        expected_abstained = self.selected_choice == ABSTAIN_CHOICE
        if self.abstained != expected_abstained:
            raise DecisionCardError(
                f"abstained={self.abstained} inconsistent with "
                f"selected_choice={self.selected_choice!r}"
            )
        if self.abstained and self.abstention_reason == "none":
            raise DecisionCardError("Abstained result must record a non-'none' abstention_reason")
        if not self.abstained and self.abstention_reason != "none":
            raise DecisionCardError(
                f"Non-abstained result must have abstention_reason='none', "
                f"got {self.abstention_reason!r}"
            )
        expected_hosted_jev = self.backend_role_id == "typesafe_sdk"
        if self.hosted_jev_backend != expected_hosted_jev:
            raise DecisionCardError(
                f"hosted_jev_backend={self.hosted_jev_backend} inconsistent with "
                f"backend_role_id={self.backend_role_id!r}"
            )
        meta_provider = (
            self.backend_metadata.get("provider")
            if self.backend_role_id == "system_one_adapter"
            and isinstance(self.backend_metadata.get("provider"), str)
            else None
        )
        _validate_role_appropriate_returned_model(
            self.returned_model,
            role_id=self.backend_role_id,
            provider=meta_provider,
        )
        object.__setattr__(self, "probabilities", canonical_probs)
        return self

    def canonical_json(self) -> str:
        """Return deterministic canonical JSON representation of this probability result."""
        return canonical_serialize(self)


# ---------------------------------------------------------------------------
# Offline Comparison Backends (Zero Empirical Calls, Zero Credentials)
# ---------------------------------------------------------------------------


class BackendDescriptor(BaseModel):
    """Canonical description of an offline comparison backend bound to a frozen batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role_id: BackendRoleId
    display_name: str = Field(min_length=1)
    version: str = Field(min_length=1)
    spdx_license: str = Field(min_length=1)
    pin_ref: str = Field(min_length=1)
    requested_model: str = Field(min_length=1)
    hosted_jev_backend: bool
    offline_fixture_only: Literal[True] = True
    separately_governed_access: bool = False
    adapter_extra: str | None = None
    provider: str | None = None
    provider_model: str | None = None
    entry_method: str | None = None
    http_method: str | None = None
    endpoint_path: str | None = None

    @model_validator(mode="after")
    def _validate_backend_identity(self) -> Self:
        expected_role = UPSTREAM_ROLE_REGISTRY[self.role_id]
        if self.version != expected_role.version:
            raise DecisionCardError(
                f"{self.role_id} version must match pinned {expected_role.version!r}, "
                f"got {self.version!r}"
            )
        if self.spdx_license != expected_role.spdx_license:
            raise DecisionCardError(
                f"{self.role_id} spdx_license must match pinned {expected_role.spdx_license!r}, "
                f"got {self.spdx_license!r}"
            )
        if self.pin_ref != expected_role.pin_ref:
            raise DecisionCardError(
                f"{self.role_id} pin_ref must match pinned {expected_role.pin_ref!r}, "
                f"got {self.pin_ref!r}"
            )

        if self.role_id == "typesafe_sdk":
            if self.hosted_jev_backend is not True:
                raise DecisionCardError("typesafe_sdk descriptor must set hosted_jev_backend=True")
            if self.requested_model != TYPESAFE_HOSTED_MODEL_ID:
                raise DecisionCardError(
                    f"typesafe_sdk descriptor must specify pinned hosted model "
                    f"{TYPESAFE_HOSTED_MODEL_ID!r}, got {self.requested_model!r}"
                )
        elif self.role_id == "system_one_adapter":
            if self.hosted_jev_backend is not False:
                raise DecisionCardError(
                    "system_one_adapter is a distinct comparator backend (hosted_jev_backend=False)"
                )
            if self.adapter_extra not in SYSTEM_ONE_ALLOWED_EXTRAS:
                raise DecisionCardError(
                    f"system_one_adapter extra must be one of {SYSTEM_ONE_ALLOWED_EXTRAS}, "
                    f"got {self.adapter_extra!r}"
                )
            if self.provider != self.adapter_extra:
                raise DecisionCardError(
                    f"system_one_adapter provider ({self.provider!r}) must match "
                    f"adapter_extra ({self.adapter_extra!r})"
                )
            if self.entry_method not in SYSTEM_ONE_ALLOWED_ENTRY_METHODS:
                raise DecisionCardError(
                    f"system_one_adapter entry_method must be one of "
                    f"{SYSTEM_ONE_ALLOWED_ENTRY_METHODS}, got {self.entry_method!r}"
                )
            if not self.provider_model or self.provider_model != self.requested_model:
                raise DecisionCardError(
                    "system_one_adapter requires explicit provider_model matching requested_model"
                )
            if _JEV_MODEL_ALIAS_RE.search(self.provider_model):
                raise DecisionCardError(
                    f"system_one_adapter comparator must specify a provider model distinct from "
                    f"hosted Jev, got {self.provider_model!r}"
                )
        elif self.role_id == "openai_decisions":
            if self.hosted_jev_backend is not False:
                raise DecisionCardError(
                    "openai_decisions descriptor must set hosted_jev_backend=False"
                )
            if self.separately_governed_access is not True:
                raise DecisionCardError(
                    "openai_decisions descriptor must set separately_governed_access=True"
                )
            if (
                self.http_method != OPENAI_DECISIONS_HTTP_METHOD
                or self.endpoint_path != OPENAI_DECISIONS_ENDPOINT_PATH
            ):
                raise DecisionCardError("openai_decisions descriptor must bind POST /v1/decisions")
            if _JEV_MODEL_ALIAS_RE.search(self.requested_model):
                raise DecisionCardError(
                    f"openai_decisions comparator must specify a model distinct from hosted Jev, "
                    f"got {self.requested_model!r}"
                )
        return self


class OfflineDecisionBackend(Protocol):
    """Protocol for deterministic offline comparison backends."""

    @property
    def descriptor(self) -> BackendDescriptor: ...

    def evaluate(self, card: SolverDecisionCardView) -> TypedProbabilityResult: ...


def _build_simplex_probabilities(
    choices: tuple[str, ...],
    *,
    primary_choice: str,
    primary_mass: Decimal,
) -> dict[str, Decimal]:
    """Allocate exact Decimal probability simplex summing strictly to Decimal('1')."""
    if primary_choice not in choices:
        raise ChoiceContractError(
            f"primary_choice {primary_choice!r} not present in choices {choices!r}"
        )
    primary_q = primary_mass.quantize(_QUANT_PROB)
    others = sorted(c for c in choices if c != primary_choice)
    remainder = (_ONE - primary_q).quantize(_QUANT_PROB)
    probs: dict[str, Decimal] = {primary_choice: primary_q}
    if not others:
        return probs
    base_share = (remainder / Decimal(len(others))).quantize(_QUANT_PROB)
    allocated = _ZERO
    for idx, choice in enumerate(others):
        if idx == len(others) - 1:
            share = (remainder - allocated).quantize(_QUANT_PROB)
        else:
            share = base_share
            allocated += share
        probs[choice] = share
    return {choice: probs[choice] for choice in sorted(probs)}


def _derive_deterministic_decision(
    card: SolverDecisionCardView,
    *,
    primary_confidence_bias: Decimal,
) -> tuple[dict[str, Decimal], str, AbstentionReason, AdvisoryDirective]:
    """Pure causal offline fixture solver operating solely on hashed `card.feature_state`."""
    admitted = card.feature_state.get("admitted_evidence", [])
    causal_regime = _classify_causal_regime_from_stances(
        [str(item.get("signal_stance", "")) for item in admitted if isinstance(item, Mapping)]
    )
    if causal_regime == "absent":
        probs = _build_simplex_probabilities(
            card.choices, primary_choice=ABSTAIN_CHOICE, primary_mass=Decimal("0.880000")
        )
        return (
            probs,
            ABSTAIN_CHOICE,
            "absent_evidence",
            AdvisoryDirective(action="downsize", size_multiplier=Decimal("0.50")),
        )
    if causal_regime == "conflicting":
        probs = _build_simplex_probabilities(
            card.choices, primary_choice=ABSTAIN_CHOICE, primary_mass=Decimal("0.820000")
        )
        return (
            probs,
            ABSTAIN_CHOICE,
            "conflicting_evidence",
            AdvisoryDirective(action="downsize", size_multiplier=Decimal("0.50")),
        )

    stances = {
        str(item.get("signal_stance", ""))
        for item in admitted
        if isinstance(item, Mapping) and str(item.get("signal_stance", "")) != "neutral_unclear"
    }
    if len(stances) != 1:
        probs = _build_simplex_probabilities(
            card.choices, primary_choice=ABSTAIN_CHOICE, primary_mass=Decimal("0.800000")
        )
        return (
            probs,
            ABSTAIN_CHOICE,
            "conflicting_evidence",
            AdvisoryDirective(action="downsize", size_multiplier=Decimal("0.50")),
        )

    stance = next(iter(stances))
    weights = [
        Decimal(str(item.get("confidence_weight", "0.50")))
        for item in admitted
        if isinstance(item, Mapping)
    ]
    mean_weight = sum(weights, _ZERO) / Decimal(len(weights))
    raw_mass = Decimal("0.550000") + (mean_weight * Decimal("0.350000")) + primary_confidence_bias
    primary_mass = min(Decimal("0.950000"), max(Decimal("0.600000"), raw_mass)).quantize(
        _QUANT_PROB
    )

    preferred_by_stance: dict[str, tuple[str, AdvisoryDirective]] = {
        "veto_risk": ("veto", AdvisoryDirective(action="veto", size_multiplier=Decimal("0"))),
        "downsize_risk": (
            "downsize",
            AdvisoryDirective(action="downsize", size_multiplier=Decimal("0.50")),
        ),
        "clear_pass": ("no_veto", AdvisoryDirective(action="none", size_multiplier=Decimal("1"))),
    }
    target_choice, directive = preferred_by_stance[stance]
    if target_choice not in card.choices:
        probs = _build_simplex_probabilities(
            card.choices, primary_choice=ABSTAIN_CHOICE, primary_mass=Decimal("0.850000")
        )
        return (
            probs,
            ABSTAIN_CHOICE,
            "absent_evidence",
            AdvisoryDirective(action="downsize", size_multiplier=Decimal("0.50")),
        )

    probs = _build_simplex_probabilities(
        card.choices, primary_choice=target_choice, primary_mass=primary_mass
    )
    return probs, target_choice, "none", directive


class OfflineTypeSafeJevBackend:
    """Offline fixture backend for Official TypeSafe SDK 0.7.6 (MIT), model `jev-1.14.0`."""

    def __init__(
        self,
        *,
        requested_model: str = TYPESAFE_HOSTED_MODEL_ID,
        returned_model: str | None = None,
    ) -> None:
        cleaned_req = _validate_non_empty_str(requested_model, field_name="requested_model")
        role = UPSTREAM_ROLE_REGISTRY["typesafe_sdk"]
        self._descriptor = BackendDescriptor(
            role_id="typesafe_sdk",
            display_name=role.display_name,
            version=role.version,
            spdx_license=role.spdx_license,
            pin_ref=role.pin_ref,
            requested_model=cleaned_req,
            hosted_jev_backend=True,
        )
        cleaned_ret = (
            _validate_role_appropriate_returned_model(returned_model, role_id="typesafe_sdk")
            if returned_model is not None
            else _validate_role_appropriate_returned_model(
                f"{FICTIONAL_RETURNED_MODEL_PREFIX}typesafe-sdk:{cleaned_req}",
                role_id="typesafe_sdk",
            )
        )
        self._requested_model = cleaned_req
        self._returned_model = cleaned_ret

    @property
    def descriptor(self) -> BackendDescriptor:
        return self._descriptor

    def evaluate(self, card: SolverDecisionCardView | DecisionCard) -> TypedProbabilityResult:
        solver_card = card.to_solver_view() if isinstance(card, DecisionCard) else card
        probs, selected, reason, advisory = _derive_deterministic_decision(
            solver_card, primary_confidence_bias=Decimal("0.000000")
        )
        return TypedProbabilityResult(
            case_id=solver_card.case_id,
            question_fingerprint=solver_card.question_fingerprint,
            feature_state_hash=solver_card.feature_state_hash,
            measured_feature_state_tokens=solver_card.measured_feature_state_tokens,
            tokenizer_id=solver_card.tokenizer.identifier,
            probabilities=probs,
            selected_choice=selected,
            abstained=selected == ABSTAIN_CHOICE,
            abstention_reason=reason,
            advisory=advisory,
            backend_role_id="typesafe_sdk",
            hosted_jev_backend=True,
            requested_model=self._requested_model,
            returned_model=self._returned_model,
            returned_model_is_fictional_fixture=True,
            backend_metadata={
                "hosted_jev_backend": True,
                "offline_fixture_only": True,
                "pin_ref": self._descriptor.pin_ref,
                "returned_model_is_fictional_fixture": True,
                "spdx_license": self._descriptor.spdx_license,
            },
        )


class OfflineSystemOneAdapterBackend:
    """Offline fixture backend for Official System One adapter 0.2.1 (MIT).

    Matches pinned upstream `typesafe-ai/system-one-adapter-python` at commit
    `e1d4cc938204b22fc5a3c3aca7044072fe3f712d`: extras `openai`, `anthropic`, `gemini` and
    entry `SystemOneAdapterClient.system_one` (or async mirror
    `AsyncSystemOneAdapterClient.system_one`) with explicit provider and provider model distinct
    from hosted Jev (`jev-1.14.0`).
    """

    def __init__(
        self,
        *,
        adapter_extra: str = DEFAULT_SYSTEM_ONE_EXTRA,
        provider: str | None = None,
        provider_model: str = DEFAULT_SYSTEM_ONE_PROVIDER_MODEL,
        entry_method: str = DEFAULT_SYSTEM_ONE_ENTRY_METHOD,
        returned_model: str | None = None,
    ) -> None:
        cleaned_extra = _validate_non_empty_str(adapter_extra, field_name="adapter_extra")
        cleaned_provider = (
            _validate_non_empty_str(provider, field_name="provider")
            if provider is not None
            else cleaned_extra
        )
        cleaned_model = _validate_non_empty_str(provider_model, field_name="provider_model")
        cleaned_method = _validate_non_empty_str(entry_method, field_name="entry_method")
        role = UPSTREAM_ROLE_REGISTRY["system_one_adapter"]
        self._descriptor = BackendDescriptor(
            role_id="system_one_adapter",
            display_name=role.display_name,
            version=role.version,
            spdx_license=role.spdx_license,
            pin_ref=role.pin_ref,
            requested_model=cleaned_model,
            hosted_jev_backend=False,
            adapter_extra=cleaned_extra,
            provider=cleaned_provider,
            provider_model=cleaned_model,
            entry_method=cleaned_method,
        )
        cleaned_ret = (
            _validate_role_appropriate_returned_model(
                returned_model,
                role_id="system_one_adapter",
                provider=cleaned_provider,
            )
            if returned_model is not None
            else _validate_role_appropriate_returned_model(
                f"{FICTIONAL_RETURNED_MODEL_PREFIX}system-one:{cleaned_provider}:{cleaned_model}",
                role_id="system_one_adapter",
                provider=cleaned_provider,
            )
        )
        self._requested_model = cleaned_model
        self._returned_model = cleaned_ret

    @property
    def descriptor(self) -> BackendDescriptor:
        return self._descriptor

    def evaluate(self, card: SolverDecisionCardView | DecisionCard) -> TypedProbabilityResult:
        solver_card = card.to_solver_view() if isinstance(card, DecisionCard) else card
        probs, selected, reason, advisory = _derive_deterministic_decision(
            solver_card, primary_confidence_bias=Decimal("-0.020000")
        )
        return TypedProbabilityResult(
            case_id=solver_card.case_id,
            question_fingerprint=solver_card.question_fingerprint,
            feature_state_hash=solver_card.feature_state_hash,
            measured_feature_state_tokens=solver_card.measured_feature_state_tokens,
            tokenizer_id=solver_card.tokenizer.identifier,
            probabilities=probs,
            selected_choice=selected,
            abstained=selected == ABSTAIN_CHOICE,
            abstention_reason=reason,
            advisory=advisory,
            backend_role_id="system_one_adapter",
            hosted_jev_backend=False,
            requested_model=self._requested_model,
            returned_model=self._returned_model,
            returned_model_is_fictional_fixture=True,
            backend_metadata={
                "adapter_extra": self._descriptor.adapter_extra,
                "entry_method": self._descriptor.entry_method,
                "hosted_jev_backend": False,
                "offline_fixture_only": True,
                "pin_ref": self._descriptor.pin_ref,
                "provider": self._descriptor.provider,
                "provider_model": self._descriptor.provider_model,
                "returned_model_is_fictional_fixture": True,
                "spdx_license": self._descriptor.spdx_license,
            },
        )


class OfflineOpenAIDecisionsBackend:
    """Offline fixture backend for OpenAI Decisions (`POST /v1/decisions`), separately governed."""

    def __init__(
        self,
        *,
        requested_model: str = "openai-decisions-prospective-v1",
        returned_model: str | None = None,
    ) -> None:
        cleaned_req = _validate_non_empty_str(requested_model, field_name="requested_model")
        role = UPSTREAM_ROLE_REGISTRY["openai_decisions"]
        self._descriptor = BackendDescriptor(
            role_id="openai_decisions",
            display_name=role.display_name,
            version=role.version,
            spdx_license=role.spdx_license,
            pin_ref=role.pin_ref,
            requested_model=cleaned_req,
            hosted_jev_backend=False,
            separately_governed_access=True,
            http_method=OPENAI_DECISIONS_HTTP_METHOD,
            endpoint_path=OPENAI_DECISIONS_ENDPOINT_PATH,
        )
        cleaned_ret = (
            _validate_role_appropriate_returned_model(
                returned_model,
                role_id="openai_decisions",
            )
            if returned_model is not None
            else _validate_role_appropriate_returned_model(
                f"{FICTIONAL_RETURNED_MODEL_PREFIX}openai-decisions:{cleaned_req}",
                role_id="openai_decisions",
            )
        )
        self._requested_model = cleaned_req
        self._returned_model = cleaned_ret

    @property
    def descriptor(self) -> BackendDescriptor:
        return self._descriptor

    def evaluate(self, card: SolverDecisionCardView | DecisionCard) -> TypedProbabilityResult:
        solver_card = card.to_solver_view() if isinstance(card, DecisionCard) else card
        probs, selected, reason, advisory = _derive_deterministic_decision(
            solver_card, primary_confidence_bias=Decimal("0.015000")
        )
        return TypedProbabilityResult(
            case_id=solver_card.case_id,
            question_fingerprint=solver_card.question_fingerprint,
            feature_state_hash=solver_card.feature_state_hash,
            measured_feature_state_tokens=solver_card.measured_feature_state_tokens,
            tokenizer_id=solver_card.tokenizer.identifier,
            probabilities=probs,
            selected_choice=selected,
            abstained=selected == ABSTAIN_CHOICE,
            abstention_reason=reason,
            advisory=advisory,
            backend_role_id="openai_decisions",
            hosted_jev_backend=False,
            requested_model=self._requested_model,
            returned_model=self._returned_model,
            returned_model_is_fictional_fixture=True,
            backend_metadata={
                "endpoint_path": OPENAI_DECISIONS_ENDPOINT_PATH,
                "hosted_jev_backend": False,
                "http_method": OPENAI_DECISIONS_HTTP_METHOD,
                "offline_fixture_only": True,
                "returned_model_is_fictional_fixture": True,
                "separately_governed_access": True,
            },
        )


# ---------------------------------------------------------------------------
# Ordinary Evaluation Entry Point & Prospective Batch Freezing
# ---------------------------------------------------------------------------


class FreshnessPolicy(BaseModel):
    """Workload-declared freshness policy registered before freezing and scoring.

    - `prospective_fresh`: requires an explicit non-negative `max_source_age_seconds`
      (no universal default) and evaluates each required source's `source_as_of_utc`
      against `observation_cutoff_utc`, separately from `actual_availability_utc <= cutoff`.
    - `historical_offline_replay`: explicitly declared historical offline replay allowing
      unbounded source age (`max_source_age_seconds=None`) while preserving PIT/FIT seals.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    policy_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    effective_from_utc: datetime
    effective_until_utc: datetime | None = None
    mode: FreshnessMode
    max_source_age_seconds: int | None = None

    @field_validator("policy_id", "policy_version")
    @classmethod
    def _clean_policy_strings(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def _validate_policy_contract(self) -> Self:
        eff_from = assert_research_timestamp_allowed(
            self.effective_from_utc, field_name="effective_from_utc"
        )
        eff_until = (
            assert_research_timestamp_allowed(
                self.effective_until_utc, field_name="effective_until_utc"
            )
            if self.effective_until_utc is not None
            else None
        )
        if eff_until is not None and eff_until < eff_from:
            raise FreshnessPolicyError(
                f"FreshnessPolicy {self.policy_id!r} effective_until_utc "
                f"({_format_utc_iso(eff_until)}) precedes effective_from_utc "
                f"({_format_utc_iso(eff_from)})"
            )
        if self.mode == "prospective_fresh":
            if (
                self.max_source_age_seconds is None
                or isinstance(self.max_source_age_seconds, bool)
                or self.max_source_age_seconds < 0
            ):
                raise FreshnessPolicyError(
                    "prospective_fresh mode requires an explicit non-negative integer "
                    "max_source_age_seconds (no universal default age)"
                )
        elif self.max_source_age_seconds is not None:
            raise FreshnessPolicyError(
                "historical_offline_replay mode must set max_source_age_seconds=None "
                "(unbounded age applies only to explicitly declared historical replay)"
            )
        object.__setattr__(self, "effective_from_utc", eff_from)
        object.__setattr__(self, "effective_until_utc", eff_until)
        return self

    def assert_applicable_at(self, observation_cutoff_utc: datetime) -> None:
        """Require this dated policy to be effective at `observation_cutoff_utc`."""
        cutoff = normalize_aware_utc(observation_cutoff_utc, field_name="observation_cutoff_utc")
        if cutoff < self.effective_from_utc:
            raise FreshnessPolicyError(
                f"FreshnessPolicy {self.policy_id!r} is not effective yet at "
                f"{_format_utc_iso(cutoff)} (effective_from_utc="
                f"{_format_utc_iso(self.effective_from_utc)})"
            )
        if self.effective_until_utc is not None and cutoff > self.effective_until_utc:
            raise FreshnessPolicyError(
                f"FreshnessPolicy {self.policy_id!r} expired before "
                f"{_format_utc_iso(cutoff)} (effective_until_utc="
                f"{_format_utc_iso(self.effective_until_utc)})"
            )

    def receipt_sha256(self) -> str:
        """Return deterministic SHA-256 receipt digest for this freshness policy."""
        return canonical_sha256(self)


def _effective_card_availability_utc(card: DecisionCard) -> datetime | None:
    """Return the latest UTC instant at which admitted evidence in `card` became available.

    Depends strictly on admitted evidence and causal card availability (`<= cutoff`),
    never on withheld post-cutoff future records.
    """
    raw_admitted = card.feature_state.get("admitted_evidence", [])
    avail_points: list[datetime] = []
    if card.actual_availability_utc <= card.observation_cutoff_utc:
        avail_points.append(card.actual_availability_utc)
    for idx, item in enumerate(raw_admitted):
        if isinstance(item, Mapping) and "actual_availability_utc" in item:
            avail_points.append(
                _parse_utc_iso_strict(
                    item["actual_availability_utc"],
                    field_name=(
                        f"card[{card.case_id}].admitted_evidence[{idx}].actual_availability_utc"
                    ),
                )
            )
    if not avail_points:
        return None
    return max(avail_points)


def _oldest_required_source_as_of_utc(card: DecisionCard) -> datetime:
    """Return oldest required-source `source_as_of_utc` for `card` (causal, pre-cutoff only)."""
    as_of_points: list[datetime] = [card.source_as_of_utc]
    raw_admitted = card.feature_state.get("admitted_evidence", [])
    for idx, item in enumerate(raw_admitted):
        if isinstance(item, Mapping) and item.get("required_source", True) is True:
            as_of_points.append(
                _parse_utc_iso_strict(
                    item.get("source_as_of_utc"),
                    field_name=f"card[{card.case_id}].admitted_evidence[{idx}].source_as_of_utc",
                )
            )
    return min(as_of_points)


def evaluate_card_freshness(
    card: DecisionCard,
    policy: FreshnessPolicy,
) -> datetime:
    """Validate `policy` applicability and required-source age against `observation_cutoff_utc`.

    - Separately evaluates each required source's `source_as_of_utc` age against
      `card.observation_cutoff_utc` (equality at `max_source_age_seconds` passes).
    - Neither a later freeze timestamp, publication/availability timestamp, nor a newer
      companion record can refresh an expired required source.
    - Returns the oldest required-source `source_as_of_utc` for cryptographic batch binding.
    """
    if not isinstance(policy, FreshnessPolicy):
        raise FreshnessPolicyError(
            f"A registered FreshnessPolicy is required, got {type(policy).__name__}"
        )
    policy.assert_applicable_at(card.observation_cutoff_utc)
    oldest_as_of = _oldest_required_source_as_of_utc(card)
    if policy.mode == "historical_offline_replay":
        return oldest_as_of

    assert policy.max_source_age_seconds is not None
    if card.actual_availability_utc > card.observation_cutoff_utc:
        raise FreshnessPolicyError(
            f"Card {card.case_id!r} required source actual_availability_utc "
            f"({_format_utc_iso(card.actual_availability_utc)}) exceeds observation_cutoff_utc "
            f"({_format_utc_iso(card.observation_cutoff_utc)}); cannot certify prospective "
            "freshness when required source is unavailable at cutoff"
        )
    if _effective_card_availability_utc(card) is None:
        raise FreshnessPolicyError(
            f"Card {card.case_id!r} has null admitted availability at observation_cutoff_utc "
            f"({_format_utc_iso(card.observation_cutoff_utc)}); cannot certify prospective "
            "freshness"
        )
    max_age = timedelta(seconds=policy.max_source_age_seconds)
    card_age = card.observation_cutoff_utc - card.source_as_of_utc
    if card_age > max_age:
        raise FreshnessPolicyError(
            f"Card {card.case_id!r} required source_as_of_utc "
            f"({_format_utc_iso(card.source_as_of_utc)}) age ({card_age.total_seconds():.0f}s) "
            f"at observation_cutoff_utc ({_format_utc_iso(card.observation_cutoff_utc)}) exceeds "
            f"registered maximum {policy.max_source_age_seconds}s"
        )
    raw_admitted = card.feature_state.get("admitted_evidence", [])
    for idx, item in enumerate(raw_admitted):
        if not isinstance(item, Mapping) or item.get("required_source", True) is not True:
            continue
        rec_id = str(item.get("record_id", f"index-{idx}"))
        rec_as_of = _parse_utc_iso_strict(
            item.get("source_as_of_utc"),
            field_name=f"card[{card.case_id}].admitted_evidence[{idx}].source_as_of_utc",
        )
        rec_age = card.observation_cutoff_utc - rec_as_of
        if rec_age > max_age:
            raise FreshnessPolicyError(
                f"Card {card.case_id!r} required record {rec_id!r} source_as_of_utc "
                f"({_format_utc_iso(rec_as_of)}) age ({rec_age.total_seconds():.0f}s) at "
                f"observation_cutoff_utc ({_format_utc_iso(card.observation_cutoff_utc)}) exceeds "
                f"registered maximum {policy.max_source_age_seconds}s"
            )
    return oldest_as_of


def _assert_card_causal_at_time(
    card: DecisionCard,
    *,
    instant_utc: datetime,
    instant_name: str,
) -> datetime | None:
    """Verify `card` uses only evidence available at or before `instant_utc` and cutoff."""
    if instant_utc < card.source_as_of_utc:
        raise TimestampOrderingError(
            f"{instant_name} ({_format_utc_iso(instant_utc)}) precedes card {card.case_id!r} "
            f"source_as_of_utc ({_format_utc_iso(card.source_as_of_utc)})"
        )
    effective_avail = _effective_card_availability_utc(card)
    if effective_avail is not None and instant_utc < effective_avail:
        raise TimestampOrderingError(
            f"{instant_name} ({_format_utc_iso(instant_utc)}) precedes card {card.case_id!r} "
            f"actual_availability_utc ({_format_utc_iso(effective_avail)}); prospective "
            "evaluation cannot use evidence not yet available"
        )
    if instant_utc < card.observation_cutoff_utc:
        raise TimestampOrderingError(
            f"{instant_name} ({_format_utc_iso(instant_utc)}) precedes card {card.case_id!r} "
            f"observation_cutoff_utc ({_format_utc_iso(card.observation_cutoff_utc)})"
        )
    return effective_avail


def evaluate_decision_card(
    card: DecisionCard,
    *,
    backend: OfflineDecisionBackend | None = None,
    evaluation_time_utc: datetime | None = None,
    freshness_policy: FreshnessPolicy | None = None,
) -> TypedProbabilityResult:
    """Ordinary offline evaluation entry point for a single reproducible decision card."""
    if evaluation_time_utc is not None:
        eval_ts = assert_research_timestamp_allowed(
            evaluation_time_utc,
            field_name="evaluation_time_utc",
            fit_cutoff_utc=card.fit_cutoff_utc,
        )
        _assert_card_causal_at_time(card, instant_utc=eval_ts, instant_name="evaluation_time_utc")
    if freshness_policy is not None:
        evaluate_card_freshness(card, freshness_policy)

    active_backend: OfflineDecisionBackend = (
        backend if backend is not None else OfflineTypeSafeJevBackend()
    )
    descriptor = getattr(active_backend, "descriptor", None)
    if not isinstance(descriptor, BackendDescriptor):
        raise DecisionCardError(
            f"Backend descriptor must be a BackendDescriptor, got {type(descriptor).__name__}"
        )
    evaluate_fn = getattr(active_backend, "evaluate", None)
    if not callable(evaluate_fn):
        raise DecisionCardError(
            f"Backend {descriptor.role_id!r} must expose a callable evaluate(card) method"
        )
    solver_view = card.to_solver_view()
    result = evaluate_fn(solver_view)
    if not isinstance(result, TypedProbabilityResult):
        raise DecisionCardError(
            f"Backend {descriptor.role_id!r} returned invalid result type "
            f"{type(result).__name__}; expected TypedProbabilityResult"
        )
    if set(result.probabilities.keys()) != set(card.choices):
        raise ChoiceContractError(
            f"Backend probability keys {sorted(result.probabilities)} do not match "
            f"card choices {sorted(card.choices)}"
        )
    if result.case_id != card.case_id:
        raise DecisionCardError(
            f"Result case_id {result.case_id!r} mismatches card case_id {card.case_id!r}"
        )
    if result.question_fingerprint != card.question_fingerprint:
        raise DecisionCardError("Result question_fingerprint mismatches card")
    if result.feature_state_hash != card.feature_state_hash:
        raise DecisionCardError("Result feature_state_hash mismatches card")
    if result.measured_feature_state_tokens != card.measured_feature_state_tokens:
        raise DecisionCardError("Result measured_feature_state_tokens mismatches card")
    if result.tokenizer_id != card.tokenizer.identifier:
        raise DecisionCardError(
            f"Result tokenizer_id {result.tokenizer_id!r} mismatches card tokenizer "
            f"{card.tokenizer.identifier!r}"
        )
    if result.backend_role_id != descriptor.role_id:
        raise DecisionCardError(
            f"Result backend_role_id {result.backend_role_id!r} mismatches backend descriptor "
            f"{descriptor.role_id!r}"
        )
    if result.hosted_jev_backend != descriptor.hosted_jev_backend:
        raise DecisionCardError(
            f"Result hosted_jev_backend ({result.hosted_jev_backend}) mismatches backend "
            f"descriptor ({descriptor.hosted_jev_backend})"
        )
    if result.requested_model != descriptor.requested_model:
        raise DecisionCardError(
            f"Result requested_model {result.requested_model!r} mismatches backend descriptor "
            f"{descriptor.requested_model!r}"
        )
    _validate_role_appropriate_returned_model(
        result.returned_model,
        role_id=descriptor.role_id,
        provider=descriptor.provider,
    )
    if descriptor.role_id == "system_one_adapter":
        for meta_key, expected_val in (
            ("adapter_extra", descriptor.adapter_extra),
            ("provider", descriptor.provider),
            ("provider_model", descriptor.provider_model),
            ("entry_method", descriptor.entry_method),
        ):
            if result.backend_metadata.get(meta_key) != expected_val:
                raise DecisionCardError(
                    f"Result backend_metadata[{meta_key!r}] "
                    f"({result.backend_metadata.get(meta_key)!r}) mismatches descriptor "
                    f"({expected_val!r})"
                )
    elif descriptor.role_id == "openai_decisions":
        for meta_key, expected_val in (
            ("http_method", OPENAI_DECISIONS_HTTP_METHOD),
            ("endpoint_path", OPENAI_DECISIONS_ENDPOINT_PATH),
            ("separately_governed_access", True),
        ):
            if result.backend_metadata.get(meta_key) != expected_val:
                raise DecisionCardError(
                    f"Result backend_metadata[{meta_key!r}] mismatches openai_decisions descriptor"
                )
    return result


class SourceAuthorization(BaseModel):
    """Explicit offline source authorization bound into every frozen prospective batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    authorization_id: str = Field(min_length=1)
    authorized_by: str = Field(min_length=1)
    allowed_sources: tuple[str, ...]
    offline_only: Literal[True] = True
    fictional_fixtures_only: Literal[True] = True

    @field_validator("authorization_id", "authorized_by")
    @classmethod
    def _clean_auth_fields(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @field_validator("allowed_sources")
    @classmethod
    def _validate_allowed_sources(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(
            sorted({_validate_non_empty_str(s, field_name="allowed_sources") for s in value})
        )
        if not cleaned:
            raise DecisionCardError("allowed_sources must contain at least one source identity")
        return cleaned


class ProspectiveSolverBatchInput(BaseModel):
    """Label-free solver input batch (extra='forbid' keeps scorer expectations separate)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str = Field(min_length=1)
    corpus_version: str = Field(min_length=1)
    evaluator_version: str = Field(min_length=1)
    source_authorization: SourceAuthorization
    freshness_policy: FreshnessPolicy
    observation_cutoff_utc: datetime
    fit_cutoff_utc: datetime | None = None
    cards: tuple[DecisionCard, ...]

    @field_validator("batch_id", "corpus_version", "evaluator_version")
    @classmethod
    def _clean_batch_strings(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def _validate_batch_bindings(self) -> Self:
        fit_cutoff = (
            assert_research_timestamp_allowed(self.fit_cutoff_utc, field_name="fit_cutoff_utc")
            if self.fit_cutoff_utc is not None
            else None
        )
        cutoff = assert_research_timestamp_allowed(
            self.observation_cutoff_utc,
            field_name="observation_cutoff_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        self.freshness_policy.assert_applicable_at(cutoff)
        if not self.cards:
            raise DecisionCardError("ProspectiveSolverBatchInput.cards must be non-empty")

        allowed_sources = set(self.source_authorization.allowed_sources)
        seen_ids: set[str] = set()
        for card in self.cards:
            if card.case_id in seen_ids:
                raise DecisionCardError(f"Duplicate case_id {card.case_id!r} in solver batch")
            seen_ids.add(card.case_id)
            if card.source_identity not in allowed_sources:
                raise BatchBindingMismatchError(
                    f"Card {card.case_id!r} source_identity {card.source_identity!r} is not "
                    f"authorized by {self.source_authorization.authorization_id!r}"
                )
            if card.observation_cutoff_utc != cutoff:
                raise BatchBindingMismatchError(
                    f"Card {card.case_id!r} observation_cutoff_utc "
                    f"({_format_utc_iso(card.observation_cutoff_utc)}) != batch cutoff "
                    f"({_format_utc_iso(cutoff)})"
                )
            if fit_cutoff is not None and card.fit_cutoff_utc != fit_cutoff:
                raise BatchBindingMismatchError(
                    f"Card {card.case_id!r} fit_cutoff_utc mismatches batch fit_cutoff_utc"
                )
            _assert_card_causal_at_time(
                card,
                instant_utc=cutoff,
                instant_name="observation_cutoff_utc",
            )
            evaluate_card_freshness(card, self.freshness_policy)
        object.__setattr__(self, "fit_cutoff_utc", fit_cutoff)
        object.__setattr__(self, "observation_cutoff_utc", cutoff)
        return self


class CaseRequiredSourceTimestamps(BaseModel):
    """Independently bound causal required-source timestamps for one case in a frozen batch."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    oldest_required_source_as_of_utc: datetime
    max_admitted_availability_utc: datetime | None = None

    @field_validator("case_id")
    @classmethod
    def _clean_case_id(cls, value: str) -> str:
        return _validate_non_empty_str(value, field_name="case_id")

    @model_validator(mode="after")
    def _validate_case_timestamps(self) -> Self:
        as_of = assert_research_timestamp_allowed(
            self.oldest_required_source_as_of_utc,
            field_name=(
                f"required_source_timestamps[{self.case_id}].oldest_required_source_as_of_utc"
            ),
        )
        avail = (
            assert_research_timestamp_allowed(
                self.max_admitted_availability_utc,
                field_name=(
                    f"required_source_timestamps[{self.case_id}].max_admitted_availability_utc"
                ),
            )
            if self.max_admitted_availability_utc is not None
            else None
        )
        if avail is not None and avail < as_of:
            raise TimestampOrderingError(
                f"Case {self.case_id!r} max_admitted_availability_utc ({_format_utc_iso(avail)}) "
                f"precedes oldest_required_source_as_of_utc ({_format_utc_iso(as_of)})"
            )
        object.__setattr__(self, "oldest_required_source_as_of_utc", as_of)
        object.__setattr__(self, "max_admitted_availability_utc", avail)
        return self


class FrozenPredictionBatch(BaseModel):
    """Tamper-evident prospective prediction batch frozen before independent scoring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.jev-frozen-prediction-batch.v1"] = (
        "tier0.jev-frozen-prediction-batch.v1"
    )
    batch_id: str
    case_ids: tuple[str, ...]
    corpus_version: str
    evaluator_version: str
    source_authorization: SourceAuthorization
    freshness_mode: FreshnessMode
    freshness_policy: FreshnessPolicy
    freshness_policy_receipt_sha256: str = Field(min_length=64, max_length=64)
    observation_cutoff_utc: datetime
    fit_cutoff_utc: datetime | None = None
    oldest_required_source_as_of_utc: datetime
    max_admitted_availability_utc: datetime | None = None
    required_source_timestamps: tuple[CaseRequiredSourceTimestamps, ...]
    frozen_at_utc: datetime
    tokenizer: TokenizerSpec
    backend: BackendDescriptor
    predictions: tuple[TypedProbabilityResult, ...]
    payload_bytes: bytes
    payload_sha256: str = Field(min_length=64, max_length=64)

    @model_validator(mode="after")
    def _validate_freeze_chronology(self) -> Self:
        fit_cutoff = (
            assert_research_timestamp_allowed(self.fit_cutoff_utc, field_name="fit_cutoff_utc")
            if self.fit_cutoff_utc is not None
            else None
        )
        cutoff = assert_research_timestamp_allowed(
            self.observation_cutoff_utc,
            field_name="observation_cutoff_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        freeze_ts = assert_research_timestamp_allowed(
            self.frozen_at_utc,
            field_name="frozen_at_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        oldest_as_of = assert_research_timestamp_allowed(
            self.oldest_required_source_as_of_utc,
            field_name="oldest_required_source_as_of_utc",
            fit_cutoff_utc=fit_cutoff,
        )
        max_avail = (
            assert_research_timestamp_allowed(
                self.max_admitted_availability_utc,
                field_name="max_admitted_availability_utc",
                fit_cutoff_utc=fit_cutoff,
            )
            if self.max_admitted_availability_utc is not None
            else None
        )
        if oldest_as_of > cutoff:
            raise TimestampOrderingError(
                f"oldest_required_source_as_of_utc ({_format_utc_iso(oldest_as_of)}) exceeds "
                f"observation_cutoff_utc ({_format_utc_iso(cutoff)})"
            )
        if max_avail is not None and max_avail > cutoff:
            raise TimestampOrderingError(
                f"max_admitted_availability_utc ({_format_utc_iso(max_avail)}) exceeds "
                f"observation_cutoff_utc ({_format_utc_iso(cutoff)})"
            )
        if max_avail is not None and freeze_ts < max_avail:
            raise TimestampOrderingError(
                f"frozen_at_utc ({_format_utc_iso(freeze_ts)}) precedes "
                f"max_admitted_availability_utc ({_format_utc_iso(max_avail)})"
            )
        if freeze_ts < cutoff:
            raise TimestampOrderingError(
                f"frozen_at_utc ({_format_utc_iso(freeze_ts)}) precedes "
                f"observation_cutoff_utc ({_format_utc_iso(cutoff)})"
            )
        if self.freshness_mode != self.freshness_policy.mode:
            raise FreshnessPolicyError(
                f"freshness_mode ({self.freshness_mode!r}) does not match "
                f"freshness_policy.mode ({self.freshness_policy.mode!r})"
            )
        expected_receipt = self.freshness_policy.receipt_sha256()
        if self.freshness_policy_receipt_sha256 != expected_receipt:
            raise FreshnessPolicyError(
                f"freshness_policy_receipt_sha256 mismatch: expected {expected_receipt}, "
                f"got {self.freshness_policy_receipt_sha256}"
            )
        self.freshness_policy.assert_applicable_at(cutoff)
        if tuple(entry.case_id for entry in self.required_source_timestamps) != self.case_ids:
            raise FreshnessPolicyError(
                "required_source_timestamps case_ids must match bound batch case_ids in order"
            )
        recomputed_min_as_of: datetime | None = None
        recomputed_max_avail: datetime | None = None
        for entry in self.required_source_timestamps:
            entry_as_of = assert_research_timestamp_allowed(
                entry.oldest_required_source_as_of_utc,
                field_name=(
                    f"required_source_timestamps[{entry.case_id}].oldest_required_source_as_of_utc"
                ),
                fit_cutoff_utc=fit_cutoff,
            )
            entry_avail = (
                assert_research_timestamp_allowed(
                    entry.max_admitted_availability_utc,
                    field_name=(
                        f"required_source_timestamps[{entry.case_id}].max_admitted_availability_utc"
                    ),
                    fit_cutoff_utc=fit_cutoff,
                )
                if entry.max_admitted_availability_utc is not None
                else None
            )
            if entry_as_of > cutoff:
                raise TimestampOrderingError(
                    f"Case {entry.case_id!r} oldest_required_source_as_of_utc "
                    f"({_format_utc_iso(entry_as_of)}) exceeds cutoff ({_format_utc_iso(cutoff)})"
                )
            if entry_avail is not None:
                if entry_avail > cutoff:
                    raise TimestampOrderingError(
                        f"Case {entry.case_id!r} max_admitted_availability_utc "
                        f"({_format_utc_iso(entry_avail)}) exceeds cutoff "
                        f"({_format_utc_iso(cutoff)})"
                    )
                if freeze_ts < entry_avail:
                    raise TimestampOrderingError(
                        f"frozen_at_utc ({_format_utc_iso(freeze_ts)}) precedes case "
                        f"{entry.case_id!r} max_admitted_availability_utc "
                        f"({_format_utc_iso(entry_avail)})"
                    )
                recomputed_max_avail = (
                    entry_avail
                    if recomputed_max_avail is None
                    else max(recomputed_max_avail, entry_avail)
                )
            recomputed_min_as_of = (
                entry_as_of
                if recomputed_min_as_of is None
                else min(recomputed_min_as_of, entry_as_of)
            )
        if recomputed_min_as_of != oldest_as_of:
            raise FreshnessPolicyError(
                "Batch oldest_required_source_as_of_utc does not match per-case "
                "required_source_timestamps"
            )
        if recomputed_max_avail != max_avail:
            raise FreshnessPolicyError(
                "Batch max_admitted_availability_utc does not match per-case "
                "required_source_timestamps"
            )
        if self.freshness_mode == "prospective_fresh":
            assert self.freshness_policy.max_source_age_seconds is not None
            if max_avail is None:
                raise FreshnessPolicyError(
                    "prospective_fresh batch requires non-null max_admitted_availability_utc; "
                    "cannot certify prospective freshness with null admitted availability"
                )
            max_age = timedelta(seconds=self.freshness_policy.max_source_age_seconds)
            if (cutoff - oldest_as_of) > max_age:
                raise FreshnessPolicyError(
                    f"Batch oldest_required_source_as_of_utc ({_format_utc_iso(oldest_as_of)}) "
                    f"exceeds registered max_source_age_seconds="
                    f"{self.freshness_policy.max_source_age_seconds} at cutoff "
                    f"({_format_utc_iso(cutoff)})"
                )
            for entry in self.required_source_timestamps:
                if entry.max_admitted_availability_utc is None:
                    raise FreshnessPolicyError(
                        f"prospective_fresh case {entry.case_id!r} has null "
                        "max_admitted_availability_utc; cannot certify prospective freshness"
                    )
                if (cutoff - entry.oldest_required_source_as_of_utc) > max_age:
                    raise FreshnessPolicyError(
                        f"Case {entry.case_id!r} oldest_required_source_as_of_utc exceeds "
                        f"registered max_source_age_seconds="
                        f"{self.freshness_policy.max_source_age_seconds}"
                    )
        object.__setattr__(self, "fit_cutoff_utc", fit_cutoff)
        object.__setattr__(self, "observation_cutoff_utc", cutoff)
        object.__setattr__(self, "oldest_required_source_as_of_utc", oldest_as_of)
        object.__setattr__(self, "max_admitted_availability_utc", max_avail)
        object.__setattr__(self, "frozen_at_utc", freeze_ts)
        return self

    def verify_integrity(self) -> dict[str, Any]:
        """Verify frozen bytes digest and re-validate every bound model, policy, and prediction."""
        actual_sha256 = hashlib.sha256(self.payload_bytes).hexdigest()
        if actual_sha256 != self.payload_sha256:
            raise FrozenBatchIntegrityError(
                f"Frozen prediction bytes digest mismatch: expected {self.payload_sha256}, "
                f"got {actual_sha256}"
            )
        try:
            decoded = json.loads(self.payload_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FrozenBatchIntegrityError(
                f"Frozen prediction bytes are not valid UTF-8 JSON: {exc}"
            ) from exc
        if not isinstance(decoded, dict):
            raise FrozenBatchIntegrityError("Frozen prediction payload root must be a JSON object")

        if decoded.get("advisory_only") is not True:
            raise AdvisoryBoundaryViolationError("Frozen payload must assert advisory_only=True")

        expected_bindings = {
            "backend": canonicalize_value(self.backend),
            "batch_id": self.batch_id,
            "case_ids": list(self.case_ids),
            "corpus_version": self.corpus_version,
            "evaluator_version": self.evaluator_version,
            "fit_cutoff_utc": (
                _format_utc_iso(self.fit_cutoff_utc) if self.fit_cutoff_utc is not None else None
            ),
            "freshness_mode": self.freshness_mode,
            "freshness_policy": canonicalize_value(self.freshness_policy),
            "freshness_policy_receipt_sha256": self.freshness_policy_receipt_sha256,
            "frozen_at_utc": _format_utc_iso(self.frozen_at_utc),
            "max_admitted_availability_utc": (
                _format_utc_iso(self.max_admitted_availability_utc)
                if self.max_admitted_availability_utc is not None
                else None
            ),
            "observation_cutoff_utc": _format_utc_iso(self.observation_cutoff_utc),
            "oldest_required_source_as_of_utc": _format_utc_iso(
                self.oldest_required_source_as_of_utc
            ),
            "required_source_timestamps": canonicalize_value(list(self.required_source_timestamps)),
            "schema_version": self.schema_version,
            "source_authorization": canonicalize_value(self.source_authorization),
            "tokenizer": canonicalize_value(self.tokenizer),
        }
        for key, expected_val in expected_bindings.items():
            if decoded.get(key) != expected_val:
                raise FrozenBatchIntegrityError(
                    f"Frozen payload field {key!r} drifted from bound metadata"
                )

        try:
            decoded_backend = BackendDescriptor.model_validate(decoded["backend"])
            decoded_tokenizer = TokenizerSpec.model_validate(decoded["tokenizer"])
            decoded_policy = FreshnessPolicy.model_validate(decoded["freshness_policy"])
        except (ValidationError, DecisionCardError) as exc:
            raise FrozenBatchIntegrityError(
                f"Frozen payload metadata failed typed re-validation: {exc}"
            ) from exc

        if decoded_backend != self.backend:
            raise FrozenBatchIntegrityError("Decoded backend descriptor drifted from batch")
        if decoded_tokenizer != self.tokenizer:
            raise FrozenBatchIntegrityError("Decoded tokenizer spec drifted from batch")
        if decoded_policy != self.freshness_policy:
            raise FrozenBatchIntegrityError("Decoded freshness policy drifted from batch")
        if decoded_policy.receipt_sha256() != self.freshness_policy_receipt_sha256:
            raise FreshnessPolicyError("Decoded freshness policy receipt digest mismatch")

        decoded_cutoff = _parse_utc_iso_strict(
            decoded.get("observation_cutoff_utc"), field_name="decoded.observation_cutoff_utc"
        )
        decoded_freeze = _parse_utc_iso_strict(
            decoded.get("frozen_at_utc"), field_name="decoded.frozen_at_utc"
        )
        decoded_oldest_as_of = _parse_utc_iso_strict(
            decoded.get("oldest_required_source_as_of_utc"),
            field_name="decoded.oldest_required_source_as_of_utc",
        )
        decoded_policy.assert_applicable_at(decoded_cutoff)
        if decoded_freeze < decoded_cutoff:
            raise TimestampOrderingError(
                f"Decoded frozen_at_utc ({_format_utc_iso(decoded_freeze)}) precedes "
                f"observation_cutoff_utc ({_format_utc_iso(decoded_cutoff)})"
            )
        if decoded_oldest_as_of > decoded_cutoff:
            raise TimestampOrderingError(
                f"Decoded oldest_required_source_as_of_utc "
                f"({_format_utc_iso(decoded_oldest_as_of)}) exceeds cutoff "
                f"({_format_utc_iso(decoded_cutoff)})"
            )
        if decoded_policy.mode == "prospective_fresh":
            assert decoded_policy.max_source_age_seconds is not None
            max_age = timedelta(seconds=decoded_policy.max_source_age_seconds)
            if (decoded_cutoff - decoded_oldest_as_of) > max_age:
                raise FreshnessPolicyError(
                    "Decoded oldest_required_source_as_of_utc exceeds registered "
                    f"max_source_age_seconds={decoded_policy.max_source_age_seconds}"
                )
        raw_max_avail = decoded.get("max_admitted_availability_utc")
        decoded_max_avail: datetime | None = None
        if raw_max_avail is not None:
            decoded_max_avail = _parse_utc_iso_strict(
                raw_max_avail, field_name="decoded.max_admitted_availability_utc"
            )
            if decoded_max_avail > decoded_cutoff or decoded_freeze < decoded_max_avail:
                raise TimestampOrderingError(
                    "Decoded chronology violated: "
                    f"max_admitted_availability_utc={_format_utc_iso(decoded_max_avail)}, "
                    f"cutoff={_format_utc_iso(decoded_cutoff)}, "
                    f"frozen_at={_format_utc_iso(decoded_freeze)}"
                )
        elif decoded_policy.mode == "prospective_fresh":
            raise FreshnessPolicyError(
                "Decoded prospective_fresh batch has null max_admitted_availability_utc"
            )

        raw_req_ts = decoded.get("required_source_timestamps")
        if not isinstance(raw_req_ts, list) or len(raw_req_ts) != len(self.case_ids):
            raise FrozenBatchIntegrityError(
                "Frozen payload required_source_timestamps missing or count mismatches case_ids"
            )
        decoded_req_ids: list[str] = []
        decoded_min_as_of: datetime | None = None
        decoded_cases_max_avail: datetime | None = None
        for idx, entry_raw in enumerate(raw_req_ts):
            if not isinstance(entry_raw, dict):
                raise FrozenBatchIntegrityError(
                    f"Frozen required_source_timestamps[{idx}] must be an object"
                )
            try:
                validated_ts = CaseRequiredSourceTimestamps.model_validate(entry_raw)
            except (ValidationError, DecisionCardError) as exc:
                raise FrozenBatchIntegrityError(
                    f"Frozen required_source_timestamps[{idx}] failed typed re-validation: {exc}"
                ) from exc
            decoded_req_ids.append(validated_ts.case_id)
            if validated_ts.oldest_required_source_as_of_utc > decoded_cutoff:
                raise TimestampOrderingError(
                    f"Decoded case {validated_ts.case_id!r} oldest_required_source_as_of_utc "
                    "exceeds observation_cutoff_utc"
                )
            decoded_min_as_of = (
                validated_ts.oldest_required_source_as_of_utc
                if decoded_min_as_of is None
                else min(decoded_min_as_of, validated_ts.oldest_required_source_as_of_utc)
            )
            if validated_ts.max_admitted_availability_utc is not None:
                if (
                    validated_ts.max_admitted_availability_utc > decoded_cutoff
                    or decoded_freeze < validated_ts.max_admitted_availability_utc
                ):
                    raise TimestampOrderingError(
                        f"Decoded case {validated_ts.case_id!r} max_admitted_availability_utc "
                        "violates cutoff/freeze chronology"
                    )
                decoded_cases_max_avail = (
                    validated_ts.max_admitted_availability_utc
                    if decoded_cases_max_avail is None
                    else max(decoded_cases_max_avail, validated_ts.max_admitted_availability_utc)
                )
            elif decoded_policy.mode == "prospective_fresh":
                raise FreshnessPolicyError(
                    f"Decoded prospective_fresh case {validated_ts.case_id!r} has null "
                    "max_admitted_availability_utc"
                )
            if decoded_policy.mode == "prospective_fresh":
                assert decoded_policy.max_source_age_seconds is not None
                max_age = timedelta(seconds=decoded_policy.max_source_age_seconds)
                if (decoded_cutoff - validated_ts.oldest_required_source_as_of_utc) > max_age:
                    raise FreshnessPolicyError(
                        f"Decoded case {validated_ts.case_id!r} oldest_required_source_as_of_utc "
                        f"exceeds max_source_age_seconds={decoded_policy.max_source_age_seconds}"
                    )
        if decoded_req_ids != list(self.case_ids):
            raise FrozenBatchIntegrityError(
                "Frozen payload required_source_timestamps case_ids do not match bound case_ids"
            )
        if (
            decoded_min_as_of != decoded_oldest_as_of
            or decoded_cases_max_avail != decoded_max_avail
        ):
            raise FreshnessPolicyError(
                "Decoded batch summary timestamps do not reconcile with per-case "
                "required_source_timestamps"
            )

        raw_preds = decoded.get("predictions")
        if not isinstance(raw_preds, list) or len(raw_preds) != len(self.case_ids):
            raise FrozenBatchIntegrityError(
                "Frozen payload predictions count does not match bound case_ids"
            )
        if len(self.predictions) != len(self.case_ids):
            raise FrozenBatchIntegrityError(
                "Batch predictions tuple count does not match bound case_ids"
            )
        pred_ids = [item.get("case_id") if isinstance(item, dict) else None for item in raw_preds]
        if pred_ids != list(self.case_ids):
            raise FrozenBatchIntegrityError(
                "Frozen payload prediction case_ids do not match bound case_ids order"
            )
        for idx, item in enumerate(raw_preds):
            if not isinstance(item, dict):
                raise FrozenBatchIntegrityError("Frozen prediction entry must be an object")
            advisory_raw = item.get("advisory")
            if not isinstance(advisory_raw, dict):
                raise FrozenBatchIntegrityError("Frozen prediction missing advisory directive")
            if (
                advisory_raw.get("advisory_only") is not True
                or advisory_raw.get("order_eligible") is not False
                or advisory_raw.get("alert_eligible") is not False
                or advisory_raw.get("broker_eligible") is not False
                or advisory_raw.get("live_risk_mutation_allowed") is not False
                or advisory_raw.get("l8_integration_enabled") is not False
            ):
                raise AdvisoryBoundaryViolationError(
                    "Frozen prediction violates advisory-only non-execution boundaries"
                )
            try:
                validated_pred = TypedProbabilityResult.model_validate(item)
            except (ValidationError, DecisionCardError) as exc:
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] failed typed re-validation: {exc}"
                ) from exc
            if validated_pred.backend_role_id != decoded_backend.role_id:
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] backend_role_id mismatches batch backend"
                )
            if validated_pred.hosted_jev_backend != decoded_backend.hosted_jev_backend:
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] hosted_jev_backend mismatches batch backend"
                )
            if validated_pred.requested_model != decoded_backend.requested_model:
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] requested_model mismatches batch backend"
                )
            try:
                _validate_role_appropriate_returned_model(
                    validated_pred.returned_model,
                    role_id=decoded_backend.role_id,
                    provider=decoded_backend.provider,
                )
            except DecisionCardError as exc:
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] returned_model violates backend role binding: {exc}"
                ) from exc
            if validated_pred.tokenizer_id != decoded_tokenizer.identifier:
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] tokenizer_id mismatches batch tokenizer"
                )
            if validated_pred.canonical_json() != self.predictions[idx].canonical_json():
                raise FrozenBatchIntegrityError(
                    f"Frozen prediction[{idx}] drifted from batch.predictions[{idx}]"
                )
        return decoded


def evaluate_decision_card_batch(
    solver_input: ProspectiveSolverBatchInput,
    *,
    backend: OfflineDecisionBackend | None = None,
    frozen_at_utc: datetime | None = None,
) -> FrozenPredictionBatch:
    """Evaluate a label-free solver batch and freeze exact prospective prediction bytes + digest."""
    active_backend: OfflineDecisionBackend = (
        backend if backend is not None else OfflineTypeSafeJevBackend()
    )
    descriptor = getattr(active_backend, "descriptor", None)
    if not isinstance(descriptor, BackendDescriptor):
        raise DecisionCardError(
            f"Backend descriptor must be a BackendDescriptor, got {type(descriptor).__name__}"
        )
    freeze_ts = assert_research_timestamp_allowed(
        frozen_at_utc if frozen_at_utc is not None else solver_input.observation_cutoff_utc,
        field_name="frozen_at_utc",
        fit_cutoff_utc=solver_input.fit_cutoff_utc,
    )
    solver_input.freshness_policy.assert_applicable_at(solver_input.observation_cutoff_utc)

    ordered_cards = tuple(sorted(solver_input.cards, key=lambda c: c.case_id))
    max_admitted_avail: datetime | None = None
    oldest_required_as_of: datetime | None = None
    per_case_timestamps: list[CaseRequiredSourceTimestamps] = []
    for card in ordered_cards:
        eff_avail = _assert_card_causal_at_time(
            card,
            instant_utc=freeze_ts,
            instant_name="frozen_at_utc",
        )
        if eff_avail is not None:
            max_admitted_avail = (
                eff_avail if max_admitted_avail is None else max(max_admitted_avail, eff_avail)
            )
        card_oldest_as_of = evaluate_card_freshness(card, solver_input.freshness_policy)
        oldest_required_as_of = (
            card_oldest_as_of
            if oldest_required_as_of is None
            else min(oldest_required_as_of, card_oldest_as_of)
        )
        per_case_timestamps.append(
            CaseRequiredSourceTimestamps(
                case_id=card.case_id,
                oldest_required_source_as_of_utc=card_oldest_as_of,
                max_admitted_availability_utc=eff_avail,
            )
        )
    assert oldest_required_as_of is not None
    required_source_timestamps = tuple(per_case_timestamps)
    if freeze_ts < solver_input.observation_cutoff_utc:
        raise TimestampOrderingError(
            f"frozen_at_utc ({_format_utc_iso(freeze_ts)}) precedes batch "
            f"observation_cutoff_utc ({_format_utc_iso(solver_input.observation_cutoff_utc)})"
        )
    predictions = tuple(
        evaluate_decision_card(
            card,
            backend=active_backend,
            evaluation_time_utc=freeze_ts,
            freshness_policy=solver_input.freshness_policy,
        )
        for card in ordered_cards
    )
    case_ids = tuple(card.case_id for card in ordered_cards)
    tokenizer_spec = get_pinned_tokenizer_spec()
    freshness_receipt = solver_input.freshness_policy.receipt_sha256()

    frozen_manifest: dict[str, Any] = {
        "advisory_only": True,
        "backend": canonicalize_value(descriptor),
        "batch_id": solver_input.batch_id,
        "case_ids": list(case_ids),
        "corpus_version": solver_input.corpus_version,
        "evaluator_version": solver_input.evaluator_version,
        "fit_cutoff_utc": (
            _format_utc_iso(solver_input.fit_cutoff_utc)
            if solver_input.fit_cutoff_utc is not None
            else None
        ),
        "freshness_mode": solver_input.freshness_policy.mode,
        "freshness_policy": canonicalize_value(solver_input.freshness_policy),
        "freshness_policy_receipt_sha256": freshness_receipt,
        "frozen_at_utc": _format_utc_iso(freeze_ts),
        "max_admitted_availability_utc": (
            _format_utc_iso(max_admitted_avail) if max_admitted_avail is not None else None
        ),
        "observation_cutoff_utc": _format_utc_iso(solver_input.observation_cutoff_utc),
        "oldest_required_source_as_of_utc": _format_utc_iso(oldest_required_as_of),
        "predictions": [canonicalize_value(pred) for pred in predictions],
        "required_source_timestamps": canonicalize_value(list(required_source_timestamps)),
        "schema_version": "tier0.jev-frozen-prediction-batch.v1",
        "source_authorization": canonicalize_value(solver_input.source_authorization),
        "tokenizer": canonicalize_value(tokenizer_spec),
    }
    payload_bytes = canonical_serialize(frozen_manifest).encode("utf-8")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    batch = FrozenPredictionBatch(
        batch_id=solver_input.batch_id,
        case_ids=case_ids,
        corpus_version=solver_input.corpus_version,
        evaluator_version=solver_input.evaluator_version,
        source_authorization=solver_input.source_authorization,
        freshness_mode=solver_input.freshness_policy.mode,
        freshness_policy=solver_input.freshness_policy,
        freshness_policy_receipt_sha256=freshness_receipt,
        observation_cutoff_utc=solver_input.observation_cutoff_utc,
        fit_cutoff_utc=solver_input.fit_cutoff_utc,
        oldest_required_source_as_of_utc=oldest_required_as_of,
        max_admitted_availability_utc=max_admitted_avail,
        required_source_timestamps=required_source_timestamps,
        frozen_at_utc=freeze_ts,
        tokenizer=tokenizer_spec,
        backend=descriptor,
        predictions=predictions,
        payload_bytes=payload_bytes,
        payload_sha256=payload_sha256,
    )
    batch.verify_integrity()
    return batch


# ---------------------------------------------------------------------------
# Independent Synthetic Scorer (Strictly Separate from Solver Inputs)
# ---------------------------------------------------------------------------


class SyntheticScorerExpectation(BaseModel):
    """Single fictional test label kept strictly separate from solver inputs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    expected_choice: str = Field(min_length=1)
    expected_advisory_action: AdvisoryAction
    expected_required_source_as_of_utc: datetime | None = None
    expected_max_admitted_availability_utc: datetime | None = None
    is_fictional_label: Literal[True] = True

    @field_validator("case_id", "expected_choice")
    @classmethod
    def _clean_fields(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def _normalize_optional_timestamps(self) -> Self:
        as_of = (
            assert_research_timestamp_allowed(
                self.expected_required_source_as_of_utc,
                field_name=f"expectations[{self.case_id}].expected_required_source_as_of_utc",
            )
            if self.expected_required_source_as_of_utc is not None
            else None
        )
        avail = (
            assert_research_timestamp_allowed(
                self.expected_max_admitted_availability_utc,
                field_name=f"expectations[{self.case_id}].expected_max_admitted_availability_utc",
            )
            if self.expected_max_admitted_availability_utc is not None
            else None
        )
        if as_of is not None and avail is not None and avail < as_of:
            raise TimestampOrderingError(
                f"Expectation for {self.case_id!r} expected_max_admitted_availability_utc "
                "precedes expected_required_source_as_of_utc"
            )
        object.__setattr__(self, "expected_required_source_as_of_utc", as_of)
        object.__setattr__(self, "expected_max_admitted_availability_utc", avail)
        return self


class SyntheticScorerExpectationSet(BaseModel):
    """Separate synthetic scorer expectations bound to an independently recorded freeze receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    batch_id: str = Field(min_length=1)
    corpus_version: str = Field(min_length=1)
    evaluator_version: str = Field(min_length=1)
    source_authorization_id: str = Field(min_length=1)
    observation_cutoff_utc: datetime
    expected_freshness_mode: FreshnessMode
    expected_freshness_policy_receipt_sha256: str = Field(min_length=64, max_length=64)
    expected_payload_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    expected_oldest_required_source_as_of_utc: datetime | None = None
    expected_max_admitted_availability_utc: datetime | None = None
    fictional_labels_only: Literal[True] = True
    expectations: tuple[SyntheticScorerExpectation, ...]

    @field_validator(
        "batch_id",
        "corpus_version",
        "evaluator_version",
        "source_authorization_id",
        "expected_freshness_policy_receipt_sha256",
    )
    @classmethod
    def _clean_strings(cls, value: str, info: Any) -> str:
        return _validate_non_empty_str(value, field_name=str(info.field_name))

    @model_validator(mode="after")
    def _validate_expectations(self) -> Self:
        cutoff = assert_research_timestamp_allowed(
            self.observation_cutoff_utc, field_name="observation_cutoff_utc"
        )
        oldest_as_of = (
            assert_research_timestamp_allowed(
                self.expected_oldest_required_source_as_of_utc,
                field_name="expected_oldest_required_source_as_of_utc",
            )
            if self.expected_oldest_required_source_as_of_utc is not None
            else None
        )
        max_avail = (
            assert_research_timestamp_allowed(
                self.expected_max_admitted_availability_utc,
                field_name="expected_max_admitted_availability_utc",
            )
            if self.expected_max_admitted_availability_utc is not None
            else None
        )
        if not self.expectations:
            raise DecisionCardError("SyntheticScorerExpectationSet.expectations must be non-empty")
        seen: set[str] = set()
        for exp in self.expectations:
            if exp.case_id in seen:
                raise DecisionCardError(f"Duplicate expectation case_id {exp.case_id!r}")
            seen.add(exp.case_id)
        object.__setattr__(self, "observation_cutoff_utc", cutoff)
        object.__setattr__(self, "expected_oldest_required_source_as_of_utc", oldest_as_of)
        object.__setattr__(self, "expected_max_admitted_availability_utc", max_avail)
        return self


class PerCaseScoreRecord(BaseModel):
    """Independent per-case synthetic score computed strictly from frozen prediction bytes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    selected_choice: str
    expected_choice: str
    choice_matched: bool
    advisory_action: AdvisoryAction
    expected_advisory_action: AdvisoryAction
    advisory_matched: bool
    abstained: bool
    brier_score: Decimal


class FrozenBatchScoreReport(BaseModel):
    """Independent synthetic scoring report tied cryptographically to frozen prediction bytes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.jev-frozen-score-report.v1"] = "tier0.jev-frozen-score-report.v1"
    batch_id: str
    frozen_payload_sha256: str = Field(min_length=64, max_length=64)
    corpus_version: str
    evaluator_version: str
    source_authorization_id: str
    observation_cutoff_utc: datetime
    freshness_mode: FreshnessMode
    freshness_policy_receipt_sha256: str = Field(min_length=64, max_length=64)
    prospective_freshness_verified: bool
    total_cases: int = Field(ge=1)
    exact_choice_matches: int = Field(ge=0)
    advisory_action_matches: int = Field(ge=0)
    abstention_count: int = Field(ge=0)
    accuracy: Decimal
    mean_brier_score: Decimal
    case_scores: tuple[PerCaseScoreRecord, ...]
    fictional_labels_only: Literal[True] = True
    advisory_only: Literal[True] = True


def score_frozen_prediction_batch(
    frozen_batch: FrozenPredictionBatch,
    expectations: SyntheticScorerExpectationSet,
    *,
    expected_payload_sha256: str | None = None,
) -> FrozenBatchScoreReport:
    """Independently score a frozen prediction batch against externally anchored digests."""
    resolved_expected_sha: str | None = expected_payload_sha256
    if expectations.expected_payload_sha256 is not None:
        if (
            resolved_expected_sha is not None
            and resolved_expected_sha != expectations.expected_payload_sha256
        ):
            raise FrozenBatchIntegrityError(
                "Conflicting expected_payload_sha256 between argument and expectations"
            )
        resolved_expected_sha = expectations.expected_payload_sha256
    if not resolved_expected_sha or len(resolved_expected_sha) != 64:
        raise FrozenBatchIntegrityError(
            "Independent scoring requires an externally recorded expected_payload_sha256"
        )

    actual_bytes_sha = hashlib.sha256(frozen_batch.payload_bytes).hexdigest()
    if actual_bytes_sha != resolved_expected_sha:
        raise FrozenBatchIntegrityError(
            f"Frozen payload bytes digest ({actual_bytes_sha}) mismatches independently "
            f"expected_payload_sha256 ({resolved_expected_sha})"
        )

    decoded = frozen_batch.verify_integrity()

    if decoded["batch_id"] != expectations.batch_id:
        raise BatchBindingMismatchError(
            f"batch_id mismatch: frozen={decoded['batch_id']!r}, "
            f"expectations={expectations.batch_id!r}"
        )
    if decoded["corpus_version"] != expectations.corpus_version:
        raise BatchBindingMismatchError(
            f"corpus_version mismatch: frozen={decoded['corpus_version']!r}, "
            f"expectations={expectations.corpus_version!r}"
        )
    if decoded["evaluator_version"] != expectations.evaluator_version:
        raise BatchBindingMismatchError(
            f"evaluator_version mismatch: frozen={decoded['evaluator_version']!r}, "
            f"expectations={expectations.evaluator_version!r}"
        )
    frozen_auth_id = decoded["source_authorization"]["authorization_id"]
    if frozen_auth_id != expectations.source_authorization_id:
        raise BatchBindingMismatchError(
            f"source_authorization_id mismatch: frozen={frozen_auth_id!r}, "
            f"expectations={expectations.source_authorization_id!r}"
        )
    expected_cutoff_iso = _format_utc_iso(expectations.observation_cutoff_utc)
    if decoded["observation_cutoff_utc"] != expected_cutoff_iso:
        raise BatchBindingMismatchError(
            f"observation_cutoff_utc mismatch: frozen={decoded['observation_cutoff_utc']!r}, "
            f"expectations={expected_cutoff_iso!r}"
        )
    if decoded["freshness_mode"] != expectations.expected_freshness_mode:
        raise FreshnessPolicyError(
            f"freshness_mode mismatch: frozen={decoded['freshness_mode']!r}, "
            f"expectations={expectations.expected_freshness_mode!r}"
        )
    if (
        decoded["freshness_policy_receipt_sha256"]
        != expectations.expected_freshness_policy_receipt_sha256
    ):
        raise FreshnessPolicyError(
            f"freshness_policy_receipt_sha256 mismatch: "
            f"frozen={decoded['freshness_policy_receipt_sha256']!r}, "
            f"expectations={expectations.expected_freshness_policy_receipt_sha256!r}"
        )

    exp_by_case = {exp.case_id: exp for exp in expectations.expectations}
    frozen_case_ids = list(decoded["case_ids"])
    if sorted(exp_by_case.keys()) != sorted(frozen_case_ids):
        raise BatchBindingMismatchError(
            f"case_ids mismatch: frozen={sorted(frozen_case_ids)!r}, "
            f"expectations={sorted(exp_by_case.keys())!r}"
        )

    ts_by_case = {entry["case_id"]: entry for entry in decoded["required_source_timestamps"]}
    if decoded["freshness_mode"] == "prospective_fresh":
        if decoded.get("max_admitted_availability_utc") is None:
            raise FreshnessPolicyError(
                "Prospective scorer cannot certify freshness when batch "
                "max_admitted_availability_utc is null"
            )
        for cid in frozen_case_ids:
            entry = ts_by_case.get(cid)
            if not isinstance(entry, dict) or entry.get("max_admitted_availability_utc") is None:
                raise FreshnessPolicyError(
                    f"Prospective scorer cannot certify freshness for case {cid!r} with "
                    "missing or null max_admitted_availability_utc"
                )
    if expectations.expected_oldest_required_source_as_of_utc is not None:
        exp_oldest_iso = _format_utc_iso(expectations.expected_oldest_required_source_as_of_utc)
        if decoded["oldest_required_source_as_of_utc"] != exp_oldest_iso:
            raise FreshnessPolicyError(
                "oldest_required_source_as_of_utc mismatch: "
                f"frozen={decoded['oldest_required_source_as_of_utc']!r}, "
                f"expectations={exp_oldest_iso!r}"
            )
    if expectations.expected_max_admitted_availability_utc is not None:
        exp_max_avail_iso = _format_utc_iso(expectations.expected_max_admitted_availability_utc)
        if decoded.get("max_admitted_availability_utc") != exp_max_avail_iso:
            raise FreshnessPolicyError(
                "max_admitted_availability_utc mismatch: "
                f"frozen={decoded.get('max_admitted_availability_utc')!r}, "
                f"expectations={exp_max_avail_iso!r}"
            )
    for cid, exp in exp_by_case.items():
        entry = ts_by_case[cid]
        if exp.expected_required_source_as_of_utc is not None:
            exp_case_as_of = _format_utc_iso(exp.expected_required_source_as_of_utc)
            if entry.get("oldest_required_source_as_of_utc") != exp_case_as_of:
                raise FreshnessPolicyError(
                    f"Case {cid!r} oldest_required_source_as_of_utc mismatch: "
                    f"frozen={entry.get('oldest_required_source_as_of_utc')!r}, "
                    f"expectations={exp_case_as_of!r}"
                )
        if exp.expected_max_admitted_availability_utc is not None:
            exp_case_avail = _format_utc_iso(exp.expected_max_admitted_availability_utc)
            if entry.get("max_admitted_availability_utc") != exp_case_avail:
                raise FreshnessPolicyError(
                    f"Case {cid!r} max_admitted_availability_utc mismatch: "
                    f"frozen={entry.get('max_admitted_availability_utc')!r}, "
                    f"expectations={exp_case_avail!r}"
                )

    case_scores: list[PerCaseScoreRecord] = []
    exact_matches = 0
    advisory_matches = 0
    abstention_count = 0
    total_brier = _ZERO

    for pred in decoded["predictions"]:
        cid = str(pred["case_id"])
        exp = exp_by_case[cid]
        probs: dict[str, Decimal] = {
            str(choice): Decimal(str(prob)) for choice, prob in pred["probabilities"].items()
        }
        if exp.expected_choice not in probs:
            raise ChoiceContractError(
                f"Expected choice {exp.expected_choice!r} for case {cid!r} is not in "
                f"frozen probability choices {sorted(probs)!r}"
            )
        brier: Decimal = sum(
            (
                ((prob - (_ONE if choice == exp.expected_choice else _ZERO)) ** 2)
                for choice, prob in probs.items()
            ),
            _ZERO,
        )
        brier_q = brier.quantize(_QUANT_PROB)
        selected_choice = str(pred["selected_choice"])
        advisory_action: AdvisoryAction = pred["advisory"]["action"]
        abstained = bool(pred["abstained"])
        choice_matched = selected_choice == exp.expected_choice
        advisory_matched = advisory_action == exp.expected_advisory_action
        if choice_matched:
            exact_matches += 1
        if advisory_matched:
            advisory_matches += 1
        if abstained:
            abstention_count += 1
        total_brier += brier_q
        case_scores.append(
            PerCaseScoreRecord(
                case_id=cid,
                selected_choice=selected_choice,
                expected_choice=exp.expected_choice,
                choice_matched=choice_matched,
                advisory_action=advisory_action,
                expected_advisory_action=exp.expected_advisory_action,
                advisory_matched=advisory_matched,
                abstained=abstained,
                brier_score=brier_q,
            )
        )

    total_cases = len(case_scores)
    accuracy = (Decimal(exact_matches) / Decimal(total_cases)).quantize(_QUANT_PROB)
    mean_brier = (total_brier / Decimal(total_cases)).quantize(_QUANT_PROB)
    freshness_mode: FreshnessMode = decoded["freshness_mode"]

    return FrozenBatchScoreReport(
        batch_id=expectations.batch_id,
        frozen_payload_sha256=resolved_expected_sha,
        corpus_version=expectations.corpus_version,
        evaluator_version=expectations.evaluator_version,
        source_authorization_id=expectations.source_authorization_id,
        observation_cutoff_utc=expectations.observation_cutoff_utc,
        freshness_mode=freshness_mode,
        freshness_policy_receipt_sha256=expectations.expected_freshness_policy_receipt_sha256,
        prospective_freshness_verified=freshness_mode == "prospective_fresh",
        total_cases=total_cases,
        exact_choice_matches=exact_matches,
        advisory_action_matches=advisory_matches,
        abstention_count=abstention_count,
        accuracy=accuracy,
        mean_brier_score=mean_brier,
        case_scores=tuple(case_scores),
    )


__all__ = [
    "ABSTAIN_CHOICE",
    "AbstentionReason",
    "AdvisoryAction",
    "AdvisoryBoundaryViolationError",
    "AdvisoryDirective",
    "AuditEvidenceRegime",
    "BackendDescriptor",
    "BackendRoleId",
    "BatchBindingMismatchError",
    "CaseRequiredSourceTimestamps",
    "ChoiceContractError",
    "DEFAULT_SYSTEM_ONE_ENTRY_METHOD",
    "DEFAULT_SYSTEM_ONE_EXTRA",
    "DEFAULT_SYSTEM_ONE_PROVIDER",
    "DEFAULT_SYSTEM_ONE_PROVIDER_MODEL",
    "DecisionCard",
    "DecisionCardError",
    "DocjevSegment",
    "EvidenceRegime",
    "FICTIONAL_RETURNED_MODEL_PREFIX",
    "FIT_END_DATE",
    "FeatureStateTokenLimitError",
    "FictionalSourceRecord",
    "FreshnessMode",
    "FreshnessPolicy",
    "FreshnessPolicyError",
    "FrozenBatchIntegrityError",
    "FrozenBatchScoreReport",
    "FrozenPredictionBatch",
    "MAX_FEATURE_STATE_TOKENS",
    "OPENAI_DECISIONS_ENDPOINT_PATH",
    "OPENAI_DECISIONS_HTTP_METHOD",
    "OfflineDecisionBackend",
    "OfflineOpenAIDecisionsBackend",
    "OfflineSystemOneAdapterBackend",
    "OfflineTypeSafeJevBackend",
    "PINNED_TOKENIZER_ENCODING",
    "PINNED_TOKENIZER_LIBRARY",
    "PINNED_TOKENIZER_VERSION",
    "PINNED_TOKENIZER_VOCAB_SHA256",
    "PerCaseScoreRecord",
    "ProspectiveSolverBatchInput",
    "SEALED_HOLDOUT_END_DATE",
    "SEALED_HOLDOUT_START_DATE",
    "SYSTEM_ONE_ALLOWED_ENTRY_METHODS",
    "SYSTEM_ONE_ALLOWED_EXTRAS",
    "SealedHoldoutViolationError",
    "SolverDecisionCardView",
    "SourceAuthorization",
    "SyntheticScorerExpectation",
    "SyntheticScorerExpectationSet",
    "SystemOneEntryMethod",
    "SystemOneExtra",
    "TYPESAFE_HOSTED_MODEL_ID",
    "TimestampOrderingError",
    "TokenMeasurement",
    "TokenizerPinError",
    "TokenizerSpec",
    "TypedProbabilityResult",
    "UPSTREAM_ROLE_REGISTRY",
    "UpstreamDependencyRole",
    "UpstreamRoleId",
    "WithheldFutureReason",
    "apply_conditional_docjev_split_classify",
    "assert_research_timestamp_allowed",
    "build_decision_card",
    "canonical_serialize",
    "canonical_sha256",
    "canonicalize_value",
    "compute_question_fingerprint",
    "evaluate_card_freshness",
    "evaluate_decision_card",
    "evaluate_decision_card_batch",
    "get_pinned_tokenizer_spec",
    "measure_feature_state_tokens",
    "normalize_aware_utc",
    "score_frozen_prediction_batch",
    "validate_choices_with_abstain",
]
