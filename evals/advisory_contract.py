"""Thin Pydantic v2 Advisory-Only Contract, DecisionCard, Salted Commitment & Catalyst Brief.

Replaces the retired 3,405-LOC `evals/jev_decision_cards.py` offline fixture stack under
Wave 13 Delete-to-Add (MASTER Item 712):
- Strictly advisory-only (`advisory_only=True`, `order_eligible=False`, `broker_eligible=False`,
  `live_risk_mutation_allowed=False`, `l8_integration_enabled=False`).
- Exact Decimal `size_multiplier` in `[0, 1]` (`veto == 0`, `downsize in (0, 1)`, `none == 1`).
- Enforces Item #111 PIT/holdout seal (`FIT <= 2026-10-01`, Oct 2-15 sealed)
  via `evals/pit_seal.py`.
- Zero broker, engine, or live risk imports.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Final, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from evals.pit_seal import assert_no_sealed_holdout_evidence, assert_pit_holdout_seal

ABSTAIN_CHOICE: Final[Literal["cannot_tell"]] = "cannot_tell"
AdvisoryAction = Literal["none", "downsize", "veto"]
TriageVerdict = Literal["CLEAR_PASS", "DOWNSIZE_RISK", "DILUTION_VETO", "CANNOT_TELL"]

_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")


class DecisionCardError(ValueError):
    """Fail-closed error for advisory decision-card contracts."""


class ChoiceContractError(DecisionCardError):
    """Raised when decision choices omit `cannot_tell` or contain duplicates."""


class AdvisoryBoundaryViolationError(DecisionCardError):
    """Raised when an advisory directive violates veto/downsize [0, 1] bounds."""


def canonical_serialize(obj: Any) -> str:
    """Serialize any JSON/Pydantic/Decimal/datetime structure deterministically."""

    def _default(value: Any) -> Any:
        if isinstance(value, BaseModel):
            return value.model_dump(mode="json")
        if isinstance(value, Decimal):
            return format(value.normalize(), "f") if value != 0 else "0"
        if isinstance(value, datetime):
            if value.tzinfo is None or value.utcoffset() is None:
                raise DecisionCardError("Naive datetime prohibited in canonical serialization")
            return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
        raise TypeError(f"Unsupported type for canonical_serialize: {type(value).__name__}")

    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_default
    )


def canonical_sha256(obj: Any) -> str:
    """Return hex SHA-256 over deterministic canonical JSON serialization."""
    return hashlib.sha256(canonical_serialize(obj).encode("utf-8")).hexdigest()


def _validate_finite_decimal(value: Decimal, *, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal) or not value.is_finite():
        raise AdvisoryBoundaryViolationError(
            f"{field_name} must be a finite Decimal, got {value!r}"
        )
    return value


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


class DecisionCard(BaseModel):
    """Thin PIT-sealed frozen decision card bound to an advisory-only directive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.advisory-decision-card.v2"] = "tier0.advisory-decision-card.v2"
    case_id: str = Field(min_length=1)
    source_identity: str = Field(min_length=1)
    source_version: str = Field(min_length=1)
    observation_cutoff_utc: datetime
    question: str = Field(min_length=1)
    choices: tuple[str, ...]
    feature_state: dict[str, Any]
    feature_state_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    advisory: AdvisoryDirective
    allow_postwall_live: bool = False

    @field_validator("choices")
    @classmethod
    def _validate_choices(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(c.strip() for c in value if isinstance(c, str) and c.strip())
        if len(cleaned) != len(value) or len(set(cleaned)) != len(cleaned) or len(cleaned) < 2:
            raise ChoiceContractError("choices must contain >= 2 unique non-empty strings")
        if ABSTAIN_CHOICE not in cleaned:
            raise ChoiceContractError(f"choices must include {ABSTAIN_CHOICE!r}")
        return cleaned

    @model_validator(mode="after")
    def _verify_invariants(self) -> Self:
        assert_pit_holdout_seal(
            self.observation_cutoff_utc, allow_postwall_live=self.allow_postwall_live
        )
        assert_no_sealed_holdout_evidence(
            {
                "case_id": self.case_id,
                "source_identity": self.source_identity,
                "question": self.question,
                "feature_state": self.feature_state,
            },
            allow_postwall_live=self.allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"DecisionCard[{self.case_id}]",
        )
        expected_hash = canonical_sha256(self.feature_state)
        if self.feature_state_hash != expected_hash:
            raise DecisionCardError(
                f"feature_state_hash mismatch: expected {expected_hash}, "
                f"got {self.feature_state_hash}"
            )
        return self


class SaltedCommitment(BaseModel):
    """Tamper-evident SHA-256 salted commitment over canonical prospective payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["tier0.salted-commitment.v1"] = "tier0.salted-commitment.v1"
    salt_id: str = Field(min_length=1)
    payload_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    commitment_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


def compute_salted_commitment(
    payload: Any,
    *,
    salt: str,
    salt_id: str = "default",
) -> SaltedCommitment:
    """Compute a deterministic salted SHA-256 commitment over a canonicalized payload."""
    if not isinstance(salt, str) or len(salt.strip()) < 8:
        raise DecisionCardError("salt must be a non-empty string of at least 8 characters")
    if not isinstance(salt_id, str) or not salt_id.strip():
        raise DecisionCardError("salt_id must be a non-empty string")
    payload_bytes = canonical_serialize(payload).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    commit_sha = hashlib.sha256(f"{salt}:{payload_sha}".encode()).hexdigest()
    return SaltedCommitment(
        salt_id=salt_id.strip(),
        payload_sha256=payload_sha,
        commitment_sha256=commit_sha,
    )


def verify_salted_commitment(
    payload: Any,
    commitment: SaltedCommitment,
    *,
    salt: str,
) -> bool:
    """Verify a salted commitment in constant time; returns True iff payload & salt match."""
    recomputed = compute_salted_commitment(payload, salt=salt, salt_id=commitment.salt_id)
    return hmac.compare_digest(
        recomputed.payload_sha256, commitment.payload_sha256
    ) and hmac.compare_digest(recomputed.commitment_sha256, commitment.commitment_sha256)


class CatalystTriageBrief(BaseModel):
    """Typed off-hot-path SEC catalyst & dilution triage output (advisory-only)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    cik: str = Field(min_length=1)
    accession: str = Field(min_length=1)
    filed_at_utc: datetime
    dilution_risk_pct: Decimal = Field(ge=_ZERO, le=_HUNDRED)
    going_concern: bool
    triage_verdict: TriageVerdict
    advisory: AdvisoryDirective
    rationale: str = Field(min_length=1)
    allow_postwall_live: bool = False

    @model_validator(mode="after")
    def _verify_pit_and_consistency(self) -> Self:
        assert_pit_holdout_seal(self.filed_at_utc, allow_postwall_live=self.allow_postwall_live)
        assert_no_sealed_holdout_evidence(
            {"accession": self.accession, "rationale": self.rationale},
            allow_postwall_live=self.allow_postwall_live,
            allow_policy_cutoff_mentions=False,
            context=f"CatalystTriageBrief[{self.accession}]",
        )
        if self.triage_verdict == "DILUTION_VETO" and self.advisory.action != "veto":
            raise AdvisoryBoundaryViolationError(
                "triage_verdict='DILUTION_VETO' requires advisory.action='veto'"
            )
        return self


__all__ = [
    "ABSTAIN_CHOICE",
    "AdvisoryAction",
    "AdvisoryBoundaryViolationError",
    "AdvisoryDirective",
    "CatalystTriageBrief",
    "ChoiceContractError",
    "DecisionCard",
    "DecisionCardError",
    "SaltedCommitment",
    "TriageVerdict",
    "canonical_serialize",
    "canonical_sha256",
    "compute_salted_commitment",
    "verify_salted_commitment",
]
