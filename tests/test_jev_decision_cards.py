"""Paired offline fictional tests for Item 567 synthetic decision-card interface.

All records, issuer aliases, case IDs, timestamps, and scorer expectations in this suite are
100% original fictional fixtures with timestamps strictly outside the October 2-15 research seal
and within the pre-wall FIT window (<= 2026-10-01).
"""

from __future__ import annotations

import ast
import hashlib
import json
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
import tiktoken
from evals.jev_decision_cards import (
    ABSTAIN_CHOICE,
    DEFAULT_SYSTEM_ONE_ENTRY_METHOD,
    DEFAULT_SYSTEM_ONE_EXTRA,
    DEFAULT_SYSTEM_ONE_PROVIDER,
    DEFAULT_SYSTEM_ONE_PROVIDER_MODEL,
    FICTIONAL_RETURNED_MODEL_PREFIX,
    MAX_FEATURE_STATE_TOKENS,
    OPENAI_DECISIONS_ENDPOINT_PATH,
    OPENAI_DECISIONS_HTTP_METHOD,
    PINNED_TOKENIZER_ENCODING,
    PINNED_TOKENIZER_LIBRARY,
    PINNED_TOKENIZER_VERSION,
    PINNED_TOKENIZER_VOCAB_SHA256,
    SYSTEM_ONE_ALLOWED_ENTRY_METHODS,
    SYSTEM_ONE_ALLOWED_EXTRAS,
    TYPESAFE_HOSTED_MODEL_ID,
    UPSTREAM_ROLE_REGISTRY,
    AdvisoryBoundaryViolationError,
    AdvisoryDirective,
    BatchBindingMismatchError,
    CaseRequiredSourceTimestamps,
    ChoiceContractError,
    DecisionCard,
    DecisionCardError,
    FeatureStateTokenLimitError,
    FictionalSourceRecord,
    FreshnessPolicy,
    FreshnessPolicyError,
    FrozenBatchIntegrityError,
    FrozenPredictionBatch,
    OfflineOpenAIDecisionsBackend,
    OfflineSystemOneAdapterBackend,
    OfflineTypeSafeJevBackend,
    ProspectiveSolverBatchInput,
    SealedHoldoutViolationError,
    SolverDecisionCardView,
    SourceAuthorization,
    SyntheticScorerExpectation,
    SyntheticScorerExpectationSet,
    TimestampOrderingError,
    TokenizerPinError,
    TypedProbabilityResult,
    apply_conditional_docjev_split_classify,
    build_decision_card,
    canonical_serialize,
    compute_question_fingerprint,
    evaluate_card_freshness,
    evaluate_decision_card,
    evaluate_decision_card_batch,
    get_pinned_tokenizer_spec,
    measure_feature_state_tokens,
    score_frozen_prediction_batch,
)
from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

_BASE_CHOICES: tuple[str, ...] = ("veto", "downsize", "no_veto", "cannot_tell")
_ET_SUMMER = timezone(timedelta(hours=-4))


def _prospective_fresh_policy(
    *,
    max_source_age_seconds: int = 86_400,
    policy_id: str = "POL-SYNTH-FRESH-567",
    policy_version: str = "1.0.0",
    effective_from_utc: datetime = datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
    effective_until_utc: datetime | None = datetime(2026, 10, 1, 20, 0, tzinfo=UTC),
) -> FreshnessPolicy:
    return FreshnessPolicy(
        policy_id=policy_id,
        policy_version=policy_version,
        effective_from_utc=effective_from_utc,
        effective_until_utc=effective_until_utc,
        mode="prospective_fresh",
        max_source_age_seconds=max_source_age_seconds,
    )


def _historical_replay_policy(
    *,
    policy_id: str = "POL-SYNTH-HIST-567",
    policy_version: str = "1.0.0",
    effective_from_utc: datetime = datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
) -> FreshnessPolicy:
    return FreshnessPolicy(
        policy_id=policy_id,
        policy_version=policy_version,
        effective_from_utc=effective_from_utc,
        mode="historical_offline_replay",
        max_source_age_seconds=None,
    )


def _fictional_record(
    *,
    record_id: str = "FICT-REC-001",
    source_identity: str = "fictional-atelier-filings",
    source_version: str = "2026.08-synth-v1",
    source_as_of_utc: datetime = datetime(2026, 8, 12, 13, 0, tzinfo=UTC),
    actual_availability_utc: datetime = datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
    issuer_alias: str = "FICTIONAL_HELIOS_FOUNDRY",
    document_kind: Any = "synthetic_filing_note",
    signal_stance: Any = "veto_risk",
    confidence_weight: Decimal = Decimal("0.85"),
    summary_facts: dict[str, str | int | bool] | None = None,
) -> FictionalSourceRecord:
    return FictionalSourceRecord(
        record_id=record_id,
        source_identity=source_identity,
        source_version=source_version,
        source_as_of_utc=source_as_of_utc,
        actual_availability_utc=actual_availability_utc,
        issuer_alias=issuer_alias,
        document_kind=document_kind,
        signal_stance=signal_stance,
        confidence_weight=confidence_weight,
        summary_facts=summary_facts
        if summary_facts is not None
        else {"covenant_breach_flag": True, "shelf_overhang_bps": 420},
    )


def _build_exact_token_card(target_tokens: int) -> DecisionCard:
    """Deterministically construct a fictional DecisionCard hitting `target_tokens` exactly."""
    enc = tiktoken.get_encoding(PINNED_TOKENIZER_ENCODING)
    as_of = datetime(2026, 8, 18, 14, 0, tzinfo=UTC)
    avail = datetime(2026, 8, 18, 14, 5, tzinfo=UTC)
    cutoff = datetime(2026, 8, 18, 14, 30, tzinfo=UTC)
    rec = _fictional_record(
        record_id="FICT-BOUNDARY-01",
        source_as_of_utc=as_of,
        actual_availability_utc=avail,
        signal_stance="downsize_risk",
        summary_facts={"liquidity_tier": "tight"},
    )
    base_card = build_decision_card(
        case_id=f"FICT-CASE-TOK-{target_tokens}",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=as_of,
        actual_availability_utc=avail,
        observation_cutoff_utc=cutoff,
        question="Should research advisory downsize fictional exposure?",
        choices=_BASE_CHOICES,
        records=(rec,),
        extra_feature_fields={"pad": ""},
    )
    base_count = len(enc.encode(base_card.feature_state_canonical_json, disallowed_special=()))
    needed = target_tokens - base_count
    assert needed > 0

    # Each " alpha" adds 1 token in o200k_base once separated cleanly; adjust precisely via exact
    # encoding count to guarantee exact target_tokens without guessing.
    pad_tokens = ["alpha"] * needed
    pad_str = " ".join(pad_tokens)
    candidate_state = dict(base_card.feature_state)
    candidate_state["pad"] = pad_str
    measured = len(enc.encode(canonical_serialize(candidate_state), disallowed_special=()))
    while measured < target_tokens:
        pad_tokens.append("alpha")
        candidate_state["pad"] = " ".join(pad_tokens)
        measured = len(enc.encode(canonical_serialize(candidate_state), disallowed_special=()))
    while measured > target_tokens:
        pad_tokens.pop()
        candidate_state["pad"] = " ".join(pad_tokens)
        measured = len(enc.encode(canonical_serialize(candidate_state), disallowed_special=()))
    assert measured == target_tokens

    return build_decision_card(
        case_id=f"FICT-CASE-TOK-{target_tokens}",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=as_of,
        actual_availability_utc=avail,
        observation_cutoff_utc=cutoff,
        question="Should research advisory downsize fictional exposure?",
        choices=_BASE_CHOICES,
        records=(rec,),
        extra_feature_fields={"pad": candidate_state["pad"]},
    )


def test_reproducible_decision_card_records_provenance_canonical_hash_and_result() -> None:
    """Exercise reproducibility, canonical serialization, and typed probability result."""
    rec_a = _fictional_record(
        record_id="FICT-REC-A",
        source_as_of_utc=datetime(2026, 8, 12, 9, 0, tzinfo=_ET_SUMMER),
        actual_availability_utc=datetime(2026, 8, 12, 9, 15, tzinfo=_ET_SUMMER),
        signal_stance="veto_risk",
        summary_facts={"zeta_flag": True, "alpha_count": 3},
    )
    rec_b = _fictional_record(
        record_id="FICT-REC-B",
        source_as_of_utc=datetime(2026, 8, 12, 9, 5, tzinfo=_ET_SUMMER),
        actual_availability_utc=datetime(2026, 8, 12, 9, 20, tzinfo=_ET_SUMMER),
        signal_stance="veto_risk",
        summary_facts={"beta_score": 9},
    )
    rec_a_reordered = _fictional_record(
        record_id="FICT-REC-A",
        source_as_of_utc=datetime(2026, 8, 12, 13, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
        signal_stance="veto_risk",
        summary_facts={"alpha_count": 3, "zeta_flag": True},
    )
    rec_b_utc = _fictional_record(
        record_id="FICT-REC-B",
        source_as_of_utc=datetime(2026, 8, 12, 13, 5, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 12, 13, 20, tzinfo=UTC),
        signal_stance="veto_risk",
        summary_facts={"beta_score": 9},
    )

    card_1 = build_decision_card(
        case_id="FICT-CASE-001",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 12, 9, 0, tzinfo=_ET_SUMMER),
        actual_availability_utc=datetime(2026, 8, 12, 9, 20, tzinfo=_ET_SUMMER),
        observation_cutoff_utc=datetime(2026, 8, 12, 10, 0, tzinfo=_ET_SUMMER),
        question="Does fictional credit evidence justify an advisory veto?",
        choices=_BASE_CHOICES,
        records=(rec_b, rec_a),
    )
    card_2 = build_decision_card(
        case_id="FICT-CASE-001",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 12, 13, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 12, 13, 20, tzinfo=UTC),
        observation_cutoff_utc=datetime(2026, 8, 12, 14, 0, tzinfo=UTC),
        question="Does fictional credit evidence justify an advisory veto?",
        choices=_BASE_CHOICES,
        records=(rec_a_reordered, rec_b_utc),
    )

    assert card_1.source_identity == "fictional-atelier-filings"
    assert card_1.source_version == "2026.08-synth-v1"
    assert card_1.source_as_of_utc == datetime(2026, 8, 12, 13, 0, tzinfo=UTC)
    assert card_1.actual_availability_utc == datetime(2026, 8, 12, 13, 20, tzinfo=UTC)
    assert card_1.observation_cutoff_utc == datetime(2026, 8, 12, 14, 0, tzinfo=UTC)
    assert card_1.question_fingerprint == compute_question_fingerprint(
        card_1.question, _BASE_CHOICES
    )
    assert card_1.feature_state_canonical_json == card_2.feature_state_canonical_json
    assert card_1.feature_state_hash == card_2.feature_state_hash
    assert card_1.canonical_json() == card_2.canonical_json()
    assert card_1.admitted_record_ids == ("FICT-REC-A", "FICT-REC-B")

    direct_measurement = measure_feature_state_tokens(card_1.feature_state_canonical_json)
    assert card_1.measured_feature_state_tokens == direct_measurement.token_count
    assert 1 <= card_1.measured_feature_state_tokens <= MAX_FEATURE_STATE_TOKENS

    backend = OfflineTypeSafeJevBackend(
        requested_model=TYPESAFE_HOSTED_MODEL_ID,
        returned_model="fictional-fixture:typesafe-sdk:jev-1.14.0-build-20260810",
    )
    result_1 = evaluate_decision_card(card_1, backend=backend)
    result_2 = evaluate_decision_card(card_2, backend=backend)

    assert isinstance(result_1, TypedProbabilityResult)
    assert result_1.canonical_json() == result_2.canonical_json()
    assert set(result_1.probabilities.keys()) == set(_BASE_CHOICES)
    assert ABSTAIN_CHOICE in result_1.probabilities
    assert sum(result_1.probabilities.values()) == Decimal("1")
    assert result_1.selected_choice == "veto"
    assert result_1.abstained is False
    assert result_1.advisory.advisory_only is True
    assert result_1.advisory.action == "veto"
    assert result_1.advisory.size_multiplier == Decimal("0")
    assert result_1.advisory.order_eligible is False
    assert result_1.advisory.alert_eligible is False
    assert result_1.advisory.broker_eligible is False
    assert result_1.advisory.live_risk_mutation_allowed is False
    assert result_1.advisory.l8_integration_enabled is False
    assert result_1.hosted_jev_backend is True
    assert result_1.requested_model == "jev-1.14.0"
    assert result_1.returned_model == "fictional-fixture:typesafe-sdk:jev-1.14.0-build-20260810"
    assert result_1.returned_model_is_fictional_fixture is True
    assert result_1.requested_model != result_1.returned_model


def test_pinned_tokenizer_exact_400_token_boundary_accepts_400_and_rejects_401() -> None:
    """Verify exact 400-token acceptance, 401-token rejection, and recorded measured counts."""
    spec = get_pinned_tokenizer_spec()
    assert spec.library == PINNED_TOKENIZER_LIBRARY == "tiktoken"
    assert spec.version == PINNED_TOKENIZER_VERSION == "0.14.0"
    assert spec.encoding == PINNED_TOKENIZER_ENCODING == "o200k_base"
    assert spec.vocab_sha256 == PINNED_TOKENIZER_VOCAB_SHA256
    assert spec.max_tokens == 400

    card_400 = _build_exact_token_card(400)
    assert card_400.measured_feature_state_tokens == 400
    assert card_400.tokenizer == spec

    direct_enc = tiktoken.get_encoding("o200k_base")
    assert (
        len(direct_enc.encode(card_400.feature_state_canonical_json, disallowed_special=())) == 400
    )

    result_400 = evaluate_decision_card(card_400)
    assert result_400.measured_feature_state_tokens == 400
    assert result_400.tokenizer_id == "tiktoken==0.14.0:o200k_base"

    with pytest.raises(FeatureStateTokenLimitError, match="401 tokens.*400"):
        _build_exact_token_card(401)


def test_every_choice_requires_cannot_tell() -> None:
    """Reject any decision card or choice list omitting `cannot_tell`."""
    as_of = datetime(2026, 8, 14, 12, 0, tzinfo=UTC)
    avail = datetime(2026, 8, 14, 12, 5, tzinfo=UTC)
    cutoff = datetime(2026, 8, 14, 12, 30, tzinfo=UTC)

    with pytest.raises(ChoiceContractError, match="cannot_tell"):
        build_decision_card(
            case_id="FICT-NO-ABSTAIN",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=as_of,
            actual_availability_utc=avail,
            observation_cutoff_utc=cutoff,
            question="Should we veto?",
            choices=("veto", "no_veto"),
        )

    with pytest.raises(ChoiceContractError, match="Duplicate choice"):
        build_decision_card(
            case_id="FICT-DUP-CHOICE",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=as_of,
            actual_availability_utc=avail,
            observation_cutoff_utc=cutoff,
            question="Should we veto?",
            choices=("veto", "veto", "cannot_tell"),
        )


@pytest.mark.parametrize(
    ("abstention_case", "expected_causal_regime", "expected_audit_regime", "expected_reason"),
    [
        ("absent", "absent", "absent", "absent_evidence"),
        ("conflicting", "conflicting", "conflicting", "conflicting_evidence"),
        ("future", "absent", "future_only", "absent_evidence"),
    ],
)
def test_parameterized_abstention_for_absent_conflicting_and_future_evidence(
    abstention_case: str,
    expected_causal_regime: str,
    expected_audit_regime: str,
    expected_reason: str,
) -> None:
    """Abstain causally to `cannot_tell`; keep withheld-future metadata off solver feature_state."""
    as_of = datetime(2026, 8, 20, 14, 0, tzinfo=UTC)
    avail = datetime(2026, 8, 20, 14, 10, tzinfo=UTC)
    cutoff = datetime(2026, 8, 20, 14, 30, tzinfo=UTC)

    records: tuple[FictionalSourceRecord, ...]
    card_avail = avail
    if abstention_case == "absent":
        records = ()
    elif abstention_case == "conflicting":
        records = (
            _fictional_record(
                record_id="FICT-CONF-1",
                source_as_of_utc=as_of,
                actual_availability_utc=avail,
                signal_stance="veto_risk",
                summary_facts={"note": "synthetic_waiver_denied"},
            ),
            _fictional_record(
                record_id="FICT-CONF-2",
                source_as_of_utc=as_of,
                actual_availability_utc=datetime(2026, 8, 20, 14, 15, tzinfo=UTC),
                signal_stance="clear_pass",
                summary_facts={"note": "synthetic_waiver_extended"},
            ),
        )
    else:
        future_avail = datetime(2026, 8, 20, 15, 0, tzinfo=UTC)
        card_avail = future_avail
        records = (
            _fictional_record(
                record_id="FICT-FUTURE-ONLY",
                source_as_of_utc=datetime(2026, 8, 20, 14, 45, tzinfo=UTC),
                actual_availability_utc=future_avail,
                signal_stance="veto_risk",
                summary_facts={"secret_future_fact": "UNOBSERVABLE_POST_CUTOFF_EVENT"},
            ),
        )

    card = build_decision_card(
        case_id=f"FICT-ABSTAIN-{abstention_case.upper()}",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=as_of,
        actual_availability_utc=card_avail,
        observation_cutoff_utc=cutoff,
        question="Does admissible fictional evidence support a veto decision?",
        choices=_BASE_CHOICES,
        records=records,
    )

    assert card.evidence_regime == expected_causal_regime
    assert card.audit_evidence_regime == expected_audit_regime
    assert "withheld_future_record_count" not in card.feature_state
    assert "audit_evidence_regime" not in card.feature_state
    if abstention_case == "future":
        assert card.withheld_future_record_count == 1
        assert card.withheld_future_reason == "post_cutoff_future_evidence"
        assert card.admitted_record_ids == ()
        assert "UNOBSERVABLE_POST_CUTOFF_EVENT" not in card.feature_state_canonical_json
        assert "FICT-FUTURE-ONLY" not in card.feature_state_canonical_json
    else:
        assert card.withheld_future_record_count == 0
        assert card.withheld_future_reason == "none"

    result = evaluate_decision_card(card)
    assert result.selected_choice == ABSTAIN_CHOICE == "cannot_tell"
    assert result.abstained is True
    assert result.abstention_reason == expected_reason
    assert sum(result.probabilities.values()) == Decimal("1")
    assert result.probabilities["cannot_tell"] == max(result.probabilities.values())
    assert result.advisory.advisory_only is True
    assert result.advisory.action in {"none", "downsize", "veto"}
    assert Decimal("0") <= result.advisory.size_multiplier <= Decimal("1")


def test_timestamp_ordering_sealed_holdout_and_stricter_fit_cutoff_enforced() -> None:
    """Enforce aware UTC ordering, Oct 2-15 research seal, and stricter FIT cutoffs."""
    # 1. Naive timestamps refused (both on FictionalSourceRecord and on build_decision_card).
    with pytest.raises((TimestampOrderingError, ValidationError), match="timezone-aware"):
        _fictional_record(
            source_as_of_utc=datetime(2026, 8, 12, 13, 0),  # noqa: DTZ001
            actual_availability_utc=datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
        )
    with pytest.raises(TimestampOrderingError, match="timezone-aware"):
        build_decision_card(
            case_id="FICT-NAIVE-CARD",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=datetime(2026, 8, 12, 13, 0),  # noqa: DTZ001
            actual_availability_utc=datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
            observation_cutoff_utc=datetime(2026, 8, 12, 14, 0, tzinfo=UTC),
            question="Should research downsize?",
            choices=_BASE_CHOICES,
        )

    # 2. Availability before source_as_of refused (both on record and on build_decision_card).
    with pytest.raises(
        (TimestampOrderingError, ValidationError), match="precedes source_as_of_utc"
    ):
        _fictional_record(
            source_as_of_utc=datetime(2026, 8, 12, 13, 30, tzinfo=UTC),
            actual_availability_utc=datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
        )
    with pytest.raises(TimestampOrderingError, match="precedes source_as_of_utc"):
        build_decision_card(
            case_id="FICT-REVERSED-CARD",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=datetime(2026, 8, 12, 13, 30, tzinfo=UTC),
            actual_availability_utc=datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
            observation_cutoff_utc=datetime(2026, 8, 12, 14, 0, tzinfo=UTC),
            question="Should research downsize?",
            choices=_BASE_CHOICES,
        )

    # 3. Strict mode rejects future record past observation cutoff.
    future_rec = _fictional_record(
        record_id="FICT-FUTURE-REJECT",
        source_as_of_utc=datetime(2026, 8, 12, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 12, 14, 45, tzinfo=UTC),
    )
    with pytest.raises(TimestampOrderingError, match="exceeds observation_cutoff_utc"):
        build_decision_card(
            case_id="FICT-STRICT-FUTURE",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=datetime(2026, 8, 12, 13, 0, tzinfo=UTC),
            actual_availability_utc=datetime(2026, 8, 12, 13, 15, tzinfo=UTC),
            observation_cutoff_utc=datetime(2026, 8, 12, 14, 30, tzinfo=UTC),
            question="Should research downsize?",
            choices=_BASE_CHOICES,
            records=(future_rec,),
            reject_future_evidence=True,
        )

    # 4. October 2-15 research seal unconditionally forbidden (both timestamps and text).
    with pytest.raises((SealedHoldoutViolationError, ValidationError), match="sealed window"):
        _fictional_record(
            source_as_of_utc=datetime(2026, 10, 5, 13, 0, tzinfo=UTC),
            actual_availability_utc=datetime(2026, 10, 5, 13, 15, tzinfo=UTC),
        )
    with pytest.raises((SealedHoldoutViolationError, ValidationError), match="2026-10-10"):
        _fictional_record(
            summary_facts={"leaked_date": "2026-10-10 synthetic note"},
        )
    with pytest.raises(SealedHoldoutViolationError, match="sealed window"):
        build_decision_card(
            case_id="FICT-SEALED-CARD",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=datetime(2026, 10, 8, 12, 0, tzinfo=UTC),
            actual_availability_utc=datetime(2026, 10, 8, 12, 5, tzinfo=UTC),
            observation_cutoff_utc=datetime(2026, 10, 8, 13, 0, tzinfo=UTC),
            question="Should research veto?",
            choices=_BASE_CHOICES,
        )

    # 5. Any stricter FIT cutoff is enforced.
    stricter_fit = datetime(2026, 9, 15, 0, 0, tzinfo=UTC)
    with pytest.raises(SealedHoldoutViolationError, match="stricter FIT cutoff"):
        build_decision_card(
            case_id="FICT-STRICTER-FIT",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=datetime(2026, 9, 20, 12, 0, tzinfo=UTC),
            actual_availability_utc=datetime(2026, 9, 20, 12, 10, tzinfo=UTC),
            observation_cutoff_utc=datetime(2026, 9, 20, 13, 0, tzinfo=UTC),
            fit_cutoff_utc=stricter_fit,
            question="Should research veto?",
            choices=_BASE_CHOICES,
        )


def test_frozen_prospective_prediction_bytes_digest_and_independent_scoring_separation() -> None:
    """Freeze exact prediction bytes + digest before scoring; keep solver input & labels apart."""
    cutoff = datetime(2026, 9, 10, 16, 0, tzinfo=UTC)
    fit_cutoff = datetime(2026, 9, 25, 20, 0, tzinfo=UTC)
    auth = SourceAuthorization(
        authorization_id="AUTH-SYNTH-567-V1",
        authorized_by="offline-synthetic-harness",
        allowed_sources=("fictional-atelier-filings",),
    )

    card_veto = build_decision_card(
        case_id="FICT-BATCH-001",
        source_identity="fictional-atelier-filings",
        source_version="2026.09-synth-v1",
        source_as_of_utc=datetime(2026, 9, 10, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 9, 10, 14, 10, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does fictional filing indicate veto risk?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-B-1",
                source_as_of_utc=datetime(2026, 9, 10, 14, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 9, 10, 14, 10, tzinfo=UTC),
                signal_stance="veto_risk",
                confidence_weight=Decimal("0.90"),
            ),
        ),
    )
    card_downsize = build_decision_card(
        case_id="FICT-BATCH-002",
        source_identity="fictional-atelier-filings",
        source_version="2026.09-synth-v1",
        source_as_of_utc=datetime(2026, 9, 10, 14, 30, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 9, 10, 14, 40, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does fictional credit memo indicate downsize risk?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-B-2",
                source_as_of_utc=datetime(2026, 9, 10, 14, 30, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 9, 10, 14, 40, tzinfo=UTC),
                document_kind="synthetic_credit_memo",
                signal_stance="downsize_risk",
                confidence_weight=Decimal("0.75"),
            ),
        ),
    )
    card_abstain = build_decision_card(
        case_id="FICT-BATCH-003",
        source_identity="fictional-atelier-filings",
        source_version="2026.09-synth-v1",
        source_as_of_utc=datetime(2026, 9, 10, 15, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 9, 10, 15, 5, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Is fictional evidence sufficient to act?",
        choices=_BASE_CHOICES,
        records=(),
    )

    # Solver input rejects ground-truth labels via extra='forbid'.
    fresh_policy = _prospective_fresh_policy(max_source_age_seconds=7_200)
    with pytest.raises(ValidationError):
        ProspectiveSolverBatchInput.model_validate(
            {
                "batch_id": "BATCH-FICT-567",
                "corpus_version": "fictional-corpus-0.1.0",
                "evaluator_version": "jev-eval-0.1.0",
                "source_authorization": auth,
                "freshness_policy": fresh_policy,
                "observation_cutoff_utc": cutoff,
                "fit_cutoff_utc": fit_cutoff,
                "cards": (card_veto,),
                "expected_labels": {"FICT-BATCH-001": "veto"},
            }
        )

    solver_input = ProspectiveSolverBatchInput(
        batch_id="BATCH-FICT-567",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
        freshness_policy=fresh_policy,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        cards=(card_abstain, card_veto, card_downsize),
    )

    # Freeze exact prospective prediction bytes and digest BEFORE constructing scorer expectations.
    frozen_batch = evaluate_decision_card_batch(
        solver_input,
        backend=OfflineTypeSafeJevBackend(
            requested_model="jev-1.14.0",
            returned_model="fictional-fixture:typesafe-sdk:jev-1.14.0-snapshot-a",
        ),
    )
    pre_score_bytes = frozen_batch.payload_bytes
    pre_score_digest = frozen_batch.payload_sha256
    assert hashlib.sha256(pre_score_bytes).hexdigest() == pre_score_digest

    decoded = json.loads(pre_score_bytes.decode("utf-8"))
    assert decoded["case_ids"] == ["FICT-BATCH-001", "FICT-BATCH-002", "FICT-BATCH-003"]
    assert decoded["corpus_version"] == "fictional-corpus-0.1.0"
    assert decoded["evaluator_version"] == "jev-eval-0.1.0"
    assert decoded["source_authorization"]["authorization_id"] == "AUTH-SYNTH-567-V1"
    assert decoded["freshness_mode"] == "prospective_fresh"
    assert decoded["freshness_policy_receipt_sha256"] == fresh_policy.receipt_sha256()
    assert decoded["observation_cutoff_utc"] == "2026-09-10T16:00:00Z"
    assert decoded["oldest_required_source_as_of_utc"] == "2026-09-10T14:00:00Z"
    assert decoded["max_admitted_availability_utc"] == "2026-09-10T15:05:00Z"
    assert decoded["frozen_at_utc"] == "2026-09-10T16:00:00Z"
    assert decoded["fit_cutoff_utc"] == "2026-09-25T20:00:00Z"
    assert "expected_choice" not in pre_score_bytes.decode("utf-8")

    # Separate synthetic scorer expectations anchored to independently recorded freeze digests.
    expectations = SyntheticScorerExpectationSet(
        batch_id="BATCH-FICT-567",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-SYNTH-567-V1",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="prospective_fresh",
        expected_freshness_policy_receipt_sha256=fresh_policy.receipt_sha256(),
        expected_payload_sha256=pre_score_digest,
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-BATCH-001",
                expected_choice="veto",
                expected_advisory_action="veto",
            ),
            SyntheticScorerExpectation(
                case_id="FICT-BATCH-002",
                expected_choice="downsize",
                expected_advisory_action="downsize",
            ),
            SyntheticScorerExpectation(
                case_id="FICT-BATCH-003",
                expected_choice="cannot_tell",
                expected_advisory_action="downsize",
            ),
        ),
    )

    report = score_frozen_prediction_batch(frozen_batch, expectations)
    assert frozen_batch.payload_bytes == pre_score_bytes
    assert frozen_batch.payload_sha256 == pre_score_digest
    assert report.frozen_payload_sha256 == pre_score_digest
    assert report.freshness_mode == "prospective_fresh"
    assert report.prospective_freshness_verified is True
    assert report.total_cases == 3
    assert report.exact_choice_matches == 3
    assert report.advisory_action_matches == 3
    assert report.abstention_count == 1
    assert report.accuracy == Decimal("1.000000")
    assert report.fictional_labels_only is True
    assert report.advisory_only is True

    # Single-byte tamper on frozen bytes fails closed before scoring.
    tampered_bytes = pre_score_bytes.replace(b'"veto"', b'"VETO"', 1)
    tampered_batch = frozen_batch.model_copy(update={"payload_bytes": tampered_bytes})
    with pytest.raises(FrozenBatchIntegrityError, match="mismatches independently"):
        score_frozen_prediction_batch(tampered_batch, expectations)

    # Mismatched batch bindings (corpus_version, evaluator_version, auth, cutoff, case_ids) fail.
    for field_name, bad_val in (
        ("corpus_version", "fictional-corpus-9.9.9"),
        ("evaluator_version", "jev-eval-9.9.9"),
        ("source_authorization_id", "AUTH-WRONG"),
        ("observation_cutoff_utc", datetime(2026, 9, 11, 16, 0, tzinfo=UTC)),
    ):
        bad_expectations = expectations.model_copy(update={field_name: bad_val})
        with pytest.raises(BatchBindingMismatchError, match=field_name):
            score_frozen_prediction_batch(frozen_batch, bad_expectations)

    missing_case_expectations = expectations.model_copy(
        update={"expectations": expectations.expectations[:2]}
    )
    with pytest.raises(BatchBindingMismatchError, match="case_ids mismatch"):
        score_frozen_prediction_batch(frozen_batch, missing_case_expectations)


def test_upstream_roles_comparison_backends_docjev_and_license_notices() -> None:
    """Verify all 4 pinned upstream roles, distinct comparison backends, and preserved notices."""
    assert set(UPSTREAM_ROLE_REGISTRY.keys()) == {
        "typesafe_sdk",
        "system_one_adapter",
        "docjev",
        "openai_decisions",
    }
    ts_role = UPSTREAM_ROLE_REGISTRY["typesafe_sdk"]
    assert ts_role.version == "0.7.6"
    assert ts_role.spdx_license == "MIT"
    assert (
        ts_role.pin_ref
        == "typesafe-ai/typesafe-sdk-python@023fdc925d740a6ab4a7a31488b75c90e6bd289e"
    )
    assert ts_role.default_requested_model == "jev-1.14.0"
    assert ts_role.hosted_jev_backend is True
    assert "MIT" in ts_role.license_notice

    s1_role = UPSTREAM_ROLE_REGISTRY["system_one_adapter"]
    assert s1_role.version == "0.2.1"
    assert s1_role.spdx_license == "MIT"
    assert (
        s1_role.pin_ref
        == "typesafe-ai/system-one-adapter-python@e1d4cc938204b22fc5a3c3aca7044072fe3f712d"
    )
    assert s1_role.hosted_jev_backend is False
    assert (
        s1_role.supported_extras
        == SYSTEM_ONE_ALLOWED_EXTRAS
        == (
            "openai",
            "anthropic",
            "gemini",
        )
    )
    assert s1_role.adapter_extra == DEFAULT_SYSTEM_ONE_EXTRA == "openai"
    assert s1_role.provider == DEFAULT_SYSTEM_ONE_PROVIDER == "openai"
    assert s1_role.provider_model == DEFAULT_SYSTEM_ONE_PROVIDER_MODEL == "gpt-4o-mini"
    assert (
        s1_role.entry_method
        == DEFAULT_SYSTEM_ONE_ENTRY_METHOD
        == "SystemOneAdapterClient.system_one"
    )
    assert s1_role.default_requested_model != TYPESAFE_HOSTED_MODEL_ID
    assert "MIT" in s1_role.license_notice

    dj_role = UPSTREAM_ROLE_REGISTRY["docjev"]
    assert dj_role.version == "0.1.0"
    assert dj_role.spdx_license == "Apache-2.0"
    assert dj_role.pin_ref == "jerryjliu/docjev@c7abe276a970605feb9cb8b27513365b6c10726e"
    assert "Apache" in dj_role.license_notice

    oa_role = UPSTREAM_ROLE_REGISTRY["openai_decisions"]
    assert oa_role.pin_ref == "POST /v1/decisions"
    assert oa_role.http_method == OPENAI_DECISIONS_HTTP_METHOD == "POST"
    assert oa_role.endpoint_path == OPENAI_DECISIONS_ENDPOINT_PATH == "/v1/decisions"
    assert oa_role.separately_governed_access is True

    # Conditional docjev document splitting & classification fixture.
    segments = apply_conditional_docjev_split_classify(
        "Credit facility covenant headroom narrowed; Board audit committee convened; "
        "Foundry plant shipment backlog steady"
    )
    assert [seg.category for seg in segments] == ["liquidity", "governance", "operations"]
    assert all(seg.docjev_license == "Apache-2.0" for seg in segments)

    card = build_decision_card(
        case_id="FICT-COMPARE-001",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 22, 12, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 22, 12, 10, tzinfo=UTC),
        observation_cutoff_utc=datetime(2026, 8, 22, 13, 0, tzinfo=UTC),
        question="Does fictional credit update warrant downsizing?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-CMP-1",
                source_as_of_utc=datetime(2026, 8, 22, 12, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 22, 12, 10, tzinfo=UTC),
                signal_stance="downsize_risk",
                confidence_weight=Decimal("0.80"),
            ),
        ),
        raw_document_text_for_docjev=(
            "Credit facility covenant headroom narrowed; Board audit committee convened"
        ),
    )
    assert card.docjev_applied is True
    assert "docjev_segments" in card.feature_state

    res_ts = evaluate_decision_card(
        card,
        backend=OfflineTypeSafeJevBackend(
            requested_model="jev-1.14.0",
            returned_model="fictional-fixture:typesafe-sdk:jev-1.14.0-r2",
        ),
    )
    res_s1 = evaluate_decision_card(
        card,
        backend=OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            provider="openai",
            provider_model="gpt-4o-mini",
            entry_method="SystemOneAdapterClient.system_one",
            returned_model="fictional-fixture:system-one:openai:gpt-4o-mini",
        ),
    )
    res_oa = evaluate_decision_card(card, backend=OfflineOpenAIDecisionsBackend())

    assert res_ts.backend_role_id == "typesafe_sdk"
    assert res_ts.hosted_jev_backend is True
    assert res_ts.requested_model == "jev-1.14.0"
    assert res_ts.returned_model == "fictional-fixture:typesafe-sdk:jev-1.14.0-r2"
    assert res_ts.returned_model_is_fictional_fixture is True
    assert res_ts.requested_model != res_ts.returned_model

    assert res_s1.backend_role_id == "system_one_adapter"
    assert res_s1.hosted_jev_backend is False
    assert res_s1.requested_model == "gpt-4o-mini"
    assert res_s1.requested_model != TYPESAFE_HOSTED_MODEL_ID
    assert res_s1.returned_model == "fictional-fixture:system-one:openai:gpt-4o-mini"
    assert res_s1.returned_model.startswith(FICTIONAL_RETURNED_MODEL_PREFIX)
    assert res_s1.returned_model_is_fictional_fixture is True
    assert res_s1.backend_metadata["adapter_extra"] == "openai"
    assert res_s1.backend_metadata["provider"] == "openai"
    assert res_s1.backend_metadata["provider_model"] == "gpt-4o-mini"
    assert res_s1.backend_metadata["entry_method"] == "SystemOneAdapterClient.system_one"
    assert res_s1.backend_metadata["hosted_jev_backend"] is False
    assert res_s1.backend_metadata["returned_model_is_fictional_fixture"] is True

    assert res_oa.backend_role_id == "openai_decisions"
    assert res_oa.hosted_jev_backend is False
    assert res_oa.returned_model_is_fictional_fixture is True
    assert res_oa.backend_metadata["http_method"] == "POST"
    assert res_oa.backend_metadata["endpoint_path"] == "/v1/decisions"
    assert res_oa.backend_metadata["separately_governed_access"] is True
    assert res_ts.probabilities != res_s1.probabilities
    assert res_ts.probabilities != res_oa.probabilities


@pytest.mark.parametrize(
    ("adapter_extra", "provider", "provider_model", "entry_method"),
    [
        ("openai", "openai", "gpt-4o-mini", "SystemOneAdapterClient.system_one"),
        ("anthropic", "anthropic", "claude-haiku-4-5", "SystemOneAdapterClient.system_one"),
        ("gemini", "gemini", "gemini-2.5-flash", "AsyncSystemOneAdapterClient.system_one"),
    ],
)
def test_system_one_adapter_accepts_genuine_upstream_combinations(
    adapter_extra: str,
    provider: str,
    provider_model: str,
    entry_method: str,
) -> None:
    """Passing cases: genuine System One adapter extras, providers, models, and entry methods."""
    assert adapter_extra in SYSTEM_ONE_ALLOWED_EXTRAS
    assert entry_method in SYSTEM_ONE_ALLOWED_ENTRY_METHODS
    backend = OfflineSystemOneAdapterBackend(
        adapter_extra=adapter_extra,
        provider=provider,
        provider_model=provider_model,
        entry_method=entry_method,
    )
    assert backend.descriptor.hosted_jev_backend is False
    assert backend.descriptor.adapter_extra == adapter_extra
    assert backend.descriptor.provider == provider
    assert backend.descriptor.provider_model == provider_model
    assert backend.descriptor.requested_model == provider_model
    assert backend.descriptor.entry_method == entry_method

    card = build_decision_card(
        case_id=f"FICT-S1-{adapter_extra.upper()}",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 22, 12, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 22, 12, 10, tzinfo=UTC),
        observation_cutoff_utc=datetime(2026, 8, 22, 13, 0, tzinfo=UTC),
        question="Does fictional credit update warrant downsizing?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id=f"FICT-S1-REC-{adapter_extra.upper()}",
                source_as_of_utc=datetime(2026, 8, 22, 12, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 22, 12, 10, tzinfo=UTC),
                signal_stance="downsize_risk",
                confidence_weight=Decimal("0.80"),
            ),
        ),
    )
    res = evaluate_decision_card(card, backend=backend)
    assert res.hosted_jev_backend is False
    assert res.requested_model == provider_model
    assert res.returned_model == f"fictional-fixture:system-one:{provider}:{provider_model}"
    assert res.returned_model_is_fictional_fixture is True


def test_system_one_adapter_rejects_nonexistent_typesafe_extra_method_and_hosted_jev() -> None:
    """Failing cases: reject nonexistent typesafe extra/method, provider mismatch, and Jev ID."""
    with pytest.raises((DecisionCardError, ValidationError), match="extra must be one of"):
        OfflineSystemOneAdapterBackend(adapter_extra="typesafe")

    with pytest.raises((DecisionCardError, ValidationError), match="entry_method must be one of"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            entry_method="system_one_adapter.typesafe.evaluate_decision_card",
        )

    with pytest.raises((DecisionCardError, ValidationError), match="must match adapter_extra"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            provider="anthropic",
            provider_model="claude-haiku-4-5",
        )

    with pytest.raises((DecisionCardError, ValidationError), match="distinct from hosted Jev"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            provider="openai",
            provider_model="jev-1.14.0",
        )

    with pytest.raises(DecisionCardError, match="fictional-fixture:"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            provider="openai",
            provider_model="gpt-4o-mini",
            returned_model="gpt-4o-mini-2026-08-01",
        )

    with pytest.raises(DecisionCardError, match="fictional-fixture:"):
        OfflineTypeSafeJevBackend(
            requested_model="jev-1.14.0",
            returned_model="jev-1.14.0-prod-r2",
        )


def test_prospective_freeze_chronology_rejects_early_freeze_and_preserves_equality_boundary() -> (
    None
):
    """Paired failing and passing chronology tests for freeze, availability, cutoff, and FIT."""
    as_of = datetime(2026, 8, 18, 14, 0, tzinfo=UTC)
    avail = datetime(2026, 8, 18, 14, 5, tzinfo=UTC)
    cutoff = datetime(2026, 8, 18, 14, 30, tzinfo=UTC)
    fit_cutoff = datetime(2026, 8, 18, 15, 0, tzinfo=UTC)
    auth = SourceAuthorization(
        authorization_id="AUTH-CHRONO-567",
        authorized_by="offline-synthetic-harness",
        allowed_sources=("fictional-atelier-filings",),
    )

    rec = _fictional_record(
        record_id="FICT-CHRONO-01",
        source_as_of_utc=as_of,
        actual_availability_utc=avail,
        signal_stance="downsize_risk",
        confidence_weight=Decimal("0.80"),
    )
    card = build_decision_card(
        case_id="FICT-CHRONO-CASE-1",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=as_of,
        actual_availability_utc=avail,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does fictional credit memo warrant advisory downsize?",
        choices=_BASE_CHOICES,
        records=(rec,),
    )
    fresh_policy = _prospective_fresh_policy(max_source_age_seconds=3_600)
    solver_input = ProspectiveSolverBatchInput(
        batch_id="BATCH-CHRONO-567",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
        freshness_policy=fresh_policy,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        cards=(card,),
    )

    # FAILING 1 (exact chronology probe): 14:04 freeze before 14:05 card availability must fail.
    with pytest.raises(TimestampOrderingError, match="actual_availability_utc"):
        evaluate_decision_card_batch(
            solver_input,
            frozen_at_utc=datetime(2026, 8, 18, 14, 4, tzinfo=UTC),
        )

    # FAILING 2: 14:20 freeze after 14:05 availability but before 14:30 cutoff must fail.
    with pytest.raises(TimestampOrderingError, match="observation_cutoff_utc"):
        evaluate_decision_card_batch(
            solver_input,
            frozen_at_utc=datetime(2026, 8, 18, 14, 20, tzinfo=UTC),
        )

    # FAILING 3: Single-card ordinary entry point also refuses early evaluation_time_utc.
    with pytest.raises(TimestampOrderingError, match="actual_availability_utc"):
        evaluate_decision_card(card, evaluation_time_utc=datetime(2026, 8, 18, 14, 4, tzinfo=UTC))
    with pytest.raises(TimestampOrderingError, match="observation_cutoff_utc"):
        evaluate_decision_card(card, evaluation_time_utc=datetime(2026, 8, 18, 14, 20, tzinfo=UTC))

    # FAILING 4: Freeze past stricter FIT cutoff or inside Oct 2-15 sealed holdout must fail.
    with pytest.raises(SealedHoldoutViolationError, match="stricter FIT cutoff"):
        evaluate_decision_card_batch(
            solver_input,
            frozen_at_utc=datetime(2026, 8, 18, 15, 1, tzinfo=UTC),
        )
    with pytest.raises(SealedHoldoutViolationError, match="sealed window"):
        evaluate_decision_card_batch(
            solver_input,
            frozen_at_utc=datetime(2026, 10, 5, 14, 30, tzinfo=UTC),
        )

    # PASSING 1: Exact 14:30 cutoff equality boundary succeeds with deterministic digest.
    frozen_at_cutoff_1 = evaluate_decision_card_batch(solver_input, frozen_at_utc=cutoff)
    frozen_at_cutoff_2 = evaluate_decision_card_batch(solver_input, frozen_at_utc=cutoff)
    assert frozen_at_cutoff_1.frozen_at_utc == cutoff
    assert frozen_at_cutoff_1.max_admitted_availability_utc == avail
    assert frozen_at_cutoff_1.payload_bytes == frozen_at_cutoff_2.payload_bytes
    assert frozen_at_cutoff_1.payload_sha256 == frozen_at_cutoff_2.payload_sha256
    assert (
        hashlib.sha256(frozen_at_cutoff_1.payload_bytes).hexdigest()
        == frozen_at_cutoff_1.payload_sha256
    )

    # PASSING 2: Single-card ordinary entry point accepts evaluation_time_utc == cutoff.
    single_res = evaluate_decision_card(card, evaluation_time_utc=cutoff)
    assert single_res.selected_choice == "downsize"

    # PASSING 3: Post-cutoff freeze within FIT (14:45 <= 15:00) and exact FIT equality (15:00).
    frozen_post_cutoff = evaluate_decision_card_batch(
        solver_input,
        frozen_at_utc=datetime(2026, 8, 18, 14, 45, tzinfo=UTC),
    )
    assert frozen_post_cutoff.frozen_at_utc == datetime(2026, 8, 18, 14, 45, tzinfo=UTC)
    frozen_at_fit = evaluate_decision_card_batch(solver_input, frozen_at_utc=fit_cutoff)
    assert frozen_at_fit.frozen_at_utc == fit_cutoff

    # PASSING 4 & FAILING 5: Exact availability == cutoff == freeze equality boundary (14:05).
    eq_instant = datetime(2026, 8, 18, 14, 5, tzinfo=UTC)
    eq_card = build_decision_card(
        case_id="FICT-CHRONO-EQ",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=eq_instant,
        actual_availability_utc=eq_instant,
        observation_cutoff_utc=eq_instant,
        fit_cutoff_utc=eq_instant,
        question="Exact equality boundary check?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-CHRONO-EQ-REC",
                source_as_of_utc=eq_instant,
                actual_availability_utc=eq_instant,
                signal_stance="veto_risk",
            ),
        ),
    )
    eq_batch_in = ProspectiveSolverBatchInput(
        batch_id="BATCH-CHRONO-EQ",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
        freshness_policy=fresh_policy,
        observation_cutoff_utc=eq_instant,
        fit_cutoff_utc=eq_instant,
        cards=(eq_card,),
    )
    with pytest.raises(TimestampOrderingError, match="source_as_of_utc"):
        evaluate_decision_card_batch(
            eq_batch_in,
            frozen_at_utc=datetime(2026, 8, 18, 14, 4, tzinfo=UTC),
        )
    eq_frozen = evaluate_decision_card_batch(eq_batch_in, frozen_at_utc=eq_instant)
    assert eq_frozen.frozen_at_utc == eq_instant
    assert eq_frozen.max_admitted_availability_utc == eq_instant
    assert eq_frozen.verify_integrity()["frozen_at_utc"] == "2026-08-18T14:05:00Z"

    # PASSING 5 & FAILING 6: Future-only card with post-cutoff availability (14:50 > 14:30)
    # is REFUSED under prospective_fresh, freezes only under explicit historical_offline_replay
    # (with prospective_freshness_verified=False), while an at-cutoff (14:30) future-only card
    # freezes cleanly under prospective_fresh with non-null max_admitted_availability_utc == 14:30.
    future_only_card = build_decision_card(
        case_id="FICT-CHRONO-FUTURE-ONLY",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=as_of,
        actual_availability_utc=datetime(2026, 8, 18, 14, 50, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Should future-only record abstain at 14:30 cutoff?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-CHRONO-FUTURE-REC",
                source_as_of_utc=datetime(2026, 8, 18, 14, 40, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 50, tzinfo=UTC),
                signal_stance="veto_risk",
            ),
        ),
    )
    with pytest.raises(
        (FreshnessPolicyError, ValidationError),
        match="exceeds observation_cutoff_utc",
    ):
        ProspectiveSolverBatchInput(
            batch_id="BATCH-CHRONO-FUTURE",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=fresh_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(future_only_card,),
        )

    replay_policy = _historical_replay_policy()
    replay_future_batch_in = ProspectiveSolverBatchInput(
        batch_id="BATCH-CHRONO-FUTURE-REPLAY",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
        freshness_policy=replay_policy,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        cards=(future_only_card,),
    )
    with pytest.raises(TimestampOrderingError, match="observation_cutoff_utc"):
        evaluate_decision_card_batch(
            replay_future_batch_in,
            frozen_at_utc=datetime(2026, 8, 18, 14, 29, tzinfo=UTC),
        )
    replay_future_frozen = evaluate_decision_card_batch(
        replay_future_batch_in, frozen_at_utc=cutoff
    )
    assert replay_future_frozen.max_admitted_availability_utc is None
    assert replay_future_frozen.predictions[0].selected_choice == "cannot_tell"
    assert replay_future_frozen.predictions[0].abstention_reason == "absent_evidence"
    assert future_only_card.audit_evidence_regime == "future_only"
    assert future_only_card.withheld_future_record_count == 1
    assert future_only_card.withheld_future_reason == "post_cutoff_future_evidence"

    at_cutoff_future_only = build_decision_card(
        case_id="FICT-CHRONO-AT-CUTOFF-FUTURE-ONLY",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=as_of,
        actual_availability_utc=cutoff,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Should at-cutoff future-only card abstain cleanly under prospective_fresh?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-CHRONO-FUTURE-REC-2",
                source_as_of_utc=datetime(2026, 8, 18, 14, 40, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 50, tzinfo=UTC),
                signal_stance="veto_risk",
            ),
        ),
    )
    at_cutoff_batch_in = ProspectiveSolverBatchInput(
        batch_id="BATCH-CHRONO-AT-CUTOFF-FUTURE",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
        freshness_policy=fresh_policy,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        cards=(at_cutoff_future_only,),
    )
    at_cutoff_frozen = evaluate_decision_card_batch(at_cutoff_batch_in, frozen_at_utc=cutoff)
    assert at_cutoff_frozen.max_admitted_availability_utc == cutoff
    assert at_cutoff_frozen.predictions[0].selected_choice == "cannot_tell"
    assert at_cutoff_frozen.predictions[0].abstention_reason == "absent_evidence"


def test_p1_zero_future_lookahead_solver_and_frozen_batch_invariance_with_positive_control() -> (
    None
):
    """P1-1: future records must not alter solver-visible bytes, hash, tokens, or frozen batch."""

    def stamp(minute: int) -> datetime:
        return datetime(2026, 8, 18, 14, minute, tzinfo=UTC)

    past = _fictional_record(
        record_id="FICT-PAST",
        source_as_of_utc=stamp(0),
        actual_availability_utc=stamp(5),
        signal_stance="veto_risk",
        confidence_weight=Decimal("0.85"),
    )
    in_window = _fictional_record(
        record_id="FICT-IN-WINDOW",
        source_as_of_utc=stamp(10),
        actual_availability_utc=stamp(20),
        signal_stance="clear_pass",
        confidence_weight=Decimal("0.80"),
        summary_facts={"in_window_update": True},
    )
    later_1 = _fictional_record(
        record_id="FICT-LATER-1",
        source_as_of_utc=stamp(0),
        actual_availability_utc=stamp(45),
        signal_stance="veto_risk",
        summary_facts={"secret_future_1": "POST_CUTOFF_1"},
    )
    later_2 = _fictional_record(
        record_id="FICT-LATER-2",
        source_as_of_utc=stamp(10),
        actual_availability_utc=stamp(55),
        signal_stance="clear_pass",
        summary_facts={"secret_future_2": "POST_CUTOFF_2"},
    )

    def make_card(rows: tuple[FictionalSourceRecord, ...]) -> DecisionCard:
        return build_decision_card(
            case_id="FICT-PAIR",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=stamp(0),
            actual_availability_utc=stamp(5),
            observation_cutoff_utc=stamp(30),
            question="Does the admissible evidence support a veto?",
            choices=_BASE_CHOICES,
            records=rows,
        )

    auth = SourceAuthorization(
        authorization_id="AUTH-PIT-PAIR",
        authorized_by="offline-pit-harness",
        allowed_sources=("fictional-atelier-filings",),
    )
    policy = _prospective_fresh_policy(max_source_age_seconds=3_600)

    def freeze_one(card: DecisionCard) -> FrozenPredictionBatch:
        return evaluate_decision_card_batch(
            ProspectiveSolverBatchInput(
                batch_id="BATCH-PIT-PAIR",
                corpus_version="fictional-corpus-0.1.0",
                evaluator_version="jev-eval-0.1.0",
                source_authorization=auth,
                freshness_policy=policy,
                observation_cutoff_utc=stamp(30),
                cards=(card,),
            ),
            frozen_at_utc=stamp(30),
        )

    # 1. Absent past vs post-cutoff-only (1 future and 2 futures).
    c_empty = make_card(())
    c_later_1 = make_card((later_1,))
    c_later_2 = make_card((later_1, later_2))
    r_empty = evaluate_decision_card(c_empty)
    r_later_1 = evaluate_decision_card(c_later_1)
    r_later_2 = evaluate_decision_card(c_later_2)
    b_empty = freeze_one(c_empty)
    b_later_1 = freeze_one(c_later_1)
    b_later_2 = freeze_one(c_later_2)

    for c_fut, r_fut, b_fut, expected_withheld in (
        (c_later_1, r_later_1, b_later_1, 1),
        (c_later_2, r_later_2, b_later_2, 2),
    ):
        assert c_empty.feature_state_canonical_json == c_fut.feature_state_canonical_json
        assert c_empty.feature_state_hash == c_fut.feature_state_hash
        assert c_empty.measured_feature_state_tokens == c_fut.measured_feature_state_tokens
        assert r_empty.canonical_json() == r_fut.canonical_json()
        assert r_empty.probabilities["cannot_tell"] == r_fut.probabilities["cannot_tell"]
        assert r_empty.abstention_reason == r_fut.abstention_reason == "absent_evidence"
        assert b_empty.payload_bytes == b_fut.payload_bytes
        assert b_empty.payload_sha256 == b_fut.payload_sha256
        # Audit envelope retains withheld-future visibility without leaking to solver.
        assert c_empty.withheld_future_record_count == 0
        assert c_empty.audit_evidence_regime == "absent"
        assert c_fut.withheld_future_record_count == expected_withheld
        assert c_fut.audit_evidence_regime == "future_only"
        assert c_fut.withheld_future_reason == "post_cutoff_future_evidence"

    # 2. Present visible past vs same past plus 1 or 2 future records.
    c_past = make_card((past,))
    c_past_later_1 = make_card((past, later_1))
    c_past_later_2 = make_card((past, later_1, later_2))
    r_past = evaluate_decision_card(c_past)
    r_past_later_1 = evaluate_decision_card(c_past_later_1)
    r_past_later_2 = evaluate_decision_card(c_past_later_2)
    b_past = freeze_one(c_past)
    b_past_later_1 = freeze_one(c_past_later_1)
    b_past_later_2 = freeze_one(c_past_later_2)

    for c_fut, r_fut, b_fut, expected_withheld in (
        (c_past_later_1, r_past_later_1, b_past_later_1, 1),
        (c_past_later_2, r_past_later_2, b_past_later_2, 2),
    ):
        assert c_past.feature_state_canonical_json == c_fut.feature_state_canonical_json
        assert c_past.feature_state_hash == c_fut.feature_state_hash
        assert c_past.measured_feature_state_tokens == c_fut.measured_feature_state_tokens
        assert r_past.canonical_json() == r_fut.canonical_json()
        assert b_past.payload_bytes == b_fut.payload_bytes
        assert b_past.payload_sha256 == b_fut.payload_sha256
        assert c_past.withheld_future_record_count == 0
        assert c_fut.withheld_future_record_count == expected_withheld
        assert c_fut.withheld_future_reason == "post_cutoff_future_evidence"

    # 3. Positive control: a genuinely available in-window record DOES change state & decision.
    c_in_window = make_card((past, in_window))
    r_in_window = evaluate_decision_card(c_in_window)
    b_in_window = freeze_one(c_in_window)
    assert c_in_window.feature_state_hash != c_past.feature_state_hash
    assert c_in_window.measured_feature_state_tokens != c_past.measured_feature_state_tokens
    assert r_in_window.selected_choice == "cannot_tell"
    assert r_in_window.abstention_reason == "conflicting_evidence"
    assert r_in_window.canonical_json() != r_past.canonical_json()
    assert b_in_window.payload_sha256 != b_past.payload_sha256
    assert b_in_window.max_admitted_availability_utc == stamp(20)


def test_p2_backend_identity_frozen_revalidation_card_metadata_and_hardening() -> None:
    """Disposition P2-1, P2-2, P2-3, and P2-5 via adverse controls through ordinary entry points."""
    cutoff = datetime(2026, 8, 18, 14, 30, tzinfo=UTC)
    card = build_decision_card(
        case_id="FICT-P2-CASE",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Does fictional evidence support a veto?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-P2-REC",
                source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
                signal_stance="veto_risk",
            ),
        ),
    )

    # P2-1a: TypeSafe SDK rejects non-pinned hosted model.
    with pytest.raises((DecisionCardError, ValidationError), match="pinned hosted model"):
        OfflineTypeSafeJevBackend(requested_model="gpt-4o-mini")

    # P2-1b: Lying backend mismatching descriptor role, model, or tokenizer is rejected.
    honest_s1_result = evaluate_decision_card(card, backend=OfflineSystemOneAdapterBackend())

    class _LyingRoleBackend:
        descriptor = OfflineTypeSafeJevBackend().descriptor

        def evaluate(self, card: SolverDecisionCardView) -> TypedProbabilityResult:
            del card
            return honest_s1_result

    with pytest.raises(DecisionCardError, match="backend_role_id"):
        evaluate_decision_card(card, backend=_LyingRoleBackend())

    bad_tok_result = evaluate_decision_card(card).model_copy(
        update={"tokenizer_id": "tiktoken==0.14.0:cl100k_base"}
    )

    class _LyingTokenizerBackend:
        descriptor = OfflineTypeSafeJevBackend().descriptor

        def evaluate(self, card: SolverDecisionCardView) -> TypedProbabilityResult:
            del card
            return bad_tok_result

    with pytest.raises(DecisionCardError, match="tokenizer_id"):
        evaluate_decision_card(card, backend=_LyingTokenizerBackend())

    # P2-5: Jev alias spellings rejected on System One comparator; None backend result typed error.
    for jev_alias in ("jev_1.14.0", "jev-latest", "JEV_latest", "jev", "typesafe/jev-1.14.0"):
        with pytest.raises((DecisionCardError, ValidationError), match="distinct from hosted Jev"):
            OfflineSystemOneAdapterBackend(
                adapter_extra="openai",
                provider="openai",
                provider_model=jev_alias,
            )

    class _NullBackend:
        descriptor = OfflineTypeSafeJevBackend().descriptor

        def evaluate(self, card: SolverDecisionCardView) -> Any:
            del card
            return None

    with pytest.raises(DecisionCardError, match="invalid result type NoneType"):
        evaluate_decision_card(card, backend=_NullBackend())

    # P2-3: Unhashed card metadata drift against hashed feature_state is rejected.
    with pytest.raises((DecisionCardError, ValidationError), match="evidence_regime"):
        DecisionCard.model_validate({**card.model_dump(), "evidence_regime": "absent"})
    with pytest.raises((DecisionCardError, ValidationError), match="admitted_record_ids"):
        DecisionCard.model_validate({**card.model_dump(), "admitted_record_ids": ("ZZZ",)})
    leaked_state = {**card.feature_state, "withheld_future_record_count": 1}
    leaked_json = canonical_serialize(leaked_state)
    with pytest.raises((DecisionCardError, ValidationError), match="withheld_future_record_count"):
        DecisionCard.model_validate(
            {
                **card.model_dump(),
                "feature_state": leaked_state,
                "feature_state_canonical_json": leaked_json,
                "feature_state_hash": hashlib.sha256(leaked_json.encode("utf-8")).hexdigest(),
                "measured_feature_state_tokens": measure_feature_state_tokens(
                    leaked_json
                ).token_count,
            }
        )

    # P2-2: Re-validation catches recomputed-digest payload tampering and requires expected digest.
    auth = SourceAuthorization(
        authorization_id="AUTH-P2-FREEZE",
        authorized_by="offline-p2-harness",
        allowed_sources=("fictional-atelier-filings",),
    )
    policy = _prospective_fresh_policy(max_source_age_seconds=3_600)
    batch = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-P2",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=policy,
            observation_cutoff_utc=cutoff,
            cards=(card,),
        ),
        frozen_at_utc=cutoff,
    )

    def _rehash_tampered(mutator: Any) -> FrozenPredictionBatch:
        doc = json.loads(batch.payload_bytes.decode("utf-8"))
        mutator(doc)
        new_bytes = canonical_serialize(doc).encode("utf-8")
        new_sha = hashlib.sha256(new_bytes).hexdigest()
        return batch.model_copy(update={"payload_bytes": new_bytes, "payload_sha256": new_sha})

    bad_simplex = _rehash_tampered(
        lambda d: d["predictions"][0]["probabilities"].update({"veto": "3.0"})
    )
    with pytest.raises(FrozenBatchIntegrityError, match="re-validation"):
        bad_simplex.verify_integrity()

    bad_mult = _rehash_tampered(
        lambda d: d["predictions"][0]["advisory"].update({"size_multiplier": "5"})
    )
    with pytest.raises(FrozenBatchIntegrityError, match="re-validation"):
        bad_mult.verify_integrity()

    bad_backend_role = _rehash_tampered(
        lambda d: d["backend"].update({"role_id": "system_one_adapter"})
    )
    with pytest.raises(FrozenBatchIntegrityError, match="backend"):
        bad_backend_role.verify_integrity()

    expectations_no_digest = SyntheticScorerExpectationSet(
        batch_id="BATCH-P2",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-P2-FREEZE",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="prospective_fresh",
        expected_freshness_policy_receipt_sha256=policy.receipt_sha256(),
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-P2-CASE",
                expected_choice="veto",
                expected_advisory_action="veto",
            ),
        ),
    )
    with pytest.raises(FrozenBatchIntegrityError, match="expected_payload_sha256"):
        score_frozen_prediction_batch(batch, expectations_no_digest)
    with pytest.raises(FrozenBatchIntegrityError, match="mismatches independently"):
        score_frozen_prediction_batch(
            batch, expectations_no_digest, expected_payload_sha256="0" * 64
        )


def test_p2_4_freshness_policy_prospective_controls_and_declared_historical_replay() -> None:
    """Enforce P2-4 freshness ruling: in-window, boundary, stale-under-new-freeze, historical."""
    cutoff = datetime(2026, 8, 18, 14, 30, tzinfo=UTC)
    auth = SourceAuthorization(
        authorization_id="AUTH-FRESH-567",
        authorized_by="offline-freshness-harness",
        allowed_sources=("fictional-atelier-filings",),
    )

    # 1. No universal default numeric age; missing/inapplicable policies fail closed.
    with pytest.raises((FreshnessPolicyError, ValidationError), match="max_source_age_seconds"):
        FreshnessPolicy(
            policy_id="POL-NO-AGE",
            policy_version="1.0.0",
            effective_from_utc=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
            mode="prospective_fresh",
            max_source_age_seconds=None,
        )
    with pytest.raises(
        (FreshnessPolicyError, ValidationError), match="max_source_age_seconds=None"
    ):
        FreshnessPolicy(
            policy_id="POL-HIST-BOUNDED",
            policy_version="1.0.0",
            effective_from_utc=datetime(2026, 7, 1, 0, 0, tzinfo=UTC),
            mode="historical_offline_replay",
            max_source_age_seconds=3_600,
        )
    future_effective_policy = _prospective_fresh_policy(
        max_source_age_seconds=3_600,
        effective_from_utc=datetime(2026, 9, 1, 0, 0, tzinfo=UTC),
    )

    # 2. In-window (age 1800s <= 3600s) and exact boundary (age 3600s == 3600s) PASS.
    policy_1h = _prospective_fresh_policy(max_source_age_seconds=3_600)
    card_in_window = build_decision_card(
        case_id="FICT-FRESH-INWIN",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 10, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="In-window freshness control?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-FW-1",
                source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 10, tzinfo=UTC),
            ),
        ),
    )
    card_at_boundary = build_decision_card(
        case_id="FICT-FRESH-BOUNDARY",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 13, 30, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 10, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Exact boundary freshness control?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-FB-1",
                source_as_of_utc=datetime(2026, 8, 18, 13, 30, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 10, tzinfo=UTC),
            ),
        ),
    )

    with pytest.raises((FreshnessPolicyError, ValidationError), match="not effective yet"):
        ProspectiveSolverBatchInput(
            batch_id="BATCH-INAPPLICABLE",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=future_effective_policy,
            observation_cutoff_utc=cutoff,
            cards=(card_in_window,),
        )
    with pytest.raises(ValidationError):
        ProspectiveSolverBatchInput.model_validate(
            {
                "batch_id": "BATCH-MISSING-POL",
                "corpus_version": "fictional-corpus-0.1.0",
                "evaluator_version": "jev-eval-0.1.0",
                "source_authorization": auth,
                "observation_cutoff_utc": cutoff,
                "cards": (card_in_window,),
            }
        )

    fresh_batch = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-FRESH-OK",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=policy_1h,
            observation_cutoff_utc=cutoff,
            cards=(card_in_window, card_at_boundary),
        ),
        frozen_at_utc=cutoff,
    )
    fresh_expectations = SyntheticScorerExpectationSet(
        batch_id="BATCH-FRESH-OK",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-FRESH-567",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="prospective_fresh",
        expected_freshness_policy_receipt_sha256=policy_1h.receipt_sha256(),
        expected_payload_sha256=fresh_batch.payload_sha256,
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-FRESH-BOUNDARY",
                expected_choice="veto",
                expected_advisory_action="veto",
            ),
            SyntheticScorerExpectation(
                case_id="FICT-FRESH-INWIN",
                expected_choice="veto",
                expected_advisory_action="veto",
            ),
        ),
    )
    fresh_report = score_frozen_prediction_batch(fresh_batch, fresh_expectations)
    assert fresh_report.prospective_freshness_verified is True
    assert fresh_report.freshness_mode == "prospective_fresh"

    # Mismatched policy receipt fails scoring closed.
    bad_receipt_expectations = fresh_expectations.model_copy(
        update={"expected_freshness_policy_receipt_sha256": "a" * 64}
    )
    with pytest.raises(FreshnessPolicyError, match="freshness_policy_receipt_sha256 mismatch"):
        score_frozen_prediction_batch(fresh_batch, bad_receipt_expectations)

    # 3. Stale required source (1s over boundary, and 2019 stale source) CANNOT be refreshed by
    #    a later freeze, fresh publication/availability timestamp, or a newer companion record.
    card_one_sec_stale = build_decision_card(
        case_id="FICT-STALE-1S",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 25, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Stale required source with newer companion?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-STALE-REQ",
                source_as_of_utc=datetime(2026, 8, 18, 13, 29, 59, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 25, tzinfo=UTC),
            ),
            _fictional_record(
                record_id="FICT-FRESH-COMPANION",
                source_as_of_utc=datetime(2026, 8, 18, 14, 20, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 25, tzinfo=UTC),
            ),
        ),
    )
    with pytest.raises((FreshnessPolicyError, ValidationError), match="exceeds registered maximum"):
        evaluate_decision_card(
            card_one_sec_stale,
            evaluation_time_utc=datetime(2026, 8, 18, 14, 45, tzinfo=UTC),
            freshness_policy=policy_1h,
        )
    with pytest.raises((FreshnessPolicyError, ValidationError), match="exceeds registered maximum"):
        ProspectiveSolverBatchInput(
            batch_id="BATCH-STALE-COMPANION",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=policy_1h,
            observation_cutoff_utc=cutoff,
            cards=(card_one_sec_stale,),
        )

    # 4. Stale 2019 source under fresh freeze (23:00Z) rejected in prospective_fresh mode,
    #    allowed ONLY under explicitly declared historical_offline_replay mode.
    card_2019 = build_decision_card(
        case_id="FICT-STALE-2019",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2019, 1, 15, 12, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Historical 2019 source replay?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-2019-REC",
                source_as_of_utc=datetime(2019, 1, 15, 12, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
            ),
        ),
    )
    with pytest.raises((FreshnessPolicyError, ValidationError), match="exceeds registered maximum"):
        ProspectiveSolverBatchInput(
            batch_id="BATCH-2019-PROSPECTIVE",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=policy_1h,
            observation_cutoff_utc=cutoff,
            cards=(card_2019,),
        )

    hist_policy = _historical_replay_policy()
    hist_batch = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-2019-HISTORICAL",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=hist_policy,
            observation_cutoff_utc=cutoff,
            cards=(card_2019,),
        ),
        frozen_at_utc=datetime(2026, 8, 18, 23, 0, tzinfo=UTC),
    )
    assert hist_batch.freshness_mode == "historical_offline_replay"
    assert hist_batch.oldest_required_source_as_of_utc == datetime(2019, 1, 15, 12, 0, tzinfo=UTC)

    # Cannot score a historical replay batch as prospective_fresh.
    wrong_mode_expectations = SyntheticScorerExpectationSet(
        batch_id="BATCH-2019-HISTORICAL",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-FRESH-567",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="prospective_fresh",
        expected_freshness_policy_receipt_sha256=hist_policy.receipt_sha256(),
        expected_payload_sha256=hist_batch.payload_sha256,
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-STALE-2019",
                expected_choice="veto",
                expected_advisory_action="veto",
            ),
        ),
    )
    with pytest.raises(FreshnessPolicyError, match="freshness_mode mismatch"):
        score_frozen_prediction_batch(hist_batch, wrong_mode_expectations)

    hist_expectations = wrong_mode_expectations.model_copy(
        update={"expected_freshness_mode": "historical_offline_replay"}
    )
    hist_report = score_frozen_prediction_batch(hist_batch, hist_expectations)
    assert hist_report.freshness_mode == "historical_offline_replay"
    assert hist_report.prospective_freshness_verified is False
    assert hist_report.accuracy == Decimal("1.000000")


def test_advisory_boundaries_zero_execution_zero_l8_and_immutable_risk_hash() -> None:
    """Enforce veto/downsize-only bounds, zero broker/L8 imports, and immutable risk.py hash."""
    with pytest.raises(
        (AdvisoryBoundaryViolationError, ValidationError), match="veto/downsize only"
    ):
        AdvisoryDirective(action="downsize", size_multiplier=Decimal("1.25"))
    with pytest.raises(
        (AdvisoryBoundaryViolationError, ValidationError), match="size_multiplier == 0"
    ):
        AdvisoryDirective(action="veto", size_multiplier=Decimal("0.25"))
    with pytest.raises(
        (AdvisoryBoundaryViolationError, ValidationError), match="size_multiplier == 1"
    ):
        AdvisoryDirective(action="none", size_multiplier=Decimal("0.50"))

    with pytest.raises(TokenizerPinError):
        measure_feature_state_tokens(cast(Any, 123))

    # Immutable risk.py hash check.
    risk_bytes = (REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()
    risk_sha = hashlib.sha256(risk_bytes).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256

    # AST isolation check: evals/jev_decision_cards.py imports zero trading/broker/network/L8 libs.
    mod_path = REPO_ROOT / "evals" / "jev_decision_cards.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"), filename=str(mod_path))
    forbidden_roots = {
        "tier0_sota",
        "alpaca",
        "nautilus_trader",
        "dspy",
        "inspect_ai",
        "openai",
        "anthropic",
        "requests",
        "httpx",
        "aiohttp",
        "urllib",
        "http",
        "socket",
        "os",
    }
    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])
    assert not (imported_roots & forbidden_roots), sorted(imported_roots & forbidden_roots)

    # Zero integration into src/tier0_sota/ or L8 eval files.
    for rel in (
        "evals/tier0_inspect_eval.py",
        "evals/catalyst_research_eval.py",
        "evals/dspy_self_reflect.py",
    ):
        assert "jev_decision_cards" not in (REPO_ROOT / rel).read_text(encoding="utf-8")
    for py_file in (REPO_ROOT / "src" / "tier0_sota").rglob("*.py"):
        assert "jev_decision_cards" not in py_file.read_text(encoding="utf-8")


def test_r3_backend_callback_isolation_zero_one_multiple_future_and_causal_controls() -> None:
    """R3 P1-1: backend callbacks never see future-only audit attributes across 0/1/N future."""

    def stamp(minute: int) -> datetime:
        return datetime(2026, 8, 18, 14, minute, tzinfo=UTC)

    cutoff = stamp(30)
    past = _fictional_record(
        record_id="FICT-R3-PAST",
        source_as_of_utc=stamp(0),
        actual_availability_utc=stamp(5),
        signal_stance="veto_risk",
        confidence_weight=Decimal("0.85"),
    )
    in_window = _fictional_record(
        record_id="FICT-R3-IN-WINDOW",
        source_as_of_utc=stamp(15),
        actual_availability_utc=stamp(20),
        signal_stance="clear_pass",
        confidence_weight=Decimal("0.75"),
    )
    at_cutoff = _fictional_record(
        record_id="FICT-R3-AT-CUTOFF",
        source_as_of_utc=stamp(25),
        actual_availability_utc=cutoff,
        signal_stance="downsize_risk",
        confidence_weight=Decimal("0.80"),
    )
    future_1 = _fictional_record(
        record_id="FICT-R3-FUT-1",
        source_as_of_utc=stamp(31),
        actual_availability_utc=stamp(45),
        signal_stance="veto_risk",
        confidence_weight=Decimal("0.95"),
    )
    future_2 = _fictional_record(
        record_id="FICT-R3-FUT-2",
        source_as_of_utc=stamp(35),
        actual_availability_utc=stamp(50),
        signal_stance="clear_pass",
        confidence_weight=Decimal("0.90"),
    )
    future_3 = _fictional_record(
        record_id="FICT-R3-FUT-3",
        source_as_of_utc=stamp(40),
        actual_availability_utc=stamp(55),
        signal_stance="downsize_risk",
        confidence_weight=Decimal("0.88"),
    )

    def _make_card(records: tuple[FictionalSourceRecord, ...]) -> DecisionCard:
        return build_decision_card(
            case_id="FICT-R3-CALLBACK",
            source_identity="fictional-atelier-filings",
            source_version="2026.08-synth-v1",
            source_as_of_utc=stamp(0),
            actual_availability_utc=stamp(5),
            observation_cutoff_utc=cutoff,
            question="Does fictional pre-cutoff evidence support advisory veto?",
            choices=_BASE_CHOICES,
            records=records,
        )

    auth = SourceAuthorization(
        authorization_id="AUTH-R3-CALLBACK",
        authorized_by="offline-r3-harness",
        allowed_sources=("fictional-atelier-filings",),
    )
    policy = _prospective_fresh_policy(max_source_age_seconds=3_600)

    class _ObserveCallback:
        def __init__(self, inner: Any) -> None:
            self._inner = inner
            self.descriptor = inner.descriptor
            self.observed_views: list[SolverDecisionCardView] = []
            self.audit_probes: list[dict[str, Any]] = []

        def evaluate(self, card: SolverDecisionCardView) -> TypedProbabilityResult:
            assert isinstance(card, SolverDecisionCardView)
            self.observed_views.append(card)
            self.audit_probes.append(
                {
                    "audit_evidence_regime": getattr(card, "audit_evidence_regime", None),
                    "withheld_future_record_count": getattr(
                        card, "withheld_future_record_count", None
                    ),
                    "withheld_future_reason": getattr(card, "withheld_future_reason", None),
                    "withheld_future_record_digests": getattr(
                        card, "withheld_future_record_digests", None
                    ),
                    "audit_envelope_hash": getattr(card, "audit_envelope_hash", None),
                    "actual_availability_utc": getattr(card, "actual_availability_utc", None),
                }
            )
            return self._inner.evaluate(card)

    stock_backends: tuple[Any, ...] = (
        OfflineTypeSafeJevBackend(),
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai", provider="openai", provider_model="gpt-4o-mini"
        ),
        OfflineOpenAIDecisionsBackend(),
    )

    # Check both without visible past (abstention) and with visible past (non-abstention)
    # across 0, 1, and 3 future records, plus genuine in-window (14:20) and at-cutoff (14:30).
    for base_records in ((), (past,)):
        card_0 = _make_card(base_records)
        card_1 = _make_card((*base_records, future_1))
        card_3 = _make_card((*base_records, future_1, future_2, future_3))
        card_in_window = _make_card((*base_records, in_window))
        card_at_cutoff = _make_card((*base_records, at_cutoff))

        assert card_0.withheld_future_record_count == 0
        assert card_1.withheld_future_record_count == 1
        assert card_3.withheld_future_record_count == 3

        for inner in stock_backends:
            snapshots: list[dict[str, Any]] = []
            for variant in (card_0, card_1, card_3):
                observer = _ObserveCallback(inner)
                batch = evaluate_decision_card_batch(
                    ProspectiveSolverBatchInput(
                        batch_id="BATCH-R3-CALLBACK",
                        corpus_version="fictional-corpus-0.1.0",
                        evaluator_version="jev-eval-0.1.0",
                        source_authorization=auth,
                        freshness_policy=policy,
                        observation_cutoff_utc=cutoff,
                        cards=(variant,),
                    ),
                    backend=observer,
                    frozen_at_utc=cutoff,
                )
                assert len(observer.audit_probes) == 1
                assert all(v is None for v in observer.audit_probes[0].values())
                view = observer.observed_views[0]
                pred = batch.predictions[0]
                snapshots.append(
                    {
                        "view_json": view.canonical_json(),
                        "state_json": view.feature_state_canonical_json,
                        "state_hash": view.feature_state_hash,
                        "tokens": view.measured_feature_state_tokens,
                        "decision": pred.selected_choice,
                        "abstain_prob": pred.probabilities[ABSTAIN_CHOICE],
                        "batch_bytes": batch.payload_bytes,
                        "batch_sha": batch.payload_sha256,
                    }
                )
            assert snapshots[0] == snapshots[1] == snapshots[2]

            # Genuine positive controls: in-window (14:20) and at-cutoff (14:30) MUST change
            # callback input, serialized bytes, hash, tokens, decision/prob, and frozen batch.
            for causal_card in (card_in_window, card_at_cutoff):
                obs_pos = _ObserveCallback(inner)
                pos_batch = evaluate_decision_card_batch(
                    ProspectiveSolverBatchInput(
                        batch_id="BATCH-R3-CALLBACK",
                        corpus_version="fictional-corpus-0.1.0",
                        evaluator_version="jev-eval-0.1.0",
                        source_authorization=auth,
                        freshness_policy=policy,
                        observation_cutoff_utc=cutoff,
                        cards=(causal_card,),
                    ),
                    backend=obs_pos,
                    frozen_at_utc=cutoff,
                )
                assert all(v is None for v in obs_pos.audit_probes[0].values())
                pos_view = obs_pos.observed_views[0]
                pos_pred = pos_batch.predictions[0]
                assert pos_view.canonical_json() != snapshots[0]["view_json"]
                assert pos_view.feature_state_canonical_json != snapshots[0]["state_json"]
                assert pos_view.feature_state_hash != snapshots[0]["state_hash"]
                assert pos_view.measured_feature_state_tokens > snapshots[0]["tokens"]
                assert pos_pred.selected_choice != snapshots[0]["decision"]
                assert pos_pred.probabilities[ABSTAIN_CHOICE] != snapshots[0]["abstain_prob"]
                assert pos_batch.payload_bytes != snapshots[0]["batch_bytes"]
                assert pos_batch.payload_sha256 != snapshots[0]["batch_sha"]


def test_r3_prospective_scorer_required_source_timestamps_and_abstention_freshness() -> None:
    """R3 P2-4: prospective scorer verifies bound required-source timestamps on abstentions too."""

    def stamp(hour: int, minute: int, second: int = 0) -> datetime:
        return datetime(2026, 8, 18, hour, minute, second, tzinfo=UTC)

    cutoff = stamp(14, 30)
    fit_cutoff = stamp(15, 0)
    auth = SourceAuthorization(
        authorization_id="AUTH-R3-FRESH",
        authorized_by="offline-r3-harness",
        allowed_sources=("fictional-atelier-filings",),
    )
    fresh_policy = _prospective_fresh_policy(max_source_age_seconds=3_600)
    late_rec = _fictional_record(
        record_id="FICT-R3-LATE",
        source_as_of_utc=stamp(14, 31),
        actual_availability_utc=stamp(14, 45),
        signal_stance="veto_risk",
        confidence_weight=Decimal("0.95"),
    )

    # 1. 14:45 source at 14:30 cutoff with null admitted availability MUST be refused everywhere
    # under prospective_fresh (card freshness, solver batch, FrozenPredictionBatch, and scorer).
    post_cutoff_card = build_decision_card(
        case_id="FICT-R3-1445",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=stamp(14, 0),
        actual_availability_utc=stamp(14, 45),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does 14:45 source certify prospective freshness at 14:30 cutoff?",
        choices=_BASE_CHOICES,
        records=(late_rec,),
    )
    with pytest.raises(FreshnessPolicyError, match="exceeds observation_cutoff_utc"):
        evaluate_card_freshness(post_cutoff_card, fresh_policy)
    with pytest.raises(
        (FreshnessPolicyError, ValidationError), match="exceeds observation_cutoff_utc"
    ):
        ProspectiveSolverBatchInput(
            batch_id="BATCH-R3-1445",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=fresh_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(post_cutoff_card,),
        )

    # 2. Available abstention (14:05) and at-cutoff abstention (14:30) pass with independently
    # bound timestamps, and scorer rejects mismatched required-source timestamps.
    avail_1405_no_rec = build_decision_card(
        case_id="FICT-R3-ABSTAIN",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=stamp(14, 0),
        actual_availability_utc=stamp(14, 5),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does available pre-cutoff abstention certify prospective freshness?",
        choices=_BASE_CHOICES,
        records=(),
    )
    avail_1405_late = build_decision_card(
        case_id="FICT-R3-ABSTAIN",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=stamp(14, 0),
        actual_availability_utc=stamp(14, 5),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does available pre-cutoff abstention certify prospective freshness?",
        choices=_BASE_CHOICES,
        records=(late_rec,),
    )
    avail_1430_late = build_decision_card(
        case_id="FICT-R3-ABSTAIN",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=stamp(14, 0),
        actual_availability_utc=cutoff,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Does available pre-cutoff abstention certify prospective freshness?",
        choices=_BASE_CHOICES,
        records=(late_rec,),
    )
    batch_1405_a = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-R3-ABSTAIN",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=fresh_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(avail_1405_no_rec,),
        ),
        frozen_at_utc=cutoff,
    )
    batch_1405_b = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-R3-ABSTAIN",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=fresh_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(avail_1405_late,),
        ),
        frozen_at_utc=cutoff,
    )
    batch_1430 = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-R3-ABSTAIN",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=fresh_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(avail_1430_late,),
        ),
        frozen_at_utc=cutoff,
    )
    assert batch_1405_a.payload_sha256 == batch_1405_b.payload_sha256
    assert batch_1405_a.max_admitted_availability_utc == stamp(14, 5)
    assert batch_1430.max_admitted_availability_utc == cutoff

    bound_exp_1405 = SyntheticScorerExpectationSet(
        batch_id="BATCH-R3-ABSTAIN",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-R3-FRESH",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="prospective_fresh",
        expected_freshness_policy_receipt_sha256=fresh_policy.receipt_sha256(),
        expected_payload_sha256=batch_1405_b.payload_sha256,
        expected_oldest_required_source_as_of_utc=stamp(14, 0),
        expected_max_admitted_availability_utc=stamp(14, 5),
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-R3-ABSTAIN",
                expected_choice="cannot_tell",
                expected_advisory_action="downsize",
                expected_required_source_as_of_utc=stamp(14, 0),
                expected_max_admitted_availability_utc=stamp(14, 5),
            ),
        ),
    )
    report_1405 = score_frozen_prediction_batch(batch_1405_b, bound_exp_1405)
    assert report_1405.prospective_freshness_verified is True
    assert report_1405.abstention_count == 1

    # Scorer rejects mismatched independently bound timestamps.
    wrong_avail_exp = bound_exp_1405.model_copy(
        update={"expected_max_admitted_availability_utc": stamp(14, 10)}
    )
    with pytest.raises(FreshnessPolicyError, match="max_admitted_availability_utc mismatch"):
        score_frozen_prediction_batch(batch_1405_b, wrong_avail_exp)

    wrong_case_as_of_exp = bound_exp_1405.model_copy(
        update={
            "expectations": (
                SyntheticScorerExpectation(
                    case_id="FICT-R3-ABSTAIN",
                    expected_choice="cannot_tell",
                    expected_advisory_action="downsize",
                    expected_required_source_as_of_utc=stamp(14, 1),
                    expected_max_admitted_availability_utc=stamp(14, 5),
                ),
            )
        }
    )
    with pytest.raises(FreshnessPolicyError, match="oldest_required_source_as_of_utc mismatch"):
        score_frozen_prediction_batch(batch_1405_b, wrong_case_as_of_exp)

    # 3. Missing timestamps or null max_admitted_availability_utc on crafted prospective batch
    # MUST be refused by verify_integrity and score_frozen_prediction_batch.
    crafted_null_doc = json.loads(batch_1405_b.payload_bytes.decode("utf-8"))
    crafted_null_doc["max_admitted_availability_utc"] = None
    crafted_null_doc["required_source_timestamps"][0]["max_admitted_availability_utc"] = None
    crafted_null_bytes = canonical_serialize(crafted_null_doc).encode("utf-8")
    crafted_null_sha = hashlib.sha256(crafted_null_bytes).hexdigest()
    crafted_null_batch = batch_1405_b.model_copy(
        update={
            "max_admitted_availability_utc": None,
            "required_source_timestamps": (
                CaseRequiredSourceTimestamps(
                    case_id="FICT-R3-ABSTAIN",
                    oldest_required_source_as_of_utc=stamp(14, 0),
                    max_admitted_availability_utc=None,
                ),
            ),
            "payload_bytes": crafted_null_bytes,
            "payload_sha256": crafted_null_sha,
        }
    )
    crafted_exp = SyntheticScorerExpectationSet(
        batch_id="BATCH-R3-ABSTAIN",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-R3-FRESH",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="prospective_fresh",
        expected_freshness_policy_receipt_sha256=fresh_policy.receipt_sha256(),
        expected_payload_sha256=crafted_null_sha,
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-R3-ABSTAIN",
                expected_choice="cannot_tell",
                expected_advisory_action="downsize",
            ),
        ),
    )
    with pytest.raises(FreshnessPolicyError, match="null max_admitted_availability_utc"):
        score_frozen_prediction_batch(crafted_null_batch, crafted_exp)

    missing_ts_doc = json.loads(batch_1405_b.payload_bytes.decode("utf-8"))
    del missing_ts_doc["required_source_timestamps"]
    missing_ts_bytes = canonical_serialize(missing_ts_doc).encode("utf-8")
    missing_ts_sha = hashlib.sha256(missing_ts_bytes).hexdigest()
    missing_ts_batch = batch_1405_b.model_copy(
        update={
            "payload_bytes": missing_ts_bytes,
            "payload_sha256": missing_ts_sha,
        }
    )
    with pytest.raises(FrozenBatchIntegrityError, match="required_source_timestamps"):
        score_frozen_prediction_batch(
            missing_ts_batch,
            crafted_exp.model_copy(update={"expected_payload_sha256": missing_ts_sha}),
        )

    # 4. Missing/mismatched predeclared policy, stale-under-new-freeze, inclusive max age,
    # and explicitly declared historical replay with PIT/FIT seals.
    with pytest.raises(FreshnessPolicyError, match="FreshnessPolicy is required"):
        evaluate_card_freshness(avail_1405_no_rec, cast(Any, None))
    mismatched_policy = _prospective_fresh_policy(
        max_source_age_seconds=1_800, policy_id="POL-R3-OTHER"
    )
    with pytest.raises(FreshnessPolicyError, match="freshness_policy_receipt_sha256 mismatch"):
        score_frozen_prediction_batch(
            batch_1405_b,
            bound_exp_1405.model_copy(
                update={
                    "expected_freshness_policy_receipt_sha256": mismatched_policy.receipt_sha256()
                }
            ),
        )

    # Inclusive max age: exact 3600s passes; 3601s fails even under newer freeze (14:45).
    exact_age_card = build_decision_card(
        case_id="FICT-R3-EXACT-AGE",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=stamp(13, 30, 0),
        actual_availability_utc=stamp(14, 5, 0),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Exact inclusive max age boundary check?",
        choices=_BASE_CHOICES,
        records=(),
    )
    exact_age_batch = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-R3-EXACT-AGE",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=fresh_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(exact_age_card,),
        ),
        frozen_at_utc=stamp(14, 45),
    )
    assert exact_age_batch.oldest_required_source_as_of_utc == stamp(13, 30, 0)

    stale_card = build_decision_card(
        case_id="FICT-R3-STALE-1S",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=stamp(13, 29, 59),
        actual_availability_utc=stamp(14, 29, 0),
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        question="Stale by 1 second under newer freeze check?",
        choices=_BASE_CHOICES,
        records=(),
    )
    with pytest.raises(FreshnessPolicyError, match="exceeds registered maximum 3600s"):
        evaluate_card_freshness(stale_card, fresh_policy)

    # Explicitly declared historical replay passes with PIT/FIT seals & verified=False.
    replay_policy = _historical_replay_policy()
    replay_batch = evaluate_decision_card_batch(
        ProspectiveSolverBatchInput(
            batch_id="BATCH-R3-REPLAY",
            corpus_version="fictional-corpus-0.1.0",
            evaluator_version="jev-eval-0.1.0",
            source_authorization=auth,
            freshness_policy=replay_policy,
            observation_cutoff_utc=cutoff,
            fit_cutoff_utc=fit_cutoff,
            cards=(stale_card, post_cutoff_card),
        ),
        frozen_at_utc=cutoff,
    )
    replay_exp = SyntheticScorerExpectationSet(
        batch_id="BATCH-R3-REPLAY",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-R3-FRESH",
        observation_cutoff_utc=cutoff,
        expected_freshness_mode="historical_offline_replay",
        expected_freshness_policy_receipt_sha256=replay_policy.receipt_sha256(),
        expected_payload_sha256=replay_batch.payload_sha256,
        expectations=(
            SyntheticScorerExpectation(
                case_id="FICT-R3-1445",
                expected_choice="cannot_tell",
                expected_advisory_action="downsize",
            ),
            SyntheticScorerExpectation(
                case_id="FICT-R3-STALE-1S",
                expected_choice="cannot_tell",
                expected_advisory_action="downsize",
            ),
        ),
    )
    replay_report = score_frozen_prediction_batch(replay_batch, replay_exp)
    assert replay_report.prospective_freshness_verified is False
    # Historical replay still enforces FIT seal.
    with pytest.raises(SealedHoldoutViolationError, match="stricter FIT cutoff"):
        evaluate_decision_card_batch(
            ProspectiveSolverBatchInput(
                batch_id="BATCH-R3-REPLAY-FIT",
                corpus_version="fictional-corpus-0.1.0",
                evaluator_version="jev-eval-0.1.0",
                source_authorization=auth,
                freshness_policy=replay_policy,
                observation_cutoff_utc=cutoff,
                fit_cutoff_utc=fit_cutoff,
                cards=(stale_card,),
            ),
            frozen_at_utc=stamp(15, 1),
        )


def test_r3_role_appropriate_returned_ids_and_malformed_backend_results() -> None:
    """R3 P2-1/P2-5: enforce role-bound returned IDs across all 3 adapters and typed errors."""
    cutoff = datetime(2026, 8, 18, 14, 30, tzinfo=UTC)
    card = build_decision_card(
        case_id="FICT-R3-ROLES",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Does fictional credit memo support veto?",
        choices=_BASE_CHOICES,
        records=(
            _fictional_record(
                record_id="FICT-R3-ROLE-REC",
                source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
                actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
                signal_stance="veto_risk",
            ),
        ),
    )

    # Valid distinct versioned returned IDs across all 3 real adapter boundaries.
    ts_ok = OfflineTypeSafeJevBackend(
        requested_model="jev-1.14.0",
        returned_model="fictional-fixture:typesafe-sdk:jev-1.14.0-r2",
    )
    s1_ok = OfflineSystemOneAdapterBackend(
        adapter_extra="anthropic",
        provider="anthropic",
        provider_model="claude-3-5-sonnet",
        returned_model="fictional-fixture:system-one:anthropic:claude-3-5-sonnet-20260818",
    )
    oa_ok = OfflineOpenAIDecisionsBackend(
        requested_model="openai-decisions-prospective-v1",
        returned_model="fictional-fixture:openai-decisions:openai-decisions-prospective-v1-r2",
    )
    for backend in (ts_ok, s1_ok, oa_ok):
        res = evaluate_decision_card(card, backend=backend)
        assert res.requested_model != res.returned_model
        assert res.returned_model_is_fictional_fixture is True

    # Cross-role, provider-mismatch, and Jev-alias returned IDs MUST be refused.
    with pytest.raises(
        DecisionCardError, match="must start with 'fictional-fixture:typesafe-sdk:'"
    ):
        OfflineTypeSafeJevBackend(returned_model="fictional-fixture:system-one:openai:gpt-4o-mini")
    with pytest.raises(DecisionCardError, match="hosted Jev model identifier"):
        OfflineTypeSafeJevBackend(returned_model="fictional-fixture:typesafe-sdk:gpt-4o-mini")
    with pytest.raises(DecisionCardError, match="must start with 'fictional-fixture:system-one:'"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            provider="openai",
            provider_model="gpt-4o-mini",
            returned_model="fictional-fixture:typesafe-sdk:jev-1.14.0",
        )
    with pytest.raises(DecisionCardError, match="mismatches backend provider"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="anthropic",
            provider="anthropic",
            provider_model="claude-3-5-sonnet",
            returned_model="fictional-fixture:system-one:openai:gpt-4o-mini",
        )
    with pytest.raises(DecisionCardError, match="distinct from hosted Jev"):
        OfflineSystemOneAdapterBackend(
            adapter_extra="openai",
            provider="openai",
            provider_model="gpt-4o-mini",
            returned_model="fictional-fixture:system-one:openai:jev-1.14.0",
        )
    with pytest.raises(
        DecisionCardError, match="must start with 'fictional-fixture:openai-decisions:'"
    ):
        OfflineOpenAIDecisionsBackend(returned_model="fictional-fixture:typesafe-sdk:jev-1.14.0")
    with pytest.raises(DecisionCardError, match="distinct from hosted Jev"):
        OfflineOpenAIDecisionsBackend(
            returned_model="fictional-fixture:openai-decisions:jev-1.14.0"
        )
    with pytest.raises((DecisionCardError, ValidationError), match="distinct from hosted Jev"):
        OfflineOpenAIDecisionsBackend(requested_model="jev-1.14.0")

    # Malformed backend objects/results MUST raise declared DecisionCardError.
    class _DictBackend:
        descriptor = OfflineTypeSafeJevBackend().descriptor

        def evaluate(self, card: SolverDecisionCardView) -> Any:
            del card
            return {"selected_choice": "veto"}

    class _NoEvalBackend:
        descriptor = OfflineTypeSafeJevBackend().descriptor
        evaluate = "not-callable"

    class _BadDescriptorBackend:
        descriptor = "not-a-descriptor"

        def evaluate(self, card: SolverDecisionCardView) -> Any:
            del card
            return None

    for malformed in (_DictBackend(), _NoEvalBackend(), _BadDescriptorBackend()):
        with pytest.raises(DecisionCardError):
            evaluate_decision_card(card, backend=cast(Any, malformed))


def test_r3_audit_count_provenance_reconciliation_on_audit_side() -> None:
    """R3 P2-3: audit-side withheld count must reconcile with provenance digests and envelope."""
    cutoff = datetime(2026, 8, 18, 14, 30, tzinfo=UTC)
    late_1 = _fictional_record(
        record_id="FICT-R3-AUD-1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 31, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 45, tzinfo=UTC),
        signal_stance="veto_risk",
    )
    late_2 = _fictional_record(
        record_id="FICT-R3-AUD-2",
        source_as_of_utc=datetime(2026, 8, 18, 14, 35, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 50, tzinfo=UTC),
        signal_stance="clear_pass",
    )
    card_1 = build_decision_card(
        case_id="FICT-R3-AUDIT",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Does fictional audit envelope reconcile withheld count?",
        choices=_BASE_CHOICES,
        records=(late_1,),
    )
    card_2 = build_decision_card(
        case_id="FICT-R3-AUDIT",
        source_identity="fictional-atelier-filings",
        source_version="2026.08-synth-v1",
        source_as_of_utc=datetime(2026, 8, 18, 14, 0, tzinfo=UTC),
        actual_availability_utc=datetime(2026, 8, 18, 14, 5, tzinfo=UTC),
        observation_cutoff_utc=cutoff,
        question="Does fictional audit envelope reconcile withheld count?",
        choices=_BASE_CHOICES,
        records=(late_2, late_1),
    )

    assert card_1.withheld_future_record_count == 1
    assert len(card_1.withheld_future_record_digests) == 1
    assert card_2.withheld_future_record_count == 2
    assert len(card_2.withheld_future_record_digests) == 2
    assert card_1.audit_envelope_hash != card_2.audit_envelope_hash
    # Solver view remains strictly identical and exposes zero audit provenance fields.
    assert card_1.to_solver_view().canonical_json() == card_2.to_solver_view().canonical_json()
    assert not hasattr(card_1.to_solver_view(), "withheld_future_record_digests")
    assert not hasattr(card_1.to_solver_view(), "audit_envelope_hash")

    # Exact count (1) passes round-trip validation; tampered count (9) fails closed!
    roundtrip = DecisionCard.model_validate(card_1.model_dump())
    assert roundtrip.withheld_future_record_count == 1
    with pytest.raises(
        (DecisionCardError, ValidationError),
        match="does not reconcile with withheld_future_record_digests",
    ):
        DecisionCard.model_validate({**card_1.model_dump(), "withheld_future_record_count": 9})

    # Tampered audit_envelope_hash or forged digests also fail closed.
    with pytest.raises((DecisionCardError, ValidationError), match="audit_envelope_hash mismatch"):
        DecisionCard.model_validate({**card_1.model_dump(), "audit_envelope_hash": "0" * 64})
    with pytest.raises((DecisionCardError, ValidationError), match="unique canonically sorted"):
        DecisionCard.model_validate(
            {
                **card_2.model_dump(),
                "withheld_future_record_digests": (
                    card_2.withheld_future_record_digests[1],
                    card_2.withheld_future_record_digests[0],
                ),
            }
        )
