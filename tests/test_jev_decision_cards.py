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
    ChoiceContractError,
    DecisionCard,
    DecisionCardError,
    FeatureStateTokenLimitError,
    FictionalSourceRecord,
    FrozenBatchIntegrityError,
    OfflineOpenAIDecisionsBackend,
    OfflineSystemOneAdapterBackend,
    OfflineTypeSafeJevBackend,
    ProspectiveSolverBatchInput,
    SealedHoldoutViolationError,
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
    ("abstention_case", "expected_regime", "expected_reason"),
    [
        ("absent", "absent", "absent_evidence"),
        ("conflicting", "conflicting", "conflicting_evidence"),
        ("future", "future_only", "future_evidence"),
    ],
)
def test_parameterized_abstention_for_absent_conflicting_and_future_evidence(
    abstention_case: str,
    expected_regime: str,
    expected_reason: str,
) -> None:
    """Abstain deterministically to `cannot_tell` for absent, conflicting, and future evidence."""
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

    assert card.evidence_regime == expected_regime
    if abstention_case == "future":
        assert card.withheld_future_record_count == 1
        assert card.admitted_record_ids == ()
        assert "UNOBSERVABLE_POST_CUTOFF_EVENT" not in card.feature_state_canonical_json
        assert "FICT-FUTURE-ONLY" not in card.feature_state_canonical_json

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
    with pytest.raises(ValidationError):
        ProspectiveSolverBatchInput.model_validate(
            {
                "batch_id": "BATCH-FICT-567",
                "corpus_version": "fictional-corpus-0.1.0",
                "evaluator_version": "jev-eval-0.1.0",
                "source_authorization": auth,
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
    assert decoded["observation_cutoff_utc"] == "2026-09-10T16:00:00Z"
    assert decoded["max_admitted_availability_utc"] == "2026-09-10T15:05:00Z"
    assert decoded["frozen_at_utc"] == "2026-09-10T16:00:00Z"
    assert decoded["fit_cutoff_utc"] == "2026-09-25T20:00:00Z"
    assert "expected_choice" not in pre_score_bytes.decode("utf-8")

    # Separate synthetic scorer expectations (fictional labels only).
    expectations = SyntheticScorerExpectationSet(
        batch_id="BATCH-FICT-567",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization_id="AUTH-SYNTH-567-V1",
        observation_cutoff_utc=cutoff,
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
    with pytest.raises(FrozenBatchIntegrityError, match="digest mismatch"):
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
    solver_input = ProspectiveSolverBatchInput(
        batch_id="BATCH-CHRONO-567",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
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

    # PASSING 5: Future-only abstention card freezes cleanly at 14:30 with zero future facts.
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
    future_batch_in = ProspectiveSolverBatchInput(
        batch_id="BATCH-CHRONO-FUTURE",
        corpus_version="fictional-corpus-0.1.0",
        evaluator_version="jev-eval-0.1.0",
        source_authorization=auth,
        observation_cutoff_utc=cutoff,
        fit_cutoff_utc=fit_cutoff,
        cards=(future_only_card,),
    )
    with pytest.raises(TimestampOrderingError, match="observation_cutoff_utc"):
        evaluate_decision_card_batch(
            future_batch_in,
            frozen_at_utc=datetime(2026, 8, 18, 14, 29, tzinfo=UTC),
        )
    future_frozen = evaluate_decision_card_batch(future_batch_in, frozen_at_utc=cutoff)
    assert future_frozen.max_admitted_availability_utc is None
    assert future_frozen.predictions[0].selected_choice == "cannot_tell"
    assert future_frozen.predictions[0].abstention_reason == "future_evidence"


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
