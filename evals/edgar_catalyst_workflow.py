"""SEC filing triage with Pydantic AI and DBOS, outside the trading loop.

The off-hot-path-llm group in pyproject.toml selects these libraries. See uv.lock for
the resolved pydantic-ai-slim, google-genai and dbos distributions.

- Zero imports of `tier0_sota.engine`, `tier0_sota.risk`, `alpaca`, or `ib_insync`.
- The local SQLite workflow sets `max_recovery_attempts=0` and disables DBOS retries
  on the preflight, submission and reporting steps. An interrupted external call
  still needs independent settlement evidence.
- The default provider is Google (the Gemini Developer API through Pydantic AI's native Google
  model). A funded Google run reserves its worst case in the monthly pool ledger
  (`evals.banked_api_pool_ledger`) before durable dispatch and settles it in the submission
  step at the cost the provider's usage gives, or at the reserved worst case when the
  usage is unknown, the request failed, or the response names another model or service tier.
  One request means one: a 402 or 429 is not retried at any layer, and the HTTP client refuses
  a second request, which is what stops the Google SDK from continuing a response.
- Deterministic `idempotency_digest_sha256` deduplication register prevents double-submission.
- Enforces Item #111 PIT/holdout seal (`FIT <= 2026-10-01`, Oct 2-15 unconditionally sealed)
  via `evals.pit_seal` and exact Decimal daily USD budget gating via `evals.decimal_meter`.
- Emits real OpenTelemetry `gen_ai.*` spans to `http://127.0.0.1:4318/v1/traces` with
  `x-mlflow-experiment-id` / `x-mlflow-run-id` headers, metrics to `:4318/v1/metrics`,
  and live MLflow `:15000` run records (fail-closed on `sqlite:`/`file:` URIs).
- Records the prefix digest, cache-token counts, single-shot cache exemption, pool label and
  the true source of the pool headroom in MLflow and the native receipt, and publishes the
  versioned GenAI meter receipt the paper-farm performance tick reads.
- All outputs are frozen Pydantic v2 `CatalystTriageBrief` (`advisory_only=True`,
  `order_eligible=False`, `broker_eligible=False`, `live_risk_mutation_allowed=False`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import urllib.parse
import uuid
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, is_dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Literal, cast

from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader, PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, "") and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evals.advisory_contract import (  # noqa: E402
    AdvisoryDirective,
    CatalystTriageBrief,
    canonical_serialize,
    canonical_sha256,
)
from evals.banked_api_pool_ledger import (  # noqa: E402
    USAGE_SOURCE_PROVIDER,
    USAGE_SOURCE_WORST_CASE,
    PoolLedger,
    PoolLedgerCapExceededError,
    Reservation,
    UsageSource,
    compute_pool_rotation_telemetry,
    resolve_pool_ledger_dir,
    resolve_pool_monthly_cap_usd,
)
from evals.decimal_meter import (  # noqa: E402
    _GOOGLE_EMBEDDING_MODEL,
    GOOGLE_IMPLICIT_CACHE,
    OPENAI_ASTRA_MODEL,
    TELEMETRY_FAILED_STATUS,
    DailyBudgetExceededError,
    GenAiProvider,
    PromptCacheTelemetry,
    _assert_projected_spend_within_budget,
    _normalize_model_id,
    _validate_required_daily_budget_usd,
    build_failed_telemetry_observability,
    canonicalize_genai_model_label,
    compute_prefix_digest_sha256,
    compute_prompt_cache_telemetry,
    count_tokens_o200k,
    flush_mlflow_trace_logging,
    google_reservation_pricing_as_of,
    is_single_shot_cache_exempt,
    project_google_worst_case_usd,
    resolve_banked_api_pool_balance,
    resolve_banked_api_transport,
    resolve_google_api_key,
    resolve_google_lowest_thinking_level,
    resolve_google_output_bound_tokens,
    resolve_model_pricing,
)
from evals.genai_meter_receipt import (  # noqa: E402
    genai_otel_attributes,
    publish_genai_meter_observation,
    require_genai_meter_receipt_dir,
    resolve_genai_meter_receipt_dir,
)
from evals.pit_seal import (  # noqa: E402
    FIT_END_DATE,
    PreWallViolationError,
    anonymize_pit_text,
    assert_no_sealed_holdout_evidence,
    assert_pit_holdout_seal,
    derive_issuer_alias,
)
from evals.prompt_cache_bank import (  # noqa: E402
    SecFilingDigest,
    _build_strict_async_sdk_http_client,
)

DEFAULT_MODEL_ID: str = "claude-opus-5-5"
# Frontier fast-tier Google default when TIER0_EDGAR_CATALYST_MODEL is unset;
# systemd timers set TIER0_EDGAR_CATALYST_MODEL=gemini-4-neon for quality-first $200/mo pools.
DEFAULT_GOOGLE_MODEL_ID: str = "gemini-4-hydrogen"
FRONTIER_GOOGLE_MODEL_ID: str = "gemini-4-neon"
EDGAR_CATALYST_MODEL_ENV: str = "TIER0_EDGAR_CATALYST_MODEL"
DEFAULT_MLFLOW_URI: str = "http://127.0.0.1:15000"
DEFAULT_OTEL_TRACES_URL: str = "http://127.0.0.1:4318/v1/traces"
DEFAULT_OTEL_METRICS_URL: str = "http://127.0.0.1:4318/v1/metrics"
DEFAULT_EXPERIMENT_NAME: str = "noesis-edgar-catalyst-workflow"
FRAMEWORK_LABEL: str = "pydantic_ai_dbos"
POOL_FLOOR_USD: Decimal = Decimal("25.00")
POOL_LEDGER_JOB: str = "edgar_catalyst"
DEFAULT_GOOGLE_API_BASE: str = "https://generativelanguage.googleapis.com"
# Bytes allowed for everything in the request body that is not prompt text: the JSON structure,
# the generation settings and the role markers. The HTTP client refuses a body above the bound
# the reserve was priced on, so this allowance can only cost a refusal, never an unpriced token.
GOOGLE_REQUEST_ENVELOPE_BYTES: int = 1024
STOPPED_STATUS_PREFIX: str = "STOPPED_"
DEFAULT_DEDUP_RECEIPT_MAX_AGE_SECONDS: int = 24 * 60 * 60
DEDUP_RECEIPT_MAX_FUTURE_SKEW_SECONDS: int = 5 * 60
# Conservative boundary-straddle window for pre-call Google worst-case reservations
# (matches systemd TimeoutStartSec=300 and clock-skew tolerance).
EDGAR_RESERVATION_BOUNDARY_MARGIN_SECONDS: float = 300.0
SUPPORTED_EDGAR_RECEIPT_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        "tier0.edgar-catalyst-workflow.v1",
        "tier0.edgar-catalyst-workflow.v2",
        "tier0.edgar-catalyst-receipt.v1",
    }
)
_SUPPORTED_GENAI_PROVIDERS: frozenset[str] = frozenset({"anthropic", "openai", "google"})
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_IDEMPOTENCY_SCHEMA_COLUMNS: tuple[tuple[str, str, int], ...] = (
    ("idempotency_digest_sha256", "TEXT", 1),
    ("status", "TEXT", 0),
    ("receipt_json", "TEXT", 0),
    ("updated_at_utc", "TEXT", 0),
)


class PaidRequestLimitError(RuntimeError):
    """The HTTP client was asked to send a request its single reserve does not cover.

    `reason` says which limit: a second request, or a body larger than the priced bound.
    """

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class PaidCallStoppedError(RuntimeError):
    """A funded call failed. Its reserve is settled at the worst case and nothing is retried."""

    def __init__(self, message: str, *, stop_reason: str, http_status: int | None) -> None:
        super().__init__(message)
        self.stop_reason = stop_reason
        self.http_status = http_status


def resolve_live_mlflow_tracking_uri(uri: str | None = None) -> str:
    """Resolve and validate live HTTP(S) MLflow tracking URI; fail closed on sqlite:/file:."""
    candidate = (uri if uri is not None else os.environ.get("MLFLOW_TRACKING_URI", "")).strip()
    if not candidate:
        candidate = DEFAULT_MLFLOW_URI
    parsed = urllib.parse.urlsplit(candidate)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(
            f"Live MLflow tracking URI must be http(s):// (got {candidate!r}); "
            "sqlite:/file: split-brain URIs are prohibited"
        )
    return candidate.rstrip("/")


def _stable_filing_id(filing_id: str) -> str:
    """Remove only the 12-hex nonce previously appended by the weekday service."""
    if not isinstance(filing_id, str):
        raise ValueError("A stable filing_id is required")
    stable = re.sub(r"-run-[0-9a-f]{12}$", "", filing_id.strip()).strip()
    if not stable:
        raise ValueError("A stable filing_id is required")
    return stable


def compute_v2_filing_idempotency_digest(filing_id: str) -> str:
    """Canonical v2 idempotency digest derived solely from the normalized filing_id."""
    return canonical_sha256(
        {
            "schema": "tier0.edgar-catalyst-idempotency.v2",
            "filing_id": _stable_filing_id(filing_id),
        }
    )


def compute_filing_idempotency_digest(
    digest: SecFilingDigest,
    *,
    provider: GenAiProvider,
    model: str,
    allow_postwall_live: bool = False,
) -> str:
    """One DBOS workflow per accession, even across model changes or refreshed excerpts.

    The provider and model arguments remain for callers of the original public interface.
    """
    assert_pit_holdout_seal(digest.filing_date, allow_postwall_live=allow_postwall_live)
    return compute_v2_filing_idempotency_digest(digest.filing_id)


def _legacy_invocation_digest(digest: SecFilingDigest, config: WorkflowRunConfig) -> str:
    """Read through to existing v1 records on the first run after an upgrade."""
    pit_date = assert_pit_holdout_seal(
        digest.filing_date, allow_postwall_live=config.allow_postwall_live
    )
    payload = {
        "schema": "tier0.edgar-catalyst-idempotency.v1",
        "filing_id": digest.filing_id,
        "ticker_alias": derive_issuer_alias(digest.ticker),
        "form_type": digest.form_type,
        "pit_date": pit_date.isoformat(),
        "excerpt_sha256": hashlib.sha256(digest.excerpt_text.encode("utf-8")).hexdigest(),
        "items": list(digest.items),
        "provider": config.provider,
        "model": config.model,
    }
    return canonical_sha256(payload)


def _format_utc_timestamp(moment: datetime) -> str:
    if not isinstance(moment, datetime) or moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError("timestamp must be a timezone-aware datetime")
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_aware_utc_timestamp(raw: Any, *, field_name: str = "updated_at_utc") -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError(f"Missing or invalid {field_name} in stored EDGAR receipt")
    text = raw.strip()
    iso = f"{text[:-1]}+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = datetime.fromisoformat(iso)
    except ValueError as exc:
        raise RuntimeError(
            f"Malformed {field_name} timestamp {raw!r} in stored EDGAR receipt"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RuntimeError(f"Naive {field_name} timestamp {raw!r} in stored EDGAR receipt")
    return parsed.astimezone(UTC)


def validate_edgar_reused_receipt_freshness(
    raw_updated_at: Any,
    *,
    now: datetime,
    max_age_seconds: int = DEFAULT_DEDUP_RECEIPT_MAX_AGE_SECONDS,
) -> datetime:
    """Fail closed unless a reused EDGAR record timestamp is well formed and fresh."""
    if (
        isinstance(max_age_seconds, bool)
        or not isinstance(max_age_seconds, int)
        or max_age_seconds <= 0
    ):
        raise ValueError(f"dedup_max_age_seconds must be a positive int, got {max_age_seconds!r}")
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be a timezone-aware datetime")
    parsed = _parse_aware_utc_timestamp(raw_updated_at, field_name="updated_at_utc")
    age_seconds = (now.astimezone(UTC) - parsed).total_seconds()
    if age_seconds > max_age_seconds:
        raise RuntimeError(
            f"Stale idempotency record ({age_seconds:.1f}s > {max_age_seconds}s max age); "
            "refusing to publish stale cached EDGAR success without retry"
        )
    if age_seconds < -DEDUP_RECEIPT_MAX_FUTURE_SKEW_SECONDS:
        raise RuntimeError(
            f"Future-skewed idempotency record timestamp {raw_updated_at!r} "
            f"(skew {-age_seconds:.1f}s > {DEDUP_RECEIPT_MAX_FUTURE_SKEW_SECONDS}s)"
        )
    return parsed


def validate_authenticated_brief(
    brief_raw: Any,
    *,
    allow_postwall_live: bool = False,
    expected_filing_id: str | None = None,
) -> CatalystTriageBrief:
    """Validate that a stored EDGAR brief is a complete, meaningful, advisory-only brief."""
    if not isinstance(brief_raw, Mapping) or not brief_raw:
        raise RuntimeError("Stored EDGAR receipt is missing a meaningful brief payload")
    try:
        brief = CatalystTriageBrief.model_validate(brief_raw)
    except Exception as exc:
        raise RuntimeError(f"Stored EDGAR brief failed contract validation: {exc}") from exc
    if not brief.cik.strip() or not brief.accession.strip() or not brief.rationale.strip():
        raise RuntimeError("Stored EDGAR brief contains blank required text fields")
    if not allow_postwall_live and brief.allow_postwall_live:
        raise RuntimeError("Stored post-wall EDGAR brief cannot be replayed into a pre-wall run")
    if expected_filing_id is not None:
        try:
            brief_stable = _stable_filing_id(brief.accession)
            expected_stable = _stable_filing_id(expected_filing_id)
        except ValueError as exc:
            raise RuntimeError(f"Stored EDGAR brief has invalid accession identity: {exc}") from exc
        if brief_stable != expected_stable:
            raise RuntimeError(
                f"Stored EDGAR brief accession mismatch: brief={brief.accession!r} "
                f"(stable={brief_stable!r}) != expected={expected_filing_id!r} "
                f"(stable={expected_stable!r})"
            )
    return brief


def _validate_fresh_brief_binding(
    brief_raw: Any,
    *,
    allow_postwall_live: bool,
    expected_filing_id: str,
) -> tuple[str | None, str | None]:
    """Validate a freshly produced brief against the requested filing without raising.

    Returns `(stop_flag, error_message)` where both are `None` iff valid. Uses explicit
    runtime checks (never `assert`) so behavior is identical under `python` and `python -O`.
    """
    try:
        validate_authenticated_brief(
            brief_raw,
            allow_postwall_live=allow_postwall_live,
            expected_filing_id=expected_filing_id,
        )
    except (RuntimeError, ValueError) as exc:
        err = str(exc)
        raw_acc = brief_raw.get("accession") if isinstance(brief_raw, Mapping) else None
        if "accession" in err.lower() or (isinstance(raw_acc, str) and not raw_acc.strip()):
            return "brief_filing_mismatch", err
        return "brief_authentication_failed", err
    return None, None


def validate_fresh_edgar_workflow_receipt(
    wf_receipt: Any,
    *,
    expected_filing_id: str,
    expected_idempotency_digest: str | None = None,
    expected_run_id: str | None = None,
    allow_postwall_live: bool = False,
) -> dict[str, Any]:
    """Fail-closed binding verification for a fresh (`deduplicated == False`) `OK` receipt.

    Enforces all four invariants via runtime `if`/`raise` checks (never `assert`):
      a. requested filing (`filing_id` matches normalized `expected_filing_id`);
      b. meaningful authenticated brief bound to `expected_filing_id`;
      c. expected v2 idempotency digest (and consistent `dbos_workflow_id` if present);
      d. current invocation (`run_id` is non-empty and matches `expected_run_id`).
    """
    if not isinstance(wf_receipt, Mapping):
        raise RuntimeError("Fresh EDGAR workflow receipt must be a mapping")
    dedup_raw = wf_receipt.get("deduplicated")
    if (
        wf_receipt.get("status") != "OK"
        or type(dedup_raw) is not bool
        or dedup_raw is not False
        or wf_receipt.get("advisory_only") is not True
        or wf_receipt.get("order_eligible") is not False
        or bool(wf_receipt.get("stop_flags"))
    ):
        raise RuntimeError(
            "Fresh EDGAR workflow receipt failed fail-closed contract checks: "
            f"status={wf_receipt.get('status')!r}, "
            f"deduplicated={dedup_raw!r}, "
            f"advisory_only={wf_receipt.get('advisory_only')!r}, "
            f"order_eligible={wf_receipt.get('order_eligible')!r}"
        )
    schema_version = wf_receipt.get("schema_version")
    if (
        not isinstance(schema_version, str)
        or schema_version not in SUPPORTED_EDGAR_RECEIPT_SCHEMA_VERSIONS
    ):
        raise RuntimeError(
            f"Fresh EDGAR receipt missing or unsupported schema_version: {schema_version!r}"
        )
    try:
        req_stable_id = _stable_filing_id(expected_filing_id)
    except ValueError as exc:
        raise RuntimeError(f"Invalid expected_filing_id for fresh EDGAR receipt: {exc}") from exc
    rec_filing_id = wf_receipt.get("filing_id")
    if not isinstance(rec_filing_id, str) or not rec_filing_id.strip():
        raise RuntimeError("Fresh EDGAR receipt missing valid filing_id")
    try:
        rec_stable_id = _stable_filing_id(rec_filing_id)
    except ValueError as exc:
        raise RuntimeError(f"Fresh EDGAR receipt has invalid filing_id: {exc}") from exc
    if rec_stable_id != req_stable_id or rec_filing_id.strip() != req_stable_id:
        raise RuntimeError(
            f"Fresh EDGAR receipt filing_id mismatch: {rec_filing_id!r} != {req_stable_id!r}"
        )
    validate_authenticated_brief(
        wf_receipt.get("brief"),
        allow_postwall_live=allow_postwall_live,
        expected_filing_id=req_stable_id,
    )
    resolved_expected_digest = (
        expected_idempotency_digest
        if expected_idempotency_digest is not None
        else compute_v2_filing_idempotency_digest(req_stable_id)
    )
    if not isinstance(resolved_expected_digest, str) or not _SHA256_HEX_RE.fullmatch(
        resolved_expected_digest
    ):
        raise RuntimeError(
            f"Invalid expected idempotency digest for fresh EDGAR receipt: "
            f"{resolved_expected_digest!r}"
        )
    rec_digest = wf_receipt.get("idempotency_digest_sha256")
    if not isinstance(rec_digest, str) or not _SHA256_HEX_RE.fullmatch(rec_digest):
        raise RuntimeError(
            f"Fresh EDGAR receipt missing valid idempotency_digest_sha256: {rec_digest!r}"
        )
    if rec_digest != resolved_expected_digest:
        raise RuntimeError(
            f"Fresh EDGAR receipt idempotency_digest_sha256 mismatch: "
            f"{rec_digest!r} != {resolved_expected_digest!r}"
        )
    dbos_wf_id = wf_receipt.get("dbos_workflow_id")
    if dbos_wf_id is not None and (not isinstance(dbos_wf_id, str) or dbos_wf_id != rec_digest):
        raise RuntimeError(
            f"Fresh EDGAR receipt conflicting dbos_workflow_id {dbos_wf_id!r} != {rec_digest!r}"
        )
    rec_run_id = wf_receipt.get("run_id")
    if not isinstance(rec_run_id, str) or not rec_run_id.strip():
        raise RuntimeError(f"Fresh EDGAR receipt missing valid run_id: {rec_run_id!r}")
    if expected_run_id is not None:
        if not isinstance(expected_run_id, str) or not expected_run_id.strip():
            raise RuntimeError(
                f"Invalid expected_run_id for fresh EDGAR receipt: {expected_run_id!r}"
            )
        if rec_run_id.strip() != expected_run_id.strip():
            raise RuntimeError(
                f"Fresh EDGAR receipt run_id mismatch: {rec_run_id!r} != {expected_run_id!r}"
            )
    return {
        "filing_id": rec_filing_id.strip(),
        "idempotency_digest_sha256": rec_digest,
        "run_id": rec_run_id.strip(),
    }


def _derive_expected_legacy_v1_digest(
    digest: SecFilingDigest,
    config: WorkflowRunConfig,
    *,
    record_filing_id: str,
    original: Mapping[str, Any],
) -> str:
    """Derive the genuine v1 idempotency digest from the stored legacy record and filing."""
    telemetry = original.get("telemetry")
    google_resp = original.get("google_response")

    tel_provider = telemetry.get("provider") if isinstance(telemetry, Mapping) else None
    tel_model = telemetry.get("model") if isinstance(telemetry, Mapping) else None
    google_req_model = (
        google_resp.get("requested_model") if isinstance(google_resp, Mapping) else None
    )

    if tel_provider is not None and (
        not isinstance(tel_provider, str) or tel_provider not in _SUPPORTED_GENAI_PROVIDERS
    ):
        raise RuntimeError(
            f"Invalid telemetry.provider {tel_provider!r} in stored legacy EDGAR receipt"
        )
    if tel_model is not None and (not isinstance(tel_model, str) or not tel_model.strip()):
        raise RuntimeError(f"Invalid telemetry.model {tel_model!r} in stored legacy EDGAR receipt")
    if google_req_model is not None and (
        not isinstance(google_req_model, str) or not google_req_model.strip()
    ):
        raise RuntimeError(
            f"Invalid google_response.requested_model {google_req_model!r} in stored legacy receipt"
        )

    if tel_provider is not None and tel_model is not None:
        if (
            tel_provider == "google"
            and google_req_model is not None
            and google_req_model.strip() != tel_model.strip()
        ):
            raise RuntimeError(
                "Conflicting model identity in stored legacy EDGAR receipt: "
                f"telemetry.model={tel_model!r} vs google_response.requested_model="
                f"{google_req_model!r}"
            )
        rec_provider = cast(GenAiProvider, tel_provider)
        rec_model = tel_model.strip()
    elif tel_provider is None and tel_model is None:
        if google_req_model is not None:
            rec_provider = "google"
            rec_model = google_req_model.strip()
        else:
            rec_provider = config.provider
            rec_model = config.model
    else:
        raise RuntimeError(
            "Incomplete telemetry provider/model identity in stored legacy EDGAR receipt"
        )

    return _legacy_invocation_digest(
        replace(digest, filing_id=record_filing_id),
        replace(config, provider=rec_provider, model=rec_model),
    )


def _edgar_request_window_seconds(config: WorkflowRunConfig) -> float:
    return max(float(config.timeout_seconds), EDGAR_RESERVATION_BOUNDARY_MARGIN_SECONDS)


def validate_original_edgar_settlement(original: Mapping[str, Any]) -> None:
    """Reconcile the original charge with measured usage or its full reservation."""
    run_id = original.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise RuntimeError("Missing funded EDGAR run_id")
    if original.get("offline", False) is not False:
        raise RuntimeError("Offline EDGAR cannot substantiate funded reuse")
    telemetry = original.get("telemetry")
    ledger = original.get("pool_ledger")
    if not isinstance(telemetry, Mapping) or not isinstance(ledger, Mapping):
        raise RuntimeError("Missing original EDGAR cost or settlement")
    cost = telemetry.get("estimated_total_cost_usd")
    google = original.get("google_response")
    if ledger.get("usage_source") == USAGE_SOURCE_WORST_CASE:
        if (
            cost is not None
            or telemetry.get("provider") != "google"
            or telemetry.get("usage_status") != "UNMEASURED"
            or telemetry.get("usage_measured") is not False
            or not isinstance(google, Mapping)
            or google.get("usage_known") is not False
            or ledger.get("reserved_worst_case_usd") != original.get("projected_worst_case_usd")
        ):
            raise RuntimeError("Unverified unmeasured EDGAR settlement")
        cost = ledger.get("reserved_worst_case_usd")
    elif (
        telemetry.get("usage_measured") is False
        or telemetry.get("usage_status") == "UNMEASURED"
        or (isinstance(google, Mapping) and google.get("usage_known") is False)
    ):
        raise RuntimeError("Unmeasured EDGAR usage requires a full reservation settlement")
    if (
        not isinstance(cost, str)
        or not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?", cost)
        or Decimal(cost) <= 0
    ):
        raise RuntimeError("Missing or invalid original EDGAR cost")
    if (
        ledger.get("settled_usd") != cost
        or type(original.get("request_count")) is not int
        or original["request_count"] != 1
    ):
        raise RuntimeError("Original EDGAR request or settlement mismatch")


def _authenticate_existing_record(
    existing: Mapping[str, Any],
    *,
    digest: SecFilingDigest,
    config: WorkflowRunConfig,
    expected_idem_digest: str,
    matched_via: Literal["direct", "legacy"],
    funded: bool,
    now: datetime,
) -> dict[str, Any]:
    """Authenticate an existing SQLite register row before relabeling or returning it.

    Never overwrites the stored `filing_id` or `idempotency_digest_sha256` with caller inputs.
    Rejects stale, empty, wrong, missing, unsafe, or conflicting records with RuntimeError so
    the caller performs no retry, no second reservation, and no charge.
    """
    db_status = existing.get("status")
    if db_status == "RESERVED":
        raise RuntimeError(
            f"Idempotency reservation already active for {expected_idem_digest}; "
            "reconcile provider history before retrying (zero double-submit policy)"
        )
    if db_status not in {"COMPLETED", "METER_FAILED"}:
        raise RuntimeError(
            f"Corrupt idempotency register status {db_status!r} for {expected_idem_digest}; "
            "refusing without retry"
        )
    row_digest = existing.get("idempotency_digest_sha256")
    if not isinstance(row_digest, str) or not _SHA256_HEX_RE.fullmatch(row_digest):
        raise RuntimeError(
            f"Invalid idempotency register primary key digest {row_digest!r}; "
            "refusing without retry"
        )
    if matched_via == "direct" and row_digest != expected_idem_digest:
        raise RuntimeError(
            f"Idempotency register key mismatch: row={row_digest!r} "
            f"!= expected={expected_idem_digest!r}"
        )
    row_updated_at = existing.get("updated_at_utc")
    _parse_aware_utc_timestamp(row_updated_at, field_name="updated_at_utc")

    original = existing.get("receipt")
    if not isinstance(original, Mapping):
        raise RuntimeError(
            f"Malformed idempotency receipt payload for {row_digest}; refusing without retry"
        )

    schema_version = original.get("schema_version")
    if (
        not isinstance(schema_version, str)
        or schema_version not in SUPPORTED_EDGAR_RECEIPT_SCHEMA_VERSIONS
    ):
        raise RuntimeError(
            f"Missing or unsupported schema_version {schema_version!r} in stored EDGAR receipt "
            f"for {row_digest}"
        )

    json_status = original.get("status")
    if not isinstance(json_status, str) or not json_status.strip():
        raise RuntimeError(f"Missing or invalid status in stored EDGAR receipt for {row_digest}")
    if db_status == "METER_FAILED":
        if json_status != "METER_FAILED":
            raise RuntimeError(
                f"Conflicting EDGAR register status: db={db_status!r} vs json={json_status!r}"
            )
    else:
        valid_completed_status = (
            json_status == "OK"
            or json_status == TELEMETRY_FAILED_STATUS
            or (
                json_status.startswith(STOPPED_STATUS_PREFIX)
                and len(json_status) > len(STOPPED_STATUS_PREFIX)
            )
        )
        if json_status == "METER_FAILED" or not valid_completed_status:
            raise RuntimeError(
                f"Conflicting or invalid completed EDGAR receipt status: db={db_status!r} "
                f"vs json={json_status!r}"
            )

    orig_digest = original.get("idempotency_digest_sha256")
    if orig_digest is not None:
        if not isinstance(orig_digest, str) or not _SHA256_HEX_RE.fullmatch(orig_digest):
            raise RuntimeError(
                f"Malformed idempotency_digest_sha256 in stored receipt {row_digest}"
            )
        if orig_digest != row_digest:
            raise RuntimeError(
                f"Idempotency digest conflict: row={row_digest!r} vs receipt={orig_digest!r}"
            )
    elif json_status == "OK":
        raise RuntimeError(
            f"Stored OK EDGAR receipt for {row_digest} is missing idempotency_digest_sha256"
        )
    record_digest = orig_digest if orig_digest is not None else row_digest

    dbos_wf_id = original.get("dbos_workflow_id")
    if dbos_wf_id is not None and (not isinstance(dbos_wf_id, str) or dbos_wf_id != record_digest):
        raise RuntimeError(
            f"Conflicting dbos_workflow_id {dbos_wf_id!r} vs idempotency digest {record_digest!r}"
        )

    brief_raw = original.get("brief")
    orig_filing_id = original.get("filing_id")
    if orig_filing_id is not None:
        if not isinstance(orig_filing_id, str) or not orig_filing_id.strip():
            raise RuntimeError(f"Invalid filing_id {orig_filing_id!r} in stored EDGAR receipt")
        try:
            orig_stable_id = _stable_filing_id(orig_filing_id)
        except ValueError as exc:
            raise RuntimeError(f"Invalid filing_id in stored EDGAR receipt: {exc}") from exc
        if orig_stable_id != digest.filing_id:
            raise RuntimeError(
                f"Filing identity mismatch: stored={orig_filing_id!r} "
                f"(stable={orig_stable_id!r}) != requested={digest.filing_id!r}"
            )
        record_filing_id = orig_filing_id.strip()
    elif matched_via == "legacy" and isinstance(brief_raw, Mapping):
        raw_acc = brief_raw.get("accession")
        if not isinstance(raw_acc, str) or not raw_acc.strip():
            raise RuntimeError(f"Stored legacy EDGAR receipt {row_digest} missing filing identity")
        try:
            acc_stable = _stable_filing_id(raw_acc)
        except ValueError as exc:
            raise RuntimeError(f"Invalid accession in stored legacy EDGAR receipt: {exc}") from exc
        if acc_stable != digest.filing_id:
            raise RuntimeError(
                f"Legacy brief accession mismatch: stored={raw_acc!r} "
                f"!= requested={digest.filing_id!r}"
            )
        record_filing_id = raw_acc.strip()
    else:
        raise RuntimeError(f"Stored EDGAR receipt for {row_digest} is missing filing_id")

    advisory_only = original.get("advisory_only")
    order_eligible = original.get("order_eligible")
    if advisory_only is not True or order_eligible is not False:
        raise RuntimeError(
            "Unsafe advisory boundary flags in stored EDGAR receipt: "
            f"advisory_only={advisory_only!r}, order_eligible={order_eligible!r}"
        )

    raw_stop_flags = original.get("stop_flags", [])
    if not isinstance(raw_stop_flags, list):
        raise RuntimeError(f"Malformed stop_flags in stored EDGAR receipt for {row_digest}")

    if "deduplicated" in original:
        orig_dedup = original["deduplicated"]
        if type(orig_dedup) is not bool:
            raise RuntimeError(
                f"Stored EDGAR receipt deduplicated flag must be strict bool, got {orig_dedup!r}"
            )
        if orig_dedup is True:
            raise RuntimeError("Stored original EDGAR receipt cannot already be deduplicated")
    elif json_status == "OK":
        raise RuntimeError(
            f"Stored OK EDGAR receipt for {row_digest} is missing required boolean "
            "deduplicated flag"
        )

    if json_status == "OK":
        if raw_stop_flags:
            raise RuntimeError(
                f"Conflicting stored OK EDGAR receipt carries stop_flags={raw_stop_flags!r}"
            )
        if matched_via == "legacy":
            expected_legacy = _derive_expected_legacy_v1_digest(
                digest,
                config,
                record_filing_id=record_filing_id,
                original=original,
            )
            if row_digest != expected_legacy:
                raise RuntimeError(
                    f"Unverifiable legacy idempotency digest {row_digest!r}: does not match "
                    f"v1 digest derived from stored record ({expected_legacy!r}); "
                    "refusing without retry"
                )
        validate_authenticated_brief(
            brief_raw,
            allow_postwall_live=config.allow_postwall_live,
            expected_filing_id=record_filing_id,
        )
        if funded:
            validate_original_edgar_settlement(original)
        elif original.get("offline") is not True:
            raise RuntimeError("Offline EDGAR requires a TestModel original")
        validate_edgar_reused_receipt_freshness(
            row_updated_at, now=now, max_age_seconds=config.dedup_max_age_seconds
        )
    elif (
        not (
            json_status.startswith(STOPPED_STATUS_PREFIX)
            and "brief_filing_mismatch" in raw_stop_flags
        )
        and isinstance(brief_raw, Mapping)
        and "accession" in brief_raw
    ):
        raw_non_ok_acc = brief_raw.get("accession")
        if not isinstance(raw_non_ok_acc, str) or not raw_non_ok_acc.strip():
            raise RuntimeError(
                f"Invalid brief.accession {raw_non_ok_acc!r} in stored EDGAR receipt {row_digest}"
            )
        try:
            non_ok_acc_stable = _stable_filing_id(raw_non_ok_acc)
        except ValueError as exc:
            raise RuntimeError(f"Invalid brief.accession in stored EDGAR receipt: {exc}") from exc
        if non_ok_acc_stable != digest.filing_id:
            raise RuntimeError(
                f"Stored EDGAR brief accession mismatch: brief={raw_non_ok_acc!r} "
                f"!= expected={record_filing_id!r}"
            )

    return {
        "schema_version": schema_version,
        "status": json_status,
        "deduplicated": True,
        "original_run_id": original.get("run_id"),
        "run_id": config.run_id,
        "filing_id": record_filing_id,
        "idempotency_digest_sha256": record_digest,
        "original_updated_at_utc": str(row_updated_at),
        "dbos_workflow_id": dbos_wf_id,
        "advisory_only": advisory_only,
        "order_eligible": order_eligible,
        "brief": brief_raw,
        "stop_flags": list(raw_stop_flags),
        "request_count": 0,
        "dedup_cost_usd": "0",
        "original_receipt": dict(original),
        **(
            {"original_usage_status": "UNMEASURED"}
            if isinstance(original.get("telemetry"), Mapping)
            and original["telemetry"].get("usage_status") == "UNMEASURED"
            else {}
        ),
    }


class IdempotencyRegister:
    """Local SQLite idempotency register preventing duplicate paid LLM submissions."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        existing_nonempty = self.db_path.exists() and self.db_path.stat().st_size > 0
        with sqlite3.connect(self.db_path) as conn:
            if not existing_nonempty:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS edgar_catalyst_idempotency (
                        idempotency_digest_sha256 TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        receipt_json TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            self._verify_schema(conn)

    @staticmethod
    def _verify_schema(conn: sqlite3.Connection) -> None:
        table_row = conn.execute(
            "SELECT type FROM sqlite_master WHERE name = 'edgar_catalyst_idempotency'"
        ).fetchone()
        if table_row is None or str(table_row[0]).lower() != "table":
            raise RuntimeError(
                "Invalid idempotency register SQLite schema: missing table "
                "'edgar_catalyst_idempotency'"
            )
        cols = conn.execute("PRAGMA table_info(edgar_catalyst_idempotency)").fetchall()
        if len(cols) != len(_IDEMPOTENCY_SCHEMA_COLUMNS):
            raise RuntimeError(
                "Invalid idempotency register SQLite schema: unexpected column count "
                f"({len(cols)} != {len(_IDEMPOTENCY_SCHEMA_COLUMNS)})"
            )
        for col, (exp_name, exp_type, exp_pk) in zip(
            cols, _IDEMPOTENCY_SCHEMA_COLUMNS, strict=True
        ):
            _, col_name, col_type, notnull, _, pk = col
            if str(col_name) != exp_name or str(col_type).upper() != exp_type or int(pk) != exp_pk:
                raise RuntimeError(
                    "Invalid idempotency register SQLite schema on column "
                    f"{col_name!r}: expected ({exp_name}, {exp_type}, pk={exp_pk})"
                )
            if exp_pk == 0 and int(notnull) != 1:
                raise RuntimeError(
                    f"Invalid idempotency register SQLite schema: {exp_name} must be NOT NULL"
                )

    def get(self, digest_sha256: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as conn:
            self._verify_schema(conn)
            row = conn.execute(
                "SELECT idempotency_digest_sha256, status, receipt_json, updated_at_utc "
                "FROM edgar_catalyst_idempotency WHERE idempotency_digest_sha256 = ?",
                (digest_sha256,),
            ).fetchone()
        if row is None:
            return None
        try:
            receipt = json.loads(str(row[2]))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Corrupt receipt_json in idempotency register for {row[0]!r}"
            ) from exc
        return {
            "idempotency_digest_sha256": str(row[0]),
            "status": str(row[1]),
            "receipt": receipt,
            "updated_at_utc": str(row[3]),
        }

    def find_legacy(
        self, digest: SecFilingDigest, config: WorkflowRunConfig
    ) -> dict[str, Any] | None:
        """Reuse terminal v1 calls (COMPLETED/METER_FAILED); abandoned RESERVED never locks v2."""
        previous = self.get(_legacy_invocation_digest(digest, config))
        if previous is not None:
            if previous["status"] in {"COMPLETED", "METER_FAILED"}:
                return previous
            if previous["status"] != "RESERVED":
                raise RuntimeError(
                    f"Corrupt legacy idempotency register status {previous['status']!r}"
                )
        # Old scheduled keys included a random suffix. Some receipts kept only the brief.
        with sqlite3.connect(self.db_path) as conn:
            self._verify_schema(conn)
            rows = conn.execute(
                "SELECT idempotency_digest_sha256, status, receipt_json, updated_at_utc "
                "FROM edgar_catalyst_idempotency "
                "WHERE status IN ('COMPLETED', 'METER_FAILED') "
                "ORDER BY updated_at_utc DESC"
            )
            for row_digest, status, raw, updated_at_utc in rows:
                try:
                    receipt = json.loads(str(raw))
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"Corrupt receipt_json in idempotency register for {row_digest!r}"
                    ) from exc
                if not isinstance(receipt, Mapping):
                    raise RuntimeError(
                        f"Malformed receipt_json object in idempotency register for {row_digest!r}"
                    )
                brief = receipt.get("brief")
                candidate_ids: list[Any] = [receipt.get("filing_id")]
                if isinstance(brief, Mapping):
                    candidate_ids.append(brief.get("accession"))
                matched = False
                for candidate in candidate_ids:
                    if not isinstance(candidate, str) or not candidate.strip():
                        continue
                    try:
                        if _stable_filing_id(candidate) == digest.filing_id:
                            matched = True
                            break
                    except ValueError:
                        continue
                if matched:
                    return {
                        "idempotency_digest_sha256": str(row_digest),
                        "status": str(status),
                        "receipt": receipt,
                        "updated_at_utc": str(updated_at_utc),
                    }
        return None

    def reserve(
        self,
        digest_sha256: str,
        metadata: Mapping[str, Any],
        *,
        before_commit: Callable[[], None] | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Only the winning insert can reserve funds. A refusal rolls back this insert."""
        stamp = _format_utc_timestamp(now if now is not None else _utc_now())
        with sqlite3.connect(self.db_path) as conn:
            self._verify_schema(conn)
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO edgar_catalyst_idempotency
                (idempotency_digest_sha256, status, receipt_json, updated_at_utc)
                VALUES (?, 'RESERVED', ?, ?)
                """,
                (digest_sha256, canonical_serialize(dict(metadata)), stamp),
            )
            if cur.rowcount != 1:
                return False
            if before_commit is not None:
                before_commit()
            return True

    def mark_completed(
        self,
        digest_sha256: str,
        receipt: Mapping[str, Any],
        *,
        now: datetime | None = None,
    ) -> None:
        stamp = _format_utc_timestamp(now if now is not None else _utc_now())
        terminal = "METER_FAILED" if receipt["status"] == "METER_FAILED" else "COMPLETED"
        with sqlite3.connect(self.db_path) as conn:
            self._verify_schema(conn)
            conn.execute(
                """
                UPDATE edgar_catalyst_idempotency
                SET status = ?, receipt_json = ?, updated_at_utc = ?
                WHERE idempotency_digest_sha256 = ?
                """,
                (terminal, canonical_serialize(dict(receipt)), stamp, digest_sha256),
            )
            conn.commit()


from evals.pr_review_eval_v2.meter_and_grade import (  # noqa: E402
    MIN_NEON_VISIBLE_HEADROOM_TOKENS,
    MIN_THINKING_OUTPUT_TOKENS,
)

DEFAULT_NEON_MAX_OUTPUT_TOKENS: int = 5120
DEFAULT_NEON_THINKING_BUDGET: int = 3072


@dataclass(frozen=True, slots=True)
class WorkflowRunConfig:
    """Configuration for a single persistent off-hot-path SEC catalyst triage run."""

    daily_budget_usd: Decimal | None
    provider: GenAiProvider = "google"
    model: str = DEFAULT_GOOGLE_MODEL_ID
    prior_daily_spend_usd: Decimal = Decimal("0")
    pool_remaining_above_floor_usd: Decimal | None = None
    max_output_tokens: int = 1024
    timeout_seconds: float = 60.0
    allow_postwall_live: bool = False
    state_dir: Path | None = None
    mlflow_tracking_uri: str | None = None
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    otel_traces_url: str = DEFAULT_OTEL_TRACES_URL
    otel_metrics_url: str = DEFAULT_OTEL_METRICS_URL
    emit_live_telemetry: bool = False
    out_receipt_path: Path | None = None
    cache_instructions_ttl: Literal["none", "5m", "1h"] = "none"
    is_single_shot_cold_cache: bool = True
    genai_meter_receipt_dir: Path | None = None
    transport: str | None = None
    omniroute_base_url: str | None = None
    run_id: str | None = None
    dedup_max_age_seconds: int = DEFAULT_DEDUP_RECEIPT_MAX_AGE_SECONDS
    thinking_budget: int | None = None


def resolve_edgar_catalyst_model(
    explicit: str = "",
    *,
    provider: GenAiProvider = "google",
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve explicit/env-configured EDGAR model; falls back to legacy provider default."""
    source = os.environ if env is None else env
    candidate = explicit.strip() or source.get(EDGAR_CATALYST_MODEL_ENV, "").strip()
    if "fable" in candidate.lower():
        raise PermissionError("Forbidden EDGAR model")
    if _normalize_model_id(candidate) == _GOOGLE_EMBEDDING_MODEL:
        raise ValueError("An embedding model cannot be used for generation")
    if candidate:
        return candidate
    return DEFAULT_GOOGLE_MODEL_ID if provider == "google" else DEFAULT_MODEL_ID


def build_catalyst_system_prompt() -> str:
    """Return the frozen system prompt; its digest is recorded as `prefix_digest_sha256`."""
    return (
        "You are an off-hot-path SEC catalyst & dilution triage verifier. "
        f"FIT wall <= {FIT_END_DATE.isoformat()}. "
        "Always emit advisory_only=true, order_eligible=false, "
        "broker_eligible=false, live_risk_mutation_allowed=false."
    )


def compute_workflow_prefix_digest(config: WorkflowRunConfig) -> str:
    """Digest of the cacheable request prefix this workflow controls."""
    return compute_prefix_digest_sha256(
        provider=config.provider,
        model=config.model,
        prefix_parts=build_catalyst_system_prompt(),
    )


def build_catalyst_user_prompt(
    digest: SecFilingDigest, *, issuer_alias: str, pit_date: str, sanitized_text: str
) -> str:
    """The user prompt of one triage request; the preflight bounds exactly this text."""
    return (
        f"Filing ID: {digest.filing_id}\n"
        f"Issuer Alias: {issuer_alias}\n"
        f"Form: {digest.form_type}\n"
        f"PIT Date: {pit_date}\n"
        f"Excerpt:\n{sanitized_text}"
    )


def _json_escaped_len(text: str) -> int:
    """Bytes `text` takes inside a JSON body. ASCII escaping is the longest encoding of it."""
    return len(json.dumps(text))


def compute_google_request_bound_bytes(*, system_prompt: str, user_prompt: str) -> int:
    """Upper bound on the bytes of the one Gemini request, and so on its input tokens.

    The request carries the system prompt, the JSON-schema instructions the prompted output mode
    adds, and the user prompt. The schema instructions are bounded by the full JSON schema of
    `CatalystTriageBrief`, which is never smaller than the schema Pydantic AI sends. A token is
    at least one byte, so this byte count bounds the input tokens. The bound is also enforced:
    the HTTP client refuses a request body larger than it.
    """
    schema_json = json.dumps(CatalystTriageBrief.model_json_schema())
    return (
        _json_escaped_len(system_prompt)
        + _json_escaped_len(schema_json)
        + _json_escaped_len(user_prompt)
        + GOOGLE_REQUEST_ENVELOPE_BYTES
    )


def _preflight_validate(
    digest: SecFilingDigest,
    config: WorkflowRunConfig,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Fail-closed PIT/holdout, daily budget, and pool floor preflight check.

    This part needs no credential and no ledger, so a duplicate filing can still be answered
    from the register. What only a funded run needs is checked by `_funded_run_gate`.
    """
    if "fable" in config.model.lower():
        raise PermissionError("Forbidden EDGAR model")
    resolved_budget = _validate_required_daily_budget_usd(config.daily_budget_usd)
    transport = resolve_banked_api_transport(
        mode=config.transport,
        model=config.model,
        base_url=config.omniroute_base_url,
    )
    pit_date = assert_pit_holdout_seal(
        digest.filing_date, allow_postwall_live=config.allow_postwall_live
    )
    assert_no_sealed_holdout_evidence(
        {
            "filing_id": digest.filing_id,
            "form_type": digest.form_type,
            "excerpt_text": digest.excerpt_text,
            "items": digest.items,
        },
        allow_postwall_live=config.allow_postwall_live,
        allow_policy_cutoff_mentions=False,
        context=f"SecFilingDigest[{digest.filing_id}]",
    )
    if config.allow_postwall_live:
        sanitized_text = digest.excerpt_text
        issuer_alias = derive_issuer_alias(digest.ticker)
    else:
        sanitized_text, issuer_alias = anonymize_pit_text(
            digest.excerpt_text,
            ticker=digest.ticker,
            filing_date=pit_date,
            company_name=digest.company_name,
            cik=digest.cik,
        )

    google_facts: dict[str, Any] = {}
    if config.provider == "google":
        # Bytes, not a tokenizer estimate: the whole request priced uncached, plus the output
        # cap with its thinking bound. An unpriced model or a missing cap raises here.
        pricing_as_of: datetime | None = google_reservation_pricing_as_of(
            now, request_window_seconds=_edgar_request_window_seconds(config)
        )
        user_prompt = build_catalyst_user_prompt(
            digest,
            issuer_alias=issuer_alias,
            pit_date=pit_date.isoformat(),
            sanitized_text=sanitized_text,
        )
        est_input_tokens = compute_google_request_bound_bytes(
            system_prompt=build_catalyst_system_prompt(), user_prompt=user_prompt
        )
        projected_output_tokens = resolve_google_output_bound_tokens(
            config.model, config.max_output_tokens
        )
        resolve_edgar_google_thinking_config(config, max_output_tokens=projected_output_tokens)
        google_facts = {
            "google_request_bound_bytes": est_input_tokens,
            "google_output_bound_tokens": projected_output_tokens,
            "projected_worst_case_usd": str(
                project_google_worst_case_usd(
                    model=config.model,
                    input_bound_bytes=est_input_tokens,
                    max_output_tokens=config.max_output_tokens,
                    as_of=pricing_as_of,
                )
            ),
        }
    else:
        if config.thinking_budget is not None:
            raise ValueError(
                f"thinking_budget is only supported for provider='google' (got {config.provider!r})"
            )
        pricing_as_of = now
        est_input_tokens = max(256, count_tokens_o200k(sanitized_text) + 256)
        projected_output_tokens = config.max_output_tokens
    projected_total = _assert_projected_spend_within_budget(
        provider=config.provider,
        model=config.model,
        estimated_input_tokens=est_input_tokens,
        max_output_tokens=projected_output_tokens,
        is_batch=False,
        daily_budget_usd=resolved_budget,
        prior_daily_spend_usd=config.prior_daily_spend_usd,
        as_of=pricing_as_of,
    )
    # Resolved before any spend. The configured number is an explicit cap: a metered balance
    # from the environment can tighten it and never loosens it.
    pool_balance = resolve_banked_api_pool_balance(
        static_headroom_raw=(
            str(config.pool_remaining_above_floor_usd)
            if config.pool_remaining_above_floor_usd is not None
            else ""
        )
    )
    pool_headroom = pool_balance.remaining_above_floor_usd
    if pool_headroom is not None and projected_total - config.prior_daily_spend_usd > pool_headroom:
        raise DailyBudgetExceededError(
            "Projected call spend breaches remaining headroom above USD 25.00 pool floor"
        )
    idem_digest = compute_filing_idempotency_digest(
        digest,
        provider=config.provider,
        model=config.model,
        allow_postwall_live=config.allow_postwall_live,
    )
    return {
        "pit_date": pit_date.isoformat(),
        "issuer_alias": issuer_alias,
        "sanitized_text": sanitized_text,
        "estimated_input_tokens": est_input_tokens,
        "projected_daily_spend_usd": str(projected_total),
        "daily_budget_usd": str(resolved_budget),
        "idempotency_digest_sha256": idem_digest,
        "pool_balance": pool_balance.to_dict(),
        "transport": transport.to_dict(),
        "prefix_digest_sha256": compute_workflow_prefix_digest(config),
        **google_facts,
    }


def _funded_run_gate(
    config: WorkflowRunConfig,
    preflight: dict[str, Any],
    *,
    api_key: str | None,
    now: datetime,
) -> WorkflowRunConfig:
    """What a run that will make a paid call must pass, before DBOS or any state is opened.

    It runs after the exits that make no call (a duplicate filing, a run already active).
    Google: the key rules, a full validation of the pool ledger, the daily budget against the
    job's ledger total for the current UTC day, and the monthly cap. The reserve itself is taken
    immediately before dispatch. Other providers have no funded pool.
    Returns the config with `prior_daily_spend_usd` taken from the ledger.
    """
    if (
        preflight["transport"]["mode"] == "omniroute-direct"
        or os.environ.get("BANKED_API_TRANSPORT", "").strip().lower() == "omniroute-direct"
    ):
        raise PermissionError("Funded Google EDGAR refuses omniroute-direct dispatch")
    if config.provider != "google":
        raise PermissionError("Only Google credits have a funded pool")
    config = replace(
        config,
        genai_meter_receipt_dir=require_genai_meter_receipt_dir(config.genai_meter_receipt_dir),
    )
    resolve_google_api_key(explicit_key=api_key)
    monthly_cap_usd = resolve_pool_monthly_cap_usd()
    ledger = PoolLedger.from_env(monthly_cap_usd=monthly_cap_usd)
    state = ledger.read()
    gate_pricing_as_of = google_reservation_pricing_as_of(
        now, request_window_seconds=_edgar_request_window_seconds(config)
    )
    worst_case = max(
        Decimal(str(preflight["projected_worst_case_usd"])),
        project_google_worst_case_usd(
            model=config.model,
            input_bound_bytes=int(preflight["google_request_bound_bytes"]),
            max_output_tokens=config.max_output_tokens,
            as_of=gate_pricing_as_of,
        ),
    )
    preflight["projected_worst_case_usd"] = str(worst_case)
    totals = state.job_day_totals_usd(now)
    prior_today = max(config.prior_daily_spend_usd, totals.get(POOL_LEDGER_JOB, Decimal("0")))
    _assert_projected_spend_within_budget(
        provider="google",
        model=config.model,
        estimated_input_tokens=int(preflight["google_request_bound_bytes"]),
        max_output_tokens=int(preflight["google_output_bound_tokens"]),
        is_batch=False,
        daily_budget_usd=config.daily_budget_usd,
        prior_daily_spend_usd=prior_today,
        as_of=gate_pricing_as_of,
    )
    month_total = state.month_total_usd(now)
    if month_total + worst_case > monthly_cap_usd:
        raise PoolLedgerCapExceededError(
            f"Pool {ledger.pool}: this month's spend of USD {month_total} plus the worst case of "
            f"USD {worst_case} would pass the monthly cap of USD "
            f"{monthly_cap_usd}; the run is refused"
        )
    ledger.check_daily_cap({"__pool_day__": state.pool_day_total_usd(now)}, worst_case)
    rotation = compute_pool_rotation_telemetry(
        month_total_usd=month_total,
        monthly_cap_usd=monthly_cap_usd,
    )
    preflight["pool_ledger_preflight"] = {
        "pool": ledger.pool,
        "ledger_file": ledger.path.name,
        "monthly_cap_usd": str(monthly_cap_usd),
        "month_total_usd": str(month_total),
        "job_day_total_usd": str(prior_today),
        "projected_worst_case_usd": str(worst_case),
        **rotation,
    }
    return replace(config, prior_daily_spend_usd=prior_today)


def resolve_edgar_google_thinking_config(
    config: WorkflowRunConfig,
    *,
    max_output_tokens: int | None = None,
) -> dict[str, Any]:
    """Resolve XOR Google thinking config (`thinking_budget` OR `thinking_level`, never both).

    Enforces W42C/W45C starvation-proof headroom on `gemini-4-neon`:
    - `max_output_tokens` must be `>= 4096` (blocking 1024-token thought starvation),
    - explicit `thinking_budget` (or W42C default `3072` at `>= 5120`) must leave
      `>= MIN_NEON_VISIBLE_HEADROOM_TOKENS` (`2048`) visible output tokens.
    """
    resolved_out = (
        resolve_google_output_bound_tokens(config.model, config.max_output_tokens)
        if max_output_tokens is None
        else max_output_tokens
    )
    norm_model = _normalize_model_id(config.model)
    budget = config.thinking_budget
    if budget is not None:
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise ValueError(f"thinking_budget must be a positive int, got {budget!r}")
        if budget >= resolved_out:
            raise ValueError(
                f"thinking_budget ({budget}) must be < max_output_tokens ({resolved_out})"
            )
        if norm_model == "gemini-4-neon":
            if resolved_out < MIN_THINKING_OUTPUT_TOKENS:
                raise ValueError(
                    f"gemini-4-neon requires max_output_tokens >= {MIN_THINKING_OUTPUT_TOKENS} "
                    f"(got {resolved_out})"
                )
            visible_headroom = resolved_out - budget
            if visible_headroom < MIN_NEON_VISIBLE_HEADROOM_TOKENS:
                raise ValueError(
                    f"gemini-4-neon thinking_budget={budget} inside max_output_tokens="
                    f"{resolved_out} leaves only {visible_headroom} visible tokens "
                    f"(< {MIN_NEON_VISIBLE_HEADROOM_TOKENS} required headroom)"
                )
        return {"thinking_budget": budget, "include_thoughts": False}
    if norm_model == "gemini-4-neon":
        if resolved_out < MIN_THINKING_OUTPUT_TOKENS:
            raise ValueError(
                f"gemini-4-neon requires max_output_tokens >= {MIN_THINKING_OUTPUT_TOKENS} "
                f"(or >= {DEFAULT_NEON_MAX_OUTPUT_TOKENS} with thinking_budget="
                f"{DEFAULT_NEON_THINKING_BUDGET}); got {resolved_out}"
            )
        if resolved_out >= DEFAULT_NEON_MAX_OUTPUT_TOKENS:
            return {"thinking_budget": DEFAULT_NEON_THINKING_BUDGET, "include_thoughts": False}
    return {
        "thinking_level": resolve_google_lowest_thinking_level(config.model),
        "include_thoughts": False,
    }


def build_submit_model_settings(config: WorkflowRunConfig) -> Mapping[str, Any]:
    """Build provider-specific Pydantic AI model settings (no temperature on Anthropic)."""
    if config.provider == "google":
        # A plain mapping of `GoogleModelSettings` keys, so this needs no Google SDK import.
        # `max_retries=0` is one attempt by the SDK for this request; thinking uses strictly
        # XOR `thinking_budget` (W42C default 3072/5120 on Neon) or lowest `thinking_level`.
        resolved_out = resolve_google_output_bound_tokens(config.model, config.max_output_tokens)
        return {
            "max_tokens": resolved_out,
            "max_retries": 0,
            "google_thinking_config": resolve_edgar_google_thinking_config(
                config, max_output_tokens=resolved_out
            ),
        }
    if config.thinking_budget is not None:
        raise ValueError(
            f"thinking_budget is only supported for provider='google' (got {config.provider!r})"
        )
    if config.provider == "anthropic":
        anthropic_settings_cls = importlib.import_module(
            "pydantic_ai.models.anthropic"
        ).AnthropicModelSettings
        settings_kwargs: dict[str, Any] = {"max_tokens": config.max_output_tokens}
        if config.cache_instructions_ttl in ("5m", "1h"):
            settings_kwargs["anthropic_cache_instructions"] = config.cache_instructions_ttl
        return cast(Mapping[str, Any], anthropic_settings_cls(**settings_kwargs))
    return {"max_tokens": config.max_output_tokens}


@dataclass(slots=True)
class SingleRequestGuard:
    """httpx2 request hook: the client sends one request, no larger than its reserve covers.

    With a continuation token and finish reason `CONTINUATION`, google-genai can
    send another request by default. It supports `automatic_continuation=False`.
    This transport guard independently rejects a second request or a body larger
    than the reservation covers before sending it.
    https://github.com/googleapis/python-genai/blob/0dc788c7c7318f2a7c33b1e57cac64902e2f56f0/google/genai/models.py#L6269-L6276
    """

    max_request_bytes: int
    sent: int = 0
    # None means no raw observation. An absent, null or empty value triggers the SDK fallback.
    raw_model_version: str | None = None

    async def __call__(self, request: Any) -> None:
        if self.sent >= 1:
            raise PaidRequestLimitError(
                "A second provider request was attempted on a client that holds one reserve; "
                "it was not sent (no retry and no continuation of a response)",
                reason="second_request_refused",
            )
        body_bytes = len(request.content)
        if body_bytes > self.max_request_bytes:
            raise PaidRequestLimitError(
                f"The provider request body is {body_bytes} bytes, above the "
                f"{self.max_request_bytes} bytes its reserve was priced on; it was not sent",
                reason="request_above_priced_bound",
            )
        self.sent += 1

    async def validate_response(self, response: Any) -> None:
        """Check the raw body before the Google SDK drops unknown fields."""
        if not response.is_success:
            # Preserve the SDK's HTTP error and numeric status.
            return
        await response.aread()
        body = response.json()
        if not isinstance(body, dict) or "error" in body:
            raise PaidRequestLimitError(
                "Gemini returned a conflicting or invalid response", reason="provider_error"
            )
        version = body.get("modelVersion")
        self.raw_model_version = version if isinstance(version, str) else ""
        usage = body.get("usageMetadata")
        if usage is None:
            return
        if not isinstance(usage, dict):
            raise ValueError("Invalid Gemini usage metadata")
        prompt, cached, tools, candidates, thoughts = (
            usage.get(name, 0)
            for name in (
                "promptTokenCount",
                "cachedContentTokenCount",
                "toolUsePromptTokenCount",
                "candidatesTokenCount",
                "thoughtsTokenCount",
            )
        )
        total = prompt + tools + candidates + thoughts
        reported = usage.get("totalTokenCount", total)
        if (
            any(
                type(n) is not int or n < 0
                for n in (prompt, cached, tools, candidates, thoughts, reported)
            )
            or cached > prompt
            or reported != total
        ):
            raise ValueError("Invalid or contradictory Gemini token counts")


def _build_live_google_model(
    config: WorkflowRunConfig, api_key: str | None, *, max_request_bytes: int
) -> tuple[Any, SingleRequestGuard]:
    """Pydantic AI's native Google model on the Gemini Developer API, one attempt at every layer.

    The key is passed explicitly, so neither Pydantic AI nor the Google SDK picks one from the
    environment, and so is the base URL, which the SDK would otherwise take from
    `GOOGLE_GEMINI_BASE_URL`. `HttpRetryOptions(attempts=1)` is one attempt by the SDK.
    """
    key = resolve_google_api_key(explicit_key=api_key)
    guard = SingleRequestGuard(max_request_bytes=max_request_bytes)
    http_client = _build_strict_async_sdk_http_client(config.timeout_seconds)
    http_client.event_hooks = {"request": [guard], "response": [guard.validate_response]}
    retry_options = importlib.import_module("google.genai.types").HttpRetryOptions(attempts=1)
    provider = importlib.import_module("pydantic_ai.providers.google").GoogleProvider(
        api_key=key,
        http_client=http_client,
        base_url=DEFAULT_GOOGLE_API_BASE,
        retry_options=retry_options,
    )
    model = importlib.import_module("pydantic_ai.models.google").GoogleModel(
        config.model, provider=provider
    )
    return model, guard


def extract_usage_for_decimal_meter(
    usage_obj: Any,
    *,
    provider: GenAiProvider,
    model: str | None = None,
) -> dict[str, Any] | None:
    """Convert Pydantic AI `RunUsage` into `decimal_meter` input with zero double-counting.

    Per upstream `pydantic/pydantic-ai`, `RunUsage.input_tokens` ALREADY includes
    `cache_read_tokens + cache_write_tokens` across all providers:
    - Anthropic (`evals/decimal_meter.py`): expects `input_tokens` = uncached input only,
      and sums `uncached + cache_read + cache_write`. We subtract `cache_read + cache_write`
      (clamped >= 0) and preserve any 1h/5m cache-write breakdown.
    - OpenAI: input includes reads and writes. RunUsage retains the aggregate write count
      without a retention breakdown, so the meter uses the higher rate for Astra.
    - Google (verified against the locked genai-prices 0.3.0 extractor): `input_tokens` is
      `promptTokenCount` (cached tokens included) plus `toolUsePromptTokenCount`, and
      `output_tokens` is `candidatesTokenCount`
      plus `thoughtsTokenCount`, so thinking is already inside the output and is not added again.
      Zero input or zero output after a response is unknown usage, not free, and returns `None`.
    - Returns `None` (`UNMEASURED`) if usage is missing or `unmeasured_requests > 0`.
    """
    if usage_obj is None:
        return None
    if int(getattr(usage_obj, "unmeasured_requests", 0) or 0) > 0:
        return None
    raw_in = getattr(usage_obj, "input_tokens", None)
    raw_out = getattr(usage_obj, "output_tokens", None)
    if raw_in is None or raw_out is None or isinstance(raw_in, bool) or isinstance(raw_out, bool):
        return None

    in_tok = int(raw_in)
    out_tok = int(raw_out)
    cache_read = int(getattr(usage_obj, "cache_read_tokens", 0) or 0)
    cache_write = getattr(usage_obj, "cache_write_tokens", None)

    if provider == "google":
        if in_tok <= 0 or out_tok <= 0 or cache_read < 0 or cache_read > in_tok:
            return None
        return {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "input_tokens_details": {"cached_tokens": cache_read},
        }

    if provider == "anthropic":
        cache_write = int(cache_write or 0)
        uncached_in = max(0, in_tok - cache_read - cache_write)
        usage_dict: dict[str, Any] = {
            "input_tokens": uncached_in,
            "output_tokens": out_tok,
            "cache_read_input_tokens": cache_read,
            "cache_creation_input_tokens": cache_write,
        }
        details = getattr(usage_obj, "details", None)
        cache_write_1h = int(getattr(usage_obj, "cache_write_1h_tokens", 0) or 0)
        if cache_write > 0:
            if isinstance(details, Mapping) and (
                "ephemeral_1h_input_tokens" in details or "ephemeral_5m_input_tokens" in details
            ):
                w1h = int(details.get("ephemeral_1h_input_tokens", 0) or 0)
                w5m = int(details.get("ephemeral_5m_input_tokens", 0) or 0)
                if w1h >= 0 and w5m >= 0 and w1h + w5m == cache_write:
                    usage_dict["cache_creation"] = {
                        "ephemeral_1h_input_tokens": w1h,
                        "ephemeral_5m_input_tokens": w5m,
                    }
            elif 0 < cache_write_1h <= cache_write:
                usage_dict["cache_creation"] = {
                    "ephemeral_1h_input_tokens": cache_write_1h,
                    "ephemeral_5m_input_tokens": cache_write - cache_write_1h,
                }
        return usage_dict

    token_details = {"cached_tokens": cache_read}
    # RunUsage defaults absent write counts to zero. Only a positive count is
    # evidence of a measured aggregate here. Raw wire zeroes remain exact in the meter.
    if model is not None and _normalize_model_id(model) == OPENAI_ASTRA_MODEL and cache_write:
        token_details["cache_write_tokens"] = cache_write
    return {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "input_tokens_details": token_details,
    }


def extract_provider_run_facts(result: Any) -> dict[str, Any]:
    """Read the request count and provider ids a Pydantic AI run result exposes.

    The Google adapter maps `response.response_id` to `provider_response_id`.
    Record an HTTP request id only when `provider_details` supplies it.
    https://github.com/pydantic/pydantic-ai/blob/11efbf606e9767bda88e12c261997327b75e80f5/pydantic_ai_slim/pydantic_ai/models/google.py#L1410-L1437
    """
    raw_requests = getattr(getattr(result, "usage", None), "requests", None)
    request_count = (
        int(raw_requests)
        if isinstance(raw_requests, int) and not isinstance(raw_requests, bool)
        else None
    )
    response = getattr(result, "response", None)
    raw_response_id = getattr(response, "provider_response_id", None)
    details = getattr(response, "provider_details", None)
    raw_request_id = details.get("request_id") if isinstance(details, Mapping) else None
    raw_ts = getattr(response, "timestamp", None)
    return {
        "request_count": request_count,
        "provider_response_id": str(raw_response_id) if raw_response_id else None,
        "provider_request_id": str(raw_request_id) if raw_request_id else None,
        "provider_event_at_utc": (
            raw_ts.astimezone(UTC).isoformat()
            if isinstance(raw_ts, datetime) and raw_ts.tzinfo is not None
            else None
        ),
    }


def _emit_otel_and_mlflow(
    *,
    config: WorkflowRunConfig,
    telemetry: PromptCacheTelemetry,
    idem_digest: str,
    brief: CatalystTriageBrief,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None = None,
    run_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit OTLP gen_ai.* span/metrics and log live MLflow :15000 run when enabled.

    `run_context` carries the non-secret run facts recorded beside the token counts: the prefix
    digest, request count, single-shot cache exemption, pool label and balance source, and the
    provider response id when the SDK returned one.
    """
    mlflow_uri = resolve_live_mlflow_tracking_uri(config.mlflow_tracking_uri)
    exp_id = "offline"
    run_id = "offline"
    ctx_facts: dict[str, Any] = dict(run_context or {})
    prefix_digest = str(ctx_facts.get("prefix_digest_sha256") or "")
    single_shot_exempt = bool(ctx_facts.get("single_shot_cache_exempt"))
    pool_label = str(ctx_facts.get("pool_label") or "")
    mlflow_trace_flush = "not_attempted"

    if mlflow_logger is not None:
        exp_id, run_id = mlflow_logger(
            {
                "mlflow_uri": mlflow_uri,
                "experiment_name": config.experiment_name,
                "idempotency_digest_sha256": idem_digest,
                "telemetry": telemetry.to_dict(),
                "brief": brief.model_dump(mode="json"),
                "run_context": dict(ctx_facts),
            }
        )
        if not exp_id or not run_id:
            raise ValueError("MLflow logger returned empty experiment_id or run_id")
    elif config.emit_live_telemetry:
        import mlflow

        mlflow.set_tracking_uri(mlflow_uri)
        # set_experiment before any span: the trace then belongs to this experiment, and the
        # ids below are the ones the OTLP exporter sends as x-mlflow-* headers.
        exp_id = str(mlflow.set_experiment(config.experiment_name).experiment_id)
        if not exp_id:
            raise ValueError("Live MLflow experiment_id must be non-null")
        with mlflow.start_run(
            experiment_id=exp_id, run_name=f"edgar-catalyst-{idem_digest[:12]}"
        ) as run:
            run_id = str(run.info.run_id)
            if not run_id:
                raise ValueError("Live MLflow run_id must be non-null")
            mlflow.log_params(
                {
                    "provider": config.provider,
                    "model": config.model,
                    "idempotency_digest_sha256": idem_digest,
                    "triage_verdict": brief.triage_verdict,
                    "advisory_action": brief.advisory.action,
                    "order_eligible": str(brief.advisory.order_eligible),
                    **{
                        key: str(ctx_facts[key])
                        for key in (
                            "prefix_digest_sha256",
                            "request_count",
                            "single_shot_cache_exempt",
                            "pool_label",
                            "balance_source",
                            "provider_request_id",
                            "provider_response_id",
                        )
                        if ctx_facts.get(key) is not None
                    },
                }
            )
            mlflow.set_tag("noesis.usage_status", telemetry.usage_status)
            mlflow.set_tag("noesis.usage_measured", str(telemetry.usage_measured))
            metrics_to_log: dict[str, float] = {}
            if telemetry.total_input_tokens is not None:
                metrics_to_log["input_tokens"] = float(telemetry.total_input_tokens)
            if telemetry.output_tokens is not None:
                metrics_to_log["output_tokens"] = float(telemetry.output_tokens)
            if telemetry.cache_creation_input_tokens is not None:
                metrics_to_log["cache_creation_input_tokens"] = float(
                    telemetry.cache_creation_input_tokens
                )
            if telemetry.cache_read_input_tokens is not None:
                metrics_to_log["cache_read_input_tokens"] = float(telemetry.cache_read_input_tokens)
            if telemetry.estimated_total_cost_usd is not None:
                metrics_to_log["estimated_total_cost_usd"] = float(
                    telemetry.estimated_total_cost_usd
                )
            if metrics_to_log:
                mlflow.log_metrics(metrics_to_log)

    _, canonical_model = canonicalize_genai_model_label(
        config.model, provider=config.provider, allow_other_fallback=True
    )
    attributes = {
        **genai_otel_attributes(config.provider, canonical_model),
        "noesis.framework": FRAMEWORK_LABEL,
    }
    resource = Resource.create({"service.name": "noesis-edgar-catalyst-workflow"})
    tp = TracerProvider(resource=resource)
    exporter_to_use = span_exporter
    if exporter_to_use is None and config.emit_live_telemetry:
        exporter_to_use = OTLPSpanExporter(
            endpoint=config.otel_traces_url,
            headers={"x-mlflow-experiment-id": exp_id, "x-mlflow-run-id": run_id},
            timeout=10,
        )
    if exporter_to_use is not None:
        tp.add_span_processor(SimpleSpanProcessor(exporter_to_use))

    tracer = tp.get_tracer("noesis.edgar_catalyst_workflow", "1.0.0")
    with tracer.start_as_current_span("gen_ai.pydantic_ai.dbos.edgar_catalyst") as span:
        span.set_attributes(attributes)
        span.set_attribute("noesis.usage_status", telemetry.usage_status)
        span.set_attribute("noesis.usage_measured", telemetry.usage_measured)
        if telemetry.total_input_tokens is not None:
            span.set_attribute("gen_ai.usage.input_tokens", int(telemetry.total_input_tokens))
        if telemetry.output_tokens is not None:
            span.set_attribute("gen_ai.usage.output_tokens", int(telemetry.output_tokens))
        if telemetry.cache_read_input_tokens is not None:
            span.set_attribute(
                "gen_ai.usage.cache_read_input_tokens", int(telemetry.cache_read_input_tokens)
            )
        if telemetry.cache_creation_input_tokens is not None:
            span.set_attribute(
                "gen_ai.usage.cache_creation_input_tokens",
                int(telemetry.cache_creation_input_tokens),
            )
        if telemetry.estimated_total_cost_usd is not None:
            span.set_attribute("gen_ai.cost.usd", float(telemetry.estimated_total_cost_usd))
        span.set_attribute("noesis.idempotency_digest_sha256", idem_digest)
        if prefix_digest:
            span.set_attribute("noesis.prefix_digest_sha256", prefix_digest)
        span.set_attribute("noesis.single_shot_cache_exempt", single_shot_exempt)
        if pool_label:
            span.set_attribute("noesis.pool_label", pool_label)
        span.set_attribute("noesis.advisory_only", True)
        span.set_attribute("noesis.order_eligible", False)
        trace_id_hex = format(span.get_span_context().trace_id, "032x")
    trace_flushed = bool(tp.force_flush(5000))
    tp.shutdown()
    if mlflow_logger is None and config.emit_live_telemetry:
        import mlflow

        # After the span is out: drain MLflow's own trace queue before the run is checked.
        mlflow_trace_flush = flush_mlflow_trace_logging(mlflow)

    metrics_flushed: bool | None = None
    if config.emit_live_telemetry or metric_reader is not None:
        if metric_reader is not None:
            active_reader: MetricReader = metric_reader
        else:
            m_exp = OTLPMetricExporter(endpoint=config.otel_metrics_url, timeout=10)
            active_reader = PeriodicExportingMetricReader(m_exp, export_interval_millis=60000)
        mp = MeterProvider(
            resource=resource,
            metric_readers=[active_reader],
        )
        meter = mp.get_meter("noesis.edgar_catalyst_workflow", "1.0.0")
        tok_counter = meter.create_counter("gen_ai_client_token_usage")
        cost_counter = meter.create_counter("gen_ai_client_cost_usd")
        if telemetry.total_input_tokens is not None:
            tok_counter.add(
                int(telemetry.total_input_tokens),
                {**attributes, "gen_ai.token.type": "input"},
            )
        if telemetry.output_tokens is not None:
            tok_counter.add(
                int(telemetry.output_tokens),
                {**attributes, "gen_ai.token.type": "output"},
            )
        if telemetry.cache_read_input_tokens is not None and telemetry.cache_read_input_tokens > 0:
            tok_counter.add(
                int(telemetry.cache_read_input_tokens),
                {**attributes, "gen_ai.token.type": "cache_read"},
            )
        if (
            telemetry.cache_creation_input_tokens is not None
            and telemetry.cache_creation_input_tokens > 0
        ):
            tok_counter.add(
                int(telemetry.cache_creation_input_tokens),
                {**attributes, "gen_ai.token.type": "cache_creation"},
            )
        if telemetry.estimated_total_cost_usd is not None:
            cost_counter.add(
                float(telemetry.estimated_total_cost_usd),
                {**attributes, "gen_ai.token.type": "total"},
            )
        metrics_flushed = bool(mp.force_flush(5000))
        mp.shutdown()

    flush_failures: list[str] = []
    if config.emit_live_telemetry:
        if not trace_flushed:
            flush_failures.append("otel_traces_flush_failed")
        if metrics_flushed is False:
            flush_failures.append("otel_metrics_flush_failed")

    return {
        "mlflow_tracking_uri": mlflow_uri,
        "experiment_id": exp_id,
        "run_id": run_id,
        "otel_trace_id_hex": trace_id_hex,
        "otel_traces_url": config.otel_traces_url,
        "otel_metrics_url": config.otel_metrics_url,
        "otel_traces_flushed": trace_flushed,
        "otel_metrics_flushed": metrics_flushed,
        "otel_flush_ok": len(flush_failures) == 0,
        "otel_flush_failures": flush_failures,
        "mlflow_trace_flush": mlflow_trace_flush,
    }


def _write_atomic_readonly_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o444)
    os.replace(tmp, path)


@dataclass(slots=True)
class _WorkflowRuntimeContext:
    digest: SecFilingDigest
    config: WorkflowRunConfig
    preflight: dict[str, Any]
    idem_digest: str
    register: IdempotencyRegister
    model_override: Any
    api_key: str | None
    span_exporter: SpanExporter | None
    metric_reader: MetricReader | None
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None
    use_dbos: bool
    clock: Callable[[], datetime] | None = None
    google_funding: tuple[PoolLedger, Reservation] | None = None


def _utc_now() -> datetime:
    return datetime.now(UTC)


_ACTIVE_WORKFLOW_CONTEXTS: dict[str, _WorkflowRuntimeContext] = {}
_DBOS_REGISTERED_WORKFLOW: Callable[[str], dict[str, Any]] | None = None


def _reserve_filing(ctx: _WorkflowRuntimeContext) -> None:
    reserve_now = (ctx.clock or _utc_now)()

    def reserve_google_budget() -> None:
        ledger = PoolLedger.from_env()
        reserve_pricing_as_of = google_reservation_pricing_as_of(
            reserve_now, request_window_seconds=_edgar_request_window_seconds(ctx.config)
        )
        worst_case = max(
            Decimal(str(ctx.preflight["projected_worst_case_usd"])),
            project_google_worst_case_usd(
                model=ctx.config.model,
                input_bound_bytes=int(ctx.preflight["google_request_bound_bytes"]),
                max_output_tokens=ctx.config.max_output_tokens,
                as_of=reserve_pricing_as_of,
            ),
        )
        ctx.preflight["projected_worst_case_usd"] = str(worst_case)
        reservation = ledger.reserve(
            job=POOL_LEDGER_JOB,
            provider="google",
            model=ctx.config.model,
            worst_case_usd=worst_case,
            now=reserve_now,
            job_daily_budget_usd=ctx.config.daily_budget_usd,
        )
        ctx.google_funding = ledger, reservation

    funded_google = ctx.model_override is None
    if not ctx.register.reserve(
        ctx.idem_digest,
        {
            "filing_id": ctx.digest.filing_id,
            "offline": ctx.model_override is not None,
            "run_id": ctx.config.run_id,
            "provider": ctx.config.provider,
            "model": ctx.config.model,
        },
        before_commit=reserve_google_budget if funded_google else None,
        now=reserve_now,
    ):
        raise RuntimeError(f"Concurrent idempotency collision for {ctx.idem_digest}")


def _run_preflight_step_impl(run_token: str) -> dict[str, Any]:
    ctx = _ACTIVE_WORKFLOW_CONTEXTS[run_token]
    if ctx.google_funding is None:
        _reserve_filing(ctx)
    return ctx.preflight


def extract_google_response_facts(
    result: Any, *, requested_model: str = "UNKNOWN", raw_model_version: str | None = None
) -> dict[str, Any]:
    """Keep the wire evidence separate from the name used for the existing SDK comparison.

    The Google adapter above uses `response.model_version or self._model_name`.
    A missing or empty version can therefore yield the requested model name.
    Whitespace supplies no model evidence. Overrides have no raw hook.
    """
    response = getattr(result, "response", None)
    details = getattr(response, "provider_details", None)
    details = details if isinstance(details, Mapping) else {}
    sdk_name = getattr(response, "model_name", None)
    tier = details.get("service_tier")
    usage = getattr(result, "usage", None)
    usage_details = getattr(usage, "details", None)
    thoughts = usage_details.get("thoughts_tokens") if isinstance(usage_details, Mapping) else None
    return {
        "requested_model": requested_model,
        "served_model": raw_model_version
        if raw_model_version and raw_model_version.strip()
        else "UNKNOWN",
        "sdk_model_name": str(sdk_name) if sdk_name else None,
        "sdk_fallback_used": "UNKNOWN" if raw_model_version is None else not raw_model_version,
        "service_tier": str(tier) if tier else None,
        "finish_reason": str(details["finish_reason"]) if details.get("finish_reason") else None,
        "thinking_tokens": int(thoughts) if isinstance(thoughts, int) else None,
    }


def classify_paid_call_failure(exc: BaseException) -> tuple[str, int | None]:
    """Name why a funded call stopped. The branch is on the HTTP status code, never the string.

    Google answers both an exhausted quota (429) and a billing stop (402) with the status string
    `RESOURCE_EXHAUSTED`, so the string cannot tell them apart.
    """
    status = getattr(exc, "status_code", None)
    code = status if isinstance(status, int) and not isinstance(status, bool) else None
    if code == 402:
        return "http_402_payment_required", code
    if code == 429:
        return "http_429_quota_or_rate_limit", code
    if code is not None:
        return f"http_{code}", code
    if isinstance(exc, PaidRequestLimitError):
        return exc.reason, None
    return f"call_failed_{type(exc).__name__}", None


def _assess_google_response(
    result: Any,
    *,
    config: WorkflowRunConfig,
    guard: SingleRequestGuard,
    reserved_usd: Decimal,
    as_of: datetime | None = None,
) -> tuple[
    Decimal, UsageSource, list[str], dict[str, Any] | None, dict[str, Any], PromptCacheTelemetry
]:
    """Decide what a funded Gemini call settles at, and what stops the job after it.

    A request-count, served-model or tier mismatch stops the run. Unmeasured usage
    alone settles at the full reservation and allows a valid brief to be reused.
    """
    facts = extract_google_response_facts(
        result, requested_model=config.model, raw_model_version=guard.raw_model_version
    )
    usage_obj = getattr(result, "usage", None)
    flags: list[str] = []
    if guard.sent != 1 or getattr(usage_obj, "requests", None) != 1:
        flags.append("request_count_not_one")
    if _normalize_model_id(facts["served_model"]) != _normalize_model_id(config.model):
        flags.append("served_model_mismatch")
    if facts["service_tier"] is not None and facts["service_tier"] != "standard":
        flags.append("service_tier_not_standard")
    usage_dict = (
        None
        if "served_model_mismatch" in flags
        else extract_usage_for_decimal_meter(usage_obj, provider="google")
    )
    telemetry = compute_prompt_cache_telemetry(
        usage_dict,
        provider="google",
        model=config.model,
        is_batch=False,
        cache_ttl=GOOGLE_IMPLICIT_CACHE,
        is_warmup=config.is_single_shot_cold_cache,
        prior_daily_spend_usd=config.prior_daily_spend_usd,
        as_of=as_of,
    )
    cost = telemetry.estimated_total_cost_usd
    facts["usage_known"] = bool(telemetry.usage_measured and cost is not None)
    if flags or cost is None or not telemetry.usage_measured:
        return reserved_usd, USAGE_SOURCE_WORST_CASE, flags, usage_dict, facts, telemetry
    return cost, USAGE_SOURCE_PROVIDER, flags, usage_dict, facts, telemetry


def _run_submit_step_impl(run_token: str, pf: dict[str, Any]) -> dict[str, Any]:
    ctx = _ACTIVE_WORKFLOW_CONTEXTS[run_token]
    pydantic_ai_mod = importlib.import_module("pydantic_ai")
    agent_cls = pydantic_ai_mod.Agent
    prompted_output_cls = pydantic_ai_mod.PromptedOutput
    is_google = ctx.config.provider == "google"
    guard: SingleRequestGuard | None = None
    if ctx.model_override is not None:
        if (
            type(ctx.model_override)
            is not importlib.import_module("pydantic_ai.models.test").TestModel
        ):
            raise ValueError("Only a Pydantic AI TestModel object may be used offline")
        resolved_model = ctx.model_override
    else:
        if (
            not is_google
            or ctx.google_funding is None
            or ctx.config.genai_meter_receipt_dir is None
        ):
            raise PermissionError("Missing Google reservation or Item 500 receipt directory")
        resolved_model, guard = _build_live_google_model(
            ctx.config,
            ctx.api_key,
            max_request_bytes=int(pf["google_request_bound_bytes"]),
        )
    agent: Any = agent_cls(
        model=resolved_model,
        output_type=prompted_output_cls(CatalystTriageBrief),
        retries=0,
        system_prompt=build_catalyst_system_prompt(),
    )
    prompt = build_catalyst_user_prompt(
        ctx.digest,
        issuer_alias=str(pf["issuer_alias"]),
        pit_date=str(pf["pit_date"]),
        sanitized_text=str(pf["sanitized_text"]),
    )
    model_settings = build_submit_model_settings(ctx.config)
    if not is_google:
        result = agent.run_sync(prompt, model_settings=model_settings)
        brief = result.output
        if not isinstance(brief, CatalystTriageBrief):
            brief = CatalystTriageBrief.model_validate(brief)
        usage_dict = extract_usage_for_decimal_meter(
            result.usage, provider=ctx.config.provider, model=ctx.config.model
        )
        return {
            "brief": brief.model_dump(mode="json"),
            "usage": usage_dict,
            **extract_provider_run_facts(result),
        }

    # Google. One model request per run, whatever the agent would otherwise do.
    usage_limits = pydantic_ai_mod.UsageLimits(request_limit=1)
    if ctx.model_override is not None:
        # A model was supplied by the caller: no provider is called, so nothing is reserved.
        result = agent.run_sync(prompt, model_settings=model_settings, usage_limits=usage_limits)
        brief = result.output
        if not isinstance(brief, CatalystTriageBrief):
            brief = CatalystTriageBrief.model_validate(brief)
        settled_at = (ctx.clock or _utc_now)()
        return {
            "brief": brief.model_dump(mode="json"),
            "usage": extract_usage_for_decimal_meter(result.usage, provider="google"),
            **extract_provider_run_facts(result),
            "google_response": extract_google_response_facts(
                result, requested_model=ctx.config.model
            ),
            "stop_flags": [],
            "pool_ledger": None,
            "settled_at_utc": _format_utc_timestamp(settled_at),
        }

    # The winning filing reservation owns this budget. Settle in the paid step
    # before any telemetry, budget reporting or receipt handling can fail.
    if ctx.google_funding is None or guard is None:
        raise RuntimeError("Missing funded Google reservation")
    ledger, reservation = ctx.google_funding
    clock = ctx.clock or _utc_now
    settle_usd: Decimal = reservation.amount_usd
    settle_source: UsageSource = USAGE_SOURCE_WORST_CASE
    stop_flags: list[str] = []
    usage_dict = None
    facts: dict[str, Any] = {}
    brief = None
    brief_validation_error: str | None = None
    settlement = None
    result = None
    settle_now: datetime | None = None
    # A failed response still consumes its reservation. Prepare an unmeasured observation
    # before dispatch so even usage extraction errors leave a receipt.
    telemetry = compute_prompt_cache_telemetry(
        None,
        provider="google",
        model=ctx.config.model,
        cache_ttl=GOOGLE_IMPLICIT_CACHE,
        is_warmup=ctx.config.is_single_shot_cold_cache,
    )
    provider_facts = extract_provider_run_facts(None)
    try:
        try:
            with warnings.catch_warnings():
                # Pydantic AI answers a failed usage extraction with zero tokens and a warning.
                warnings.simplefilter(
                    "error", category=pydantic_ai_mod.UsageExtractionFailedWarning
                )
                result = agent.run_sync(
                    prompt, model_settings=model_settings, usage_limits=usage_limits
                )
            brief = result.output
            if not isinstance(brief, CatalystTriageBrief):
                brief = CatalystTriageBrief.model_validate(brief)
            # Capture ONE settlement instant for assessment, ledger settlement, and telemetry.
            settle_now = clock()
            provider_facts = extract_provider_run_facts(result)
            settle_usd, settle_source, stop_flags, usage_dict, facts, telemetry = (
                _assess_google_response(
                    result,
                    config=ctx.config,
                    guard=guard,
                    reserved_usd=reservation.amount_usd,
                    as_of=settle_now,
                )
            )
            brief_flag, brief_validation_error = _validate_fresh_brief_binding(
                brief.model_dump(mode="json"),
                allow_postwall_live=ctx.config.allow_postwall_live,
                expected_filing_id=ctx.digest.filing_id,
            )
            if brief_flag is not None:
                if brief_flag not in stop_flags:
                    stop_flags.append(brief_flag)
                settle_usd = reservation.amount_usd
                settle_source = USAGE_SOURCE_WORST_CASE
        except Exception as exc:
            stop_reason, http_status = classify_paid_call_failure(exc)
            raise PaidCallStoppedError(
                f"The funded Gemini call stopped ({stop_reason}); its reserve "
                f"{reservation.entry_id} is settled at the reserved worst case and nothing is "
                f"retried: {type(exc).__name__}",
                stop_reason=stop_reason,
                http_status=http_status,
            ) from exc
    finally:
        if settle_now is None:
            settle_now = clock()
        provider_time = provider_facts["provider_event_at_utc"]
        ahead = provider_time is not None and datetime.fromisoformat(provider_time) > settle_now
        settlement = ledger.settle(
            reservation, amount_usd=settle_usd, usage_source=settle_source, now=settle_now
        )
        meter_receipt = publish_genai_meter_observation(
            telemetry,
            workload="sec_catalyst",
            observation_id=f"edgar-catalyst-{reservation.entry_id}",
            receipt_dir=ctx.config.genai_meter_receipt_dir,
            provider_event_at_utc=None if ahead else provider_time,
            now_utc=settle_now,
        )
        meter_receipt["provider_time_used"] = provider_time is not None and not ahead
        if ahead:
            meter_receipt["provider_time_rejected_reason"] = "after_settlement"
    if settlement.above_reserve:
        stop_flags.append("settle_above_reserve")
    if (
        ctx.config.daily_budget_usd is not None
        and ctx.config.prior_daily_spend_usd + settle_usd > ctx.config.daily_budget_usd
    ):
        stop_flags.append("daily_budget_exceeded")
    submit_payload: dict[str, Any] = {
        "brief": brief.model_dump(mode="json"),
        "usage": usage_dict,
        **provider_facts,
        "google_response": facts,
        "stop_flags": stop_flags,
        "genai_meter_receipt": meter_receipt,
        "pool_ledger": {**reservation.to_dict(), **settlement.to_dict()},
        "settled_at_utc": _format_utc_timestamp(settle_now),
    }
    if brief_validation_error is not None:
        submit_payload["brief_validation_error"] = brief_validation_error
    return submit_payload


def _run_emit_step_impl(run_token: str, sub: dict[str, Any]) -> dict[str, Any]:
    ctx = _ACTIVE_WORKFLOW_CONTEXTS[run_token]
    brief = CatalystTriageBrief.model_validate(sub["brief"])
    brief_dict = brief.model_dump(mode="json")
    brief_flag, brief_err = _validate_fresh_brief_binding(
        brief_dict,
        allow_postwall_live=ctx.config.allow_postwall_live,
        expected_filing_id=ctx.digest.filing_id,
    )
    resolved_cache_ttl: Literal["5m", "1h", "24h", "implicit"] = (
        ("5m" if ctx.config.cache_instructions_ttl == "none" else ctx.config.cache_instructions_ttl)
        if ctx.config.provider == "anthropic"
        else GOOGLE_IMPLICIT_CACHE
        if ctx.config.provider == "google"
        else "24h"
    )
    raw_settled_at = sub.get("settled_at_utc")
    emit_now = (
        _parse_aware_utc_timestamp(raw_settled_at, field_name="settled_at_utc")
        if raw_settled_at is not None
        else (ctx.clock or _utc_now)()
    )
    telemetry = compute_prompt_cache_telemetry(
        sub["usage"],
        provider=ctx.config.provider,
        model=ctx.config.model,
        is_batch=False,
        cache_ttl=resolved_cache_ttl,
        is_warmup=ctx.config.is_single_shot_cold_cache,
        prior_daily_spend_usd=ctx.config.prior_daily_spend_usd,
        as_of=emit_now,
    )
    pool_balance = dict(ctx.preflight.get("pool_balance") or {})
    request_count = sub.get("request_count")
    run_context: dict[str, Any] = {
        "prefix_digest_sha256": ctx.preflight.get("prefix_digest_sha256"),
        "request_count": request_count,
        "single_shot_cache_exempt": is_single_shot_cache_exempt(request_count),
        "pool_label": pool_balance.get("pool_label"),
        "balance_source": pool_balance.get("balance_source"),
        "provider_request_id": sub.get("provider_request_id"),
        "provider_response_id": sub.get("provider_response_id"),
    }
    # A TestModel result must never be published as provider usage.
    meter_receipt = sub.get("genai_meter_receipt") or publish_genai_meter_observation(
        telemetry,
        workload="sec_catalyst",
        observation_id=f"edgar-catalyst-{ctx.idem_digest[:40]}",
        receipt_dir=resolve_genai_meter_receipt_dir(ctx.config.genai_meter_receipt_dir)
        if ctx.model_override is None
        else None,
        provider_event_at_utc=sub.get("provider_event_at_utc"),
    )
    # MLflow and OTel logging can fail for reasons that have nothing to do with the call (the
    # tracking server is down). That is recorded and gives a status that is not OK; it is not
    # raised, because raising here would leave the paid call RESERVED with no receipt.
    mlflow_uri = resolve_live_mlflow_tracking_uri(ctx.config.mlflow_tracking_uri)
    try:
        obs = _emit_otel_and_mlflow(
            config=ctx.config,
            telemetry=telemetry,
            idem_digest=ctx.idem_digest,
            brief=brief,
            span_exporter=ctx.span_exporter,
            metric_reader=ctx.metric_reader,
            mlflow_logger=ctx.mlflow_logger,
            run_context=run_context,
        )
        status = "OK"
    except Exception as exc:
        obs = build_failed_telemetry_observability(exc, mlflow_tracking_uri=mlflow_uri)
        status = TELEMETRY_FAILED_STATUS
    # A stop flag from the paid call outranks a telemetry failure. The status is not OK, so the
    # unit and the Dagster op both exit non-zero, and the call is recorded, never repeated.
    stop_flags = [str(flag) for flag in (sub.get("stop_flags") or [])]
    if brief_flag is not None and brief_flag not in stop_flags:
        stop_flags.append(brief_flag)
    brief_validation_error = sub.get("brief_validation_error") or brief_err
    if not stop_flags and status == "OK":
        expected_pf_idem = ctx.preflight.get("idempotency_digest_sha256")
        if (
            not isinstance(ctx.idem_digest, str)
            or not _SHA256_HEX_RE.fullmatch(ctx.idem_digest)
            or (
                expected_pf_idem is not None
                and (
                    ctx.idem_digest != str(expected_pf_idem)
                    or ctx.idem_digest != compute_v2_filing_idempotency_digest(ctx.digest.filing_id)
                )
            )
        ):
            stop_flags.append("idempotency_digest_mismatch")
        if ctx.config.run_id is not None and (
            not isinstance(ctx.config.run_id, str) or not ctx.config.run_id.strip()
        ):
            stop_flags.append("invalid_run_id")
    if stop_flags:
        status = f"{STOPPED_STATUS_PREFIX}{stop_flags[0].upper()}"
    elif meter_receipt.get("error") or (
        ctx.model_override is None and not meter_receipt.get("written")
    ):
        status = "METER_FAILED"
    receipt = {
        "schema_version": (
            "tier0.edgar-catalyst-workflow.v2"
            if ctx.config.provider == "google"
            else "tier0.edgar-catalyst-workflow.v1"
        ),
        "status": status,
        "deduplicated": False,
        "filing_id": ctx.digest.filing_id,
        "offline": ctx.model_override is not None,
        "run_id": ctx.config.run_id,
        "idempotency_digest_sha256": ctx.idem_digest,
        "dbos_workflow_id": ctx.idem_digest if ctx.use_dbos else None,
        "advisory_only": brief.advisory.advisory_only,
        "order_eligible": brief.advisory.order_eligible,
        "brief": brief_dict,
        "telemetry": telemetry.to_dict(),
        "observability": obs,
        **run_context,
        "pool_balance": pool_balance,
        "transport": ctx.preflight.get("transport"),
        "genai_meter_receipt": meter_receipt,
    }
    if ctx.config.provider == "google":
        receipt["stop_flags"] = stop_flags
        receipt["pool_ledger"] = sub.get("pool_ledger")
        receipt["pool_ledger_preflight"] = ctx.preflight.get("pool_ledger_preflight")
        receipt["google_response"] = sub.get("google_response")
        receipt["projected_worst_case_usd"] = ctx.preflight.get("projected_worst_case_usd")
    elif stop_flags:
        receipt["stop_flags"] = stop_flags
    if brief_validation_error is not None:
        receipt["brief_validation_error"] = str(brief_validation_error)
    ctx.register.mark_completed(ctx.idem_digest, receipt, now=emit_now)
    if ctx.config.out_receipt_path is not None:
        _write_atomic_readonly_json(ctx.config.out_receipt_path, receipt)
    return receipt


def _get_or_register_dbos_workflow() -> tuple[Any, Any, Callable[[str], dict[str, Any]]]:
    """Register module-level DBOS @step/@workflow once BEFORE DBOS.launch()."""
    global _DBOS_REGISTERED_WORKFLOW
    dbos_mod = importlib.import_module("dbos")
    dbos_cls = dbos_mod.DBOS
    set_wf_id = dbos_mod.SetWorkflowID
    if _DBOS_REGISTERED_WORKFLOW is None:
        preflight_step = dbos_cls.step(retries_allowed=False)(_run_preflight_step_impl)
        submit_step = dbos_cls.step(retries_allowed=False)(_run_submit_step_impl)
        emit_step = dbos_cls.step(retries_allowed=False)(_run_emit_step_impl)

        # max_recovery_attempts=0 is the lowest DBOS 3.7.0 takes: the first run counts as
        # attempt 1 and a recovery dispatch is dead-lettered once attempts pass 0 + 1, so an
        # interrupted workflow is never executed again (and its paid step with it).
        @dbos_cls.workflow(max_recovery_attempts=0)
        def _edgar_catalyst_dbos_workflow(run_token: str) -> dict[str, Any]:
            pf_out = preflight_step(run_token)
            sub_out = submit_step(run_token, pf_out)
            return emit_step(run_token, sub_out)

        _DBOS_REGISTERED_WORKFLOW = _edgar_catalyst_dbos_workflow
    return dbos_cls, set_wf_id, _DBOS_REGISTERED_WORKFLOW


def run_edgar_catalyst_workflow(
    digest: SecFilingDigest,
    config: WorkflowRunConfig,
    *,
    model_override: Any = None,
    api_key: str | None = None,
    span_exporter: SpanExporter | None = None,
    metric_reader: MetricReader | None = None,
    mlflow_logger: Callable[[dict[str, Any]], tuple[str, str]] | None = None,
    use_dbos: bool = True,
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Run the SEC filing workflow using the dependencies resolved in uv.lock.

    A run with no `model_override` is funded: it will call the provider. `clock` supplies the
    UTC time the ledger's month and day are read from; it defaults to the system clock.
    """
    # Fail-closed validation BEFORE opening DBOS or touching any state.
    resolve_live_mlflow_tracking_uri(config.mlflow_tracking_uri)
    if not isinstance(digest, SecFilingDigest) or not is_dataclass(digest):
        raise TypeError("Expected a SecFilingDigest dataclass instance")
    digest = replace(digest, filing_id=_stable_filing_id(digest.filing_id))
    if config.run_id is None:
        config = replace(config, run_id=uuid.uuid4().hex)
    elif not isinstance(config.run_id, str) or not config.run_id.strip():
        raise ValueError(
            f"WorkflowRunConfig.run_id must be a non-empty string, got {config.run_id!r}"
        )
    else:
        config = replace(config, run_id=config.run_id.strip())
    now_fn = clock or _utc_now
    run_now = now_fn()
    preflight = _preflight_validate(digest, config, now=run_now)
    idem_digest = str(preflight["idempotency_digest_sha256"])
    funded = model_override is None
    if not funded:
        if type(model_override) is not importlib.import_module("pydantic_ai.models.test").TestModel:
            raise ValueError("Only a Pydantic AI TestModel object may be used offline")
        if config.emit_live_telemetry:
            raise ValueError("A TestModel cannot emit live telemetry")
    elif config.provider != "google":
        raise PermissionError("Only Google credits have a funded pool")

    if funded and config.state_dir is None:
        # A paid invocation must never use a temporary register that disappears on exit.
        config = replace(config, state_dir=resolve_pool_ledger_dir() / "edgar_catalyst_state")
    if config.state_dir is None:
        temp_dir_ctx: tempfile.TemporaryDirectory[str] | None = tempfile.TemporaryDirectory(
            prefix="noesis_dbos_"
        )
        state_root = Path(temp_dir_ctx.name)
    else:
        temp_dir_ctx = None
        state_root = Path(config.state_dir)
    state_root.mkdir(parents=True, exist_ok=True)
    register = IdempotencyRegister(state_root / "idempotency_register.sqlite")

    try:
        existing = register.get(idem_digest)
        matched_via: Literal["direct", "legacy"] = "direct"
        if existing is None:
            existing = register.find_legacy(digest, config)
            matched_via = "legacy"
        if existing is not None:
            return _authenticate_existing_record(
                existing,
                digest=digest,
                config=config,
                expected_idem_digest=idem_digest,
                matched_via=matched_via,
                funded=funded,
                now=run_now,
            )

        if funded:
            # After the exit above, which makes no call, and before DBOS opens.
            config = _funded_run_gate(config, preflight, api_key=api_key, now=now_fn())

        run_token = uuid.uuid4().hex
        _ACTIVE_WORKFLOW_CONTEXTS[run_token] = _WorkflowRuntimeContext(
            digest=digest,
            config=config,
            preflight=preflight,
            idem_digest=idem_digest,
            register=register,
            model_override=model_override,
            api_key=api_key,
            span_exporter=span_exporter,
            metric_reader=metric_reader,
            mlflow_logger=mlflow_logger,
            use_dbos=use_dbos,
            clock=clock,
        )
        try:
            if not use_dbos:
                pf_res = _run_preflight_step_impl(run_token)
                sub_res = _run_submit_step_impl(run_token, pf_res)
                fresh_receipt: Any = _run_emit_step_impl(run_token, sub_res)
            else:
                # Register module-level @DBOS.step/@DBOS.workflow BEFORE DBOS.launch().
                dbos_cls, set_wf_id, dbos_wf = _get_or_register_dbos_workflow()

                dbos_sqlite = (state_root / "dbos_edgar_catalyst.sqlite").resolve()
                dbos_cfg: Any = {
                    "name": "noesis_edgar_catalyst_workflow",
                    "system_database_url": f"sqlite:///{dbos_sqlite}",
                }
                with suppress(Exception):
                    dbos_cls.destroy()
                dbos_cls(config=dbos_cfg)
                dbos_cls.launch()
                try:
                    # DBOS persists failures under the stable workflow id. A cap refusal
                    # must happen before dispatch so a later timer can still process it.
                    if funded and config.provider == "google":
                        _reserve_filing(_ACTIVE_WORKFLOW_CONTEXTS[run_token])
                    with set_wf_id(idem_digest):
                        fresh_receipt = dbos_wf(run_token)
                finally:
                    with suppress(Exception):
                        dbos_cls.destroy()

            if not isinstance(fresh_receipt, Mapping):
                raise RuntimeError("EDGAR workflow fresh execution returned non-mapping receipt")
            if fresh_receipt.get("status") == "OK":
                validate_fresh_edgar_workflow_receipt(
                    fresh_receipt,
                    expected_filing_id=digest.filing_id,
                    expected_idempotency_digest=idem_digest,
                    expected_run_id=config.run_id,
                    allow_postwall_live=config.allow_postwall_live,
                )
            return dict(fresh_receipt)
        finally:
            _ACTIVE_WORKFLOW_CONTEXTS.pop(run_token, None)
    finally:
        if temp_dir_ctx is not None:
            temp_dir_ctx.cleanup()


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edgar_catalyst_workflow",
        description=(
            "Fail-closed off-hot-path SEC EDGAR catalyst triage CLI "
            "(advisory_only=True, order_eligible=False, live_execution_enabled=False)."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=("google",),
        default="google",
        help="Banked-API provider family (default: google).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Frontier model ID (default resolved via provider/env policy).",
    )
    parser.add_argument(
        "--daily-budget-usd",
        default="20.00",
        help="Positive finite Decimal daily USD spend cap (default: 20.00).",
    )
    parser.add_argument(
        "--filing-json",
        type=Path,
        default=None,
        help="Optional JSON file with a SecFilingDigest payload for durable workflow execution.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate model, Decimal budget, transport, and prefix digest with zero egress.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint aligned with banked_api_sota workloads.json command templates."""
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    provider: GenAiProvider = cast(GenAiProvider, args.provider)
    try:
        raw_budget = Decimal(str(args.daily_budget_usd).strip())
    except InvalidOperation:
        print(
            json.dumps(
                {
                    "ok": False,
                    "error": f"Invalid --daily-budget-usd value: {args.daily_budget_usd!r}",
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 2
    try:
        daily_budget = _validate_required_daily_budget_usd(raw_budget)
        model = resolve_edgar_catalyst_model(args.model, provider=provider)
        pricing = resolve_model_pricing(provider, model)
        transport = resolve_banked_api_transport()
        mlflow_uri = resolve_live_mlflow_tracking_uri(None)
        config = WorkflowRunConfig(
            daily_budget_usd=daily_budget,
            provider=provider,
            model=model,
            mlflow_tracking_uri=mlflow_uri,
            transport=transport.mode,
        )
        prefix_digest = compute_workflow_prefix_digest(config)
        if args.dry_run or args.filing_json is None:
            payload = {
                "ok": True,
                "mode": "dry_run_preflight",
                "framework": FRAMEWORK_LABEL,
                "provider": provider,
                "model": model,
                "daily_budget_usd": str(daily_budget),
                "transport": transport.mode,
                "mlflow_tracking_uri": mlflow_uri,
                "prefix_digest_sha256": prefix_digest,
                "pricing_input_usd_per_1m": str(pricing.input_usd_per_1m),
                "pricing_output_usd_per_1m": str(pricing.output_usd_per_1m),
                "advisory_only": True,
                "order_eligible": False,
                "broker_eligible": False,
                "live_execution_enabled": False,
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
            return 0

        raw_filing = json.loads(args.filing_json.read_text(encoding="utf-8"))
        if not isinstance(raw_filing, Mapping):
            raise ValueError("--filing-json must contain a JSON object matching SecFilingDigest")
        digest = SecFilingDigest(
            filing_id=str(raw_filing["filing_id"]),
            ticker=str(raw_filing["ticker"]),
            form_type=str(raw_filing["form_type"]),
            filing_date=str(raw_filing["filing_date"]),
            excerpt_text=str(raw_filing["excerpt_text"]),
            items=tuple(str(item) for item in raw_filing.get("items", ())),
        )
        receipt = run_edgar_catalyst_workflow(digest, config)
        print(json.dumps(receipt, indent=2, sort_keys=True, default=str))
        return 0 if receipt.get("status") == "OK" else 1
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "advisory_only": True,
                    "order_eligible": False,
                    "live_execution_enabled": False,
                },
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        return 1


__all__ = [
    "AdvisoryDirective",
    "CatalystTriageBrief",
    "DEFAULT_DEDUP_RECEIPT_MAX_AGE_SECONDS",
    "DEFAULT_EXPERIMENT_NAME",
    "DEFAULT_GOOGLE_MODEL_ID",
    "DEFAULT_MLFLOW_URI",
    "DEFAULT_MODEL_ID",
    "DEFAULT_OTEL_METRICS_URL",
    "DEFAULT_OTEL_TRACES_URL",
    "DEDUP_RECEIPT_MAX_FUTURE_SKEW_SECONDS",
    "DailyBudgetExceededError",
    "EDGAR_CATALYST_MODEL_ENV",
    "EDGAR_RESERVATION_BOUNDARY_MARGIN_SECONDS",
    "FRAMEWORK_LABEL",
    "FRONTIER_GOOGLE_MODEL_ID",
    "IdempotencyRegister",
    "POOL_FLOOR_USD",
    "POOL_LEDGER_JOB",
    "PaidCallStoppedError",
    "PaidRequestLimitError",
    "PreWallViolationError",
    "SUPPORTED_EDGAR_RECEIPT_SCHEMA_VERSIONS",
    "SingleRequestGuard",
    "WorkflowRunConfig",
    "build_catalyst_system_prompt",
    "build_catalyst_user_prompt",
    "build_submit_model_settings",
    "classify_paid_call_failure",
    "compute_filing_idempotency_digest",
    "compute_google_request_bound_bytes",
    "compute_v2_filing_idempotency_digest",
    "compute_workflow_prefix_digest",
    "extract_google_response_facts",
    "extract_provider_run_facts",
    "extract_usage_for_decimal_meter",
    "resolve_banked_api_transport",
    "resolve_edgar_catalyst_model",
    "resolve_live_mlflow_tracking_uri",
    "run_edgar_catalyst_workflow",
    "validate_authenticated_brief",
    "validate_edgar_reused_receipt_freshness",
    "validate_fresh_edgar_workflow_receipt",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
