"""Producer of the versioned GenAI OTel meter receipt (off the execution hot path).

The paper-farm performance tick reads `<data root>/manifests/genai_otel_meter_receipt.v1.json`
through `tier0_sota.live.performance.validate_genai_meter_receipt` and reports
`genai_telemetry_status`. This module writes that file for the off-hot-path emitters
(`evals/edgar_catalyst_workflow.py`, `scripts/run_promptfoo_live.py`) without importing
`tier0_sota`.

What a reader can rely on:
- `content_sha256` binds the source identity, the three receipt clocks, the observations and the
  batch lifecycles, using the same canonical JSON the consumer recomputes.
- The receipt clocks are never later than the write. The consumer caps receipt age at 3600 s, so a
  receipt is `valid` for at most an hour after the run that wrote it and `stale` afterwards.
- A write keeps an earlier observation only if the earlier receipt verifies, has the same
  `source_id`, and that observation's own `observed_at_utc` is within `max_age_seconds` of the
  new source clock. Each kept observation keeps its original `observed_at_utc`.
- Observation `attributes` carry only the consumer's low-cardinality keys. Request IDs, prefix
  digests and pool labels do not belong here.
- The directory is never guessed: an explicit argument, then `TIER0_GENAI_METER_RECEIPT_DIR`,
  then `<TIER0_DATA_ROOT>/manifests` when that variable is set. With none of them, nothing is
  written.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from collections.abc import Generator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from evals.decimal_meter import (
    GenAiProvider,
    PromptCacheTelemetry,
    canonicalize_genai_model_label,
    resolve_otel_genai_provider_name,
)

try:  # POSIX advisory lock; absent on Windows, where the two writers never overlap.
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - exercised only on non-POSIX hosts
    _fcntl = None  # type: ignore[assignment]

GENAI_METER_RECEIPT_FILENAME: str = "genai_otel_meter_receipt.v1.json"
GENAI_METER_RECEIPT_SCHEMA: str = "tier0.genai-otel-meter-receipt.v1"
OTEL_GENAI_SEMCONV_VERSION: str = "0.66b2"
DEFAULT_RECEIPT_MAX_AGE_SECONDS: int = 3600
MAX_RECEIPT_OBSERVATIONS: int = 256
RECEIPT_DIR_ENV: str = "TIER0_GENAI_METER_RECEIPT_DIR"
DATA_ROOT_ENV: str = "TIER0_DATA_ROOT"
OFF_HOT_PATH_EVAL_SOURCE_ID: str = "item500-catalyst-eval"
OFF_HOT_PATH_EVAL_SOURCE_KIND: str = "provider_sync_meter"

# These sets mirror the consumer's allowlists in `tier0_sota.live.performance`. A value outside
# them makes the consumer report `identity_mismatch` or `invalid_observation`.
ALLOWED_RECEIPT_SOURCE_IDS: frozenset[str] = frozenset(
    {"item500-prompt-cache-bank", "item500-catalyst-eval", "item500-dspy-reflect"}
)
ALLOWED_RECEIPT_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "provider_batch_and_stream_meter",
        "provider_batch_meter",
        "provider_stream_meter",
        "provider_sync_meter",
    }
)
ALLOWED_WORKLOADS: frozenset[str] = frozenset(
    {"sec_catalyst", "cross_family_eval", "corpus_audit", "dspy_reflect", "unspecified"}
)
ALLOWED_OPERATIONS: frozenset[str] = frozenset(
    {"chat", "generate_content", "text_completion", "embeddings"}
)
_SECRET_LIKE_PREFIXES: tuple[str, ...] = ("sk-", "sk_", "pk-", "rk-", "ghp_", "xox", "akia", "eyj")

GenAiWorkload = Literal[
    "sec_catalyst", "cross_family_eval", "corpus_audit", "dspy_reflect", "unspecified"
]


def _to_utc_iso(value: datetime | str, *, name: str) -> str:
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError(f"{name} must be timezone-aware")
        return value.astimezone(UTC).isoformat().replace("+00:00", "Z")
    if isinstance(value, str) and value.strip():
        raw = value.strip()
        parsed = datetime.fromisoformat(f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError(f"{name} must include a timezone")
        return parsed.astimezone(UTC).isoformat().replace("+00:00", "Z")
    raise ValueError(f"{name} must be a timezone-aware datetime or a non-empty ISO-8601 string")


def _epoch(iso: str) -> float:
    return datetime.fromisoformat(f"{iso[:-1]}+00:00" if iso.endswith("Z") else iso).timestamp()


def compute_genai_receipt_content_sha256(
    observations: Sequence[Mapping[str, Any]],
    batch_lifecycles: Sequence[Mapping[str, Any]] = (),
    *,
    source_id: str,
    source_kind: str,
    source_generated_at_utc: str,
    published_at_utc: str,
    provider_event_at_utc: str | None = None,
    schema_version: str = GENAI_METER_RECEIPT_SCHEMA,
) -> str:
    """SHA-256 over the canonical JSON the consumer recomputes for `content_sha256`."""
    canonical = json.dumps(
        {
            "schema_version": schema_version,
            "source_id": source_id,
            "source_kind": source_kind,
            "provider_event_at_utc": provider_event_at_utc,
            "source_generated_at_utc": source_generated_at_utc,
            "published_at_utc": published_at_utc,
            "observations": list(observations),
            "batch_lifecycles": list(batch_lifecycles),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        # NaN and Infinity are not JSON: refuse them here, before anything is written.
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def genai_otel_attributes(provider: GenAiProvider, model: str) -> dict[str, str]:
    """Keep the current provider name and the legacy system label identical on every signal."""
    name = resolve_otel_genai_provider_name(provider)
    return {
        "gen_ai.provider.name": name,
        "gen_ai.system": name,
        "gen_ai.request.model": model,
    }


def build_genai_meter_observation(
    telemetry: PromptCacheTelemetry,
    *,
    workload: GenAiWorkload,
    observation_id: str,
    observed_at_utc: datetime | str,
    operation_name: str = "chat",
) -> dict[str, Any]:
    """Build one receipt observation from provider usage telemetry.

    `observation_id` must be stable for the provider call it describes: the consumer deduplicates
    on it, so an observation kept across a later write is not emitted twice.
    """
    if not isinstance(telemetry, PromptCacheTelemetry):
        raise ValueError("telemetry must be a PromptCacheTelemetry")
    if workload not in ALLOWED_WORKLOADS:
        raise ValueError(f"workload must be in {sorted(ALLOWED_WORKLOADS)}, got {workload!r}")
    if operation_name not in ALLOWED_OPERATIONS:
        raise ValueError(
            f"operation_name must be in {sorted(ALLOWED_OPERATIONS)}, got {operation_name!r}"
        )
    obs_id = observation_id.strip() if isinstance(observation_id, str) else ""
    if not obs_id or len(obs_id) > 128 or obs_id.lower().startswith(_SECRET_LIKE_PREFIXES):
        raise ValueError("observation_id must be 1-128 characters and must not look like a secret")

    # One spelling everywhere: the consumer rejects a record whose nested and outer model differ.
    model_label, _ = canonicalize_genai_model_label(
        telemetry.model, provider=telemetry.provider, allow_other_fallback=True
    )
    execution_mode = "batch" if telemetry.is_batch else "sync"
    token_telemetry = telemetry.to_dict()
    token_telemetry["model"] = model_label
    return {
        "semconv_version": OTEL_GENAI_SEMCONV_VERSION,
        "observation_id": obs_id,
        "observed_at_utc": _to_utc_iso(observed_at_utc, name="observed_at_utc"),
        "provider": telemetry.provider,
        "model": model_label,
        "operation_name": operation_name,
        "execution_mode": execution_mode,
        "workload": workload,
        "attributes": {
            **genai_otel_attributes(telemetry.provider, model_label),
            "gen_ai.operation.name": operation_name,
            "tier0.genai.execution_mode": execution_mode,
            "tier0.genai.cache_ttl": telemetry.cache_ttl,
            "tier0.genai.workload": workload,
        },
        "token_telemetry": token_telemetry,
        "batch_lifecycle": None,
        "streaming_rate": None,
    }


def build_genai_meter_receipt(
    observations: Sequence[Mapping[str, Any]],
    *,
    source_generated_at_utc: datetime | str,
    published_at_utc: datetime | str,
    provider_event_at_utc: datetime | str | None = None,
    source_id: str = OFF_HOT_PATH_EVAL_SOURCE_ID,
    source_kind: str = OFF_HOT_PATH_EVAL_SOURCE_KIND,
    max_age_seconds: int = DEFAULT_RECEIPT_MAX_AGE_SECONDS,
) -> dict[str, Any]:
    """Build a receipt whose clocks are ordered provider event <= source <= published."""
    if source_id not in ALLOWED_RECEIPT_SOURCE_IDS:
        raise ValueError(f"source_id must be in {sorted(ALLOWED_RECEIPT_SOURCE_IDS)}")
    if source_kind not in ALLOWED_RECEIPT_SOURCE_KINDS:
        raise ValueError(f"source_kind must be in {sorted(ALLOWED_RECEIPT_SOURCE_KINDS)}")
    if isinstance(max_age_seconds, bool) or not isinstance(max_age_seconds, int):
        raise ValueError("max_age_seconds must be a positive int")
    if max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be a positive int")

    src_iso = _to_utc_iso(source_generated_at_utc, name="source_generated_at_utc")
    pub_iso = _to_utc_iso(published_at_utc, name="published_at_utc")
    prov_iso = (
        _to_utc_iso(provider_event_at_utc, name="provider_event_at_utc")
        if provider_event_at_utc is not None
        else None
    )
    if _epoch(pub_iso) < _epoch(src_iso):
        raise ValueError("published_at_utc cannot precede source_generated_at_utc")
    if prov_iso is not None and _epoch(src_iso) < _epoch(prov_iso):
        raise ValueError("source_generated_at_utc cannot precede provider_event_at_utc")

    serialized: list[dict[str, Any]] = []
    index_by_id: dict[str, int] = {}
    for item in observations:
        if not isinstance(item, Mapping):
            raise ValueError("each observation must be a mapping")
        obs = dict(item)
        obs_id = obs.get("observation_id")
        if isinstance(obs_id, str) and obs_id in index_by_id:
            serialized[index_by_id[obs_id]] = obs
            continue
        if isinstance(obs_id, str):
            index_by_id[obs_id] = len(serialized)
        serialized.append(obs)

    digest = compute_genai_receipt_content_sha256(
        serialized,
        (),
        source_id=source_id,
        source_kind=source_kind,
        source_generated_at_utc=src_iso,
        published_at_utc=pub_iso,
        provider_event_at_utc=prov_iso,
    )
    return {
        "schema_version": GENAI_METER_RECEIPT_SCHEMA,
        "semconv_version": OTEL_GENAI_SEMCONV_VERSION,
        "source_id": source_id,
        "source_kind": source_kind,
        "provider_event_at_utc": prov_iso,
        "source_generated_at_utc": src_iso,
        "published_at_utc": pub_iso,
        "max_age_seconds": max_age_seconds,
        "content_sha256": digest,
        "observations": serialized,
        "batch_lifecycles": [],
    }


def resolve_genai_meter_receipt_dir(
    explicit: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Resolve the receipt directory, or None when nothing names one (never the home default)."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit)
    source = os.environ if env is None else env
    direct = source.get(RECEIPT_DIR_ENV, "").strip()
    if direct:
        return Path(direct)
    data_root = source.get(DATA_ROOT_ENV, "").strip()
    if data_root:
        return Path(data_root) / "manifests"
    return None


def require_genai_meter_receipt_dir(explicit: Path | None = None) -> Path:
    """Check the same lock, directory and atomic-write prerequisites before reserving."""
    directory = resolve_genai_meter_receipt_dir(explicit)
    if directory is None:
        raise PermissionError("A funded run requires an Item 500 meter receipt directory")
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / GENAI_METER_RECEIPT_FILENAME
    with _receipt_lock(directory / f".{target.name}.lock"):
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError("Invalid Item 500 meter receipt target")
        with tempfile.TemporaryFile(dir=directory) as probe:
            probe.write(b"{}")
            probe.flush()
            os.fsync(probe.fileno())
    return directory


def _load_verified_receipt(path: Path, *, source_id: str) -> dict[str, Any] | None:
    """Return the existing receipt only if it is intact and from the same source."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, Mapping) or raw.get("schema_version") != GENAI_METER_RECEIPT_SCHEMA:
        return None
    observations = raw.get("observations")
    batches = raw.get("batch_lifecycles")
    src_iso = raw.get("source_generated_at_utc")
    pub_iso = raw.get("published_at_utc")
    prov_iso = raw.get("provider_event_at_utc")
    kind = raw.get("source_kind")
    if (
        raw.get("source_id") != source_id
        or not isinstance(kind, str)
        or not isinstance(observations, list)
        or not isinstance(batches, list)
        or not isinstance(src_iso, str)
        or not isinstance(pub_iso, str)
        or (prov_iso is not None and not isinstance(prov_iso, str))
    ):
        return None
    try:
        actual = compute_genai_receipt_content_sha256(
            observations,
            batches,
            source_id=source_id,
            source_kind=kind,
            source_generated_at_utc=src_iso,
            published_at_utc=pub_iso,
            provider_event_at_utc=prov_iso,
        )
    except (TypeError, ValueError):
        return None
    return dict(raw) if actual == raw.get("content_sha256") else None


@contextlib.contextmanager
def _receipt_lock(lock_path: Path) -> Generator[None]:
    if _fcntl is None:
        yield
        return
    with lock_path.open("a+", encoding="utf-8") as handle:
        _fcntl.flock(handle.fileno(), _fcntl.LOCK_EX)
        try:
            yield
        finally:
            _fcntl.flock(handle.fileno(), _fcntl.LOCK_UN)


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Write through a sibling temp file and rename, so a reader never sees a partial receipt."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            # Owner-only: the performance tick that reads this runs as the same user.
            os.fchmod(handle.fileno(), 0o600)
            handle.write(
                json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def write_genai_meter_receipt(
    receipt_dir: Path | str,
    observations: Sequence[Mapping[str, Any]],
    *,
    source_generated_at_utc: datetime | str,
    published_at_utc: datetime | str | None = None,
    provider_event_at_utc: datetime | str | None = None,
    source_id: str = OFF_HOT_PATH_EVAL_SOURCE_ID,
    source_kind: str = OFF_HOT_PATH_EVAL_SOURCE_KIND,
    max_age_seconds: int = DEFAULT_RECEIPT_MAX_AGE_SECONDS,
    merge_existing: bool = True,
) -> tuple[Path, dict[str, Any]]:
    """Atomically write the receipt, keeping still-fresh observations of an intact earlier one."""
    published = published_at_utc if published_at_utc is not None else datetime.now(UTC)
    # Validate identity, clocks and payload before touching the disk.
    new_receipt = build_genai_meter_receipt(
        observations,
        source_generated_at_utc=source_generated_at_utc,
        published_at_utc=published,
        provider_event_at_utc=provider_event_at_utc,
        source_id=source_id,
        source_kind=source_kind,
        max_age_seconds=max_age_seconds,
    )
    target_dir = Path(receipt_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / GENAI_METER_RECEIPT_FILENAME

    with _receipt_lock(target_dir / f".{GENAI_METER_RECEIPT_FILENAME}.lock"):
        receipt = new_receipt
        existing = _load_verified_receipt(target, source_id=source_id) if merge_existing else None
        if existing is not None and existing.get("source_kind") == source_kind:
            cutoff = _epoch(new_receipt["source_generated_at_utc"]) - float(max_age_seconds)
            new_ids = {obs.get("observation_id") for obs in new_receipt["observations"]}
            kept: list[dict[str, Any]] = []
            for prior in existing["observations"]:
                if not isinstance(prior, Mapping) or prior.get("observation_id") in new_ids:
                    continue
                observed = prior.get("observed_at_utc")
                try:
                    fresh = isinstance(observed, str) and _epoch(observed) >= cutoff
                except ValueError:
                    fresh = False
                if fresh:
                    kept.append(dict(prior))
            if kept:
                merged = [*kept, *new_receipt["observations"]][-MAX_RECEIPT_OBSERVATIONS:]
                receipt = build_genai_meter_receipt(
                    merged,
                    source_generated_at_utc=new_receipt["source_generated_at_utc"],
                    published_at_utc=new_receipt["published_at_utc"],
                    provider_event_at_utc=new_receipt["provider_event_at_utc"],
                    source_id=source_id,
                    source_kind=source_kind,
                    max_age_seconds=max_age_seconds,
                )
        _write_json_atomic(target, receipt)
    return target, receipt


def publish_genai_meter_observations(
    items: Sequence[tuple[str, PromptCacheTelemetry]],
    *,
    workload: GenAiWorkload,
    receipt_dir: Path | str | None,
    source_generated_at_utc: datetime | str | None = None,
    provider_event_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Publish `(observation_id, telemetry)` pairs in one write and report what happened.

    A failed write never raises: the provider calls these describe are already paid for, so the
    caller's own receipt must still be written. The failure is returned in `error` for that
    receipt and the journal. `skipped_reason` marks a run that names no receipt directory.
    """
    status: dict[str, Any] = {
        "written": False,
        "filename": None,
        "schema_version": GENAI_METER_RECEIPT_SCHEMA,
        "source_id": OFF_HOT_PATH_EVAL_SOURCE_ID,
        "content_sha256": None,
        "observation_count": 0,
        "skipped_reason": None,
        "error": None,
    }
    if receipt_dir is None:
        # Not a failure: an offline run, or a host that names no receipt directory.
        status["skipped_reason"] = "no_receipt_dir"
        return status
    now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    source_clock = source_generated_at_utc if source_generated_at_utc is not None else now
    try:
        observations = [
            build_genai_meter_observation(
                telemetry,
                workload=workload,
                observation_id=observation_id,
                observed_at_utc=source_clock,
            )
            for observation_id, telemetry in items
        ]
        if not observations:
            raise ValueError("no observations to publish")
        path, receipt = write_genai_meter_receipt(
            receipt_dir,
            observations,
            source_generated_at_utc=source_clock,
            published_at_utc=now,
            provider_event_at_utc=provider_event_at_utc,
        )
    except (OSError, TypeError, ValueError) as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
        return status
    status.update(
        written=True,
        filename=path.name,
        content_sha256=receipt["content_sha256"],
        observation_count=len(receipt["observations"]),
    )
    return status


def publish_genai_meter_observation(
    telemetry: PromptCacheTelemetry,
    *,
    workload: GenAiWorkload,
    observation_id: str,
    receipt_dir: Path | str | None,
    source_generated_at_utc: datetime | str | None = None,
    provider_event_at_utc: datetime | str | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Publish one observation; see `publish_genai_meter_observations`."""
    return publish_genai_meter_observations(
        [(observation_id, telemetry)],
        workload=workload,
        receipt_dir=receipt_dir,
        source_generated_at_utc=source_generated_at_utc,
        provider_event_at_utc=provider_event_at_utc,
        now_utc=now_utc,
    )


__all__ = [
    "ALLOWED_RECEIPT_SOURCE_IDS",
    "ALLOWED_RECEIPT_SOURCE_KINDS",
    "ALLOWED_WORKLOADS",
    "DEFAULT_RECEIPT_MAX_AGE_SECONDS",
    "GENAI_METER_RECEIPT_FILENAME",
    "GENAI_METER_RECEIPT_SCHEMA",
    "require_genai_meter_receipt_dir",
    "OFF_HOT_PATH_EVAL_SOURCE_ID",
    "OFF_HOT_PATH_EVAL_SOURCE_KIND",
    "build_genai_meter_observation",
    "build_genai_meter_receipt",
    "compute_genai_receipt_content_sha256",
    "publish_genai_meter_observation",
    "publish_genai_meter_observations",
    "resolve_genai_meter_receipt_dir",
    "write_genai_meter_receipt",
]
