"""Durable Off-Hot-Path Post-Alert Grader Contract (Item 717 / Frozen R5).

Lightweight, zero-network-testable off-hot-path grading workflow combining:
- `$0`-token `DetPreGate` Priority-1 fail-closed bypass BEFORE any classifier call.
- SQLite durable idempotent checkpointing keyed by `(workflow_id, case_id, r5_sha256)`
  with WAL journaling so mid-batch crashes resume cleanly with `duplicate_classifier_calls == 0`.
- Frozen `R5` contract pin (`0f8160b737874aa0e78792e9a975be08c6f9a5dc54ca3e3d88363d278b44c526`).
- Strictly advisory outputs: `order_eligible: Literal[False] = False` enforced on every row.
- Strictly zero LLM/agent/DBOS SDK imports inside `src/tier0_sota/live/` (adheres to
  `no-llm-on-execution-hot-path` AST rule; live Pydantic AI + DBOS classifiers are injected
  explicitly from off-hot-path entrypoints when live API credentials are supplied).
- Delete-to-Add removal trigger: this stdlib `sqlite3` WAL checkpoint layer is a lightweight
  zero-dependency daemon bridge slated for removal once the upstream `Pydantic AI + DBOS`
  live workflow runtime (`Item 712`) replaces the standalone daemon grading loop.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tier0_sota.live.alert_pregate import (
    AlertTelemetryPacketV3,
    DetPreGate,
    PreGateMode,
    is_adverse_dilution_sec_flag,
    is_exempt_sec_flag,
)
from tier0_sota.live.xs_ranker import classify_h128_advisory_band

FROZEN_R5_PROGRAM_SHA256: Final[str] = (
    "0f8160b737874aa0e78792e9a975be08c6f9a5dc54ca3e3d88363d278b44c526"
)
MAX_CLEAN_SPREAD_BPS: Final[float] = 150.0

GradedVerdictLabel = Literal[
    "BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
    "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP",
    "DEFER_LOW_PF_NOISE_FILTER",
    "ADMIT_HIGH_PF_FOLLOWTHROUGH",
]

SemanticClassifierFn = Callable[[AlertTelemetryPacketV3], "PostAlertGradedVerdict"]


class PostAlertGradedVerdict(BaseModel):
    """Frozen post-alert graded verdict (strictly non-order-eligible)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    verdict: GradedVerdictLabel
    order_eligible: Literal[False] = False
    rationale: str = Field(min_length=1)
    pregate_bypass: bool
    case_id: str = Field(min_length=1)
    r5_sha256: str = Field(default=FROZEN_R5_PROGRAM_SHA256, min_length=64, max_length=64)
    reason_codes: tuple[str, ...] = ()
    from_checkpoint: bool = False


class BatchGradeReport(BaseModel):
    """Durable batch grading audit summary proving crash-recovery idempotency."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    workflow_id: str = Field(min_length=1)
    mode: PreGateMode
    r5_sha256: str = Field(min_length=64, max_length=64)
    total_items: int = Field(ge=0)
    pregate_bypasses: int = Field(ge=0)
    classifier_calls_this_run: int = Field(ge=0)
    checkpoint_hits: int = Field(ge=0)
    total_completed_classifier_calls: int = Field(ge=0)
    duplicate_classifier_calls: int = Field(ge=0)
    idempotency_verified: bool
    verdicts: tuple[PostAlertGradedVerdict, ...]
    order_eligible: Literal[False] = False


def classify_r5_deterministic_offline(packet: AlertTelemetryPacketV3) -> PostAlertGradedVerdict:
    """Offline deterministic `R5` classifier matching frozen `H128` + SEC/microstructure rules.

    Explicitly respects `EXEMPT_SEC_FLAGS` (`STRAIGHT_DEBT_424B5`, `WKSI_S3ASR_ROUTINE`)
    and `H128` anti-chase orientation (`xs_pct_rank_sec` never gates ADMIT/DEFER).
    """
    band = classify_h128_advisory_band(
        trigger_family=packet.trigger_family,
        session_bucket=packet.session_bucket,
        xs_pct_rank_1m=packet.xs_pct_rank_1m,
        xs_rank_jump_3m=packet.xs_rank_jump_3m,
        vwap_dist_atr=packet.vwap_dist_atr,
        rvol_at_time=packet.rvol_at_time,
        day_event_crowding_count=packet.day_event_crowding_count,
        xs_pct_rank_sec=packet.xs_pct_rank_sec,
    )

    adverse_sec = is_adverse_dilution_sec_flag(packet.sec_flag)
    exempt_sec = is_exempt_sec_flag(packet.sec_flag)

    if packet.halt_proximity_flag:
        return PostAlertGradedVerdict(
            verdict="SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP",
            order_eligible=False,
            rationale=f"Halt proximity microstructure trap on {packet.symbol} ({band}).",
            pregate_bypass=False,
            case_id=packet.case_id,
            reason_codes=("HALT_PROXIMITY_TRAP", band),
        )

    if adverse_sec:
        return PostAlertGradedVerdict(
            verdict="SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP",
            order_eligible=False,
            rationale=f"Adverse SEC dilution flag {packet.sec_flag} on {packet.symbol}.",
            pregate_bypass=False,
            case_id=packet.case_id,
            reason_codes=("ADVERSE_DILUTION_SEC_FLAG", packet.sec_flag),
        )

    if packet.spread_bps > MAX_CLEAN_SPREAD_BPS:
        return PostAlertGradedVerdict(
            verdict="SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP",
            order_eligible=False,
            rationale=f"Wide spread microstructure trap ({packet.spread_bps:.1f} bps).",
            pregate_bypass=False,
            case_id=packet.case_id,
            reason_codes=("WIDE_SPREAD_TRAP", band),
        )

    if band == "CLIMAX_CHASE_EXHAUSTION":
        return PostAlertGradedVerdict(
            verdict="SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP",
            order_eligible=False,
            rationale=(
                f"H128 anti-chase climax exhaustion on {packet.symbol} "
                f"(xs_pct_rank_1m={packet.xs_pct_rank_1m:.3f}, "
                f"xs_rank_jump_3m={packet.xs_rank_jump_3m:.3f})."
            ),
            pregate_bypass=False,
            case_id=packet.case_id,
            reason_codes=("H128_CLIMAX_EXHAUSTION",),
        )

    if band in ("ANTICHASE_CAUTION", "CROWDED_DAY_DEFER", "DAEMON_5S_DEFER"):
        return PostAlertGradedVerdict(
            verdict="DEFER_LOW_PF_NOISE_FILTER",
            order_eligible=False,
            rationale=f"H128 deterministic noise filter deferral ({band}) on {packet.symbol}.",
            pregate_bypass=False,
            case_id=packet.case_id,
            reason_codes=(band,),
        )

    sec_note = f" (exempt SEC flag {packet.sec_flag})" if exempt_sec else ""
    return PostAlertGradedVerdict(
        verdict="ADMIT_HIGH_PF_FOLLOWTHROUGH",
        order_eligible=False,
        rationale=(
            f"Calm non-chased H128 follow-through candidate on {packet.symbol}{sec_note} "
            f"(xs_pct_rank_1m={packet.xs_pct_rank_1m:.3f}, "
            f"crowding={packet.day_event_crowding_count})."
        ),
        pregate_bypass=False,
        case_id=packet.case_id,
        reason_codes=(band, "EXEMPT_SEC_FLAG") if exempt_sec else (band,),
    )


_VERDICT_RESTRICTIVENESS: Final[dict[str, int]] = {
    "ADMIT_HIGH_PF_FOLLOWTHROUGH": 0,
    "DEFER_LOW_PF_NOISE_FILTER": 1,
    "SUPPRESS_EXHAUSTION_OR_MICROSTRUCTURE_TRAP": 2,
    "BLOCK_GOVERNANCE_OR_PIT_VIOLATION": 3,
}


def _compute_packet_evidence_sha256(packet: AlertTelemetryPacketV3) -> str:
    """Hash classification-relevant packet fields (excluding observer-latency age/skew)."""
    payload = packet.model_dump(mode="json")
    payload.pop("alert_age_sec", None)
    payload.pop("clock_skew_sec", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _try_packet_evidence_sha256(
    payload: Mapping[str, Any] | str | bytes | AlertTelemetryPacketV3,
    decision_packet: AlertTelemetryPacketV3 | None,
) -> str | None:
    """Extract classification evidence digest for schema-valid packets, even when pregate blocks."""
    if decision_packet is not None:
        return _compute_packet_evidence_sha256(decision_packet)
    try:
        if isinstance(payload, AlertTelemetryPacketV3):
            return _compute_packet_evidence_sha256(payload)
        if isinstance(payload, (str, bytes)):
            parsed = json.loads(payload)
        elif isinstance(payload, Mapping):
            parsed = payload
        else:
            return None
        validated = AlertTelemetryPacketV3.model_validate(parsed)
        return _compute_packet_evidence_sha256(validated)
    except Exception:  # noqa: BLE001
        return None


def _derive_fallback_case_id(payload: Any, idx: int) -> str:
    if isinstance(payload, AlertTelemetryPacketV3):
        return payload.case_id
    if isinstance(payload, Mapping):
        raw = payload.get("case_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    digest = hashlib.sha256(f"{idx}:{payload!r}".encode()).hexdigest()[:12]
    return f"UNPARSEABLE_{idx}_{digest}"


def _resolve_pregate_case_id(
    decision_case_id: str,
    payload: Mapping[str, Any] | str | bytes | AlertTelemetryPacketV3,
    idx: int,
) -> str:
    if decision_case_id not in ("MALFORMED_JSON", "INVALID_PAYLOAD_TYPE", "UNKNOWN_CASE"):
        return decision_case_id
    return _derive_fallback_case_id(payload, idx)


def _build_pregate_block_verdict(
    *,
    case_id: str,
    reason_codes: tuple[str, ...],
    r5_sha256: str,
) -> PostAlertGradedVerdict:
    return PostAlertGradedVerdict(
        verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
        order_eligible=False,
        rationale=(
            "Deterministic $0-token DetPreGate block: " + ", ".join(reason_codes)
            if reason_codes
            else "Deterministic $0-token DetPreGate block"
        ),
        pregate_bypass=True,
        case_id=case_id,
        r5_sha256=r5_sha256,
        reason_codes=reason_codes,
        from_checkpoint=False,
    )


def _validate_classifier_verdict(
    raw_verdict: PostAlertGradedVerdict | Mapping[str, Any],
    *,
    packet: AlertTelemetryPacketV3,
    r5_sha256: str,
) -> PostAlertGradedVerdict:
    validated = PostAlertGradedVerdict.model_validate(
        raw_verdict.model_dump() if isinstance(raw_verdict, PostAlertGradedVerdict) else raw_verdict
    )
    if validated.case_id != packet.case_id:
        raise ValueError(
            f"Classifier returned mismatched case_id: "
            f"expected {packet.case_id!r}, got {validated.case_id!r}"
        )
    if validated.pregate_bypass:
        raise ValueError("Semantic classifier output must set pregate_bypass=False")
    return validated.model_copy(update={"r5_sha256": r5_sha256, "from_checkpoint": False})


def grade_packets_in_memory(
    *,
    payloads: Sequence[Mapping[str, Any] | str | bytes | AlertTelemetryPacketV3],
    mode: PreGateMode = "prospective_paper",
    classifier: SemanticClassifierFn | None = None,
    r5_sha256: str = FROZEN_R5_PROGRAM_SHA256,
) -> tuple[PostAlertGradedVerdict, ...]:
    """Single-SSOT non-persistent DetPreGate + Frozen-R5 batch grader.

    Shares identical fail-closed pre-gate blocking, fallback case-ID resolution,
    classifier output validation, and `r5_sha256` stamping with
    ``DurableAlertBatchGrader.grade_batch`` without requiring a SQLite checkpoint DB.
    """
    if len(r5_sha256) != 64:
        raise ValueError(f"r5_sha256 must be a 64-char hex digest, got {r5_sha256!r}")
    pregate = DetPreGate(mode=mode)
    clf = classifier or classify_r5_deterministic_offline
    verdicts: list[PostAlertGradedVerdict] = []
    for idx, payload in enumerate(payloads):
        decision = pregate.evaluate(payload, mode=mode)
        case_id = _resolve_pregate_case_id(decision.case_id, payload, idx)
        if decision.blocked or decision.packet is None:
            verdicts.append(
                _build_pregate_block_verdict(
                    case_id=case_id,
                    reason_codes=decision.reason_codes,
                    r5_sha256=r5_sha256,
                )
            )
            continue
        raw_verdict = clf(decision.packet)
        verdicts.append(
            _validate_classifier_verdict(
                raw_verdict,
                packet=decision.packet,
                r5_sha256=r5_sha256,
            )
        )
    return tuple(verdicts)


class DurableAlertBatchGrader:
    """Idempotent SQLite-checkpointed off-hot-path post-alert grader."""

    def __init__(
        self,
        checkpoint_db_path: str | Path,
        *,
        mode: PreGateMode = "prewall_pit",
        classifier: SemanticClassifierFn | None = None,
        r5_sha256: str = FROZEN_R5_PROGRAM_SHA256,
    ) -> None:
        if len(r5_sha256) != 64:
            raise ValueError(f"r5_sha256 must be a 64-char hex digest, got {r5_sha256!r}")
        self._db_path = Path(checkpoint_db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._pregate = DetPreGate(mode=mode)
        self._mode: PreGateMode = mode
        self._classifier = classifier
        self._r5_sha256 = r5_sha256
        self._init_schema()

    @property
    def checkpoint_db_path(self) -> Path:
        return self._db_path

    @property
    def r5_sha256(self) -> str:
        return self._r5_sha256

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self._db_path))
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=FULL")
        return con

    def _init_schema(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS alert_grade_checkpoints (
                    workflow_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    r5_sha256 TEXT NOT NULL,
                    verdict_json TEXT NOT NULL,
                    pregate_bypass INTEGER NOT NULL,
                    completed_classifier_calls INTEGER NOT NULL DEFAULT 0,
                    created_at_utc TEXT NOT NULL,
                    evidence_sha256 TEXT,
                    PRIMARY KEY (workflow_id, case_id, r5_sha256)
                )
                """
            )
            cols = {
                str(r[1])
                for r in con.execute("PRAGMA table_info(alert_grade_checkpoints)").fetchall()
            }
            if "evidence_sha256" not in cols:
                con.execute("ALTER TABLE alert_grade_checkpoints ADD COLUMN evidence_sha256 TEXT")

    def _load_checkpoint(
        self,
        con: sqlite3.Connection,
        *,
        workflow_id: str,
        case_id: str,
    ) -> tuple[PostAlertGradedVerdict, bool, str | None] | None:
        row = con.execute(
            """
            SELECT verdict_json, pregate_bypass, evidence_sha256
            FROM alert_grade_checkpoints
            WHERE workflow_id = ? AND case_id = ? AND r5_sha256 = ?
            """,
            (workflow_id, case_id, self._r5_sha256),
        ).fetchone()
        if row is None:
            return None

        def _strict_float(token: str) -> float:
            val = float(token)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite JSON float: {token!r}")
            return val

        def _strict_const(token: str) -> Any:
            raise ValueError(f"Non-finite JSON constant: {token!r}")

        try:
            parsed = json.loads(
                str(row[0]), parse_float=_strict_float, parse_constant=_strict_const
            )
            verdict = PostAlertGradedVerdict.model_validate(parsed)
        except (json.JSONDecodeError, ValidationError, TypeError, ValueError, OverflowError) as exc:
            raise RuntimeError(
                f"Corrupt checkpoint verdict_json for workflow_id={workflow_id!r}, "
                f"case_id={case_id!r}: {exc}"
            ) from exc
        ev_sha = str(row[2]) if row[2] is not None else None
        return verdict.model_copy(update={"from_checkpoint": True}), bool(row[1]), ev_sha

    def _store_checkpoint(
        self,
        con: sqlite3.Connection,
        *,
        workflow_id: str,
        verdict: PostAlertGradedVerdict,
        completed_classifier_calls: int,
        evidence_sha256: str | None = None,
    ) -> PostAlertGradedVerdict:
        if completed_classifier_calls < 0:
            raise ValueError(
                "completed_classifier_calls must be non-negative, "
                f"got {completed_classifier_calls!r}"
            )
        prev_iso = con.isolation_level
        own_tx = not con.in_transaction
        if own_tx:
            con.isolation_level = None
            con.execute("BEGIN IMMEDIATE")
        try:
            existing = self._load_checkpoint(con, workflow_id=workflow_id, case_id=verdict.case_id)
            eff_verdict = verdict.model_copy(update={"from_checkpoint": False})
            eff_ev_sha = evidence_sha256
            kept_existing = False
            if existing is not None:
                ex_verdict, _ex_bypass, ex_ev_sha = existing
                is_legacy_forming = (
                    ex_verdict.pregate_bypass and "UNCONFIRMED_BAR" in ex_verdict.reason_codes
                )
                if not is_legacy_forming:
                    ex_rank = _VERDICT_RESTRICTIVENESS.get(ex_verdict.verdict, 0)
                    new_rank = _VERDICT_RESTRICTIVENESS.get(eff_verdict.verdict, 0)
                    if new_rank < ex_rank:
                        # Atomically preserve strictly more restrictive verdict under write lock
                        # while still recording completed_classifier_calls duplicate accounting.
                        eff_verdict = ex_verdict.model_copy(update={"from_checkpoint": False})
                        eff_ev_sha = ex_ev_sha
                        kept_existing = True
                    elif eff_ev_sha is None:
                        eff_ev_sha = ex_ev_sha

            stored_payload = eff_verdict.model_dump_json()
            now_iso = datetime.now(tz=UTC).isoformat()
            con.execute(
                """
                INSERT INTO alert_grade_checkpoints (
                    workflow_id,
                    case_id,
                    r5_sha256,
                    verdict_json,
                    pregate_bypass,
                    completed_classifier_calls,
                    created_at_utc,
                    evidence_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workflow_id, case_id, r5_sha256) DO UPDATE SET
                    verdict_json = excluded.verdict_json,
                    pregate_bypass = excluded.pregate_bypass,
                    completed_classifier_calls =
                        alert_grade_checkpoints.completed_classifier_calls
                        + excluded.completed_classifier_calls,
                    evidence_sha256 = COALESCE(
                        excluded.evidence_sha256, alert_grade_checkpoints.evidence_sha256
                    )
                """,
                (
                    workflow_id,
                    eff_verdict.case_id,
                    self._r5_sha256,
                    stored_payload,
                    1 if eff_verdict.pregate_bypass else 0,
                    completed_classifier_calls,
                    now_iso,
                    eff_ev_sha,
                ),
            )
            if own_tx:
                con.execute("COMMIT")
            else:
                con.commit()
        except BaseException:
            if own_tx and con.in_transaction:
                con.execute("ROLLBACK")
            raise
        finally:
            if own_tx:
                con.isolation_level = prev_iso
        return eff_verdict.model_copy(update={"from_checkpoint": kept_existing})

    def _query_workflow_call_totals(
        self,
        con: sqlite3.Connection,
        *,
        workflow_id: str,
    ) -> tuple[int, int]:
        totals_row = con.execute(
            """
            SELECT
                COALESCE(SUM(completed_classifier_calls), 0),
                COALESCE(SUM(CASE WHEN completed_classifier_calls > 1
                                  THEN completed_classifier_calls - 1 ELSE 0 END), 0)
            FROM alert_grade_checkpoints
            WHERE workflow_id = ? AND r5_sha256 = ?
            """,
            (workflow_id, self._r5_sha256),
        ).fetchone()
        total_completed = int(totals_row[0]) if totals_row is not None else 0
        duplicate_calls = int(totals_row[1]) if totals_row is not None else 0
        return total_completed, duplicate_calls

    def record_classifier_verdict(
        self,
        *,
        workflow_id: str,
        verdict: PostAlertGradedVerdict,
    ) -> int:
        """Atomically record a completed classifier invocation and return its call count.

        Used to persist real classifier completions via SQLite WAL UPSERT so duplicate
        invocations for the same `(workflow_id, case_id, r5_sha256)` idempotency key
        genuinely increment `completed_classifier_calls` above `1`.
        """
        if not workflow_id or not workflow_id.strip():
            raise ValueError("workflow_id must be a non-empty string")
        if verdict.pregate_bypass:
            raise ValueError("Semantic classifier output must set pregate_bypass=False")

        normalized = verdict.model_copy(
            update={"r5_sha256": self._r5_sha256, "from_checkpoint": False}
        )
        with self._connect() as con:
            self._store_checkpoint(
                con,
                workflow_id=workflow_id,
                verdict=normalized,
                completed_classifier_calls=1,
            )
            row = con.execute(
                """
                SELECT completed_classifier_calls
                FROM alert_grade_checkpoints
                WHERE workflow_id = ? AND case_id = ? AND r5_sha256 = ?
                """,
                (workflow_id, normalized.case_id, self._r5_sha256),
            ).fetchone()
            return int(row[0]) if row is not None else 0

    def get_workflow_call_totals(self, *, workflow_id: str) -> tuple[int, int]:
        """Return `(total_completed_classifier_calls, duplicate_classifier_calls)` for workflow."""
        if not workflow_id or not workflow_id.strip():
            raise ValueError("workflow_id must be a non-empty string")
        with self._connect() as con:
            return self._query_workflow_call_totals(con, workflow_id=workflow_id)

    def grade_batch(
        self,
        *,
        workflow_id: str,
        payloads: Sequence[Mapping[str, Any] | str | bytes | AlertTelemetryPacketV3],
    ) -> BatchGradeReport:
        """Grade a batch of alert packets with `$0`-token pre-gate bypass and SQLite resume."""
        if not workflow_id or not workflow_id.strip():
            raise ValueError("workflow_id must be a non-empty string")

        verdicts: list[PostAlertGradedVerdict] = []
        pregate_bypasses = 0
        classifier_calls_this_run = 0
        checkpoint_hits = 0

        with self._connect() as con:
            for idx, payload in enumerate(payloads):
                # Step 1: Deterministic `$0`-token pre-gate ALWAYS runs first.
                decision = self._pregate.evaluate(payload, mode=self._mode)
                case_id = _resolve_pregate_case_id(decision.case_id, payload, idx)

                if decision.blocked or decision.packet is None:
                    pregate_bypasses += 1
                    block_verdict = _build_pregate_block_verdict(
                        case_id=case_id,
                        reason_codes=decision.reason_codes,
                        r5_sha256=self._r5_sha256,
                    )
                    # Provisional forming-bar blocks must never poison confirmed checkpoints.
                    if "UNCONFIRMED_BAR" in decision.reason_codes:
                        verdicts.append(block_verdict)
                        continue

                    block_ev_sha = _try_packet_evidence_sha256(payload, decision.packet)
                    existing_block = self._load_checkpoint(
                        con, workflow_id=workflow_id, case_id=case_id
                    )
                    if (
                        existing_block is not None
                        and existing_block[0].verdict == "BLOCK_GOVERNANCE_OR_PIT_VIOLATION"
                        and "UNCONFIRMED_BAR" not in existing_block[0].reason_codes
                        and (existing_block[2] is not None or block_ev_sha is None)
                    ):
                        verdicts.append(existing_block[0])
                        continue

                    persisted_block = self._store_checkpoint(
                        con,
                        workflow_id=workflow_id,
                        verdict=block_verdict,
                        completed_classifier_calls=0,
                        evidence_sha256=block_ev_sha,
                    )
                    verdicts.append(persisted_block)
                    continue

                # Step 2: Check SQLite checkpoint BEFORE invoking semantic classifier.
                packet = decision.packet
                curr_evidence_sha = _compute_packet_evidence_sha256(packet)
                existing = self._load_checkpoint(
                    con, workflow_id=workflow_id, case_id=packet.case_id
                )
                if existing is not None and not (
                    existing[0].pregate_bypass and "UNCONFIRMED_BAR" in existing[0].reason_codes
                ):
                    cached_verdict, _cached_bypass, cached_ev_sha = existing
                    if cached_ev_sha is not None and cached_ev_sha == curr_evidence_sha:
                        checkpoint_hits += 1
                        verdicts.append(cached_verdict)
                        continue
                    # Evidence changed on replay (e.g. newly asserted halt_proximity_flag=True):
                    # enforce monotone restrictive upgrade without duplicate classifier calls.
                    fresh_det = classify_r5_deterministic_offline(packet)
                    cached_rank = _VERDICT_RESTRICTIVENESS.get(cached_verdict.verdict, 0)
                    fresh_rank = _VERDICT_RESTRICTIVENESS.get(fresh_det.verdict, 0)
                    if fresh_rank > cached_rank:
                        restricted = fresh_det.model_copy(
                            update={"r5_sha256": self._r5_sha256, "from_checkpoint": False}
                        )
                        persisted_restricted = self._store_checkpoint(
                            con,
                            workflow_id=workflow_id,
                            verdict=restricted,
                            completed_classifier_calls=0,
                            evidence_sha256=curr_evidence_sha,
                        )
                        verdicts.append(persisted_restricted)
                        continue
                    checkpoint_hits += 1
                    verdicts.append(cached_verdict)
                    continue

                # Step 3: Invoke injected off-hot-path semantic classifier.
                if self._classifier is None:
                    raise RuntimeError(
                        "No off-hot-path semantic classifier configured. Supply an explicit "
                        "injected classifier (e.g. Pydantic AI + DBOS off-hot-path runner or "
                        "classify_r5_deterministic_offline for offline verification)."
                    )

                raw_verdict = self._classifier(packet)
                classifier_calls_this_run += 1

                final_verdict = _validate_classifier_verdict(
                    raw_verdict,
                    packet=packet,
                    r5_sha256=self._r5_sha256,
                )
                persisted_verdict = self._store_checkpoint(
                    con,
                    workflow_id=workflow_id,
                    verdict=final_verdict,
                    completed_classifier_calls=1,
                    evidence_sha256=curr_evidence_sha,
                )
                verdicts.append(persisted_verdict)

            total_completed, duplicate_calls = self._query_workflow_call_totals(
                con, workflow_id=workflow_id
            )

        idempotency_ok = duplicate_calls == 0 and all(v.order_eligible is False for v in verdicts)
        return BatchGradeReport(
            workflow_id=workflow_id,
            mode=self._mode,
            r5_sha256=self._r5_sha256,
            total_items=len(payloads),
            pregate_bypasses=pregate_bypasses,
            classifier_calls_this_run=classifier_calls_this_run,
            checkpoint_hits=checkpoint_hits,
            total_completed_classifier_calls=total_completed,
            duplicate_classifier_calls=duplicate_calls,
            idempotency_verified=idempotency_ok,
            verdicts=tuple(verdicts),
        )


__all__ = [
    "FROZEN_R5_PROGRAM_SHA256",
    "MAX_CLEAN_SPREAD_BPS",
    "BatchGradeReport",
    "DurableAlertBatchGrader",
    "GradedVerdictLabel",
    "PostAlertGradedVerdict",
    "SemanticClassifierFn",
    "classify_r5_deterministic_offline",
    "grade_packets_in_memory",
]
