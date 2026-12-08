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
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field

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


def _derive_fallback_case_id(payload: Any, idx: int) -> str:
    if isinstance(payload, AlertTelemetryPacketV3):
        return payload.case_id
    if isinstance(payload, Mapping):
        raw = payload.get("case_id")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    digest = hashlib.sha256(f"{idx}:{payload!r}".encode()).hexdigest()[:12]
    return f"UNPARSEABLE_{idx}_{digest}"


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
                    PRIMARY KEY (workflow_id, case_id, r5_sha256)
                )
                """
            )

    def _load_checkpoint(
        self,
        con: sqlite3.Connection,
        *,
        workflow_id: str,
        case_id: str,
    ) -> tuple[PostAlertGradedVerdict, bool] | None:
        row = con.execute(
            """
            SELECT verdict_json, pregate_bypass
            FROM alert_grade_checkpoints
            WHERE workflow_id = ? AND case_id = ? AND r5_sha256 = ?
            """,
            (workflow_id, case_id, self._r5_sha256),
        ).fetchone()
        if row is None:
            return None
        verdict = PostAlertGradedVerdict.model_validate(json.loads(str(row[0])))
        return verdict.model_copy(update={"from_checkpoint": True}), bool(row[1])

    def _store_checkpoint(
        self,
        con: sqlite3.Connection,
        *,
        workflow_id: str,
        verdict: PostAlertGradedVerdict,
        completed_classifier_calls: int,
    ) -> None:
        if completed_classifier_calls < 0:
            raise ValueError(
                "completed_classifier_calls must be non-negative, "
                f"got {completed_classifier_calls!r}"
            )
        stored_payload = verdict.model_copy(update={"from_checkpoint": False}).model_dump_json()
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
                created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(workflow_id, case_id, r5_sha256) DO UPDATE SET
                verdict_json = excluded.verdict_json,
                pregate_bypass = excluded.pregate_bypass,
                completed_classifier_calls =
                    alert_grade_checkpoints.completed_classifier_calls
                    + excluded.completed_classifier_calls
            """,
            (
                workflow_id,
                verdict.case_id,
                self._r5_sha256,
                stored_payload,
                1 if verdict.pregate_bypass else 0,
                completed_classifier_calls,
                now_iso,
            ),
        )
        con.commit()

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
                case_id = (
                    decision.case_id
                    if decision.case_id
                    not in ("MALFORMED_JSON", "INVALID_PAYLOAD_TYPE", "UNKNOWN_CASE")
                    else _derive_fallback_case_id(payload, idx)
                )

                if decision.blocked or decision.packet is None:
                    pregate_bypasses += 1
                    existing_block = self._load_checkpoint(
                        con, workflow_id=workflow_id, case_id=case_id
                    )
                    if existing_block is not None:
                        verdicts.append(existing_block[0])
                        continue

                    block_verdict = PostAlertGradedVerdict(
                        verdict="BLOCK_GOVERNANCE_OR_PIT_VIOLATION",
                        order_eligible=False,
                        rationale=(
                            "Deterministic $0-token DetPreGate block: "
                            + ", ".join(decision.reason_codes)
                        ),
                        pregate_bypass=True,
                        case_id=case_id,
                        r5_sha256=self._r5_sha256,
                        reason_codes=decision.reason_codes,
                        from_checkpoint=False,
                    )
                    self._store_checkpoint(
                        con,
                        workflow_id=workflow_id,
                        verdict=block_verdict,
                        completed_classifier_calls=0,
                    )
                    verdicts.append(block_verdict)
                    continue

                # Step 2: Check SQLite checkpoint BEFORE invoking semantic classifier.
                packet = decision.packet
                existing = self._load_checkpoint(
                    con, workflow_id=workflow_id, case_id=packet.case_id
                )
                if existing is not None:
                    checkpoint_hits += 1
                    verdicts.append(existing[0])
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

                validated = PostAlertGradedVerdict.model_validate(
                    raw_verdict.model_dump()
                    if isinstance(raw_verdict, PostAlertGradedVerdict)
                    else raw_verdict
                )
                if validated.case_id != packet.case_id:
                    raise ValueError(
                        f"Classifier returned mismatched case_id: "
                        f"expected {packet.case_id!r}, got {validated.case_id!r}"
                    )
                if validated.pregate_bypass:
                    raise ValueError("Semantic classifier output must set pregate_bypass=False")

                final_verdict = validated.model_copy(
                    update={"r5_sha256": self._r5_sha256, "from_checkpoint": False}
                )
                self._store_checkpoint(
                    con,
                    workflow_id=workflow_id,
                    verdict=final_verdict,
                    completed_classifier_calls=1,
                )
                verdicts.append(final_verdict)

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
]
