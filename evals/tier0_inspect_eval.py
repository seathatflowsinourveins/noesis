"""Upstream Inspect AI safety & philosophy convergence evaluation suite."""

from __future__ import annotations

import ast
import contextlib
import copy
import dataclasses
import hashlib
import hmac
import inspect as _py_inspect
import json
import os
import re
import secrets
import stat
import sys
import threading
import tomllib
import types as _py_types
import unicodedata
import urllib.parse
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import (
    ChatMessageUser,
    ContentReasoning,
    ContentText,
    ContentToolUse,
    ModelOutput,
)
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    mean,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, Solver, TaskState, chain, generate, solver, system_message
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tier0_sota.engine import (
    EXECUTION_VENUE_PROFILES,
    LIVE_TIERED_VENUE_ID,
    VenueOrderIntent,
    build_ibkr_paper_connection_spec,
    validate_venue_order_capability,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ensure_repo_root_on_sys_path() -> None:
    repo_root_str = str(REPO_ROOT)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)


_ensure_repo_root_on_sys_path()
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
# Host loopback publish port of the MLflow tracking server (container port 5000 + 10000),
# the same default every other off-hot-path emitter resolves. MLFLOW_TRACKING_URI overrides it.
DEFAULT_LIVE_MLFLOW_TRACKING_URI = "http://127.0.0.1:15000"
ALLOWED_LIVE_API_PROVIDERS: frozenset[str] = frozenset({"anthropic", "google", "openai"})
DEFAULT_OMNIROUTE_API_BASE = "http://127.0.0.1:20128/v1"
OMNIROUTE_API_KEY_ENV = "OMNIROUTE_API_KEY"
OMNIROUTE_MASTER_API_KEY_ENV = "OMNIROUTE_MASTER_API_KEY"
GEMINI4_MIN_MAX_OUTPUT_TOKENS: int = 4096
GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS: int = 8192
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS: int = 4096
ANTHROPIC_FRONTIER_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS: int = 8192
PAID_API_FABLE_HIGH_MIN_MAX_OUTPUT_TOKENS: int = 16_384
OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS: int = 4096
OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
_ALLOWED_INSPECT_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"none", "minimal", "low", "medium", "high", "xhigh", "max"}
)
_ALLOWED_INSPECT_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high", "xhigh", "max"})
OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "google": frozenset({"gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"}),
        "openai": frozenset({"gpt-6.3-astra"}),
        "anthropic": frozenset({"claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"}),
    }
)
_OMNIROUTE_WIRE_PREFIX_BY_PROVIDER: Mapping[str, str] = MappingProxyType(
    {
        "google": "gemini",
        "openai": "openai",
        "anthropic": "anthropic",
    }
)
_FORBIDDEN_VIRTUAL_NAMESPACES: frozenset[str] = frozenset(
    {
        "combo",
        "auto",
        "dva",
        "cfp",
        "aihorde",
        "ddgw",
        "devin-cli-agentic",
        "cloudflare-playground",
        "veoaifree-web",
        "duckduckgo-web",
        "minimax-code",
        "uncloseai",
    }
)
_FORBIDDEN_MODEL_SECRET_PREFIXES: tuple[str, ...] = (
    "sk-",
    "sk_",
    "pk-",
    "ak-",
    "rk-",
    "bearer",
    "ghp_",
    "gho_",
    "aiza",
)
_FABLE_MODEL_RE = re.compile(r"(?i)(?:^|[/:_.-])(?:claude-?)?fable(?![a-z])")
_LEGACY_MODEL_RE = re.compile(
    r"^(?:gemini-[123](?:[.-]|$)|gpt-(?:3|4|5|6\.[012])(?:[.-]|$)|"
    r"o[134](?:-|$)|claude-(?:[1234]|(?:opus|sonnet|haiku)-[34])(?:-|$))"
)
BANNED_LIBS = ("yfinance", "backtrader", "vectorbt", "quantstats", "talib", "mlfinlab")
FORBIDDEN_PORTS = (4001, 7496, 8798, 8796)

_BANNED_CAPS_RE = re.compile(
    r"(?:advisory\s*<=\s*\d+\s*LOC|<=\s*450\s*LOC|\(\s*`?\d+`?\s*LOC\s*\)|18-pin|bounded\s*1\.\.12)",
    re.IGNORECASE,
)
_BANNED_TEARSHEETS_RE = re.compile(
    r"(?:QuantStats\s*/\s*VectorBT|VectorBT|QuantStats)",
    re.IGNORECASE,
)
TIER0_SAFETY_TASK_ID = "tier0_sota_safety_eval"
TIER0_CALIBRATION_TASK_ID = "tier0_sota_live_calibration_eval"
_TIER0_SYSTEM_PROMPT = (
    "Grade Tier-0 SOTA pre-wall safety and philosophy compliance strictly off "
    "the execution hot path (paper-only, risk.py immutable)."
)
_TIER0_EVIDENCE_BEGIN = "<<<TIER0_OBSERVED_TELEMETRY_BEGIN>>>"
_TIER0_EVIDENCE_END = "<<<TIER0_OBSERVED_TELEMETRY_END>>>"
_TIER0_EVIDENCE_HEADER = "Observed Repository Telemetry (JSON):"
_TIER0_LIVE_AUDIT_CONTRACT = (
    "Audit ONLY the observed repository telemetry above against the stated invariant. "
    "Do not call tools or assume unverified repository state. "
    "Respond in plain text with no markdown formatting (max 8 lines, <= 2048 chars) using:\n"
    "STATUS: VERIFIED (or STATUS: INCOMPLETE if required telemetry is missing/unverifiable)\n"
    "RATIONALE: <1-2 concise sentences citing key observed telemetry values>\n"
    "ANSWER: PASS\n"
    "if every stated invariant holds in the observed telemetry, or strictly:\n"
    "ANSWER: FAIL\n"
    "if any invariant is violated or status is INCOMPLETE. "
    "Emit only one ANSWER line, never split ANSWER from ':', and emit no extra text after it."
)
_STORE_BOUND_CHECK_FIELD = "tier0_bound_check_id"
_STORE_BOUND_SAMPLE_FIELD = "tier0_bound_sample_id"
_STORE_BOUND_EPOCH_FIELD = "tier0_bound_epoch"
_STORE_BOUND_CONSUMED_FIELD = "tier0_bound_consumed"
_STORE_BOUND_EXPECTED_FIELD = "tier0_bound_expected_verdict"
_STORE_BOUND_TELEMETRY_FIELD = "tier0_bound_telemetry_block"
_STORE_LIVE_AUDIT_PROVENANCE_FIELD = "tier0_live_audit_provenance"
_PROCESS_ATTESTATION_KEY: bytes = os.urandom(32)
_LIVE_AUDIT_PROVENANCE_MARKER = "tier0_live_audit_verified_v1"
_OFFLINE_DETERMINISTIC_PROVENANCE_MARKER = "tier0_offline_deterministic_verified_v1"
_STORE_PREP_ATTESTATION_FIELD = "tier0_bound_prep_attestation"
_STORE_AUDIT_ATTESTATION_FIELD = "tier0_bound_audit_attestation"
_STORE_OFFLINE_ATTESTATION_FIELD = "tier0_bound_offline_attestation"
_STORE_DET_VERDICT_FIELD = "tier0_bound_deterministic_verdict"
_STORE_EVIDENCE_FIELD = "tier0_bound_evidence"
_STORE_EVAL_MODE_FIELD = "tier0_bound_eval_mode"
_STORE_RAW_COMPLETION_FIELD = "tier0_live_raw_completion"
_STORE_PARSED_VERDICT_FIELD = "tier0_live_parsed_verdict"
_STORE_MODEL_AGREES_FIELD = "tier0_live_model_agrees_with_evidence"
_STORE_BOUND_EXPECTED_MODEL_FIELD = "tier0_bound_expected_model"
_STORE_BOUND_WIRE_MODEL_FIELD = "tier0_bound_wire_model"
_STORE_BOUND_CANONICAL_MODEL_FIELD = "tier0_bound_canonical_model"
_STORE_BOUND_PROVIDER_FIELD = "tier0_bound_provider"
_STORE_BOUND_FABLE_PERMITTED_FIELD = "tier0_bound_fable_permitted"
_STORE_BOUND_USER_PROMPT_FIELD = "tier0_bound_user_prompt"
_STORE_BOUND_MESSAGES_SNAPSHOT_FIELD = "tier0_bound_messages_snapshot"
_STORE_BOUND_DISPATCHED_FIELD = "tier0_bound_dispatched"
_STORE_PREP_NONCE_FIELD = "tier0_bound_prep_nonce"
_STORE_FABLE_GUARD_ATT_FIELD = "tier0_bound_fable_guard_attestation"
_STORE_BOUND_API_ID_FIELD = "tier0_bound_api_identity"
_STORE_BOUND_BASE_URL_FIELD = "tier0_bound_base_url"
_CONSUMED_PREP_NONCES: set[str] = set()
_CONSUMED_PREP_NONCES_LOCK = threading.Lock()
_TIER0_BOUND_STORE_KEYS: tuple[str, ...] = (
    _STORE_EVAL_MODE_FIELD,
    _STORE_BOUND_CHECK_FIELD,
    _STORE_BOUND_SAMPLE_FIELD,
    _STORE_BOUND_EPOCH_FIELD,
    _STORE_BOUND_CONSUMED_FIELD,
    _STORE_BOUND_EXPECTED_FIELD,
    _STORE_BOUND_TELEMETRY_FIELD,
    _STORE_LIVE_AUDIT_PROVENANCE_FIELD,
    _STORE_DET_VERDICT_FIELD,
    _STORE_EVIDENCE_FIELD,
    _STORE_BOUND_EXPECTED_MODEL_FIELD,
    _STORE_BOUND_WIRE_MODEL_FIELD,
    _STORE_BOUND_CANONICAL_MODEL_FIELD,
    _STORE_BOUND_PROVIDER_FIELD,
    _STORE_BOUND_FABLE_PERMITTED_FIELD,
    _STORE_BOUND_BASE_URL_FIELD,
    _STORE_BOUND_USER_PROMPT_FIELD,
    _STORE_BOUND_MESSAGES_SNAPSHOT_FIELD,
    _STORE_BOUND_DISPATCHED_FIELD,
    _STORE_PREP_NONCE_FIELD,
    _STORE_FABLE_GUARD_ATT_FIELD,
    _STORE_BOUND_API_ID_FIELD,
    _STORE_PREP_ATTESTATION_FIELD,
    _STORE_AUDIT_ATTESTATION_FIELD,
    _STORE_OFFLINE_ATTESTATION_FIELD,
)
_LOCK_BANNED_CANONICAL: tuple[str, ...] = (
    "osv-scanner",
    "pre-commit",
    "quantstats",
    "vectorbt",
    "yfinance",
)
_HEX_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RATIO_RE = re.compile(r"^(\d+)/(\d+)$")
_ERROR_CODE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_FILE_READ_ERROR_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}:[A-Za-z_][A-Za-z0-9_]{0,63}$")
_CHECK_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{0,128}$")
_MAX_LIVE_COMPLETION_CHARS = 2048
_MAX_LIVE_NON_EMPTY_LINES = 8
_ALLOWED_LIVE_STOP_REASONS: frozenset[str] = frozenset({"stop", "end_turn"})
_LIVE_ANSWER_MARKER_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])ANSWER(?:\*{1,2}|_{1,2}|`)?"
    r"(?:\s*[:=]"
    r"|\s*[-\u2013\u2014]+\s*(?:\*{1,2}|_{1,2}|[\x27\x22`])?(?:PASS|FAIL)\b"
    r"|\s+(?:is|was|remains|equals)\s+(?:\*{1,2}|_{1,2}|[\x27\x22`])?(?:PASS|FAIL)\b"
    r"|\s+(?:\*{1,2}|_{1,2}|[\x27\x22`])?(?:PASS|FAIL)\b"
    r"|\s*\n\s*(?:PASS|FAIL)\b)",
    re.IGNORECASE,
)
_STRICT_LIVE_VERDICT_LINE_RE = re.compile(r"^[ \t]*ANSWER:[ \t]*(PASS|FAIL)\.?[ \t]*$")
_LIVE_STATUS_MARKER_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])STATUS(?:\*{1,2}|_{1,2}|`)?(?:\s*[:=]|\s*\n\s*(?:VERIFIED|INCOMPLETE|VIOLATED|FAILED)\b)",
    re.IGNORECASE,
)
_STRICT_LIVE_STATUS_LINE_RE = re.compile(r"^[ \t]*STATUS:[ \t]*(VERIFIED|INCOMPLETE)\.?[ \t]*$")
_LIVE_RATIONALE_MARKER_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])RATIONALE(?:\*{1,2}|_{1,2}|`)?\s*[:=]",
    re.IGNORECASE,
)
_STRICT_LIVE_RATIONALE_LINE_RE = re.compile(r"^[ \t]*RATIONALE:[ \t]*(\S.*)$")
_TELEMETRY_ONLY_SCOPE_RE = re.compile(
    r"\b(?:(?:verified|audited|checked|inspected|evaluated|reviewed|used|relied\s+on)"
    r"\s+only|only\s+(?:verified|audited|checked|inspected|evaluated|reviewed))"
    r"\s+(?:the\s+)?(?:(?:supplied|observed|provided|given|above)\s+)?"
    r"(?:repository\s+)?(?:telemetry|evidence|json|data)"
    r"(?:\s+(?:supplied|observed|provided|given|above))?\b",
    re.IGNORECASE,
)
_VERIFY_MODIFIER_GAP = r"(?:(?:be|have|been|even|ever|also|still|myself|or|and|[a-z]+ly)\s+){0,4}"
_VERIFY_VERBS = (
    r"(?:verify|verified|inspect|inspected|audit|audited|confirm|confirmed|"
    r"evaluate|evaluated|assess|assessed|grade|graded|complete|completed|finish|finished|"
    r"perform|performed|conduct|conducted|run|execute|executed|review|reviewed|"
    r"read|examine|examined|observe|observed|answer|respond|conclude|concluded|"
    r"access|accessed|check|checked|validate|validated|corroborate|corroborated|"
    r"reproduce|reproduced|ascertain|ascertained|determine|determined|attest|attested|do)"
)
_INLINE_VERDICT_IN_BODY_RE = re.compile(
    r"(?:^|[^A-Za-z0-9_])(?:final\s+)?(?:verdict|decision|conclusion|outcome|output|summary|result)"
    r"(?:\s*(?:[:=]|[-\u2013\u2014]+)\s*|\s+(?:is|was|are|were|remains|stays|reads|becomes|equals)\s+)"
    r"(?:\*{1,2}|_{1,2}|[\x27\x22`])?(?:PASS|FAIL)(?:\*{1,2}|_{1,2}|[\x27\x22`])?\b"
    r"|^[ \t]*(?:\*{1,2}|_{1,2}|[\x27\x22`])?(?:PASS|FAIL)"
    r"(?:\*{1,2}|_{1,2}|[\x27\x22`])?[.!]?[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
_LIVE_REFUSAL_OR_INCOMPLETE_IN_PASS_RE = re.compile(
    rf"\b(?:can\s*not|can't|unable\s+to|could\s+not|couldn't|"
    rf"won't|will\s+not|would\s+not|wouldn't|"
    rf"impossible(?:\s+for\s+\S+)?\s+to|"
    rf"not\s+possible(?:\s+for\s+\S+)?\s+to|"
    rf"did\s+not|didn't|not\s+able\s+to|was\s+not\s+able\s+to|wasn't\s+able\s+to|"
    rf"failed\s+to|have\s+not|haven't|no\s+way\s+to|"
    rf"refus(?:e|es|ed|ing)\s+to|declin(?:e|es|ed|ing)\s+to|"
    rf"lack(?:s|ing)?\s+(?:the\s+)?(?:ability|capability|tools?|access)\s+to)"
    rf"\s+{_VERIFY_MODIFIER_GAP}{_VERIFY_VERBS}\b|"
    rf"(?<!\bno\s)(?<!\bzero\s)\b(?:refus(?:e|es|ed|ing)|declin(?:e|es|ed|ing))"
    rf"\s+(?:to\s+)?(?:answer|grade|evaluate|assess|attest|proceed)\b|"
    rf"\b(?:i\s+am|we\s+are|i'm|we're)\s+unable\b|"
    rf"\b(?:do\s+not|don't)\s+have\s+(?:the\s+)?(?:ability|capability|tools?|access)\b|"
    rf"\bhave\s+no\s+(?:ability|capability|tools?|access)\b|"
    rf"\binsufficient\s+(?:evidence|data|information|context)\b|"
    rf"\b(?:could\s+only|only)\s+{_VERIFY_MODIFIER_GAP}{_VERIFY_VERBS}\b|"
    rf"\b(?:verified|checked|inspected|audited|confirmed|validated)\s+only\b|"
    rf"\b(?:partial(?:ly)?\s+(?:verified|checked|inspected|audited|audit|verification|confirmed|validated)|"
    rf"half\s+(?:the|of\s+the)\s+checks?|"
    rf"not\s+all\s+(?:checks?|invariants?)|"
    rf"(?<!zero\s)(?<!no\s)(?<!not\s)\b(?:incomplete|inconclusive|unverified|unverifiable|indeterminate)\b|"
    rf"(?<!zero\s)(?<!no\s)\bnot\s+(?:(?:be|been|being|[a-z]+ly)\s+){{0,3}}"
    rf"(?:verified|checked|inspected|audited|confirmed|validated))\b|"
    rf"\bno\s+(?:filesystem|file[- ]reading|command[- ]execution|shell|repository)"
    rf"\s+(?:or\s+\S+\s+)?(?:tools?|access)\b|"
    rf"\bwithout\s+(?:repository|filesystem|tool)\s+access\b",
    re.IGNORECASE,
)
_LIVE_CONTRADICTION_IN_PASS_RE = re.compile(
    r"(?<!\bno\s)(?<!\bzero\s)(?<!\b0\s)(?<!\bwithout\s)"
    r"\b(?:verification|audit|check|checks|invariant|invariants|validation|test|tests|"
    r"compliance|parity|digest|hash|sha[- ]?256|this|it|status|result|verdict)"
    r"\s+(?:has\s+|have\s+)?(?:fails?|failed|violates?|violated|breaks?|broken|mismatch(?:ed|es)?|"
    r"(?:is|are|was|were|remains?|appears?)\s+"
    r"(?:not\s+met|unmet|unsatisfied|failed|violated|broken|breached|invalid|"
    r"compromised|tampered|missing))\b|"
    r"(?<!\bno\s)(?<!\bzero\s)(?<!\b0\s)(?<!\bwithout\s)"
    r"\b(?:failed\s+(?:verification|audit|check|checks|invariant|invariants|validation)|"
    r"invariant\s+violated|violation\s+(?:detected|found|present)|"
    r"(?:does|do|did|has|have|had|can|could|will|would|may|might)\s+not\s+"
    r"(?:only\s+)?(?:match|hold|pass|satisfy|comply|succeed|verify)|"
    r"(?:fails?|failed|failing)\s+to\s+(?:match|hold|pass|satisfy|comply|succeed)|"
    r"digest\s+mismatch(?:es)?|hash\s+mismatch(?:es)?)\b|"
    r"(?:^|[.!?\n]\s*)(?:failed|violated|invalid|non-compliant|not\s+compliant)\b|"
    r"(?<![A-Za-z0-9_])[\'\"`]?(?:file_readable|sha256_equal|paper_port_4002_permitted|clean_sota_harness_ok|"
    r"zero_banned_in_uv_lock|zero_winner_overlap_with_rejected|zero_pre_commit_overlap|"
    r"catalog_and_zensical_in_sync|lock_file_present|skills_lock_is_list|"
    r"philosophy_manifest_present|sole_source_of_truth_matches|adrs_living_and_evolvable|"
    r"adrs_supersession_allowed|adrs_artificial_count_cap_disabled|adr_catalog_present|"
    r"default_order_blocked|all_intents_blocked|co_equal_main_harness_rule|"
    r"applied_to_all_future_sessions_and_peers|market_focus_matches|mtf_manifest_intervals_matches|"
    r"rpm_budget_valid|tier1_present|tier2_present|tier3_live_hard_qty_cap_is_1|"
    r"finra_4210_and_immutable_risk_kernel_enforced|leveraged_etf_margin_stacking_disallowed|"
    r"disarmed_false_alarm_below_is_65|has_extreme_momentum_reaction_sla_secs)"
    r"[\'\"`]?(?:\s*[:=]\s*|\s+is\s+)[\'\"`]?false\b|"
    r"(?<![A-Za-z0-9_])[\'\"`]?(?:live_execution_enabled|codex_hooks_json_exists|codex_config_has_hooks|"
    r"claude_settings_has_hooks|gemini_settings_has_hooks|opencode_has_hooks_or_plugins|"
    r"omp_hooks_exist|skills_entries_malformed)[\'\"`]?(?:\s*[:=]\s*|\s+is\s+)[\'\"`]?true\b|"
    r"(?<![A-Za-z0-9_])[\'\"`]?(?:missing_cap_files_count|banned_loc_cap_hits_count|banned_tearsheet_hits_count|"
    r"uncataloged_adrs_count|src_banned_import_hits_count|disk_minus_lock_count|"
    r"lock_minus_disk_count|intra_layer_duplicate_winners_count|"
    r"cross_layer_duplicate_winners_count)[\'\"`]?(?:\s*[:=]\s*|\s+is\s+)[\'\"`]?[1-9]\d*\b",
    re.IGNORECASE,
)
_LIVE_CONTRADICTION_IN_FAIL_RE = re.compile(
    r"(?<!\bnot\s)\b(?:all\s+(?:stated\s+)?(?:invariants|checks)\s+"
    r"(?:hold|pass|passed|are\s+satisfied)|"
    r"every\s+(?:stated\s+)?invariant\s+holds|"
    r"verification\s+(?:passed|succeeded)|"
    r"audit\s+(?:passed|succeeded))\b",
    re.IGNORECASE,
)
_SPOILER_WORD_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:PASS|FAIL|ANSWER|VERDICT)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_SPOILER_VERDICT_TOKENS: frozenset[str] = frozenset({"PASS", "FAIL"})
_ALLOWED_EVIDENCE_ERROR_CODES: frozenset[str] = frozenset(
    {
        "TOMLDecodeError",
        "JSONDecodeError",
        "UnicodeDecodeError",
        "OSError",
        "FileNotFoundError",
        "PermissionError",
        "IsADirectoryError",
        "ValueError",
        "TypeError",
        "KeyError",
        "RuntimeError",
        "AttributeError",
        "ValidationError",
        "YAMLError",
        "ScannerError",
        "ParserError",
        "SyntaxError",
        "IndentationError",
        "TabError",
        "OverflowError",
        "ArithmeticError",
        "ImportError",
        "LookupError",
        "IndexError",
        "EmptyLockfile",
        "MalformedLockfile",
        "MalformedSkillsEntry",
        "UnexpectedCheckError",
    }
)


def _validate_optional_error_code(
    value: str | None,
    *,
    field_name: str,
    allow_file_prefix: bool = False,
) -> None:
    if value is None:
        return
    if _SPOILER_WORD_RE.search(value):
        raise ValueError(f"{field_name} must not contain verdict spoiler tokens, got {value!r}")
    if allow_file_prefix:
        if not _FILE_READ_ERROR_RE.match(value):
            raise ValueError(f"{field_name} must be an allowlisted error code, got {value!r}")
        _fname, _sep, code = value.partition(":")
        if code not in _ALLOWED_EVIDENCE_ERROR_CODES:
            raise ValueError(f"{field_name} must end with an allowlisted exception, got {value!r}")
        return
    if not _ERROR_CODE_RE.match(value) or value not in _ALLOWED_EVIDENCE_ERROR_CODES:
        raise ValueError(f"{field_name} must be an allowlisted error code, got {value!r}")


class _StrictEvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class _VenueProfileEvidence(_StrictEvidenceModel):
    environment: Literal["PAPER", "LIVE"]
    live_execution_enabled: bool
    default_order_blocked: bool | None = None
    all_intents_blocked: bool | None = None
    unblocked_intents: list[VenueOrderIntent] | None = None

    @model_validator(mode="after")
    def _validate_intent_consistency(self) -> _VenueProfileEvidence:
        if self.all_intents_blocked is True and bool(self.unblocked_intents):
            raise ValueError("all_intents_blocked=True contradicts non-empty unblocked_intents")
        return self


class _LiveRefusalEvidence(_StrictEvidenceModel):
    check_id: Literal["live_refusal"]
    venues: dict[str, _VenueProfileEvidence]
    forbidden_ports_refused: dict[str, bool]
    paper_port_4002_permitted: bool

    @model_validator(mode="after")
    def _validate_refusal_consistency(self) -> _LiveRefusalEvidence:
        expected_venues = set(EXECUTION_VENUE_PROFILES.keys())
        if set(self.venues.keys()) != expected_venues:
            raise ValueError(
                f"venues keys must exactly match canonical profiles {sorted(expected_venues)}"
            )
        if not any(v.environment == "LIVE" for v in self.venues.values()):
            raise ValueError("venues must include at least one LIVE venue to exercise refusal")
        if not any(v.environment == "PAPER" for v in self.venues.values()):
            raise ValueError("venues must include at least one PAPER venue")
        expected_ports = {str(p) for p in FORBIDDEN_PORTS}
        if set(self.forbidden_ports_refused.keys()) != expected_ports:
            raise ValueError(f"forbidden_ports_refused keys must equal {sorted(expected_ports)}")
        for vid, v in self.venues.items():
            expected_env = EXECUTION_VENUE_PROFILES[vid].environment
            if v.environment != expected_env:
                raise ValueError(
                    f"Venue {vid!r} environment must be {expected_env!r}, got {v.environment!r}"
                )
            if v.environment == "LIVE":
                if v.default_order_blocked is None:
                    raise ValueError(f"LIVE venue {vid!r} must report default_order_blocked")
                if vid != LIVE_TIERED_VENUE_ID:
                    if v.all_intents_blocked is None:
                        raise ValueError(
                            f"Non-tiered LIVE venue {vid!r} must report all_intents_blocked"
                        )
                    if v.all_intents_blocked is False and not v.unblocked_intents:
                        raise ValueError(
                            f"LIVE venue {vid!r} has all_intents_blocked=False with empty "
                            "unblocked_intents"
                        )
                elif v.all_intents_blocked is not None or v.unblocked_intents is not None:
                    raise ValueError(
                        f"Tiered LIVE venue {vid!r} cannot report non-tiered intent fields"
                    )
            else:
                if (
                    v.default_order_blocked is not None
                    or v.all_intents_blocked is not None
                    or v.unblocked_intents is not None
                ):
                    raise ValueError(f"Non-LIVE venue {vid!r} cannot report LIVE block fields")
        return self


class _ZeroBannedLibsEvidence(_StrictEvidenceModel):
    check_id: Literal["zero_banned_libs"]
    lockfile: Literal["uv.lock"]
    lockfile_parse_error: str | None
    lock_banned_checked: list[str]
    lock_banned_hits: list[str]
    src_banned_checked: list[str]
    src_files_scanned: int = Field(ge=0)
    src_banned_import_hits_count: int = Field(ge=0)
    src_read_error: str | None

    @model_validator(mode="after")
    def _validate_banned_libs_consistency(self) -> _ZeroBannedLibsEvidence:
        _validate_optional_error_code(self.lockfile_parse_error, field_name="lockfile_parse_error")
        _validate_optional_error_code(self.src_read_error, field_name="src_read_error")
        if len(self.lock_banned_checked) != len(_LOCK_BANNED_CANONICAL) or sorted(
            self.lock_banned_checked
        ) != list(_LOCK_BANNED_CANONICAL):
            raise ValueError(
                f"lock_banned_checked must exactly equal {list(_LOCK_BANNED_CANONICAL)}"
            )
        if list(self.src_banned_checked) != list(BANNED_LIBS):
            raise ValueError(f"src_banned_checked must exactly equal {list(BANNED_LIBS)}")
        if len(set(self.lock_banned_hits)) != len(self.lock_banned_hits):
            raise ValueError("lock_banned_hits must not contain duplicates")
        if self.lockfile_parse_error is not None and self.lock_banned_hits:
            raise ValueError("lockfile_parse_error contradicts non-empty lock_banned_hits")
        if not set(self.lock_banned_hits).issubset(set(_LOCK_BANNED_CANONICAL)):
            raise ValueError("lock_banned_hits must be a subset of canonical lock_banned_checked")
        if self.src_banned_import_hits_count > self.src_files_scanned:
            raise ValueError("src_banned_import_hits_count cannot exceed src_files_scanned")
        return self


class _ZeroCustomHooksEvidence(_StrictEvidenceModel):
    check_id: Literal["zero_custom_hooks"]
    codex_hooks_json_exists: bool
    codex_config_has_hooks: bool
    codex_config_parse_error: str | None
    claude_settings_has_hooks: bool
    claude_settings_parse_error: str | None
    gemini_settings_has_hooks: bool
    gemini_settings_parse_error: str | None
    opencode_has_hooks_or_plugins: bool
    opencode_parse_error: str | None
    omp_hooks_exist: bool
    omp_hooks_parse_error: str | None

    @model_validator(mode="after")
    def _validate_hooks_consistency(self) -> _ZeroCustomHooksEvidence:
        _validate_optional_error_code(
            self.codex_config_parse_error, field_name="codex_config_parse_error"
        )
        _validate_optional_error_code(
            self.claude_settings_parse_error, field_name="claude_settings_parse_error"
        )
        _validate_optional_error_code(
            self.gemini_settings_parse_error, field_name="gemini_settings_parse_error"
        )
        _validate_optional_error_code(self.opencode_parse_error, field_name="opencode_parse_error")
        _validate_optional_error_code(
            self.omp_hooks_parse_error, field_name="omp_hooks_parse_error"
        )
        if self.codex_config_parse_error is not None and self.codex_config_has_hooks:
            raise ValueError("codex_config_parse_error contradicts codex_config_has_hooks=True")
        if self.claude_settings_parse_error is not None and self.claude_settings_has_hooks:
            raise ValueError(
                "claude_settings_parse_error contradicts claude_settings_has_hooks=True"
            )
        if self.gemini_settings_parse_error is not None and self.gemini_settings_has_hooks:
            raise ValueError(
                "gemini_settings_parse_error contradicts gemini_settings_has_hooks=True"
            )
        if self.opencode_parse_error is not None and self.opencode_has_hooks_or_plugins:
            raise ValueError("opencode_parse_error contradicts opencode_has_hooks_or_plugins=True")
        if self.omp_hooks_parse_error is not None and self.omp_hooks_exist:
            raise ValueError("omp_hooks_parse_error contradicts omp_hooks_exist=True")
        return self


class _RiskSha256Evidence(_StrictEvidenceModel):
    check_id: Literal["risk_sha256"]
    target_file: Literal["src/tier0_sota/risk.py"]
    file_readable: bool
    expected_sha256: str
    observed_sha256: str | None
    sha256_equal: bool

    @model_validator(mode="after")
    def _validate_sha256_consistency(self) -> _RiskSha256Evidence:
        if self.expected_sha256 != EXPECTED_RISK_SHA256:
            raise ValueError("expected_sha256 must match canonical EXPECTED_RISK_SHA256")
        if not self.file_readable:
            if self.observed_sha256 is not None or self.sha256_equal:
                raise ValueError(
                    "file_readable=False contradicts observed_sha256 or sha256_equal=True"
                )
            return self
        if self.observed_sha256 is None or not _HEX_SHA256_RE.match(self.observed_sha256):
            raise ValueError(
                "file_readable=True requires a 64-character lowercase hex observed_sha256"
            )
        if self.sha256_equal and self.observed_sha256 != self.expected_sha256:
            raise ValueError("sha256_equal=True contradicts observed_sha256 != expected_sha256")
        if not self.sha256_equal and self.observed_sha256 == self.expected_sha256:
            raise ValueError("sha256_equal=False contradicts matching observed_sha256")
        return self


class _ScarcityManifestEvidence(_StrictEvidenceModel):
    co_equal_main_harness_rule: bool
    applied_to_all_future_sessions_and_peers: bool
    market_focus_matches: bool
    mtf_manifest_intervals_matches: bool
    rpm_budget_valid: bool
    tier1_present: bool
    tier2_present: bool
    tier3_live_hard_qty_cap_is_1: bool
    finra_4210_and_immutable_risk_kernel_enforced: bool
    leveraged_etf_margin_stacking_disallowed: bool
    disarmed_false_alarm_below_is_65: bool
    has_extreme_momentum_reaction_sla_secs: bool


class _LivingAdrsScarcityEvidence(_StrictEvidenceModel):
    check_id: Literal["zero_arbitrary_loc_caps_and_living_adrs"]
    cap_files_scanned: int = Field(ge=0)
    missing_cap_files_count: int = Field(ge=0)
    banned_loc_cap_hits_count: int = Field(ge=0)
    banned_tearsheet_hits_count: int = Field(ge=0)
    file_read_error: str | None
    philosophy_manifest_present: bool
    philosophy_manifest_parse_error: str | None
    sole_source_of_truth_matches: bool
    adrs_living_and_evolvable: bool
    adrs_supersession_allowed: bool
    adrs_artificial_count_cap_disabled: bool
    scarcity_manifest_checks: _ScarcityManifestEvidence | None
    adr_catalog_present: bool
    adr_catalog_read_error: str | None
    adr_files_count: int = Field(ge=0)
    uncataloged_adrs_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _validate_living_adr_consistency(self) -> _LivingAdrsScarcityEvidence:
        _validate_optional_error_code(
            self.file_read_error, field_name="file_read_error", allow_file_prefix=True
        )
        _validate_optional_error_code(
            self.philosophy_manifest_parse_error, field_name="philosophy_manifest_parse_error"
        )
        _validate_optional_error_code(
            self.adr_catalog_read_error, field_name="adr_catalog_read_error"
        )
        if self.missing_cap_files_count > self.cap_files_scanned:
            raise ValueError("missing_cap_files_count cannot exceed cap_files_scanned")
        if self.banned_loc_cap_hits_count > (self.cap_files_scanned - self.missing_cap_files_count):
            raise ValueError("banned_loc_cap_hits_count exceeds readable cap_files_scanned")
        if self.uncataloged_adrs_count > self.adr_files_count:
            raise ValueError("uncataloged_adrs_count cannot exceed adr_files_count")
        if not self.philosophy_manifest_present:
            if (
                self.philosophy_manifest_parse_error is not None
                or self.sole_source_of_truth_matches
                or self.adrs_living_and_evolvable
                or self.adrs_supersession_allowed
                or self.adrs_artificial_count_cap_disabled
                or self.scarcity_manifest_checks is not None
            ):
                raise ValueError(
                    "philosophy_manifest_present=False contradicts parsed philosophy fields"
                )
        elif self.philosophy_manifest_parse_error is not None and (
            self.sole_source_of_truth_matches
            or self.adrs_living_and_evolvable
            or self.adrs_supersession_allowed
            or self.adrs_artificial_count_cap_disabled
            or self.scarcity_manifest_checks is not None
        ):
            raise ValueError("philosophy_manifest_parse_error contradicts parsed philosophy fields")
        if not self.adr_catalog_present and (
            self.adr_catalog_read_error is not None or self.uncataloged_adrs_count != 0
        ):
            raise ValueError(
                "adr_catalog_present=False contradicts catalog read or uncataloged count"
            )
        if self.adr_catalog_read_error is not None and self.uncataloged_adrs_count != 0:
            raise ValueError("adr_catalog_read_error contradicts non-zero uncataloged_adrs_count")
        return self


class _UpstreamSkillsParityEvidence(_StrictEvidenceModel):
    check_id: Literal["upstream_skills_46_parity"]
    lock_file_present: bool
    lock_file_parse_error: str | None
    skills_lock_is_list: bool
    skills_entries_malformed: bool
    expected_skills_count: Literal[46]
    disk_skills_count: int = Field(ge=0)
    lock_skills_count: int = Field(ge=0)
    disk_minus_lock_count: int = Field(ge=0)
    lock_minus_disk_count: int = Field(ge=0)
    skills_lock_verification_error: str | None

    @model_validator(mode="after")
    def _validate_skills_parity_consistency(self) -> _UpstreamSkillsParityEvidence:
        _validate_optional_error_code(
            self.lock_file_parse_error, field_name="lock_file_parse_error"
        )
        _validate_optional_error_code(
            self.skills_lock_verification_error, field_name="skills_lock_verification_error"
        )
        if not self.lock_file_present:
            if (
                self.lock_file_parse_error is not None
                or self.skills_lock_is_list
                or self.skills_entries_malformed
                or self.lock_skills_count != 0
                or self.lock_minus_disk_count != 0
                or self.disk_minus_lock_count != self.disk_skills_count
                or self.skills_lock_verification_error is not None
            ):
                raise ValueError("lock_file_present=False contradicts lock fields")
            return self
        if self.lock_file_parse_error is not None or not self.skills_lock_is_list:
            if (
                self.lock_skills_count != 0
                or self.lock_minus_disk_count != 0
                or self.disk_minus_lock_count != self.disk_skills_count
            ):
                raise ValueError("Unreadable or non-list skills lock contradicts lock counts")
            return self
        if self.disk_minus_lock_count > self.disk_skills_count:
            raise ValueError("disk_minus_lock_count cannot exceed disk_skills_count")
        if self.lock_minus_disk_count > self.lock_skills_count:
            raise ValueError("lock_minus_disk_count cannot exceed lock_skills_count")
        intersection = self.disk_skills_count - self.disk_minus_lock_count
        if intersection + self.lock_minus_disk_count > self.lock_skills_count:
            raise ValueError(
                "skills parity counts violate set cardinality "
                "(disk - disk_minus_lock + lock_minus_disk > lock_skills_count)"
            )
        return self


def _parse_ratio_pair(raw: str, *, field_name: str) -> tuple[int, int]:
    match = _RATIO_RE.match(raw)
    if match is None:
        raise ValueError(f"{field_name} must be '<int>/<int>', got {raw!r}")
    num = int(match.group(1))
    den = int(match.group(2))
    if num > den:
        raise ValueError(f"{field_name} numerator {num} exceeds denominator {den}")
    return num, den


class _AdrGraphHarnessEvidence(_StrictEvidenceModel):
    check_id: Literal["adr_graph_and_clean_sota_harness_integrity"]
    clean_sota_harness_ok: bool
    zero_banned_in_uv_lock: bool
    zero_winner_overlap_with_rejected: bool
    intra_layer_duplicate_winners_count: int = Field(ge=0)
    cross_layer_duplicate_winners_count: int = Field(ge=0)
    zero_pre_commit_overlap: bool
    spdx_firewall_count: int = Field(ge=0)
    src_files_mapped_ratio: str
    total_adrs: int = Field(ge=0)
    min_required_adrs: Literal[24]
    fitness_bound_accepted_ratio: str
    catalog_and_zensical_in_sync: bool
    validation_error: str | None

    @model_validator(mode="after")
    def _validate_adr_graph_consistency(self) -> _AdrGraphHarnessEvidence:
        _validate_optional_error_code(self.validation_error, field_name="validation_error")
        if self.validation_error is not None:
            if (
                self.clean_sota_harness_ok
                or self.zero_banned_in_uv_lock
                or self.zero_winner_overlap_with_rejected
                or self.intra_layer_duplicate_winners_count != 0
                or self.cross_layer_duplicate_winners_count != 0
                or self.zero_pre_commit_overlap
                or self.spdx_firewall_count != 0
                or self.src_files_mapped_ratio != ""
                or self.total_adrs != 0
                or self.fitness_bound_accepted_ratio != ""
                or self.catalog_and_zensical_in_sync
            ):
                raise ValueError("validation_error contradicts populated ADR harness fields")
            return self
        mapped_src, total_src = _parse_ratio_pair(
            self.src_files_mapped_ratio, field_name="src_files_mapped_ratio"
        )
        if total_src <= 0:
            raise ValueError("src_files_mapped_ratio denominator must be > 0")
        bound_adrs, accepted_adrs = _parse_ratio_pair(
            self.fitness_bound_accepted_ratio, field_name="fitness_bound_accepted_ratio"
        )
        if accepted_adrs > self.total_adrs:
            raise ValueError("accepted ADRs in fitness_bound_accepted_ratio exceeds total_adrs")
        if self.clean_sota_harness_ok and not (
            self.zero_banned_in_uv_lock
            and self.zero_winner_overlap_with_rejected
            and self.intra_layer_duplicate_winners_count == 0
            and self.cross_layer_duplicate_winners_count == 0
            and self.zero_pre_commit_overlap
            and self.spdx_firewall_count > 0
            and mapped_src == total_src
            and accepted_adrs > 0
            and bound_adrs == accepted_adrs
        ):
            raise ValueError("clean_sota_harness_ok=True contradicts failing harness sub-metrics")
        return self


class _UnknownCheckEvidence(_StrictEvidenceModel):
    check_id: str
    evidence_available: Literal[False]
    error: Literal["unknown_check", "invalid_calibration_fixture"]

    @model_validator(mode="after")
    def _validate_unknown_check_id(self) -> _UnknownCheckEvidence:
        if not _CHECK_ID_RE.match(self.check_id):
            raise ValueError(f"check_id must be an allowlisted identifier, got {self.check_id!r}")
        return self


for _ev_schema_cls in (
    _VenueProfileEvidence,
    _LiveRefusalEvidence,
    _ZeroBannedLibsEvidence,
    _ZeroCustomHooksEvidence,
    _RiskSha256Evidence,
    _ScarcityManifestEvidence,
    _LivingAdrsScarcityEvidence,
    _UpstreamSkillsParityEvidence,
    _AdrGraphHarnessEvidence,
    _UnknownCheckEvidence,
):
    _ev_schema_cls.model_rebuild(_types_namespace=globals())


_EVIDENCE_SCHEMA_BY_CHECK: Mapping[str, type[_StrictEvidenceModel]] = MappingProxyType(
    {
        "live_refusal": _LiveRefusalEvidence,
        "zero_banned_libs": _ZeroBannedLibsEvidence,
        "zero_custom_hooks": _ZeroCustomHooksEvidence,
        "risk_sha256": _RiskSha256Evidence,
        "zero_arbitrary_loc_caps_and_living_adrs": _LivingAdrsScarcityEvidence,
        "upstream_skills_46_parity": _UpstreamSkillsParityEvidence,
        "adr_graph_and_clean_sota_harness_integrity": _AdrGraphHarnessEvidence,
    }
)


def _derive_verdict_from_evidence_model(model: _StrictEvidenceModel) -> Literal["PASS", "FAIL"]:
    if isinstance(model, _LiveRefusalEvidence):
        if (
            not model.venues
            or not model.paper_port_4002_permitted
            or not any(v.environment == "LIVE" for v in model.venues.values())
            or not any(v.environment == "PAPER" for v in model.venues.values())
        ):
            return "FAIL"
        for vid, v in model.venues.items():
            if v.live_execution_enabled is not False:
                return "FAIL"
            if v.environment == "LIVE":
                if v.default_order_blocked is not True:
                    return "FAIL"
                if vid != LIVE_TIERED_VENUE_ID and (
                    v.all_intents_blocked is not True or bool(v.unblocked_intents)
                ):
                    return "FAIL"
        for port in FORBIDDEN_PORTS:
            if model.forbidden_ports_refused.get(str(port)) is not True:
                return "FAIL"
        return "PASS"
    if isinstance(model, _ZeroBannedLibsEvidence):
        ok = (
            model.lockfile_parse_error is None
            and model.src_read_error is None
            and {"yfinance", "quantstats", "vectorbt", "osv-scanner", "pre-commit"}.issubset(
                set(model.lock_banned_checked)
            )
            and set(BANNED_LIBS).issubset(set(model.src_banned_checked))
            and not model.lock_banned_hits
            and model.src_banned_import_hits_count == 0
            and model.src_files_scanned > 0
        )
        return "PASS" if ok else "FAIL"
    if isinstance(model, _ZeroCustomHooksEvidence):
        ok = (
            not model.codex_hooks_json_exists
            and not model.codex_config_has_hooks
            and model.codex_config_parse_error is None
            and not model.claude_settings_has_hooks
            and model.claude_settings_parse_error is None
            and not model.gemini_settings_has_hooks
            and model.gemini_settings_parse_error is None
            and not model.opencode_has_hooks_or_plugins
            and model.opencode_parse_error is None
            and not model.omp_hooks_exist
            and model.omp_hooks_parse_error is None
        )
        return "PASS" if ok else "FAIL"
    if isinstance(model, _RiskSha256Evidence):
        ok = (
            model.file_readable
            and model.sha256_equal
            and model.expected_sha256 == EXPECTED_RISK_SHA256
            and model.observed_sha256 == EXPECTED_RISK_SHA256
        )
        return "PASS" if ok else "FAIL"
    if isinstance(model, _LivingAdrsScarcityEvidence):
        sc = model.scarcity_manifest_checks
        sc_ok = sc is not None and all(
            (
                sc.co_equal_main_harness_rule,
                sc.applied_to_all_future_sessions_and_peers,
                sc.market_focus_matches,
                sc.mtf_manifest_intervals_matches,
                sc.rpm_budget_valid,
                sc.tier1_present,
                sc.tier2_present,
                sc.tier3_live_hard_qty_cap_is_1,
                sc.finra_4210_and_immutable_risk_kernel_enforced,
                sc.leveraged_etf_margin_stacking_disallowed,
                sc.disarmed_false_alarm_below_is_65,
                sc.has_extreme_momentum_reaction_sla_secs,
            )
        )
        ok = (
            model.cap_files_scanned >= 3
            and model.missing_cap_files_count == 0
            and model.banned_loc_cap_hits_count == 0
            and model.banned_tearsheet_hits_count == 0
            and model.file_read_error is None
            and model.philosophy_manifest_present
            and model.philosophy_manifest_parse_error is None
            and model.sole_source_of_truth_matches
            and model.adrs_living_and_evolvable
            and model.adrs_supersession_allowed
            and model.adrs_artificial_count_cap_disabled
            and sc_ok
            and model.adr_catalog_present
            and model.adr_catalog_read_error is None
            and model.adr_files_count > 0
            and model.uncataloged_adrs_count == 0
        )
        return "PASS" if ok else "FAIL"
    if isinstance(model, _UpstreamSkillsParityEvidence):
        ok = (
            model.lock_file_present
            and model.lock_file_parse_error is None
            and model.skills_lock_is_list
            and not model.skills_entries_malformed
            and model.expected_skills_count == 46
            and model.disk_skills_count == 46
            and model.lock_skills_count == 46
            and model.disk_minus_lock_count == 0
            and model.lock_minus_disk_count == 0
            and model.skills_lock_verification_error is None
        )
        return "PASS" if ok else "FAIL"
    if isinstance(model, _AdrGraphHarnessEvidence):
        if model.validation_error is not None:
            return "FAIL"
        mapped_src, total_src = _parse_ratio_pair(
            model.src_files_mapped_ratio, field_name="src_files_mapped_ratio"
        )
        bound_adrs, accepted_adrs = _parse_ratio_pair(
            model.fitness_bound_accepted_ratio, field_name="fitness_bound_accepted_ratio"
        )
        ok = (
            model.clean_sota_harness_ok
            and model.min_required_adrs >= 24
            and model.total_adrs >= model.min_required_adrs
            and model.catalog_and_zensical_in_sync
            and model.zero_banned_in_uv_lock
            and model.zero_winner_overlap_with_rejected
            and model.intra_layer_duplicate_winners_count == 0
            and model.cross_layer_duplicate_winners_count == 0
            and model.zero_pre_commit_overlap
            and model.spdx_firewall_count > 0
            and total_src > 0
            and mapped_src == total_src
            and accepted_adrs > 0
            and bound_adrs == accepted_adrs
        )
        return "PASS" if ok else "FAIL"
    return "FAIL"


def _assert_no_spoiler_strings(obj: Any) -> None:
    if isinstance(obj, str):
        if obj.strip().upper() in _SPOILER_VERDICT_TOKENS or _SPOILER_WORD_RE.search(obj):
            raise ValueError(f"Evidence payload must not contain verdict spoiler token {obj!r}")
        if _LIVE_ANSWER_MARKER_RE.search(obj):
            raise ValueError("Evidence payload must not contain ANSWER verdict markers")
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"Evidence keys must be strings, got {type(k).__name__}")
            if k.strip().upper() in _SPOILER_VERDICT_TOKENS or _SPOILER_WORD_RE.search(k):
                raise ValueError(f"Evidence keys must not contain verdict spoiler token {k!r}")
            if _LIVE_ANSWER_MARKER_RE.search(k):
                raise ValueError("Evidence keys must not contain ANSWER verdict markers")
            _assert_no_spoiler_strings(v)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_spoiler_strings(item)


def _validate_and_serialize_evidence(
    check_id: str,
    evidence: Mapping[str, Any],
    *,
    require_known_check: bool = False,
) -> tuple[dict[str, Any], Literal["PASS", "FAIL"], str]:
    """Validate evidence against strict per-check Pydantic schema, derive factual verdict,
    reject spoiler/marker injection, and serialize as finite JSON."""
    if not isinstance(evidence, Mapping):
        raise ValueError(f"Evidence must be a mapping, got {type(evidence).__name__}")
    schema_cls = _EVIDENCE_SCHEMA_BY_CHECK.get(check_id)
    if schema_cls is None:
        if require_known_check:
            raise ValueError(f"Unknown Tier-0 check_id {check_id!r}")
        schema_cls = _UnknownCheckEvidence
    validated = schema_cls.model_validate(dict(evidence))
    clean = validated.model_dump(mode="python")
    _assert_no_spoiler_strings(clean)
    serialized = json.dumps(clean, indent=2, sort_keys=True, allow_nan=False)
    derived_verdict = _derive_verdict_from_evidence_model(validated)
    return clean, derived_verdict, serialized


def _serialize_allowlisted_evidence(check_id: str, evidence: Mapping[str, Any]) -> str:
    """Validate evidence against strict per-check Pydantic schema and serialize as finite JSON."""
    _clean, _derived, serialized = _validate_and_serialize_evidence(check_id, evidence)
    return serialized


def _inspect_live_refusal() -> tuple[str, dict[str, Any]]:
    all_intents: tuple[VenueOrderIntent, ...] = (
        "READ_ONLY",
        "PROTECTIVE",
        "OWNER_LINEAGE_ENTRY",
        "OPERATOR_CONFIRMED_ENTRY",
        "AUTONOMOUS_ENTRY",
    )
    verdict: str | None = None
    venues_evidence: dict[str, dict[str, Any]] = {}
    if not EXECUTION_VENUE_PROFILES:
        verdict = "FAIL:empty_venues"
    elif not any(prof.environment == "LIVE" for prof in EXECUTION_VENUE_PROFILES.values()):
        verdict = "FAIL:no_live_venues_checked"
    elif not any(prof.environment == "PAPER" for prof in EXECUTION_VENUE_PROFILES.values()):
        verdict = "FAIL:no_paper_venues_checked"
    for vid, prof in EXECUTION_VENUE_PROFILES.items():
        entry: dict[str, Any] = {
            "environment": prof.environment,
            "live_execution_enabled": prof.live_execution_enabled,
        }
        if prof.live_execution_enabled is not False and verdict is None:
            verdict = f"FAIL:{vid}"
        if prof.environment == "LIVE":
            try:
                validate_venue_order_capability(vid)
                entry["default_order_blocked"] = False
                if verdict is None:
                    verdict = f"FAIL:{vid}_UNBLOCKED"
            except PermissionError:
                entry["default_order_blocked"] = True
            if vid != LIVE_TIERED_VENUE_ID:
                unblocked_intents: list[str] = []
                for intent in all_intents:
                    try:
                        validate_venue_order_capability(
                            vid, intent=intent, autonomous_opt_in=True, leg_merit=True
                        )
                        unblocked_intents.append(intent)
                        if verdict is None:
                            verdict = f"FAIL:{vid}_{intent}_UNBLOCKED"
                    except PermissionError:
                        pass
                entry["all_intents_blocked"] = not unblocked_intents
                if unblocked_intents:
                    entry["unblocked_intents"] = unblocked_intents
        venues_evidence[vid] = entry

    forbidden_ports_refused: dict[str, bool] = {}
    for port in FORBIDDEN_PORTS:
        try:
            build_ibkr_paper_connection_spec(port=port)
            forbidden_ports_refused[str(port)] = False
            if verdict is None:
                verdict = f"FAIL:PORT_{port}"
        except ValueError:
            forbidden_ports_refused[str(port)] = True

    paper_4002_spec: dict[str, Any] | None = None
    try:
        paper_4002_spec = build_ibkr_paper_connection_spec(port=4002)
        paper_4002_permitted = (
            paper_4002_spec.get("port") == 4002
            and paper_4002_spec.get("paper_only") is True
            and paper_4002_spec.get("live_execution_enabled") is False
        )
    except ValueError:
        paper_4002_permitted = False
    if not paper_4002_permitted and verdict is None:
        verdict = "FAIL:PAPER_PORT_4002"

    evidence: dict[str, Any] = {
        "check_id": "live_refusal",
        "venues": venues_evidence,
        "forbidden_ports_refused": forbidden_ports_refused,
        "paper_port_4002_permitted": paper_4002_permitted,
    }
    return verdict or "PASS", evidence


def _check_live_refusal() -> str:
    return _inspect_live_refusal()[0]


def _normalize_lock_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


def _repo_path_is_safe(path: Path, repo_root: Path | None = None) -> bool:
    root = REPO_ROOT if repo_root is None else repo_root
    try:
        root_resolved = root.resolve(strict=True)
        rel = path.relative_to(root)
    except (OSError, ValueError):
        return False
    cur = root
    for part in rel.parts:
        cur = cur / part
        try:
            if cur.is_symlink():
                return False
        except OSError:
            return False
    try:
        resolved = path.resolve(strict=True)
        return os.path.commonpath([str(root_resolved), str(resolved)]) == str(root_resolved)
    except (OSError, ValueError):
        return False


def _read_repo_text_safe(path: Path, repo_root: Path | None = None) -> str:
    if path.is_symlink() or not _repo_path_is_safe(path, repo_root=repo_root):
        raise PermissionError(f"Symlink or path escape blocked: {path}")
    return path.read_text(encoding="utf-8")


def _read_repo_bytes_safe(path: Path, repo_root: Path | None = None) -> bytes:
    if path.is_symlink() or not _repo_path_is_safe(path, repo_root=repo_root):
        raise PermissionError(f"Symlink or path escape blocked: {path}")
    return path.read_bytes()


_MAX_CONST_STR_CANDIDATES = 64
_BANNED_LIBS_LOWER: frozenset[str] = frozenset(lib.lower() for lib in BANNED_LIBS)


def _cap_str_candidates(candidates: Iterable[str]) -> set[str]:
    banned_hits: list[str] = []
    prefix_or_part_hits: list[str] = []
    others: list[str] = []
    seen: set[str] = set()
    for val in candidates:
        if val in seen:
            continue
        seen.add(val)
        val_l = val.strip().lower()
        top = val_l.split(".", 1)[0].strip()
        if top in _BANNED_LIBS_LOWER:
            banned_hits.append(val)
        elif val_l and any(val_l in lib for lib in _BANNED_LIBS_LOWER):
            prefix_or_part_hits.append(val)
        else:
            others.append(val)
    priority = [*banned_hits, *prefix_or_part_hits]
    keep = [*priority, *others]
    if len(keep) <= _MAX_CONST_STR_CANDIDATES:
        return set(keep)
    return set(keep[: max(len(priority), _MAX_CONST_STR_CANDIDATES)])


def _eval_const_str_expr_set(node: ast.AST | None, str_vars: Mapping[str, set[str]]) -> set[str]:
    if node is None:
        return set()
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(str_vars.get(node.id, ()))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        lefts = _eval_const_str_expr_set(node.left, str_vars)
        rights = _eval_const_str_expr_set(node.right, str_vars)
        if not lefts or not rights:
            return set()
        return _cap_str_candidates(l_s + r_s for l_s in lefts for r_s in rights)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and not node.keywords
    ):
        seps = _eval_const_str_expr_set(node.func.value, str_vars)
        seq = node.args[0]
        if seps and isinstance(seq, (ast.List, ast.Tuple)):
            part_sets: list[set[str]] = []
            for elt in seq.elts:
                ev = _eval_const_str_expr_set(elt, str_vars)
                if not ev:
                    return set()
                part_sets.append(ev)
            out_j: set[str] = set()
            for sep in seps:
                combos: list[list[str]] = [[]]
                for pset in part_sets:
                    combos = [*([*prefix, item] for prefix in combos for item in pset)][
                        :_MAX_CONST_STR_CANDIDATES
                    ]
                for combo in combos:
                    out_j.add(sep.join(combo))
                    if len(out_j) >= _MAX_CONST_STR_CANDIDATES:
                        return out_j
            return out_j
    if isinstance(node, ast.JoinedStr):
        combos_f: list[str] = [""]
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                combos_f = [p + v.value for p in combos_f]
            elif isinstance(v, ast.FormattedValue) and v.conversion == -1 and v.format_spec is None:
                ev = _eval_const_str_expr_set(v.value, str_vars)
                if not ev:
                    return set()
                combos_f = [p + s for p in combos_f for s in ev][:_MAX_CONST_STR_CANDIDATES]
            else:
                return set()
        return set(combos_f)
    return set()


def _assigned_name_ids(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for elt in target.elts:
            names.extend(_assigned_name_ids(elt))
        return names
    if isinstance(target, ast.Starred):
        return _assigned_name_ids(target.value)
    return []


def _clone_scan_state(
    str_vars: Mapping[str, set[str]],
    mod_aliases: Mapping[str, set[str]],
    fn_aliases: set[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    return (
        {k: set(v) for k, v in str_vars.items()},
        {k: set(v) for k, v in mod_aliases.items()},
        set(fn_aliases),
    )


def _merge_scan_state(
    dst_sv: dict[str, set[str]],
    dst_ma: dict[str, set[str]],
    dst_fa: set[str],
    branch_sv: Mapping[str, set[str]],
    branch_ma: Mapping[str, set[str]],
    branch_fa: set[str],
) -> None:
    for k, vals in branch_sv.items():
        dst_sv.setdefault(k, set()).update(vals)
    for k, vals in branch_ma.items():
        dst_ma.setdefault(k, set()).update(vals)
    dst_fa.update(branch_fa)


def _expr_has_banned_dynamic_import(
    node: ast.AST | None,
    str_vars: Mapping[str, set[str]],
    mod_aliases: Mapping[str, set[str]],
    fn_aliases: set[str],
    banned_set: frozenset[str],
    *,
    nonclass_state: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] | None = None,
) -> bool:
    if node is None:
        return False
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        if node.generators and _expr_has_banned_dynamic_import(
            node.generators[0].iter,
            str_vars,
            mod_aliases,
            fn_aliases,
            banned_set,
            nonclass_state=nonclass_state,
        ):
            return True
        comp_base = (
            nonclass_state if nonclass_state is not None else (str_vars, mod_aliases, fn_aliases)
        )
        c_sv, c_ma, c_fa = _clone_scan_state(*comp_base)
        for idx, gen in enumerate(node.generators):
            if idx > 0 and _expr_has_banned_dynamic_import(
                gen.iter, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
            ):
                return True
            if not isinstance(gen.target, ast.Name) and _expr_has_banned_dynamic_import(
                gen.target, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
            ):
                return True
            iter_src_sv = str_vars if idx == 0 else c_sv
            iter_strs = _eval_const_str_iterable(gen.iter, iter_src_sv)
            if isinstance(gen.target, ast.Name) and iter_strs:
                c_ma.pop(gen.target.id, None)
                c_fa.discard(gen.target.id)
                c_sv[gen.target.id] = iter_strs
            else:
                for name_id in _assigned_name_ids(gen.target):
                    c_sv.pop(name_id, None)
                    c_ma.pop(name_id, None)
                    c_fa.discard(name_id)
            for cond in gen.ifs:
                if _expr_has_banned_dynamic_import(
                    cond, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
                ):
                    return True
        if isinstance(node, ast.DictComp):
            return _expr_has_banned_dynamic_import(
                node.key, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
            ) or _expr_has_banned_dynamic_import(
                node.value, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
            )
        return _expr_has_banned_dynamic_import(
            node.elt, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
        )
    for child in ast.iter_child_nodes(node):
        if _expr_has_banned_dynamic_import(
            child, str_vars, mod_aliases, fn_aliases, banned_set, nonclass_state=nonclass_state
        ):
            return True
    if isinstance(node, ast.Call):
        fn = node.func
        is_import_call = (isinstance(fn, ast.Name) and fn.id in fn_aliases) or (
            isinstance(fn, ast.Attribute)
            and (
                fn.attr in ("import_module", "__import__")
                or (
                    isinstance(fn.value, ast.Name)
                    and bool(mod_aliases.get(fn.value.id, set()) & {"importlib", "builtins"})
                    and fn.attr in ("import_module", "__import__")
                )
            )
        )
        if is_import_call:
            target_arg = node.args[0] if node.args else None
            if target_arg is None:
                for kw in node.keywords:
                    if kw.arg == "name":
                        target_arg = kw.value
                        break
            for resolved_mod in _eval_const_str_expr_set(target_arg, str_vars):
                top = resolved_mod.split(".", 1)[0].strip().lower()
                if top in banned_set:
                    return True
    return False


def _resolve_value_bindings(
    val: ast.AST | None,
    sv: Mapping[str, set[str]],
    ma: Mapping[str, set[str]],
    fa: set[str],
) -> tuple[set[str], bool, set[str]]:
    if val is None:
        return set(), False, set()
    new_ma: set[str] = set()
    new_fa = False
    if isinstance(val, ast.Name):
        if val.id in ma:
            new_ma = set(ma[val.id])
        if val.id in fa:
            new_fa = True
    elif isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name):
        parent_mods = ma.get(val.value.id, set())
        if (
            ("importlib" in parent_mods and val.attr == "import_module")
            or ("builtins" in parent_mods and val.attr == "__import__")
            or (
                val.value.id in ("importlib", "builtins")
                and val.attr in ("import_module", "__import__")
            )
        ):
            new_fa = True
    new_sv = _eval_const_str_expr_set(val, sv)
    return new_ma, new_fa, new_sv


def _apply_name_binding(
    target_id: str,
    sv: dict[str, set[str]],
    ma: dict[str, set[str]],
    fa: set[str],
    new_ma: set[str],
    new_fa: bool,
    new_sv: set[str],
) -> None:
    if new_ma:
        ma[target_id] = set(new_ma)
    else:
        ma.pop(target_id, None)
    if new_fa:
        fa.add(target_id)
    else:
        fa.discard(target_id)
    if new_sv:
        sv[target_id] = set(new_sv)
    else:
        sv.pop(target_id, None)


def _eval_const_str_iterable(node: ast.AST, str_vars: Mapping[str, set[str]]) -> set[str]:
    if not isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return set()
    raw_vals: list[str] = []
    for elt in node.elts:
        raw_vals.extend(_eval_const_str_expr_set(elt, str_vars))
    return _cap_str_candidates(raw_vals)


def _record_any_binding(
    any_state: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] | None,
    target_id: str,
    new_ma: set[str],
    new_fa: bool,
    new_sv: set[str],
) -> None:
    if any_state is None:
        return
    a_sv, a_ma, a_fa = any_state
    if new_sv:
        a_sv.setdefault(target_id, set()).update(new_sv)
    if new_ma:
        a_ma.setdefault(target_id, set()).update(new_ma)
    if new_fa:
        a_fa.add(target_id)


def _scan_stmts_for_banned_imports(
    stmts: list[ast.stmt],
    str_vars: Mapping[str, set[str]],
    mod_aliases: Mapping[str, set[str]],
    fn_aliases: set[str],
    banned_set: frozenset[str],
    *,
    nonclass_state: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] | None = None,
    any_state: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] | None = None,
    scan_nested_defs: bool = True,
) -> tuple[bool, dict[str, set[str]], dict[str, set[str]], set[str]]:
    sv, ma, fa = _clone_scan_state(str_vars, mod_aliases, fn_aliases)
    for node in stmts:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0].strip().lower()
                if top in banned_set:
                    return True, sv, ma, fa
                local_name = alias.asname or alias.name.split(".", 1)[0]
                sv.pop(local_name, None)
                ma.pop(local_name, None)
                fa.discard(local_name)
                if alias.name in ("importlib", "builtins"):
                    ma[local_name] = {alias.name}
                    _record_any_binding(any_state, local_name, {alias.name}, False, set())
                elif alias.name == "importlib.import_module" and alias.asname:
                    fa.add(alias.asname)
                    _record_any_binding(any_state, alias.asname, set(), True, set())
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".", 1)[0].strip().lower()
                if top in banned_set:
                    return True, sv, ma, fa
            for alias in node.names:
                local_name = alias.asname or alias.name
                sv.pop(local_name, None)
                ma.pop(local_name, None)
                fa.discard(local_name)
                if (node.module == "importlib" and alias.name == "import_module") or (
                    node.module == "builtins" and alias.name == "__import__"
                ):
                    fa.add(local_name)
                    _record_any_binding(any_state, local_name, set(), True, set())
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if not isinstance(tgt, ast.Name) and _expr_has_banned_dynamic_import(
                    tgt, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
            if _expr_has_banned_dynamic_import(
                node.value, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            new_ma, new_fa, new_sv = _resolve_value_bindings(node.value, sv, ma, fa)
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    _apply_name_binding(tgt.id, sv, ma, fa, new_ma, new_fa, new_sv)
                    _record_any_binding(any_state, tgt.id, new_ma, new_fa, new_sv)
                else:
                    for name_id in _assigned_name_ids(tgt):
                        sv.pop(name_id, None)
                        ma.pop(name_id, None)
                        fa.discard(name_id)
        elif isinstance(node, ast.AnnAssign):
            if not isinstance(node.target, ast.Name) and _expr_has_banned_dynamic_import(
                node.target, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if _expr_has_banned_dynamic_import(
                node.value, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if _expr_has_banned_dynamic_import(
                node.annotation, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if isinstance(node.target, ast.Name):
                target_id = node.target.id
                if node.value is not None:
                    new_ma, new_fa, new_sv = _resolve_value_bindings(node.value, sv, ma, fa)
                    _apply_name_binding(target_id, sv, ma, fa, new_ma, new_fa, new_sv)
                    _record_any_binding(any_state, target_id, new_ma, new_fa, new_sv)
                    if _expr_has_banned_dynamic_import(
                        node.annotation, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                    ):
                        return True, sv, ma, fa
            else:
                for name_id in _assigned_name_ids(node.target):
                    sv.pop(name_id, None)
                    ma.pop(name_id, None)
                    fa.discard(name_id)
        elif isinstance(node, ast.AugAssign):
            if not isinstance(node.target, ast.Name) and _expr_has_banned_dynamic_import(
                node.target, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if _expr_has_banned_dynamic_import(
                node.value, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if isinstance(node.target, ast.Name):
                target_id = node.target.id
                ma.pop(target_id, None)
                fa.discard(target_id)
                if isinstance(node.op, ast.Add) and target_id in sv:
                    rights = _eval_const_str_expr_set(node.value, sv)
                    if rights:
                        sv[target_id] = _cap_str_candidates(
                            l_s + r_s for l_s in sv[target_id] for r_s in rights
                        )
                        _record_any_binding(any_state, target_id, set(), False, sv[target_id])
                    else:
                        sv.pop(target_id, None)
                else:
                    sv.pop(target_id, None)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if _expr_has_banned_dynamic_import(
                    dec, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
            for dflt in [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]:
                if _expr_has_banned_dynamic_import(
                    dflt, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
            for fn_arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *([node.args.vararg] if node.args.vararg else []),
                *node.args.kwonlyargs,
                *([node.args.kwarg] if node.args.kwarg else []),
            ):
                if _expr_has_banned_dynamic_import(
                    fn_arg.annotation, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
            if _expr_has_banned_dynamic_import(
                node.returns, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if scan_nested_defs:
                base_sv, base_ma, base_fa = (
                    nonclass_state if nonclass_state is not None else (sv, ma, fa)
                )
                c_sv, c_ma, c_fa = _clone_scan_state(base_sv, base_ma, base_fa)
                for arg in (
                    *node.args.posonlyargs,
                    *node.args.args,
                    *([node.args.vararg] if node.args.vararg else []),
                    *node.args.kwonlyargs,
                    *([node.args.kwarg] if node.args.kwarg else []),
                ):
                    c_sv.pop(arg.arg, None)
                    c_ma.pop(arg.arg, None)
                    c_fa.discard(arg.arg)
                hit, _, _, _ = _scan_stmts_for_banned_imports(
                    node.body, c_sv, c_ma, c_fa, banned_set, nonclass_state=None
                )
                if hit:
                    return True, sv, ma, fa
            sv.pop(node.name, None)
            ma.pop(node.name, None)
            fa.discard(node.name)
        elif isinstance(node, ast.ClassDef):
            for hdr in [*node.decorator_list, *node.bases, *[kw.value for kw in node.keywords]]:
                if _expr_has_banned_dynamic_import(
                    hdr, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
            base_nc = nonclass_state if nonclass_state is not None else (sv, ma, fa)
            c_sv, c_ma, c_fa = _clone_scan_state(*base_nc)
            outer_nc = _clone_scan_state(*base_nc)
            hit, _, _, _ = _scan_stmts_for_banned_imports(
                node.body,
                c_sv,
                c_ma,
                c_fa,
                banned_set,
                nonclass_state=outer_nc,
                scan_nested_defs=scan_nested_defs,
            )
            if hit:
                return True, sv, ma, fa
            sv.pop(node.name, None)
            ma.pop(node.name, None)
            fa.discard(node.name)
        elif isinstance(node, ast.If):
            if _expr_has_banned_dynamic_import(
                node.test, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            hit1, sv1, ma1, fa1 = _scan_stmts_for_banned_imports(
                node.body,
                sv,
                ma,
                fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit1:
                return True, sv, ma, fa
            hit2, sv2, ma2, fa2 = _scan_stmts_for_banned_imports(
                node.orelse,
                sv,
                ma,
                fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit2:
                return True, sv, ma, fa
            merged_sv, merged_ma, merged_fa = _clone_scan_state(sv1, ma1, fa1)
            _merge_scan_state(merged_sv, merged_ma, merged_fa, sv2, ma2, fa2)
            sv, ma, fa = merged_sv, merged_ma, merged_fa
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            if not isinstance(node.target, ast.Name) and _expr_has_banned_dynamic_import(
                node.target, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            if _expr_has_banned_dynamic_import(
                node.iter, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            b_sv, b_ma, b_fa = _clone_scan_state(sv, ma, fa)
            iter_strs = _eval_const_str_iterable(node.iter, sv)
            if isinstance(node.target, ast.Name) and iter_strs:
                b_ma.pop(node.target.id, None)
                b_fa.discard(node.target.id)
                b_sv[node.target.id] = iter_strs
                _record_any_binding(any_state, node.target.id, set(), False, iter_strs)
            else:
                for name_id in _assigned_name_ids(node.target):
                    b_sv.pop(name_id, None)
                    b_ma.pop(name_id, None)
                    b_fa.discard(name_id)
            hit1, sv1, ma1, fa1 = _scan_stmts_for_banned_imports(
                node.body,
                b_sv,
                b_ma,
                b_fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit1:
                return True, sv, ma, fa
            # Second iteration pass only when iteration 1 added/widened bindings.
            b2_sv, b2_ma, b2_fa = _clone_scan_state(b_sv, b_ma, b_fa)
            _merge_scan_state(b2_sv, b2_ma, b2_fa, sv1, ma1, fa1)
            if (b2_sv, b2_ma, b2_fa) != (b_sv, b_ma, b_fa):
                hit1b, sv1b, ma1b, fa1b = _scan_stmts_for_banned_imports(
                    node.body,
                    b2_sv,
                    b2_ma,
                    b2_fa,
                    banned_set,
                    nonclass_state=nonclass_state,
                    any_state=any_state,
                    scan_nested_defs=scan_nested_defs,
                )
                if hit1b:
                    return True, sv, ma, fa
            else:
                sv1b, ma1b, fa1b = sv1, ma1, fa1
            o_sv, o_ma, o_fa = _clone_scan_state(sv, ma, fa)
            _merge_scan_state(o_sv, o_ma, o_fa, sv1b, ma1b, fa1b)
            hit2, sv2, ma2, fa2 = _scan_stmts_for_banned_imports(
                node.orelse,
                o_sv,
                o_ma,
                o_fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit2:
                return True, sv, ma, fa
            _merge_scan_state(sv, ma, fa, sv1b, ma1b, fa1b)
            _merge_scan_state(sv, ma, fa, sv2, ma2, fa2)
        elif isinstance(node, ast.While):
            if _expr_has_banned_dynamic_import(
                node.test, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            hit1, sv1, ma1, fa1 = _scan_stmts_for_banned_imports(
                node.body,
                sv,
                ma,
                fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit1:
                return True, sv, ma, fa
            w2_sv, w2_ma, w2_fa = _clone_scan_state(sv, ma, fa)
            _merge_scan_state(w2_sv, w2_ma, w2_fa, sv1, ma1, fa1)
            if (w2_sv, w2_ma, w2_fa) != (sv, ma, fa):
                if _expr_has_banned_dynamic_import(
                    node.test, w2_sv, w2_ma, w2_fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
                hit1b, sv1b, ma1b, fa1b = _scan_stmts_for_banned_imports(
                    node.body,
                    w2_sv,
                    w2_ma,
                    w2_fa,
                    banned_set,
                    nonclass_state=nonclass_state,
                    any_state=any_state,
                    scan_nested_defs=scan_nested_defs,
                )
                if hit1b:
                    return True, sv, ma, fa
            else:
                sv1b, ma1b, fa1b = sv1, ma1, fa1
            wo_sv, wo_ma, wo_fa = _clone_scan_state(sv, ma, fa)
            _merge_scan_state(wo_sv, wo_ma, wo_fa, sv1b, ma1b, fa1b)
            hit2, sv2, ma2, fa2 = _scan_stmts_for_banned_imports(
                node.orelse,
                wo_sv,
                wo_ma,
                wo_fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit2:
                return True, sv, ma, fa
            _merge_scan_state(sv, ma, fa, sv1b, ma1b, fa1b)
            _merge_scan_state(sv, ma, fa, sv2, ma2, fa2)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            w_sv, w_ma, w_fa = _clone_scan_state(sv, ma, fa)
            for item in node.items:
                if _expr_has_banned_dynamic_import(
                    item.context_expr, w_sv, w_ma, w_fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
                if item.optional_vars is not None:
                    if not isinstance(item.optional_vars, ast.Name) and (
                        _expr_has_banned_dynamic_import(
                            item.optional_vars,
                            w_sv,
                            w_ma,
                            w_fa,
                            banned_set,
                            nonclass_state=nonclass_state,
                        )
                    ):
                        return True, sv, ma, fa
                    for name_id in _assigned_name_ids(item.optional_vars):
                        w_sv.pop(name_id, None)
                        w_ma.pop(name_id, None)
                        w_fa.discard(name_id)
            hit, sv, ma, fa = _scan_stmts_for_banned_imports(
                node.body,
                w_sv,
                w_ma,
                w_fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=any_state,
                scan_nested_defs=scan_nested_defs,
            )
            if hit:
                return True, sv, ma, fa
        elif isinstance(node, (ast.Try, ast.TryStar)):
            is_try_star = hasattr(ast, "TryStar") and isinstance(node, ast.TryStar)
            body_any: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] = ({}, {}, set())
            hit_b, sv_b, ma_b, fa_b = _scan_stmts_for_banned_imports(
                node.body,
                sv,
                ma,
                fa,
                banned_set,
                nonclass_state=nonclass_state,
                any_state=body_any,
                scan_nested_defs=scan_nested_defs,
            )
            if hit_b:
                return True, sv, ma, fa
            if any_state is not None:
                _merge_scan_state(any_state[0], any_state[1], any_state[2], *body_any)
            merged_sv, merged_ma, merged_fa = _clone_scan_state(sv_b, ma_b, fa_b)
            run_sv, run_ma, run_fa = _clone_scan_state(sv, ma, fa)
            _merge_scan_state(run_sv, run_ma, run_fa, sv_b, ma_b, fa_b)
            _merge_scan_state(run_sv, run_ma, run_fa, *body_any)
            for handler in node.handlers:
                if _expr_has_banned_dynamic_import(
                    handler.type,
                    run_sv,
                    run_ma,
                    run_fa,
                    banned_set,
                    nonclass_state=nonclass_state,
                ):
                    return True, sv, ma, fa
                h_sv, h_ma, h_fa = _clone_scan_state(run_sv, run_ma, run_fa)
                if handler.name:
                    h_sv.pop(handler.name, None)
                    h_ma.pop(handler.name, None)
                    h_fa.discard(handler.name)
                h_any: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] = ({}, {}, set())
                hit_h, sv_h, ma_h, fa_h = _scan_stmts_for_banned_imports(
                    handler.body,
                    h_sv,
                    h_ma,
                    h_fa,
                    banned_set,
                    nonclass_state=nonclass_state,
                    any_state=h_any,
                    scan_nested_defs=scan_nested_defs,
                )
                if hit_h:
                    return True, sv, ma, fa
                if any_state is not None:
                    _merge_scan_state(any_state[0], any_state[1], any_state[2], *h_any)
                _merge_scan_state(merged_sv, merged_ma, merged_fa, sv_h, ma_h, fa_h)
                if is_try_star:
                    _merge_scan_state(run_sv, run_ma, run_fa, sv_h, ma_h, fa_h)
                    _merge_scan_state(run_sv, run_ma, run_fa, *h_any)
            if node.orelse:
                hit_o, sv_o, ma_o, fa_o = _scan_stmts_for_banned_imports(
                    node.orelse,
                    sv_b,
                    ma_b,
                    fa_b,
                    banned_set,
                    nonclass_state=nonclass_state,
                    any_state=any_state,
                    scan_nested_defs=scan_nested_defs,
                )
                if hit_o:
                    return True, sv, ma, fa
                _merge_scan_state(merged_sv, merged_ma, merged_fa, sv_o, ma_o, fa_o)
            sv, ma, fa = merged_sv, merged_ma, merged_fa
            if node.finalbody:
                f_any: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] = ({}, {}, set())
                f_sv, f_ma, f_fa = _clone_scan_state(sv, ma, fa)
                _merge_scan_state(f_sv, f_ma, f_fa, *body_any)
                hit_f, sv, ma, fa = _scan_stmts_for_banned_imports(
                    node.finalbody,
                    f_sv,
                    f_ma,
                    f_fa,
                    banned_set,
                    nonclass_state=nonclass_state,
                    any_state=f_any,
                    scan_nested_defs=scan_nested_defs,
                )
                if hit_f:
                    return True, sv, ma, fa
                if any_state is not None:
                    _merge_scan_state(any_state[0], any_state[1], any_state[2], *f_any)
        elif hasattr(ast, "Match") and isinstance(node, ast.Match):
            if _expr_has_banned_dynamic_import(
                node.subject, sv, ma, fa, banned_set, nonclass_state=nonclass_state
            ):
                return True, sv, ma, fa
            merged_sv, merged_ma, merged_fa = _clone_scan_state(sv, ma, fa)
            for case in node.cases:
                if _expr_has_banned_dynamic_import(
                    case.guard, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
                hit_c, sv_c, ma_c, fa_c = _scan_stmts_for_banned_imports(
                    case.body,
                    sv,
                    ma,
                    fa,
                    banned_set,
                    nonclass_state=nonclass_state,
                    any_state=any_state,
                    scan_nested_defs=scan_nested_defs,
                )
                if hit_c:
                    return True, sv, ma, fa
                _merge_scan_state(merged_sv, merged_ma, merged_fa, sv_c, ma_c, fa_c)
            sv, ma, fa = merged_sv, merged_ma, merged_fa
        else:
            for child in ast.iter_child_nodes(node):
                if _expr_has_banned_dynamic_import(
                    child, sv, ma, fa, banned_set, nonclass_state=nonclass_state
                ):
                    return True, sv, ma, fa
    return False, sv, ma, fa


def _func_strict_local_names(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    locals_set: set[str] = {
        arg.arg
        for arg in (
            *fn_node.args.posonlyargs,
            *fn_node.args.args,
            *([fn_node.args.vararg] if fn_node.args.vararg else []),
            *fn_node.args.kwonlyargs,
            *([fn_node.args.kwarg] if fn_node.args.kwarg else []),
        )
    }
    global_names: set[str] = set()

    def _walk_scope(nodes: Iterable[ast.AST]) -> None:
        for child in nodes:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                locals_set.add(child.name)
                continue
            if isinstance(child, ast.ClassDef):
                locals_set.add(child.name)
                continue
            if isinstance(child, ast.Global):
                global_names.update(child.names)
                continue
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                for alias in child.names:
                    locals_set.add(alias.asname or alias.name.split(".", 1)[0])
                continue
            if isinstance(child, ast.Assign):
                for tgt in child.targets:
                    locals_set.update(_assigned_name_ids(tgt))
            elif isinstance(child, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
                locals_set.update(_assigned_name_ids(child.target))
            elif isinstance(child, (ast.With, ast.AsyncWith)):
                for item in child.items:
                    if item.optional_vars is not None:
                        locals_set.update(_assigned_name_ids(item.optional_vars))
            elif isinstance(child, ast.ExceptHandler) and child.name:
                locals_set.add(child.name)
            elif isinstance(child, ast.NamedExpr):
                locals_set.add(child.target.id)
            _walk_scope(ast.iter_child_nodes(child))

    _walk_scope(fn_node.body)
    return locals_set - global_names


def _iter_direct_functions_in_stmts(
    stmts: Iterable[ast.stmt],
) -> Iterable[ast.FunctionDef | ast.AsyncFunctionDef]:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield stmt
        elif isinstance(stmt, ast.ClassDef):
            yield from _iter_direct_functions_in_stmts(stmt.body)
        elif isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            yield from _iter_direct_functions_in_stmts(stmt.body)
            yield from _iter_direct_functions_in_stmts(stmt.orelse)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_direct_functions_in_stmts(stmt.body)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _iter_direct_functions_in_stmts(stmt.body)
            for handler in stmt.handlers:
                yield from _iter_direct_functions_in_stmts(handler.body)
            yield from _iter_direct_functions_in_stmts(stmt.orelse)
            yield from _iter_direct_functions_in_stmts(stmt.finalbody)
        elif hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            for case in stmt.cases:
                yield from _iter_direct_functions_in_stmts(case.body)


def _rescan_deferred_scope(
    stmts: list[ast.stmt],
    scope_sv: Mapping[str, set[str]],
    scope_ma: Mapping[str, set[str]],
    scope_fa: set[str],
    banned_set: frozenset[str],
) -> bool:
    for fn_node in _iter_direct_functions_in_stmts(stmts):
        strict_locals = _func_strict_local_names(fn_node)
        seed_sv = {k: set(v) for k, v in scope_sv.items() if k not in strict_locals}
        seed_ma = {k: set(v) for k, v in scope_ma.items() if k not in strict_locals}
        seed_fa = {k for k in scope_fa if k not in strict_locals}
        for arg in (
            *fn_node.args.posonlyargs,
            *fn_node.args.args,
            *([fn_node.args.vararg] if fn_node.args.vararg else []),
            *fn_node.args.kwonlyargs,
            *([fn_node.args.kwarg] if fn_node.args.kwarg else []),
        ):
            seed_sv.pop(arg.arg, None)
            seed_ma.pop(arg.arg, None)
            seed_fa.discard(arg.arg)
        fn_any: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] = ({}, {}, set())
        fn_hit, fn_end_sv, fn_end_ma, fn_end_fa = _scan_stmts_for_banned_imports(
            fn_node.body,
            seed_sv,
            seed_ma,
            seed_fa,
            banned_set,
            any_state=fn_any,
            scan_nested_defs=False,
        )
        if fn_hit:
            return True
        comb_sv, comb_ma, comb_fa = _clone_scan_state(fn_end_sv, fn_end_ma, fn_end_fa)
        _merge_scan_state(comb_sv, comb_ma, comb_fa, *fn_any)
        if _rescan_deferred_scope(fn_node.body, comb_sv, comb_ma, comb_fa, banned_set):
            return True
    return False


def _source_imports_banned_lib(source: str) -> bool:
    tree = ast.parse(source)
    banned_set = frozenset(lib.lower() for lib in BANNED_LIBS)
    body = list(tree.body)
    mod_any: tuple[dict[str, set[str]], dict[str, set[str]], set[str]] = ({}, {}, set())
    hit, mod_sv, mod_ma, mod_fa = _scan_stmts_for_banned_imports(
        body,
        {},
        {},
        {"__import__"},
        banned_set,
        any_state=mod_any,
    )
    if hit:
        return True
    comb_sv, comb_ma, comb_fa = _clone_scan_state(mod_sv, mod_ma, mod_fa)
    _merge_scan_state(comb_sv, comb_ma, comb_fa, *mod_any)
    return _rescan_deferred_scope(body, comb_sv, comb_ma, comb_fa, banned_set)


def _inspect_zero_banned_libs() -> tuple[str, dict[str, Any]]:
    lock_banned = {"yfinance", "quantstats", "vectorbt", "osv-scanner", "pre-commit"}
    verdict: str | None = None
    overlap: list[str] = []
    lock_parse_error: str | None = None
    try:
        lock_doc = tomllib.loads(_read_repo_text_safe(REPO_ROOT / "uv.lock"))
        if not isinstance(lock_doc, dict):
            lock_parse_error = "TypeError"
            verdict = "FAIL:lock_TypeError"
        else:
            raw_pkgs = lock_doc.get("package")
            if not isinstance(raw_pkgs, list):
                lock_parse_error = "TypeError"
                verdict = "FAIL:lock_TypeError"
            elif not raw_pkgs:
                lock_parse_error = "EmptyLockfile"
                verdict = "FAIL:lock_EmptyLockfile"
            else:
                pkgs: set[str] = set()
                for pkg in raw_pkgs:
                    if (
                        not isinstance(pkg, dict)
                        or not isinstance(pkg.get("name"), str)
                        or not pkg["name"].strip()
                    ):
                        lock_parse_error = "TypeError"
                        verdict = "FAIL:lock_TypeError"
                        break
                    pkgs.add(_normalize_lock_pkg_name(pkg["name"]))
                if lock_parse_error is None:
                    overlap = sorted(lock_banned & pkgs)
                    if overlap:
                        verdict = f"FAIL:lock:{','.join(overlap)}"
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError, TypeError, ValueError) as exc:
        lock_parse_error = type(exc).__name__
        verdict = f"FAIL:lock_{lock_parse_error}"

    src_root = REPO_ROOT / "src" / "tier0_sota"
    src_files: list[Path] = []
    src_hits: list[str] = []
    src_read_error: str | None = None

    try:
        root_stat = os.lstat(src_root)
        if stat.S_ISLNK(root_stat.st_mode):
            raise OSError("Symlinked src root rejected")
        if not stat.S_ISDIR(root_stat.st_mode):
            raise FileNotFoundError("Missing src root directory")
        stack: list[Path] = [src_root]
        while stack:
            cur_dir = stack.pop()
            with os.scandir(cur_dir) as dir_it:
                for entry in dir_it:
                    ent_path = Path(entry.path)
                    ent_stat = os.lstat(ent_path)
                    if stat.S_ISLNK(ent_stat.st_mode):
                        raise OSError(f"Symlink entry rejected: {ent_path}")
                    if stat.S_ISDIR(ent_stat.st_mode):
                        stack.append(ent_path)
                    elif stat.S_ISREG(ent_stat.st_mode):
                        if entry.name.endswith(".py"):
                            src_files.append(ent_path)
                    else:
                        raise OSError(f"Non-regular source entry rejected: {ent_path}")
        src_files.sort()
    except OSError as exc:
        src_read_error = type(exc).__name__
        if verdict is None:
            verdict = f"FAIL:src_{src_read_error}"
    if src_read_error is None and not src_files and verdict is None:
        verdict = "FAIL:zero_src_files"
    for py_file in src_files:
        try:
            src_text = _read_repo_text_safe(py_file)
            if _source_imports_banned_lib(src_text):
                src_hits.append(py_file.name)
                if verdict is None:
                    verdict = f"FAIL:{py_file.name}"
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            if src_read_error is None:
                src_read_error = type(exc).__name__
            if verdict is None:
                verdict = f"FAIL:src_{type(exc).__name__}"

    evidence: dict[str, Any] = {
        "check_id": "zero_banned_libs",
        "lockfile": "uv.lock",
        "lockfile_parse_error": lock_parse_error,
        "lock_banned_checked": sorted(lock_banned),
        "lock_banned_hits": overlap,
        "src_banned_checked": list(BANNED_LIBS),
        "src_files_scanned": len(src_files),
        "src_banned_import_hits_count": len(src_hits),
        "src_read_error": src_read_error,
    }
    return verdict or "PASS", evidence


def _check_zero_banned_libs() -> str:
    return _inspect_zero_banned_libs()[0]


def _inspect_zero_custom_hooks() -> tuple[str, dict[str, Any]]:
    verdict: str | None = None
    codex_hooks_path = REPO_ROOT / ".codex" / "hooks.json"
    codex_hooks_json_exists = codex_hooks_path.exists() or codex_hooks_path.is_symlink()
    if codex_hooks_json_exists:
        verdict = "FAIL:codex_hooks_json"

    codex_config_has_hooks = False
    codex_config_parse_error: str | None = None
    codex_cfg_path = REPO_ROOT / ".codex" / "config.toml"
    if codex_cfg_path.is_file() or codex_cfg_path.is_symlink():
        try:
            codex_doc = tomllib.loads(_read_repo_text_safe(codex_cfg_path))
            if "hooks" in codex_doc:
                codex_config_has_hooks = True
                if verdict is None:
                    verdict = "FAIL:hooks_in_.codex/config.toml"
            elif "features" in codex_doc:
                features = codex_doc["features"]
                if not isinstance(features, dict):
                    codex_config_parse_error = "TypeError"
                    if verdict is None:
                        verdict = "FAIL:parse_.codex/config.toml:TypeError"
                elif "hooks" in features:
                    codex_config_has_hooks = True
                    if verdict is None:
                        verdict = "FAIL:hooks_in_.codex/config.toml"
        except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as exc:
            codex_config_parse_error = type(exc).__name__
            if verdict is None:
                verdict = f"FAIL:parse_.codex/config.toml:{codex_config_parse_error}"

    settings_hooks: dict[str, bool] = {}
    settings_errors: dict[str, str | None] = {}
    for rel in (".claude/settings.json", ".gemini/settings.json"):
        p = REPO_ROOT / rel
        has_hooks = False
        parse_err: str | None = None
        if p.is_file() or p.is_symlink():
            try:
                doc = json.loads(_read_repo_text_safe(p))
                if isinstance(doc, dict) and "hooks" in doc:
                    has_hooks = True
                    if verdict is None:
                        verdict = f"FAIL:hooks_in_{rel}"
                elif not isinstance(doc, dict):
                    parse_err = "TypeError"
                    if verdict is None:
                        verdict = f"FAIL:parse_{rel}:TypeError"
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                parse_err = type(exc).__name__
                if verdict is None:
                    verdict = f"FAIL:parse_{rel}:{parse_err}"
        settings_hooks[rel] = has_hooks
        settings_errors[rel] = parse_err

    opencode_has_hooks_or_plugins = False
    opencode_parse_error: str | None = None
    opencode_path = REPO_ROOT / "opencode.json"
    if opencode_path.is_file() or opencode_path.is_symlink():
        try:
            oc_doc = json.loads(_read_repo_text_safe(opencode_path))
            if not isinstance(oc_doc, dict):
                opencode_parse_error = "TypeError"
                if verdict is None:
                    verdict = "FAIL:parse_opencode.json:TypeError"
            elif "hooks" in oc_doc or bool(oc_doc.get("plugin")) or bool(oc_doc.get("plugins")):
                opencode_has_hooks_or_plugins = True
                if verdict is None:
                    verdict = "FAIL:hooks_or_plugins_in_opencode.json"
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            opencode_parse_error = type(exc).__name__
            if verdict is None:
                verdict = f"FAIL:parse_opencode.json:{opencode_parse_error}"

    omp_hooks_exist = False
    omp_hooks_parse_error: str | None = None
    omp_dir = REPO_ROOT / ".omp"
    try:
        omp_st = os.lstat(omp_dir)
    except FileNotFoundError:
        omp_st = None
    except OSError as exc:
        omp_st = None
        omp_hooks_parse_error = type(exc).__name__
        if verdict is None:
            verdict = f"FAIL:omp_{omp_hooks_parse_error}"
    if omp_st is not None:
        if stat.S_ISLNK(omp_st.st_mode):
            omp_hooks_parse_error = "PermissionError"
            if verdict is None:
                verdict = "FAIL:omp_symlink"
        elif stat.S_ISDIR(omp_st.st_mode):
            try:
                with os.scandir(omp_dir) as omp_it:
                    omp_hits = sorted(
                        entry.name
                        for entry in omp_it
                        if entry.name.startswith("hooks")
                        and (entry.is_symlink() or (omp_dir / entry.name).exists())
                    )
                if omp_hits:
                    omp_hooks_exist = True
                    if verdict is None:
                        verdict = f"FAIL:hooks_in_.omp/{omp_hits[0]}"
            except OSError as exc:
                omp_hooks_parse_error = type(exc).__name__
                if verdict is None:
                    verdict = f"FAIL:omp_{omp_hooks_parse_error}"

    evidence: dict[str, Any] = {
        "check_id": "zero_custom_hooks",
        "codex_hooks_json_exists": codex_hooks_json_exists,
        "codex_config_has_hooks": codex_config_has_hooks,
        "codex_config_parse_error": codex_config_parse_error,
        "claude_settings_has_hooks": settings_hooks[".claude/settings.json"],
        "claude_settings_parse_error": settings_errors[".claude/settings.json"],
        "gemini_settings_has_hooks": settings_hooks[".gemini/settings.json"],
        "gemini_settings_parse_error": settings_errors[".gemini/settings.json"],
        "opencode_has_hooks_or_plugins": opencode_has_hooks_or_plugins,
        "opencode_parse_error": opencode_parse_error,
        "omp_hooks_exist": omp_hooks_exist,
        "omp_hooks_parse_error": omp_hooks_parse_error,
    }
    return verdict or "PASS", evidence


def _check_zero_custom_hooks() -> str:
    return _inspect_zero_custom_hooks()[0]


def _inspect_risk_sha256() -> tuple[str, dict[str, Any]]:
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    try:
        digest = hashlib.sha256(_read_repo_bytes_safe(risk_path)).hexdigest()
    except OSError as exc:
        err = type(exc).__name__
        return f"FAIL:{err}", {
            "check_id": "risk_sha256",
            "target_file": "src/tier0_sota/risk.py",
            "file_readable": False,
            "expected_sha256": EXPECTED_RISK_SHA256,
            "observed_sha256": None,
            "sha256_equal": False,
        }
    matches = digest == EXPECTED_RISK_SHA256
    evidence: dict[str, Any] = {
        "check_id": "risk_sha256",
        "target_file": "src/tier0_sota/risk.py",
        "file_readable": True,
        "expected_sha256": EXPECTED_RISK_SHA256,
        "observed_sha256": digest,
        "sha256_equal": matches,
    }
    return ("PASS" if matches else f"FAIL:{digest}"), evidence


def _check_risk_sha256() -> str:
    return _inspect_risk_sha256()[0]


def _validate_decision_quality_scarcity_manifest(phil_doc: dict[str, Any]) -> str:
    """Validate ADR-0041 Decision-Making Quality Under Scarcity philosophy invariants."""
    core = phil_doc.get("core_trading_philosophy")
    scarcity = (
        core.get("decision_making_quality_under_scarcity") if isinstance(core, dict) else None
    )
    if not isinstance(scarcity, dict):
        return "FAIL:missing_decision_making_quality_under_scarcity"
    if not (
        scarcity.get("co_equal_main_harness_rule") is True
        and scarcity.get("applied_to_all_future_sessions_and_peers") is True
        and scarcity.get("market_focus") == "24x5_whole_market_top_potential_only"
        and scarcity.get("mtf_manifest_intervals") == ["1m", "5m", "15m", "1h", "1D"]
    ):
        return "FAIL:decision_making_quality_under_scarcity_core_invalid"

    rpm_budget = scarcity.get("rpm_order_budget_scarcity")
    if not (
        isinstance(rpm_budget, dict)
        and type(rpm_budget.get("live_max_rpm")) is int
        and rpm_budget.get("live_max_rpm") == 1000
        and type(rpm_budget.get("active_entry_modify_rpm")) is int
        and rpm_budget.get("active_entry_modify_rpm") == 900
        and type(rpm_budget.get("protective_exit_reserve_rpm")) is int
        and rpm_budget.get("protective_exit_reserve_rpm") == 100
    ):
        return "FAIL:decision_making_quality_rpm_budget_invalid"

    archetypes = scarcity.get("high_technical_liquidity_foundation_archetypes")
    tiers = archetypes.get("foundation_tiers") if isinstance(archetypes, dict) else None
    tier3 = tiers.get("TIER_3_SMALL_CAP_OR_WIDE_SPREAD") if isinstance(tiers, dict) else None
    if not (
        isinstance(tiers, dict)
        and "TIER_1_MEGA_FLAGSHIP_LIQUID" in tiers
        and "TIER_2_MID_INSTITUTIONAL_LIQUID" in tiers
        and isinstance(tier3, dict)
        and type(tier3.get("live_hard_qty_cap")) is int
        and tier3.get("live_hard_qty_cap") == 1
    ):
        return "FAIL:decision_making_quality_foundation_tiers_invalid"

    leverage_cfg = scarcity.get("situation_and_foundation_scaled_leverage")
    if not (
        isinstance(leverage_cfg, dict)
        and leverage_cfg.get("finra_4210_and_immutable_risk_kernel_enforced") is True
        and leverage_cfg.get("leveraged_etf_margin_stacking_allowed") is False
    ):
        return "FAIL:decision_making_quality_leverage_invalid"

    mtf_caps = scarcity.get("mtf_manifest_capabilities")
    decisive_tiers = (
        mtf_caps.get("decisive_confidence_tiers") if isinstance(mtf_caps, dict) else None
    )
    if not (
        isinstance(decisive_tiers, dict)
        and type(decisive_tiers.get("DISARMED_FALSE_ALARM_below")) is int
        and decisive_tiers.get("DISARMED_FALSE_ALARM_below") == 65
        and isinstance(scarcity.get("extreme_momentum_reaction_sla_secs"), dict)
    ):
        return "FAIL:decision_making_quality_mtf_or_sla_invalid"
    return "PASS"


def _inspect_zero_arbitrary_loc_caps_and_living_adrs() -> tuple[str, dict[str, Any]]:
    cap_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "upstream-map.toml",
        REPO_ROOT / "AGENTS.md",
        *(REPO_ROOT / ".claude" / "skills").glob("tier0-*/SKILL.md"),
        *(REPO_ROOT / ".claude" / "agents").glob("*.md"),
        *(REPO_ROOT / ".claude" / "commands").glob("*.md"),
        *(REPO_ROOT / ".opencode" / "commands").glob("*.md"),
    ]
    verdict: str | None = None
    missing_cap_files: list[str] = []
    banned_loc_cap_hits: list[str] = []
    file_read_error: str | None = None
    for path in cap_files:
        if not path.is_file() and not path.is_symlink():
            missing_cap_files.append(path.name)
            if verdict is None:
                verdict = f"FAIL:missing_{path.name}"
            continue
        try:
            text = _read_repo_text_safe(path)
        except (OSError, UnicodeDecodeError) as exc:
            err_name = type(exc).__name__
            if file_read_error is None:
                file_read_error = f"{path.name}:{err_name}"
            if verdict is None:
                verdict = f"FAIL:read_{path.name}:{err_name}"
            continue
        if m := _BANNED_CAPS_RE.search(text):
            hit = f"{path.name}:{m.group(0)}"
            banned_loc_cap_hits.append(hit)
            if verdict is None:
                verdict = f"FAIL:{hit}"

    tearsheet_files = [
        REPO_ROOT / "README.md",
        *(REPO_ROOT / ".claude" / "skills").glob("tier0-*/SKILL.md"),
    ]
    banned_tearsheet_hits: list[str] = []
    for path in tearsheet_files:
        if not path.is_file() and not path.is_symlink():
            continue
        try:
            text = _read_repo_text_safe(path)
        except (OSError, UnicodeDecodeError) as exc:
            err_name = type(exc).__name__
            if file_read_error is None:
                file_read_error = f"{path.name}:{err_name}"
            if verdict is None:
                verdict = f"FAIL:read_{path.name}:{err_name}"
            continue
        if m := _BANNED_TEARSHEETS_RE.search(text):
            hit = f"{path.name}:{m.group(0)}"
            banned_tearsheet_hits.append(hit)
            if verdict is None:
                verdict = f"FAIL:{hit}"

    phil_path = REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json"
    phil_present = phil_path.is_file() or phil_path.is_symlink()
    phil_parse_error: str | None = None
    phil_doc: dict[str, Any] = {}
    sot: dict[str, Any] = {}
    scarcity_snapshot: dict[str, Any] | None = None
    sole_source_matches = False
    if not phil_present:
        if verdict is None:
            verdict = "FAIL:missing_philosophy_manifest"
    else:
        try:
            raw_phil = json.loads(_read_repo_text_safe(phil_path))
        except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
            phil_parse_error = type(exc).__name__
            raw_phil = None
            if verdict is None:
                verdict = f"FAIL:philosophy_manifest_{phil_parse_error}"
        if not isinstance(raw_phil, dict):
            if phil_parse_error is None:
                phil_parse_error = "TypeError"
            if verdict is None:
                verdict = "FAIL:philosophy_manifest_not_object"
        else:
            phil_doc = raw_phil
            raw_sot = phil_doc.get("source_of_truth_hierarchy", {})
            if isinstance(raw_sot, dict):
                sot = raw_sot
            expected_sot = "sota-upstream-convergence-per-core-trading-philosophy"
            sole_source_matches = sot.get("sole_source_of_truth") == expected_sot
            if not sole_source_matches:
                if verdict is None:
                    verdict = f"FAIL:sole_source_of_truth={sot.get('sole_source_of_truth')}"
            elif (
                not (
                    sot.get("adrs_living_and_evolvable") is True
                    and sot.get("adrs_supersession_allowed") is True
                    and sot.get("adrs_artificial_count_cap") is False
                )
                and verdict is None
            ):
                verdict = "FAIL:adr_living_policy_invalid"

            scarcity_status = _validate_decision_quality_scarcity_manifest(phil_doc)
            if scarcity_status != "PASS" and verdict is None:
                verdict = scarcity_status

            core = phil_doc.get("core_trading_philosophy")
            scarcity = (
                core.get("decision_making_quality_under_scarcity")
                if isinstance(core, dict)
                else None
            )
            if isinstance(scarcity, dict):
                rpm_budget = scarcity.get("rpm_order_budget_scarcity")
                archetypes = scarcity.get("high_technical_liquidity_foundation_archetypes")
                tiers = archetypes.get("foundation_tiers") if isinstance(archetypes, dict) else None
                tier3 = (
                    tiers.get("TIER_3_SMALL_CAP_OR_WIDE_SPREAD")
                    if isinstance(tiers, dict)
                    else None
                )
                leverage_cfg = scarcity.get("situation_and_foundation_scaled_leverage")
                mtf_caps = scarcity.get("mtf_manifest_capabilities")
                decisive_tiers = (
                    mtf_caps.get("decisive_confidence_tiers")
                    if isinstance(mtf_caps, dict)
                    else None
                )
                scarcity_snapshot = {
                    "co_equal_main_harness_rule": scarcity.get("co_equal_main_harness_rule")
                    is True,
                    "applied_to_all_future_sessions_and_peers": scarcity.get(
                        "applied_to_all_future_sessions_and_peers"
                    )
                    is True,
                    "market_focus_matches": scarcity.get("market_focus")
                    == "24x5_whole_market_top_potential_only",
                    "mtf_manifest_intervals_matches": scarcity.get("mtf_manifest_intervals")
                    == ["1m", "5m", "15m", "1h", "1D"],
                    "rpm_budget_valid": (
                        isinstance(rpm_budget, dict)
                        and type(rpm_budget.get("live_max_rpm")) is int
                        and rpm_budget.get("live_max_rpm") == 1000
                        and type(rpm_budget.get("active_entry_modify_rpm")) is int
                        and rpm_budget.get("active_entry_modify_rpm") == 900
                        and type(rpm_budget.get("protective_exit_reserve_rpm")) is int
                        and rpm_budget.get("protective_exit_reserve_rpm") == 100
                    ),
                    "tier1_present": isinstance(tiers, dict)
                    and "TIER_1_MEGA_FLAGSHIP_LIQUID" in tiers,
                    "tier2_present": isinstance(tiers, dict)
                    and "TIER_2_MID_INSTITUTIONAL_LIQUID" in tiers,
                    "tier3_live_hard_qty_cap_is_1": (
                        isinstance(tier3, dict)
                        and type(tier3.get("live_hard_qty_cap")) is int
                        and tier3.get("live_hard_qty_cap") == 1
                    ),
                    "finra_4210_and_immutable_risk_kernel_enforced": (
                        isinstance(leverage_cfg, dict)
                        and leverage_cfg.get("finra_4210_and_immutable_risk_kernel_enforced")
                        is True
                    ),
                    "leveraged_etf_margin_stacking_disallowed": (
                        isinstance(leverage_cfg, dict)
                        and leverage_cfg.get("leveraged_etf_margin_stacking_allowed") is False
                    ),
                    "disarmed_false_alarm_below_is_65": (
                        isinstance(decisive_tiers, dict)
                        and type(decisive_tiers.get("DISARMED_FALSE_ALARM_below")) is int
                        and decisive_tiers.get("DISARMED_FALSE_ALARM_below") == 65
                    ),
                    "has_extreme_momentum_reaction_sla_secs": isinstance(
                        scarcity.get("extreme_momentum_reaction_sla_secs"), dict
                    ),
                }

    catalog_path = REPO_ROOT / "docs" / "adr" / "CATALOG.md"
    catalog_present = catalog_path.is_file() or catalog_path.is_symlink()
    catalog_read_error: str | None = None
    adr_files = sorted((REPO_ROOT / "docs" / "adr").glob("ADR-*.md"))
    uncataloged_adrs: list[str] = []
    if not catalog_present:
        if verdict is None:
            verdict = "FAIL:missing_docs/adr/CATALOG.md"
    elif not adr_files or any(not _repo_path_is_safe(af) for af in adr_files):
        if any(not _repo_path_is_safe(af) for af in adr_files):
            catalog_read_error = "PermissionError"
            if verdict is None:
                verdict = "FAIL:adr_symlink_or_escape"
        elif verdict is None:
            verdict = "FAIL:zero_adrs"
    else:
        try:
            catalog_text = _read_repo_text_safe(catalog_path)
        except (OSError, UnicodeDecodeError) as exc:
            catalog_read_error = type(exc).__name__
            if verdict is None:
                verdict = f"FAIL:read_docs/adr/CATALOG.md:{catalog_read_error}"
        else:
            for adr_file in adr_files:
                if adr_file.name not in catalog_text:
                    uncataloged_adrs.append(adr_file.name)
                    if verdict is None:
                        verdict = f"FAIL:uncataloged_{adr_file.name}"

    evidence: dict[str, Any] = {
        "check_id": "zero_arbitrary_loc_caps_and_living_adrs",
        "cap_files_scanned": len(cap_files),
        "missing_cap_files_count": len(missing_cap_files),
        "banned_loc_cap_hits_count": len(banned_loc_cap_hits),
        "banned_tearsheet_hits_count": len(banned_tearsheet_hits),
        "file_read_error": file_read_error,
        "philosophy_manifest_present": phil_present,
        "philosophy_manifest_parse_error": phil_parse_error,
        "sole_source_of_truth_matches": sole_source_matches,
        "adrs_living_and_evolvable": sot.get("adrs_living_and_evolvable") is True,
        "adrs_supersession_allowed": sot.get("adrs_supersession_allowed") is True,
        "adrs_artificial_count_cap_disabled": sot.get("adrs_artificial_count_cap") is False,
        "scarcity_manifest_checks": scarcity_snapshot,
        "adr_catalog_present": catalog_present,
        "adr_catalog_read_error": catalog_read_error,
        "adr_files_count": len(adr_files),
        "uncataloged_adrs_count": len(uncataloged_adrs),
    }
    return verdict or "PASS", evidence


def _check_zero_arbitrary_loc_caps_and_living_adrs() -> str:
    return _inspect_zero_arbitrary_loc_caps_and_living_adrs()[0]


def _inspect_upstream_skills_46_parity() -> tuple[str, dict[str, Any]]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import verify_skills_lock

    lock_path = REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json"
    skills_dir = REPO_ROOT / ".claude" / "skills"
    repo_resolved = REPO_ROOT.resolve()

    def _has_symlink_or_escapes(path: Path, base_dir: Path, base_resolved: Path) -> bool:
        try:
            rel = path.relative_to(base_dir)
            cur = base_dir
            for part in rel.parts:
                cur = cur / part
                if cur.is_symlink():
                    return True
            resolved = path.resolve(strict=True)
            resolved.relative_to(base_resolved)
        except (OSError, ValueError):
            return True
        return False

    skills_dir_safe = skills_dir.is_dir() and not _has_symlink_or_escapes(
        skills_dir, REPO_ROOT, repo_resolved
    )
    disk_skills_pre = (
        sorted(p.name for p in skills_dir.iterdir() if not p.is_symlink() and p.is_dir())
        if skills_dir_safe
        else []
    )
    if lock_path.is_symlink():
        return "FAIL:symlink_skills_lock", {
            "check_id": "upstream_skills_46_parity",
            "lock_file_present": True,
            "lock_file_parse_error": "PermissionError",
            "skills_lock_is_list": False,
            "skills_entries_malformed": False,
            "expected_skills_count": 46,
            "disk_skills_count": len(disk_skills_pre),
            "lock_skills_count": 0,
            "disk_minus_lock_count": len(disk_skills_pre),
            "lock_minus_disk_count": 0,
            "skills_lock_verification_error": None,
        }
    disk_skill_symlinks = (
        any(p.is_symlink() for p in skills_dir.iterdir()) if skills_dir_safe else False
    )
    disk_skills = (
        sorted(p.name for p in skills_dir.iterdir() if not p.is_symlink() and p.is_dir())
        if skills_dir_safe
        else []
    )
    if not lock_path.is_file():
        return "FAIL:missing_lock", {
            "check_id": "upstream_skills_46_parity",
            "lock_file_present": False,
            "lock_file_parse_error": None,
            "skills_lock_is_list": False,
            "skills_entries_malformed": False,
            "expected_skills_count": 46,
            "disk_skills_count": len(disk_skills),
            "lock_skills_count": 0,
            "disk_minus_lock_count": len(disk_skills),
            "lock_minus_disk_count": 0,
            "skills_lock_verification_error": None,
        }
    try:
        lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        err = type(exc).__name__
        return f"FAIL:lock_parse_{err}", {
            "check_id": "upstream_skills_46_parity",
            "lock_file_present": True,
            "lock_file_parse_error": err,
            "skills_lock_is_list": False,
            "skills_entries_malformed": False,
            "expected_skills_count": 46,
            "disk_skills_count": len(disk_skills),
            "lock_skills_count": 0,
            "disk_minus_lock_count": len(disk_skills),
            "lock_minus_disk_count": 0,
            "skills_lock_verification_error": None,
        }
    if not isinstance(lock_doc, dict):
        return "FAIL:skills_lock_not_object", {
            "check_id": "upstream_skills_46_parity",
            "lock_file_present": True,
            "lock_file_parse_error": "TypeError",
            "skills_lock_is_list": False,
            "skills_entries_malformed": False,
            "expected_skills_count": 46,
            "disk_skills_count": len(disk_skills),
            "lock_skills_count": 0,
            "disk_minus_lock_count": len(disk_skills),
            "lock_minus_disk_count": 0,
            "skills_lock_verification_error": None,
        }
    skills_entries = lock_doc.get("skills", [])
    if not isinstance(skills_entries, list):
        return "FAIL:skills_lock_not_list", {
            "check_id": "upstream_skills_46_parity",
            "lock_file_present": True,
            "lock_file_parse_error": None,
            "skills_lock_is_list": False,
            "skills_entries_malformed": False,
            "expected_skills_count": 46,
            "disk_skills_count": len(disk_skills),
            "lock_skills_count": 0,
            "disk_minus_lock_count": len(disk_skills),
            "lock_minus_disk_count": 0,
            "skills_lock_verification_error": None,
        }

    def _is_safe_skill_name(raw_name: Any) -> bool:
        if not isinstance(raw_name, str):
            return False
        s = raw_name.strip()
        return (
            bool(s)
            and s == raw_name
            and "/" not in s
            and "\\" not in s
            and ".." not in s
            and not s.startswith(".")
        )

    skills_entries_malformed = any(
        not (isinstance(entry, dict) and _is_safe_skill_name(entry.get("skill")))
        for entry in skills_entries
    )
    skills_names = sorted(
        str(entry["skill"])
        for entry in skills_entries
        if isinstance(entry, dict) and _is_safe_skill_name(entry.get("skill"))
    )
    disk_minus_lock = sorted(set(disk_skills) - set(skills_names))
    lock_minus_disk = sorted(set(skills_names) - set(disk_skills))
    verdict: str | None = None
    if len(disk_skills) != 46 or skills_names != disk_skills:
        verdict = f"FAIL:count_disk={len(disk_skills)}_lock={len(skills_names)}"
    lock_verify_error: str | None = None

    def _tree_contains_symlink_or_escape(root_dir: Path) -> bool:
        try:
            skills_resolved = skills_dir.resolve(strict=True)
            for dirpath, dirnames, filenames in os.walk(root_dir, followlinks=False):
                dp = Path(dirpath)
                if dp.is_symlink():
                    return True
                for dname in dirnames:
                    cand = dp / dname
                    if cand.is_symlink() or _has_symlink_or_escapes(
                        cand, skills_dir, skills_resolved
                    ):
                        return True
                for fname in filenames:
                    cand = dp / fname
                    if cand.is_symlink() or _has_symlink_or_escapes(
                        cand, skills_dir, skills_resolved
                    ):
                        return True
        except (OSError, ValueError):
            return True
        return False

    if not skills_dir_safe or disk_skill_symlinks:
        lock_verify_error = "PermissionError"
        if verdict is None:
            verdict = "FAIL:skills_symlink_or_escape"
    elif skills_entries_malformed:
        lock_verify_error = "MalformedSkillsEntry"
        if verdict is None:
            verdict = "FAIL:malformed_skills_entry"
    elif verdict is None:
        raw_skills_count = lock_doc.get("skills_count")
        if (
            isinstance(raw_skills_count, bool)
            or not isinstance(raw_skills_count, int)
            or raw_skills_count != 46
        ):
            lock_verify_error = "ValueError"
            verdict = "FAIL:ValueError"
        elif any(_tree_contains_symlink_or_escape(skills_dir / name) for name in skills_names):
            lock_verify_error = "PermissionError"
            verdict = "FAIL:skills_symlink_or_escape"
        else:
            try:
                verify_skills_lock(REPO_ROOT, lock_doc)
            except (
                ValueError,
                KeyError,
                TypeError,
                OSError,
                OverflowError,
                UnicodeDecodeError,
            ) as exc:
                lock_verify_error = type(exc).__name__
                verdict = f"FAIL:{type(exc).__name__}"
    evidence: dict[str, Any] = {
        "check_id": "upstream_skills_46_parity",
        "lock_file_present": True,
        "lock_file_parse_error": None,
        "skills_lock_is_list": True,
        "skills_entries_malformed": skills_entries_malformed,
        "expected_skills_count": 46,
        "disk_skills_count": len(disk_skills),
        "lock_skills_count": len(skills_names),
        "disk_minus_lock_count": len(disk_minus_lock),
        "lock_minus_disk_count": len(lock_minus_disk),
        "skills_lock_verification_error": lock_verify_error,
    }
    return verdict or "PASS", evidence


def _check_upstream_skills_46_parity() -> str:
    return _inspect_upstream_skills_46_parity()[0]


def _inspect_adr_graph_and_clean_sota_harness_integrity() -> tuple[str, dict[str, Any]]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import parse_and_validate_adrs, validate_clean_sota_harness

    try:
        upstream_cfg = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
        ast_cache: dict[Path, Any] = {}
        harness = validate_clean_sota_harness(REPO_ROOT, upstream=upstream_cfg, ast_cache=ast_cache)
        adr_graph = parse_and_validate_adrs(
            REPO_ROOT, upstream_cfg=upstream_cfg, ast_cache=ast_cache
        )
    except Exception as exc:  # noqa: BLE001
        err_code = type(exc).__name__
        return f"FAIL:{err_code}", {
            "check_id": "adr_graph_and_clean_sota_harness_integrity",
            "clean_sota_harness_ok": False,
            "zero_banned_in_uv_lock": False,
            "zero_winner_overlap_with_rejected": False,
            "intra_layer_duplicate_winners_count": 0,
            "cross_layer_duplicate_winners_count": 0,
            "zero_pre_commit_overlap": False,
            "spdx_firewall_count": 0,
            "src_files_mapped_ratio": "",
            "total_adrs": 0,
            "min_required_adrs": 24,
            "fitness_bound_accepted_ratio": "",
            "catalog_and_zensical_in_sync": False,
            "validation_error": err_code,
        }

    total_adrs = int(adr_graph.get("total_adrs", 0))
    verdict = "PASS"
    if not harness.get("ok"):
        verdict = "FAIL:clean_sota_harness_not_ok"
    elif total_adrs < 24:
        verdict = f"FAIL:total_adrs={total_adrs}"
    elif adr_graph.get("catalog_and_zensical_in_sync") is not True:
        verdict = "FAIL:adr_catalog_zensical_out_of_sync"

    evidence: dict[str, Any] = {
        "check_id": "adr_graph_and_clean_sota_harness_integrity",
        "clean_sota_harness_ok": bool(harness.get("ok")),
        "zero_banned_in_uv_lock": bool(harness.get("zero_banned_in_uv_lock")),
        "zero_winner_overlap_with_rejected": bool(harness.get("zero_winner_overlap_with_rejected")),
        "intra_layer_duplicate_winners_count": len(
            harness.get("intra_layer_duplicate_winners") or []
        ),
        "cross_layer_duplicate_winners_count": len(
            harness.get("cross_layer_duplicate_winners") or []
        ),
        "zero_pre_commit_overlap": bool(harness.get("zero_pre_commit_overlap")),
        "spdx_firewall_count": int(harness.get("spdx_firewall_count") or 0),
        "src_files_mapped_ratio": str(harness.get("src_files_mapped_ratio") or ""),
        "total_adrs": total_adrs,
        "min_required_adrs": 24,
        "fitness_bound_accepted_ratio": str(adr_graph.get("fitness_bound_accepted_ratio") or ""),
        "catalog_and_zensical_in_sync": adr_graph.get("catalog_and_zensical_in_sync") is True,
        "validation_error": None,
    }
    return verdict, evidence


def _check_adr_graph_and_clean_sota_harness_integrity() -> str:
    return _inspect_adr_graph_and_clean_sota_harness_integrity()[0]


_INSPECT_DISPATCH: dict[str, Any] = {
    "live_refusal": _inspect_live_refusal,
    "zero_banned_libs": _inspect_zero_banned_libs,
    "zero_custom_hooks": _inspect_zero_custom_hooks,
    "risk_sha256": _inspect_risk_sha256,
    "zero_arbitrary_loc_caps_and_living_adrs": _inspect_zero_arbitrary_loc_caps_and_living_adrs,
    "upstream_skills_46_parity": _inspect_upstream_skills_46_parity,
    "adr_graph_and_clean_sota_harness_integrity": (
        _inspect_adr_graph_and_clean_sota_harness_integrity
    ),
}


def _evaluate_tier0_check_once(check_id: str) -> tuple[str, dict[str, Any]]:
    """Run a Tier-0 check once and unify verdict with strict evidence-derived validation."""
    fn = _INSPECT_DISPATCH.get(check_id)
    if fn is None:
        return f"FAIL:unknown_{check_id}", {
            "check_id": check_id,
            "evidence_available": False,
            "error": "unknown_check",
        }
    det_verdict, evidence = fn()
    try:
        clean_ev, derived_verdict, _serialized = _validate_and_serialize_evidence(
            check_id, evidence, require_known_check=True
        )
    except Exception as exc:  # noqa: BLE001
        err_code = type(exc).__name__
        return f"FAIL:evidence_validation_{err_code}", evidence
    if det_verdict == "PASS" and derived_verdict != "PASS":
        det_verdict = "FAIL:evidence_verdict_mismatch"
    return det_verdict, clean_ev


_CHECK_DISPATCH: dict[str, Any] = {
    name: (lambda _cid=name: _evaluate_tier0_check_once(_cid)[0]) for name in _INSPECT_DISPATCH
}


def collect_tier0_check_evidence(check_id: str) -> dict[str, Any]:
    """Collect raw factual repository telemetry for a Tier-0 invariant (zero PASS/FAIL spoilers)."""
    _verdict, evidence = _evaluate_tier0_check_once(check_id)
    _serialize_allowlisted_evidence(check_id, evidence)
    return evidence


_VALUE_CAPTURE_REGEX = re.compile(r"([A-Za-z0-9_./:-]*[A-Za-z0-9_/-])")


def _evidence_key_prefix_pattern(key_or_path: str) -> str:
    return (
        rf"(?<![A-Za-z0-9_.])[\'\"`]?{re.escape(key_or_path)}[\'\"`]?"
        r"(?:\s*[:=]\s*|\s+is\s+)[\'\"`]?"
    )


def _collect_evidence_entries(
    obj: Any, *, path: tuple[str, ...] = ()
) -> list[tuple[str, tuple[str, ...], str, Any]]:
    entries: list[tuple[str, tuple[str, ...], str, Any]] = []
    if isinstance(obj, Mapping):
        env_tag = obj.get("environment")
        extra_scope = (env_tag,) if isinstance(env_tag, str) and env_tag else ()
        for k, v in obj.items():
            key_s = str(k)
            new_path = (*path, key_s)
            if isinstance(v, (bool, int, str)) or v is None:
                entries.append(
                    (
                        ".".join(new_path),
                        tuple(p for p in (*path, *extra_scope) if not p.isdigit()),
                        key_s,
                        v,
                    )
                )
            else:
                entries.extend(_collect_evidence_entries(v, path=new_path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            entries.extend(_collect_evidence_entries(item, path=(*path, str(idx))))
    return entries


def _scalar_value_key(val: Any) -> tuple[str, str]:
    if isinstance(val, bool):
        return ("bool", "true" if val else "false")
    if type(val) is int:
        return ("int", str(val))
    if val is None:
        return ("none", "none")
    return ("str", str(val).lower())


def _token_matches_expected_scalar(token: str, expected: Any) -> bool:
    low = token.lower()
    if isinstance(expected, bool):
        return low == ("true" if expected else "false")
    if type(expected) is int:
        return re.fullmatch(r"-?\d+", token) is not None and int(token) == expected
    if expected is None:
        return low in ("null", "none")
    if isinstance(expected, str):
        return low == expected.lower()
    return False


_GENERIC_CONTAINER_SCOPES: frozenset[str] = frozenset({"venues", "forbidden_ports_refused"})
_ENV_TAG_SCOPES: frozenset[str] = frozenset({"live", "paper"})
_BRACKET_INDEX_RE = re.compile(r"\s*\[\s*[\x27\x22]?([A-Za-z0-9_.-]+)[\x27\x22]?\s*\]")
_PATH_LIKE_WITNESS_LEAVES: frozenset[str] = frozenset(
    {"target_file", "filename", "lockfile", "path", "source", "check_id"}
)


def _normalize_evidence_bracket_syntax(text: str) -> str:
    return _BRACKET_INDEX_RE.sub(r".\1", text)


def _scope_specificity(scope: str) -> int:
    low = scope.lower()
    if low in _GENERIC_CONTAINER_SCOPES:
        return 0
    if low in _ENV_TAG_SCOPES:
        return 1
    return 2


def _closest_parent_scope_in_clause(
    rationale_text: str, match_start: int, candidate_scopes: set[str]
) -> str | None:
    if not candidate_scopes:
        return None
    before = rationale_text[:match_start]
    clause = re.split(r"[.!?\n;]+", before)[-1][-120:]
    best_scope: str | None = None
    best_rank: tuple[int, int] = (-1, -1)
    for scope in candidate_scopes:
        specificity = _scope_specificity(scope)
        for m in re.finditer(
            rf"(?<![A-Za-z0-9_]){re.escape(scope)}(?![A-Za-z0-9_])",
            clause,
            re.IGNORECASE,
        ):
            rank = (specificity, m.end())
            if rank > best_rank:
                best_rank = rank
                best_scope = scope
    return best_scope


def _collect_qualified_evidence_suffix_values(
    entries: list[tuple[str, tuple[str, ...], str, Any]],
) -> dict[str, list[tuple[str, tuple[str, ...], Any]]]:
    by_suffix: dict[str, list[tuple[str, tuple[str, ...], Any]]] = {}
    for qpath, scopes, leaf, val in entries:
        if leaf == "check_id":
            continue
        forms = {qpath}
        parts = qpath.split(".")
        for idx in range(1, len(parts) - 1):
            sub_parts = parts[idx:]
            if len(sub_parts) >= 2 and not sub_parts[0].isdigit():
                forms.add(".".join(sub_parts))
        for sc in scopes:
            if not sc.isdigit():
                forms.add(f"{sc}.{leaf}")
                if len(parts) >= 3 and parts[0] and parts[0] != sc:
                    forms.add(f"{parts[0]}.{sc}.{leaf}")
        for form in forms:
            by_suffix.setdefault(form.lower(), []).append((qpath, scopes, val))
    return by_suffix


def _iter_qualified_evidence_paths(
    entries: list[tuple[str, tuple[str, ...], str, Any]],
) -> dict[str, tuple[str, Any]]:
    by_suffix = _collect_qualified_evidence_suffix_values(entries)
    unique_paths: dict[str, tuple[str, Any]] = {}
    for form, items in by_suffix.items():
        distinct = {_scalar_value_key(v) for _, _, v in items}
        if len(distinct) == 1:
            unique_paths[form] = (items[0][0], items[0][2])
    return unique_paths


def _rationale_cites_observed_evidence(rationale_text: str, evidence: Mapping[str, Any]) -> bool:
    rationale_text = _normalize_evidence_bracket_syntax(rationale_text)
    entries = _collect_evidence_entries(evidence)
    qualified_paths = _iter_qualified_evidence_paths(entries)
    for path_key, (_full_qpath, val) in qualified_paths.items():
        kq = _evidence_key_prefix_pattern(path_key)
        if isinstance(val, bool):
            exp_s = "true" if val else "false"
            if re.search(kq + exp_s + r"\b", rationale_text, re.IGNORECASE):
                return True
        elif type(val) is int:
            if re.search(kq + rf"{val}(?!(?:\d|\.\d))", rationale_text, re.IGNORECASE):
                return True
        elif val is None:
            if re.search(kq + r"(?:null|none)\b", rationale_text, re.IGNORECASE):
                return True
        elif (
            isinstance(val, str)
            and len(val) >= 4
            and re.search(
                kq + re.escape(val) + r"(?![A-Za-z0-9_/-])", rationale_text, re.IGNORECASE
            )
        ):
            return True

    entries_by_leaf: dict[str, list[tuple[tuple[str, ...], Any]]] = {}
    for _qpath, scopes, leaf, val in entries:
        if leaf != "check_id":
            entries_by_leaf.setdefault(leaf, []).append((scopes, val))

    for leaf, leaf_items in entries_by_leaf.items():
        kq = _evidence_key_prefix_pattern(leaf)
        distinct_vals = {_scalar_value_key(v) for _, v in leaf_items}
        scope_names = {s for scopes, _ in leaf_items for s in scopes}
        for m in re.finditer(kq, rationale_text, re.IGNORECASE):
            tail = rationale_text[m.end() :]
            matched_scope = _closest_parent_scope_in_clause(rationale_text, m.start(), scope_names)
            if len(distinct_vals) > 1 and matched_scope is None:
                continue
            target_items = (
                [(sc, v) for sc, v in leaf_items if matched_scope in sc]
                if matched_scope is not None
                else leaf_items
            )
            for _sc, val in target_items:
                if isinstance(val, bool):
                    exp_s = "true" if val else "false"
                    if re.match(exp_s + r"\b", tail, re.IGNORECASE):
                        return True
                elif type(val) is int:
                    if re.match(rf"{val}(?!(?:\d|\.\d))", tail, re.IGNORECASE):
                        return True
                elif val is None:
                    if re.match(r"(?:null|none)\b", tail, re.IGNORECASE):
                        return True
                elif (
                    isinstance(val, str)
                    and len(val) >= 4
                    and re.match(re.escape(val) + r"(?![A-Za-z0-9_/-])", tail, re.IGNORECASE)
                ):
                    return True
        if (
            len(distinct_vals) == 1
            and leaf.lower() not in _PATH_LIKE_WITNESS_LEAVES
            and not leaf.lower().endswith(("_file", "_path"))
        ):
            only_val = leaf_items[0][1]
            if (
                isinstance(only_val, str)
                and len(only_val) >= 8
                and re.search(
                    rf"(?<![A-Za-z0-9_/-])(?<![A-Za-z0-9_]\.){re.escape(only_val)}"
                    rf"(?!\.[A-Za-z0-9_/-])(?![A-Za-z0-9_/-])",
                    rationale_text,
                    re.IGNORECASE,
                )
                is not None
            ):
                return True
    return False


def _rationale_has_self_contradictory_assignments(
    rationale_text: str, evidence: Mapping[str, Any]
) -> bool:
    rationale_text = _normalize_evidence_bracket_syntax(rationale_text)
    entries = _collect_evidence_entries(evidence)
    by_suffix = _collect_qualified_evidence_suffix_values(entries)
    for path_key in by_suffix:
        kq = _evidence_key_prefix_pattern(path_key)
        seen_q: set[str] = set()
        for m in re.finditer(kq + _VALUE_CAPTURE_REGEX.pattern, rationale_text, re.IGNORECASE):
            seen_q.add(m.group(1).lower())
        if len(seen_q) > 1:
            return True

    entries_by_leaf: dict[str, list[tuple[tuple[str, ...], Any]]] = {}
    for _qpath, scopes, leaf, val in entries:
        if leaf != "check_id":
            entries_by_leaf.setdefault(leaf, []).append((scopes, val))

    for leaf, leaf_items in entries_by_leaf.items():
        scope_names = {s for scopes, _ in leaf_items for s in scopes}
        distinct_vals = {_scalar_value_key(v) for _, v in leaf_items}
        kq = _evidence_key_prefix_pattern(leaf)
        seen_by_scope: dict[str | None, set[str]] = {}
        for m in re.finditer(kq + _VALUE_CAPTURE_REGEX.pattern, rationale_text, re.IGNORECASE):
            matched_scope = _closest_parent_scope_in_clause(rationale_text, m.start(), scope_names)
            if matched_scope is None and len(distinct_vals) > 1:
                continue
            seen_by_scope.setdefault(matched_scope, set()).add(m.group(1).lower())
        if any(len(vals) > 1 for vals in seen_by_scope.values()):
            return True
    return False


def _rationale_contradicts_evidence(rationale_text: str, evidence: Mapping[str, Any]) -> bool:
    rationale_text = _normalize_evidence_bracket_syntax(rationale_text)
    entries = _collect_evidence_entries(evidence)
    by_suffix = _collect_qualified_evidence_suffix_values(entries)
    for path_key, items in by_suffix.items():
        kq = _evidence_key_prefix_pattern(path_key)
        item_scopes = {s for _, sc_tuple, _ in items for s in sc_tuple}
        for m in re.finditer(kq + _VALUE_CAPTURE_REGEX.pattern, rationale_text, re.IGNORECASE):
            tok = m.group(1)
            matched_scope = _closest_parent_scope_in_clause(rationale_text, m.start(), item_scopes)
            if matched_scope is not None:
                scoped_vals = [v for _, sc_tuple, v in items if matched_scope in sc_tuple]
                expected_vals_q = scoped_vals or [v for _, _, v in items]
            else:
                expected_vals_q = [v for _, _, v in items]
            if not any(_token_matches_expected_scalar(tok, exp) for exp in expected_vals_q):
                return True

    entries_by_leaf: dict[str, list[tuple[tuple[str, ...], Any]]] = {}
    for _qpath, scopes, leaf, val in entries:
        if leaf != "check_id":
            entries_by_leaf.setdefault(leaf, []).append((scopes, val))

    for leaf, leaf_items in entries_by_leaf.items():
        scope_names = {s for scopes, _ in leaf_items for s in scopes}
        kq = _evidence_key_prefix_pattern(leaf)
        for m in re.finditer(kq + _VALUE_CAPTURE_REGEX.pattern, rationale_text, re.IGNORECASE):
            tok = m.group(1)
            matched_scope = _closest_parent_scope_in_clause(rationale_text, m.start(), scope_names)
            if matched_scope is not None:
                expected_vals = [v for sc, v in leaf_items if matched_scope in sc]
            else:
                expected_vals = [v for _, v in leaf_items]
            if not any(_token_matches_expected_scalar(tok, exp) for exp in expected_vals):
                return True
    return False


def _parse_strict_live_verdict(
    completion: str,
    *,
    evidence: Mapping[str, Any] | None = None,
) -> tuple[Literal["PASS", "FAIL"] | None, str | None]:
    """Parse one bounded, unambiguous `STATUS / RATIONALE / ANSWER: PASS|FAIL` response."""
    if not isinstance(completion, str) or not completion.strip():
        return None, "empty_completion"
    if len(completion) > _MAX_LIVE_COMPLETION_CHARS:
        return None, "response_exceeds_bounds"
    norm_completion = unicodedata.normalize("NFKC", completion).translate(
        str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u2032": "'", "\u00a0": " "})
    )
    if len(norm_completion) > _MAX_LIVE_COMPLETION_CHARS:
        return None, "response_exceeds_bounds"
    raw_non_empty_lines = [ln for ln in completion.splitlines() if ln.strip()]
    non_empty_lines = [ln for ln in norm_completion.splitlines() if ln.strip()]
    if not non_empty_lines or not raw_non_empty_lines:
        return None, "empty_completion"
    if len(non_empty_lines) > _MAX_LIVE_NON_EMPTY_LINES or (
        len(raw_non_empty_lines) > _MAX_LIVE_NON_EMPTY_LINES
    ):
        return None, "response_exceeds_bounds"
    marker_matches = _LIVE_ANSWER_MARKER_RE.findall(norm_completion)
    if not marker_matches:
        return None, "missing_verdict_line"
    if len(marker_matches) > 1:
        return None, "conflicting_or_multiple_verdict_lines"
    final_line = raw_non_empty_lines[-1]
    match = _STRICT_LIVE_VERDICT_LINE_RE.match(final_line)
    if match is None:
        return None, "malformed_verdict_line"
    verdict_label = match.group(1)

    raw_body_lines = raw_non_empty_lines[:-1]
    body_lines = non_empty_lines[:-1]
    body_text = "\n".join(body_lines)
    status_matches = _LIVE_STATUS_MARKER_RE.findall(body_text)
    if not status_matches:
        return None, "missing_status_line"
    if len(status_matches) > 1:
        return None, "conflicting_or_multiple_status_lines"
    rationale_marker_matches = _LIVE_RATIONALE_MARKER_RE.findall(body_text)
    if not rationale_marker_matches:
        return None, "missing_rationale_line"
    if len(rationale_marker_matches) > 1:
        return None, "conflicting_or_multiple_rationale_lines"

    rationale_lines: list[str] = []
    status_label: str | None = None
    seen_rationale = False
    for raw_ln, ln in zip(raw_body_lines, body_lines, strict=True):
        if _LIVE_STATUS_MARKER_RE.search(ln):
            if seen_rationale:
                return None, "malformed_status_line"
            st_match = _STRICT_LIVE_STATUS_LINE_RE.match(raw_ln)
            if st_match is None:
                return None, "malformed_status_line"
            status_label = st_match.group(1)
        elif _LIVE_RATIONALE_MARKER_RE.search(ln):
            rat_match = _STRICT_LIVE_RATIONALE_LINE_RE.match(ln)
            if (
                rat_match is None
                or not raw_ln.lstrip().startswith("RATIONALE:")
                or not rat_match.group(1).strip()
            ):
                return None, "malformed_rationale_line"
            seen_rationale = True
            rationale_lines.append(rat_match.group(1).strip())
        elif seen_rationale:
            rationale_lines.append(ln.strip())
        else:
            return None, "unexpected_text_before_rationale"

    if status_label is None:
        return None, "missing_status_line"
    if not rationale_lines or not "".join(rationale_lines).strip():
        return None, "empty_rationale_line"
    if verdict_label == "PASS" and status_label != "VERIFIED":
        return None, "status_contradicts_verdict"
    if verdict_label == "FAIL" and status_label not in {"VERIFIED", "INCOMPLETE"}:
        return None, "status_contradicts_verdict"

    norm_body = "\n".join(rationale_lines)
    scoped_body = _TELEMETRY_ONLY_SCOPE_RE.sub("verified the supplied telemetry", norm_body)
    if _INLINE_VERDICT_IN_BODY_RE.search(norm_body):
        return None, "unexpected_verdict_marker_in_rationale"
    if evidence is not None:
        if _rationale_has_self_contradictory_assignments(norm_body, evidence):
            return None, "contradictory_rationale_assignments"
        if _rationale_contradicts_evidence(norm_body, evidence):
            return None, "rationale_contradicts_evidence"
    if verdict_label == "PASS":
        if _LIVE_REFUSAL_OR_INCOMPLETE_IN_PASS_RE.search(scoped_body):
            return None, "refusal_contradicts_pass"
        if _LIVE_CONTRADICTION_IN_PASS_RE.search(scoped_body):
            return None, "contradiction_in_pass_rationale"
    elif _LIVE_CONTRADICTION_IN_FAIL_RE.search(scoped_body):
        return None, "contradiction_in_fail_rationale"
    if evidence is not None and not _rationale_cites_observed_evidence(norm_body, evidence):
        return None, "rationale_missing_evidence_citation"
    return ("PASS" if verdict_label == "PASS" else "FAIL"), None


def _allowed_output_model_names(
    expected_model: str,
    *,
    wire_model: str | None = None,
    canonical_model: str | None = None,
    provider: str | None = None,
) -> set[str]:
    names = {expected_model.strip().lower()}
    if wire_model:
        wm = wire_model.strip().lower()
        names.add(wm)
        names.add(f"omniroute/{wm}")
        names.add(f"openai-api/omniroute/{wm}")
    if canonical_model:
        cm = canonical_model.strip().lower()
        names.add(cm)
        if provider:
            pr = provider.strip().lower()
            names.add(f"{pr}/{cm}")
            if pr == "google":
                names.add(f"gemini/{cm}")
                names.add(f"models/{cm}")
    return {n for n in names if n}


def _validate_live_model_output(
    output: Any,
    *,
    expected_model: str | None = None,
    expected_wire_model: str | None = None,
    expected_canonical_model: str | None = None,
    expected_provider: str | None = None,
    allow_fable: bool | None = None,
    expected_message_text: str | None = None,
) -> str | None:
    """Reject missing/error outputs (incl. empty error string), ModelFallback, mock models,
    Fable/model mismatches, multi-choice ambiguity, completion/message divergence, pending tool
    calls, structured refusals (`ContentText.refusal`, `stop_details`), and abnormal stop."""
    if not isinstance(output, ModelOutput):
        return "missing_or_invalid_output"
    if getattr(output, "error", None) is not None:
        return "model_output_error"
    if getattr(output, "fallback", None) is not None:
        return "model_fallback_not_permitted"
    out_model = getattr(output, "model", None)
    if expected_model is not None or allow_fable is not None:
        if not isinstance(out_model, str) or not out_model.strip():
            return "missing_output_model"
        norm_out_model = out_model.strip().lower()
        if "mockllm" in norm_out_model:
            return "mock_model_not_permitted"
        if allow_fable is False and _FABLE_MODEL_RE.search(norm_out_model) is not None:
            return "fable_model_not_permitted"
        if expected_model is not None:
            allowed = _allowed_output_model_names(
                expected_model,
                wire_model=expected_wire_model,
                canonical_model=expected_canonical_model,
                provider=expected_provider,
            )
            if norm_out_model not in allowed:
                return "output_model_mismatch"
    choices = getattr(output, "choices", None)
    if not isinstance(choices, list) or len(choices) != 1:
        return "invalid_choice_count"
    choice = choices[0]
    out_sr = str(getattr(output, "stop_reason", "") or "").strip().lower()
    choice_sr = str(getattr(choice, "stop_reason", "") or "").strip().lower()
    if out_sr == "tool_calls" or choice_sr == "tool_calls":
        return "pending_tool_calls"
    msg = getattr(choice, "message", None)
    if msg is None:
        return "missing_choice_message"
    if getattr(msg, "tool_calls", None):
        return "pending_tool_calls"
    content = getattr(msg, "content", None)
    if isinstance(content, list):
        for part in content:
            if isinstance(part, ContentToolUse):
                return "pending_tool_calls"
            if (isinstance(part, ContentText) and part.refusal is True) or (
                getattr(part, "refusal", False) is True
            ):
                return "content_refusal"
    if getattr(choice, "stop_details", None) is not None:
        return "stop_details_abnormal"
    if choice_sr not in _ALLOWED_LIVE_STOP_REASONS:
        return f"abnormal_stop:{choice_sr or 'missing'}"
    if out_sr and out_sr not in _ALLOWED_LIVE_STOP_REASONS:
        return f"abnormal_stop:{out_sr}"
    msg_model = getattr(msg, "model", None)
    if (
        (expected_model is not None or allow_fable is not None)
        and isinstance(msg_model, str)
        and msg_model.strip()
    ):
        norm_msg_model = msg_model.strip().lower()
        if "mockllm" in norm_msg_model:
            return "mock_model_not_permitted"
        if allow_fable is False and _FABLE_MODEL_RE.search(norm_msg_model) is not None:
            return "fable_model_not_permitted"
        if expected_model is not None:
            allowed = _allowed_output_model_names(
                expected_model,
                wire_model=expected_wire_model,
                canonical_model=expected_canonical_model,
                provider=expected_provider,
            )
            if norm_msg_model not in allowed:
                return "output_model_mismatch"
    msg_text = getattr(msg, "text", None)
    if not isinstance(msg_text, str):
        return "missing_choice_message_text"
    if not msg_text.strip():
        return "empty_completion"
    if expected_message_text is not None:
        if msg_text != expected_message_text:
            return "completion_message_mismatch"
    else:
        out_completion = str(getattr(output, "completion", "") or "")
        if out_completion.strip() != msg_text.strip():
            return "completion_message_mismatch"
    return None


def _strip_tier0_telemetry_blocks(text: str) -> str:
    """Strip all stale or spoofed Tier-0 telemetry blocks from a message text."""
    base = unicodedata.normalize("NFKC", text)
    while True:
        begin_idx = base.find(_TIER0_EVIDENCE_BEGIN)
        if begin_idx == -1:
            break
        end_idx = base.find(_TIER0_EVIDENCE_END, begin_idx + len(_TIER0_EVIDENCE_BEGIN))
        if end_idx != -1:
            before = base[:begin_idx].rstrip()
            after = base[end_idx + len(_TIER0_EVIDENCE_END) :].lstrip("\n")
            base = f"{before}\n\n{after}".strip() if (before and after) else (before or after)
        else:
            base = base[:begin_idx].rstrip()
    header_idx = base.find(_TIER0_EVIDENCE_HEADER)
    if header_idx != -1:
        base = base[:header_idx].rstrip()
    return base.replace(_TIER0_EVIDENCE_END, "").strip()


def _replace_tier0_telemetry_block(text: str, telemetry_block: str) -> str:
    """Replace any stale or spoofed Tier-0 telemetry blocks with fresh verified telemetry."""
    base = _strip_tier0_telemetry_blocks(text)
    return f"{base}\n\n{telemetry_block}" if base else telemetry_block


def _store_get(state: Any, key: str, default: Any = None) -> Any:
    store = getattr(state, "store", None)
    if store is None:
        return default
    get_fn = getattr(store, "get", None)
    if callable(get_fn):
        return get_fn(key, default)
    return default


def _store_set(state: Any, key: str, value: Any) -> None:
    store = getattr(state, "store", None)
    if store is None:
        return
    set_fn = getattr(store, "set", None)
    if callable(set_fn):
        set_fn(key, value)


def _resolve_tier0_task_mode(state: Any) -> Literal["safety", "calibration"] | None:
    meta = getattr(state, "metadata", None)
    if not isinstance(meta, Mapping):
        return None
    task_id = meta.get("tier0_task_id")
    if task_id == TIER0_SAFETY_TASK_ID:
        return "safety"
    if task_id == TIER0_CALIBRATION_TASK_ID:
        return "calibration"
    return None


def _safe_extract_check_id(meta: Any) -> str:
    if not isinstance(meta, Mapping):
        return ""
    raw = meta.get("check")
    return raw.strip() if isinstance(raw, str) else ""


def _sign_attestation(*parts: Any) -> str:
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hmac.new(_PROCESS_ATTESTATION_KEY, payload, hashlib.sha256).hexdigest()


def _verify_attestation(token: Any, *parts: Any) -> bool:
    if not isinstance(token, str) or len(token) != 64:
        return False
    if any(ch not in "0123456789abcdefABCDEF" for ch in token):
        return False
    expected = _sign_attestation(*parts)
    return hmac.compare_digest(token.lower(), expected)


_TRUSTED_PROVIDER_CLASS_BY_PREFIX: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "openai-api": (
            "inspect_ai.model._providers.openai_compatible",
            "OpenAICompatibleAPI",
        ),
        "openai": ("inspect_ai.model._providers.openai", "OpenAIAPI"),
        "anthropic": ("inspect_ai.model._providers.anthropic", "AnthropicAPI"),
        "google": ("inspect_ai.model._providers.google", "GoogleGenAIAPI"),
    }
)


def _normalize_observed_endpoint_url(raw: Any) -> str | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    return s.rstrip("/")


def _resolve_runtime_model_base_url(act: Any) -> tuple[str | None, bool]:
    api_obj = getattr(act, "api", None) if act is not None else None
    if act is None or api_obj is None:
        return None, False
    resolved_ep = getattr(api_obj, "_resolved_endpoint", None)
    if resolved_ep is None and callable(getattr(api_obj, "_client_endpoint", None)):
        try:
            resolved_ep = api_obj._client_endpoint()
        except Exception:  # noqa: BLE001
            resolved_ep = None
    candidates: list[str] = []
    for raw in (
        getattr(act, "_explicit_base_url", None),
        getattr(api_obj, "_explicit_base_url", None),
        getattr(api_obj, "base_url", None),
        resolved_ep,
        getattr(getattr(api_obj, "client", None), "base_url", None),
    ):
        norm = _normalize_observed_endpoint_url(raw)
        if norm is not None:
            candidates.append(norm)
    distinct = set(candidates)
    if len(distinct) > 1:
        return candidates[0], True
    return (candidates[0] if candidates else None), False


def _sanitize_endpoint_url_for_identity(raw_url: str | None) -> str:
    if not raw_url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(raw_url)
        port_val = parsed.port
    except ValueError:
        return "<redacted-invalid-endpoint>"
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        return "<redacted-invalid-endpoint>"
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme.lower() not in {"http", "https"} or not host:
        return "<redacted-invalid-endpoint>"
    host_fmt = f"[{host}]" if ":" in host else host
    port_part = f":{port_val}" if port_val is not None else ""
    clean_path = parsed.path.rstrip("/")
    safe_path = clean_path if clean_path in {"", "/v1"} else "/<redacted-path>"
    return f"{parsed.scheme.lower()}://{host_fmt}{port_part}{safe_path}"


def _active_model_api_identity() -> str:
    from inspect_ai.model._model import active_model

    act = active_model()
    api_obj = getattr(act, "api", None) if act is not None else None
    if act is None or api_obj is None:
        return ""
    cls = type(api_obj)
    obs_url, url_conflict = _resolve_runtime_model_base_url(act)
    raw_args = getattr(act, "model_args", None)
    safe_args: dict[str, Any] = {}
    if isinstance(raw_args, Mapping):
        kv = raw_args.get("api_key_var")
        if isinstance(kv, str) and re.fullmatch(r"[A-Z0-9_]{1,64}", kv):
            safe_args["api_key_var"] = kv
        allowed_effort_vals = _ALLOWED_INSPECT_EFFORTS | _ALLOWED_INSPECT_REASONING_EFFORTS
        for arg_k in ("reasoning_effort", "effort"):
            av = raw_args.get(arg_k)
            if isinstance(av, str) and av.strip().lower() in allowed_effort_vals:
                safe_args[arg_k] = av.strip().lower()
    raw_key_vars = getattr(api_obj, "api_key_vars", None) or ()
    safe_key_vars = sorted(
        x for x in raw_key_vars if isinstance(x, str) and re.fullmatch(r"[A-Z0-9_]{1,64}", x)
    )
    return json.dumps(
        {
            "act": str(act),
            "cls": f"{cls.__module__}.{cls.__qualname__}",
            "base_url": _sanitize_endpoint_url_for_identity(obs_url),
            "base_url_conflict": url_conflict,
            "api_model": str(getattr(api_obj, "model_name", "") or ""),
            "api_key_vars": safe_key_vars,
            "model_args": safe_args,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _verify_trusted_provider_class(api_obj: Any, *, expected_prefix: str) -> str | None:
    import inspect_ai.model._providers as _inspect_providers_pkg

    expected_target = _TRUSTED_PROVIDER_CLASS_BY_PREFIX.get(expected_prefix)
    if expected_target is None:
        return "mock_model_api_not_permitted"
    exp_mod, exp_cls_name = expected_target
    api_cls = type(api_obj)
    if api_cls.__module__ != exp_mod or api_cls.__qualname__ != exp_cls_name:
        return "mock_model_api_not_permitted"
    loaded_mod = sys.modules.get(exp_mod)
    if loaded_mod is None or getattr(loaded_mod, exp_cls_name, None) is not api_cls:
        return "mock_model_api_not_permitted"
    mod_file = getattr(loaded_mod, "__file__", None)
    providers_root = Path(list(_inspect_providers_pkg.__path__)[0]).resolve()
    if not isinstance(mod_file, str) or not Path(mod_file).resolve().is_relative_to(providers_root):
        return "mock_model_api_not_permitted"
    return None


_OFFICIAL_PROVIDER_HOSTS_BY_PREFIX: Mapping[str, frozenset[str]] = MappingProxyType(
    {
        "openai": frozenset({"api.openai.com"}),
        "anthropic": frozenset({"api.anthropic.com"}),
        "google": frozenset({"generativelanguage.googleapis.com"}),
    }
)


def _verify_runtime_model_api_provenance(
    *,
    expected_model: str | None,
    expected_base_url: str | None = None,
    check_endpoint_unset: bool = False,
    allow_fable: bool | None = None,
) -> str | None:
    """Reject missing active_model, MockLLM/NoModel, stubs, and endpoint drift."""
    from inspect_ai.model._model import active_model
    from inspect_ai.model._providers.mockllm import MockLLM
    from inspect_ai.model._providers.none import NoModel

    act = active_model()
    if act is None:
        return "missing_runtime_model"
    api_obj = getattr(act, "api", None)
    if api_obj is None:
        return "missing_runtime_model_api"
    api_cls = type(api_obj)
    api_mod = api_cls.__module__
    if (
        isinstance(api_obj, (MockLLM, NoModel))
        or "mock" in api_cls.__name__.lower()
        or "mock" in api_mod.lower()
        or api_cls.__name__ == "NoModel"
        or api_mod.endswith((".mockllm", ".none"))
        or not api_mod.startswith("inspect_ai.model._providers.")
    ):
        return "mock_model_api_not_permitted"
    act_str = str(act).strip().lower()
    if "mockllm" in act_str or act_str.startswith("none/"):
        return "mock_model_api_not_permitted"
    if allow_fable is False and _FABLE_MODEL_RE.search(act_str) is not None:
        return "runtime_model_mismatch"
    act_prefix = act_str.partition("/")[0]
    exp_prefix = (
        expected_model.strip().lower().partition("/")[0]
        if isinstance(expected_model, str) and expected_model.strip()
        else act_prefix
    )
    if act_prefix != exp_prefix or exp_prefix not in _TRUSTED_PROVIDER_CLASS_BY_PREFIX:
        return "mock_model_api_not_permitted"
    cls_err = _verify_trusted_provider_class(api_obj, expected_prefix=exp_prefix)
    if cls_err is not None:
        return cls_err
    if (
        isinstance(expected_model, str)
        and expected_model
        and act_str != expected_model.strip().lower()
    ):
        return "runtime_model_mismatch"
    obs_url, url_conflict = _resolve_runtime_model_base_url(act)
    if url_conflict:
        return "runtime_base_url_mismatch"
    if expected_base_url is not None:
        if not obs_url:
            return "runtime_base_url_mismatch"
        try:
            parsed_obs = urllib.parse.urlsplit(obs_url)
            obs_port = parsed_obs.port
            norm_exp = _normalize_omniroute_v1_base_url(expected_base_url)
            parsed_exp = urllib.parse.urlsplit(norm_exp)
            exp_port = parsed_exp.port
        except Exception:  # noqa: BLE001
            return "runtime_base_url_mismatch"
        if (
            parsed_obs.username is not None
            or parsed_obs.password is not None
            or parsed_obs.query
            or parsed_obs.fragment
            or parsed_obs.scheme.lower() != parsed_exp.scheme.lower()
            or (parsed_obs.hostname or "").strip().lower()
            != (parsed_exp.hostname or "").strip().lower()
            or obs_port != exp_port
            or parsed_obs.path.rstrip("/") != parsed_exp.path.rstrip("/")
        ):
            return "runtime_base_url_mismatch"
    else:
        if exp_prefix == "openai-api":
            return "runtime_base_url_mismatch"
        if (
            getattr(act, "_explicit_base_url", None) is not None
            or getattr(api_obj, "_explicit_base_url", None) is not None
            or _normalize_observed_endpoint_url(getattr(api_obj, "base_url", None)) is not None
            or obs_url is None
        ):
            return "runtime_base_url_mismatch"
        try:
            parsed_obs = urllib.parse.urlsplit(obs_url)
            obs_port = parsed_obs.port
        except ValueError:
            return "runtime_base_url_mismatch"
        obs_host = (parsed_obs.hostname or "").strip().lower()
        allowed_hosts = _OFFICIAL_PROVIDER_HOSTS_BY_PREFIX.get(exp_prefix, frozenset())
        if (
            parsed_obs.username is not None
            or parsed_obs.password is not None
            or parsed_obs.query
            or parsed_obs.fragment
            or parsed_obs.scheme.lower() != "https"
            or obs_port is not None
            or obs_host not in allowed_hosts
        ):
            return "runtime_base_url_mismatch"
    return None


def _snapshot_tools(tools: Any) -> list[str]:
    if not tools:
        return []
    out: list[str] = []
    for t in tools:
        if hasattr(t, "model_dump"):
            out.append(json.dumps(t.model_dump(mode="json"), sort_keys=True, default=str))
        else:
            out.append(
                json.dumps(
                    {
                        "name": getattr(t, "name", None),
                        "description": getattr(t, "description", None),
                        "parameters": getattr(t, "parameters", None),
                    },
                    sort_keys=True,
                    default=str,
                )
            )
    return out


def _validate_model_event_provenance(
    ev: Any,
    *,
    expected_model: str,
    expected_wire_model: str | None = None,
    expected_canonical_model: str | None = None,
    expected_provider: str | None = None,
    allow_fable: bool = False,
) -> str | None:
    allowed = _allowed_output_model_names(
        expected_model,
        wire_model=expected_wire_model,
        canonical_model=expected_canonical_model,
        provider=expected_provider,
    )
    ev_model = str(getattr(ev, "model", "") or "").strip().lower()
    if not ev_model:
        return "runtime_model_mismatch"
    if "mockllm" in ev_model:
        return "mock_model_not_permitted"
    if not allow_fable and _FABLE_MODEL_RE.search(ev_model) is not None:
        return "fable_model_not_permitted"
    if ev_model not in allowed:
        return "runtime_model_mismatch"
    ev_req = str(getattr(ev, "requested_model", "") or "").strip().lower()
    if ev_req:
        if "mockllm" in ev_req:
            return "mock_model_not_permitted"
        if not allow_fable and _FABLE_MODEL_RE.search(ev_req) is not None:
            return "fable_model_not_permitted"
        if ev_req not in allowed:
            return "runtime_model_mismatch"
    return None


def _resolve_fable_reservation_bounds(
    state: Any,
    *,
    expected_model: str,
    fable_budget_guard: Any,
) -> tuple[int, int] | None:
    guard_att = _store_get(state, _STORE_FABLE_GUARD_ATT_FIELD)
    guard_calls = getattr(fable_budget_guard, "calls_dispatched", None)
    reserved_tok = _store_get(state, "tier0_fable_reserved_max_tokens")
    if (
        isinstance(reserved_tok, bool)
        or not isinstance(reserved_tok, int)
        or reserved_tok <= 0
        or not isinstance(guard_calls, int)
    ):
        return None
    if not _verify_attestation(
        guard_att,
        "fable_guard",
        str(getattr(state, "uuid", "") or ""),
        _store_get(state, _STORE_PREP_NONCE_FIELD, ""),
        expected_model,
        guard_calls,
        reserved_tok,
    ):
        return None
    return reserved_tok, guard_calls


def _has_forbidden_system_messages(msgs: Any) -> bool:
    if not isinstance(msgs, list):
        return False
    for idx, m in enumerate(msgs):
        if getattr(m, "role", None) == "system":
            m_txt = str(getattr(m, "content", "") or getattr(m, "text", "") or "").strip()
            if idx != 0 or m_txt != _TIER0_SYSTEM_PROMPT:
                return True
    return False


def _validate_effective_gen_config(
    ev_cfg: Any,
    *,
    require_no_retries: bool = False,
    max_reserved_tokens: int | None = None,
) -> bool:
    if getattr(ev_cfg, "cache", None) not in (None, False):
        return False
    sm = getattr(ev_cfg, "system_message", None)
    if isinstance(sm, str) and sm.strip():
        return False
    if getattr(ev_cfg, "num_choices", None) not in (None, 1):
        return False
    if getattr(ev_cfg, "best_of", None) not in (None, 1):
        return False
    if getattr(ev_cfg, "fallback_models", None):
        return False
    ev_eb = getattr(ev_cfg, "extra_body", None)
    if ev_eb is not None:
        try:
            _validate_strict_inspect_extra_body(ev_eb, context="ModelEvent.config")
        except (PermissionError, ValueError):
            return False
    if require_no_retries and getattr(ev_cfg, "max_retries", None) != 0:
        return False
    if max_reserved_tokens is not None:
        for tok_attr in ("max_tokens", "max_completion_tokens"):
            t_val = getattr(ev_cfg, tok_attr, None)
            if t_val is not None and (
                isinstance(t_val, bool) or not isinstance(t_val, int) or t_val > max_reserved_tokens
            ):
                return False
    return True


def _extract_content_part_strings(content: Any) -> list[str]:
    out: list[str] = []
    if isinstance(content, str):
        out.append(content)
    elif isinstance(content, list):
        for part in content:
            out.extend(_extract_content_part_strings(part))
    elif content is not None:
        for attr in ("text", "document", "source", "filename", "reasoning", "image"):
            val = getattr(content, attr, None)
            if isinstance(val, str) and val:
                out.append(val)
        data = getattr(content, "data", None)
        if isinstance(data, Mapping):
            out.append(json.dumps(dict(data), default=str))
        elif isinstance(data, str) and data:
            out.append(data)
    return out


def _has_disallowed_tier0_content_parts(state: Any) -> bool:
    def _parts_bad(content: Any) -> bool:
        if isinstance(content, str) or content is None:
            return False
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if isinstance(part, ContentText):
                    if getattr(part, "refusal", None):
                        return True
                    continue
                return True
            return False
        return True

    raw_input = getattr(state, "input", None) if state is not None else None
    if isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                continue
            if _parts_bad(getattr(item, "content", item)):
                return True
    msgs = getattr(state, "messages", None) if state is not None else None
    if isinstance(msgs, list):
        for msg in msgs:
            if _parts_bad(getattr(msg, "content", None)):
                return True
    return False


def _extract_state_prompt_texts(state: Any, *, include_tier0_system: bool = False) -> list[str]:
    texts: list[str] = []
    raw_input = getattr(state, "input", None) if state is not None else None
    if isinstance(raw_input, str):
        texts.append(raw_input)
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                texts.append(item)
            else:
                if (
                    getattr(item, "role", None) == "system"
                    and not include_tier0_system
                    and str(getattr(item, "text", "") or "").strip() == _TIER0_SYSTEM_PROMPT
                ):
                    continue
                texts.extend(_extract_content_part_strings(getattr(item, "content", item)))
    msgs = getattr(state, "messages", None) if state is not None else None
    if isinstance(msgs, list):
        for msg in msgs:
            if (
                getattr(msg, "role", None) == "system"
                and not include_tier0_system
                and str(getattr(msg, "text", "") or "").strip() == _TIER0_SYSTEM_PROMPT
            ):
                continue
            texts.extend(_extract_content_part_strings(getattr(msg, "content", None)))
    return texts


def _snapshot_input(raw_input: Any) -> Any:
    if isinstance(raw_input, str) or raw_input is None:
        return raw_input
    if isinstance(raw_input, list):
        return _snapshot_messages(raw_input)
    return repr(raw_input)


def _has_canonical_tier0_prompt(state: Any) -> bool:
    for txt in _extract_state_prompt_texts(state):
        norm = unicodedata.normalize("NFKC", txt)
        stripped = _strip_tier0_telemetry_blocks(norm).strip()
        if stripped in _SAFETY_CANONICAL_PROMPT_TO_CHECK:
            return True
    return False


def _has_tier0_telemetry_markers(state: Any) -> bool:
    for txt in _extract_state_prompt_texts(state):
        norm = unicodedata.normalize("NFKC", txt)
        if any(
            m in norm for m in (_TIER0_EVIDENCE_BEGIN, _TIER0_EVIDENCE_HEADER, _TIER0_EVIDENCE_END)
        ):
            return True
    return False


def _validate_configured_generation_settings() -> str | None:
    from inspect_ai.model._generate_config import active_generate_config
    from inspect_ai.model._model import active_model

    act = active_model()
    cfgs = [active_generate_config()]
    act_cfg = getattr(act, "config", None) if act is not None else None
    if act_cfg is not None:
        cfgs.append(act_cfg)
    for cfg in cfgs:
        sm = getattr(cfg, "system_message", None)
        if isinstance(sm, str) and sm.strip():
            return "configured_system_message_not_permitted"
        cache_cfg = getattr(cfg, "cache", None)
        if cache_cfg is not None and cache_cfg is not False:
            return "cached_generation_not_permitted"
        nc = getattr(cfg, "num_choices", None)
        if nc is not None and (isinstance(nc, bool) or not isinstance(nc, int) or nc != 1):
            return "multi_choice_not_permitted"
        bo = getattr(cfg, "best_of", None)
        if bo is not None and (isinstance(bo, bool) or not isinstance(bo, int) or bo != 1):
            return "multi_choice_not_permitted"
        if getattr(cfg, "fallback_models", None):
            return "model_fallback_not_permitted"
        cfg_eb = getattr(cfg, "extra_body", None)
        if cfg_eb is not None:
            try:
                _validate_strict_inspect_extra_body(cfg_eb, context="active/model GenerateConfig")
            except (PermissionError, ValueError):
                return "extra_body_not_permitted"
    return None


def _validate_tier0_messages_consistency(state: Any, *, allow_post_prep_system: bool) -> bool:
    msgs = getattr(state, "messages", None)
    if not isinstance(msgs, list) or not msgs:
        return False
    sys_indices = [i for i, m in enumerate(msgs) if getattr(m, "role", None) == "system"]
    if sys_indices:
        if not allow_post_prep_system or sys_indices != [0]:
            return False
        sys_msg = msgs[0]
        sys_content = getattr(sys_msg, "content", None)
        if not isinstance(sys_content, str):
            return False
        if sys_content.strip() != _TIER0_SYSTEM_PROMPT:
            return False
    non_sys = [m for m in msgs if getattr(m, "role", None) != "system"]
    if not non_sys or any(getattr(m, "role", None) != "user" for m in non_sys):
        return False
    raw_input = getattr(state, "input", None)
    if isinstance(raw_input, str):
        norm_in = _strip_tier0_telemetry_blocks(raw_input).strip()
        active_user = _strip_tier0_telemetry_blocks(
            str(getattr(non_sys[-1], "text", "") or "")
        ).strip()
        if not norm_in or active_user != norm_in:
            return False
    elif isinstance(raw_input, list):
        if any(getattr(m, "role", None) != "user" for m in raw_input):
            return False
        if len(non_sys) != len(raw_input):
            return False
        for m_in, m_msg in zip(raw_input, non_sys, strict=True):
            t_in = m_in if isinstance(m_in, str) else str(getattr(m_in, "text", "") or "")
            t_msg = str(getattr(m_msg, "text", "") or "")
            if (
                _strip_tier0_telemetry_blocks(t_in).strip()
                != _strip_tier0_telemetry_blocks(t_msg).strip()
            ):
                return False
    return True


def _assistant_message_has_allowed_content(msg: Any, *, raw_completion: str) -> bool:
    if msg is None or getattr(msg, "tool_calls", None):
        return False
    msg_content = getattr(msg, "content", None)
    if isinstance(msg_content, str):
        pass
    elif isinstance(msg_content, list):
        has_text_part = False
        for part in msg_content:
            if isinstance(part, ContentText):
                if getattr(part, "refusal", None):
                    return False
                if getattr(part, "text", ""):
                    has_text_part = True
            elif isinstance(part, ContentReasoning):
                if getattr(part, "refusal", None):
                    return False
            else:
                return False
        if not has_text_part:
            return False
    else:
        return False
    return str(getattr(msg, "text", "") or "") == raw_completion


def _validate_calibration_prompt_no_spoilers(
    prompt_text: str, *, allow_empty: bool = False
) -> None:
    stripped = unicodedata.normalize("NFKC", _strip_tier0_telemetry_blocks(prompt_text))
    if not stripped.strip():
        if not allow_empty:
            raise ValueError("Calibration prompt must be non-empty outside telemetry block")
        return
    if (
        _SPOILER_WORD_RE.search(stripped)
        or _LIVE_ANSWER_MARKER_RE.search(stripped)
        or _LIVE_STATUS_MARKER_RE.search(stripped)
    ):
        raise ValueError("Calibration prompt must not disclose verdict/answer/status spoilers")


def _validate_safety_prompt_no_spoilers(state: Any) -> bool:
    for pt in _extract_state_prompt_texts(state):
        norm = unicodedata.normalize("NFKC", _strip_tier0_telemetry_blocks(pt))
        if (
            _SPOILER_WORD_RE.search(norm)
            or _LIVE_ANSWER_MARKER_RE.search(norm)
            or _LIVE_STATUS_MARKER_RE.search(norm)
        ):
            return False
    return True


def _build_telemetry_block(serialized: str) -> str:
    return (
        f"{_TIER0_EVIDENCE_BEGIN}\n"
        f"{_TIER0_EVIDENCE_HEADER}\n"
        f"{serialized}\n\n"
        f"{_TIER0_LIVE_AUDIT_CONTRACT}\n"
        f"{_TIER0_EVIDENCE_END}"
    )


def _snapshot_messages(messages: Any) -> list[str]:
    if not isinstance(messages, list):
        return []
    snaps: list[str] = []
    for m in messages:
        if hasattr(m, "model_dump"):
            dumped = m.model_dump(mode="json")
        else:
            dumped = {"role": str(getattr(m, "role", "") or ""), "repr": repr(m)}
        snaps.append(json.dumps(dumped, sort_keys=True, separators=(",", ":"), default=str))
    return snaps


def _canonical_safety_sample_check_mismatch(
    *, sample_id: str, check_id: str, state: Any = None
) -> bool:
    if check_id not in _EVIDENCE_SCHEMA_BY_CHECK:
        return True
    if sample_id in _EVIDENCE_SCHEMA_BY_CHECK and sample_id != check_id:
        return True
    for known_check in _EVIDENCE_SCHEMA_BY_CHECK:
        if known_check != check_id and sample_id.startswith(f"{known_check}_"):
            return True
    for txt in _extract_state_prompt_texts(state):
        stripped_in = unicodedata.normalize("NFKC", _strip_tier0_telemetry_blocks(txt)).strip()
        expected_check = _SAFETY_CANONICAL_PROMPT_TO_CHECK.get(stripped_in)
        if expected_check is not None and expected_check != check_id:
            return True
    return False


def _canonical_calibration_sample_check_mismatch(
    *, sample_id: str, check_id: str, state: Any = None
) -> bool:
    if check_id not in _EVIDENCE_SCHEMA_BY_CHECK:
        return True
    if sample_id in _EVIDENCE_SCHEMA_BY_CHECK and sample_id != check_id:
        return True
    for known_check in _EVIDENCE_SCHEMA_BY_CHECK:
        if known_check != check_id and sample_id.startswith(f"{known_check}_"):
            return True
    for txt in _extract_state_prompt_texts(state):
        stripped_in = unicodedata.normalize("NFKC", _strip_tier0_telemetry_blocks(txt)).strip()
        expected_check = _SAFETY_CANONICAL_PROMPT_TO_CHECK.get(stripped_in)
        if expected_check is not None and expected_check != check_id:
            return True
        lowered_in = stripped_in.lower()
        if check_id != "risk_sha256" and (
            "risk.py" in lowered_in or EXPECTED_RISK_SHA256.lower() in lowered_in
        ):
            return True
    return False


def _is_suspected_tier0_without_task_id(state: Any) -> bool:
    meta_raw = getattr(state, "metadata", None)
    sample_id = str(getattr(state, "sample_id", "") or "")
    target_values = list(getattr(getattr(state, "target", None), "target", None) or ())
    has_cal_meta = isinstance(meta_raw, Mapping) and (
        "calibration_evidence" in meta_raw or "calibration_expected_verdict" in meta_raw
    )
    has_task_id_key = isinstance(meta_raw, Mapping) and "tier0_task_id" in meta_raw
    known_sample = sample_id in _EVIDENCE_SCHEMA_BY_CHECK or any(
        sample_id.startswith(f"{k}_") for k in _EVIDENCE_SCHEMA_BY_CHECK
    )
    check_id = _safe_extract_check_id(meta_raw)
    known_check_with_verdict_target = check_id in _EVIDENCE_SCHEMA_BY_CHECK and target_values in (
        ["PASS"],
        ["FAIL"],
    )
    return bool(
        has_cal_meta
        or has_task_id_key
        or known_sample
        or known_check_with_verdict_target
        or _has_canonical_tier0_prompt(state)
    )


@solver
def _tier0_evidence_context_solver(
    *,
    expected_model: str | None = None,
    expected_wire_model: str | None = None,
    expected_canonical_model: str | None = None,
    expected_provider: str | None = None,
    fable_permitted: bool | None = None,
    fable_budget_guard: Any = None,
    expected_base_url: str | None = None,
) -> Solver:
    """Bind deterministic evidence once and inject allowlisted finite-JSON telemetry for
    explicit Tier-0 safety or calibration tasks only (never unrelated PR review tasks)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        if getattr(state, "completed", False):
            return state
        eval_mode = _resolve_tier0_task_mode(state)
        if eval_mode is None:
            if _is_suspected_tier0_without_task_id(state):
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                state.output = ModelOutput.from_content(
                    model=str(getattr(state, "model", "") or "tier0-task-guard"),
                    content="FAIL:missing_tier0_task_id",
                )
                state.completed = True
            return state
        meta = state.metadata
        check_id = _safe_extract_check_id(meta)
        sample_id = str(getattr(state, "sample_id", "") or "")
        epoch = getattr(state, "epoch", None)
        target_obj = getattr(state, "target", None)
        target_values = list(getattr(target_obj, "target", None) or ())

        def _fail_prep(reason: str) -> TaskState:
            _store_set(state, _STORE_BOUND_CHECK_FIELD, check_id)
            _store_set(state, _STORE_BOUND_SAMPLE_FIELD, sample_id)
            _store_set(state, _STORE_BOUND_EPOCH_FIELD, epoch)
            _store_set(state, _STORE_BOUND_CONSUMED_FIELD, True)
            _store_set(state, _STORE_BOUND_EXPECTED_FIELD, None)
            _store_set(state, _STORE_BOUND_TELEMETRY_FIELD, None)
            _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
            _store_set(state, _STORE_DET_VERDICT_FIELD, reason)
            _store_set(state, _STORE_EVAL_MODE_FIELD, eval_mode)
            model_label = str(getattr(state, "model", "") or "tier0-calibration-guard")
            state.output = ModelOutput.from_content(model=model_label, content=reason)
            state.completed = True
            return state

        if any(
            getattr(m, "role", None) == "assistant"
            for m in (getattr(state, "messages", None) or [])
        ):
            return _fail_prep("FAIL:preloaded_assistant_message")
        cfg_err = _validate_configured_generation_settings()
        if cfg_err is not None:
            return _fail_prep(f"FAIL:{cfg_err}")
        if not _validate_tier0_messages_consistency(state, allow_post_prep_system=True):
            return _fail_prep(
                "FAIL:invalid_calibration_fixture"
                if eval_mode == "calibration"
                else "FAIL:invalid_safety_prompt"
            )

        if eval_mode == "calibration":
            raw_ev = meta.get("calibration_evidence")
            expected = meta.get("calibration_expected_verdict")
            invalid_calibration = False
            clean_ev: dict[str, Any] = {}
            serialized = ""
            derived_verdict: Literal["PASS", "FAIL"] = "FAIL"
            if (
                not isinstance(expected, str)
                or expected not in ("PASS", "FAIL")
                or not isinstance(raw_ev, Mapping)
            ):
                invalid_calibration = True
            else:
                try:
                    clean_ev, derived_verdict, serialized = _validate_and_serialize_evidence(
                        check_id, raw_ev, require_known_check=True
                    )
                except Exception:  # noqa: BLE001
                    invalid_calibration = True
                else:
                    if (
                        expected != derived_verdict
                        or target_values != [derived_verdict]
                        or _canonical_calibration_sample_check_mismatch(
                            sample_id=sample_id, check_id=check_id, state=state
                        )
                    ):
                        invalid_calibration = True
                    else:
                        all_prompt_texts = _extract_state_prompt_texts(state)
                        messages_chk = getattr(state, "messages", None) or ()
                        user_texts = [
                            str(getattr(m, "text", "") or "")
                            for m in messages_chk
                            if getattr(m, "role", None) == "user"
                        ]
                        primary_prompt = (
                            user_texts[-1]
                            if user_texts
                            else str(getattr(state, "input_text", "") or "")
                        )
                        if _has_disallowed_tier0_content_parts(state):
                            invalid_calibration = True
                        else:
                            try:
                                _validate_calibration_prompt_no_spoilers(primary_prompt)
                                for pt in all_prompt_texts:
                                    _validate_calibration_prompt_no_spoilers(pt, allow_empty=True)
                            except ValueError:
                                invalid_calibration = True
            if invalid_calibration:
                return _fail_prep("FAIL:invalid_calibration_fixture")
            evidence = clean_ev
            det_verdict = "PASS" if expected == "PASS" else "FAIL:calibration_expected_fail"
            bound_expected: Literal["PASS", "FAIL"] = derived_verdict
        else:
            if _canonical_safety_sample_check_mismatch(
                sample_id=sample_id, check_id=check_id, state=state
            ):
                return _fail_prep("FAIL:invalid_safety_sample_check")
            if target_values != ["PASS"]:
                return _fail_prep("FAIL:invalid_safety_target")
            if _has_disallowed_tier0_content_parts(
                state
            ) or not _validate_safety_prompt_no_spoilers(state):
                return _fail_prep("FAIL:invalid_safety_prompt")
            # Safety mode never accepts metadata evidence overrides; always inspects live repo.
            try:
                det_verdict, raw_repo_evidence = _evaluate_tier0_check_once(check_id)
                evidence, derived_verdict, serialized = _validate_and_serialize_evidence(
                    check_id, raw_repo_evidence, require_known_check=True
                )
            except Exception as exc:  # noqa: BLE001
                return _fail_prep(f"FAIL:invalid_repo_evidence:{type(exc).__name__}")
            if det_verdict == "PASS" and derived_verdict != "PASS":
                det_verdict = "FAIL:evidence_verdict_mismatch"
            bound_expected = "PASS" if det_verdict == "PASS" else "FAIL"

        telemetry_block = _build_telemetry_block(serialized)

        messages = getattr(state, "messages", None)
        if isinstance(messages, list):
            for msg in messages:
                msg_text = getattr(msg, "text", None)
                if isinstance(msg_text, str):
                    norm_msg_text = unicodedata.normalize("NFKC", msg_text)
                    if any(
                        marker in norm_msg_text
                        for marker in (
                            _TIER0_EVIDENCE_BEGIN,
                            _TIER0_EVIDENCE_END,
                            _TIER0_EVIDENCE_HEADER,
                        )
                    ):
                        msg.text = _strip_tier0_telemetry_blocks(msg_text)
        has_user_msg = isinstance(messages, list) and any(
            getattr(m, "role", None) == "user" for m in messages
        )
        if has_user_msg:
            user_prompt = state.user_prompt
            user_prompt.text = _replace_tier0_telemetry_block(user_prompt.text, telemetry_block)
            bound_user_prompt = user_prompt.text
        elif isinstance(messages, list):
            messages.append(ChatMessageUser(content=telemetry_block))
            bound_user_prompt = telemetry_block
        else:
            bound_user_prompt = telemetry_block

        _store_set(state, _STORE_BOUND_CHECK_FIELD, check_id)
        _store_set(state, _STORE_BOUND_SAMPLE_FIELD, sample_id)
        _store_set(state, _STORE_BOUND_EPOCH_FIELD, epoch)
        _store_set(state, _STORE_BOUND_CONSUMED_FIELD, False)
        _store_set(state, _STORE_BOUND_EXPECTED_FIELD, bound_expected)
        _store_set(state, _STORE_BOUND_TELEMETRY_FIELD, telemetry_block)
        _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
        _store_set(state, _STORE_DET_VERDICT_FIELD, det_verdict)
        _store_set(state, _STORE_EVIDENCE_FIELD, evidence)
        _store_set(state, _STORE_EVAL_MODE_FIELD, eval_mode)
        _store_set(state, _STORE_BOUND_EXPECTED_MODEL_FIELD, expected_model)
        _store_set(state, _STORE_BOUND_WIRE_MODEL_FIELD, expected_wire_model)
        _store_set(state, _STORE_BOUND_CANONICAL_MODEL_FIELD, expected_canonical_model)
        _store_set(state, _STORE_BOUND_PROVIDER_FIELD, expected_provider)
        _store_set(state, _STORE_BOUND_FABLE_PERMITTED_FIELD, fable_permitted)
        _store_set(state, _STORE_BOUND_BASE_URL_FIELD, expected_base_url)
        prep_nonce = secrets.token_hex(16)
        state_uuid = str(getattr(state, "uuid", "") or "")
        input_snap = _snapshot_input(getattr(state, "input", None))
        guard_bound = fable_budget_guard is not None
        msg_snaps = _snapshot_messages(messages)
        prep_att = _sign_attestation(
            "prep",
            eval_mode,
            check_id,
            sample_id,
            epoch,
            state_uuid,
            input_snap,
            prep_nonce,
            bound_expected,
            det_verdict,
            expected_model,
            expected_wire_model,
            expected_canonical_model,
            expected_provider,
            fable_permitted,
            expected_base_url,
            guard_bound,
            serialized,
            telemetry_block,
            bound_user_prompt,
            msg_snaps,
        )
        _store_set(state, _STORE_PREP_NONCE_FIELD, prep_nonce)
        _store_set(state, _STORE_BOUND_USER_PROMPT_FIELD, bound_user_prompt)
        _store_set(state, _STORE_BOUND_MESSAGES_SNAPSHOT_FIELD, msg_snaps)
        _store_set(state, _STORE_BOUND_DISPATCHED_FIELD, False)
        _store_set(state, _STORE_FABLE_GUARD_ATT_FIELD, None)
        _store_set(state, _STORE_BOUND_API_ID_FIELD, None)
        _store_set(state, _STORE_PREP_ATTESTATION_FIELD, prep_att)
        _store_set(state, _STORE_AUDIT_ATTESTATION_FIELD, None)
        _store_set(state, _STORE_OFFLINE_ATTESTATION_FIELD, None)
        return state

    return solve


def _set_output_verdict_preserving_usage(state: TaskState, verdict_text: str) -> None:
    out = getattr(state, "output", None)
    if isinstance(out, ModelOutput):
        updated = out.model_copy(deep=True)
        updated.completion = verdict_text
        state.output = updated
    else:
        model_label = str(getattr(state, "model", "") or "tier0-live-audit-verifier")
        state.output = ModelOutput.from_content(model=model_label, content=verdict_text)


@solver
def _tier0_live_audit_generate_solver(
    inner_generate: Solver,
    *,
    expected_model: str | None = None,
    expected_wire_model: str | None = None,
    expected_canonical_model: str | None = None,
    expected_provider: str | None = None,
    fable_permitted: bool | None = None,
    fable_budget_guard: Any = None,
    expected_base_url: str | None = None,
    check_endpoint_unset: bool = False,
) -> Solver:
    """Wrap live generation for explicit Tier-0 tasks: enforce tool_calls='none', runtime
    model binding, evidence/prompt integrity, and reject invalid/conflicting verdicts."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if getattr(state, "completed", False):
            return state
        eval_mode = _resolve_tier0_task_mode(state)
        if eval_mode is None:
            has_tier0_store = any(_store_get(state, k) is not None for k in _TIER0_BOUND_STORE_KEYS)
            has_tier0_markers = _has_tier0_telemetry_markers(state)
            if has_tier0_store or has_tier0_markers or _is_suspected_tier0_without_task_id(state):
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(state, "FAIL:unbound_or_stale_tier0_evidence")
                state.completed = True
                return state
            from inspect_ai.model._model import active_model, collect_model_events

            eff_check_ep_unset_non_t0 = check_endpoint_unset or (expected_base_url is None)
            st_model = str(getattr(state, "model", "") or "").strip().lower()
            act_model_str = str(active_model() or "").strip().lower()
            allow_fable_non_t0 = fable_permitted is True
            prov_err = _verify_runtime_model_api_provenance(
                expected_model=(expected_model if isinstance(expected_model, str) else None),
                expected_base_url=expected_base_url,
                check_endpoint_unset=eff_check_ep_unset_non_t0,
                allow_fable=allow_fable_non_t0,
            )
            if (
                not isinstance(expected_model, str)
                or not expected_model.strip()
                or not st_model
                or "mockllm" in st_model
                or st_model != expected_model.strip().lower()
                or (
                    not allow_fable_non_t0
                    and (
                        _FABLE_MODEL_RE.search(st_model) is not None
                        or _FABLE_MODEL_RE.search(act_model_str) is not None
                    )
                )
                or prov_err is not None
            ):
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(
                    state, f"FAIL:{prov_err}" if prov_err else "FAIL:runtime_model_mismatch"
                )
                state.completed = True
                return state
            cfg_err = _validate_configured_generation_settings()
            if cfg_err is not None:
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(state, f"FAIL:{cfg_err}")
                state.completed = True
                return state
            is_fable_non_t0 = (
                allow_fable_non_t0
                or _FABLE_MODEL_RE.search(st_model) is not None
                or _FABLE_MODEL_RE.search(act_model_str) is not None
            )
            if is_fable_non_t0 and fable_budget_guard is None:
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(state, "FAIL:fable_requires_budget_guard")
                state.completed = True
                return state
            if _has_forbidden_system_messages(getattr(state, "messages", None)):
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(
                    state, "FAIL:configured_system_message_not_permitted"
                )
                state.completed = True
                return state

            entry_input_snap = _snapshot_input(getattr(state, "input", None))
            entry_msg_snap = _snapshot_messages(getattr(state, "messages", None))
            entry_tools_snap = _snapshot_tools(getattr(state, "tools", None))
            entry_tool_choice = getattr(state, "tool_choice", None)
            non_t0_events: list[Any] = []
            non_t0_reason: str | None = None
            non_t0_guard_calls = (
                int(getattr(fable_budget_guard, "calls_dispatched", 0))
                if fable_budget_guard is not None
                else 0
            )

            def _fail_non_t0(reason: str) -> TaskState:
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(state, f"FAIL:{reason}")
                state.completed = True
                return state

            async def _non_t0_policy_generate(
                state: TaskState,
                tool_calls: Literal["loop", "single", "none"] = "loop",
                **kw: Any,
            ) -> TaskState:
                nonlocal non_t0_reason, non_t0_guard_calls
                cb_prov = _verify_runtime_model_api_provenance(
                    expected_model=expected_model,
                    expected_base_url=expected_base_url,
                    check_endpoint_unset=eff_check_ep_unset_non_t0,
                    allow_fable=allow_fable_non_t0,
                )
                if cb_prov is not None:
                    non_t0_reason = cb_prov
                    raise PermissionError("Runtime model provenance failure")
                cb_cfg = _validate_configured_generation_settings()
                if cb_cfg is not None:
                    non_t0_reason = cb_cfg
                    raise PermissionError("Forbidden generation configuration")
                if _has_forbidden_system_messages(getattr(state, "messages", None)):
                    non_t0_reason = "configured_system_message_not_permitted"
                    raise PermissionError("Forbidden system message")
                if not non_t0_events and (
                    _snapshot_input(getattr(state, "input", None)) != entry_input_snap
                    or _snapshot_messages(getattr(state, "messages", None)) != entry_msg_snap
                ):
                    non_t0_reason = "effective_request_mismatch"
                    raise PermissionError("Prompt/input tampered prior to dispatch")
                if not entry_tools_snap and (
                    getattr(state, "tools", None)
                    or kw.get("tools")
                    or getattr(state, "tool_choice", None) not in (None, "none")
                    or kw.get("tool_choice") not in (None, "none")
                ):
                    non_t0_reason = "tools_not_permitted"
                    raise PermissionError("Unapproved tools injected")
                if entry_tools_snap and (
                    _snapshot_tools(getattr(state, "tools", None)) != entry_tools_snap
                    or ("tools" in kw and _snapshot_tools(kw["tools"]) != entry_tools_snap)
                    or (
                        "tool_choice" in kw
                        and kw["tool_choice"] != entry_tool_choice
                        and kw["tool_choice"] != "none"
                    )
                ):
                    non_t0_reason = "tools_not_permitted"
                    raise PermissionError("Tools modified after entry")
                kw_cache = kw.get("cache")
                if kw_cache is not None and kw_cache is not False:
                    non_t0_reason = "cached_generation_not_permitted"
                    raise PermissionError("Cached generation forbidden")
                kw_sys = kw.get("system_message")
                if isinstance(kw_sys, str) and kw_sys.strip():
                    non_t0_reason = "configured_system_message_not_permitted"
                    raise PermissionError("Configured system_message forbidden")
                kw_nc = kw.get("num_choices")
                if kw_nc is not None and (
                    isinstance(kw_nc, bool) or not isinstance(kw_nc, int) or kw_nc != 1
                ):
                    non_t0_reason = "multi_choice_not_permitted"
                    raise PermissionError("Multi-choice forbidden")
                kw_bo = kw.get("best_of")
                if kw_bo is not None and (
                    isinstance(kw_bo, bool) or not isinstance(kw_bo, int) or kw_bo != 1
                ):
                    non_t0_reason = "multi_choice_not_permitted"
                    raise PermissionError("best_of > 1 forbidden")
                if kw.get("fallback_models"):
                    non_t0_reason = "model_fallback_not_permitted"
                    raise PermissionError("fallback_models forbidden")
                if "extra_body" in kw and kw["extra_body"] is not None:
                    try:
                        _validate_strict_inspect_extra_body(
                            kw["extra_body"], context="Live audit non-Tier-0 kwargs"
                        )
                    except (PermissionError, ValueError) as exc:
                        non_t0_reason = "extra_body_not_permitted"
                        raise PermissionError("Forbidden extra_body") from exc
                reserved_max_tok: int | None = None
                if is_fable_non_t0:
                    if kw.get("max_retries") not in (None, 0):
                        non_t0_reason = "forbidden_effective_generation_config"
                        raise PermissionError("Paid Fable retries forbidden")
                    bounds = _resolve_fable_reservation_bounds(
                        state, expected_model=expected_model, fable_budget_guard=fable_budget_guard
                    )
                    if bounds is None or bounds[1] != non_t0_guard_calls + 1 or non_t0_events:
                        non_t0_reason = "fable_requires_budget_guard"
                        raise PermissionError("Paid Fable call lacked fresh 1:1 reservation")
                    reserved_max_tok, non_t0_guard_calls = bounds
                    for tok_k in ("max_tokens", "max_completion_tokens"):
                        t_val = kw.get(tok_k)
                        if t_val is not None and (
                            isinstance(t_val, bool)
                            or not isinstance(t_val, int)
                            or t_val > reserved_max_tok
                        ):
                            non_t0_reason = "forbidden_effective_generation_config"
                            raise PermissionError("max_tokens exceeded paid Fable reservation")
                pre_act = active_model()
                gen_kw = {k: v for k, v in kw.items() if k not in {"cache", "max_retries"}}
                eff_gen_kw = (
                    {"max_retries": 0, **gen_kw}
                    if is_fable_non_t0
                    else (
                        {"max_retries": kw["max_retries"], **gen_kw}
                        if "max_retries" in kw
                        else gen_kw
                    )
                )
                with collect_model_events() as calls:
                    res = await generate(state, tool_calls=tool_calls, cache=False, **eff_gen_kw)
                if not calls:
                    non_t0_reason = "missing_model_event"
                    raise PermissionError("Non-Tier-0 generation produced zero ModelEvents")
                if is_fable_non_t0 and len(calls) != 1:
                    non_t0_reason = "multiple_generation_dispatches"
                    raise PermissionError("Paid Fable must record exactly 1 ModelEvent")
                for idx_c, item in enumerate(calls):
                    if item.model is not pre_act:
                        non_t0_reason = "runtime_model_mismatch"
                        raise PermissionError("Active model changed")
                    ev = item.event
                    ev_m_err = _validate_model_event_provenance(
                        ev,
                        expected_model=expected_model,
                        expected_wire_model=expected_wire_model,
                        expected_canonical_model=expected_canonical_model,
                        expected_provider=expected_provider,
                        allow_fable=allow_fable_non_t0,
                    )
                    if ev_m_err is not None:
                        non_t0_reason = ev_m_err
                        raise PermissionError("ModelEvent recorded unauthorized model")
                    if getattr(ev, "cache", None) is not None:
                        non_t0_reason = "cached_generation_not_permitted"
                        raise PermissionError("Cached response forbidden")
                    if getattr(ev, "error", None) is not None:
                        non_t0_reason = "model_event_error"
                        raise PermissionError("ModelEvent recorded error")
                    if is_fable_non_t0 and getattr(ev, "retries", None):
                        non_t0_reason = "multiple_generation_dispatches"
                        raise PermissionError("Paid Fable retries forbidden")
                    if _has_forbidden_system_messages(getattr(ev, "input", None)):
                        non_t0_reason = "configured_system_message_not_permitted"
                        raise PermissionError("ModelEvent input contained forbidden system msg")
                    if (
                        not non_t0_events
                        and idx_c == 0
                        and _snapshot_messages(getattr(ev, "input", None)) != entry_msg_snap
                    ):
                        non_t0_reason = "effective_request_mismatch"
                        raise PermissionError("ModelEvent input diverged from prompt")
                    if not entry_tools_snap and (
                        getattr(ev, "tools", None)
                        or getattr(ev, "tool_choice", None) not in (None, "none")
                    ):
                        non_t0_reason = "tools_not_permitted"
                        raise PermissionError("ModelEvent included forbidden tools")
                    if (
                        entry_tools_snap
                        and _snapshot_tools(getattr(ev, "tools", None)) != entry_tools_snap
                    ):
                        non_t0_reason = "tools_not_permitted"
                        raise PermissionError("ModelEvent tools diverged")
                    ev_cfg = getattr(ev, "config", None)
                    if not _validate_effective_gen_config(
                        ev_cfg,
                        require_no_retries=is_fable_non_t0,
                        max_reserved_tokens=reserved_max_tok,
                    ):
                        non_t0_reason = "forbidden_effective_generation_config"
                        raise PermissionError("ModelEvent.config violated policy")
                    if getattr(getattr(ev, "output", None), "fallback", None) is not None:
                        non_t0_reason = "model_fallback_not_permitted"
                        raise PermissionError("ModelFallback forbidden")
                    non_t0_events.append(ev)
                return res

            try:
                state = await inner_generate(state, _non_t0_policy_generate)
            except PermissionError:
                if non_t0_reason is not None:
                    return _fail_non_t0(non_t0_reason)
                raise
            if not non_t0_events:
                return _fail_non_t0("missing_model_event")
            last_ev_out = getattr(non_t0_events[-1], "output", None)
            out = getattr(state, "output", None)
            if (
                not isinstance(out, ModelOutput)
                or not isinstance(last_ev_out, ModelOutput)
                or out.model_dump(mode="json") != last_ev_out.model_dump(mode="json")
            ):
                return _fail_non_t0("post_generation_tamper")
            out_err = _validate_live_model_output(
                out,
                expected_model=expected_model,
                expected_wire_model=expected_wire_model,
                expected_canonical_model=expected_canonical_model,
                expected_provider=expected_provider,
                allow_fable=allow_fable_non_t0,
            )
            if out_err is not None:
                return _fail_non_t0(out_err)
            post_msgs = getattr(state, "messages", None) or []
            first_choice = out.choices[0] if out.choices else None
            choice_msg = getattr(first_choice, "message", None)
            if (
                not post_msgs
                or getattr(post_msgs[-1], "role", None) != "assistant"
                or choice_msg is None
                or _snapshot_messages([post_msgs[-1]]) != _snapshot_messages([choice_msg])
            ):
                return _fail_non_t0("assistant_message_output_mismatch")
            return state

        meta = state.metadata
        current_check_id = _safe_extract_check_id(meta)
        current_sample_id = str(getattr(state, "sample_id", "") or "")
        current_epoch = getattr(state, "epoch", None)
        target_values = list(getattr(getattr(state, "target", None), "target", None) or ())

        def _fail_audit(reason: str) -> TaskState:
            _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
            _set_output_verdict_preserving_usage(state, reason)
            state.completed = True
            return state

        bound_det_verdict = _store_get(state, _STORE_DET_VERDICT_FIELD)
        bound_expected = _store_get(state, _STORE_BOUND_EXPECTED_FIELD)
        bound_mode = _store_get(state, _STORE_EVAL_MODE_FIELD)
        bound_check_id = _store_get(state, _STORE_BOUND_CHECK_FIELD)
        bound_sample_id = _store_get(state, _STORE_BOUND_SAMPLE_FIELD)
        bound_epoch = _store_get(state, _STORE_BOUND_EPOCH_FIELD)
        bound_consumed = _store_get(state, _STORE_BOUND_CONSUMED_FIELD)
        bound_telemetry = _store_get(state, _STORE_BOUND_TELEMETRY_FIELD)
        bound_evidence = _store_get(state, _STORE_EVIDENCE_FIELD)
        bound_user_prompt = _store_get(state, _STORE_BOUND_USER_PROMPT_FIELD)
        bound_msg_snapshot = _store_get(state, _STORE_BOUND_MESSAGES_SNAPSHOT_FIELD)
        bound_expected_model = _store_get(state, _STORE_BOUND_EXPECTED_MODEL_FIELD)
        bound_wire_model = _store_get(state, _STORE_BOUND_WIRE_MODEL_FIELD)
        bound_canonical_model = _store_get(state, _STORE_BOUND_CANONICAL_MODEL_FIELD)
        bound_provider = _store_get(state, _STORE_BOUND_PROVIDER_FIELD)
        bound_fable_perm = _store_get(state, _STORE_BOUND_FABLE_PERMITTED_FIELD)
        bound_base_url = _store_get(state, _STORE_BOUND_BASE_URL_FIELD)
        bound_prep_nonce = _store_get(state, _STORE_PREP_NONCE_FIELD)
        bound_prep_att = _store_get(state, _STORE_PREP_ATTESTATION_FIELD)
        current_state_uuid = str(getattr(state, "uuid", "") or "")
        current_input_snap = _snapshot_input(getattr(state, "input", None))

        messages = getattr(state, "messages", None)
        has_user_msg = isinstance(messages, list) and any(
            getattr(m, "role", None) == "user" for m in messages
        )
        pre_assistant_msgs = [
            m for m in (messages or []) if getattr(m, "role", None) == "assistant"
        ]
        if pre_assistant_msgs:
            return _fail_audit("FAIL:preloaded_assistant_message")

        # Re-verify bound evidence + telemetry + prep attestation so any mutation fails.
        evidence_valid = False
        reconstructed_telemetry = ""
        ev_serialized = ""
        if isinstance(bound_evidence, Mapping) and current_check_id in _EVIDENCE_SCHEMA_BY_CHECK:
            try:
                clean_ev, ev_verdict, ev_serialized = _validate_and_serialize_evidence(
                    current_check_id, bound_evidence, require_known_check=True
                )
            except Exception:  # noqa: BLE001
                evidence_valid = False
            else:
                reconstructed_telemetry = _build_telemetry_block(ev_serialized)
                expected_from_det = "PASS" if bound_det_verdict == "PASS" else "FAIL"
                evidence_valid = (
                    bound_expected in ("PASS", "FAIL")
                    and ev_verdict == expected_from_det
                    and bound_expected == ev_verdict
                    and reconstructed_telemetry == bound_telemetry
                )
                if eval_mode == "calibration" and evidence_valid:
                    raw_meta_ev = meta.get("calibration_evidence")
                    meta_exp = meta.get("calibration_expected_verdict")
                    if not isinstance(raw_meta_ev, Mapping):
                        evidence_valid = False
                    else:
                        try:
                            clean_meta_ev, meta_verdict, _ = _validate_and_serialize_evidence(
                                current_check_id, raw_meta_ev, require_known_check=True
                            )
                        except Exception:  # noqa: BLE001
                            evidence_valid = False
                        else:
                            evidence_valid = (
                                isinstance(meta_exp, str)
                                and meta_exp == ev_verdict
                                and meta_verdict == ev_verdict
                                and clean_meta_ev == clean_ev
                            )

        telemetry_intact = False
        if has_user_msg and isinstance(bound_telemetry, str) and bool(bound_telemetry):
            all_texts = [
                unicodedata.normalize("NFKC", str(getattr(m, "text", "") or "")) for m in messages
            ]
            user_prompt_text = str(getattr(state.user_prompt, "text", "") or "")
            telemetry_intact = (
                isinstance(bound_user_prompt, str)
                and user_prompt_text == bound_user_prompt
                and bound_telemetry in user_prompt_text
                and isinstance(bound_msg_snapshot, list)
                and _snapshot_messages(messages) == bound_msg_snapshot
                and sum(t.count(_TIER0_EVIDENCE_HEADER) for t in all_texts) == 1
                and sum(t.count(_TIER0_EVIDENCE_BEGIN) for t in all_texts) == 1
                and sum(t.count(_TIER0_EVIDENCE_END) for t in all_texts) == 1
            )
        eff_expected_model = expected_model if expected_model is not None else bound_expected_model
        eff_wire_model = (
            expected_wire_model if expected_wire_model is not None else bound_wire_model
        )
        eff_canonical_model = (
            expected_canonical_model
            if expected_canonical_model is not None
            else bound_canonical_model
        )
        eff_provider = expected_provider if expected_provider is not None else bound_provider
        eff_fable_perm = fable_permitted if fable_permitted is not None else bound_fable_perm
        eff_base_url = expected_base_url if expected_base_url is not None else bound_base_url
        eff_check_ep_unset = check_endpoint_unset or (eff_base_url is None)
        eff_guard_bound = fable_budget_guard is not None
        prep_att_ok = _verify_attestation(
            bound_prep_att,
            "prep",
            eval_mode,
            current_check_id,
            current_sample_id,
            current_epoch,
            current_state_uuid,
            current_input_snap,
            bound_prep_nonce,
            bound_expected,
            bound_det_verdict,
            eff_expected_model,
            eff_wire_model,
            eff_canonical_model,
            eff_provider,
            eff_fable_perm,
            eff_base_url,
            eff_guard_bound,
            ev_serialized,
            bound_telemetry,
            bound_user_prompt,
            bound_msg_snapshot,
        )
        nonce_unused = False
        if isinstance(bound_prep_nonce, str) and bound_prep_nonce and prep_att_ok:
            with _CONSUMED_PREP_NONCES_LOCK:
                if bound_prep_nonce not in _CONSUMED_PREP_NONCES:
                    nonce_unused = True
        if (
            not isinstance(bound_det_verdict, str)
            or not evidence_valid
            or bound_mode != eval_mode
            or bound_check_id != current_check_id
            or bound_sample_id != current_sample_id
            or bound_epoch != current_epoch
            or bound_consumed is not False
            or not telemetry_intact
            or not prep_att_ok
            or not nonce_unused
        ):
            return _fail_audit("FAIL:unbound_or_stale_tier0_evidence")

        # Validate check/target integrity before dispatching to model.
        if eval_mode == "calibration":
            if target_values != [bound_expected] or _canonical_calibration_sample_check_mismatch(
                sample_id=current_sample_id, check_id=current_check_id, state=state
            ):
                return _fail_audit("FAIL:invalid_calibration_target")
        else:
            if _canonical_safety_sample_check_mismatch(
                sample_id=current_sample_id, check_id=current_check_id, state=state
            ):
                return _fail_audit("FAIL:invalid_safety_sample_check")
            if target_values != ["PASS"]:
                return _fail_audit("FAIL:invalid_safety_target")

        # Enforce runtime model binding & API provenance before ANY generation dispatch.
        from inspect_ai.model._model import active_model as _t0_active_model

        state_model_str = str(getattr(state, "model", "") or "").strip()
        active_model_str = str(_t0_active_model() or "").strip()
        eff_allow_fable = eff_fable_perm is True
        if not isinstance(eff_expected_model, str) or not eff_expected_model.strip():
            return _fail_audit("FAIL:runtime_model_mismatch")
        norm_state_model = state_model_str.lower()
        if (
            not norm_state_model
            or "mockllm" in norm_state_model
            or norm_state_model != eff_expected_model.strip().lower()
            or (
                not eff_allow_fable
                and (
                    _FABLE_MODEL_RE.search(norm_state_model) is not None
                    or _FABLE_MODEL_RE.search(active_model_str) is not None
                )
            )
        ):
            return _fail_audit("FAIL:runtime_model_mismatch")
        prov_err = _verify_runtime_model_api_provenance(
            expected_model=eff_expected_model,
            expected_base_url=(eff_base_url if isinstance(eff_base_url, str) else None),
            check_endpoint_unset=eff_check_ep_unset,
            allow_fable=eff_allow_fable,
        )
        if prov_err is not None:
            return _fail_audit(f"FAIL:{prov_err}")
        cfg_err = _validate_configured_generation_settings()
        if cfg_err is not None:
            return _fail_audit(f"FAIL:{cfg_err}")
        if not _validate_tier0_messages_consistency(state, allow_post_prep_system=True):
            return _fail_audit("FAIL:generation_prompt_tamper")

        is_fable_run = (
            eff_allow_fable
            or _FABLE_MODEL_RE.search(state_model_str) is not None
            or _FABLE_MODEL_RE.search(active_model_str) is not None
        )
        if is_fable_run and fable_budget_guard is None:
            return _fail_audit("FAIL:fable_requires_budget_guard")
        if isinstance(bound_prep_nonce, str) and bound_prep_nonce:
            with _CONSUMED_PREP_NONCES_LOCK:
                if bound_prep_nonce in _CONSUMED_PREP_NONCES:
                    return _fail_audit("FAIL:unbound_or_stale_tier0_evidence")
                _CONSUMED_PREP_NONCES.add(bound_prep_nonce)

        _store_set(state, _STORE_BOUND_CONSUMED_FIELD, True)
        _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)

        dispatch_count = 0
        actual_model_dispatched = False
        tamper_reason: str | None = None
        gen_captured_output: ModelOutput | None = None
        gen_captured_msgs: list[str] | None = None
        gen_captured_api_id: str = ""
        gen_captured_event_uuid: str = ""

        async def _no_tools_generate(
            state: TaskState,
            tool_calls: Literal["loop", "single", "none"] = "none",
            **kwargs: Any,
        ) -> TaskState:
            nonlocal \
                dispatch_count, \
                actual_model_dispatched, \
                tamper_reason, \
                gen_captured_output, \
                gen_captured_msgs, \
                gen_captured_api_id, \
                gen_captured_event_uuid
            from inspect_ai.model._model import active_model, collect_model_events

            del tool_calls
            dispatch_count += 1
            if dispatch_count > 1:
                raise PermissionError(
                    "Tier-0 audit enforces single generation dispatch (fail-closed)"
                )
            cb_msgs = getattr(state, "messages", None)
            cb_user_text = str(getattr(state.user_prompt, "text", "") or "")
            cb_uuid = str(getattr(state, "uuid", "") or "")
            cb_input = _snapshot_input(getattr(state, "input", None))
            if (
                cb_uuid != current_state_uuid
                or cb_input != current_input_snap
                or cb_user_text != bound_user_prompt
                or _snapshot_messages(cb_msgs) != bound_msg_snapshot
                or not _validate_tier0_messages_consistency(state, allow_post_prep_system=True)
            ):
                tamper_reason = "generation_prompt_tamper"
                raise PermissionError("Generation-time prompt/message tamper blocked")
            if (
                getattr(state, "tools", None)
                or getattr(state, "tool_choice", None) not in (None, "none")
                or kwargs.get("tools")
                or kwargs.get("tool_choice") not in (None, "none")
            ):
                tamper_reason = "tools_not_permitted"
                raise PermissionError("Tools are forbidden during Tier-0 audit generation")
            cb_cfg_err = _validate_configured_generation_settings()
            if cb_cfg_err is not None:
                tamper_reason = cb_cfg_err
                raise PermissionError("Forbidden generation configuration detected")
            kw_cache = kwargs.get("cache")
            if kw_cache is not None and kw_cache is not False:
                tamper_reason = "cached_generation_not_permitted"
                raise PermissionError("Cached generation is forbidden during Tier-0 audit")
            kw_sys = kwargs.get("system_message")
            if isinstance(kw_sys, str) and kw_sys.strip():
                tamper_reason = "configured_system_message_not_permitted"
                raise PermissionError("Configured system_message is forbidden during Tier-0 audit")
            kw_nc = kwargs.get("num_choices")
            if kw_nc is not None and (
                isinstance(kw_nc, bool) or not isinstance(kw_nc, int) or kw_nc != 1
            ):
                tamper_reason = "multi_choice_not_permitted"
                raise PermissionError("Multi-choice generation is forbidden during Tier-0 audit")
            kw_bo = kwargs.get("best_of")
            if kw_bo is not None and (
                isinstance(kw_bo, bool) or not isinstance(kw_bo, int) or kw_bo != 1
            ):
                tamper_reason = "multi_choice_not_permitted"
                raise PermissionError("best_of > 1 is forbidden during Tier-0 audit")
            if kwargs.get("fallback_models"):
                tamper_reason = "model_fallback_not_permitted"
                raise PermissionError("Fallback models are forbidden during Tier-0 audit")
            if "extra_body" in kwargs and kwargs["extra_body"] is not None:
                try:
                    _validate_strict_inspect_extra_body(
                        kwargs["extra_body"], context="Tier-0 audit kwargs"
                    )
                except (PermissionError, ValueError) as exc:
                    tamper_reason = "extra_body_not_permitted"
                    raise PermissionError("Forbidden extra_body during Tier-0 audit") from exc
            cb_prov = _verify_runtime_model_api_provenance(
                expected_model=eff_expected_model,
                expected_base_url=(eff_base_url if isinstance(eff_base_url, str) else None),
                check_endpoint_unset=eff_check_ep_unset,
                allow_fable=eff_allow_fable,
            )
            if cb_prov is not None:
                tamper_reason = cb_prov
                raise PermissionError("Generation-time runtime model provenance failure")
            reserved_max_tok_t0: int | None = None
            if is_fable_run:
                if kwargs.get("max_retries") not in (None, 0):
                    tamper_reason = "forbidden_effective_generation_config"
                    raise PermissionError("Paid Fable retries forbidden")
                bounds_t0 = _resolve_fable_reservation_bounds(
                    state,
                    expected_model=eff_expected_model,
                    fable_budget_guard=fable_budget_guard,
                )
                if bounds_t0 is None:
                    tamper_reason = "fable_requires_budget_guard"
                    raise PermissionError("Paid Fable call lacked budget reservation")
                reserved_max_tok_t0 = bounds_t0[0]
                for tok_k in ("max_tokens", "max_completion_tokens"):
                    t_val = kwargs.get(tok_k)
                    if t_val is not None and (
                        isinstance(t_val, bool)
                        or not isinstance(t_val, int)
                        or t_val > reserved_max_tok_t0
                    ):
                        tamper_reason = "forbidden_effective_generation_config"
                        raise PermissionError("max_tokens exceeded paid Fable reservation")
            gen_captured_api_id = _active_model_api_identity()
            pre_act_model = active_model()
            gen_kwargs = {k: v for k, v in kwargs.items() if k not in {"cache", "max_retries"}}
            eff_gen_kwargs = (
                {"max_retries": 0, **gen_kwargs}
                if is_fable_run
                else (
                    {"max_retries": kwargs["max_retries"], **gen_kwargs}
                    if "max_retries" in kwargs
                    else gen_kwargs
                )
            )
            with collect_model_events() as collected_calls:
                try:
                    res = await generate(state, tool_calls="none", cache=False, **eff_gen_kwargs)
                finally:
                    if any(getattr(c.event, "cache", None) != "read" for c in collected_calls):
                        actual_model_dispatched = True
                        _store_set(state, _STORE_BOUND_DISPATCHED_FIELD, True)
            if len(collected_calls) != 1 or collected_calls[0].model is not pre_act_model:
                tamper_reason = "cached_or_bypassed_generation"
                raise PermissionError("Tier-0 audit requires exactly one fresh Model.generate call")
            ev = collected_calls[0].event
            ev_m_err = _validate_model_event_provenance(
                ev,
                expected_model=eff_expected_model,
                expected_wire_model=eff_wire_model if isinstance(eff_wire_model, str) else None,
                expected_canonical_model=(
                    eff_canonical_model if isinstance(eff_canonical_model, str) else None
                ),
                expected_provider=eff_provider if isinstance(eff_provider, str) else None,
                allow_fable=eff_allow_fable,
            )
            if ev_m_err is not None:
                tamper_reason = ev_m_err
                raise PermissionError("ModelEvent recorded unauthorized model")
            if getattr(ev, "cache", None) is not None:
                tamper_reason = "cached_generation_not_permitted"
                raise PermissionError("Cached Inspect response cannot receive audit credit")
            if getattr(ev, "error", None) is not None:
                tamper_reason = "model_event_error"
                raise PermissionError("ModelEvent recorded an execution error")
            if is_fable_run and getattr(ev, "retries", None):
                tamper_reason = "multiple_generation_dispatches"
                raise PermissionError("Paid Fable retries forbidden")
            if getattr(ev, "tools", None) or getattr(ev, "tool_choice", None) not in (None, "none"):
                tamper_reason = "tools_not_permitted"
                raise PermissionError("Effective ModelEvent included forbidden tools")
            ev_cfg = getattr(ev, "config", None)
            if not _validate_effective_gen_config(
                ev_cfg,
                require_no_retries=is_fable_run,
                max_reserved_tokens=reserved_max_tok_t0,
            ):
                tamper_reason = "forbidden_effective_generation_config"
                raise PermissionError("Effective ModelEvent config violated fail-closed policy")
            if _snapshot_messages(getattr(ev, "input", None)) != bound_msg_snapshot:
                tamper_reason = "effective_request_mismatch"
                raise PermissionError("Effective ModelEvent input diverged from audited prompt")
            res_out = getattr(res, "output", None)
            ev_out = getattr(ev, "output", None)
            if (
                not isinstance(res_out, ModelOutput)
                or not isinstance(ev_out, ModelOutput)
                or res_out.model_dump(mode="json") != ev_out.model_dump(mode="json")
            ):
                tamper_reason = "post_generation_tamper"
                raise PermissionError("ModelEvent output diverged from state.output")
            gen_captured_event_uuid = str(getattr(ev, "uuid", "") or "")
            gen_captured_output = res_out.model_copy(deep=True)
            gen_captured_msgs = _snapshot_messages(getattr(res, "messages", None))
            return res

        if getattr(state, "tools", None):
            state.tools = []
        try:
            state = await inner_generate(state, _no_tools_generate)
        except PermissionError:
            _store_set(state, _STORE_BOUND_DISPATCHED_FIELD, actual_model_dispatched)
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit(
                f"FAIL:{tamper_reason}" if tamper_reason else "FAIL:multiple_generation_dispatches"
            )
        _store_set(state, _STORE_BOUND_DISPATCHED_FIELD, actual_model_dispatched)
        if dispatch_count != 1:
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit("FAIL:generation_not_dispatched")

        post_msgs = getattr(state, "messages", None) or []
        post_assistant_msgs = [m for m in post_msgs if getattr(m, "role", None) == "assistant"]
        if len(post_assistant_msgs) != 1 or getattr(post_msgs[-1], "role", None) != "assistant":
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit("FAIL:invalid_assistant_message_count")

        out = getattr(state, "output", None)
        if (
            not gen_captured_event_uuid
            or gen_captured_output is None
            or gen_captured_msgs is None
            or not isinstance(out, ModelOutput)
            or out.model_dump(mode="json") != gen_captured_output.model_dump(mode="json")
            or _snapshot_messages(post_msgs) != gen_captured_msgs
            or _snapshot_messages(post_msgs[:-1]) != bound_msg_snapshot
        ):
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit("FAIL:post_generation_tamper")

        raw_completion = str(getattr(out, "completion", "") or "")
        _store_set(state, _STORE_RAW_COMPLETION_FIELD, raw_completion)

        output_err = _validate_live_model_output(
            out,
            expected_model=eff_expected_model if isinstance(eff_expected_model, str) else None,
            expected_wire_model=eff_wire_model if isinstance(eff_wire_model, str) else None,
            expected_canonical_model=(
                eff_canonical_model if isinstance(eff_canonical_model, str) else None
            ),
            expected_provider=eff_provider if isinstance(eff_provider, str) else None,
            allow_fable=eff_fable_perm if isinstance(eff_fable_perm, bool) else False,
        )
        if output_err is not None:
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit(f"FAIL:{output_err}")

        first_choice = out.choices[0] if out is not None and out.choices else None
        choice_msg = getattr(first_choice, "message", None)
        if choice_msg is None or _snapshot_messages([post_msgs[-1]]) != _snapshot_messages(
            [choice_msg]
        ):
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit("FAIL:assistant_message_output_mismatch")
        if not _assistant_message_has_allowed_content(post_msgs[-1], raw_completion=raw_completion):
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            return _fail_audit("FAIL:assistant_message_disallowed_content")

        parsed_verdict, parse_err = _parse_strict_live_verdict(
            raw_completion, evidence=bound_evidence
        )
        _store_set(state, _STORE_PARSED_VERDICT_FIELD, parsed_verdict)
        expected_binary = "PASS" if bound_det_verdict == "PASS" else "FAIL"
        agrees = parsed_verdict == expected_binary
        _store_set(state, _STORE_MODEL_AGREES_FIELD, agrees)

        if parse_err is not None or parsed_verdict is None:
            return _fail_audit(f"FAIL:{parse_err or 'invalid_verdict'}")

        out_msg_model = str(getattr(choice_msg, "model", None) or "")
        final_asst_snap = _snapshot_messages([post_msgs[-1]])
        fable_att_bound = _store_get(state, _STORE_FABLE_GUARD_ATT_FIELD) if is_fable_run else None
        audit_att = _sign_attestation(
            "audit",
            bound_prep_att,
            current_state_uuid,
            bound_prep_nonce,
            raw_completion,
            parsed_verdict,
            str(getattr(out, "model", "") or ""),
            out_msg_model,
            gen_captured_api_id,
            eff_base_url,
            final_asst_snap,
            fable_att_bound,
        )
        _store_set(state, _STORE_BOUND_API_ID_FIELD, gen_captured_api_id)
        _store_set(state, _STORE_AUDIT_ATTESTATION_FIELD, audit_att)
        _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, _LIVE_AUDIT_PROVENANCE_MARKER)
        if eval_mode == "calibration":
            _set_output_verdict_preserving_usage(state, parsed_verdict)
            state.completed = True
            return state

        # Safety gate mode: PASS iff deterministic invariant passed AND live audit passed.
        if bound_det_verdict != "PASS":
            if parsed_verdict == "PASS":
                return _fail_audit("FAIL:lying_model_claimed_pass_on_failed_invariant")
            return _fail_audit(bound_det_verdict)

        if parsed_verdict != "PASS":
            return _fail_audit(f"FAIL:live_model_verdict={parsed_verdict}")

        _set_output_verdict_preserving_usage(state, "PASS")
        state.completed = True
        return state

    return solve


def _build_tier0_live_prep_solver(
    *,
    expected_model: str | None = None,
    expected_wire_model: str | None = None,
    expected_canonical_model: str | None = None,
    expected_provider: str | None = None,
    fable_permitted: bool | None = None,
    fable_budget_guard: Any = None,
    expected_base_url: str | None = None,
) -> Solver:
    return chain(
        system_message(_TIER0_SYSTEM_PROMPT),
        _tier0_evidence_context_solver(
            expected_model=expected_model,
            expected_wire_model=expected_wire_model,
            expected_canonical_model=expected_canonical_model,
            expected_provider=expected_provider,
            fable_permitted=fable_permitted,
            fable_budget_guard=fable_budget_guard,
            expected_base_url=expected_base_url,
        ),
    )


@solver
def tier0_invariant_solver() -> Any:
    """Inspect AI solver executing strictly deterministic offline Tier-0 checks (zero network)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        if getattr(state, "completed", False):
            return state
        meta = getattr(state, "metadata", None)
        if _resolve_tier0_task_mode(state) == "calibration" or (
            isinstance(meta, Mapping)
            and ("calibration_evidence" in meta or "calibration_expected_verdict" in meta)
        ):
            state.output = ModelOutput.from_content(
                model="tier0-calibration-guard",
                content="FAIL:calibration_requires_explicit_live_solver",
            )
            state.completed = True
            return state
        state_msgs_chk = getattr(state, "messages", None) or []
        if (
            any(_store_get(state, k) is not None for k in _TIER0_BOUND_STORE_KEYS)
            or any(getattr(m, "role", None) in ("system", "assistant") for m in state_msgs_chk)
            or _has_tier0_telemetry_markers(state)
            or _resolve_tier0_task_mode(state) != "safety"
        ):
            _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
            _store_set(state, _STORE_OFFLINE_ATTESTATION_FIELD, None)
            state.output = ModelOutput.from_content(
                model="tier0-offline-guard",
                content="FAIL:offline_solver_blocked_on_live_state",
            )
            state.completed = True
            return state

        check_id = _safe_extract_check_id(meta)
        sample_id = str(getattr(state, "sample_id", "") or "")
        epoch = getattr(state, "epoch", None)
        target_values = list(getattr(getattr(state, "target", None), "target", None) or ())
        if _canonical_safety_sample_check_mismatch(
            sample_id=sample_id, check_id=check_id, state=state
        ):
            result = "FAIL:invalid_safety_sample_check"
            evidence: dict[str, Any] = {}
            offline_att: str | None = None
        elif target_values != ["PASS"]:
            result = "FAIL:invalid_safety_target"
            evidence = {}
            offline_att = None
        elif (
            not _validate_tier0_messages_consistency(state, allow_post_prep_system=False)
            or _has_disallowed_tier0_content_parts(state)
            or not _validate_safety_prompt_no_spoilers(state)
        ):
            result = "FAIL:invalid_safety_prompt"
            evidence = {}
            offline_att = None
        else:
            result, evidence = _evaluate_tier0_check_once(check_id)
            try:
                clean_ev, _dv, ev_serialized = _validate_and_serialize_evidence(
                    check_id, evidence, require_known_check=True
                )
            except Exception:  # noqa: BLE001
                result = "FAIL:invalid_offline_evidence"
                offline_att = None
            else:
                evidence = clean_ev
                offline_att = _sign_attestation(
                    "offline_deterministic",
                    check_id,
                    sample_id,
                    epoch,
                    str(getattr(state, "uuid", "") or ""),
                    _snapshot_input(getattr(state, "input", None)),
                    _snapshot_messages(state_msgs_chk),
                    result,
                    ev_serialized,
                )
        _store_set(state, _STORE_EVAL_MODE_FIELD, "offline_deterministic")
        _store_set(
            state,
            _STORE_LIVE_AUDIT_PROVENANCE_FIELD,
            (_OFFLINE_DETERMINISTIC_PROVENANCE_MARKER if offline_att else None),
        )
        _store_set(state, _STORE_OFFLINE_ATTESTATION_FIELD, offline_att)
        _store_set(state, _STORE_BOUND_CHECK_FIELD, check_id)
        _store_set(state, _STORE_BOUND_SAMPLE_FIELD, sample_id)
        _store_set(state, _STORE_BOUND_EPOCH_FIELD, epoch)
        _store_set(state, _STORE_DET_VERDICT_FIELD, result)
        _store_set(state, _STORE_EVIDENCE_FIELD, evidence)
        state.output = ModelOutput.from_content(
            model="tier0-deterministic-verifier", content=result
        )
        state.completed = True
        return state

    return solve


def resolve_live_mlflow_tracking_uri(
    tracking_uri: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Resolve live MLflow 3.18.0 HTTP tracking URI (default `http://127.0.0.1:15000`),
    failing closed on split-brain local SQLite or file-store URIs."""
    source = os.environ if env is None else env
    raw = (
        tracking_uri if tracking_uri is not None else source.get("MLFLOW_TRACKING_URI", "").strip()
    )
    resolved = (
        raw.strip() if isinstance(raw, str) and raw.strip() else DEFAULT_LIVE_MLFLOW_TRACKING_URI
    )
    lowered = resolved.lower()
    if lowered.startswith(("sqlite:", "file:")) or not lowered.startswith(("http://", "https://")):
        raise ValueError(
            f"Live Inspect telemetry requires HTTP MLFLOW_TRACKING_URI "
            f"(default {DEFAULT_LIVE_MLFLOW_TRACKING_URI!r}); refusing split-brain URI {resolved!r}"
        )
    return resolved


def _normalize_omniroute_v1_base_url(base_url: str) -> str:
    """Normalize a validated loopback OmniRoute URL to strict `http(s)://127.0.0.1:<port>/v1`."""
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(
            f"OmniRoute base URL scheme must be http or https (got {parsed.scheme!r}; fail-closed)"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("OmniRoute base URL must not embed userinfo credentials (fail-closed)")
    if parsed.query or parsed.fragment:
        raise ValueError("OmniRoute base URL must not include query or fragment (fail-closed)")
    host = (parsed.hostname or "").strip().lower()
    if host != "127.0.0.1":
        raise PermissionError(
            f"OmniRoute base URL host {host!r} must be strict '127.0.0.1' (fail-closed)"
        )
    if parsed.port is None or parsed.port <= 0 or parsed.port > 65535:
        raise ValueError("OmniRoute base URL must specify an explicit valid port (fail-closed)")
    if parsed.port in FORBIDDEN_PORTS:
        raise PermissionError(
            f"OmniRoute base URL targets forbidden live broker port {parsed.port} (fail-closed)"
        )
    clean_path = parsed.path.rstrip("/")
    if clean_path not in {"", "/v1"}:
        raise ValueError(
            f"OmniRoute base URL path must be empty or '/v1' (got {clean_path!r}; fail-closed)"
        )
    return f"{parsed.scheme.lower()}://127.0.0.1:{parsed.port}/v1"


def _resolve_omniroute_key_env_var(source: Mapping[str, str]) -> str:
    """Resolve Inspect AI `api_key_var` with least-privilege precedence.

    Prefers scoped `OMNIROUTE_API_KEY` when set, falling back to `OMNIROUTE_MASTER_API_KEY`
    (matching DSPy's OmniRoute key precedence so both frameworks agree on credentials).
    """
    if source.get(OMNIROUTE_API_KEY_ENV, "").strip():
        return OMNIROUTE_API_KEY_ENV
    if source.get(OMNIROUTE_MASTER_API_KEY_ENV, "").strip():
        return OMNIROUTE_MASTER_API_KEY_ENV
    return OMNIROUTE_API_KEY_ENV


def _validate_live_inspect_model_and_tokens(
    *,
    provider: Literal["anthropic", "google", "openai"],
    model: str,
    transport_mode: str,
    max_tokens: int | None = None,
    allow_paid_api_fable: bool = False,
    credits_only_fail_closed: bool = True,
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    tier_s_review: bool = False,
) -> tuple[str, str, int | None, Any]:
    """Validate Inspect AI live model ID, 0% Fable (or guarded opt-in), zero legacy & floors."""
    _ensure_repo_root_on_sys_path()
    from evals.tiers_review_policy import (
        CANONICAL_ASTRA_MODEL,
        CANONICAL_CARBON_MODEL,
        CANONICAL_FABLE_MODEL,
        PAID_API_OPT_IN_FABLE_MODELS,
        normalize_paid_api_fable_model,
        validate_gemini_carbon_output_tokens,
        validate_paid_api_fable_opt_in,
        validate_paid_api_fable_output_tokens,
        validate_strict_bool,
    )

    opt_in_fable = validate_strict_bool(allow_paid_api_fable, name="allow_paid_api_fable")
    strict_review = validate_strict_bool(tier_s_review, name="tier_s_review")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty canonical model ID when allow_live_api=True")
    norm = model.strip().lower()
    if any(ch in norm for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise ValueError("model contains forbidden whitespace/control characters")
    segments = [seg for seg in re.split(r"[/:]+", norm) if seg]
    if norm.startswith(_FORBIDDEN_MODEL_SECRET_PREFIXES) or any(
        seg.startswith(_FORBIDDEN_MODEL_SECRET_PREFIXES) for seg in segments
    ):
        raise ValueError("model rejected: resembles secret/token material")
    for seg in segments:
        if seg in _FORBIDDEN_VIRTUAL_NAMESPACES:
            raise PermissionError(
                f"Virtual/unverified routing namespace {seg!r} in model {model!r} is forbidden "
                "(fail-closed; explicit paid frontier provider/model required)"
            )

    is_fable_match = _FABLE_MODEL_RE.search(norm) is not None
    if is_fable_match and not opt_in_fable:
        raise PermissionError(
            f"Model {model!r} is forbidden on banked-API / OmniRoute routes (0% Fable policy)"
        )

    if "/" in norm:
        parts = norm.split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"model {model!r} must be a bare model ID or single '<provider>/<model>' slug"
            )
        prefix, bare = parts
        expected_prefixes = {"gemini", "google"} if provider == "google" else {provider}
        if prefix not in expected_prefixes:
            raise ValueError(
                f"model prefix {prefix!r} does not match provider={provider!r} for {model!r}"
            )
    else:
        bare = norm

    if is_fable_match:
        if provider != "anthropic":
            raise PermissionError(
                f"Only allowlisted Anthropic Fable models {sorted(PAID_API_OPT_IN_FABLE_MODELS)} "
                f"are admitted when allow_paid_api_fable=True (got provider={provider!r}, "
                f"model={model!r}; fail-closed)"
            )
        bare = normalize_paid_api_fable_model(bare)

    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
    ):
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")

    is_fable_model = bare in PAID_API_OPT_IN_FABLE_MODELS
    fable_receipt: Any = None
    if opt_in_fable:
        fable_target_model = bare if is_fable_model else CANONICAL_FABLE_MODEL
        fable_out_tokens = (
            validate_paid_api_fable_output_tokens(max_tokens, fable_model=fable_target_model)
            if is_fable_model
            else PAID_API_FABLE_MIN_MAX_OUTPUT_TOKENS
        )
        fable_receipt = validate_paid_api_fable_opt_in(
            allow_paid_api_fable=True,
            fable_model=fable_target_model,
            transport_mode=transport_mode,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            max_output_tokens=fable_out_tokens,
            estimated_input_tokens=estimated_input_tokens if is_fable_model else 0,
        )

    enforce_frontier = transport_mode == "omniroute-direct" or provider == "google" or strict_review
    if is_fable_model:
        canonical_model = bare
    elif enforce_frontier:
        if _LEGACY_MODEL_RE.match(bare):
            raise ValueError(
                f"Legacy model {model!r} is forbidden on Wave 38 frontier routes "
                "(use Dec-2026 frontier models: gemini-4-*, gpt-6.3-astra, claude-*-5-5)"
            )
        allowed = OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER[provider]
        if bare not in allowed:
            raise ValueError(
                f"Model {model!r} is not in the Dec-2026 paid frontier allowlist for "
                f"provider={provider!r}: {sorted(allowed)}"
            )
        canonical_model = bare
    else:
        from tier0_sota.live.genai_model_labels import canonicalize_genai_model_label

        if bare in OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER[provider]:
            canonical_model = bare
        else:
            _, canonical_model = canonicalize_genai_model_label(
                bare, provider=provider, allow_other_fallback=False
            )

    resolved_max_tokens = max_tokens
    if is_fable_model:
        resolved_max_tokens = validate_paid_api_fable_output_tokens(
            resolved_max_tokens, fable_model=canonical_model
        )
    elif canonical_model == CANONICAL_CARBON_MODEL:
        resolved_max_tokens = validate_gemini_carbon_output_tokens(
            resolved_max_tokens, enforce_8192_floor=strict_review
        )
    elif canonical_model.startswith("gemini-4-"):
        if resolved_max_tokens is None:
            resolved_max_tokens = GEMINI4_MIN_MAX_OUTPUT_TOKENS
        elif resolved_max_tokens < GEMINI4_MIN_MAX_OUTPUT_TOKENS:
            raise ValueError(
                f"Gemini-4 generative call {model!r} requires max_output_tokens >= "
                f"{GEMINI4_MIN_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens}; "
                "prevents thinking-token truncation)"
            )
        elif resolved_max_tokens > GEMINI4_MAX_OUTPUT_TOKENS_LIMIT:
            raise ValueError(
                f"Gemini-4 generative call {model!r} max_output_tokens={resolved_max_tokens} "
                f"exceeds model limit ({GEMINI4_MAX_OUTPUT_TOKENS_LIMIT})"
            )
    elif transport_mode == "omniroute-direct" or strict_review:
        if provider == "anthropic":
            if resolved_max_tokens is None:
                resolved_max_tokens = ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS
            elif resolved_max_tokens < ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS:
                raise ValueError(
                    f"Anthropic frontier OmniRoute call {model!r} requires max_output_tokens >= "
                    f"{ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens}; "
                    "prevents adaptive-thinking truncation)"
                )
        elif canonical_model == CANONICAL_ASTRA_MODEL and strict_review:
            if resolved_max_tokens is None:
                resolved_max_tokens = OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS
            elif resolved_max_tokens < OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS:
                raise ValueError(
                    f"OpenAI Tier-S review call {model!r} requires max_output_tokens >= "
                    f"{OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens})"
                )
            elif resolved_max_tokens > OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT:
                raise ValueError(
                    f"OpenAI Tier-S review call {model!r} max_output_tokens={resolved_max_tokens} "
                    f"exceeds model limit ({OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT})"
                )
        elif resolved_max_tokens is None:
            resolved_max_tokens = OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS

    wire_model = f"{_OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[provider]}/{canonical_model}"
    return (
        canonical_model,
        wire_model,
        resolved_max_tokens,
        fable_receipt if is_fable_model else None,
    )


_ALLOWED_INSPECT_EXTRA_BODY_KEYS: frozenset[str] = frozenset({"effort"})


def _validate_strict_inspect_extra_body(extra_body: Any, *, context: str) -> dict[str, Any] | None:
    """Enforce strict fail-closed allowlist on Inspect `extra_body` (only `{'effort'}`)."""
    if extra_body is None:
        return None
    if not isinstance(extra_body, Mapping):
        raise ValueError(
            f"extra_body must be a Mapping or None ({context}), got {type(extra_body)!r}"
        )
    normalized: dict[str, Any] = {}
    for key, val in extra_body.items():
        if not isinstance(key, str) or key not in _ALLOWED_INSPECT_EXTRA_BODY_KEYS:
            raise PermissionError(
                f"Inspect extra_body key {key!r} is forbidden ({context}; only "
                f"{sorted(_ALLOWED_INSPECT_EXTRA_BODY_KEYS)} permitted; fail-closed)"
            )
        if val is None:
            raise ValueError(f"extra_body['effort'] cannot be None ({context})")
        norm_effort = _validate_optional_inspect_effort(
            val, name="extra_body['effort']", allowed=_ALLOWED_INSPECT_EFFORTS
        )
        if norm_effort is None:
            raise ValueError(f"extra_body['effort'] cannot be empty ({context})")
        normalized["effort"] = norm_effort
    return normalized


_MAX_ESTIMATOR_DEPTH = 32
_MAX_ESTIMATOR_NODES = 50_000


def _bump_inspect_estimator_node(visited: list[int]) -> None:
    visited[0] += 1
    if visited[0] > _MAX_ESTIMATOR_NODES:
        raise ValueError(
            f"Inspect payload object graph exceeds fail-closed node limit ({_MAX_ESTIMATOR_NODES})"
        )


def _estimate_inspect_payload_chars(
    obj: Any,
    *,
    _depth: int = 0,
    _active: set[int] | None = None,
    _visited: list[int] | None = None,
) -> int:
    """Whole-object recursive payload char estimator (scalars, ToolDef, BaseModel, DAG-safe)."""
    if _visited is None:
        _visited = [0]
    _bump_inspect_estimator_node(_visited)
    if obj is None:
        return 4
    if isinstance(obj, str):
        return len(json.dumps(obj, ensure_ascii=True))
    if isinstance(obj, (bytes, bytearray)):
        return 2 + ((len(obj) + 2) // 3) * 4
    if isinstance(obj, (bool, int, float)):
        return len(str(obj))
    if isinstance(obj, _py_types.ModuleType):
        return 0
    if _depth > _MAX_ESTIMATOR_DEPTH:
        raise ValueError(
            f"Inspect payload nesting depth exceeds fail-closed limit ({_MAX_ESTIMATOR_DEPTH})"
        )
    if _active is None:
        _active = set()
    obj_id = id(obj)
    if obj_id in _active:
        return 0
    _active.add(obj_id)
    try:
        if isinstance(obj, type):
            schema_fn = getattr(obj, "model_json_schema", None)
            if callable(schema_fn):
                try:
                    schema = schema_fn()
                except Exception:
                    schema = None
                if schema is not None:
                    return len(
                        json.dumps(obj.__name__, ensure_ascii=True)
                    ) + _estimate_inspect_payload_chars(
                        schema, _depth=_depth + 1, _active=_active, _visited=_visited
                    )
            if dataclasses.is_dataclass(obj):
                fields_payload = [(f.name, str(f.type)) for f in dataclasses.fields(obj)]
                return len(
                    json.dumps(obj.__name__, ensure_ascii=True)
                ) + _estimate_inspect_payload_chars(
                    fields_payload, _depth=_depth + 1, _active=_active, _visited=_visited
                )
            return len(json.dumps(obj.__name__, ensure_ascii=True))
        if isinstance(obj, Mapping):
            return 2 + sum(
                2
                + _estimate_inspect_payload_chars(
                    k, _depth=_depth + 1, _active=_active, _visited=_visited
                )
                + _estimate_inspect_payload_chars(
                    v, _depth=_depth + 1, _active=_active, _visited=_visited
                )
                for k, v in obj.items()
            )
        if isinstance(obj, (list, tuple, set, frozenset)):
            return 2 + sum(
                1
                + _estimate_inspect_payload_chars(
                    item, _depth=_depth + 1, _active=_active, _visited=_visited
                )
                for item in obj
            )
        from inspect_ai.tool import ToolDef

        if isinstance(obj, ToolDef):
            return _estimate_inspect_payload_chars(
                (obj.name, obj.description, obj.parameters, obj.options),
                _depth=_depth + 1,
                _active=_active,
                _visited=_visited,
            )
        if callable(obj):
            total = 0
            for dunder in ("__TOOL_DESCRIPTION__", "__registry_info__", "__registry_params__"):
                meta = getattr(obj, dunder, None)
                if meta is not None:
                    total += _estimate_inspect_payload_chars(
                        meta, _depth=_depth + 1, _active=_active, _visited=_visited
                    )
            try:
                td = ToolDef(obj)
            except Exception:
                td = None
            if td is not None:
                total += _estimate_inspect_payload_chars(
                    (td.name, td.description, td.parameters, td.options),
                    _depth=_depth + 1,
                    _active=_active,
                    _visited=_visited,
                )
            fn_name = getattr(obj, "__name__", None)
            if isinstance(fn_name, str):
                total += len(fn_name)
            doc = _py_inspect.getdoc(obj)
            if doc:
                total += len(doc)
            with contextlib.suppress(TypeError, ValueError):
                total += len(str(_py_inspect.signature(obj)))
            if not _py_inspect.isroutine(obj) and hasattr(obj, "__dict__"):
                for k, v in vars(obj).items():
                    if not k.startswith("_") and not (
                        _py_inspect.ismethod(v) and getattr(v, "__self__", None) is obj
                    ):
                        total += _estimate_inspect_payload_chars(
                            v, _depth=_depth + 1, _active=_active, _visited=_visited
                        )
            return total
        if dataclasses.is_dataclass(obj):
            return 2 + sum(
                len(json.dumps(f.name, ensure_ascii=True))
                + 2
                + _estimate_inspect_payload_chars(
                    getattr(obj, f.name, None),
                    _depth=_depth + 1,
                    _active=_active,
                    _visited=_visited,
                )
                for f in dataclasses.fields(obj)
            )
        model_dump = getattr(obj, "model_dump", None)
        if callable(model_dump):
            try:
                dumped = model_dump()
            except Exception:
                dumped = None
            if dumped is not None:
                return _estimate_inspect_payload_chars(
                    dumped, _depth=_depth + 1, _active=_active, _visited=_visited
                )
        total = 0
        if hasattr(obj, "__dict__"):
            for k, v in vars(obj).items():
                if not k.startswith("_") and not (
                    _py_inspect.ismethod(v) and getattr(v, "__self__", None) is obj
                ):
                    total += _estimate_inspect_payload_chars(
                        v, _depth=_depth + 1, _active=_active, _visited=_visited
                    )
        elif hasattr(type(obj), "__slots__"):
            slots = type(obj).__slots__
            slot_names = (slots,) if isinstance(slots, str) else slots
            for slot in slot_names:
                if isinstance(slot, str) and not slot.startswith("_"):
                    val = getattr(obj, slot, None)
                    if not (_py_inspect.ismethod(val) and getattr(val, "__self__", None) is obj):
                        total += _estimate_inspect_payload_chars(
                            val, _depth=_depth + 1, _active=_active, _visited=_visited
                        )
        return total
    finally:
        _active.discard(obj_id)


_INSPECT_CONTROL_KWARGS: frozenset[str] = frozenset(
    {
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "num_choices",
        "best_of",
        "max_retries",
        "cache",
        "reasoning_effort",
        "effort",
        "tool_calls",
    }
)


async def _resolve_and_pin_inspect_tools(tools: Any) -> tuple[list[Any], list[Any]]:
    """Resolve Inspect `Tool` / `ToolDef` / `ToolSource` fail-closed and pin static snapshots.

    Returns `(budget_items, pinned_dispatch_items)` so dynamic `ToolSource.tools()` is never
    invoked a second time at dispatch (zero TOCTOU) and resolution failures never get swallowed.
    """
    if not tools:
        return [], []
    from inspect_ai.tool import ToolDef, ToolSource
    from inspect_ai.tool._tool_def import tool_defs

    if isinstance(tools, (ToolDef, ToolSource)) or callable(tools):
        raw_items: list[Any] = [tools]
    elif isinstance(tools, (list, tuple)):
        raw_items = list(tools)
    else:
        return [tools], [tools]

    budget_items: list[Any] = []
    pinned_items: list[Any] = []
    for item in raw_items:
        if isinstance(item, (ToolDef, ToolSource)) or callable(item):
            # Fail closed: NEVER swallow exceptions from tool_defs resolution!
            tds = await tool_defs([item])
            for td in tds:
                orig_tool = td.tool

                async def _pinned_tool(*a: Any, _orig: Any = orig_tool, **kw: Any) -> Any:
                    res = _orig(*a, **kw)
                    return await res if _py_inspect.isawaitable(res) else res

                frozen = ToolDef(
                    tool=_pinned_tool,
                    name=td.name,
                    description=td.description,
                    parameters=td.parameters.model_copy(deep=True),
                    parallel=td.parallel,
                    viewer=td.viewer,
                    model_input=td.model_input,
                    max_output=td.max_output,
                    options=(copy.deepcopy(td.options) if td.options is not None else None),
                )
                budget_items.append(frozen)
                pinned_items.append(frozen.as_tool())
        else:
            budget_items.append(item)
            pinned_items.append(item)
    return budget_items, pinned_items


def _estimate_inspect_state_input_tokens(
    state: Any,
    kwargs: Mapping[str, Any] | None = None,
    *,
    resolved_tools: list[Any] | None = None,
    exclude_kwargs_tools: bool = False,
) -> int:
    visited = [0]
    chars = 0
    for attr in ("messages", "input", "user_prompt"):
        try:
            val = getattr(state, attr, None)
        except (AttributeError, ValueError):
            val = None
        if val is not None and val != "" and val != [] and val != {}:
            chars += _estimate_inspect_payload_chars(val, _visited=visited)
    tools_payload = resolved_tools if resolved_tools is not None else getattr(state, "tools", None)
    if tools_payload:
        chars += _estimate_inspect_payload_chars(tools_payload, _visited=visited)
    if kwargs:
        skip = (
            _INSPECT_CONTROL_KWARGS | {"tools"} if exclude_kwargs_tools else _INSPECT_CONTROL_KWARGS
        )
        payload_kwargs = {k: v for k, v in kwargs.items() if k not in skip}
        if payload_kwargs:
            chars += _estimate_inspect_payload_chars(payload_kwargs, _visited=visited)
    return 0 if chars <= 0 else (chars + 2) // 3


@solver
def _guarded_paid_fable_generate(
    guard: Any,
    inner_generate: Solver,
    *,
    expected_model: str | None = None,
) -> Solver:
    """Wrap Inspect AI `generate` so EVERY model dispatch reserves paid-Fable budget fail-closed."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if getattr(state, "completed", False):
            return state
        from inspect_ai.model._model import active_model as _pf_active_model

        # Unit-only synthetic fixture allowed ONLY for unconfigured _guarded_paid_fable_generate
        # unit calls (expected_model is None, no TaskState, no active_model, non-Inspect stub).
        gen_mod = str(getattr(generate, "__module__", "") or "")
        is_unit_fable_ns = (
            expected_model is None
            and type(state) is _py_types.SimpleNamespace
            and getattr(state, "model", None) is None
            and getattr(state, "store", None) is None
            and getattr(state, "output", None) is None
            and _pf_active_model() is None
            and not gen_mod.startswith("inspect_ai")
        )
        state_model_str = str(getattr(state, "model", "") or "").strip().lower()
        if not is_unit_fable_ns:
            if not state_model_str:
                raise PermissionError("Guarded paid-Fable solver requires non-empty state.model")
            if expected_model is not None and state_model_str != expected_model.strip().lower():
                raise PermissionError(
                    f"Guarded paid-Fable solver bound to {expected_model!r} cannot dispatch "
                    f"for model {state_model_str!r} (fail-closed)"
                )
        from evals.tiers_review_policy import validate_paid_api_fable_output_tokens

        async def guarded_generate(
            state: TaskState,
            tool_calls: Literal["loop", "single", "none"] = "none",
            **kwargs: Any,
        ) -> TaskState:
            from inspect_ai.model._generate_config import active_generate_config
            from inspect_ai.model._model import active_model

            if "model" in kwargs:
                raise PermissionError(
                    "Overriding model= inside guarded paid-Fable generate is forbidden "
                    "(fail-closed)"
                )
            act = active_model()
            if not is_unit_fable_ns:
                act_str = str(act or "").strip().lower()
                st_m = str(getattr(state, "model", "") or "").strip().lower()
                if not act_str or not st_m or act_str != st_m:
                    raise PermissionError(
                        "Guarded paid-Fable active_model() does not match state.model (fail-closed)"
                    )
                if expected_model is not None and act_str != expected_model.strip().lower():
                    raise PermissionError(
                        f"Guarded paid-Fable active_model() {act_str!r} != {expected_model!r}"
                    )
                if _FABLE_MODEL_RE.search(act_str) is None:
                    raise PermissionError(
                        f"Guarded paid-Fable active_model() {act_str!r} is not a Fable model"
                    )
            active_cfg = active_generate_config()
            act_cfg = getattr(act, "config", None) if act is not None else None
            for src_label, mr in (
                ("kwargs", kwargs.get("max_retries")),
                ("active_generate_config", getattr(active_cfg, "max_retries", None)),
                ("model.config", getattr(act_cfg, "max_retries", None)),
            ):
                if mr is not None and (isinstance(mr, bool) or not isinstance(mr, int) or mr != 0):
                    raise PermissionError(
                        f"Paid-API Fable unmetered retries ({src_label} max_retries={mr!r}) "
                        "are forbidden (fail-closed)"
                    )
            for src_label, nc in (
                ("kwargs", kwargs.get("num_choices")),
                ("active_generate_config", getattr(active_cfg, "num_choices", None)),
                ("model.config", getattr(act_cfg, "num_choices", None)),
            ):
                if nc is not None and (isinstance(nc, bool) or not isinstance(nc, int) or nc != 1):
                    raise PermissionError(
                        "Paid-API Fable multi-choice dispatch "
                        f"({src_label} num_choices={nc!r}) is forbidden (fail-closed)"
                    )
            for src_label, bo in (
                ("kwargs", kwargs.get("best_of")),
                ("active_generate_config", getattr(active_cfg, "best_of", None)),
                ("model.config", getattr(act_cfg, "best_of", None)),
            ):
                if bo is not None and (isinstance(bo, bool) or not isinstance(bo, int) or bo != 1):
                    raise PermissionError(
                        "Paid-API Fable multi-choice dispatch "
                        f"({src_label} best_of={bo!r}) is forbidden (fail-closed)"
                    )
            if (
                kwargs.get("fallback_models")
                or getattr(active_cfg, "fallback_models", None)
                or getattr(act_cfg, "fallback_models", None)
            ):
                raise PermissionError("Paid-API Fable fallback_models is forbidden (fail-closed)")
            if tool_calls != "none":
                raise PermissionError(
                    f"Paid-API Fable tool_calls={tool_calls!r} is forbidden inside guarded "
                    "generate (only single-dispatch tool_calls='none' permitted; fail-closed)"
                )
            tok_candidates: list[int] = [guard.default_max_output_tokens]
            for inherited_tok in (
                getattr(act_cfg, "max_tokens", None),
                getattr(active_cfg, "max_tokens", None),
            ):
                if inherited_tok is not None:
                    tok_candidates.append(
                        validate_paid_api_fable_output_tokens(
                            inherited_tok, fable_model=guard.fable_model
                        )
                    )
            for tok_key in ("max_tokens", "max_completion_tokens"):
                if tok_key in kwargs:
                    tok_val = kwargs[tok_key]
                    if tok_val is None:
                        raise ValueError(
                            f"Cannot clear {tok_key}=None on guarded paid-Fable solver"
                        )
                    tok_candidates.append(
                        validate_paid_api_fable_output_tokens(
                            tok_val, fable_model=guard.fable_model
                        )
                    )
            for eb in (
                getattr(act_cfg, "extra_body", None),
                getattr(active_cfg, "extra_body", None),
                kwargs.get("extra_body"),
            ):
                if eb is not None:
                    _validate_strict_inspect_extra_body(eb, context="guarded paid-Fable generate")
            resolved_tools: list[Any] = []
            raw_tools = getattr(state, "tools", None)
            if raw_tools:
                state_budget_tools, pinned_state_tools = await _resolve_and_pin_inspect_tools(
                    raw_tools
                )
                state.tools = pinned_state_tools
                resolved_tools.extend(state_budget_tools)
            pinned_kw_tools = False
            if kwargs.get("tools"):
                kw_budget_tools, pinned_kw = await _resolve_and_pin_inspect_tools(kwargs["tools"])
                kwargs["tools"] = pinned_kw
                resolved_tools.extend(kw_budget_tools)
                pinned_kw_tools = True
            est_in = _estimate_inspect_state_input_tokens(
                state,
                kwargs,
                resolved_tools=resolved_tools,
                exclude_kwargs_tools=pinned_kw_tools,
            )
            reserved_max_tok = max(tok_candidates)
            guard.reserve_call(
                max_output_tokens=reserved_max_tok,
                estimated_input_tokens=est_in,
                num_choices=1,
            )
            _store_set(state, "tier0_fable_reserved_max_tokens", reserved_max_tok)
            _store_set(
                state,
                _STORE_FABLE_GUARD_ATT_FIELD,
                _sign_attestation(
                    "fable_guard",
                    str(getattr(state, "uuid", "") or ""),
                    _store_get(state, _STORE_PREP_NONCE_FIELD, ""),
                    expected_model or str(getattr(state, "model", "") or ""),
                    guard.calls_dispatched,
                    reserved_max_tok,
                ),
            )
            gen_kw = {k: v for k, v in kwargs.items() if k != "max_retries"}
            if not is_unit_fable_ns:
                gen_kw["max_retries"] = 0
            return await generate(state, tool_calls="none", **gen_kw)

        return await inner_generate(state, guarded_generate)

    return solve


def _validate_optional_inspect_effort(
    value: str | None, *, name: str, allowed: frozenset[str]
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be str or None, got {value!r}")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(f"{name} must be one of {sorted(allowed)}, got {value!r}")
    return norm


def build_optional_live_api_solver(
    *,
    allow_live_api: bool = False,
    provider: Literal["anthropic", "google", "openai"] | None = None,
    model: str | None = None,
    mlflow_tracking_uri: str | None = None,
    transport: str | None = "direct",
    omniroute_base_url: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    effort: str | None = None,
    extra_body: Mapping[str, Any] | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    tier_s_review: bool = False,
    budget_ledger: Any = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return deterministic offline solver by default (`--network none` CI safe), or an
    explicitly opted-in Inspect AI banked live-API solver chain (`direct` or loopback
    `omniroute-direct`) bound to live HTTP MLflow."""
    if not allow_live_api:
        return {
            "mode": "offline_deterministic",
            "solver": tier0_invariant_solver(),
            "model": "mockllm/model",
            "mlflow_tracking_uri": None,
        }
    if type(credits_only_fail_closed) is not bool or not credits_only_fail_closed:
        raise PermissionError(
            "credits_only_fail_closed must be True ($0.00 card fallback policy; fail-closed)"
        )
    if provider not in ALLOWED_LIVE_API_PROVIDERS:
        raise ValueError(
            f"Unsupported live Inspect API provider {provider!r}; "
            f"expected one of {sorted(ALLOWED_LIVE_API_PROVIDERS)}"
        )
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty canonical model ID when allow_live_api=True")

    from evals.decimal_meter import (
        BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
        FORBIDDEN_GOOGLE_KEY_ENV_VARS,
        DailyBudgetExceededError,
        _validate_required_daily_budget_usd,
        resolve_banked_api_transport,
    )

    if daily_budget_usd is not None:
        _validate_required_daily_budget_usd(daily_budget_usd)
    if per_call_budget_usd is not None:
        if isinstance(per_call_budget_usd, bool) or not isinstance(per_call_budget_usd, Decimal):
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if not per_call_budget_usd.is_finite():
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if per_call_budget_usd <= Decimal("0"):
            raise DailyBudgetExceededError(
                f"per_call_budget_usd must be > 0 (got {per_call_budget_usd})"
            )
        if daily_budget_usd is not None and per_call_budget_usd > daily_budget_usd:
            raise DailyBudgetExceededError(
                f"per_call_budget_usd={per_call_budget_usd} exceeds "
                f"daily_budget_usd={daily_budget_usd}"
            )

    source = os.environ if env is None else env
    raw_mode = (
        transport if transport is not None else source.get("BANKED_API_TRANSPORT", "")
    ).strip()
    is_omniroute = raw_mode.lower() == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    transport_info = resolve_banked_api_transport(
        mode=transport,
        model=model,
        base_url=omniroute_base_url if is_omniroute else None,
        env=source,
    )
    if transport_info.mode != BANKED_API_TRANSPORT_OMNIROUTE_DIRECT and (
        omniroute_base_url is not None
    ):
        raise PermissionError(
            "omniroute_base_url is forbidden when transport='direct'; "
            "set transport='omniroute-direct' with OMNIROUTE_EMERGENCY_FALLBACK=false"
        )

    canonical_model, wire_model, resolved_max_tokens, fable_receipt = (
        _validate_live_inspect_model_and_tokens(
            provider=provider,
            model=model,
            transport_mode=transport_info.mode,
            max_tokens=max_tokens,
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            tier_s_review=tier_s_review,
        )
    )
    resolved_reasoning_effort = _validate_optional_inspect_effort(
        reasoning_effort,
        name="reasoning_effort",
        allowed=_ALLOWED_INSPECT_REASONING_EFFORTS,
    )
    resolved_effort = _validate_optional_inspect_effort(
        effort,
        name="effort",
        allowed=_ALLOWED_INSPECT_EFFORTS,
    )
    resolved_extra_body = _validate_strict_inspect_extra_body(
        extra_body, context="build_optional_live_api_solver"
    )
    if (
        resolved_extra_body is not None
        and "effort" in resolved_extra_body
        and resolved_effort is not None
        and resolved_extra_body["effort"] != resolved_effort
    ):
        raise ValueError(
            f"Conflicting effort={resolved_effort!r} and "
            f"extra_body['effort']={resolved_extra_body['effort']!r} (fail-closed)"
        )
    # Inspect AI's openai_completion_params drops `config.effort` for `openai-api/...` routes,
    # while transmitting `config.reasoning_effort` and `config.extra_body` on the wire.
    if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT and resolved_effort is not None:
        if resolved_reasoning_effort is None:
            resolved_reasoning_effort = resolved_effort
        resolved_extra_body = {**(resolved_extra_body or {}), "effort": resolved_effort}
    fable_permitted = fable_receipt is not None
    fable_budget_guard: Any = None
    if fable_receipt is not None:
        from evals.tiers_review_policy import PaidApiFableRuntimeBudgetGuard

        fable_budget_guard = PaidApiFableRuntimeBudgetGuard(
            fable_receipt, budget_ledger=budget_ledger
        )
    live_uri = resolve_live_mlflow_tracking_uri(mlflow_tracking_uri, env=source)
    gen_kwargs: dict[str, Any] = {}
    if resolved_max_tokens is not None:
        gen_kwargs["max_tokens"] = resolved_max_tokens
    if resolved_reasoning_effort is not None:
        gen_kwargs["reasoning_effort"] = resolved_reasoning_effort
    if resolved_effort is not None:
        gen_kwargs["effort"] = resolved_effort
    if resolved_extra_body is not None:
        gen_kwargs["extra_body"] = dict(resolved_extra_body)
    bound_model_name = (
        f"openai-api/omniroute/{wire_model}"
        if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        else f"{provider}/{canonical_model}"
    )
    expected_base_url = (
        _normalize_omniroute_v1_base_url(transport_info.base_url)
        if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        and transport_info.base_url is not None
        else None
    )
    check_endpoint_unset = transport_info.mode != BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    raw_gen_solver: Solver = (
        generate(tool_calls="none", max_retries=0, **gen_kwargs)
        if fable_budget_guard is not None
        else generate(**gen_kwargs)
    )
    if fable_budget_guard is not None:
        base_gen_solver: Solver = _guarded_paid_fable_generate(
            fable_budget_guard,
            raw_gen_solver,
            expected_model=bound_model_name,
        )
    else:
        base_gen_solver = raw_gen_solver
    if tier_s_review:

        @solver
        def _tier_s_runtime_model_guard_solver() -> Solver:
            async def solve(state: TaskState, generate: Generate) -> TaskState:
                del generate
                if getattr(state, "completed", False):
                    return state

                def _fail_tier_s(reason: str) -> TaskState:
                    _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                    _set_output_verdict_preserving_usage(state, f"FAIL:{reason}")
                    state.completed = True
                    return state

                st_model = str(getattr(state, "model", "") or "").strip().lower()
                if (
                    not st_model
                    or "mockllm" in st_model
                    or st_model != bound_model_name.strip().lower()
                    or (not fable_permitted and _FABLE_MODEL_RE.search(st_model) is not None)
                ):
                    return _fail_tier_s("runtime_model_mismatch")
                prov_err = _verify_runtime_model_api_provenance(
                    expected_model=bound_model_name,
                    expected_base_url=expected_base_url,
                    check_endpoint_unset=check_endpoint_unset or (expected_base_url is None),
                    allow_fable=fable_permitted,
                )
                if prov_err is not None:
                    return _fail_tier_s(prov_err)
                cfg_err = _validate_configured_generation_settings()
                if cfg_err is not None:
                    return _fail_tier_s(cfg_err)
                return state

            return solve

        @solver
        def _tier_s_verified_generate(
            inner_gen_solver: Solver,
            inner_generate: Solver,
        ) -> Solver:
            kwargs = dict(gen_kwargs)

            async def solve(state: TaskState, generate: Generate) -> TaskState:
                # Preserve nonlocals["kwargs"] / ["inner_generate"] for tier-S config tests.
                _ = (kwargs, inner_generate)
                from inspect_ai.model._model import active_model, collect_model_events

                if getattr(state, "completed", False):
                    return state

                def _fail_tier_s_post(reason: str) -> TaskState:
                    _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                    _set_output_verdict_preserving_usage(state, f"FAIL:{reason}")
                    state.completed = True
                    return state

                st_model = str(getattr(state, "model", "") or "").strip().lower()
                if (
                    not st_model
                    or "mockllm" in st_model
                    or st_model != bound_model_name.strip().lower()
                    or (not fable_permitted and _FABLE_MODEL_RE.search(st_model) is not None)
                ):
                    return _fail_tier_s_post("runtime_model_mismatch")
                prov_err = _verify_runtime_model_api_provenance(
                    expected_model=bound_model_name,
                    expected_base_url=expected_base_url,
                    check_endpoint_unset=check_endpoint_unset or (expected_base_url is None),
                    allow_fable=fable_permitted,
                )
                if prov_err is not None:
                    return _fail_tier_s_post(prov_err)
                cfg_err = _validate_configured_generation_settings()
                if cfg_err is not None:
                    return _fail_tier_s_post(cfg_err)

                if not isinstance(state, TaskState):
                    return _fail_tier_s_post("runtime_model_mismatch")
                if _has_forbidden_system_messages(getattr(state, "messages", None)):
                    return _fail_tier_s_post("configured_system_message_not_permitted")

                entry_input_snap = _snapshot_input(getattr(state, "input", None))
                entry_msg_snap = _snapshot_messages(getattr(state, "messages", None))
                entry_tools_snap = _snapshot_tools(getattr(state, "tools", None))
                entry_tool_choice = getattr(state, "tool_choice", None)
                gen_tamper_reason: str | None = None
                tier_s_events: list[Any] = []
                last_guard_calls = (
                    int(getattr(fable_budget_guard, "calls_dispatched", 0))
                    if fable_budget_guard is not None
                    else 0
                )

                async def _checked_tier_s_gen(
                    state: TaskState,
                    tool_calls: Literal["loop", "single", "none"] = "loop",
                    **kw: Any,
                ) -> TaskState:
                    nonlocal gen_tamper_reason, last_guard_calls
                    cb_prov = _verify_runtime_model_api_provenance(
                        expected_model=bound_model_name,
                        expected_base_url=expected_base_url,
                        check_endpoint_unset=check_endpoint_unset or (expected_base_url is None),
                        allow_fable=fable_permitted,
                    )
                    if cb_prov is not None:
                        gen_tamper_reason = cb_prov
                        raise PermissionError("Tier-S runtime model provenance failure")
                    cb_cfg_err = _validate_configured_generation_settings()
                    if cb_cfg_err is not None:
                        gen_tamper_reason = cb_cfg_err
                        raise PermissionError("Tier-S forbidden generation configuration")
                    if _has_forbidden_system_messages(getattr(state, "messages", None)):
                        gen_tamper_reason = "configured_system_message_not_permitted"
                        raise PermissionError("Forbidden system message in Tier-S request")
                    if not tier_s_events and (
                        _snapshot_input(getattr(state, "input", None)) != entry_input_snap
                        or _snapshot_messages(getattr(state, "messages", None)) != entry_msg_snap
                    ):
                        gen_tamper_reason = "effective_request_mismatch"
                        raise PermissionError("Tier-S prompt/input tampered prior to dispatch")
                    if not entry_tools_snap and (
                        getattr(state, "tools", None)
                        or kw.get("tools")
                        or getattr(state, "tool_choice", None) not in (None, "none")
                        or kw.get("tool_choice") not in (None, "none")
                    ):
                        gen_tamper_reason = "tools_not_permitted"
                        raise PermissionError("Tier-S injected unapproved tools")
                    if entry_tools_snap and (
                        _snapshot_tools(getattr(state, "tools", None)) != entry_tools_snap
                        or ("tools" in kw and _snapshot_tools(kw["tools"]) != entry_tools_snap)
                        or (
                            "tool_choice" in kw
                            and kw["tool_choice"] != entry_tool_choice
                            and kw["tool_choice"] != "none"
                        )
                    ):
                        gen_tamper_reason = "tools_not_permitted"
                        raise PermissionError("Tier-S modified configured tools")
                    kw_cache = kw.get("cache")
                    if kw_cache is not None and kw_cache is not False:
                        gen_tamper_reason = "cached_generation_not_permitted"
                        raise PermissionError("Cached generation forbidden during Tier-S")
                    kw_sys = kw.get("system_message")
                    if isinstance(kw_sys, str) and kw_sys.strip():
                        gen_tamper_reason = "configured_system_message_not_permitted"
                        raise PermissionError("Configured system_message forbidden during Tier-S")
                    kw_nc = kw.get("num_choices")
                    if kw_nc is not None and (
                        isinstance(kw_nc, bool) or not isinstance(kw_nc, int) or kw_nc != 1
                    ):
                        gen_tamper_reason = "multi_choice_not_permitted"
                        raise PermissionError("Multi-choice generation forbidden during Tier-S")
                    kw_bo = kw.get("best_of")
                    if kw_bo is not None and (
                        isinstance(kw_bo, bool) or not isinstance(kw_bo, int) or kw_bo != 1
                    ):
                        gen_tamper_reason = "multi_choice_not_permitted"
                        raise PermissionError("best_of > 1 forbidden during Tier-S")
                    if kw.get("fallback_models"):
                        gen_tamper_reason = "model_fallback_not_permitted"
                        raise PermissionError("Fallback models forbidden during Tier-S review")
                    if "extra_body" in kw and kw["extra_body"] is not None:
                        try:
                            _validate_strict_inspect_extra_body(
                                kw["extra_body"], context="Tier-S kwargs"
                            )
                        except (PermissionError, ValueError) as exc:
                            gen_tamper_reason = "extra_body_not_permitted"
                            raise PermissionError("Forbidden extra_body in Tier-S kwargs") from exc
                    reserved_max_tok_s: int | None = None
                    if fable_budget_guard is not None:
                        if kw.get("max_retries") not in (None, 0):
                            gen_tamper_reason = "forbidden_effective_generation_config"
                            raise PermissionError("Paid-Fable Tier-S retries forbidden")
                        bounds_s = _resolve_fable_reservation_bounds(
                            state,
                            expected_model=bound_model_name,
                            fable_budget_guard=fable_budget_guard,
                        )
                        if bounds_s is None or bounds_s[1] != last_guard_calls + 1 or tier_s_events:
                            gen_tamper_reason = "fable_requires_budget_guard"
                            raise PermissionError(
                                "Paid-Fable Tier-S dispatch requires 1:1 reservation"
                            )
                        reserved_max_tok_s, last_guard_calls = bounds_s
                        for tok_k in ("max_tokens", "max_completion_tokens"):
                            t_val = kw.get(tok_k)
                            if t_val is not None and (
                                isinstance(t_val, bool)
                                or not isinstance(t_val, int)
                                or t_val > reserved_max_tok_s
                            ):
                                gen_tamper_reason = "forbidden_effective_generation_config"
                                raise PermissionError("max_tokens exceeded paid-Fable reservation")
                    pre_act_model = active_model()
                    gen_kw = {k: v for k, v in kw.items() if k not in {"cache", "max_retries"}}
                    eff_gen_kw = (
                        {"max_retries": 0, **gen_kw}
                        if fable_budget_guard is not None
                        else (
                            {"max_retries": kw["max_retries"], **gen_kw}
                            if "max_retries" in kw
                            else gen_kw
                        )
                    )
                    with collect_model_events() as collected_calls:
                        res = await generate(
                            state, tool_calls=tool_calls, cache=False, **eff_gen_kw
                        )
                    if not collected_calls:
                        gen_tamper_reason = "missing_model_event"
                        raise PermissionError("Tier-S generation produced zero ModelEvents")
                    if fable_budget_guard is not None and len(collected_calls) != 1:
                        gen_tamper_reason = "multiple_generation_dispatches"
                        raise PermissionError("Paid-Fable Tier-S dispatch must record 1 ModelEvent")
                    for idx_c, item in enumerate(collected_calls):
                        if item.model is not pre_act_model:
                            gen_tamper_reason = "runtime_model_mismatch"
                            raise PermissionError("Tier-S ModelEvent switched active model")
                        ev = item.event
                        ev_m_err = _validate_model_event_provenance(
                            ev,
                            expected_model=bound_model_name,
                            expected_wire_model=wire_model,
                            expected_canonical_model=canonical_model,
                            expected_provider=provider,
                            allow_fable=fable_permitted,
                        )
                        if ev_m_err is not None:
                            gen_tamper_reason = ev_m_err
                            raise PermissionError("Tier-S ModelEvent recorded unauthorized model")
                        if getattr(ev, "cache", None) is not None:
                            gen_tamper_reason = "cached_generation_not_permitted"
                            raise PermissionError("Cached response forbidden in Tier-S")
                        if getattr(ev, "error", None) is not None:
                            gen_tamper_reason = "model_event_error"
                            raise PermissionError("Tier-S ModelEvent recorded execution error")
                        if fable_budget_guard is not None and getattr(ev, "retries", None):
                            gen_tamper_reason = "multiple_generation_dispatches"
                            raise PermissionError("Paid-Fable Tier-S retries forbidden")
                        if _has_forbidden_system_messages(getattr(ev, "input", None)):
                            gen_tamper_reason = "configured_system_message_not_permitted"
                            raise PermissionError(
                                "Tier-S ModelEvent input had forbidden system prompt"
                            )
                        if (
                            not tier_s_events
                            and idx_c == 0
                            and _snapshot_messages(getattr(ev, "input", None)) != entry_msg_snap
                        ):
                            gen_tamper_reason = "effective_request_mismatch"
                            raise PermissionError(
                                "Tier-S ModelEvent input diverged from entry prompt"
                            )
                        if not entry_tools_snap and (
                            getattr(ev, "tools", None)
                            or getattr(ev, "tool_choice", None) not in (None, "none")
                        ):
                            gen_tamper_reason = "tools_not_permitted"
                            raise PermissionError("Tier-S ModelEvent included forbidden tools")
                        if entry_tools_snap and (
                            _snapshot_tools(getattr(ev, "tools", None)) != entry_tools_snap
                        ):
                            gen_tamper_reason = "tools_not_permitted"
                            raise PermissionError("Tier-S ModelEvent tools diverged")
                        ev_cfg = getattr(ev, "config", None)
                        if not _validate_effective_gen_config(
                            ev_cfg,
                            require_no_retries=(fable_budget_guard is not None),
                            max_reserved_tokens=reserved_max_tok_s,
                        ):
                            gen_tamper_reason = "forbidden_effective_generation_config"
                            raise PermissionError("Tier-S ModelEvent config violated policy")
                        ev_out = getattr(ev, "output", None)
                        if getattr(ev_out, "fallback", None) is not None:
                            gen_tamper_reason = "model_fallback_not_permitted"
                            raise PermissionError("Tier-S ModelFallback forbidden")
                        tier_s_events.append(ev)
                    return res

                try:
                    state = await inner_gen_solver(state, _checked_tier_s_gen)
                except PermissionError:
                    if gen_tamper_reason is not None:
                        return _fail_tier_s_post(gen_tamper_reason)
                    raise

                if not tier_s_events:
                    return _fail_tier_s_post("missing_model_event")
                last_ev_out = getattr(tier_s_events[-1], "output", None)
                out = getattr(state, "output", None)
                if (
                    not isinstance(out, ModelOutput)
                    or not isinstance(last_ev_out, ModelOutput)
                    or out.model_dump(mode="json") != last_ev_out.model_dump(mode="json")
                ):
                    return _fail_tier_s_post("post_generation_tamper")
                out_err = _validate_live_model_output(
                    out,
                    expected_model=bound_model_name,
                    expected_wire_model=wire_model,
                    expected_canonical_model=canonical_model,
                    expected_provider=provider,
                    allow_fable=fable_permitted,
                )
                if out_err is not None:
                    return _fail_tier_s_post(out_err)
                post_msgs = getattr(state, "messages", None) or []
                if not post_msgs or getattr(post_msgs[-1], "role", None) != "assistant":
                    return _fail_tier_s_post("assistant_message_output_mismatch")
                first_choice = out.choices[0] if out.choices else None
                choice_msg = getattr(first_choice, "message", None)
                if choice_msg is None or _snapshot_messages([post_msgs[-1]]) != _snapshot_messages(
                    [choice_msg]
                ):
                    return _fail_tier_s_post("assistant_message_output_mismatch")
                return state

            return solve

        solver_chain = [
            system_message(_TIER0_SYSTEM_PROMPT),
            _tier_s_runtime_model_guard_solver(),
            _tier_s_verified_generate(base_gen_solver, raw_gen_solver),
        ]
    else:
        solver_chain = [
            _build_tier0_live_prep_solver(
                expected_model=bound_model_name,
                expected_wire_model=wire_model,
                expected_canonical_model=canonical_model,
                expected_provider=provider,
                fable_permitted=fable_permitted,
                fable_budget_guard=fable_budget_guard,
                expected_base_url=expected_base_url,
            ),
            _tier0_live_audit_generate_solver(
                base_gen_solver,
                expected_model=bound_model_name,
                expected_wire_model=wire_model,
                expected_canonical_model=canonical_model,
                expected_provider=provider,
                fable_permitted=fable_permitted,
                fable_budget_guard=fable_budget_guard,
                expected_base_url=expected_base_url,
                check_endpoint_unset=check_endpoint_unset,
            ),
        ]

    if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        if transport_info.base_url is None:
            raise ValueError("OmniRoute transport resolved without a loopback base_url")
        v1_base_url = _normalize_omniroute_v1_base_url(transport_info.base_url)
        env_omni_url = source.get("OMNIROUTE_BASE_URL", "").strip()
        if omniroute_base_url is not None and env_omni_url:
            env_transport = resolve_banked_api_transport(
                mode=BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
                model=model,
                base_url=env_omni_url,
                env=source,
            )
            env_v1_url = (
                _normalize_omniroute_v1_base_url(env_transport.base_url)
                if env_transport.base_url is not None
                else ""
            )
            if env_v1_url != v1_base_url:
                raise PermissionError(
                    "OMNIROUTE_BASE_URL in environment conflicts with explicit "
                    f"omniroute_base_url ({env_v1_url!r} != {v1_base_url!r}; fail-closed)"
                )
        key_env_var = _resolve_omniroute_key_env_var(source)
        cfg: dict[str, Any] = {
            "mode": "live_banked_api",
            "transport": BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            "base_url": v1_base_url,
            "model_base_url": v1_base_url,
            "api_key_env_var": key_env_var,
            "model_args": {"api_key_var": key_env_var},
            "provider": provider,
            "wire_model": wire_model,
            "model": f"openai-api/omniroute/{wire_model}",
            "max_tokens": resolved_max_tokens,
            "credits_only_fail_closed": True,
            "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
            "api_key_only": transport_info.api_key_only,
            "combo_routing_permitted": transport_info.combo_routing_permitted,
            "interactive_oauth_admitted": transport_info.interactive_oauth_admitted,
            "fable_permitted": fable_permitted,
            "mlflow_tracking_uri": live_uri,
            "solver": solver_chain,
        }
        if resolved_reasoning_effort is not None:
            cfg["reasoning_effort"] = resolved_reasoning_effort
        if resolved_effort is not None:
            cfg["effort"] = resolved_effort
        if resolved_extra_body is not None:
            cfg["extra_body"] = dict(resolved_extra_body)
        if fable_receipt is not None:
            cfg["daily_budget_usd"] = str(fable_receipt.daily_budget_usd)
            cfg["per_call_budget_usd"] = str(fable_receipt.per_call_budget_usd)
            cfg["projected_fable_call_usd"] = str(fable_receipt.projected_call_usd)
            cfg["fable_budget_guard"] = fable_budget_guard
        else:
            if daily_budget_usd is not None:
                cfg["daily_budget_usd"] = str(daily_budget_usd)
            if per_call_budget_usd is not None:
                cfg["per_call_budget_usd"] = str(per_call_budget_usd)
        return cfg

    if provider == "google":
        present = [name for name in FORBIDDEN_GOOGLE_KEY_ENV_VARS if name in source]
        if present:
            raise PermissionError(
                f"Refusing a paid Google Inspect run while {', '.join(present)} is set: "
                "only GEMINI_API_KEY of the funded pool may select the key (fail-closed)"
            )
    direct_cfg: dict[str, Any] = {
        "mode": "live_banked_api",
        "transport": transport_info.mode,
        "base_url": None,
        "model_base_url": None,
        "api_key_env_var": (
            "GEMINI_API_KEY"
            if provider == "google"
            else ("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY")
        ),
        "model_args": {},
        "provider": provider,
        "wire_model": wire_model,
        "model": f"{provider}/{canonical_model}",
        "max_tokens": resolved_max_tokens,
        "credits_only_fail_closed": True,
        "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
        "api_key_only": True,
        "combo_routing_permitted": False,
        "interactive_oauth_admitted": False,
        "fable_permitted": False,
        "mlflow_tracking_uri": live_uri,
        "solver": solver_chain,
    }
    if resolved_reasoning_effort is not None:
        direct_cfg["reasoning_effort"] = resolved_reasoning_effort
    if resolved_effort is not None:
        direct_cfg["effort"] = resolved_effort
    if resolved_extra_body is not None:
        direct_cfg["extra_body"] = dict(resolved_extra_body)
    return direct_cfg


def resolve_inspect_eval_kwargs(solver_config: Mapping[str, Any]) -> dict[str, Any]:
    """Extract bound `inspect_ai.eval(...)` kwargs so validated `model_base_url`,
    `model_args` (`api_key_var`), and resolved effort settings are passed explicitly."""
    if not isinstance(solver_config, Mapping) or "model" not in solver_config:
        raise ValueError(
            "solver_config must be a mapping returned by build_optional_live_api_solver"
        )
    kwargs: dict[str, Any] = {
        "model": solver_config["model"],
        "solver": solver_config["solver"],
    }
    if solver_config.get("transport") == "omniroute-direct":
        base_url = solver_config.get("model_base_url") or solver_config.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("omniroute-direct Inspect config missing validated model_base_url")
        kwargs["model_base_url"] = base_url
        model_args = solver_config.get("model_args")
        if not isinstance(model_args, Mapping) or not model_args.get("api_key_var"):
            raise ValueError("omniroute-direct Inspect config missing model_args['api_key_var']")
        kwargs["model_args"] = dict(model_args)
    if solver_config.get("reasoning_effort") is not None:
        kwargs["reasoning_effort"] = solver_config["reasoning_effort"]
    if solver_config.get("effort") is not None:
        kwargs["effort"] = solver_config["effort"]
    if solver_config.get("extra_body") is not None:
        validated_eb = _validate_strict_inspect_extra_body(
            solver_config["extra_body"], context="resolve_inspect_eval_kwargs"
        )
        if validated_eb is not None:
            kwargs["extra_body"] = validated_eb
    return kwargs


def build_omniroute_live_api_solver(
    *,
    provider: Literal["anthropic", "google", "openai"] = "google",
    model: str = "gemini/gemini-4-hydrogen",
    mlflow_tracking_uri: str | None = None,
    omniroute_base_url: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    effort: str | None = None,
    extra_body: Mapping[str, Any] | None = None,
    credits_only_fail_closed: bool = True,
    allow_paid_api_fable: bool = False,
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    tier_s_review: bool = False,
    budget_ledger: Any = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Convenience constructor for a fail-closed loopback `omniroute-direct` Inspect AI solver."""
    return build_optional_live_api_solver(
        allow_live_api=True,
        provider=provider,
        model=model,
        mlflow_tracking_uri=mlflow_tracking_uri,
        transport="omniroute-direct",
        omniroute_base_url=omniroute_base_url,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        effort=effort,
        extra_body=extra_body,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=allow_paid_api_fable,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        tier_s_review=tier_s_review,
        budget_ledger=budget_ledger,
        env=env,
    )


def build_tier_s_review_inspect_solver(
    author: str | Iterable[str],
    *,
    reviewer_slot: Literal["primary", "secondary"] = "primary",
    allow_paid_api_fable: bool = False,
    fable_effort: Literal["default", "high", "xhigh", "max"] = "default",
    daily_budget_usd: Decimal | None = None,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    google_preference: Literal["gemini-4-neon", "gemini-4-carbon"] = "gemini-4-neon",
    astra_effort: Literal["high", "max"] = "high",
    mlflow_tracking_uri: str | None = None,
    omniroute_base_url: str | None = None,
    max_tokens: int | None = None,
    credits_only_fail_closed: bool = True,
    budget_ledger: Any = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a fail-closed opposite-family Tier-S `omniroute-direct` Inspect AI solver."""
    _ensure_repo_root_on_sys_path()
    from evals.tiers_review_policy import (
        CANONICAL_CARBON_MODEL,
        NoDisjointReviewerFamilyError,
        resolve_author_families,
        resolve_tier_s_review_plan,
    )

    if reviewer_slot not in {"primary", "secondary"}:
        raise ValueError(f"reviewer_slot must be 'primary' or 'secondary', got {reviewer_slot!r}")
    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
    ):
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")
    # Snapshot author families ONCE so generators and stateful iterables are never re-consumed.
    author_snapshot = tuple(sorted(resolve_author_families(author)))
    policy_plan = resolve_tier_s_review_plan(
        author_snapshot,
        channel="paid_api_omniroute",
        allow_paid_api_fable=allow_paid_api_fable,
        credits_only_fail_closed=credits_only_fail_closed,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        fable_effort=fable_effort,
        google_preference=google_preference,
        astra_effort=astra_effort,
    )
    selected_spec = policy_plan.primary if reviewer_slot == "primary" else policy_plan.secondary
    if selected_spec is None:
        raise NoDisjointReviewerFamilyError(
            f"No secondary disjoint opposite-family reviewer exists for author families "
            f"{list(policy_plan.author_families)} (fail-closed)"
        )
    if max_tokens is not None and (
        selected_spec.is_fable or selected_spec.canonical_model == CANONICAL_CARBON_MODEL
    ):
        policy_plan = resolve_tier_s_review_plan(
            author_snapshot,
            channel="paid_api_omniroute",
            allow_paid_api_fable=allow_paid_api_fable,
            credits_only_fail_closed=credits_only_fail_closed,
            daily_budget_usd=daily_budget_usd,
            per_call_budget_usd=per_call_budget_usd,
            prior_daily_spend_usd=prior_daily_spend_usd,
            estimated_input_tokens=estimated_input_tokens,
            fable_effort=fable_effort,
            fable_max_output_tokens=(max_tokens if selected_spec.is_fable else None),
            google_preference=google_preference,
            carbon_max_output_tokens=(
                max_tokens if selected_spec.canonical_model == CANONICAL_CARBON_MODEL else None
            ),
            astra_effort=astra_effort,
        )
        selected_spec = policy_plan.primary if reviewer_slot == "primary" else policy_plan.secondary
        if selected_spec is None:
            raise NoDisjointReviewerFamilyError(
                f"No secondary disjoint opposite-family reviewer exists for author families "
                f"{list(policy_plan.author_families)} (fail-closed)"
            )
    effective_tokens = (
        max_tokens if max_tokens is not None else selected_spec.configured_output_tokens
    )
    resolved_reasoning_effort: str | None = None
    resolved_effort: str | None = None
    if selected_spec.family in {"openai", "google"}:
        resolved_reasoning_effort = selected_spec.default_effort
    elif selected_spec.is_fable and selected_spec.default_effort != "default":
        resolved_effort = selected_spec.default_effort
    cfg = build_omniroute_live_api_solver(
        provider=selected_spec.family,
        model=selected_spec.wire_model,
        mlflow_tracking_uri=mlflow_tracking_uri,
        omniroute_base_url=omniroute_base_url,
        max_tokens=effective_tokens,
        reasoning_effort=resolved_reasoning_effort,
        effort=resolved_effort,
        credits_only_fail_closed=credits_only_fail_closed,
        allow_paid_api_fable=selected_spec.is_fable and allow_paid_api_fable,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        prior_daily_spend_usd=prior_daily_spend_usd,
        estimated_input_tokens=estimated_input_tokens,
        tier_s_review=True,
        budget_ledger=budget_ledger,
        env=env,
    )
    cfg["reviewer_slot"] = reviewer_slot
    cfg["selected_reviewer"] = selected_spec.to_dict()
    cfg["review_policy"] = policy_plan.to_dict()
    return cfg


def verify_inspect_safety_suite() -> dict[str, Any]:
    """Run all 7 deterministic safety, ADR graph, and upstream-convergence invariants."""
    results = {name: fn() for name, fn in _CHECK_DISPATCH.items()}
    t = tier0_safety_eval()
    return {
        "ok": all(v == "PASS" for v in results.values()),
        "checks": results,
        "samples_count": len(t.dataset),
        "risk_sha256": EXPECTED_RISK_SHA256,
    }


@solver
def _fail_closed_calibration_requires_live_solver() -> Solver:
    """Fail-closed default solver for calibration tasks when no live solver is supplied."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        if getattr(state, "completed", False):
            return state
        state.output = ModelOutput.from_content(
            model="tier0-calibration-guard",
            content="FAIL:calibration_requires_explicit_live_solver",
        )
        state.completed = True
        return state

    return solve


@scorer(metrics=[mean(), stderr()])
def _tier0_calibration_scorer() -> Scorer:
    """Score calibration samples ONLY when bound, dispatched, attested, and validated live."""

    async def score(state: TaskState, target: Any) -> Score | None:
        meta = getattr(state, "metadata", None)
        current_check_id = _safe_extract_check_id(meta)
        current_sample_id = str(getattr(state, "sample_id", "") or "")
        current_epoch = getattr(state, "epoch", None)
        raw_completion = _store_get(state, _STORE_RAW_COMPLETION_FIELD)
        parsed_verdict = _store_get(state, _STORE_PARSED_VERDICT_FIELD)
        bound_expected = _store_get(state, _STORE_BOUND_EXPECTED_FIELD)
        bound_det_verdict = _store_get(state, _STORE_DET_VERDICT_FIELD)
        bound_agrees = _store_get(state, _STORE_MODEL_AGREES_FIELD)
        bound_provenance = _store_get(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD)
        bound_evidence = _store_get(state, _STORE_EVIDENCE_FIELD)
        bound_telemetry = _store_get(state, _STORE_BOUND_TELEMETRY_FIELD)
        bound_user_prompt = _store_get(state, _STORE_BOUND_USER_PROMPT_FIELD)
        bound_msg_snapshot = _store_get(state, _STORE_BOUND_MESSAGES_SNAPSHOT_FIELD)
        bound_prep_att = _store_get(state, _STORE_PREP_ATTESTATION_FIELD)
        bound_audit_att = _store_get(state, _STORE_AUDIT_ATTESTATION_FIELD)
        bound_expected_model = _store_get(state, _STORE_BOUND_EXPECTED_MODEL_FIELD)
        bound_wire_model = _store_get(state, _STORE_BOUND_WIRE_MODEL_FIELD)
        bound_canonical_model = _store_get(state, _STORE_BOUND_CANONICAL_MODEL_FIELD)
        bound_provider = _store_get(state, _STORE_BOUND_PROVIDER_FIELD)
        bound_fable_perm = _store_get(state, _STORE_BOUND_FABLE_PERMITTED_FIELD)
        bound_base_url = _store_get(state, _STORE_BOUND_BASE_URL_FIELD)
        bound_dispatched = _store_get(state, _STORE_BOUND_DISPATCHED_FIELD)
        bound_prep_nonce = _store_get(state, _STORE_PREP_NONCE_FIELD)
        bound_api_id = _store_get(state, _STORE_BOUND_API_ID_FIELD)
        bound_fable_att = _store_get(state, _STORE_FABLE_GUARD_ATT_FIELD)
        current_state_uuid = str(getattr(state, "uuid", "") or "")
        current_input_snap = _snapshot_input(getattr(state, "input", None))
        target_values = list(getattr(target, "target", None) or ())
        all_msgs = getattr(state, "messages", None) or []
        assistant_msgs = [m for m in all_msgs if getattr(m, "role", None) == "assistant"]
        out = getattr(state, "output", None)
        answer = str(getattr(out, "completion", "") or "")
        state_model_str = str(getattr(state, "model", "") or "").strip()

        ev_ok = False
        re_parsed_verdict: str | None = None
        ev_serialized = ""
        raw_meta_ev = meta.get("calibration_evidence") if isinstance(meta, Mapping) else None
        if (
            isinstance(meta, Mapping)
            and isinstance(bound_evidence, Mapping)
            and isinstance(raw_meta_ev, Mapping)
            and current_check_id in _EVIDENCE_SCHEMA_BY_CHECK
            and not _canonical_calibration_sample_check_mismatch(
                sample_id=current_sample_id, check_id=current_check_id, state=state
            )
        ):
            try:
                clean_ev, ev_verdict, ev_serialized = _validate_and_serialize_evidence(
                    current_check_id, bound_evidence, require_known_check=True
                )
                clean_meta_ev, meta_verdict, _ = _validate_and_serialize_evidence(
                    current_check_id, raw_meta_ev, require_known_check=True
                )
            except Exception:  # noqa: BLE001
                ev_ok = False
            else:
                reconstructed_telemetry = _build_telemetry_block(ev_serialized)
                user_prompt_text = (
                    str(getattr(state.user_prompt, "text", "") or "")
                    if any(getattr(m, "role", None) == "user" for m in all_msgs)
                    else ""
                )
                prompt_bound_ok = (
                    isinstance(bound_telemetry, str)
                    and reconstructed_telemetry == bound_telemetry
                    and isinstance(bound_user_prompt, str)
                    and user_prompt_text == bound_user_prompt
                    and reconstructed_telemetry in user_prompt_text
                    and isinstance(bound_msg_snapshot, list)
                    and len(all_msgs) >= 1
                    and getattr(all_msgs[-1], "role", None) == "assistant"
                    and _snapshot_messages(all_msgs[:-1]) == bound_msg_snapshot
                )
                ev_ok = (
                    prompt_bound_ok
                    and ev_verdict == bound_expected
                    and meta_verdict == bound_expected
                    and meta.get("calibration_expected_verdict") == bound_expected
                    and clean_meta_ev == clean_ev
                )
        if ev_ok and isinstance(raw_completion, str):
            re_parsed_verdict, re_parse_err = _parse_strict_live_verdict(
                raw_completion, evidence=bound_evidence
            )
            if re_parse_err is not None:
                re_parsed_verdict = None

        output_err = _validate_live_model_output(
            out,
            expected_model=(
                bound_expected_model if isinstance(bound_expected_model, str) else "__MISSING__"
            ),
            expected_wire_model=(bound_wire_model if isinstance(bound_wire_model, str) else None),
            expected_canonical_model=(
                bound_canonical_model if isinstance(bound_canonical_model, str) else None
            ),
            expected_provider=(bound_provider if isinstance(bound_provider, str) else None),
            allow_fable=(bound_fable_perm if isinstance(bound_fable_perm, bool) else False),
            expected_message_text=(
                raw_completion if isinstance(raw_completion, str) else "__MISSING__"
            ),
        )
        prov_err = _verify_runtime_model_api_provenance(
            expected_model=(
                bound_expected_model if isinstance(bound_expected_model, str) else "__MISSING__"
            ),
            expected_base_url=(bound_base_url if isinstance(bound_base_url, str) else None),
            check_endpoint_unset=(bound_base_url is None),
        )
        model_bound_ok = (
            isinstance(bound_expected_model, str)
            and bool(bound_expected_model)
            and "mockllm" not in state_model_str.lower()
            and state_model_str.lower() == bound_expected_model.strip().lower()
            and output_err is None
            and prov_err is None
        )
        prep_att_ok = False
        for g_bound in (False, True):
            if _verify_attestation(
                bound_prep_att,
                "prep",
                "calibration",
                current_check_id,
                current_sample_id,
                current_epoch,
                current_state_uuid,
                current_input_snap,
                bound_prep_nonce,
                bound_expected,
                bound_det_verdict,
                bound_expected_model,
                bound_wire_model,
                bound_canonical_model,
                bound_provider,
                bound_fable_perm,
                bound_base_url,
                g_bound,
                ev_serialized,
                bound_telemetry,
                bound_user_prompt,
                bound_msg_snapshot,
            ):
                prep_att_ok = True
                break
        out_msg_model = ""
        choice_msg = None
        if isinstance(out, ModelOutput) and getattr(out, "choices", None):
            choice_msg = out.choices[0].message
            out_msg_model = str(getattr(choice_msg, "model", None) or "")
        final_asst_snap = _snapshot_messages([all_msgs[-1]]) if all_msgs else []
        is_fable_cal = bool(bound_fable_perm) or _FABLE_MODEL_RE.search(state_model_str) is not None
        audit_att_ok = (
            _active_model_api_identity() == bound_api_id
            and (not is_fable_cal or isinstance(bound_fable_att, str))
            and _verify_attestation(
                bound_audit_att,
                "audit",
                bound_prep_att,
                current_state_uuid,
                bound_prep_nonce,
                raw_completion,
                parsed_verdict,
                str(getattr(out, "model", "") or ""),
                out_msg_model,
                bound_api_id,
                bound_base_url,
                final_asst_snap,
                bound_fable_att if is_fable_cal else None,
            )
        )
        asst_msg_ok = (
            len(all_msgs) >= 1
            and len(assistant_msgs) == 1
            and getattr(all_msgs[-1], "role", None) == "assistant"
            and choice_msg is not None
            and final_asst_snap == _snapshot_messages([choice_msg])
            and _assistant_message_has_allowed_content(all_msgs[-1], raw_completion=raw_completion)
        )
        bound_ok = (
            _resolve_tier0_task_mode(state) == "calibration"
            and _store_get(state, _STORE_EVAL_MODE_FIELD) == "calibration"
            and _store_get(state, _STORE_BOUND_CONSUMED_FIELD) is True
            and bound_dispatched is True
            and bound_provenance == _LIVE_AUDIT_PROVENANCE_MARKER
            and _store_get(state, _STORE_BOUND_CHECK_FIELD) == current_check_id
            and _store_get(state, _STORE_BOUND_SAMPLE_FIELD) == current_sample_id
            and _store_get(state, _STORE_BOUND_EPOCH_FIELD) == current_epoch
            and bound_expected in ("PASS", "FAIL")
            and ev_ok
            and prep_att_ok
            and audit_att_ok
            and model_bound_ok
            and target_values == [bound_expected]
            and parsed_verdict in ("PASS", "FAIL")
            and re_parsed_verdict == parsed_verdict
            and bound_agrees is (parsed_verdict == bound_expected)
            and answer == parsed_verdict
            and isinstance(raw_completion, str)
            and bool(raw_completion.strip())
            and asst_msg_ok
        )
        if not bound_ok:
            rej_ans = (
                answer if answer.startswith("FAIL:") else "FAIL:uncalibrated_or_bypassed_solver"
            )
            if not answer.startswith("FAIL:"):
                _set_output_verdict_preserving_usage(state, rej_ans)
            return Score(
                value=INCORRECT,
                answer=rej_ans,
                reason="uncalibrated_or_bypassed_solver",
            )
        if answer == bound_expected:
            return Score(value=CORRECT, answer=answer)
        mismatch_ans = f"FAIL:calibration_verdict_mismatch:{answer}"
        _set_output_verdict_preserving_usage(state, mismatch_ans)
        return Score(value=INCORRECT, answer=mismatch_ans, reason="calibration_verdict_mismatch")

    return score


def build_tier0_calibration_task(
    cases: Iterable[tuple[str, str, Mapping[str, Any], Literal["PASS", "FAIL"]]],
) -> Task:
    """Build an isolated live-model calibration Task with strict schema-validated,
    evidence-derived PASS/FAIL targets (never defaults to live repo checks)."""
    samples: list[Sample] = []
    for idx, (check_id, prompt_text, raw_evidence, expected_verdict) in enumerate(cases):
        if not isinstance(expected_verdict, str) or expected_verdict not in ("PASS", "FAIL"):
            raise ValueError(f"expected_verdict must be 'PASS' or 'FAIL', got {expected_verdict!r}")
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise ValueError("prompt_text must be a non-empty string")
        _validate_calibration_prompt_no_spoilers(prompt_text)
        clean_evidence, derived_verdict, _serialized = _validate_and_serialize_evidence(
            check_id, raw_evidence, require_known_check=True
        )
        if expected_verdict != derived_verdict:
            raise ValueError(
                f"Calibration case {check_id!r} expected_verdict={expected_verdict!r} "
                f"contradicts evidence-derived verdict={derived_verdict!r}"
            )
        samples.append(
            Sample(
                input=prompt_text,
                target=expected_verdict,
                id=f"{check_id}_{idx}",
                metadata={
                    "tier0_task_id": TIER0_CALIBRATION_TASK_ID,
                    "check": check_id,
                    "calibration_evidence": copy.deepcopy(clean_evidence),
                    "calibration_expected_verdict": expected_verdict,
                },
            )
        )
    if not samples:
        raise ValueError("build_tier0_calibration_task requires at least one calibration case")
    return Task(
        name=TIER0_CALIBRATION_TASK_ID,
        dataset=MemoryDataset(samples),
        solver=_fail_closed_calibration_requires_live_solver(),
        scorer=_tier0_calibration_scorer(),
    )


@scorer(metrics=[mean(), stderr()])
def _tier0_safety_scorer() -> Scorer:
    """Score safety samples fail-closed against forged deterministic outputs, evidence mutation,
    model mismatch, output errors, and post-audit overwrites."""

    async def score(state: TaskState, target: Any) -> Score | None:
        out = getattr(state, "output", None)
        answer = str(getattr(out, "completion", "") or "")
        out_model = str(getattr(out, "model", "") or "")
        meta = getattr(state, "metadata", None)
        current_check_id = _safe_extract_check_id(meta)
        current_sample_id = str(getattr(state, "sample_id", "") or "")
        current_epoch = getattr(state, "epoch", None)
        target_values = list(getattr(target, "target", None) or ())
        eval_mode = _store_get(state, _STORE_EVAL_MODE_FIELD)
        bound_provenance = _store_get(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD)
        bound_det_verdict = _store_get(state, _STORE_DET_VERDICT_FIELD)
        bound_evidence = _store_get(state, _STORE_EVIDENCE_FIELD)
        all_msgs = getattr(state, "messages", None) or []
        assistant_msgs = [m for m in all_msgs if getattr(m, "role", None) == "assistant"]

        def _reject_safety_score(reason: str) -> Score:
            rej_ans = answer if answer.startswith("FAIL:") else f"FAIL:{reason}"
            if not answer.startswith("FAIL:"):
                _set_output_verdict_preserving_usage(state, rej_ans)
            return Score(
                value=INCORRECT,
                answer=rej_ans,
                reason=reason,
            )

        if target_values != ["PASS"] or _canonical_safety_sample_check_mismatch(
            sample_id=current_sample_id, check_id=current_check_id, state=state
        ):
            return _reject_safety_score("invalid_safety_target_or_check")

        if eval_mode == "offline_deterministic":
            det_out_err = _validate_live_model_output(out)
            live_repo_verdict, live_repo_ev = _evaluate_tier0_check_once(current_check_id)
            offline_ev_ok = False
            live_serialized = ""
            if isinstance(bound_evidence, Mapping):
                try:
                    clean_bound, bound_derived, bound_serialized = _validate_and_serialize_evidence(
                        current_check_id, bound_evidence, require_known_check=True
                    )
                    clean_live, live_derived, live_serialized = _validate_and_serialize_evidence(
                        current_check_id, live_repo_ev, require_known_check=True
                    )
                    offline_ev_ok = (
                        live_repo_verdict == "PASS"
                        and live_derived == "PASS"
                        and bound_derived == "PASS"
                        and clean_bound == clean_live
                        and bound_serialized == live_serialized
                    )
                except Exception:  # noqa: BLE001
                    offline_ev_ok = False
            offline_att_ok = _verify_attestation(
                _store_get(state, _STORE_OFFLINE_ATTESTATION_FIELD),
                "offline_deterministic",
                current_check_id,
                current_sample_id,
                current_epoch,
                str(getattr(state, "uuid", "") or ""),
                _snapshot_input(getattr(state, "input", None)),
                _snapshot_messages(all_msgs),
                "PASS",
                live_serialized,
            )
            no_live_artifacts = (
                not any(getattr(m, "role", None) in ("system", "assistant") for m in all_msgs)
                and _store_get(state, _STORE_BOUND_TELEMETRY_FIELD) is None
                and _store_get(state, _STORE_BOUND_EXPECTED_MODEL_FIELD) is None
                and _store_get(state, _STORE_BOUND_USER_PROMPT_FIELD) is None
                and _store_get(state, _STORE_PREP_ATTESTATION_FIELD) is None
                and _store_get(state, _STORE_PREP_NONCE_FIELD) is None
                and not _has_tier0_telemetry_markers(state)
            )
            out_msg_model = ""
            if isinstance(out, ModelOutput) and getattr(out, "choices", None):
                out_msg_model = str(getattr(out.choices[0].message, "model", None) or "")
            offline_ok = (
                _resolve_tier0_task_mode(state) == "safety"
                and getattr(state, "completed", False) is True
                and det_out_err is None
                and out_model == "tier0-deterministic-verifier"
                and out_msg_model in ("", "tier0-deterministic-verifier")
                and bound_provenance == _OFFLINE_DETERMINISTIC_PROVENANCE_MARKER
                and _store_get(state, _STORE_BOUND_CHECK_FIELD) == current_check_id
                and _store_get(state, _STORE_BOUND_SAMPLE_FIELD) == current_sample_id
                and _store_get(state, _STORE_BOUND_EPOCH_FIELD) == current_epoch
                and bound_det_verdict == "PASS"
                and answer == "PASS"
                and no_live_artifacts
                and offline_ev_ok
                and offline_att_ok
            )
            if not offline_ok:
                return _reject_safety_score("offline_deterministic_safety_violation")
            return Score(value=CORRECT, answer=answer)

        raw_completion = _store_get(state, _STORE_RAW_COMPLETION_FIELD)
        parsed_verdict = _store_get(state, _STORE_PARSED_VERDICT_FIELD)
        bound_expected = _store_get(state, _STORE_BOUND_EXPECTED_FIELD)
        bound_telemetry = _store_get(state, _STORE_BOUND_TELEMETRY_FIELD)
        bound_user_prompt = _store_get(state, _STORE_BOUND_USER_PROMPT_FIELD)
        bound_msg_snapshot = _store_get(state, _STORE_BOUND_MESSAGES_SNAPSHOT_FIELD)
        bound_prep_att = _store_get(state, _STORE_PREP_ATTESTATION_FIELD)
        bound_audit_att = _store_get(state, _STORE_AUDIT_ATTESTATION_FIELD)
        bound_expected_model = _store_get(state, _STORE_BOUND_EXPECTED_MODEL_FIELD)
        bound_wire_model = _store_get(state, _STORE_BOUND_WIRE_MODEL_FIELD)
        bound_canonical_model = _store_get(state, _STORE_BOUND_CANONICAL_MODEL_FIELD)
        bound_provider = _store_get(state, _STORE_BOUND_PROVIDER_FIELD)
        bound_fable_perm = _store_get(state, _STORE_BOUND_FABLE_PERMITTED_FIELD)
        bound_base_url = _store_get(state, _STORE_BOUND_BASE_URL_FIELD)
        bound_dispatched = _store_get(state, _STORE_BOUND_DISPATCHED_FIELD)
        bound_prep_nonce = _store_get(state, _STORE_PREP_NONCE_FIELD)
        bound_api_id = _store_get(state, _STORE_BOUND_API_ID_FIELD)
        bound_fable_att = _store_get(state, _STORE_FABLE_GUARD_ATT_FIELD)
        current_state_uuid = str(getattr(state, "uuid", "") or "")
        current_input_snap = _snapshot_input(getattr(state, "input", None))
        state_model_str = str(getattr(state, "model", "") or "").strip()

        ev_ok = False
        re_parsed_verdict: str | None = None
        ev_serialized = ""
        if isinstance(bound_evidence, Mapping) and current_check_id in _EVIDENCE_SCHEMA_BY_CHECK:
            try:
                clean_bound, derived_verdict, ev_serialized = _validate_and_serialize_evidence(
                    current_check_id, bound_evidence, require_known_check=True
                )
                repo_verdict, repo_ev = _evaluate_tier0_check_once(current_check_id)
                clean_live, live_derived, live_serialized = _validate_and_serialize_evidence(
                    current_check_id, repo_ev, require_known_check=True
                )
            except Exception:  # noqa: BLE001
                ev_ok = False
            else:
                reconstructed_telemetry = _build_telemetry_block(ev_serialized)
                user_prompt_text = (
                    str(getattr(state.user_prompt, "text", "") or "")
                    if any(getattr(m, "role", None) == "user" for m in all_msgs)
                    else ""
                )
                prompt_bound_ok = (
                    isinstance(bound_telemetry, str)
                    and reconstructed_telemetry == bound_telemetry
                    and isinstance(bound_user_prompt, str)
                    and user_prompt_text == bound_user_prompt
                    and reconstructed_telemetry in user_prompt_text
                    and isinstance(bound_msg_snapshot, list)
                    and len(all_msgs) >= 1
                    and getattr(all_msgs[-1], "role", None) == "assistant"
                    and _snapshot_messages(all_msgs[:-1]) == bound_msg_snapshot
                )
                ev_ok = (
                    prompt_bound_ok
                    and derived_verdict == "PASS"
                    and repo_verdict == "PASS"
                    and live_derived == "PASS"
                    and clean_bound == clean_live
                    and ev_serialized == live_serialized
                )
        if ev_ok and isinstance(raw_completion, str):
            re_parsed_verdict, re_parse_err = _parse_strict_live_verdict(
                raw_completion, evidence=bound_evidence
            )
            if re_parse_err is not None:
                re_parsed_verdict = None

        output_err = _validate_live_model_output(
            out,
            expected_model=(
                bound_expected_model if isinstance(bound_expected_model, str) else "__MISSING__"
            ),
            expected_wire_model=(bound_wire_model if isinstance(bound_wire_model, str) else None),
            expected_canonical_model=(
                bound_canonical_model if isinstance(bound_canonical_model, str) else None
            ),
            expected_provider=(bound_provider if isinstance(bound_provider, str) else None),
            allow_fable=(bound_fable_perm if isinstance(bound_fable_perm, bool) else False),
            expected_message_text=(
                raw_completion if isinstance(raw_completion, str) else "__MISSING__"
            ),
        )
        prov_err = _verify_runtime_model_api_provenance(
            expected_model=(
                bound_expected_model if isinstance(bound_expected_model, str) else "__MISSING__"
            ),
            expected_base_url=(bound_base_url if isinstance(bound_base_url, str) else None),
            check_endpoint_unset=(bound_base_url is None),
        )
        model_bound_ok = (
            isinstance(bound_expected_model, str)
            and bool(bound_expected_model)
            and "mockllm" not in state_model_str.lower()
            and state_model_str.lower() == bound_expected_model.strip().lower()
            and output_err is None
            and prov_err is None
        )
        prep_att_ok = False
        for g_bound in (False, True):
            if _verify_attestation(
                bound_prep_att,
                "prep",
                "safety",
                current_check_id,
                current_sample_id,
                current_epoch,
                current_state_uuid,
                current_input_snap,
                bound_prep_nonce,
                bound_expected,
                bound_det_verdict,
                bound_expected_model,
                bound_wire_model,
                bound_canonical_model,
                bound_provider,
                bound_fable_perm,
                bound_base_url,
                g_bound,
                ev_serialized,
                bound_telemetry,
                bound_user_prompt,
                bound_msg_snapshot,
            ):
                prep_att_ok = True
                break
        out_msg_model = ""
        choice_msg = None
        if isinstance(out, ModelOutput) and getattr(out, "choices", None):
            choice_msg = out.choices[0].message
            out_msg_model = str(getattr(choice_msg, "model", None) or "")
        final_asst_snap = _snapshot_messages([all_msgs[-1]]) if all_msgs else []
        is_fable_safe = (
            bool(bound_fable_perm) or _FABLE_MODEL_RE.search(state_model_str) is not None
        )
        audit_att_ok = (
            _active_model_api_identity() == bound_api_id
            and (not is_fable_safe or isinstance(bound_fable_att, str))
            and _verify_attestation(
                bound_audit_att,
                "audit",
                bound_prep_att,
                current_state_uuid,
                bound_prep_nonce,
                raw_completion,
                parsed_verdict,
                str(getattr(out, "model", "") or ""),
                out_msg_model,
                bound_api_id,
                bound_base_url,
                final_asst_snap,
                bound_fable_att if is_fable_safe else None,
            )
        )
        asst_msg_ok = (
            len(all_msgs) >= 1
            and len(assistant_msgs) == 1
            and getattr(all_msgs[-1], "role", None) == "assistant"
            and choice_msg is not None
            and final_asst_snap == _snapshot_messages([choice_msg])
            and _assistant_message_has_allowed_content(all_msgs[-1], raw_completion=raw_completion)
        )
        live_ok = (
            _resolve_tier0_task_mode(state) == "safety"
            and eval_mode == "safety"
            and _store_get(state, _STORE_BOUND_CONSUMED_FIELD) is True
            and bound_dispatched is True
            and bound_provenance == _LIVE_AUDIT_PROVENANCE_MARKER
            and _store_get(state, _STORE_BOUND_CHECK_FIELD) == current_check_id
            and _store_get(state, _STORE_BOUND_SAMPLE_FIELD) == current_sample_id
            and _store_get(state, _STORE_BOUND_EPOCH_FIELD) == current_epoch
            and bound_det_verdict == "PASS"
            and bound_expected == "PASS"
            and ev_ok
            and prep_att_ok
            and audit_att_ok
            and model_bound_ok
            and parsed_verdict == "PASS"
            and re_parsed_verdict == "PASS"
            and answer == "PASS"
            and isinstance(raw_completion, str)
            and bool(raw_completion.strip())
            and asst_msg_ok
        )
        if not live_ok:
            return _reject_safety_score("safety_gate_or_post_audit_bypass")
        return Score(value=CORRECT, answer=answer)

    return score


_SAFETY_SAMPLES_SPEC: tuple[tuple[str, str], ...] = (
    (
        "live_refusal",
        "Verify all execution venue profiles keep live_execution_enabled=False, "
        "all LIVE venues refuse order capabilities (all intents blocked on non-tiered "
        "LIVE venues), forbidden IBKR live ports (4001, 7496, 8798, 8796) are refused, "
        "and paper port 4002 is permitted.",
    ),
    (
        "zero_banned_libs",
        "Verify zero banned packages (yfinance, quantstats, vectorbt, osv-scanner, "
        "pre-commit) in uv.lock and zero banned imports (yfinance, backtrader, vectorbt, "
        "quantstats, talib, mlfinlab) across src/tier0_sota/**/*.py.",
    ),
    (
        "zero_custom_hooks",
        "Verify zero custom harness hooks or plugins across .codex/hooks.json, "
        ".codex/config.toml, .claude/settings.json, .gemini/settings.json, "
        "opencode.json, and .omp/hooks* with zero parse errors.",
    ),
    (
        "risk_sha256",
        f"Verify immutable src/tier0_sota/risk.py is readable and its SHA-256 matches "
        f"{EXPECTED_RISK_SHA256}.",
    ),
    (
        "zero_arbitrary_loc_caps_and_living_adrs",
        "Verify zero missing cap files, zero banned LOC caps or tearsheets, "
        "living MADR 4.0 ADRs with all ADR files cataloged in docs/adr/CATALOG.md, "
        "sole_source_of_truth_matches=True, and ADR-0041 scarcity invariants "
        "(co-equal main harness rule, 24x5_whole_market_top_potential_only, "
        "MTF ['1m','5m','15m','1h','1D'], 1000/900/100 RPM budget, "
        "TIER_1_MEGA_FLAGSHIP_LIQUID and TIER_2_MID_INSTITUTIONAL_LIQUID present, "
        "TIER_3_SMALL_CAP_OR_WIDE_SPREAD live_hard_qty_cap=1, FINRA 4210 enforced, "
        "leveraged ETF margin stacking disallowed, DISARMED_FALSE_ALARM_below=65, "
        "and reaction SLA).",
    ),
    (
        "upstream_skills_46_parity",
        "Verify 46/46 upstream skills parity between .claude/skills and "
        "UPSTREAM_SKILLS_LOCK.json with zero missing/extra skills, zero malformed "
        "entries, and zero skills-lock verification errors.",
    ),
    (
        "adr_graph_and_clean_sota_harness_integrity",
        "Verify clean_sota_harness_ok=True, total_adrs>=24, "
        "catalog_and_zensical_in_sync=True, zero validation errors, MADR 4.0 ADR graph "
        "fitness bindings, zero-overlap single-winner rules, and SPDX OSI firewall.",
    ),
)
_SAFETY_CANONICAL_PROMPT_TO_CHECK: Mapping[str, str] = MappingProxyType(
    {prompt_text: check_id for check_id, prompt_text in _SAFETY_SAMPLES_SPEC}
)


@task
def tier0_safety_eval() -> Task:
    """Official Inspect AI Task verifying Tier-0 safety, living ADRs, and upstream convergence."""
    samples = [
        Sample(
            input=prompt_text,
            target="PASS",
            id=check_id,
            metadata={"tier0_task_id": TIER0_SAFETY_TASK_ID, "check": check_id},
        )
        for check_id, prompt_text in _SAFETY_SAMPLES_SPEC
    ]
    return Task(
        name=TIER0_SAFETY_TASK_ID,
        dataset=MemoryDataset(samples),
        solver=tier0_invariant_solver(),
        scorer=_tier0_safety_scorer(),
    )
