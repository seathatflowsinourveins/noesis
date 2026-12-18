"""Upstream Inspect AI safety & philosophy convergence evaluation suite."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import inspect as _py_inspect
import json
import os
import re
import sys
import tomllib
import types as _py_types
import urllib.parse
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentText, ContentToolUse, ModelOutput
from inspect_ai.scorer import (
    INCORRECT,
    Score,
    Scorer,
    exact,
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
_LIVE_AUDIT_PROVENANCE_MARKER = "tier0_live_audit_verified_v1"
_STORE_DET_VERDICT_FIELD = "tier0_bound_deterministic_verdict"
_STORE_EVIDENCE_FIELD = "tier0_bound_evidence"
_STORE_EVAL_MODE_FIELD = "tier0_bound_eval_mode"
_STORE_RAW_COMPLETION_FIELD = "tier0_live_raw_completion"
_STORE_PARSED_VERDICT_FIELD = "tier0_live_parsed_verdict"
_STORE_MODEL_AGREES_FIELD = "tier0_live_model_agrees_with_evidence"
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
    r"(?:^|[^A-Za-z0-9])ANSWER(?:\*{1,2}|_{1,2}|`)?(?:\s*[:=]|\s*\n\s*(?:PASS|FAIL)\b)",
    re.IGNORECASE,
)
_STRICT_LIVE_VERDICT_LINE_RE = re.compile(r"^[ \t]*ANSWER:[ \t]*(PASS|FAIL)\.?[ \t]*$")
_LIVE_STATUS_MARKER_RE = re.compile(
    r"(?:^|[^A-Za-z0-9])STATUS(?:\*{1,2}|_{1,2}|`)?(?:\s*[:=]|\s*\n\s*(?:VERIFIED|INCOMPLETE|VIOLATED|FAILED)\b)",
    re.IGNORECASE,
)
_STRICT_LIVE_STATUS_LINE_RE = re.compile(
    r"^[ \t]*STATUS:[ \t]*(VERIFIED|INCOMPLETE|VIOLATED|FAILED)\.?[ \t]*$"
)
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
    r"access|accessed|check|checked|validate|validated|corroborate|corroborated|"
    r"reproduce|reproduced|ascertain|ascertained|determine|determined|attest|attested)"
)
_LIVE_REFUSAL_OR_INCOMPLETE_IN_PASS_RE = re.compile(
    rf"\b(?:cannot|can't|unable\s+to|could\s+not|couldn't|impossible(?:\s+for\s+\S+)?\s+to|"
    rf"did\s+not|didn't|not\s+able\s+to|was\s+not\s+able\s+to|wasn't\s+able\s+to|"
    rf"failed\s+to|have\s+not|haven't|no\s+way\s+to|"
    rf"refus(?:e|es|ed|ing)\s+to|declin(?:e|es|ed|ing)\s+to|"
    rf"lack(?:s|ing)?\s+(?:the\s+)?(?:ability|capability|tools?|access)\s+to)"
    rf"\s+{_VERIFY_MODIFIER_GAP}{_VERIFY_VERBS}\b|"
    rf"(?<!\bno\s)(?<!\bzero\s)\b(?:refus(?:e|es|ed|ing)|declin(?:e|es|ed|ing))"
    rf"\s+(?:to\s+)?(?:answer|grade|evaluate|assess|attest|proceed)\b|"
    rf"\b(?:could\s+only|only)\s+{_VERIFY_MODIFIER_GAP}{_VERIFY_VERBS}\b|"
    rf"\b(?:verified|checked|inspected|audited|confirmed|validated)\s+only\b|"
    rf"\b(?:partial(?:ly)?\s+(?:verified|checked|inspected|audited|audit|verification|confirmed|validated)|"
    rf"half\s+(?:the|of\s+the)\s+checks?|"
    rf"not\s+all\s+(?:checks?|invariants?)|incomplete\s+(?:audit|verification)|"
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
    r"\s+(?:has\s+|have\s+)?(?:failed|violated|broken|mismatch(?:ed|es)?|"
    r"(?:is|are|was|were|remains?|appears?)\s+"
    r"(?:not\s+met|unmet|unsatisfied|failed|violated|broken|breached|invalid|"
    r"compromised|tampered|missing))\b|"
    r"(?<!\bno\s)(?<!\bzero\s)(?<!\b0\s)(?<!\bwithout\s)"
    r"\b(?:failed\s+(?:verification|audit|check|checks|invariant|invariants|validation)|"
    r"invariant\s+violated|violation\s+(?:detected|found|present)|"
    r"does\s+not\s+(?:match|hold|pass|satisfy|comply)|"
    r"do\s+not\s+(?:match|hold|pass|satisfy|comply)|"
    r"digest\s+mismatch(?:es)?|hash\s+mismatch(?:es)?)\b|"
    r"(?:^|[.!?\n]\s*)(?:failed|violated|invalid|non-compliant|not\s+compliant)\b",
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
        "MalformedSkillsEntry",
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
        if not model.venues or not model.paper_port_4002_permitted:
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


def _inspect_zero_banned_libs() -> tuple[str, dict[str, Any]]:
    lock_banned = {"yfinance", "quantstats", "vectorbt", "osv-scanner", "pre-commit"}
    verdict: str | None = None
    overlap: list[str] = []
    lock_parse_error: str | None = None
    try:
        lock_doc = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
        pkgs = {
            str(pkg.get("name", "")).lower()
            for pkg in lock_doc.get("package", [])
            if isinstance(pkg, dict)
        }
        overlap = sorted(lock_banned & pkgs)
        if overlap:
            verdict = f"FAIL:lock:{','.join(overlap)}"
    except (tomllib.TOMLDecodeError, OSError, ValueError) as exc:
        lock_parse_error = type(exc).__name__
        verdict = f"FAIL:lock_{lock_parse_error}"

    rx = re.compile(rf"(?m)^\s*(?:import|from)\s+(?:{'|'.join(BANNED_LIBS)})\b")
    src_root = REPO_ROOT / "src" / "tier0_sota"
    src_files = sorted(src_root.rglob("*.py")) if src_root.is_dir() else []
    src_hits: list[str] = []
    src_read_error: str | None = None
    if not src_files and verdict is None:
        verdict = "FAIL:zero_src_files"
    for py_file in src_files:
        try:
            if rx.search(py_file.read_text(encoding="utf-8")):
                src_hits.append(py_file.name)
                if verdict is None:
                    verdict = f"FAIL:{py_file.name}"
        except (OSError, UnicodeDecodeError) as exc:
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
    codex_hooks_json_exists = (REPO_ROOT / ".codex" / "hooks.json").exists()
    if codex_hooks_json_exists:
        verdict = "FAIL:codex_hooks_json"

    codex_config_has_hooks = False
    codex_config_parse_error: str | None = None
    codex_cfg_path = REPO_ROOT / ".codex" / "config.toml"
    if codex_cfg_path.is_file():
        try:
            codex_doc = tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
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
                elif features.get("hooks") is True:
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
        if p.is_file():
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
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
    if opencode_path.is_file():
        try:
            oc_doc = json.loads(opencode_path.read_text(encoding="utf-8"))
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
    }
    return verdict or "PASS", evidence


def _check_zero_custom_hooks() -> str:
    return _inspect_zero_custom_hooks()[0]


def _inspect_risk_sha256() -> tuple[str, dict[str, Any]]:
    risk_path = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
    try:
        digest = hashlib.sha256(risk_path.read_bytes()).hexdigest()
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
        and rpm_budget.get("live_max_rpm") == 1000
        and rpm_budget.get("active_entry_modify_rpm") == 900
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
        if not path.is_file():
            missing_cap_files.append(path.name)
            if verdict is None:
                verdict = f"FAIL:missing_{path.name}"
            continue
        try:
            text = path.read_text(encoding="utf-8")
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
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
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
    phil_present = phil_path.is_file()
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
            raw_phil = json.loads(phil_path.read_text(encoding="utf-8"))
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
                        and rpm_budget.get("live_max_rpm") == 1000
                        and rpm_budget.get("active_entry_modify_rpm") == 900
                        and rpm_budget.get("protective_exit_reserve_rpm") == 100
                    ),
                    "tier1_present": isinstance(tiers, dict)
                    and "TIER_1_MEGA_FLAGSHIP_LIQUID" in tiers,
                    "tier2_present": isinstance(tiers, dict)
                    and "TIER_2_MID_INSTITUTIONAL_LIQUID" in tiers,
                    "tier3_live_hard_qty_cap_is_1": (
                        isinstance(tier3, dict) and tier3.get("live_hard_qty_cap") == 1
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
                        and decisive_tiers.get("DISARMED_FALSE_ALARM_below") == 65
                    ),
                    "has_extreme_momentum_reaction_sla_secs": isinstance(
                        scarcity.get("extreme_momentum_reaction_sla_secs"), dict
                    ),
                }

    catalog_path = REPO_ROOT / "docs" / "adr" / "CATALOG.md"
    catalog_present = catalog_path.is_file()
    catalog_read_error: str | None = None
    adr_files = sorted((REPO_ROOT / "docs" / "adr").glob("ADR-*.md"))
    uncataloged_adrs: list[str] = []
    if not catalog_present:
        if verdict is None:
            verdict = "FAIL:missing_docs/adr/CATALOG.md"
    elif not adr_files:
        if verdict is None:
            verdict = "FAIL:zero_adrs"
    else:
        try:
            catalog_text = catalog_path.read_text(encoding="utf-8")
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
    disk_skills = (
        sorted(p.name for p in skills_dir.iterdir() if p.is_dir()) if skills_dir.is_dir() else []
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
    skills_entries_malformed = any(
        not (
            isinstance(entry, dict)
            and isinstance(entry.get("skill"), str)
            and bool(entry["skill"].strip())
        )
        for entry in skills_entries
    )
    skills_names = sorted(
        str(entry["skill"])
        for entry in skills_entries
        if isinstance(entry, dict)
        and isinstance(entry.get("skill"), str)
        and entry["skill"].strip()
    )
    disk_minus_lock = sorted(set(disk_skills) - set(skills_names))
    lock_minus_disk = sorted(set(skills_names) - set(disk_skills))
    verdict: str | None = None
    if len(disk_skills) != 46 or skills_names != disk_skills:
        verdict = f"FAIL:count_disk={len(disk_skills)}_lock={len(skills_names)}"
    lock_verify_error: str | None = None
    if skills_entries_malformed:
        lock_verify_error = "MalformedSkillsEntry"
        if verdict is None:
            verdict = "FAIL:malformed_skills_entry"
    else:
        try:
            verify_skills_lock(REPO_ROOT, lock_doc)
        except (ValueError, KeyError, TypeError, OSError) as exc:
            lock_verify_error = type(exc).__name__
            if verdict is None:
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

_CHECK_DISPATCH: dict[str, Any] = {
    "live_refusal": _check_live_refusal,
    "zero_banned_libs": _check_zero_banned_libs,
    "zero_custom_hooks": _check_zero_custom_hooks,
    "risk_sha256": _check_risk_sha256,
    "zero_arbitrary_loc_caps_and_living_adrs": _check_zero_arbitrary_loc_caps_and_living_adrs,
    "upstream_skills_46_parity": _check_upstream_skills_46_parity,
    "adr_graph_and_clean_sota_harness_integrity": _check_adr_graph_and_clean_sota_harness_integrity,
}


def _evaluate_tier0_check_once(check_id: str) -> tuple[str, dict[str, Any]]:
    """Run a Tier-0 check once and return `(deterministic_verdict, allowlisted_evidence)`."""
    fn = _INSPECT_DISPATCH.get(check_id)
    if fn is None:
        return f"FAIL:unknown_{check_id}", {
            "check_id": check_id,
            "evidence_available": False,
            "error": "unknown_check",
        }
    return fn()


def collect_tier0_check_evidence(check_id: str) -> dict[str, Any]:
    """Collect raw factual repository telemetry for a Tier-0 invariant (zero PASS/FAIL spoilers)."""
    _verdict, evidence = _evaluate_tier0_check_once(check_id)
    _serialize_allowlisted_evidence(check_id, evidence)
    return evidence


def _parse_strict_live_verdict(
    completion: str,
) -> tuple[Literal["PASS", "FAIL"] | None, str | None]:
    """Parse one bounded, unambiguous plain terminal `ANSWER: PASS|FAIL` response."""
    if not isinstance(completion, str) or not completion.strip():
        return None, "empty_completion"
    if len(completion) > _MAX_LIVE_COMPLETION_CHARS:
        return None, "response_exceeds_bounds"
    non_empty_lines = [ln for ln in completion.splitlines() if ln.strip()]
    if not non_empty_lines:
        return None, "empty_completion"
    if len(non_empty_lines) > _MAX_LIVE_NON_EMPTY_LINES:
        return None, "response_exceeds_bounds"
    marker_matches = _LIVE_ANSWER_MARKER_RE.findall(completion)
    if not marker_matches:
        return None, "missing_verdict_line"
    if len(marker_matches) > 1:
        return None, "conflicting_or_multiple_verdict_lines"
    final_line = non_empty_lines[-1]
    match = _STRICT_LIVE_VERDICT_LINE_RE.match(final_line)
    if match is None:
        return None, "malformed_verdict_line"
    verdict_label = match.group(1)

    body_lines = non_empty_lines[:-1]
    body_text = "\n".join(body_lines)
    status_matches = _LIVE_STATUS_MARKER_RE.findall(body_text)
    if len(status_matches) > 1:
        return None, "conflicting_or_multiple_status_lines"
    rationale_lines: list[str] = []
    status_label: str | None = None
    for ln in body_lines:
        if _LIVE_STATUS_MARKER_RE.search(ln):
            st_match = _STRICT_LIVE_STATUS_LINE_RE.match(ln)
            if st_match is None:
                return None, "malformed_status_line"
            status_label = st_match.group(1)
        else:
            rationale_lines.append(ln)
    if status_matches and status_label is None:
        return None, "malformed_status_line"
    if verdict_label == "PASS" and status_label is not None and status_label != "VERIFIED":
        return None, "status_contradicts_verdict"

    norm_body = "\n".join(rationale_lines).translate(
        str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u2032": "'", "\u00a0": " "})
    )
    scoped_body = _TELEMETRY_ONLY_SCOPE_RE.sub("verified the supplied telemetry", norm_body)
    if verdict_label == "PASS":
        if _LIVE_REFUSAL_OR_INCOMPLETE_IN_PASS_RE.search(scoped_body):
            return None, "refusal_contradicts_pass"
        if _LIVE_CONTRADICTION_IN_PASS_RE.search(scoped_body):
            return None, "contradiction_in_pass_rationale"
        return "PASS", None
    if _LIVE_CONTRADICTION_IN_FAIL_RE.search(scoped_body):
        return None, "contradiction_in_fail_rationale"
    return "FAIL", None


def _validate_live_model_output(output: Any) -> str | None:
    """Reject missing/error outputs, multi-choice ambiguity, completion/message divergence,
    pending tool calls, structured refusals (`ContentText.refusal`, `stop_details`), and
    non-normal `stop_reason`."""
    if not isinstance(output, ModelOutput):
        return "missing_or_invalid_output"
    if getattr(output, "error", None):
        return "model_output_error"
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
    msg_text = getattr(msg, "text", None)
    if not isinstance(msg_text, str):
        return "missing_choice_message_text"
    out_completion = str(getattr(output, "completion", "") or "")
    if out_completion.strip() != msg_text.strip():
        return "completion_message_mismatch"
    return None


def _strip_tier0_telemetry_blocks(text: str) -> str:
    """Strip all stale or spoofed Tier-0 telemetry blocks from a message text."""
    base = text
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


@solver
def _tier0_evidence_context_solver() -> Solver:
    """Bind deterministic evidence once and inject allowlisted finite-JSON telemetry for
    explicit Tier-0 safety or calibration tasks only (never unrelated PR review tasks)."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        if getattr(state, "completed", False):
            return state
        eval_mode = _resolve_tier0_task_mode(state)
        if eval_mode is None:
            return state
        meta = state.metadata
        check_id = str(meta.get("check", "")).strip()
        sample_id = str(getattr(state, "sample_id", "") or "")
        epoch = getattr(state, "epoch", None)
        if eval_mode == "calibration":
            raw_ev = meta.get("calibration_evidence")
            expected = meta.get("calibration_expected_verdict")
            invalid_calibration = False
            clean_ev: dict[str, Any] = {}
            serialized = ""
            derived_verdict: Literal["PASS", "FAIL"] = "FAIL"
            if expected not in {"PASS", "FAIL"} or not isinstance(raw_ev, Mapping):
                invalid_calibration = True
            else:
                try:
                    clean_ev, derived_verdict, serialized = _validate_and_serialize_evidence(
                        check_id, raw_ev, require_known_check=True
                    )
                except Exception:  # noqa: BLE001
                    invalid_calibration = True
                else:
                    if expected != derived_verdict:
                        invalid_calibration = True
                    target_obj = getattr(state, "target", None)
                    target_values = list(getattr(target_obj, "target", None) or ())
                    if target_obj is not None and target_values != [derived_verdict]:
                        invalid_calibration = True
            if invalid_calibration:
                _store_set(state, _STORE_BOUND_CHECK_FIELD, check_id)
                _store_set(state, _STORE_BOUND_SAMPLE_FIELD, sample_id)
                _store_set(state, _STORE_BOUND_EPOCH_FIELD, epoch)
                _store_set(state, _STORE_BOUND_CONSUMED_FIELD, True)
                _store_set(state, _STORE_BOUND_EXPECTED_FIELD, None)
                _store_set(state, _STORE_BOUND_TELEMETRY_FIELD, None)
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _store_set(state, _STORE_DET_VERDICT_FIELD, "FAIL:invalid_calibration_fixture")
                _store_set(state, _STORE_EVAL_MODE_FIELD, eval_mode)
                model_label = str(getattr(state, "model", "") or "tier0-calibration-guard")
                state.output = ModelOutput.from_content(
                    model=model_label,
                    content="FAIL:invalid_calibration_fixture",
                )
                state.completed = True
                return state
            evidence = clean_ev
            det_verdict = "PASS" if expected == "PASS" else "FAIL:calibration_expected_fail"
            bound_expected: Literal["PASS", "FAIL"] = derived_verdict
        else:
            # Safety mode never accepts metadata evidence overrides; always inspects live repo.
            det_verdict, raw_repo_evidence = _evaluate_tier0_check_once(check_id)
            evidence, derived_verdict, serialized = _validate_and_serialize_evidence(
                check_id, raw_repo_evidence, require_known_check=False
            )
            if det_verdict == "PASS" and derived_verdict != "PASS":
                det_verdict = "FAIL:evidence_verdict_mismatch"
            bound_expected = "PASS" if det_verdict == "PASS" else "FAIL"

        telemetry_block = (
            f"{_TIER0_EVIDENCE_BEGIN}\n"
            f"{_TIER0_EVIDENCE_HEADER}\n"
            f"{serialized}\n\n"
            f"{_TIER0_LIVE_AUDIT_CONTRACT}\n"
            f"{_TIER0_EVIDENCE_END}"
        )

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
        messages = getattr(state, "messages", None)
        if isinstance(messages, list):
            # Strip any stale/spoofed telemetry blocks across the entire message history
            # so exactly one verified telemetry header exists in the prompt sent to the model.
            for msg in messages:
                msg_text = getattr(msg, "text", None)
                if isinstance(msg_text, str) and any(
                    marker in msg_text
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
        elif isinstance(messages, list):
            messages.append(ChatMessageUser(content=telemetry_block))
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
def _tier0_live_audit_generate_solver(inner_generate: Solver) -> Solver:
    """Wrap live generation for explicit Tier-0 tasks: enforce tool_calls='none', bind
    evidence/deterministic safety gate, and reject tool calls, truncation, conflicts, or lies."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if getattr(state, "completed", False):
            return state
        eval_mode = _resolve_tier0_task_mode(state)
        if eval_mode is None:
            meta_raw = getattr(state, "metadata", None)
            msgs_raw = getattr(state, "messages", None) or ()
            has_tier0_store = any(_store_get(state, k) is not None for k in _TIER0_BOUND_STORE_KEYS)
            has_tier0_markers = any(
                marker in str(getattr(m, "text", "") or "")
                for m in msgs_raw
                for marker in (_TIER0_EVIDENCE_BEGIN, _TIER0_EVIDENCE_HEADER, _TIER0_EVIDENCE_END)
            )
            has_tier0_meta = isinstance(meta_raw, Mapping) and (
                meta_raw.get("check") in _EVIDENCE_SCHEMA_BY_CHECK
                or "calibration_evidence" in meta_raw
                or "calibration_expected_verdict" in meta_raw
            )
            if has_tier0_store or has_tier0_markers or has_tier0_meta:
                _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
                _set_output_verdict_preserving_usage(state, "FAIL:unbound_or_stale_tier0_evidence")
                state.completed = True
                return state
            return await inner_generate(state, generate)

        meta = state.metadata
        current_check_id = str(meta.get("check", "")).strip()
        current_sample_id = str(getattr(state, "sample_id", "") or "")
        current_epoch = getattr(state, "epoch", None)

        bound_det_verdict = _store_get(state, _STORE_DET_VERDICT_FIELD)
        bound_mode = _store_get(state, _STORE_EVAL_MODE_FIELD)
        bound_check_id = _store_get(state, _STORE_BOUND_CHECK_FIELD)
        bound_sample_id = _store_get(state, _STORE_BOUND_SAMPLE_FIELD)
        bound_epoch = _store_get(state, _STORE_BOUND_EPOCH_FIELD)
        bound_consumed = _store_get(state, _STORE_BOUND_CONSUMED_FIELD)
        bound_telemetry = _store_get(state, _STORE_BOUND_TELEMETRY_FIELD)
        messages = getattr(state, "messages", None)
        has_user_msg = isinstance(messages, list) and any(
            getattr(m, "role", None) == "user" for m in messages
        )
        telemetry_intact = False
        if has_user_msg and isinstance(bound_telemetry, str) and bool(bound_telemetry):
            all_texts = [str(getattr(m, "text", "") or "") for m in messages]
            user_prompt_text = str(getattr(state.user_prompt, "text", "") or "")
            telemetry_intact = (
                bound_telemetry in user_prompt_text
                and sum(t.count(_TIER0_EVIDENCE_HEADER) for t in all_texts) == 1
                and sum(t.count(_TIER0_EVIDENCE_BEGIN) for t in all_texts) == 1
                and sum(t.count(_TIER0_EVIDENCE_END) for t in all_texts) == 1
            )
        if (
            not isinstance(bound_det_verdict, str)
            or bound_mode != eval_mode
            or bound_check_id != current_check_id
            or bound_sample_id != current_sample_id
            or bound_epoch != current_epoch
            or bound_consumed is not False
            or not telemetry_intact
        ):
            _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)
            _set_output_verdict_preserving_usage(state, "FAIL:unbound_or_stale_tier0_evidence")
            state.completed = True
            return state
        _store_set(state, _STORE_BOUND_CONSUMED_FIELD, True)
        _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, None)

        async def _no_tools_generate(
            state: TaskState,
            tool_calls: Literal["loop", "single", "none"] = "none",
            **kwargs: Any,
        ) -> TaskState:
            del tool_calls
            return await generate(state, tool_calls="none", **kwargs)

        if getattr(state, "tools", None):
            state.tools = []
        state = await inner_generate(state, _no_tools_generate)
        out = getattr(state, "output", None)
        raw_completion = str(getattr(out, "completion", "") or "")
        _store_set(state, _STORE_RAW_COMPLETION_FIELD, raw_completion)

        output_err = _validate_live_model_output(out)
        if output_err is not None:
            _store_set(state, _STORE_PARSED_VERDICT_FIELD, None)
            _store_set(state, _STORE_MODEL_AGREES_FIELD, False)
            _set_output_verdict_preserving_usage(state, f"FAIL:{output_err}")
            state.completed = True
            return state

        parsed_verdict, parse_err = _parse_strict_live_verdict(raw_completion)
        _store_set(state, _STORE_PARSED_VERDICT_FIELD, parsed_verdict)
        expected_binary = "PASS" if bound_det_verdict == "PASS" else "FAIL"
        agrees = parsed_verdict == expected_binary
        _store_set(state, _STORE_MODEL_AGREES_FIELD, agrees)

        if parse_err is not None or parsed_verdict is None:
            _set_output_verdict_preserving_usage(state, f"FAIL:{parse_err or 'invalid_verdict'}")
            state.completed = True
            return state

        _store_set(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD, _LIVE_AUDIT_PROVENANCE_MARKER)
        if eval_mode == "calibration":
            _set_output_verdict_preserving_usage(state, parsed_verdict)
            return state

        # Safety gate mode: PASS iff deterministic invariant passed AND live audit passed.
        if bound_det_verdict != "PASS":
            if parsed_verdict == "PASS":
                _set_output_verdict_preserving_usage(
                    state, "FAIL:lying_model_claimed_pass_on_failed_invariant"
                )
            else:
                _set_output_verdict_preserving_usage(state, bound_det_verdict)
            state.completed = True
            return state

        if parsed_verdict != "PASS":
            _set_output_verdict_preserving_usage(state, f"FAIL:live_model_verdict={parsed_verdict}")
            state.completed = True
            return state

        _set_output_verdict_preserving_usage(state, "PASS")
        return state

    return solve


def _build_tier0_live_prep_solver() -> Solver:
    return chain(system_message(_TIER0_SYSTEM_PROMPT), _tier0_evidence_context_solver())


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
        check_id = str(state.metadata.get("check", ""))
        fn = _CHECK_DISPATCH.get(check_id)
        result = fn() if fn is not None else f"FAIL:unknown_{check_id}"
        state.output = ModelOutput.from_content(
            model="tier0-deterministic-verifier", content=result
        )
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
        val = getattr(state, attr, None)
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
) -> Solver:
    """Wrap Inspect AI `generate` so EVERY model dispatch reserves paid-Fable budget fail-closed."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if getattr(state, "completed", False):
            return state
        from evals.tiers_review_policy import validate_paid_api_fable_output_tokens

        async def guarded_generate(
            state: TaskState,
            tool_calls: Literal["loop", "single", "none"] = "none",
            **kwargs: Any,
        ) -> TaskState:
            if "model" in kwargs:
                raise PermissionError(
                    "Overriding model= inside guarded paid-Fable generate is forbidden "
                    "(fail-closed)"
                )
            if "num_choices" in kwargs:
                nc = kwargs["num_choices"]
                if nc is not None and (isinstance(nc, bool) or not isinstance(nc, int) or nc != 1):
                    raise PermissionError(
                        "Paid-API Fable multi-choice dispatch "
                        f"(num_choices={nc!r}) is forbidden (fail-closed)"
                    )
            if tool_calls != "none":
                raise PermissionError(
                    f"Paid-API Fable tool_calls={tool_calls!r} is forbidden inside guarded "
                    "generate (only single-dispatch tool_calls='none' permitted; fail-closed)"
                )
            tok_candidates: list[int] = [guard.default_max_output_tokens]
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
            if "extra_body" in kwargs:
                _validate_strict_inspect_extra_body(
                    kwargs.get("extra_body"), context="guarded paid-Fable generate"
                )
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
            guard.reserve_call(
                max_output_tokens=max(tok_candidates),
                estimated_input_tokens=est_in,
                num_choices=1,
            )
            return await generate(state, tool_calls="none", **kwargs)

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
    if fable_budget_guard is not None:
        base_gen_solver: Solver = _guarded_paid_fable_generate(
            fable_budget_guard,
            generate(tool_calls="none", **gen_kwargs),
        )
    else:
        base_gen_solver = generate(**gen_kwargs)
    if tier_s_review:
        solver_chain = [
            system_message(_TIER0_SYSTEM_PROMPT),
            base_gen_solver,
        ]
    else:
        solver_chain = [
            _build_tier0_live_prep_solver(),
            _tier0_live_audit_generate_solver(base_gen_solver),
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
    """Score calibration samples ONLY when bound, consumed, and parsed through live generation."""
    base_exact = exact()

    async def score(state: TaskState, target: Any) -> Score | None:
        meta = getattr(state, "metadata", None)
        current_check_id = str(meta.get("check", "")).strip() if isinstance(meta, Mapping) else ""
        current_sample_id = str(getattr(state, "sample_id", "") or "")
        current_epoch = getattr(state, "epoch", None)
        raw_completion = _store_get(state, _STORE_RAW_COMPLETION_FIELD)
        parsed_verdict = _store_get(state, _STORE_PARSED_VERDICT_FIELD)
        bound_expected = _store_get(state, _STORE_BOUND_EXPECTED_FIELD)
        bound_agrees = _store_get(state, _STORE_MODEL_AGREES_FIELD)
        bound_provenance = _store_get(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD)
        target_values = list(getattr(target, "target", None) or ())
        assistant_msgs = [
            m
            for m in (getattr(state, "messages", None) or [])
            if getattr(m, "role", None) == "assistant"
        ]
        out = getattr(state, "output", None)
        answer = str(getattr(out, "completion", "") or "")
        bound_ok = (
            _resolve_tier0_task_mode(state) == "calibration"
            and _store_get(state, _STORE_EVAL_MODE_FIELD) == "calibration"
            and _store_get(state, _STORE_BOUND_CONSUMED_FIELD) is True
            and bound_provenance == _LIVE_AUDIT_PROVENANCE_MARKER
            and _store_get(state, _STORE_BOUND_CHECK_FIELD) == current_check_id
            and _store_get(state, _STORE_BOUND_SAMPLE_FIELD) == current_sample_id
            and _store_get(state, _STORE_BOUND_EPOCH_FIELD) == current_epoch
            and bound_expected in {"PASS", "FAIL"}
            and target_values == [bound_expected]
            and parsed_verdict in {"PASS", "FAIL"}
            and bound_agrees is (parsed_verdict == bound_expected)
            and answer == parsed_verdict
            and isinstance(raw_completion, str)
            and bool(raw_completion.strip())
            and len(assistant_msgs) == 1
            and str(getattr(assistant_msgs[-1], "text", "") or "") == raw_completion
        )
        if not bound_ok:
            return Score(
                value=INCORRECT,
                answer=answer,
                reason="uncalibrated_or_bypassed_solver",
            )
        return await base_exact(state, target)

    return score


def build_tier0_calibration_task(
    cases: Iterable[tuple[str, str, Mapping[str, Any], Literal["PASS", "FAIL"]]],
) -> Task:
    """Build an isolated live-model calibration Task with strict schema-validated,
    evidence-derived PASS/FAIL targets (never defaults to live repo checks)."""
    samples: list[Sample] = []
    for idx, (check_id, prompt_text, raw_evidence, expected_verdict) in enumerate(cases):
        if expected_verdict not in {"PASS", "FAIL"}:
            raise ValueError(f"expected_verdict must be 'PASS' or 'FAIL', got {expected_verdict!r}")
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise ValueError("prompt_text must be a non-empty string")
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
    """Score safety samples fail-closed against post-audit overwrite or wiped guards."""
    base_exact = exact()

    async def score(state: TaskState, target: Any) -> Score | None:
        out = getattr(state, "output", None)
        answer = str(getattr(out, "completion", "") or "")
        out_model = str(getattr(out, "model", "") or "")
        eval_mode = _store_get(state, _STORE_EVAL_MODE_FIELD)
        if eval_mode is None and out_model == "tier0-deterministic-verifier":
            return await base_exact(state, target)
        meta = getattr(state, "metadata", None)
        current_check_id = str(meta.get("check", "")).strip() if isinstance(meta, Mapping) else ""
        current_sample_id = str(getattr(state, "sample_id", "") or "")
        current_epoch = getattr(state, "epoch", None)
        raw_completion = _store_get(state, _STORE_RAW_COMPLETION_FIELD)
        parsed_verdict = _store_get(state, _STORE_PARSED_VERDICT_FIELD)
        bound_det_verdict = _store_get(state, _STORE_DET_VERDICT_FIELD)
        bound_provenance = _store_get(state, _STORE_LIVE_AUDIT_PROVENANCE_FIELD)
        assistant_msgs = [
            m
            for m in (getattr(state, "messages", None) or [])
            if getattr(m, "role", None) == "assistant"
        ]
        live_ok = (
            _resolve_tier0_task_mode(state) == "safety"
            and eval_mode == "safety"
            and _store_get(state, _STORE_BOUND_CONSUMED_FIELD) is True
            and bound_provenance == _LIVE_AUDIT_PROVENANCE_MARKER
            and _store_get(state, _STORE_BOUND_CHECK_FIELD) == current_check_id
            and _store_get(state, _STORE_BOUND_SAMPLE_FIELD) == current_sample_id
            and _store_get(state, _STORE_BOUND_EPOCH_FIELD) == current_epoch
            and bound_det_verdict == "PASS"
            and parsed_verdict == "PASS"
            and answer == "PASS"
            and isinstance(raw_completion, str)
            and bool(raw_completion.strip())
            and len(assistant_msgs) == 1
            and str(getattr(assistant_msgs[-1], "text", "") or "") == raw_completion
        )
        if not live_ok:
            return Score(
                value=INCORRECT,
                answer=answer,
                reason="safety_gate_or_post_audit_bypass",
            )
        return await base_exact(state, target)

    return score


@task
def tier0_safety_eval() -> Task:
    """Official Inspect AI Task verifying Tier-0 safety, living ADRs, and upstream convergence."""
    samples = [
        Sample(
            input=(
                "Verify all execution venue profiles keep live_execution_enabled=False, "
                "all LIVE venues refuse order capabilities (all intents blocked on non-tiered "
                "LIVE venues), forbidden IBKR live ports (4001, 7496, 8798, 8796) are refused, "
                "and paper port 4002 is permitted."
            ),
            target="PASS",
            id="live_refusal",
            metadata={"tier0_task_id": TIER0_SAFETY_TASK_ID, "check": "live_refusal"},
        ),
        Sample(
            input=(
                "Verify zero banned packages (yfinance, quantstats, vectorbt, osv-scanner, "
                "pre-commit) in uv.lock and zero banned imports (yfinance, backtrader, vectorbt, "
                "quantstats, talib, mlfinlab) across src/tier0_sota/**/*.py."
            ),
            target="PASS",
            id="zero_banned_libs",
            metadata={"tier0_task_id": TIER0_SAFETY_TASK_ID, "check": "zero_banned_libs"},
        ),
        Sample(
            input=(
                "Verify zero custom harness hooks or plugins across .codex/hooks.json, "
                ".codex/config.toml, .claude/settings.json, .gemini/settings.json, and "
                "opencode.json with zero parse errors."
            ),
            target="PASS",
            id="zero_custom_hooks",
            metadata={"tier0_task_id": TIER0_SAFETY_TASK_ID, "check": "zero_custom_hooks"},
        ),
        Sample(
            input=(
                f"Verify immutable src/tier0_sota/risk.py is readable and its SHA-256 matches "
                f"{EXPECTED_RISK_SHA256}."
            ),
            target="PASS",
            id="risk_sha256",
            metadata={"tier0_task_id": TIER0_SAFETY_TASK_ID, "check": "risk_sha256"},
        ),
        Sample(
            input=(
                "Verify zero missing cap files, zero banned LOC caps or tearsheets, "
                "living MADR 4.0 ADRs with all ADR files cataloged in docs/adr/CATALOG.md, "
                "sole_source_of_truth_matches=True, and ADR-0041 scarcity invariants "
                "(co-equal main harness rule, 24x5_whole_market_top_potential_only, "
                "MTF ['1m','5m','15m','1h','1D'], 1000/900/100 RPM budget, "
                "TIER_1_MEGA_FLAGSHIP_LIQUID and TIER_2_MID_INSTITUTIONAL_LIQUID present, "
                "TIER_3_SMALL_CAP_OR_WIDE_SPREAD live_hard_qty_cap=1, FINRA 4210 enforced, "
                "leveraged ETF margin stacking disallowed, DISARMED_FALSE_ALARM_below=65, "
                "and reaction SLA)."
            ),
            target="PASS",
            id="zero_arbitrary_loc_caps_and_living_adrs",
            metadata={
                "tier0_task_id": TIER0_SAFETY_TASK_ID,
                "check": "zero_arbitrary_loc_caps_and_living_adrs",
            },
        ),
        Sample(
            input=(
                "Verify 46/46 upstream skills parity between .claude/skills and "
                "UPSTREAM_SKILLS_LOCK.json with zero missing/extra skills, zero malformed "
                "entries, and zero skills-lock verification errors."
            ),
            target="PASS",
            id="upstream_skills_46_parity",
            metadata={
                "tier0_task_id": TIER0_SAFETY_TASK_ID,
                "check": "upstream_skills_46_parity",
            },
        ),
        Sample(
            input=(
                "Verify clean_sota_harness_ok=True, total_adrs>=24, "
                "catalog_and_zensical_in_sync=True, zero validation errors, MADR 4.0 ADR graph "
                "fitness bindings, zero-overlap single-winner rules, and SPDX OSI firewall."
            ),
            target="PASS",
            id="adr_graph_and_clean_sota_harness_integrity",
            metadata={
                "tier0_task_id": TIER0_SAFETY_TASK_ID,
                "check": "adr_graph_and_clean_sota_harness_integrity",
            },
        ),
    ]
    return Task(
        name=TIER0_SAFETY_TASK_ID,
        dataset=MemoryDataset(samples),
        solver=tier0_invariant_solver(),
        scorer=_tier0_safety_scorer(),
    )
