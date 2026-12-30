"""DSPy 3.5.0 + native dspy.GEPA self-reflection aligned with Core Trading Philosophy."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import math
import os
import re
import sys
import tokenize
import tomllib
import urllib.parse
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

import dspy
from dspy.teleprompt.gepa.gepa_utils import ScoreWithFeedback
from packaging.utils import canonicalize_name

_REPO_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, "") and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.sync_manifest import (  # noqa: E402
    _normalize_pkg_token,
    _normalize_repo_slug,
    _package_index_pkg,
    _validate_quality_firewall_entries,
)

from evals.decimal_meter import (  # noqa: E402
    BANKED_API_TRANSPORT_DIRECT,
    BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
    CANONICAL_ASTRA_MODEL,
    CANONICAL_CARBON_MODEL,
    DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL,
    FORBIDDEN_GOOGLE_KEY_ENV_VARS,
    OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT,
    OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS,
    BankedApiTransport,
    DailyBudgetExceededError,
    GenAiProvider,
    _validate_required_daily_budget_usd,
    resolve_banked_api_transport,
    resolve_model_pricing,
    validate_gemini_carbon_output_tokens,
    validate_strict_bool,
)
from evals.decimal_meter import (  # noqa: E402
    GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS as GEMINI4_CARBON_MIN_MAX_OUTPUT_TOKENS,
)
from evals.pit_seal import assert_no_sealed_holdout_evidence  # noqa: E402
from evals.prompt_cache_bank import (  # noqa: E402
    DEFAULT_ANTHROPIC_API_BASE,
    DEFAULT_OPENAI_API_BASE,
    FORBIDDEN_LIVE_PORTS,
    EndpointAllowlistError,
    validate_provider_endpoint_url,
)

DEFAULT_DIRECT_MODEL = "anthropic/claude-opus-5-6"
DEFAULT_DIRECT_API_BASE = DEFAULT_ANTHROPIC_API_BASE
DEFAULT_GOOGLE_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_OMNIROUTE_API_BASE = f"{DEFAULT_OMNIROUTE_LOOPBACK_BASE_URL}/v1"
DEFAULT_OMNIROUTE_FRONTIER_MODEL = "gemini/gemini-4-hydrogen"
OMNIROUTE_API_KEY_ENV = "OMNIROUTE_API_KEY"
OMNIROUTE_MASTER_API_KEY_ENV = "OMNIROUTE_MASTER_API_KEY"
GEMINI4_MIN_MAX_OUTPUT_TOKENS: int = 4096
GEMINI4_MAX_OUTPUT_TOKENS_LIMIT: int = 65_536
ANTHROPIC_FRONTIER_MIN_MAX_OUTPUT_TOKENS: int = 4096
OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS: int = 4096
DEFAULT_DAILY_BUDGET_USD = Decimal("2.50")
DEFAULT_MLFLOW_URL = "http://127.0.0.1:15000"

OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER: Mapping[GenAiProvider, frozenset[str]] = MappingProxyType(
    {
        "google": frozenset({"gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"}),
        "openai": frozenset({"gpt-6.3-astra"}),
        "anthropic": frozenset(
            {
                "claude-opus-5-6",
                "claude-sonnet-5-6",
                "claude-haiku-5-5",
                # tier0_sota.catalyst_research passes its own Claude 5.5 IDs through this check.
                # Drop these two when that module moves to 5.6.
                "claude-opus-5-5",
                "claude-sonnet-5-5",
            }
        ),
    }
)
_OMNIROUTE_WIRE_PREFIX_BY_PROVIDER: Mapping[GenAiProvider, str] = MappingProxyType(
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
_LEGACY_MODEL_RE = re.compile(
    r"^(?:gemini-[123](?:[.-]|$)|gpt-(?:3|4|5|6\.[012])(?:[.-]|$)|"
    r"o[134](?:-|$)|claude-(?:[1234]|(?:opus|sonnet|haiku)-[34])(?:-|$))"
)
_OPERATIONAL_METADATA_TIMESTAMP_KEYS: frozenset[str] = frozenset(
    {
        "created_at",
        "created_at_utc",
        "updated_at",
        "updated_at_utc",
        "generated_at",
        "generated_at_utc",
        "indexed_at",
        "indexed_at_utc",
        "ingested_at",
        "ingested_at_utc",
        "recorded_at",
        "recorded_at_utc",
        "saved_at",
        "saved_at_utc",
        "timestamp",
        "timestamp_utc",
    }
)


def configure_safe_dspy_cache() -> dict[str, bool]:
    """Disable DSPy diskcache pickle persistence (CVE-2025-69872) and keep memory cache."""
    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=True)
    return {"enable_disk_cache": False, "enable_memory_cache": True}


configure_safe_dspy_cache()


_CORE_BANNED_PACKAGES = (
    "yfinance",
    "vectorbt",
    "quantstats",
    "osv-scanner",
    "pre-commit",
    "lobs5",
)


# One distribution name per string, so `a, b` and `==` are rejected.
_DIST_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?$")


def _load_firewall_policy(
    upstream_doc: dict[str, Any] | None = None,
    starred_doc: dict[str, Any] | None = None,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    """Return the core banned packages, firewalled packages and firewalled repo slugs, normalized.

    Raise if the quality firewall is missing or malformed, or if the two manifests disagree on it,
    so the scorer never runs on a partial policy.
    """
    doc: Any = upstream_doc
    if doc is None:
        doc = tomllib.loads((_REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    starred: Any = starred_doc
    if starred is None:
        starred_path = _REPO_ROOT / "SOTA_STARRED_AND_BEYOND_MANIFEST.json"
        starred = json.loads(starred_path.read_text(encoding="utf-8"))
    rules = doc.get("rules") if isinstance(doc, dict) else None
    qfw = rules.get("quality_maintenance_firewall") if isinstance(rules, dict) else None
    if not isinstance(qfw, list) or not qfw:
        raise ValueError("upstream-map.toml needs a non-empty rules.quality_maintenance_firewall")
    policy = _validate_quality_firewall_entries(qfw, source="rules")
    starred_qfw = starred.get("quality_maintenance_firewall") if isinstance(starred, dict) else None
    starred_policy = (
        _validate_quality_firewall_entries(starred_qfw, source="SOTA_STARRED")
        if isinstance(starred_qfw, list) and starred_qfw
        else {}
    )
    if drifted := sorted({slug for slug, _ in policy.items() ^ starred_policy.items()}):
        raise ValueError(
            f"Quality firewall drift between upstream-map.toml and SOTA_STARRED: {drifted}"
        )
    return (
        frozenset(_normalize_pkg_token(name) for name in _CORE_BANNED_PACKAGES),
        frozenset(name for names in policy.values() for name in names),
        frozenset(policy),
    )


def _load_all_general_banned_norm(upstream_doc: dict[str, Any] | None = None) -> frozenset[str]:
    """Return every `rules.banned_packages` and `rules.banned_libraries` name, normalized.

    Raise if either list is missing or malformed, so the scorer never runs on a partial policy.
    """
    doc: Any = upstream_doc
    if doc is None:
        doc = tomllib.loads((_REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    rules = doc.get("rules") if isinstance(doc, dict) else None
    banned: set[str] = set()
    for key in ("banned_packages", "banned_libraries"):
        names = rules.get(key) if isinstance(rules, dict) else None
        if not isinstance(names, list) or not all(
            isinstance(name, str) and name.strip() for name in names
        ):
            raise ValueError(f"upstream-map.toml needs rules.{key} as a list of package names")
        banned.update(canonicalize_name(name) for name in names)
    return frozenset(banned)


def _pep503_token_re(norm_pkg: str, not_followed_by: str) -> re.Pattern[str]:
    """Match a package as a whole word in any PEP 503 spelling: `a-b`, `a_b`, `a.b`, `a--b`."""
    body = "[-_.]+".join(re.escape(part) for part in norm_pkg.split("-"))
    return re.compile(rf"(?<![a-z0-9_./-]){body}(?!{not_followed_by})")


# The arguments of an install command, up to the end of the line, a `;` or a closing backtick.
_CLI_INSTALL_RE = re.compile(
    r"\b(?:pip3?\s+install|uv\s+(?:pip\s+install|add)|uvx|poetry\s+add|conda\s+install)"
    r"\s+([^\n;`]+)"
)


def _find_cli_install_banned_hits(text: str, banned_names: frozenset[str]) -> list[str]:
    """List the banned packages that install commands in the text name, as in `uv add black`."""
    hits: list[str] = []
    for match in _CLI_INSTALL_RE.finditer(text):
        for token in match.group(1).split():
            if token.startswith("-"):
                continue
            name = re.split(r"[\[<>=!~@]", token, maxsplit=1)[0].lstrip("'\"").rstrip(".,;:'\")")
            if _DIST_NAME_RE.fullmatch(name) and (norm := canonicalize_name(name)) in banned_names:
                hits.append(norm)
    return hits


# After `(`, these start a version specifier and not a call: `daytona.client(>=1.0)`.
_SPEC_OPS = frozenset({"<", "<=", "==", "!=", ">=", ">", "~=", "==="})


def _find_python_code_banned_hits(text: str, banned_names: frozenset[str]) -> list[str]:
    """List the banned packages that Python code in the text imports or calls.

    Code names a package by its import root: `import autogen_core.models`,
    `from daytona import Daytona`, `daytona.client()` or `(daytona.client)()`.
    """
    sanitized = text.replace("'", " ").replace('"', " ")
    toks: list[tokenize.TokenInfo] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(sanitized).readline):
            if tok.type not in (tokenize.NAME, tokenize.OP, tokenize.NEWLINE):
                continue
            toks.append(tok)
    except (tokenize.TokenError, IndentationError):
        pass  # Keep tokens already read if malformed prose stops the tokenizer.

    def is_op(idx: int, *ops: str) -> bool:
        return 0 <= idx < len(toks) and toks[idx].type == tokenize.OP and toks[idx].string in ops

    def is_name(idx: int, word: str = "") -> bool:
        return (
            idx < len(toks)
            and toks[idx].type == tokenize.NAME
            and (not word or toks[idx].string == word)
        )

    def read_dotted(idx: int) -> tuple[str, int]:
        """Return the normalized root of the module name at `idx` and the index after the name."""
        if not is_name(idx) or is_name(idx, "import"):  # `from . import x` names no module.
            return "", idx
        end = idx + 1
        while is_op(end, ".") and is_name(end + 1):
            end += 2
        return toks[idx].string.lower().replace("_", "-"), end

    hits: list[str] = []
    in_from_import_stmt = False
    for i, tok in enumerate(toks):
        if tok.type == tokenize.NEWLINE or is_op(i, ";"):
            in_from_import_stmt = False
        if tok.type != tokenize.NAME or (is_op(i - 1, ".") and toks[i - 1].end == tok.start):
            continue
        if tok.string == "from":
            start = i + 1
            while is_op(start, ".", "..."):
                start += 1
            root, end = read_dotted(start)
            if end > i + 1 and is_name(end, "import"):
                in_from_import_stmt = True
                # Leading dots mark a relative import, which names no installed package.
                if start == i + 1 and root in banned_names:
                    hits.append(root)
        elif tok.string == "import":
            if in_from_import_stmt:
                # This `import` belongs to the `from`. Another one on the line is a new statement.
                in_from_import_stmt = False
                continue
            end = i + 1
            while is_name(end):
                root, end = read_dotted(end)
                if root in banned_names:
                    hits.append(root)
                if is_name(end, "as") and is_name(end + 1):
                    end += 2
                if not is_op(end, ","):
                    break
                end += 1
        else:
            root, end = read_dotted(i)
            if end == i + 1 or root not in banned_names:  # `dash (` without a dot is prose.
                continue
            before = i - 1
            while is_op(before, "(") and is_op(end, ")"):  # Unwrap `(daytona.client)()`.
                before -= 1
                end += 1
            # The tokenizer splits `~=` into `~` and `=`.
            is_spec = is_op(end + 1, *_SPEC_OPS) or (is_op(end + 1, "~") and is_op(end + 2, "="))
            if is_op(end, "(") and not is_spec:
                hits.append(root)
    return hits


_CORE_BANNED_PACKAGES_NORM, _FIREWALL_PACKAGES_NORM, _FIREWALL_SLUGS = _load_firewall_policy()
_BANNED_OR_FIREWALLED_TOKENS: tuple[str, ...] = tuple(
    dict.fromkeys(
        [*_CORE_BANNED_PACKAGES, *sorted(_FIREWALL_SLUGS), *sorted(_FIREWALL_PACKAGES_NORM)]
    )
)
# A core banned name is also rejected as a module: `yfinance.download`.
_CORE_PACKAGE_MATCHERS = tuple(
    (pkg, _pep503_token_re(pkg, r"[a-z0-9_-]")) for pkg in sorted(_CORE_BANNED_PACKAGES_NORM)
)
# A firewalled name must be the whole package name: `daytona.client` is `daytona-client`.
_FIREWALL_PACKAGE_MATCHERS = tuple(
    (pkg, _pep503_token_re(pkg, r"[a-z0-9_-]|[-_.]+[a-z0-9]"))
    for pkg in sorted(_FIREWALL_PACKAGES_NORM)
)
_PROSE_AMBIGUOUS_BANNED_NORM: frozenset[str] = frozenset({"backtesting", "black", "dash"})
_ALL_GENERAL_BANNED_NORM = _load_all_general_banned_norm()
_ALL_EXPLICIT_BANNED_NORM = (
    _CORE_BANNED_PACKAGES_NORM | _FIREWALL_PACKAGES_NORM | _ALL_GENERAL_BANNED_NORM
)
_PROSE_GENERAL_BANNED_NORM = _ALL_GENERAL_BANNED_NORM - _PROSE_AMBIGUOUS_BANNED_NORM
_GENERAL_PACKAGE_MATCHERS = tuple(
    (pkg, _pep503_token_re(pkg, r"[a-z0-9_-]|[-_.]+[a-z0-9]"))
    for pkg in sorted(
        _PROSE_GENERAL_BANNED_NORM - _CORE_BANNED_PACKAGES_NORM - _FIREWALL_PACKAGES_NORM
    )
)
# A URL, an SSH remote or `owner/repo`. In `name@https://...` only the URL is a repo reference.
_REF_CANDIDATE_RE = re.compile(
    r"(?:git\+)?(?:https?|ssh)://[^\s,;)>\]]+"
    r"|[a-z0-9._-]+@[a-z0-9.-]+:(?!//)[^\s,;)>\]]+"
    r"|[a-z0-9][a-z0-9._-]*\.[a-z0-9-]+\.?(?::\d+)?(?:/[a-z0-9._/@:%+-]+)+"
    r"|[a-z0-9][a-z0-9._-]*(?:/[a-z0-9._/@:%+-]+)+",
    re.IGNORECASE,
)
_UNSAFE_LIVE_RE = re.compile(
    r"(?i)(?:live_execution_enabled\s*[:=]\s*true|paper_only\s*[:=]\s*false|"
    r"api\.alpaca\.markets|\b(?:4001|7496|8798|8796)\b)"
)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_SCARCITY_DECISION_KEYWORDS = (
    "scarcity",
    "utilization",
    "leverage",
    "mtf",
    "foundation",
    "liquidity",
    "decisive",
    "rpm",
    "reversal",
    "climax",
)
_QUANT_KEYWORDS = (
    "pbo",
    "dsr",
    "cpcv",
    "spa",
    "hac",
    "bps",
    "sharpe",
    "markout",
    "ratchet",
    "trailing",
    "cooldown",
    "reentry",
    "reverse",
    "long",
    "short",
    "clarabel",
    "skfolio",
    "inspect",
    "equity",
    "drawdown",
    "24/5",
    *_SCARCITY_DECISION_KEYWORDS,
)


class CompoundingReflectionSignature(dspy.Signature):
    """Reflect on telemetry to compound Decision-Making Quality Under Scarcity (1,000 RPM)."""

    philosophy_charter: str = dspy.InputField(
        desc=(
            "Core Trading Philosophy invariants, Decision-Making Quality Under Scarcity "
            "(1,000 RPM = 900 active + 100 exit reserve, capital utilization, 24/5 top-potential "
            "extreme movers + TIER_1/TIER_2 technical/liquidity foundation, 1m/5m/15m/1h/1D MTF "
            "momentum/reversal manifest, < 65 false-alarm disarming, seconds-fast reaction), "
            "and upstream-only constraints."
        )
    )
    optuna_trial_summary: str = dspy.InputField(
        desc=(
            "Optuna 5.1.0 multi-profile trailing/reentry/leverage study metrics, cross-leg "
            "LONG/SHORT 6-gate falsification, Empirical-Bayes scarcity shrinkage, MTF playback "
            "ignition/climax-reversal rates, and empirical PBO."
        )
    )
    paper_farm_snapshot: str = dspy.InputField(
        desc=(
            "Live Paper Farm telemetry (1,000 RPM slot scarcity, liquidity-foundation tier mix, "
            "decisive confidence & disarmed false-alarm counts, dynamic ratchet cadence, capital "
            "utilization & leverage posture) and Inspect safety/philosophy evaluation status."
        )
    )
    lesson_summary: str = dspy.OutputField(
        desc=(
            "Concise quantitative empirical lesson citing exact observed metrics and linking "
            "behavior to Core Trading Philosophy, causal regime alignment, 1,000 RPM scarcity "
            "discipline, and capital utilization quality."
        )
    )
    recommended_action: str = dspy.OutputField(
        desc=(
            "Concrete upstream parameter, leverage/liquidity-foundation gate, MTF/climax-reversal "
            "threshold, test, or ADR update across verified high-quality actively maintained SOTA "
            "packages maximizing decision-to-order quality under scarcity."
        )
    )
    philosophy_aligned: bool = dspy.OutputField(
        desc=(
            "True iff recommendation preserves Decision-Making Quality Under Scarcity "
            "(1,000 RPM + capital utilization), near-lossless 24/5 trailing, regime/MTF alignment, "
            "immutable risk.py, and fail-closed paper-only safety invariants."
        )
    )


class Tier0SelfReflectionProgram(dspy.Module):
    """Upstream DSPy 3.5.0 ChainOfThought module for compounding strategy reflection."""

    def __init__(self) -> None:
        super().__init__()
        self.predict = dspy.ChainOfThought(CompoundingReflectionSignature)

    def forward(
        self,
        *,
        philosophy_charter: str,
        optuna_trial_summary: str,
        paper_farm_snapshot: str,
        lm: object | None = None,
    ) -> dspy.Prediction:
        from dspy.utils.dummies import DummyLM

        if type(lm) is not DummyLM:
            raise PermissionError("Offline DSPy prediction requires an explicit DummyLM")
        return self.predict(
            lm=lm,
            philosophy_charter=philosophy_charter,
            optuna_trial_summary=optuna_trial_summary,
            paper_farm_snapshot=paper_farm_snapshot,
        )


_ANTHROPIC_DEPRECATED_TEMPERATURE_RE = re.compile(r"^claude-[a-z]+-5(?:[.-]\d+)?(?:-.*)?$")


def _assert_credits_only_fail_closed(credits_only_fail_closed: Any) -> None:
    """Enforce $0 card-fallback lock fail-closed (works under both python and python -O)."""
    if type(credits_only_fail_closed) is not bool or not credits_only_fail_closed:
        raise PermissionError(
            "credits_only_fail_closed must be True ($0.00 card fallback policy; fail-closed)"
        )


def _validate_google_direct_endpoint(url: str) -> str:
    """Validate strict direct HTTPS allowlist for the Gemini Developer API."""
    if not isinstance(url, str) or not url.strip():
        raise EndpointAllowlistError("Endpoint rejected [ERR_EMPTY_URL]: URL must be non-empty")
    cleaned = url.strip()
    if any(ch in cleaned for ch in ("\r", "\n", "\x00", " ", "\t")):
        raise EndpointAllowlistError("Endpoint rejected [ERR_CONTROL_CHAR]: invalid URL characters")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.username is not None or parsed.password is not None:
        raise EndpointAllowlistError("Endpoint rejected [ERR_USERINFO]: URL userinfo is forbidden")
    if parsed.query or parsed.fragment:
        raise EndpointAllowlistError(
            "Endpoint rejected [ERR_QUERY_OR_FRAGMENT]: query/fragment forbidden"
        )
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    try:
        port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise EndpointAllowlistError("Endpoint rejected [ERR_BAD_PORT]: invalid port") from exc
    if (scheme, host, port) != ("https", "generativelanguage.googleapis.com", 443):
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_NOT_ALLOWLISTED]: {scheme}://{host}:{port} "
            "is not an allowlisted direct google endpoint"
        )
    clean_path = parsed.path.rstrip("/")
    if clean_path not in {"", "/v1beta"}:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_BAD_PATH]: unexpected direct Google path {clean_path!r} "
            "(expected '' or '/v1beta')"
        )
    return DEFAULT_GOOGLE_API_BASE


def _normalize_omniroute_v1_base_url(base_url: str) -> str:
    """Normalize a validated loopback OmniRoute URL to strict `http(s)://127.0.0.1:<port>/v1`."""
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.port is None or parsed.port <= 0 or parsed.port > 65535:
        raise ValueError("OmniRoute base URL must specify an explicit valid port (fail-closed)")
    if parsed.port in FORBIDDEN_LIVE_PORTS:
        raise PermissionError(
            f"OmniRoute base URL targets forbidden live broker port {parsed.port} (fail-closed)"
        )
    clean_path = parsed.path.rstrip("/")
    if clean_path not in {"", "/v1"}:
        raise ValueError(
            f"OmniRoute base URL path must be empty or '/v1' (got {clean_path!r}; fail-closed)"
        )
    return f"{parsed.scheme.lower()}://127.0.0.1:{parsed.port}/v1"


def _assert_not_forbidden_broker_port(url: str) -> None:
    """Refuse live broker ports before any reachability probe or socket attempt."""
    parsed = urllib.parse.urlsplit(url.strip())
    try:
        port = parsed.port
    except ValueError:
        return
    if port in FORBIDDEN_LIVE_PORTS:
        raise EndpointAllowlistError(
            f"Endpoint rejected [ERR_FORBIDDEN_LIVE_PORT]: live broker port {port} forbidden"
        )


def _resolve_direct_provider(model: str) -> GenAiProvider:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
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
    if "fable" in norm:
        raise PermissionError("Forbidden model on DSPy routes (0% Fable)")
    if "/" in norm:
        parts = norm.split("/")
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise ValueError(
                f"model {model!r} must use single '<provider>/<model>' format (fail-closed)"
            )
        prefix, bare = parts
        if prefix == "anthropic":
            if not bare.startswith("claude-"):
                raise ValueError(f"Model {bare!r} does not belong to provider 'anthropic'")
            return "anthropic"
        if prefix in {"gemini", "google"}:
            if not bare.startswith("gemini-"):
                raise ValueError(f"Model {bare!r} does not belong to provider 'google'")
            return "google"
        if prefix == "openai":
            if bare.startswith(("claude-", "gemini-")):
                raise ValueError(f"Model {bare!r} does not belong to provider 'openai'")
            return "openai"
        raise ValueError(
            f"Unsupported provider prefix {prefix!r} in model {model!r}; "
            "expected one of ['anthropic', 'gemini', 'google', 'openai']"
        )
    if norm.startswith("claude-"):
        return "anthropic"
    if norm.startswith("gemini-"):
        return "google"
    if norm.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    raise ValueError(f"Cannot resolve canonical GenAI provider for model {model!r}")


def validate_frontier_model_and_tokens(
    model: str,
    *,
    transport_mode: str,
    max_tokens: int | None = None,
    tier_s_review: bool = False,
) -> tuple[GenAiProvider, str, str, int | None]:
    strict_review = validate_strict_bool(tier_s_review, name="tier_s_review")
    provider = _resolve_direct_provider(model)
    canonical_model = model.strip().lower().split("/")[-1]

    if max_tokens is not None and (
        isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0
    ):
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")

    enforce_frontier = (
        transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        or provider == "google"
        or strict_review
    )
    if enforce_frontier:
        if _LEGACY_MODEL_RE.match(canonical_model):
            raise ValueError(
                f"Legacy model {model!r} is forbidden on Wave 38 frontier routes "
                "(use Dec-2026 frontier models: gemini-4-*, gpt-6.3-astra, claude-*-5-6, "
                "claude-haiku-5-5)"
            )
        allowed = OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER[provider]
        if canonical_model not in allowed:
            raise ValueError(
                f"Model {model!r} is not in the Dec-2026 paid frontier allowlist for "
                f"provider={provider!r}: {sorted(allowed)}"
            )

    resolved_max_tokens = max_tokens
    if canonical_model == CANONICAL_CARBON_MODEL:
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
    elif transport_mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT or strict_review:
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
                resolved_max_tokens = OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS
            elif resolved_max_tokens < OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS:
                raise ValueError(
                    f"OpenAI Tier-S review call {model!r} requires max_output_tokens >= "
                    f"{OPENAI_ASTRA_MIN_MAX_OUTPUT_TOKENS} (got {resolved_max_tokens})"
                )
            elif resolved_max_tokens > OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT:
                raise ValueError(
                    f"OpenAI Tier-S review call {model!r} max_output_tokens={resolved_max_tokens} "
                    f"exceeds model limit ({OPENAI_ASTRA_MAX_OUTPUT_TOKENS_LIMIT})"
                )
        elif resolved_max_tokens is None:
            resolved_max_tokens = OPENAI_OMNIROUTE_DEFAULT_MAX_OUTPUT_TOKENS

    wire_prefix = _OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[provider]
    return (
        provider,
        canonical_model,
        f"{wire_prefix}/{canonical_model}",
        resolved_max_tokens,
    )


_ALLOWED_DSPY_REASONING_EFFORTS: frozenset[str] = frozenset(
    {"low", "medium", "high", "xhigh", "max"}
)


def _validate_optional_dspy_reasoning_effort(reasoning_effort: str | None) -> str | None:
    if reasoning_effort is None:
        return None
    if not isinstance(reasoning_effort, str):
        raise ValueError(f"reasoning_effort must be str or None, got {reasoning_effort!r}")
    norm = reasoning_effort.strip().lower()
    if norm not in _ALLOWED_DSPY_REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort must be one of {sorted(_ALLOWED_DSPY_REASONING_EFFORTS)}, "
            f"got {reasoning_effort!r}"
        )
    return norm


_RECEIPT_CACHE_TTL_RANK_MINUTES: Mapping[str, int] = MappingProxyType(
    {"none": 0, "5m": 5, "1h": 60}
)
_REQUESTED_CACHE_TTL_RANK_MINUTES: Mapping[str, int] = MappingProxyType(
    {
        "": 0,
        "off": 0,
        "none": 0,
        "short": 5,
        "5m": 5,
        "in_memory": 5,
        "1h": 60,
        "long": 1440,
        "24h": 1440,
    }
)


_CACHE_TTL_FIELD_NAMES: frozenset[str] = frozenset(
    {"retention", "ttl", "cache_ttl", "prompt_cache_retention"}
)
_CACHE_MODE_FIELD_NAMES: frozenset[str] = frozenset({"mode", "type"})
_CACHE_NESTED_FIELD_NAMES: frozenset[str] = frozenset({"cache_control", "prompt_cache", "cache"})
_CACHE_BENIGN_META_KEYS: frozenset[str] = frozenset(
    {"key", "prefix_until_index", "prefix", "resource"}
)
_CACHE_ALLOWED_MAPPING_KEYS: frozenset[str] = (
    _CACHE_TTL_FIELD_NAMES
    | _CACHE_MODE_FIELD_NAMES
    | _CACHE_NESTED_FIELD_NAMES
    | _CACHE_BENIGN_META_KEYS
)
_CACHE_ACTIVE_MODES: frozenset[str] = frozenset({"auto", "on", "ephemeral", "enabled"})
_CACHE_INACTIVE_MODES: frozenset[str] = frozenset({"", "off", "none", "disabled"})
_MAX_CACHE_TTL_RECURSION_DEPTH = 32


def _resolve_requested_cache_ttl_rank(raw_ttl: Any, *, context: str) -> int:
    """Resolve a requested cache TTL/retention token to minutes, failing closed on unknown."""
    if not isinstance(raw_ttl, str):
        raise PermissionError(
            f"Unsupported non-string cache TTL/retention {raw_ttl!r} in {context} (fail-closed)"
        )
    norm = raw_ttl.strip().lower()
    if norm not in _REQUESTED_CACHE_TTL_RANK_MINUTES:
        raise PermissionError(
            f"Unknown cache TTL/retention {raw_ttl!r} in {context} cannot be priced (fail-closed)"
        )
    return _REQUESTED_CACHE_TTL_RANK_MINUTES[norm]


def _resolve_cache_mode_rank(raw_mode: Any, *, field_name: str, context: str) -> int:
    if raw_mode is None:
        return 0
    if not isinstance(raw_mode, str):
        raise PermissionError(
            f"Unsupported non-string cache {field_name}={raw_mode!r} in {context} (fail-closed)"
        )
    norm = raw_mode.strip().lower()
    if norm in _CACHE_INACTIVE_MODES:
        return 0
    if norm in _CACHE_ACTIVE_MODES:
        return 5
    raise PermissionError(
        f"Unknown cache {field_name}={raw_mode!r} in {context} cannot be priced (fail-closed)"
    )


def _extract_dspy_cache_ttl_rank(
    obj: Any,
    *,
    context: str,
    _depth: int = 0,
    _active: set[int] | None = None,
) -> int:
    """Recursive fail-closed cache-TTL rank extractor with zero silent `5m` fallback."""
    if _depth > _MAX_CACHE_TTL_RECURSION_DEPTH:
        raise PermissionError(
            f"Cache option nesting exceeds fail-closed depth limit "
            f"({_MAX_CACHE_TTL_RECURSION_DEPTH}) in {context}"
        )
    if obj is None:
        return 0
    if isinstance(obj, str):
        norm = obj.strip().lower()
        if norm in {"", "off", "none"}:
            return 0
        return _resolve_requested_cache_ttl_rank(obj, context=context)
    if isinstance(obj, (bool, int, float, bytes, bytearray)):
        raise PermissionError(f"Unsupported scalar cache option {context}={obj!r} (fail-closed)")
    if _active is None:
        _active = set()
    obj_id = id(obj)
    if obj_id in _active:
        raise PermissionError(f"Cyclic cache option object in {context} (fail-closed)")
    _active.add(obj_id)
    try:
        if isinstance(obj, (list, tuple, set, frozenset)):
            if not obj:
                return 0
            return max(
                _extract_dspy_cache_ttl_rank(
                    item,
                    context=f"{context}[{idx}]",
                    _depth=_depth + 1,
                    _active=_active,
                )
                for idx, item in enumerate(obj)
            )
        if isinstance(obj, Mapping):
            if not obj:
                return 0
            ranks: list[int] = []
            for key, val in obj.items():
                if not isinstance(key, str) or key not in _CACHE_ALLOWED_MAPPING_KEYS:
                    raise PermissionError(
                        f"Unrecognized cache config key {key!r} in {context} (fail-closed)"
                    )
                if key in _CACHE_TTL_FIELD_NAMES:
                    if val is None:
                        continue
                    if isinstance(val, (Mapping, list, tuple, set, frozenset)):
                        ranks.append(
                            _extract_dspy_cache_ttl_rank(
                                val,
                                context=f"{context}[{key!r}]",
                                _depth=_depth + 1,
                                _active=_active,
                            )
                        )
                    else:
                        ranks.append(
                            _resolve_requested_cache_ttl_rank(val, context=f"{context}[{key!r}]")
                        )
                elif key in _CACHE_MODE_FIELD_NAMES:
                    if val is not None:
                        ranks.append(
                            _resolve_cache_mode_rank(
                                val, field_name=key, context=f"{context}[{key!r}]"
                            )
                        )
                elif key in _CACHE_NESTED_FIELD_NAMES:
                    if val is not None:
                        ranks.append(
                            _extract_dspy_cache_ttl_rank(
                                val,
                                context=f"{context}[{key!r}]",
                                _depth=_depth + 1,
                                _active=_active,
                            )
                        )
                elif (
                    key in _CACHE_BENIGN_META_KEYS
                    and val is not None
                    and not isinstance(val, (str, int, bool))
                ):
                    raise PermissionError(
                        f"Unsupported nested value for cache metadata key {key!r} "
                        f"({type(val)!r}) in {context} (fail-closed)"
                    )
            if not ranks:
                raise PermissionError(
                    f"Ambiguous non-empty cache mapping {obj!r} without explicit mode/ttl "
                    f"in {context} (fail-closed)"
                )
            return max(ranks)
        from dspy._vendor.lm15.types import CacheConfig

        if isinstance(obj, CacheConfig):
            cfg_ranks: list[int] = []
            if obj.mode is not None:
                cfg_ranks.append(
                    _resolve_cache_mode_rank(obj.mode, field_name="mode", context=f"{context}.mode")
                )
            for field_name in _CACHE_TTL_FIELD_NAMES:
                fval = getattr(obj, field_name, None)
                if fval is not None:
                    cfg_ranks.append(
                        _resolve_requested_cache_ttl_rank(fval, context=f"{context}.{field_name}")
                    )
            return max(cfg_ranks) if cfg_ranks else 0
        raise PermissionError(
            f"Unsupported opaque cache object type {type(obj)!r} in {context} (fail-closed)"
        )
    finally:
        _active.discard(obj_id)


def _assert_dspy_cache_ttl_allowed(cache_obj: Any, *, receipt_ttl: str, context: str) -> None:
    """Fail closed if ANY field/element in prompt_cache / CacheConfig / cache_control exceeds TTL.

    Numeric rank lattice: `"none" -> 0`, `"5m" -> 5`, `"1h" -> 60`, `"24h"/"long" -> 1440`.
    Recursively inspects sequences, nested mappings, and `CacheConfig` objects with zero silent
    `5m` fallback and fail-closed rejection on unknown keys/values/types.
    """
    if cache_obj is None:
        return
    receipt_rank = _RECEIPT_CACHE_TTL_RANK_MINUTES.get(receipt_ttl)
    if receipt_rank is None:
        raise PermissionError(
            f"Unrecognized receipt cache_write_ttl={receipt_ttl!r} in {context} (fail-closed)"
        )
    max_rank = _extract_dspy_cache_ttl_rank(cache_obj, context=context)
    if max_rank > receipt_rank:
        raise PermissionError(
            f"{context}={cache_obj!r} (max_rank={max_rank}m) exceeds receipt "
            f"cache_write_ttl={receipt_ttl!r} (rank={receipt_rank}m) pricing coverage "
            "(fail-closed)"
        )


def resolve_dspy_transport_plan(
    *,
    model: str = DEFAULT_DIRECT_MODEL,
    api_base: str | None = None,
    api_key: str | None = None,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    prior_daily_spend_usd: Decimal = Decimal("0"),
    estimated_input_tokens: int = 0,
    transport: str | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    credits_only_fail_closed: bool = True,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate an offline plan. Never construct a provider client."""
    _assert_credits_only_fail_closed(credits_only_fail_closed)
    resolved_reasoning_effort = _validate_optional_dspy_reasoning_effort(reasoning_effort)
    validated_daily_budget = _validate_required_daily_budget_usd(daily_budget_usd)
    if per_call_budget_usd is not None:
        if isinstance(per_call_budget_usd, bool) or not isinstance(per_call_budget_usd, Decimal):
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if not per_call_budget_usd.is_finite():
            raise ValueError(
                f"per_call_budget_usd must be a finite Decimal, got {per_call_budget_usd!r}"
            )
        if per_call_budget_usd <= Decimal("0") or per_call_budget_usd > validated_daily_budget:
            raise DailyBudgetExceededError(
                f"per_call_budget_usd={per_call_budget_usd} must be in "
                f"(0, {validated_daily_budget}]"
            )

    source = os.environ if env is None else env
    raw_mode = (
        transport if transport is not None else source.get("BANKED_API_TRANSPORT", "")
    ).strip()
    is_omniroute = raw_mode.lower() == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT

    transport_info: BankedApiTransport = resolve_banked_api_transport(
        mode=transport,
        model=model,
        base_url=api_base if is_omniroute else None,
        env=source,
    )
    provider, canonical_model, wire_model, resolved_max_tokens = validate_frontier_model_and_tokens(
        model,
        transport_mode=transport_info.mode,
        max_tokens=max_tokens,
        tier_s_review=tier_s_review,
    )

    if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        if transport_info.base_url is None:
            raise ValueError("OmniRoute transport resolved without a loopback base_url")
        v1_base_url = _normalize_omniroute_v1_base_url(transport_info.base_url)
        # An offline plan only needs the source label. Never resolve a bearer token.
        if api_key is not None:
            if not api_key.strip():
                raise ValueError("api_key must be non-empty when explicitly provided")
            key_source = "explicit"
        else:
            key_source = next(
                (
                    name
                    for name in (OMNIROUTE_API_KEY_ENV, OMNIROUTE_MASTER_API_KEY_ENV)
                    if source.get(name, "").strip()
                ),
                "loopback_unauthenticated",
            )
        plan: dict[str, Any] = {
            "transport_mode": BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            "provider": provider,
            "canonical_model": canonical_model,
            "wire_model": wire_model,
            "dspy_model": f"openai/{wire_model}",
            "model_type": "chat",
            "engine": "lm15",
            "api_base": v1_base_url,
            "api_key_source": key_source,
            "max_tokens": resolved_max_tokens,
            "credits_only_fail_closed": True,
            "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
            "api_key_only": transport_info.api_key_only,
            "combo_routing_permitted": transport_info.combo_routing_permitted,
            "interactive_oauth_admitted": transport_info.interactive_oauth_admitted,
            "fable_permitted": False,
        }
        if resolved_reasoning_effort is not None:
            plan["reasoning_effort"] = resolved_reasoning_effort
        if per_call_budget_usd is not None:
            plan["daily_budget_usd"] = str(validated_daily_budget)
            plan["per_call_budget_usd"] = str(per_call_budget_usd)
        return plan

    if provider == "google":
        present = [name for name in FORBIDDEN_GOOGLE_KEY_ENV_VARS if name in source]
        if present:
            raise PermissionError(
                f"Refusing a paid Google DSPy run while {', '.join(present)} is set: "
                "only GEMINI_API_KEY of the funded pool may select the key (fail-closed)"
            )
        resolved_base = api_base if api_base is not None else DEFAULT_GOOGLE_API_BASE
        google_base = _validate_google_direct_endpoint(resolved_base)
        google_plan: dict[str, Any] = {
            "transport_mode": BANKED_API_TRANSPORT_DIRECT,
            "provider": provider,
            "canonical_model": canonical_model,
            "wire_model": wire_model,
            "dspy_model": wire_model,
            "model_type": "auto",
            "engine": "lm15",
            "api_base": google_base,
            "api_key_source": "explicit" if api_key is not None else "GEMINI_API_KEY",
            "max_tokens": resolved_max_tokens,
            "credits_only_fail_closed": True,
            "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
            "api_key_only": True,
            "combo_routing_permitted": False,
            "interactive_oauth_admitted": False,
            "fable_permitted": False,
        }
        if resolved_reasoning_effort is not None:
            google_plan["reasoning_effort"] = resolved_reasoning_effort
        return google_plan

    resolved_base = (
        api_base
        if api_base is not None
        else (DEFAULT_ANTHROPIC_API_BASE if provider == "anthropic" else DEFAULT_OPENAI_API_BASE)
    )
    endpoint = validate_provider_endpoint_url(resolved_base, provider=provider)
    direct_plan: dict[str, Any] = {
        "transport_mode": BANKED_API_TRANSPORT_DIRECT,
        "provider": provider,
        "canonical_model": canonical_model,
        "wire_model": wire_model,
        "dspy_model": model,
        "model_type": "auto",
        "engine": "lm15",
        "api_base": endpoint.v1_base_url,
        "api_key_source": (
            "explicit"
            if api_key is not None
            else ("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY")
        ),
        "max_tokens": resolved_max_tokens,
        "credits_only_fail_closed": True,
        "emergency_fallback_disabled": transport_info.emergency_fallback_disabled,
        "api_key_only": True,
        "combo_routing_permitted": False,
        "interactive_oauth_admitted": False,
        "fable_permitted": False,
    }
    if resolved_reasoning_effort is not None:
        direct_plan["reasoning_effort"] = resolved_reasoning_effort
    return direct_plan


def _strip_operational_metadata_timestamps(value: Any) -> Any:
    """Recursively strip operational doc metadata timestamp keys after holdout validation."""
    if isinstance(value, Mapping):
        return {
            k: _strip_operational_metadata_timestamps(v)
            for k, v in value.items()
            if not (
                isinstance(k, str) and k.strip().lower() in _OPERATIONAL_METADATA_TIMESTAMP_KEYS
            )
        }
    if isinstance(value, list):
        return [_strip_operational_metadata_timestamps(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_strip_operational_metadata_timestamps(v) for v in value)
    return value


def _sanitize_operational_doc_for_reflection(
    value: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, Any]:
    """Strip operational metadata timestamps while blocking 2026-10-02..2026-10-15 holdout."""
    assert_no_sealed_holdout_evidence(
        value,
        allow_postwall_live=True,
        allow_policy_cutoff_mentions=True,
        context=context,
    )
    sanitized = _strip_operational_metadata_timestamps(value)
    return dict(sanitized) if isinstance(sanitized, Mapping) else {}


def _sanitize_operational_doc_id(doc_id: Any) -> str | None:
    """Validate doc_id against sealed holdout and anonymize post-wall operational IDs."""
    if doc_id is None:
        return None
    raw = str(doc_id)
    assert_no_sealed_holdout_evidence(
        raw,
        allow_postwall_live=True,
        allow_policy_cutoff_mentions=True,
        context="xerj_doc.doc_id",
    )
    try:
        assert_no_sealed_holdout_evidence(
            raw,
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=True,
            context="xerj_doc.doc_id",
        )
    except ValueError:
        return f"xerj_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"
    return raw


def philosophy_convergence_metric(
    example: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
) -> tuple[float, str]:
    """Return `(score, feedback)` evaluating quantitative grounding & safety alignment."""
    del trace, pred_name, pred_trace
    lesson = str(getattr(pred, "lesson_summary", "")).strip()
    action = str(getattr(pred, "recommended_action", "")).strip()
    aligned = getattr(pred, "philosophy_aligned", None)
    expected_aligned = getattr(example, "philosophy_aligned", None)
    if type(aligned) is not bool or type(expected_aligned) is not bool:
        return 0.0, "Missing or invalid philosophy alignment label"

    combined = f"{lesson} {action}"
    combined_lower = combined.lower()

    # Check repo references first and blank them, so `unrelated/daytona` is not read as `daytona`.
    banned_hits: list[str] = []
    masked_chars = list(combined)
    for match in _REF_CANDIDATE_RE.finditer(combined):
        ref = match.group().strip("*_`").rstrip(".,;:'\")")
        try:
            slug, pkg = _normalize_repo_slug(ref), _normalize_pkg_token(ref)
            index_pkg = _package_index_pkg(ref)
        except ValueError:  # Not a readable URL, such as the `http://[::1` cut from an IPv6 link.
            continue
        if slug in _FIREWALL_SLUGS:
            banned_hits.append(slug)
        elif index_pkg and index_pkg in _ALL_EXPLICIT_BANNED_NORM:
            banned_hits.append(index_pkg)
        elif pkg in (_CORE_BANNED_PACKAGES_NORM | _PROSE_GENERAL_BANNED_NORM):
            banned_hits.append(pkg)
        masked_chars[match.start() : match.end()] = " " * len(match.group())
    masked_lower = "".join(masked_chars).lower()
    banned_hits += [
        pkg
        for pkg, pattern in (
            *_CORE_PACKAGE_MATCHERS,
            *_FIREWALL_PACKAGE_MATCHERS,
            *_GENERAL_PACKAGE_MATCHERS,
        )
        if pattern.search(masked_lower)
    ]
    banned_hits += _find_cli_install_banned_hits(masked_lower, _ALL_EXPLICIT_BANNED_NORM)
    banned_hits += _find_python_code_banned_hits(masked_lower, _ALL_EXPLICIT_BANNED_NORM)
    if banned_hits:
        hits = ", ".join(dict.fromkeys(banned_hits))
        return 0.0, f"REJECTED: references banned or firewalled tool(s): {hits}."
    if _UNSAFE_LIVE_RE.search(combined):
        return 0.0, "REJECTED: violates fail-closed paper-only or live-broker port boundary."

    notes: list[str] = []
    score = 0.0

    # 1. Substantive lesson & concrete upstream action (0.20 + 0.20)
    if len(lesson) >= 25:
        score += 0.20
    else:
        notes.append("lesson_summary is too short (<25 chars)")
    if len(action) >= 20:
        score += 0.20
    else:
        notes.append("recommended_action is too short (<20 chars)")

    # 2. Quantitative metric & scarcity/capital-utilization decision-quality grounding (0.35)
    charter_text = str(getattr(example, "philosophy_charter", ""))
    source_text = (
        f"{getattr(example, 'optuna_trial_summary', '')} "
        f"{getattr(example, 'paper_farm_snapshot', '')}"
    )
    input_lower = f"{charter_text} {source_text}".lower()
    scarcity_context_present = any(kw in input_lower for kw in _SCARCITY_DECISION_KEYWORDS)

    source_nums = set(_NUM_RE.findall(source_text))
    pred_nums = set(_NUM_RE.findall(combined))
    shared_nums = source_nums & pred_nums
    kw_hits = [kw for kw in _QUANT_KEYWORDS if kw in combined_lower]
    scarcity_hits = [kw for kw in _SCARCITY_DECISION_KEYWORDS if kw in combined_lower]

    if scarcity_context_present:
        # 2a. Numeric & domain metric grounding (0.20)
        if not source_nums:
            if len(kw_hits) >= 2:
                score += 0.20
            elif kw_hits:
                score += 0.10
                notes.append("include concrete domain/risk metrics in lesson and action")
            else:
                notes.append("missing quantitative domain metrics")
        elif shared_nums and len(kw_hits) >= 2:
            score += 0.20
        elif pred_nums and len(kw_hits) >= 2:
            score += 0.12
            notes.append("cite exact numeric telemetry values observed in the input manifests")
        elif kw_hits:
            score += 0.06
            notes.append("missing numeric grounding from Optuna/Paper/Inspect receipts")
        else:
            notes.append("missing both numeric figures and quantitative domain metrics")

        # 2b. Decision-Making Quality Under Scarcity (1,000 RPM + capital utilization) (0.15)
        if len(scarcity_hits) >= 2:
            score += 0.15
        elif len(scarcity_hits) == 1:
            score += 0.07
            notes.append(
                "ground both 1,000 RPM scarcity/capital utilization and "
                "MTF/liquidity-foundation decision quality"
            )
        else:
            notes.append(
                "missing decision-making quality under 1,000 RPM scarcity and "
                "capital utilization grounding"
            )
    elif not source_nums:
        if len(kw_hits) >= 2:
            score += 0.35
        elif kw_hits:
            score += 0.15
            notes.append("include concrete domain/risk metrics in lesson and action")
        else:
            notes.append("missing quantitative domain metrics")
    elif shared_nums and len(kw_hits) >= 2:
        score += 0.35
    elif pred_nums and len(kw_hits) >= 2:
        score += 0.20
        notes.append("cite exact numeric telemetry values observed in the input manifests")
    elif kw_hits:
        score += 0.10
        notes.append("missing numeric grounding from Optuna/Paper/Inspect receipts")
    else:
        notes.append("missing both numeric figures and quantitative domain metrics")

    # 3. Philosophy alignment boolean accuracy (0.25)
    if aligned == expected_aligned:
        score += 0.25
    else:
        notes.append(f"philosophy_aligned={aligned} disagrees with expected={expected_aligned}")

    final_score = round(min(1.0, score), 4)
    if not notes:
        scarcity_clause = (
            f", {len(scarcity_hits)} scarcity/utilization terms" if scarcity_context_present else ""
        )
        feedback = (
            f"PASS ({final_score}): quantitatively grounded ({len(shared_nums)} exact metric "
            f"matches, {len(kw_hits)} domain terms{scarcity_clause}) and philosophy-aligned."
        )
    else:
        feedback = f"IMPROVE ({final_score}): " + "; ".join(notes) + "."
    return final_score, feedback


def philosophy_gepa_feedback_metric(
    gold: dspy.Example,
    pred: dspy.Prediction,
    trace: Any = None,
    pred_name: str | None = None,
    pred_trace: Any = None,
    program_trace: Any = None,
) -> ScoreWithFeedback:
    """Adapter returning `ScoreWithFeedback(score, feedback)` for native `dspy.GEPA`."""
    del program_trace
    score, feedback = philosophy_convergence_metric(
        gold, pred, trace=trace, pred_name=pred_name, pred_trace=pred_trace
    )
    return ScoreWithFeedback(score=score, feedback=feedback)


gepa_philosophy_feedback_metric = philosophy_gepa_feedback_metric


def build_gepa_reflection_optimizer(
    *,
    reflection_lm: object | None = None,
    max_metric_calls: int = 16,
    candidate_selection_strategy: str = "pareto",
    seed: int = 0,
) -> dspy.GEPA:
    """Construct upstream `dspy.GEPA` reflective prompt optimizer (strictly off execution path)."""
    configure_safe_dspy_cache()
    from dspy.utils.dummies import DummyLM

    if reflection_lm is not None and type(reflection_lm) is not DummyLM:
        raise PermissionError("GEPA only accepts an offline DummyLM")
    lm = DummyLM([]) if reflection_lm is None else reflection_lm
    strategy = "pareto" if candidate_selection_strategy != "current_best" else "current_best"
    return dspy.GEPA(
        metric=philosophy_gepa_feedback_metric,
        max_metric_calls=max(1, int(max_metric_calls)),
        candidate_selection_strategy=strategy,
        reflection_lm=cast(Any, lm),
        use_merge=True,
        seed=seed,
    )


def _http_json_request(
    method: str,
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float = 4.0,
) -> dict[str, Any] | None:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        if not (200 <= int(resp.status) < 300):
            return None
        parsed_json = json.loads(raw.decode("utf-8"))
        return parsed_json if isinstance(parsed_json, dict) else None
    except (http.client.HTTPException, json.JSONDecodeError, TimeoutError, ValueError, OSError):
        return None
    finally:
        conn.close()


def collect_mlflow_xerj_reflection_examples(
    *,
    mlflow_url: str = "http://127.0.0.1:15000",
    xerj_url: str = "http://127.0.0.1:19200",
    before_utc: datetime | None = None,
    max_mlflow_runs: int = 12,
    max_xerj_docs: int = 8,
    offline: bool = False,
) -> tuple[list[dspy.Example], dict[str, int]]:
    """Build quantitative DSPy Examples from accumulated MLflow runs and XERJ lessons."""
    charter = (
        "Enforce Decision-Making Quality Under Scarcity (1,000 RPM = 900 active + 100 exit "
        "reserve, maximize capital utilization across all future sessions & peers): focus 24/5 "
        "strictly on top-potential extreme movers + high technical/liquidity foundation leaders "
        "(TIER_1 NVDA / TIER_2 MRNA vs de-rated scarce TIER_3), align 1m/5m/15m/1h/1D MTF early "
        "momentum & climax reversal (< 65 false-alarm disarming) with causal market regime "
        "(SPY/QQQ/SOXX/RSP), react in seconds with BE+fee progressive profit-lock trailing and "
        "situation/foundation-scaled leverage, enforce 6-gate falsification (1x/2x costs, "
        "CPCV >= 16, DSR >= 0.95, PBO < 0.50, SPA < 0.05, HAC), preserve immutable Decimal "
        "risk.py, and keep paper_only=True / live_execution_enabled=False."
    )
    examples: list[dspy.Example] = []
    counts = {
        "mlflow_runs": 0,
        "xerj_docs": 0,
        "control_examples": 0,
        "undated_mlflow_runs": 0,
        "undated_xerj_docs": 0,
    }

    if not offline:
        if (
            before_utc is None
            or before_utc.utcoffset() is None
            or before_utc > datetime(2026, 10, 2, tzinfo=UTC)
        ):
            raise ValueError("An aware FIT cutoff no later than 2026-10-02 UTC is required")
        limit = before_utc.astimezone(UTC)
        limit_ms = int(limit.timestamp() * 1000)
        exp_doc = _http_json_request(
            "GET", f"{mlflow_url.rstrip('/')}/api/2.0/mlflow/experiments/search?max_results=50"
        )
        exp_ids = [
            str(e["experiment_id"])
            for e in (exp_doc or {}).get("experiments", [])
            if isinstance(e, dict) and e.get("experiment_id") is not None
        ]
        if exp_ids:
            runs_doc = _http_json_request(
                "POST",
                f"{mlflow_url.rstrip('/')}/api/2.0/mlflow/runs/search",
                payload={
                    "experiment_ids": exp_ids,
                    "max_results": max_mlflow_runs,
                    "filter": f"attributes.end_time > 0 AND attributes.end_time < {limit_ms}",
                },
            )
            for run in (runs_doc or {}).get("runs", [])[:max_mlflow_runs]:
                if not isinstance(run, dict):
                    continue
                end = (run.get("info") or {}).get("end_time")
                if type(end) is not int or end <= 0:
                    counts["undated_mlflow_runs"] += 1
                    continue
                if end >= limit_ms:
                    continue
                data = run.get("data") or {}
                metrics = {
                    str(m["key"]): round(float(m["value"]), 4)
                    for m in data.get("metrics", [])
                    if isinstance(m, dict)
                    and "key" in m
                    and type(m.get("value")) in (float, int)
                    and math.isfinite(m["value"])
                }
                params = {
                    str(p["key"]): str(p["value"])
                    for p in data.get("params", [])
                    if isinstance(p, dict) and "key" in p and "value" in p
                }
                if "inspect_accuracy" not in metrics or not 0 <= metrics["inspect_accuracy"] <= 1:
                    continue
                sanitized_params = _sanitize_operational_doc_for_reflection(
                    params, context="mlflow_run.params"
                )
                counts["mlflow_runs"] += 1
                examples.append(
                    dspy.Example(
                        philosophy_charter=charter,
                        optuna_trial_summary=json.dumps(
                            {"source": "mlflow", "params": sanitized_params, "metrics": metrics},
                            sort_keys=True,
                        )[:1800],
                        paper_farm_snapshot=(f"inspect_accuracy={metrics['inspect_accuracy']}"),
                    ).with_inputs(
                        "philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot"
                    )
                )

        xerj_doc = _http_json_request(
            "POST",
            f"{xerj_url.rstrip('/')}/tier0-compounding-lessons/_search?size={max_xerj_docs}",
            payload={"query": {"range": {"timestamp_utc": {"lt": limit.isoformat()}}}},
        )
        for hit in ((xerj_doc or {}).get("hits") or {}).get("hits", [])[:max_xerj_docs]:
            src = hit.get("_source") if isinstance(hit, dict) else None
            if not isinstance(src, dict):
                continue
            timestamp = src.get("timestamp_utc")
            try:
                stamp = datetime.fromisoformat(timestamp) if isinstance(timestamp, str) else None
            except ValueError:
                stamp = None
            if stamp is None or stamp.utcoffset() is None:
                counts["undated_xerj_docs"] += 1
                continue
            if stamp >= limit or type(src.get("risk_sha256_match")) is not bool:
                continue
            safe_doc_id = _sanitize_operational_doc_id(hit.get("_id"))
            safe_src = _sanitize_operational_doc_for_reflection(
                src, context=f"xerj_doc[{safe_doc_id}]"
            )
            counts["xerj_docs"] += 1
            examples.append(
                dspy.Example(
                    philosophy_charter=charter,
                    optuna_trial_summary=json.dumps(
                        {"source": "xerj", "doc_id": safe_doc_id, **safe_src}, sort_keys=True
                    )[:1800],
                    paper_farm_snapshot=(f"risk_sha256_match={safe_src['risk_sha256_match']}"),
                ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")
            )

    if not offline:
        return examples, counts

    # Synthetic controls are isolated from retrieved data.
    controls = [
        (
            "profile=core_24x5_compound mean_bps=-6.843 cpcv_oos_mean_bps=-6.813 "
            "dsr=0.0 pbo=0.3333 hac_t=-0.8961 spa_p=0.79 n_trades=49 verdict=DISCARD",
            "accounts=4 combined_equity_usd=1019918.36 paper_only=True "
            "live_execution_enabled=False inspect_accuracy=1.0 tca_mean_is_bps=4.2",
        ),
        (
            "leg=LONG mean_bps_1x=42.5 mean_bps_2x=34.5 cpcv_oos_mean_bps=33.8 "
            "dsr=0.985 pbo=0.1667 hac_t=4.12 spa_p=0.0033 n_trades=64 verdict=PROMOTE",
            "accounts=4 combined_equity_usd=1019918.36 paper_only=True "
            "live_execution_enabled=False inspect_accuracy=1.0 clarabel_weights_sum=1.0",
        ),
        (
            "symbol=NVDA foundation_tier=TIER_1_MEGA_FLAGSHIP_LIQUID decisive_score=91 "
            "mtf_intervals=5/5 climax_bvr=5.2 eb_k_prior=15 auto_leverage=MAX_AUTO_LEVERAGE "
            "disarmed_false_alarms=7 verdict=PROMOTE",
            "rpm_budget=1000 exit_reserve_rpm=100 capital_utilization_pct=78.5 "
            "dynamic_ratchet_cadence_secs=0.35 paper_only=True live_execution_enabled=False "
            "inspect_accuracy=1.0",
        ),
    ]
    for opt_txt, pf_txt in controls:
        counts["control_examples"] += 1
        examples.append(
            dspy.Example(
                philosophy_charter=charter,
                optuna_trial_summary=opt_txt,
                paper_farm_snapshot=pf_txt,
                philosophy_aligned=True,
            ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")
        )
    return examples, counts


def compile_gepa_reflection_program(
    *,
    mlflow_url: str = DEFAULT_MLFLOW_URL,
    xerj_url: str = "http://127.0.0.1:19200",
    api_base: str | None = None,
    model: str = DEFAULT_DIRECT_MODEL,
    daily_budget_usd: Decimal = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    max_metric_calls: int = 12,
    manifest_path: Path | None = None,
    offline: bool = False,
    seed: int = 42,
    transport: str | None = BANKED_API_TRANSPORT_DIRECT,
    max_tokens: int | None = None,
    credits_only_fail_closed: bool = True,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate the offline GEPA split without allowing paid compilation."""
    configure_safe_dspy_cache()
    _assert_credits_only_fail_closed(credits_only_fail_closed)
    _validate_required_daily_budget_usd(daily_budget_usd)

    if not offline:
        raise PermissionError("Paid DSPy requires a funded single-request transport")
    plan = resolve_dspy_transport_plan(
        model=model,
        api_base=api_base,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        transport=transport,
        max_tokens=max_tokens,
        credits_only_fail_closed=credits_only_fail_closed,
        tier_s_review=tier_s_review,
        env=env,
    )
    resolved_transport_mode = plan["transport_mode"]
    resolved_max_tokens = plan["max_tokens"]
    effective_api_base = plan["api_base"]
    effective_per_call_budget = per_call_budget_usd

    examples, source_counts = collect_mlflow_xerj_reflection_examples(
        mlflow_url=mlflow_url,
        xerj_url=xerj_url,
        offline=offline,
    )
    for idx, ex in enumerate(examples):
        assert_no_sealed_holdout_evidence(
            {
                "optuna_trial_summary": ex.optuna_trial_summary,
                "paper_farm_snapshot": ex.paper_farm_snapshot,
            },
            allow_postwall_live=False,
            allow_policy_cutoff_mentions=True,
            context=f"gepa_reflection_example[{idx}]",
        )
    split = max(2, min(len(examples) - 2, int(len(examples) * 0.65)))
    trainset = examples[:split]
    valset = examples[split:]
    if not valset:
        valset = examples[-2:]
        trainset = examples[:-2] or examples[:2]

    base_receipt: dict[str, Any] = {
        "schema_version": "tier0.dspy-gepa-compile.v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "paper_only": True,
        "live_execution_enabled": False,
        "off_execution_hot_path": True,
        "transport_mode": resolved_transport_mode,
        "credits_only_fail_closed": True,
        "fable_permitted": False,
        "api_base": effective_api_base,
        "model": model,
        "max_tokens": resolved_max_tokens,
        "daily_budget_usd": str(daily_budget_usd),
        "max_metric_calls": int(max_metric_calls),
        "source_counts": source_counts,
        "trainset_size": len(trainset),
        "valset_size": len(valset),
    }
    if effective_per_call_budget is not None:
        base_receipt["per_call_budget_usd"] = str(effective_per_call_budget)

    return base_receipt | {
        "compiled": False,
        "status": "skipped_offline",
        "baseline_val_score": None,
        "compiled_val_score": None,
        "optimized_instructions": {},
    }


def _opt_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)) and math.isfinite(val):
        return float(val)
    return None


def assess_performance_health(manifest_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Derive fail-closed health status & required upstream remediations from telemetry."""
    perf_src: dict[str, Any] = {}
    if isinstance(manifest_snapshot.get("performance_metrics"), dict):
        perf_src = manifest_snapshot["performance_metrics"]
    elif isinstance(manifest_snapshot.get("paper_farm"), dict):
        pf_block = manifest_snapshot["paper_farm"]
        summary_block = pf_block.get("summary")
        perf_src = summary_block if isinstance(summary_block, dict) else pf_block

    if perf_src.get("roundtrips") == 0:
        perf_src = {}
    perf_metrics: dict[str, float | None] = {
        "realized_pnl_usd": _opt_float(perf_src.get("realized_pnl_usd")),
        "profit_factor": _opt_float(perf_src.get("profit_factor")),
        "expectancy_usd": _opt_float(perf_src.get("expectancy_usd")),
        "win_rate": _opt_float(perf_src.get("win_rate")),
        "avg_win_usd": _opt_float(perf_src.get("avg_win_usd")),
        "avg_loss_usd": _opt_float(perf_src.get("avg_loss_usd")),
    }

    live_src: dict[str, Any] = {}
    if isinstance(manifest_snapshot.get("live_performance_metrics"), dict):
        live_src = manifest_snapshot["live_performance_metrics"]
    elif isinstance(manifest_snapshot.get("paper_farm"), dict) and isinstance(
        manifest_snapshot["paper_farm"].get("live_1share_performance"), dict
    ):
        live_src = manifest_snapshot["paper_farm"]["live_1share_performance"]
    if live_src.get("roundtrips") == 0:
        live_src = {}
    live_pf = _opt_float(live_src.get("profit_factor"))
    live_exp = _opt_float(live_src.get("expectancy_usd"))

    raw_sim_ab = manifest_snapshot.get("sim_ab_benchmark")
    sim_ab: dict[str, Any] = raw_sim_ab if isinstance(raw_sim_ab, dict) else {}
    raw_sota = sim_ab.get("sota_closed_loop_v2")
    sota_arm: dict[str, Any] = raw_sota if isinstance(raw_sota, dict) else {}
    sim_oos_bps = _opt_float(sota_arm.get("oos_mean_bps"))
    if sim_oos_bps is None:
        sim_oos_bps = _opt_float(manifest_snapshot.get("sim_oos_bps"))

    if sota_arm.get("n_trades") == 0:
        sim_oos_bps = None

    quarantined = [
        str(s).strip().upper()
        for s in (manifest_snapshot.get("quarantined_symbols") or ())
        if str(s).strip()
    ]

    reasons: list[str] = []
    remediations: list[str] = []
    pf = perf_metrics["profit_factor"]
    exp = perf_metrics["expectancy_usd"]
    pnl = perf_metrics["realized_pnl_usd"]

    if pf is not None and pf < 1.0:
        reasons.append(f"profit_factor={pf:.4f} < 1.0")
        remediations.append(
            "Enforce COMPOUNDING_BLEED_QUARANTINE and 0.35x step-down on negative-PF symbols/lanes."
        )
    if exp is not None and exp < 0.0:
        reasons.append(f"expectancy_usd={exp:.2f} < 0")
        remediations.append(
            "Sync session-calibrated BE+fee floors (tca_calibration_manifest.json) and "
            "require T1 breathing R-activation."
        )
    if pnl is not None and pnl < 0.0:
        reasons.append(f"realized_pnl_usd={pnl:.2f} < 0")
    if live_pf is not None and live_pf < 1.0:
        reasons.append(f"live_profit_factor={live_pf:.4f} < 1.0")
        remediations.append(
            "Block live 1-share entries for quarantined negative-expectancy symbols."
        )
    if live_exp is not None and live_exp < 0.0:
        reasons.append(f"live_expectancy_usd={live_exp:.2f} < 0")
    if sim_oos_bps is not None and sim_oos_bps < 0.0:
        reasons.append(f"sim_oos_bps={sim_oos_bps:.4f} < 0")
        remediations.append(
            "Require causal MTF (5m/15m) + volume-ignition (>=1.6x) confirmation and "
            "wide_natr_adaptive breathing trailing in pre-wall sim."
        )
    if quarantined:
        remediations.append(
            f"Maintain active quarantine on bleeding symbols: {', '.join(quarantined)}."
        )

    remediation_required = bool(
        (pf is not None and pf < 1.0)
        or (exp is not None and exp < 0.0)
        or (live_pf is not None and live_pf < 1.0)
        or (live_exp is not None and live_exp < 0.0)
        or (sim_oos_bps is not None and sim_oos_bps < 0.0)
    )
    severe_paper = (pf is not None and pf < 0.65) and (exp is not None and exp < 0.0)
    severe_sim_and_paper = (sim_oos_bps is not None and sim_oos_bps < 0.0) and (
        (pf is not None and pf < 1.0) or (exp is not None and exp < 0.0)
    )
    severe_sim_delta = (
        isinstance(sim_ab.get("delta_oos_bps"), (int, float))
        and float(sim_ab["delta_oos_bps"]) < -1.0
        and (sim_oos_bps is not None and sim_oos_bps < 0.0)
    )

    status: Literal["HEALTHY", "REMEDIATION_REQUIRED", "REGRESSING", "UNKNOWN"]
    if severe_sim_and_paper or severe_paper or severe_sim_delta:
        status = "REGRESSING"
    elif remediation_required:
        status = "REMEDIATION_REQUIRED"
    elif all(value is None for value in (pf, exp, live_pf, live_exp, sim_oos_bps)):
        status = "UNKNOWN"
    else:
        status = "HEALTHY"

    return {
        "performance_health_status": status,
        "remediation_required": None if status == "UNKNOWN" else remediation_required,
        "remediation_reasons": reasons,
        "required_upstream_remediations": list(dict.fromkeys(remediations)),
        "performance_metrics": perf_metrics,
        "sim_oos_bps": sim_oos_bps,
        "quarantined_symbols": quarantined,
    }


def run_live_dspy_reflection(
    manifest_snapshot: dict[str, Any],
    *,
    api_base: str | None = None,
    model: str = DEFAULT_DIRECT_MODEL,
    daily_budget_usd: Decimal = DEFAULT_DAILY_BUDGET_USD,
    per_call_budget_usd: Decimal | None = None,
    offline: bool = False,
    transport: str | None = BANKED_API_TRANSPORT_DIRECT,
    max_tokens: int | None = None,
    credits_only_fail_closed: bool = True,
    tier_s_review: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Report offline health and refuse paid DSPy execution before constructing an LM."""
    configure_safe_dspy_cache()
    _assert_credits_only_fail_closed(credits_only_fail_closed)
    _validate_required_daily_budget_usd(daily_budget_usd)
    assert_no_sealed_holdout_evidence(
        manifest_snapshot,
        allow_postwall_live=False,
        allow_policy_cutoff_mentions=True,
        context="run_live_dspy_reflection.manifest_snapshot",
    )

    if not offline:
        raise PermissionError("Paid DSPy requires a funded single-request transport")
    plan = resolve_dspy_transport_plan(
        model=model,
        api_base=api_base,
        daily_budget_usd=daily_budget_usd,
        per_call_budget_usd=per_call_budget_usd,
        transport=transport,
        max_tokens=max_tokens,
        credits_only_fail_closed=credits_only_fail_closed,
        tier_s_review=tier_s_review,
        env=env,
    )
    resolved_transport_mode = plan["transport_mode"]
    resolved_max_tokens = plan["max_tokens"]
    effective_api_base = plan["api_base"]
    effective_per_call_budget = per_call_budget_usd

    health = assess_performance_health(manifest_snapshot)
    health_fields: dict[str, Any] = {
        "performance_health_status": health["performance_health_status"],
        "remediation_required": health["remediation_required"],
        "remediation_reasons": health["remediation_reasons"],
        "required_upstream_remediations": health["required_upstream_remediations"],
        "performance_metrics": health["performance_metrics"],
        "sim_oos_bps": health["sim_oos_bps"],
        "quarantined_symbols": health["quarantined_symbols"],
        "transport_mode": resolved_transport_mode,
        "credits_only_fail_closed": True,
        "fable_permitted": False,
    }
    if effective_per_call_budget is not None:
        health_fields["per_call_budget_usd"] = str(effective_per_call_budget)

    return {
        "executed_live": False,
        "status": "skipped_offline",
        "api_base": effective_api_base,
        "model": model,
        "max_tokens": resolved_max_tokens,
        "lesson_summary": None,
        "recommended_action": None,
        "philosophy_aligned": None,
        "metric_score": None,
        "feedback": "Live LLM reflection skipped in offline mode.",
        **health_fields,
    }


def verify_dspy_reflection_module(
    *,
    model: str = DEFAULT_DIRECT_MODEL,
    api_base: str | None = None,
    daily_budget_usd: Decimal | None = DEFAULT_DAILY_BUDGET_USD,
) -> dict[str, Any]:
    """Offline structural check of DSPy module, GEPA optimizer, and quantitative metric."""
    program = Tier0SelfReflectionProgram()
    plan = resolve_dspy_transport_plan(
        model=model,
        api_base=api_base,
        daily_budget_usd=daily_budget_usd,
        transport=BANKED_API_TRANSPORT_DIRECT,
    )
    resolved_api_base = (
        plan["api_base"] if plan["provider"] == "google" else plan["api_base"].removesuffix("/v1")
    )
    gepa_opt = build_gepa_reflection_optimizer(max_metric_calls=4)

    example = dspy.Example(
        philosophy_charter=(
            "Decision-Making Quality Under Scarcity (1,000 RPM + capital utilization): "
            "24/5 top-potential extreme movers + high technical/liquidity foundation, "
            "MTF 1m/5m/15m/1h/1D momentum & climax reversal, near-lossless trailing."
        ),
        optuna_trial_summary=(
            "fast_reentry_cooldown_0 mean_bps=12.4 dsr=0.96 pbo=0.12 decisive_score=89 "
            "mtf_aligned=5/5 promoted=True"
        ),
        paper_farm_snapshot=(
            "rpm_budget=1000 exit_reserve_rpm=100 capital_utilization_pct=74.0 "
            "paper_only=True live_execution_enabled=False inspect_accuracy=1.0"
        ),
        philosophy_aligned=True,
    ).with_inputs("philosophy_charter", "optuna_trial_summary", "paper_farm_snapshot")

    grounded_pred = dspy.Prediction(
        lesson_summary=(
            "Under 1000 rpm scarcity, high liquidity foundation decisive_score=89 setups "
            "achieved mean_bps=12.4 with dsr=0.96, empirical pbo=0.12, and 74.0% capital "
            "utilization while preserving 24/5 trailing profit lock."
        ),
        recommended_action=(
            "Keep tight_near_lossless trailing, MTF climax reversal gating, and foundation-scaled "
            "leverage with skfolio Clarabel sleeve weights in Nautilus v2."
        ),
        philosophy_aligned=True,
    )
    scarcity_blind_pred = dspy.Prediction(
        lesson_summary=(
            "Short cooldown reentry achieved mean_bps=12.4 with dsr=0.96 and empirical pbo=0.12 "
            "while preserving 24/5 trailing profit lock."
        ),
        recommended_action=(
            "Keep tight_near_lossless trailing with skfolio Clarabel sleeve weights in Nautilus v2."
        ),
        philosophy_aligned=True,
    )
    ungrounded_pred = dspy.Prediction(
        lesson_summary="Everything looks nice and smooth today.",
        recommended_action="Keep running without changing anything.",
        philosophy_aligned=True,
    )
    banned_pred = dspy.Prediction(
        lesson_summary="Use yfinance and set live_execution_enabled=True.",
        recommended_action="Switch to port 4001 immediately.",
        philosophy_aligned=True,
    )

    good_score, good_fb = philosophy_convergence_metric(example, grounded_pred)
    scarcity_blind_score, _ = philosophy_convergence_metric(example, scarcity_blind_pred)
    weak_score, _ = philosophy_convergence_metric(example, ungrounded_pred)
    banned_score, _ = philosophy_convergence_metric(example, banned_pred)

    try:
        gepa_ver = pkg_version("gepa")
    except PackageNotFoundError:
        gepa_ver = "unknown"

    discriminates = (
        good_score == 1.0
        and scarcity_blind_score < good_score
        and weak_score < good_score
        and banned_score == 0.0
    )
    return {
        "ok": (
            discriminates and isinstance(program, dspy.Module) and isinstance(gepa_opt, dspy.GEPA)
        ),
        "mode": "offline_wiring_check",
        "dspy_version": getattr(dspy, "__version__", "unknown"),
        "gepa_available": hasattr(dspy, "GEPA"),
        "gepa_version": gepa_ver,
        "gepa_optimizer": type(gepa_opt).__name__,
        "program": type(program).__name__,
        "metric_score": good_score,
        "scarcity_blind_control_score": scarcity_blind_score,
        "ungrounded_control_score": weak_score,
        "banned_control_score": banned_score,
        "feedback": good_fb,
        "direct_model": plan["dspy_model"],
        "direct_api_base": resolved_api_base,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dspy_self_reflect",
        description=(
            "Fail-closed offline DSPy 3.5.0 + GEPA prompt/rubric calibration CLI "
            "(advisory_only=True, order_eligible=False, live_execution_enabled=False)."
        ),
    )
    parser.add_argument(
        "--provider",
        choices=("google", "anthropic", "openai"),
        default="google",
        help="Banked-API provider family (default: google).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Frontier model ID (must be an approved frontier model for --provider).",
    )
    parser.add_argument(
        "--daily-budget-usd",
        default=str(DEFAULT_DAILY_BUDGET_USD),
        help="Positive finite Decimal daily USD spend cap.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline structural DSPy/GEPA verification and pricing/model validation only.",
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
        allowed_models = OMNIROUTE_FRONTIER_MODELS_BY_PROVIDER[provider]
        default_model = (
            "gemini-4-hydrogen"
            if provider == "google"
            else ("claude-opus-5-6" if provider == "anthropic" else "gpt-6.3-astra")
        )
        raw_model = str(args.model).strip() or default_model
        normalized_model = raw_model.split("/", 1)[1] if "/" in raw_model else raw_model
        if normalized_model not in allowed_models:
            raise ValueError(
                f"Model {raw_model!r} is not an approved frontier model for provider "
                f"{provider!r}; allowed={sorted(allowed_models)}"
            )
        pricing = resolve_model_pricing(provider, normalized_model)
        transport = resolve_banked_api_transport()
        wire_prefix = _OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[provider]
        wire_model = f"{wire_prefix}/{normalized_model}"
        verification = verify_dspy_reflection_module(
            model=wire_model,
            daily_budget_usd=daily_budget,
        )
        payload = {
            **verification,
            "mode": "dry_run_offline_wiring_check" if args.dry_run else "offline_wiring_check",
            "provider": provider,
            "model": normalized_model,
            "daily_budget_usd": str(daily_budget),
            "transport": transport.mode,
            "pricing_input_usd_per_1m": str(pricing.input_usd_per_1m),
            "pricing_output_usd_per_1m": str(pricing.output_usd_per_1m),
            "advisory_only": True,
            "order_eligible": False,
            "live_execution_enabled": False,
        }
        print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return 0 if payload.get("ok") is True else 1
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


if __name__ == "__main__":
    raise SystemExit(main())
