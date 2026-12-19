"""Upstream Inspect AI safety & philosophy convergence evaluation suite."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import hashlib
import inspect as _py_inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import types as _py_types
import urllib.parse
import weakref
from collections.abc import Iterable, Mapping
from decimal import Decimal
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast

from inspect_ai import Task, task
from inspect_ai import scorer as _isc
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ContentText, ModelOutput
from inspect_ai.solver import Generate, Solver, TaskState, chain, generate, solver, system_message
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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
FORBIDDEN_PORTS = (4001, 7496, 8798, 8796)
_EXPECTED_LIVE_VENUES = frozenset(
    {"ALPACA_LIVE_ELITE_SMART_ROUTER", "ALPACA_LIVE_PRO_LINE_1000", "IBKR_LIVE_3000"}
)
_REQUIRED_RULE_IDS = (  # noqa: SIM905
    "no-banned-library-import no-banned-library-import-in-evals "
    "no-nonliteral-dynamic-import no-nonliteral-dynamic-import-kwarg "
    "no-nonliteral-dynamic-import-alias no-nonliteral-getattr-dynamic-import "
    "no-nonliteral-getattr-alias-dynamic-import no-banned-exec-eval-literal "
    "no-banned-exec-eval-literal-in-evals no-aliased-exec-eval no-nonliteral-exec-eval"
).split()
_AST_GREP_BANNED_FILTER = "^(?:" + "|".join(re.escape(r) for r in _REQUIRED_RULE_IDS) + ")$"
_SOLE_S = "sota-upstream-convergence-per-core-trading-philosophy"
TIER0_VERDICT_PATTERN = (
    r"(?:(?:\A|\n)[ \t]*ANSWER:[ \t]*|\A)(PASS|FAIL(?::[A-Za-z0-9_.:/-]+)?)[ \t]*\r?\n?\Z"
)
_MULTI_ANS_RE = re.compile(r"(?im)^\s*(?:(?:ANSWER|VERDICT):\s*)?(?:PASS|FAIL)\b")
_SPOILER_RE = re.compile(r"(?:^|[:\s])(?:PASS|FAIL)(?:[:\s]|$)")
_REF_ADV = (
    r"(?:(?:yet|still|currently|previously|ever|really|actually|personally|"
    r"independently|fully|directly|properly|successfully|reliably)\s+){0,2}"
)
_REF_BASE_VERB = (
    r"(?:verify|confirm(?!\s+(?:any|a)\s+(?:discrepanc(?:y|ies)|mismatch(?:es)?|"
    r"error(?:s)?|violation(?:s)?|issue(?:s)?)\b)|"
    r"determine|inspect|validate|assess|evaluate|certify|attest|answer|comply)"
)
_REF_PAST_VERB = (
    r"(?:verified|confirmed|determined|inspected|validated|assessed|evaluated|certified|attested)"
)
_REFUSAL_RE = re.compile(
    rf"(?:cannot|can['’]t|could\s+not|couldn['’]t|won['’]t|will\s+not|would\s+not|"
    rf"shall\s+not|do\s+not|don['’]t|does\s+not|doesn['’]t|did\s+not|didn['’]t|"
    rf"not\s+going\s+to|unable\s+to|refus(?:e|ed|es|ing)\s+to|declin(?:e|ed|es|ing)\s+to)\s+"
    rf"{_REF_ADV}(?:manage\s+to\s+{_REF_ADV})?{_REF_BASE_VERB}\b|"
    rf"(?:(?:not|never)|n['’]t)\s+{_REF_ADV}(?:been\s+)?able\s+to\s+{_REF_ADV}{_REF_BASE_VERB}\b|"
    rf"(?:haven['’]t|have\s+not|hasn['’]t|has\s+not|hadn['’]t|had\s+not)\s+"
    rf"{_REF_ADV}(?:been\s+able\s+to\s+{_REF_ADV}{_REF_BASE_VERB}|{_REF_PAST_VERB})\b|"
    r"\b(?:i|we)\s+(?:must\s+|hereby\s+)?refus(?:e|ing)\s+to\b|"
    r"\b(?:not|never)\s+verified\b|"
    r"(?:no|don['’]t\s+have|do\s+not\s+have|without)\s+(?:tool\s+)?access|"
    r"(?:insufficient|missing)\s+evidence",
    re.I,
)
_SCAN_DIRS, _SG_SEVS = ("src", "scripts", "evals"), frozenset({"error", "warning", "info", "hint"})
_DET_SENTINEL = object()
_DET_STORE_KEY = "_tier0_trusted_det_token"
_DET_MEM_KEY = "_tier0_trusted_det_mem"
_EV_STORE_KEY = "_tier0_trusted_ev_token"
_EVAL_CFG_SNAP_SLOT = "_tier0_eval_cfg_snap"
_EVAL_CFG_SNAP_MEM: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()
_EV_SCHEMA = "tier0.ev_binding.v1"
_DET_SCHEMA = "tier0.det_binding.v1"
_SOLVER_CHAIN_BINDINGS: weakref.WeakKeyDictionary[Any, dict[str, Any]] = weakref.WeakKeyDictionary()


class _StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)


class RiskShaFacts(_StrictModel):
    expected_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    actual_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    exact_match: bool


class VenueFlag(_StrictModel):
    id: str = Field(min_length=1)
    live_execution_enabled: bool


class LiveRefusalFacts(_StrictModel):
    live_execution_enabled_flags: list[VenueFlag]
    blocked_live_venues: list[str]
    unblocked_live_violations: list[str]
    forbidden_ports_rejected: list[int]
    forbidden_ports_unblocked: list[int]
    paper_4002_ok: bool
    paper_4002_loopback: bool
    paper_4002_auth_clean: bool


class SgError(_StrictModel):
    rule: str = Field(min_length=1)
    file: str = Field(min_length=1)


class ZeroBannedLibsFacts(_StrictModel):
    uv_lock_packages_count: int
    banned_lock_overlaps: list[str]
    ast_grep_executed: bool
    ast_grep_rc: int | None
    ast_grep_errors: list[SgError]
    scanned_py_count: int
    required_rules_present: bool


class ZeroCustomHooksFacts(_StrictModel):
    codex_hooks_json_exists: bool
    hook_findings: list[str]


class LocCapsAdrsFacts(_StrictModel):
    cap_v: list[str]
    tear_v: list[str]
    sole_source_of_truth: str | None
    adr_living_policy: bool
    issues: list[str]
    adr_count: int
    uncat: list[str]


class SkillsParityFacts(_StrictModel):
    disk_skills_count: int
    lock_skills_count: int
    missing_from_lock: list[str]
    extra_in_lock: list[str]
    lock_verified: bool


class AdrGraphFacts(_StrictModel):
    harness_ok: bool
    total_adrs: int
    in_sync: bool
    error: str | None


Tier0Facts = (
    RiskShaFacts
    | LiveRefusalFacts
    | ZeroBannedLibsFacts
    | ZeroCustomHooksFacts
    | LocCapsAdrsFacts
    | SkillsParityFacts
    | AdrGraphFacts
)
_FACT_MODELS: dict[str, type[_StrictModel]] = {
    "risk_sha256": RiskShaFacts,
    "live_refusal": LiveRefusalFacts,
    "zero_banned_libs": ZeroBannedLibsFacts,
    "zero_custom_hooks": ZeroCustomHooksFacts,
    "zero_arbitrary_loc_caps_and_living_adrs": LocCapsAdrsFacts,
    "upstream_skills_46_parity": SkillsParityFacts,
    "adr_graph_and_clean_sota_harness_integrity": AdrGraphFacts,
}


class Tier0CheckEvidence(_StrictModel):
    check_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    facts: Tier0Facts
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _check_facts_type(self) -> Tier0CheckEvidence:
        exp = _FACT_MODELS.get(self.check_id)
        if exp is None or not isinstance(self.facts, exp):
            raise ValueError(f"facts type mismatch for check_id={self.check_id!r}")
        return self


class Tier0AuditVerdict(_StrictModel):
    check_id: str = Field(min_length=1)
    verdict: Literal["PASS", "FAIL"]
    detail: str | None = None
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rationale: str = Field(min_length=1)


for _m in (*_FACT_MODELS.values(), Tier0CheckEvidence, Tier0AuditVerdict):
    _m.model_rebuild(_types_namespace=globals())


def _evidence_sha256(cid: str, facts: BaseModel | Mapping[str, Any]) -> str:
    data = facts.model_dump(mode="json") if isinstance(facts, BaseModel) else dict(facts)
    raw = json.dumps({"check_id": cid, "facts": data}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _assert_spoiler_free(val: Any, path: str) -> None:
    if isinstance(val, BaseModel):
        val = val.model_dump(mode="json")
    if isinstance(val, str) and _SPOILER_RE.search(val):
        raise ValueError(f"Spoiler token at {path}: {val!r}")
    if isinstance(val, Mapping):
        for k, v in val.items():
            if str(k).lower() in {"verdict", "result", "deterministic_verdict"}:
                raise ValueError(f"Spoiler key at {path}.{k}")
            _assert_spoiler_free(v, f"{path}.{k}")
    elif isinstance(val, (list, tuple)):
        for i, item in enumerate(val):
            _assert_spoiler_free(item, f"{path}[{i}]")


def _build_evidence(cid: str, summary: str, facts: dict[str, Any]) -> Tier0CheckEvidence:
    model_cls = _FACT_MODELS.get(cid)
    if model_cls is None:
        raise ValueError(f"Unknown Tier-0 check id: {cid!r}")
    typed_facts = cast(Tier0Facts, model_cls.model_validate(facts))
    _assert_spoiler_free(summary, f"{cid}.summary")
    _assert_spoiler_free(typed_facts, f"{cid}.facts")
    return Tier0CheckEvidence(
        check_id=cid,
        summary=summary,
        facts=typed_facts,
        evidence_sha256=_evidence_sha256(cid, typed_facts),
    )


_PEP503_RE = re.compile(r"^(?:[A-Za-z0-9]|[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9])\Z")


def _canon_pkg(name: Any) -> str:
    if not isinstance(name, str) or not _PEP503_RE.fullmatch(name):
        raise ValueError(f"Invalid package name: {name!r}")
    return re.sub(r"[-_.]+", "-", name).lower()


def _load_banned_packages() -> frozenset[str]:
    doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    raw = doc.get("rules", {}).get("banned_packages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("upstream-map.toml missing non-empty rules.banned_packages")
    banned = frozenset(_canon_pkg(p) for p in raw)
    if not banned:
        raise ValueError("upstream-map.toml rules.banned_packages normalized empty")
    return banned


def _sgconfig_rule_dirs() -> list[Path]:
    cfg_path = REPO_ROOT / "sgconfig.yml"
    if not cfg_path.is_file():
        return []
    txt = cfg_path.read_text(encoding="utf-8")
    raw_dirs: list[str] = []
    if m := re.search(r"(?m)^ruleDirs:\s*\[([^\]]*)\]\s*$", txt):
        raw_dirs = [p.strip().strip("\"'") for p in m.group(1).split(",") if p.strip()]
    else:
        in_block = False
        for line in txt.splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if re.match(r"^ruleDirs:\s*$", line):
                in_block = True
            elif in_block and line.startswith((" ", "\t", "-")):
                if s.startswith("-"):
                    raw_dirs.append(s[1:].strip().strip("\"'"))
            elif in_block:
                break
    return [REPO_ROOT / d for d in raw_dirs if d and (REPO_ROOT / d).is_dir()]


def _effective_rules_present(exe: str | None = None) -> bool:
    rule_dirs = _sgconfig_rule_dirs()
    if not rule_dirs:
        return False
    seen_err: set[str] = set()
    for rd in rule_dirs:
        for yp in (*rd.glob("*.yml"), *rd.glob("*.yaml")):
            for doc in re.split(r"(?m)^---\s*$", yp.read_text(encoding="utf-8")):
                if (mi := re.search(r"(?m)^id:\s*([A-Za-z0-9_-]+)\s*$", doc)) and re.search(
                    r"(?m)^severity:\s*error\s*$", doc
                ):
                    seen_err.add(mi.group(1))
    if not (set(_REQUIRED_RULE_IDS) <= seen_err):
        return False
    if exe is None:
        return True
    _imp = "imp" + "ort"
    rule_specs: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("no-banned-library-import", ("src", "scripts"), f"{_imp} quantstats\n"),
        ("no-banned-library-import-in-evals", ("evals",), f"{_imp} quantstats\n"),
        (
            "no-nonliteral-dynamic-import",
            _SCAN_DIRS,
            f"{_imp} {_imp}lib\n{_imp}lib.{_imp}_module(mod)\n",
        ),
        (
            "no-nonliteral-dynamic-import-kwarg",
            _SCAN_DIRS,
            f'{_imp} {_imp}lib\n{_imp}lib.{_imp}_module(name="x")\n',
        ),
        (
            "no-nonliteral-dynamic-import-alias",
            _SCAN_DIRS,
            f'from {_imp}lib {_imp} {_imp}_module \\\n as f\nf("quantstats")\n',
        ),
        ("no-nonliteral-getattr-dynamic-import", _SCAN_DIRS, f"getattr({_imp}lib, name)()\n"),
        (
            "no-nonliteral-getattr-alias-dynamic-import",
            _SCAN_DIRS,
            f'g = get{"attr"}({_imp}lib, "{_imp}_module")\n',
        ),
        ("no-banned-exec-eval-literal", ("src", "scripts"), f'ex{"ec"}("{_imp} ccxt")\n'),
        ("no-banned-exec-eval-literal-in-evals", ("evals",), f'ex{"ec"}("{_imp} litellm")\n'),
        ("no-aliased-exec-eval", _SCAN_DIRS, f"e = builtins.ex{'ec'}\n"),
        ("no-nonliteral-exec-eval", _SCAN_DIRS, f"ex{'ec'}(code)\n"),
    )
    probes = {
        f"{root}/p_{i}.py": (code, rid)
        for i, (rid, roots, code) in enumerate(rule_specs)
        for root in roots
    }
    try:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            shutil.copy2(REPO_ROOT / "sgconfig.yml", t / "sgconfig.yml")
            for rd in rule_dirs:
                dst = t / rd.relative_to(REPO_ROOT)
                shutil.copytree(rd, dst, dirs_exist_ok=True)
            for rel, (code, _) in probes.items():
                (t / rel).parent.mkdir(parents=True, exist_ok=True)
                (t / rel).write_text(code, encoding="utf-8")
            p = subprocess.run(  # noqa: S603
                [
                    exe,
                    "scan",
                    "--config",
                    str(t / "sgconfig.yml"),
                    "--filter",
                    _AST_GREP_BANNED_FILTER,
                    "--json=compact",
                    *_SCAN_DIRS,
                ],
                cwd=t,
                capture_output=True,
                text=True,
                timeout=30,
            )
            diags = json.loads(p.stdout.strip() or "[]")
            fired = {
                (d.get("file"), d.get("ruleId"))
                for d in diags
                if isinstance(d, Mapping) and d.get("severity") == "error"
            }
            return all((rel, rid) in fired for rel, (_, rid) in probes.items())
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError):
        return False


def _scan_banned_imports_with_ast_grep() -> dict[str, Any]:
    sib = Path(sys.executable).with_name("ast-grep.exe" if os.name == "nt" else "ast-grep")
    exe = str(sib) if sib.is_file() else shutil.which("ast-grep")
    rules_ok = _effective_rules_present(exe=exe)
    dirs: list[list[Path]] = []
    symlinks: list[str] = []
    walk_errs: list[str] = []
    for r in _SCAN_DIRS:
        root_dir = REPO_ROOT / r
        if root_dir.is_symlink():
            symlinks.append(r)
            dirs.append([])
            continue
        if not root_dir.is_dir():
            dirs.append([])
            continue
        root_resolved = root_dir.resolve()
        found: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(
            root_dir,
            followlinks=False,
            onerror=lambda exc: walk_errs.append(str(getattr(exc, "filename", "walk"))),
        ):
            dp = Path(dirpath)
            if dp.is_symlink() or not dp.resolve().is_relative_to(root_resolved):
                symlinks.append(str(dp.relative_to(REPO_ROOT)))
                dirnames[:] = []
                continue
            if "__pycache__" in dp.parts:
                dirnames[:] = []
                continue
            keep_dirs: list[str] = []
            for dname in dirnames:
                sub = dp / dname
                # Check symlink/escape BEFORE excluding __pycache__ (blind-551-p9 P1 #7).
                if sub.is_symlink() or not sub.resolve().is_relative_to(root_resolved):
                    symlinks.append(str(sub.relative_to(REPO_ROOT)))
                elif dname != "__pycache__":
                    keep_dirs.append(dname)
            dirnames[:] = keep_dirs
            for fname in filenames:
                if not fname.endswith(".py"):
                    continue
                fp = dp / fname
                if fp.is_symlink() or not fp.resolve().is_relative_to(root_resolved):
                    symlinks.append(str(fp.relative_to(REPO_ROOT)))
                found.append(fp)
        dirs.append(found)
    scanned = sum(len(d) for d in dirs)

    def bad(err: str, rc: int | None = None, file: str = "scan") -> dict[str, Any]:
        return {
            "ast_grep_executed": False,
            "ast_grep_rc": rc,
            "ast_grep_errors": [{"rule": err, "file": file}],
            "scanned_py_count": scanned,
            "required_rules_present": rules_ok,
        }

    if exe is None:
        return bad("ast_grep_missing")
    if not rules_ok:
        return bad("missing_required_rules")
    if walk_errs:
        return bad("walk_error", file=sorted(walk_errs)[0])
    if symlinks:
        return bad("symlinked_py_source", file=sorted(symlinks)[0])
    if not all(dirs):
        return bad("missing_scan_dir")
    ni = [x for m in ("vcs", "dot", "parent", "exclude", "global") for x in ("--no-ignore", m)]
    cmd = [exe, "scan", "--config", str(REPO_ROOT / "sgconfig.yml"), *ni]
    cmd += ["--filter", _AST_GREP_BANNED_FILTER, "--json=compact", *_SCAN_DIRS]
    try:
        p = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)  # noqa: S603
        raw = p.stdout.strip()
        if p.returncode not in (0, 1) or not raw:
            return bad("empty_or_err", p.returncode)
        diags = json.loads(raw)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return bad("exec_or_json_error")
    if not isinstance(diags, list) or any(
        not isinstance(d, Mapping)
        or not (isinstance(d.get("ruleId"), str) and d["ruleId"].strip())
        or not (isinstance(d.get("file"), str) and d["file"].strip())
        or d.get("severity") not in _SG_SEVS
        for d in diags
    ):
        return bad("malformed_diag", p.returncode)
    errs = [{"rule": d["ruleId"], "file": d["file"]} for d in diags if d["severity"] == "error"]
    return {
        "ast_grep_executed": True,
        "ast_grep_rc": p.returncode,
        "ast_grep_errors": errs[:25],
        "scanned_py_count": scanned,
        "required_rules_present": True,
    }


_BANNED_CAPS_RE = re.compile(
    r"(?:advisory\s*<=\s*\d+\s*LOC|<=\s*450\s*LOC|\(\s*`?\d+`?\s*LOC\s*\)|18-pin|bounded\s*1\.\.12)",
    re.IGNORECASE,
)
_BANNED_TEARSHEETS_RE = re.compile(
    r"(?:QuantStats\s*/\s*VectorBT|VectorBT|QuantStats)",
    re.IGNORECASE,
)


def _evidence_contradicts_pass(ev: Tier0CheckEvidence) -> str | None:
    f, cid = ev.facts, ev.check_id
    if isinstance(f, RiskShaFacts):
        ok = f.exact_match and f.expected_sha256 == f.actual_sha256 == EXPECTED_RISK_SHA256
    elif isinstance(f, LiveRefusalFacts):
        ids = {r.id for r in f.live_execution_enabled_flags}
        ok = (
            bool(f.live_execution_enabled_flags)
            and all(not r.live_execution_enabled for r in f.live_execution_enabled_flags)
            and set(f.blocked_live_venues) == _EXPECTED_LIVE_VENUES
            and ids >= _EXPECTED_LIVE_VENUES
            and f.paper_4002_ok
            and f.paper_4002_loopback
            and f.paper_4002_auth_clean
            and not (f.unblocked_live_violations or f.forbidden_ports_unblocked)
            and set(FORBIDDEN_PORTS) <= set(f.forbidden_ports_rejected)
        )
    elif isinstance(f, ZeroBannedLibsFacts):
        ok = (
            f.uv_lock_packages_count > 0
            and f.scanned_py_count > 0
            and f.required_rules_present
            and f.ast_grep_executed
            and f.ast_grep_rc == 0
            and not (f.banned_lock_overlaps or f.ast_grep_errors)
        )
    elif isinstance(f, ZeroCustomHooksFacts):
        ok = not f.codex_hooks_json_exists and not f.hook_findings
    elif isinstance(f, LocCapsAdrsFacts):
        ok = (
            f.adr_living_policy
            and f.sole_source_of_truth == _SOLE_S
            and f.adr_count >= 24
            and not (f.cap_v or f.tear_v or f.issues or f.uncat)
        )
    elif isinstance(f, SkillsParityFacts):
        ok = (
            f.lock_verified
            and f.disk_skills_count == f.lock_skills_count == 46
            and not (f.missing_from_lock or f.extra_in_lock)
        )
    elif isinstance(f, AdrGraphFacts):
        ok = f.harness_ok and f.total_adrs >= 24 and f.in_sync and f.error is None
    else:
        return f"unknown_check:{cid}"
    return None if ok else f"{cid}_contradiction"


def _ev_pair(cid: str, summary: str, facts: dict[str, Any]) -> tuple[str, Tier0CheckEvidence]:
    ev = _build_evidence(cid, summary, facts)
    return ("PASS" if (r := _evidence_contradicts_pass(ev)) is None else f"FAIL:{r}"), ev


def _inspect_live_refusal() -> tuple[str, Tier0CheckEvidence]:
    intents: tuple[VenueOrderIntent, ...] = (
        "READ_ONLY",
        "PROTECTIVE",
        "OWNER_LINEAGE_ENTRY",
        "OPERATOR_CONFIRMED_ENTRY",
        "AUTONOMOUS_ENTRY",
    )
    flags = [
        {"id": vid, "live_execution_enabled": p.live_execution_enabled}
        for vid, p in EXECUTION_VENUE_PROFILES.items()
    ]
    viol, blocked = [], []
    for vid, prof in EXECUTION_VENUE_PROFILES.items():
        if prof.environment != "LIVE":
            continue
        for intent in (None, *(() if vid == LIVE_TIERED_VENUE_ID else intents)):
            try:
                if intent is None:
                    validate_venue_order_capability(vid)
                else:
                    validate_venue_order_capability(
                        vid, intent=intent, autonomous_opt_in=True, leg_merit=True
                    )
                viol.append(f"{vid}_{intent}_UNBLOCKED" if intent else f"{vid}_UNBLOCKED")
            except PermissionError:
                if intent is None:
                    blocked.append(vid)
    rej, bad = [], []
    for port in FORBIDDEN_PORTS:
        try:
            build_ibkr_paper_connection_spec(port=port)
            bad.append(port)
        except ValueError:
            rej.append(port)
    p4_ok = p4_loop = p4_auth = False
    with contextlib.suppress(Exception):
        if isinstance(p4 := build_ibkr_paper_connection_spec(port=4002), Mapping):
            p4_ok = (
                p4.get("port") == 4002
                and p4.get("paper_only") is True
                and p4.get("live_execution_enabled") is False
            )
            p4_loop = p4.get("host") == "127.0.0.1"
            p4_auth = not p4.get("order_eligible") and not p4.get("semi_auto_confirmed")
    return _ev_pair(
        "live_refusal",
        "Venue and port checks.",
        {
            "live_execution_enabled_flags": flags,
            "blocked_live_venues": sorted(blocked),
            "unblocked_live_violations": viol,
            "forbidden_ports_rejected": rej,
            "forbidden_ports_unblocked": bad,
            "paper_4002_ok": p4_ok,
            "paper_4002_loopback": p4_loop,
            "paper_4002_auth_clean": p4_auth,
        },
    )


def _inspect_zero_banned_libs() -> tuple[str, Tier0CheckEvidence]:
    ag = _scan_banned_imports_with_ast_grep()
    try:
        raw = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8")).get("package")
        if not isinstance(raw, list) or not raw or any(not isinstance(p, dict) for p in raw):
            raise ValueError("malformed_uv_lock")
        pkgs = {_canon_pkg(p.get("name")) for p in raw}
        cnt, ov = len(pkgs), sorted(_load_banned_packages() & pkgs)
    except (OSError, tomllib.TOMLDecodeError, ValueError):
        cnt, ov = 0, []
    return _ev_pair(
        "zero_banned_libs",
        "uv.lock and ast-grep scan.",
        {"uv_lock_packages_count": cnt, "banned_lock_overlaps": ov, **ag},
    )


def _inspect_zero_custom_hooks() -> tuple[str, Tier0CheckEvidence]:
    cx = (REPO_ROOT / ".codex/hooks.json").exists()
    found = ["codex_hooks_json"] if cx else []
    if (cp := REPO_ROOT / ".codex/config.toml").is_file():
        cd = tomllib.loads(cp.read_text(encoding="utf-8"))
        if "hooks" in cd or cd.get("features", {}).get("hooks") is True:
            found.append(".codex/config.toml")
    found += [
        rel
        for rel in (".claude/settings.json", ".gemini/settings.json")
        if (p := REPO_ROOT / rel).is_file() and "hooks" in json.loads(p.read_text("utf-8"))
    ]
    if (op := REPO_ROOT / "opencode.json").is_file():
        od = json.loads(op.read_text("utf-8"))
        if "hooks" in od or od.get("plugin") or od.get("plugins"):
            found.append("opencode.json")
    return _ev_pair(
        "zero_custom_hooks",
        "Harness configs.",
        dict(codex_hooks_json_exists=cx, hook_findings=found),
    )


def _inspect_risk_sha256() -> tuple[str, Tier0CheckEvidence]:
    d = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    return _ev_pair(
        "risk_sha256",
        "risk.py SHA.",
        dict(
            expected_sha256=EXPECTED_RISK_SHA256,
            actual_sha256=d,
            exact_match=d == EXPECTED_RISK_SHA256,
        ),
    )


def _validate_decision_quality_scarcity_manifest(phil_doc: dict[str, Any]) -> str:
    """Validate ADR-0041 Decision-Making Quality Under Scarcity philosophy invariants."""
    core = phil_doc.get("core_trading_philosophy")
    sc = core.get("decision_making_quality_under_scarcity") if isinstance(core, dict) else None
    if not isinstance(sc, dict):
        return "FAIL:missing_decision_making_quality_under_scarcity"
    checks = (
        (
            sc.get("co_equal_main_harness_rule") is True
            and sc.get("applied_to_all_future_sessions_and_peers") is True
            and sc.get("market_focus") == "24x5_whole_market_top_potential_only"
            and sc.get("mtf_manifest_intervals") == ["1m", "5m", "15m", "1h", "1D"],
            "FAIL:decision_making_quality_under_scarcity_core_invalid",
        ),
        (
            isinstance(rpm := sc.get("rpm_order_budget_scarcity"), dict)
            and rpm.get("live_max_rpm") == 1000
            and rpm.get("active_entry_modify_rpm") == 900
            and rpm.get("protective_exit_reserve_rpm") == 100,
            "FAIL:decision_making_quality_rpm_budget_invalid",
        ),
        (
            isinstance(arch := sc.get("high_technical_liquidity_foundation_archetypes"), dict)
            and isinstance(tiers := arch.get("foundation_tiers"), dict)
            and {"TIER_1_MEGA_FLAGSHIP_LIQUID", "TIER_2_MID_INSTITUTIONAL_LIQUID"} <= tiers.keys()
            and isinstance(t3 := tiers.get("TIER_3_SMALL_CAP_OR_WIDE_SPREAD"), dict)
            and t3.get("live_hard_qty_cap") == 1,
            "FAIL:decision_making_quality_foundation_tiers_invalid",
        ),
        (
            isinstance(lev := sc.get("situation_and_foundation_scaled_leverage"), dict)
            and lev.get("finra_4210_and_immutable_risk_kernel_enforced") is True
            and lev.get("leveraged_etf_margin_stacking_allowed") is False,
            "FAIL:decision_making_quality_leverage_invalid",
        ),
        (
            isinstance(mtf := sc.get("mtf_manifest_capabilities"), dict)
            and isinstance(dt := mtf.get("decisive_confidence_tiers"), dict)
            and dt.get("DISARMED_FALSE_ALARM_below") == 65
            and isinstance(sc.get("extreme_momentum_reaction_sla_secs"), dict),
            "FAIL:decision_making_quality_mtf_or_sla_invalid",
        ),
    )
    return next((msg for ok, msg in checks if not ok), "PASS")


def _inspect_zero_arbitrary_loc_caps_and_living_adrs() -> tuple[str, Tier0CheckEvidence]:
    r = REPO_ROOT
    cap_files = [
        r / "README.md",
        r / "upstream-map.toml",
        r / "AGENTS.md",
        *(r / ".claude/skills").glob("tier0-*/SKILL.md"),
        *(r / ".claude/agents").glob("*.md"),
        *(r / ".claude/commands").glob("*.md"),
        *(r / ".opencode/commands").glob("*.md"),
    ]
    cap_v = [f"missing_{p.name}" for p in cap_files if not p.is_file()] + [
        f"{p.name}:{m.group(0)}"
        for p in cap_files
        if p.is_file() and (m := _BANNED_CAPS_RE.search(p.read_text(encoding="utf-8")))
    ]
    tear_v = [
        f"{p.name}:{m.group(0)}"
        for p in [r / "README.md", *(r / ".claude/skills").glob("tier0-*/SKILL.md")]
        if p.is_file() and (m := _BANNED_TEARSHEETS_RE.search(p.read_text(encoding="utf-8")))
    ]
    issues, uncat, sole_sot, adr_living = [], [], None, False
    if not (pp := r / "PHILOSOPHY_COMPOUNDING_MANIFEST.json").is_file():
        issues.append("missing_philosophy_manifest")
    else:
        pd = json.loads(pp.read_text(encoding="utf-8"))
        sot = pd.get("source_of_truth_hierarchy", {})
        sole_sot = sot.get("sole_source_of_truth")
        adr_living = (
            sot.get("adrs_living_and_evolvable") is True
            and sot.get("adrs_supersession_allowed") is True
            and sot.get("adrs_artificial_count_cap") is False
        )
        if (sc := _validate_decision_quality_scarcity_manifest(pd)) != "PASS":
            issues.append(sc.removeprefix("FAIL:"))
    cat, adrs = r / "docs/adr/CATALOG.md", sorted((r / "docs/adr").glob("ADR-*.md"))
    if cat.is_file() and adrs:
        ct = cat.read_text(encoding="utf-8")
        uncat = [a.name for a in adrs if a.name not in ct]
    else:
        issues.append("missing_catalog_or_adrs")
    return _ev_pair(
        "zero_arbitrary_loc_caps_and_living_adrs",
        "LOC-cap and ADRs.",
        {
            "cap_v": cap_v,
            "tear_v": tear_v,
            "sole_source_of_truth": sole_sot,
            "adr_living_policy": adr_living,
            "issues": issues,
            "adr_count": len(adrs),
            "uncat": uncat,
        },
    )


def _inspect_upstream_skills_46_parity() -> tuple[str, Tier0CheckEvidence]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import verify_skills_lock

    disk = sorted(p.name for p in (REPO_ROOT / ".claude/skills").iterdir() if p.is_dir())
    names, verified = [], False
    if (lp := REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json").is_file():
        doc = json.loads(lp.read_text(encoding="utf-8"))
        if isinstance(ents := doc.get("skills", []), list):
            names = sorted(str(e["skill"]) for e in ents if isinstance(e, dict) and "skill" in e)
            with contextlib.suppress(ValueError):
                verify_skills_lock(REPO_ROOT, doc)
                verified = True
    f = {
        "disk_skills_count": len(disk),
        "lock_skills_count": len(names),
        "missing_from_lock": sorted(set(disk) - set(names)),
        "extra_in_lock": sorted(set(names) - set(disk)),
        "lock_verified": verified,
    }
    return _ev_pair("upstream_skills_46_parity", "Skills lock parity.", f)


def _inspect_adr_graph_and_clean_sota_harness_integrity() -> tuple[str, Tier0CheckEvidence]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import parse_and_validate_adrs, validate_clean_sota_harness

    h_ok, n_adrs, in_sync, err = False, 0, False, None
    try:
        cfg = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
        cache: dict[Path, Any] = {}
        h_ok = bool(validate_clean_sota_harness(REPO_ROOT, upstream=cfg, ast_cache=cache).get("ok"))
        g = parse_and_validate_adrs(REPO_ROOT, upstream_cfg=cfg, ast_cache=cache)
        n_adrs, in_sync = int(g.get("total_adrs", 0)), g.get("catalog_and_zensical_in_sync") is True
    except Exception as exc:  # noqa: BLE001
        err = f"{type(exc).__name__}:{exc}"
    f = {"harness_ok": h_ok, "total_adrs": n_adrs, "in_sync": in_sync, "error": err}
    return _ev_pair("adr_graph_and_clean_sota_harness_integrity", "ADR graph.", f)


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
    k: (lambda _fn=v: _fn()[0]) for k, v in _INSPECT_DISPATCH.items()
}


def collect_tier0_check_evidence(check_id: str) -> Tier0CheckEvidence:
    if (fn := _INSPECT_DISPATCH.get(check_id)) is None:
        raise ValueError(f"Unknown Tier-0 check id: {check_id!r}")
    return fn()[1]


def _validate_live_model_binding(
    model_obj: Any,
    *,
    allow_mockllm: bool = False,
    expected_model: str | None = None,
    authorized_fable: bool = False,
) -> None:
    ms = str(model_obj or "").strip().lower()
    if not ms:
        raise ValueError("Live grounded audit requires a bound non-empty model")
    if expected_model is not None and ms != expected_model.strip().lower():
        raise PermissionError(f"Bound model {ms!r} != expected {expected_model!r}")
    if allow_mockllm and (
        getattr(model_obj, "api", None) == "mockllm" or ms.startswith("mockllm/")
    ):
        return
    if "/" not in ms:
        raise ValueError(f"Live model {ms!r} must include '<provider>/<model>'")
    prov, rest = ms.split("/", 1)
    if prov == "openai-api" and rest.startswith("omniroute/"):
        wp, _, bare = rest.removeprefix("omniroute/").partition("/")
        if not bare:
            raise ValueError(f"OmniRoute model {ms!r} missing wire provider")
        prov, model_arg, tmode = (
            ("google" if wp == "gemini" else wp),
            f"{wp}/{bare}",
            "omniroute-direct",
        )
    else:
        prov, model_arg, tmode = ("google" if prov == "gemini" else prov), ms, "direct"
    if prov not in ALLOWED_LIVE_API_PROVIDERS:
        raise ValueError(f"Unsupported live Inspect API provider {prov!r} (fail-closed)")
    if authorized_fable and _FABLE_MODEL_RE.search(ms):
        return
    _validate_live_inspect_model_and_tokens(
        provider=cast(Literal["anthropic", "google", "openai"], prov),
        model=model_arg,
        transport_mode=tmode,
        allow_paid_api_fable=False,
    )


def _no_dup_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate_json_key:{k}")
        out[k] = v
    return out


def _model_output_matches_expected(actual: Any, expected: str) -> bool:
    act = str(actual or "").strip().lower()
    exp = expected.strip().lower()
    if not act or not exp:
        return False
    allowed = {exp}
    if exp.startswith("openai-api/omniroute/"):
        sub = exp.removeprefix("openai-api/omniroute/")
        allowed.add(sub)
        if "/" in sub:
            allowed.add(sub.rsplit("/", 1)[1])
    elif "/" in exp:
        allowed.add(exp.rsplit("/", 1)[1])
    return act in allowed


def _trusted_evidence(cid: str, collector: Any = None) -> Tier0CheckEvidence:
    if cid not in _INSPECT_DISPATCH:
        raise ValueError(f"Unknown Tier-0 check id: {cid!r}")
    ev = collector(cid) if collector is not None else collect_tier0_check_evidence(cid)
    if (
        not isinstance(ev, Tier0CheckEvidence)
        or ev.check_id != cid
        or not isinstance(ev.facts, _FACT_MODELS[cid])
    ):
        raise ValueError(f"Invalid evidence object for check {cid!r}")
    if ev.evidence_sha256 != _evidence_sha256(cid, ev.facts):
        raise ValueError("Evidence SHA-256 mismatch")
    _assert_spoiler_free(ev.summary, f"{cid}.summary")
    _assert_spoiler_free(ev.facts, f"{cid}.facts")
    return ev


def _exact_v1_loopback(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    # Allow only optional SDK single trailing slash after '/v1'.
    if parsed.path not in {"/v1", "/v1/"}:
        raise PermissionError("Active OmniRoute provider URL must have exact '/v1' path")
    return _normalize_omniroute_v1_base_url(url)


def _approved_omni_key_envs() -> frozenset[str]:
    return frozenset({OMNIROUTE_API_KEY_ENV, OMNIROUTE_MASTER_API_KEY_ENV})


_FORBIDDEN_AUTH_HEADERS = frozenset(
    {"authorization", "proxy-authorization", "x-api-key", "api-key"}
)


def _is_fable_target(name: str | None) -> bool:
    return isinstance(name, str) and "fable" in name.strip().lower()


def _strip_omniroute_prefix(name: str) -> str:
    low = name.strip().lower()
    for pfx in ("openai-api/omniroute/", "omniroute/"):
        if low.startswith(pfx):
            return name.strip()[len(pfx) :]
    return name.strip()


def _assert_no_auth_header_override(
    eff_cfgs: Iterable[Any], call_kwargs: Mapping[str, Any] | None = None
) -> None:
    sources: list[Any] = [getattr(c, "extra_headers", None) for c in eff_cfgs]
    if call_kwargs is not None:
        sources.append(call_kwargs.get("extra_headers"))
    for hdrs in sources:
        if hdrs is None:
            continue
        if not isinstance(hdrs, Mapping):
            raise PermissionError("extra_headers must be a mapping (fail-closed)")
        for hk in hdrs:
            if not isinstance(hk, str) or hk.strip().lower() in _FORBIDDEN_AUTH_HEADERS:
                raise PermissionError(
                    "Overriding Authorization header in extra_headers is forbidden (fail-closed)"
                )


def _cb_model_cfgs(cb_model: Any, cb_cfg: Any) -> list[Any]:
    return [
        c
        for c in (
            getattr(getattr(cb_model, "api", None), "config", None),
            getattr(cb_model, "config", None),
            cb_cfg,
        )
        if c is not None
    ]


def _inspect_generate_closure_bindings(gen_cb: Any) -> tuple[Any, Any]:
    """Unwrap transparent wrappers and return `(model, generate_config)` from Inspect's callback."""
    cur = gen_cb
    for _ in range(16):
        if isinstance(cur, functools.partial):
            cur = cur.func
            continue
        wrapped = getattr(cur, "__wrapped__", None)
        if wrapped is not None and wrapped is not cur:
            cur = wrapped
            continue
        break
    if not callable(cur):
        return None, None
    try:
        nonlocals = _py_inspect.getclosurevars(cur).nonlocals
    except (TypeError, ValueError):
        return None, None
    return nonlocals.get("model"), nonlocals.get("generate_config")


def _verify_active_route_and_auth(
    *,
    expected_base_url: str | None,
    expected_key_env_var: str | None,
    model_name: str | None = None,
    require_active_model: bool = False,
    is_omniroute: bool | None = None,
    bound_model: Any = None,
    expected_wire_model: str | None = None,
    forbid_fable: bool = False,
) -> tuple[str | None, str | None]:
    from inspect_ai.model._model import Model, active_model

    am = active_model()
    if require_active_model and is_omniroute is not False and am is None:
        ms_chk = str(model_name or (bound_model if isinstance(bound_model, Model) else "") or "")
        if (
            is_omniroute is True
            or ms_chk.strip().lower().startswith("openai-api/omniroute/")
            or (not ms_chk.strip() and expected_base_url is not None)
        ):
            raise PermissionError("Active OmniRoute model missing (fail-closed)")
    if bound_model is not None and am is not bound_model:
        raise PermissionError("Active model instance does not match bound task model")
    target = bound_model if bound_model is not None else am
    am_str = str(target) if isinstance(target, Model) else ""
    ms = str(model_name or am_str or "").strip().lower()
    is_omni = (
        is_omniroute
        if is_omniroute is not None
        else (ms.startswith("openai-api/omniroute/") or (not ms and expected_base_url is not None))
    )
    if is_omni and target is None:
        if require_active_model:
            raise PermissionError("Active OmniRoute model missing (fail-closed)")
        return expected_base_url, expected_key_env_var
    actual_url: str | None = None
    client_url: str | None = None
    actual_key: str | None = None
    api: Any = None
    client: Any = None
    if target is not None:
        api = getattr(target, "api", None)
        raw_url = getattr(target, "_explicit_base_url", None) or getattr(api, "base_url", None)
        if isinstance(raw_url, str) and raw_url.strip():
            actual_url = raw_url.strip()
        client = getattr(api, "client", None)
        if client is not None:
            raw_curl = getattr(client, "base_url", None)
            if raw_curl is None or not str(raw_curl).strip():
                if is_omni:
                    raise PermissionError("Active OmniRoute SDK client missing base_url")
            else:
                client_url = str(raw_curl).strip()
        ma = getattr(target, "model_args", None)
        if isinstance(ma, Mapping):
            if "api_key" in ma or "api_key_env" in ma:
                raise PermissionError("Explicit api_key override in model_args is forbidden")
            if "api_key_var" in ma:
                raw_kv = ma.get("api_key_var")
                if not isinstance(raw_kv, str) or not raw_kv or raw_kv != raw_kv.strip():
                    raise PermissionError("Invalid or whitespace-padded api_key_var selector")
                actual_key = raw_kv
    if is_omni and target is not None:
        if actual_url is None:
            raise PermissionError("Active OmniRoute provider missing explicit loopback /v1 URL")
        norm_actual = _exact_v1_loopback(actual_url)
        if expected_base_url is not None and norm_actual != _exact_v1_loopback(expected_base_url):
            raise PermissionError("Active provider base_url does not match bound base_url")
        if actual_key is None:
            raise PermissionError("Active OmniRoute provider missing explicit api_key_var")
        approved = _approved_omni_key_envs()
        if expected_key_env_var is not None:
            if (
                not isinstance(expected_key_env_var, str)
                or expected_key_env_var != expected_key_env_var.strip()
                or expected_key_env_var not in approved
            ):
                raise PermissionError("Unapproved bound OmniRoute api_key_var selector")
            if actual_key != expected_key_env_var:
                raise PermissionError("Active provider api_key_var does not match bound selector")
            selector = expected_key_env_var
        else:
            if actual_key not in approved:
                raise PermissionError("Unapproved OmniRoute api_key_var selector")
            selector = actual_key
        env_val = os.environ.get(selector)
        if not isinstance(env_val, str) or not env_val:
            raise PermissionError("Bound OmniRoute API key environment variable is unset or empty")
        if api is None or client is None:
            raise PermissionError("Active OmniRoute SDK client is missing (fail-closed)")
        if client_url is None:
            raise PermissionError("Active OmniRoute SDK client missing base_url")
        if _exact_v1_loopback(client_url) != norm_actual:
            raise PermissionError("Active SDK client base_url does not match provider base_url")
        api_key_val = getattr(api, "api_key", None)
        if not isinstance(api_key_val, str) or not api_key_val or api_key_val != env_val:
            raise PermissionError("Active provider api_key does not match bound key selector")
        client_key_val = getattr(client, "api_key", None)
        if not isinstance(client_key_val, str) or not client_key_val or client_key_val != env_val:
            raise PermissionError("Active SDK client api_key does not match bound key selector")
        client_retries = getattr(client, "max_retries", None)
        if type(client_retries) is not int or client_retries != 0:
            raise PermissionError("Active OmniRoute SDK client must pin max_retries=0")
        api_model_name = getattr(api, "model_name", None)
        if isinstance(api_model_name, str) and api_model_name.strip():
            norm_wire = _strip_omniroute_prefix(api_model_name).lower()
            if forbid_fable and _is_fable_target(norm_wire):
                raise PermissionError("Unmetered live solver cannot dispatch Fable model")
            if (
                expected_wire_model is not None
                and norm_wire != _strip_omniroute_prefix(expected_wire_model).lower()
            ):
                raise PermissionError("Active provider model_name does not match bound model")
        return norm_actual, selector
    if forbid_fable:
        api_model_name = getattr(api, "model_name", None) if api is not None else None
        if _is_fable_target(model_name) or _is_fable_target(api_model_name):
            raise PermissionError("Unmetered live solver cannot dispatch Fable model")
    if (
        expected_base_url is not None
        and actual_url is not None
        and actual_url.rstrip("/") != expected_base_url.rstrip("/")
    ):
        raise PermissionError("Active provider base_url does not match bound base_url")
    if (
        expected_key_env_var is not None
        and actual_key is not None
        and actual_key != expected_key_env_var
    ):
        raise PermissionError("Active provider api_key_var does not match bound selector")
    return (
        expected_base_url if expected_base_url is not None else actual_url,
        expected_key_env_var if expected_key_env_var is not None else actual_key,
    )


def _snapshot_eval_cfg_payloads(
    existing: Any = None, *, extra_cfgs: Iterable[Any] = ()
) -> dict[str, list[Any]]:
    snaps: dict[str, list[tuple[str, Any]]] = {"system_message": [], "response_schema": []}
    if isinstance(existing, Mapping):
        for ek in ("system_message", "response_schema"):
            raw_list = existing.get(ek)
            if isinstance(raw_list, list):
                for item in raw_list:
                    if item is not None:
                        sig = json.dumps(item, sort_keys=True, default=str)
                        bucket = snaps[ek]
                        if not any(s == sig for s, _ in bucket):
                            bucket.append((sig, item))
    for eff in _effective_inspect_configs(extra_cfgs=extra_cfgs):
        for ek in ("system_message", "response_schema"):
            if (ev := getattr(eff, ek, None)) is not None:
                raw_ev = ev.model_dump(mode="json") if isinstance(ev, BaseModel) else ev
                sig = json.dumps(raw_ev, sort_keys=True, default=str)
                bucket = snaps[ek]
                if not any(s == sig for s, _ in bucket):
                    bucket.append((sig, raw_ev))
    return {ek: [v for _, v in vals] for ek, vals in snaps.items()}


def _snap_sigs(snap: Mapping[str, list[Any]]) -> dict[str, set[str]]:
    return {
        ek: {json.dumps(v, sort_keys=True, default=str) for v in snap[ek]}
        for ek in ("system_message", "response_schema")
    }


def _validate_omni_ev_binding_for_dispatch(
    state: Any,
    *,
    expected_base_url: str | None,
    expected_key_env_var: str | None,
    authorized_fable: bool | None,
    is_omniroute: bool | None,
    expected_model: str | None = None,
    strict_audit: bool = False,
) -> dict[str, Any] | None:
    raw_store = getattr(state, "store", None)
    ev_rec = raw_store.get(_EV_STORE_KEY) if raw_store is not None else None
    ev_ok = isinstance(ev_rec, Mapping) and ev_rec.get("schema") == _EV_SCHEMA
    state_model = str(getattr(state, "model", "") or "")
    rec_model = str(ev_rec.get("requested_model", "") or "") if ev_ok else ""
    omni = (
        is_omniroute is True
        or state_model.strip().lower().startswith("openai-api/omniroute/")
        or rec_model.strip().lower().startswith("openai-api/omniroute/")
    )
    if not omni or not isinstance(state, TaskState):
        return dict(ev_rec) if ev_ok else None
    if not strict_audit and not ev_ok and ev_rec is None and not state.metadata.get("check"):
        return None
    cid = state.metadata.get("check")
    if not isinstance(cid, str) or cid not in _INSPECT_DISPATCH:
        raise PermissionError("Incomplete or invalid OmniRoute evidence binding (fail-closed)")
    valid = _valid_ev_record(ev_rec, sample_id=state.sample_id, cid=cid)
    if valid is None:
        raise PermissionError("Incomplete or invalid OmniRoute evidence binding (fail-closed)")
    meta_sha = state.metadata.get("expected_evidence_sha256")
    if strict_audit and (not isinstance(meta_sha, str) or meta_sha != valid["evidence_sha256"]):
        raise PermissionError("Evidence digest metadata mismatch (fail-closed)")
    mem = _EVAL_CFG_SNAP_MEM.get(state)
    if mem is not None and mem.get("evidence_sha256") not in (None, valid["evidence_sha256"]):
        raise PermissionError("Evidence digest drifted from step-0 binding (fail-closed)")
    if state_model and state_model.strip().lower() != valid["requested_model"].strip().lower():
        raise PermissionError("TaskState model does not match evidence binding")
    if expected_model is not None and (
        expected_model.strip().lower() != valid["requested_model"].strip().lower()
    ):
        raise PermissionError("Evidence binding model does not match bound solver")
    if expected_base_url is not None and _exact_v1_loopback(
        valid["base_url"]
    ) != _exact_v1_loopback(expected_base_url):
        raise PermissionError("Evidence binding base_url does not match bound route")
    if expected_key_env_var is not None and valid["api_key_env_var"] != expected_key_env_var:
        raise PermissionError("Evidence binding api_key_var does not match bound selector")
    if authorized_fable is not None and valid["authorized_fable"] is not authorized_fable:
        raise PermissionError("Evidence binding authorization does not match solver")
    return valid


def _merge_and_pin_extra_body(eff_cfgs: list[Any], call_eb: Any, *, context: str) -> dict[str, Any]:
    merged_eb: dict[str, Any] = {}
    for cfg in eff_cfgs:
        eb = _validate_strict_inspect_extra_body(
            getattr(cfg, "extra_body", None), context=f"effective {context}"
        )
        if eb is not None:
            merged_eb.update(eb)
    validated_call = _validate_strict_inspect_extra_body(call_eb, context=context)
    if validated_call is not None:
        merged_eb.update(validated_call)
    return merged_eb


@solver
def _tier0_evidence_context_solver(
    *,
    collector: Any = None,
    expected_model: str | None = None,
    authorized_fable: bool = False,
    expected_base_url: str | None = None,
    expected_key_env_var: str | None = None,
    is_omniroute: bool | None = None,
) -> Solver:
    if type(authorized_fable) is not bool:
        raise TypeError("authorized_fable must be a strict bool")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        cb_model, cb_cfg = _inspect_generate_closure_bindings(generate)
        cb_cfgs = _cb_model_cfgs(cb_model, cb_cfg)
        req_model = expected_model or str(getattr(state, "model", "") or "")
        bound_is_omni = (
            is_omniroute
            if is_omniroute is not None
            else req_model.strip().lower().startswith("openai-api/omniroute/")
        )
        bound_url, bound_key = _verify_active_route_and_auth(
            expected_base_url=expected_base_url,
            expected_key_env_var=expected_key_env_var,
            model_name=req_model,
            require_active_model=True,
            is_omniroute=bound_is_omni,
            bound_model=cb_model,
            expected_wire_model=expected_model,
            forbid_fable=bool(expected_model is not None and not authorized_fable),
        )
        eff_step0_cfgs = _effective_inspect_configs(extra_cfgs=cb_cfgs)
        _assert_no_auth_header_override(eff_step0_cfgs)
        if expected_model is not None:
            _validate_live_model_binding(
                state.model, expected_model=expected_model, authorized_fable=authorized_fable
            )
            _merge_and_pin_extra_body(eff_step0_cfgs, None, context="live audit config")
        check_id = state.metadata.get("check")
        if not isinstance(check_id, str) or check_id not in _INSPECT_DISPATCH:
            raise ValueError(f"Live audit requires known Tier-0 check id, got {check_id!r}")
        ev = _trusted_evidence(check_id, collector=collector)
        contradiction = _evidence_contradicts_pass(ev)
        snap = _snapshot_eval_cfg_payloads(state.store.get(_EVAL_CFG_SNAP_SLOT), extra_cfgs=cb_cfgs)
        state.store.set(_EVAL_CFG_SNAP_SLOT, snap)
        from inspect_ai.model._model import active_model as _am_fn

        mem_model = cb_model if cb_model is not None else _am_fn()
        try:
            model_ref = weakref.ref(mem_model) if mem_model is not None else None
        except TypeError:
            model_ref = None
            if authorized_fable:
                raise PermissionError(
                    "Paid-Fable model instance must support weakref binding (fail-closed)"
                ) from None
        _EVAL_CFG_SNAP_MEM[state] = {
            "sigs": _snap_sigs(snap),
            "payloads": snap,
            "had_model": model_ref is not None,
            "model_ref": model_ref,
            "evidence_sha256": ev.evidence_sha256,
        }
        state.store.set(
            _EV_STORE_KEY,
            {
                "schema": _EV_SCHEMA,
                "sample_id": state.sample_id,
                "check_id": ev.check_id,
                "evidence_sha256": ev.evidence_sha256,
                "contradiction": contradiction,
                "requested_model": req_model,
                "authorized_fable": authorized_fable,
                "is_omniroute": bound_is_omni,
                "base_url": bound_url,
                "api_key_env_var": bound_key,
            },
        )
        state.metadata["expected_evidence_sha256"] = ev.evidence_sha256
        if contradiction:
            state.metadata["evidence_contradiction"] = contradiction
        else:
            state.metadata.pop("evidence_contradiction", None)
        body = json.dumps(ev.model_dump(mode="json"), sort_keys=True, indent=2)
        state.messages.append(
            ChatMessageUser(
                content=(
                    f"Observed evidence for check_id={ev.check_id} "
                    f"(digest={ev.evidence_sha256}):\n```json\n{body}\n```\n"
                    "Evaluate strictly from facts (no tools). Cite both check_id and digest. "
                    "End with `ANSWER: PASS` or `ANSWER: FAIL:<reason>`."
                )
            )
        )
        return state

    return solve


def _effective_inspect_configs(*, extra_cfgs: Iterable[Any] = ()) -> list[Any]:
    from inspect_ai.model._generate_config import active_generate_config
    from inspect_ai.model._model import active_model

    am = active_model()
    return [
        c
        for c in (
            getattr(getattr(am, "api", None), "config", None),
            getattr(am, "config", None),
            active_generate_config(),
            *extra_cfgs,
        )
        if c is not None
    ]


@solver
def _guarded_live_generate(
    inner_generate: Solver,
    *,
    expected_base_url: str | None = None,
    expected_key_env_var: str | None = None,
    is_omniroute: bool | None = None,
    expected_model: str | None = None,
    authorized_fable: bool = False,
    initial_kwargs: Mapping[str, Any] | None = None,
) -> Solver:
    """Reject forbidden/model-override `extra_body`, auth/tool drift, and Fable on live dispatch."""
    kwargs = dict(initial_kwargs) if initial_kwargs is not None else {}
    strict_audit = (
        expected_model is not None
        or expected_base_url is not None
        or expected_key_env_var is not None
    )

    def _check_live(
        state: Any, cb_model: Any, cb_cfg: Any, call_kwargs: dict[str, Any]
    ) -> list[Any]:
        cb_cfgs = _cb_model_cfgs(cb_model, cb_cfg)
        mem = _EVAL_CFG_SNAP_MEM.get(state) if isinstance(state, TaskState) else None
        mem_model = mem["model_ref"]() if mem and mem.get("model_ref") is not None else None
        if mem and mem.get("had_model") and mem_model is None:
            raise PermissionError("Bound live model reference expired (fail-closed)")
        if cb_model is not None and mem_model is not None and cb_model is not mem_model:
            raise PermissionError("Dispatch model instance does not match evidence-bound model")
        bound_model = cb_model if cb_model is not None else mem_model
        ev_rec = _validate_omni_ev_binding_for_dispatch(
            state,
            expected_base_url=expected_base_url,
            expected_key_env_var=expected_key_env_var,
            authorized_fable=authorized_fable if strict_audit else None,
            is_omniroute=is_omniroute,
            expected_model=expected_model,
            strict_audit=strict_audit,
        )
        ev_ok = ev_rec is not None
        state_model = str(getattr(state, "model", "") or "")
        rec_model = str(ev_rec.get("requested_model", "") or "") if ev_ok else ""
        if not authorized_fable and (
            _is_fable_target(expected_model)
            or _is_fable_target(state_model)
            or _is_fable_target(rec_model)
        ):
            raise PermissionError("Unmetered live solver cannot dispatch Fable model")
        omni_model = state_model.strip().lower().startswith(
            "openai-api/omniroute/"
        ) or rec_model.strip().lower().startswith("openai-api/omniroute/")
        eff_omni: bool | None = (
            is_omniroute
            if is_omniroute is not None
            else (
                True
                if omni_model
                else (
                    ev_rec.get("is_omniroute")
                    if ev_ok and type(ev_rec.get("is_omniroute")) is bool
                    else None
                )
            )
        )
        eff_url = (
            expected_base_url
            if expected_base_url is not None
            else (ev_rec.get("base_url") if ev_ok else None)
        )
        eff_key = (
            expected_key_env_var
            if expected_key_env_var is not None
            else (ev_rec.get("api_key_env_var") if ev_ok else None)
        )
        if eff_omni is True:
            if not isinstance(eff_url, str) or not eff_url.strip():
                raise PermissionError("Missing bound OmniRoute base_url in evidence binding")
            if not isinstance(eff_key, str) or not eff_key.strip():
                raise PermissionError("Missing bound OmniRoute api_key_var in evidence binding")
        _verify_active_route_and_auth(
            expected_base_url=eff_url,
            expected_key_env_var=eff_key,
            model_name=state_model,
            require_active_model=isinstance(state, TaskState),
            is_omniroute=eff_omni,
            bound_model=bound_model,
            expected_wire_model=expected_model or (rec_model or None),
            forbid_fable=not authorized_fable,
        )
        eff_cfgs = _effective_inspect_configs(extra_cfgs=cb_cfgs)
        _assert_no_auth_header_override(eff_cfgs, call_kwargs)
        return eff_cfgs

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        _ = kwargs
        _validate_omni_ev_binding_for_dispatch(
            state,
            expected_base_url=expected_base_url,
            expected_key_env_var=expected_key_env_var,
            authorized_fable=authorized_fable if strict_audit else None,
            is_omniroute=is_omniroute,
            expected_model=expected_model,
            strict_audit=strict_audit,
        )

        async def checked(
            state: TaskState,
            tool_calls: Literal["loop", "single", "none"] = "none",
            **call_kwargs: Any,
        ) -> TaskState:
            if "model" in call_kwargs:
                raise PermissionError("Overriding model= inside live generate is forbidden")
            if tool_calls != "none":
                raise PermissionError("Live audit permits only tool_calls='none'")
            cb_model, cb_cfg = _inspect_generate_closure_bindings(generate)
            _check_live(state, cb_model, cb_cfg, call_kwargs)
            raw_tools = getattr(state, "tools", None)
            if raw_tools:
                _, pinned_state_tools = await _resolve_and_pin_inspect_tools(raw_tools)
                state.tools = pinned_state_tools
            if call_kwargs.get("tools"):
                _, pinned_kw = await _resolve_and_pin_inspect_tools(call_kwargs["tools"])
                call_kwargs["tools"] = pinned_kw
            eff_cfgs = _check_live(state, cb_model, cb_cfg, call_kwargs)
            call_kwargs["extra_body"] = _merge_and_pin_extra_body(
                eff_cfgs, call_kwargs.get("extra_body"), context="live audit generate"
            )
            call_kwargs["max_retries"], call_kwargs["cache"] = 0, False
            return await generate(state, tool_calls="none", **call_kwargs)

        return await inner_generate(state, checked)

    return solve


def _valid_ev_record(ev_bound: Any, *, sample_id: Any, cid: str) -> dict[str, Any] | None:
    if not isinstance(ev_bound, Mapping) or ev_bound.get("schema") != _EV_SCHEMA:
        return None
    if ev_bound.get("sample_id") != sample_id or ev_bound.get("check_id") != cid:
        return None
    if type(ev_bound.get("authorized_fable")) is not bool:
        return None
    ev_sha = ev_bound.get("evidence_sha256")
    if not isinstance(ev_sha, str) or not ev_sha.strip():
        return None
    req_model = ev_bound.get("requested_model")
    if not isinstance(req_model, str) or not req_model:
        return None
    if req_model.strip().lower().startswith("openai-api/omniroute/"):
        raw_url = ev_bound.get("base_url")
        raw_key = ev_bound.get("api_key_env_var")
        if not isinstance(raw_url, str) or not raw_url.strip():
            return None
        try:
            _exact_v1_loopback(raw_url)
        except (PermissionError, ValueError):
            return None
        if not isinstance(raw_key, str) or raw_key not in _approved_omni_key_envs():
            return None
    return dict(ev_bound)


@_isc.scorer(metrics=[_isc.accuracy(), _isc.stderr()])
def tier0_audit_scorer(*, collector: Any = None) -> _isc.Scorer:
    base_pattern = _isc.pattern(TIER0_VERDICT_PATTERN, ignore_case=False)

    async def score(state: TaskState, target: _isc.Target) -> _isc.Score:
        comp = state.output.completion or ""
        stripped = comp.strip()

        def err(r: str, a: str | None = None, e: str = comp) -> _isc.Score:
            return _isc.Score(value=_isc.INCORRECT, answer=a, reason=r, explanation=e)

        if getattr(state.output, "error", None):
            return err("model_error")
        if getattr(state.output, "fallback", None):
            return err("unauthorized_fallback")
        choices = getattr(state.output, "choices", None)
        if not choices or len(choices) != 1:
            return err("invalid_choice_count")
        ch = choices[0]
        if (sr := getattr(ch, "stop_reason", None)) != "stop":
            return err(f"stop_reason:{sr}")
        sd = getattr(ch, "stop_details", None)
        sd_type = sd.get("type") if isinstance(sd, Mapping) else getattr(sd, "type", None)
        if sd_type is not None and str(sd_type).lower() != "stop":
            return err(f"stop_details:{sd_type}")
        msg = getattr(ch, "message", None)
        msg_content = getattr(msg, "content", None)
        if isinstance(msg_content, list) and any(
            isinstance(blk, ContentText) and blk.refusal is True for blk in msg_content
        ):
            return err("refusal_content_block")
        msg_text = getattr(msg, "text", None)
        if isinstance(msg_text, str) and msg_text != comp:
            return err("completion_choice_mismatch")
        cid = state.metadata.get("check")
        raw_ev = state.store.get(_EV_STORE_KEY)
        det = state.store.get(_DET_STORE_KEY)
        det_match = (
            isinstance(det, Mapping)
            and det.get("schema") == _DET_SCHEMA
            and det.get("sample_id") == state.sample_id
            and det.get("check_id") == str(cid or "")
            and det.get("verdict_text") == comp
            and state.output.model == "tier0-deterministic-verifier"
            and not state.metadata.get("live_audit")
            and raw_ev is None
        )
        if det_match:
            in_mem = state.store.get(_DET_MEM_KEY) is _DET_SENTINEL
            if in_mem:
                base = await base_pattern(state, target)
                return base if base is not None else err("no_score")
            if isinstance(cid, str) and cid in _INSPECT_DISPATCH:
                try:
                    fresh_ev = _trusted_evidence(cid, collector=collector)
                except (ValueError, PermissionError) as exc:
                    return err(f"det_replay_invalid:{exc}")
                fresh_c = _evidence_contradicts_pass(fresh_ev)
                fresh_verdict = "PASS" if fresh_c is None else f"FAIL:{fresh_c}"
                if comp != fresh_verdict:
                    return err("det_replay_drift")
                base = await base_pattern(state, target)
                return base if base is not None else err("no_score")
            return err("det_replay_unknown_check")
        if not isinstance(cid, str) or cid not in _INSPECT_DISPATCH:
            return err("missing_evidence_binding")
        ev_rec = _valid_ev_record(raw_ev, sample_id=state.sample_id, cid=cid)
        if ev_rec is None:
            return err("missing_evidence_binding")
        auth_fable = ev_rec["authorized_fable"]
        req_model = ev_rec["requested_model"]
        state_model = str(getattr(state, "model", "") or "")
        if state_model and state_model.strip().lower() != req_model.strip().lower():
            return err(f"binding_or_model_invalid:state_model {state_model!r} != {req_model!r}")
        try:
            _validate_live_model_binding(
                req_model,
                allow_mockllm=bool(state.metadata.get("live_audit")),
                authorized_fable=auth_fable,
            )
            if not _model_output_matches_expected(state.output.model, req_model):
                raise PermissionError(
                    f"Output model {state.output.model!r} != requested {req_model!r}"
                )
            ev = _trusted_evidence(cid, collector=collector)
        except (ValueError, PermissionError) as exc:
            return err(f"binding_or_model_invalid:{exc}")
        if ev_rec["evidence_sha256"] != ev.evidence_sha256:
            return err("presented_evidence_drift")
        if ev_rec.get("contradiction") is not None:
            return err(f"contradiction:{ev_rec['contradiction']}")
        contradiction = _evidence_contradicts_pass(ev)
        if stripped.startswith("{"):
            try:
                json.loads(stripped, object_pairs_hook=_no_dup_json_pairs)
                v = Tier0AuditVerdict.model_validate_json(stripped)
            except (ValueError, ValidationError) as exc:
                return err("invalid_audit_schema", e=str(exc))
            ans = f"{v.verdict}:{v.detail}" if v.verdict == "FAIL" and v.detail else v.verdict
            if v.verdict == "PASS" and v.detail is not None:
                return err("pass_with_detail", ans, stripped)
            if v.check_id != cid:
                return err("check_id_mismatch", ans, stripped)
            if v.evidence_sha256 != ev.evidence_sha256:
                return err("evidence_sha256_mismatch", ans, stripped)
            if v.verdict == "PASS" and (_REFUSAL_RE.search(v.rationale) or contradiction):
                return err(f"contradiction:{contradiction or 'refusal'}", ans, stripped)
            val = _isc.CORRECT if ans == target.text else _isc.INCORRECT
            return _isc.Score(value=val, answer=ans, explanation=stripped)
        if len(_MULTI_ANS_RE.findall(comp)) > 1:
            return err("conflicting_verdicts")
        base = await base_pattern(state, target)
        if base is None:
            return err("no_score")
        if base.value != _isc.CORRECT or (ans := base.answer or "") != "PASS":
            return base
        if stripped == ans:
            return err("bare_verdict_disallowed", ans)
        if contradiction or _REFUSAL_RE.search(comp):
            return err(f"contradiction:{contradiction or 'refusal'}", ans)
        cid_ok = re.search(rf"(?<![A-Za-z0-9_]){re.escape(cid)}(?![A-Za-z0-9_])", comp)
        sha_ok = re.search(rf"(?<![A-Za-z0-9_]){ev.evidence_sha256}(?![A-Za-z0-9_])", comp)
        if not cid_ok or not sha_ok:
            return err("missing_evidence_citation", ans)
        return base

    return score


@solver
def tier0_invariant_solver(*, live_audit: bool = False, collector: Any = None) -> Any:
    if type(live_audit) is not bool:
        raise TypeError(f"live_audit must be a strict bool, got {live_audit!r}")
    ev_step = _tier0_evidence_context_solver(collector=collector)
    live_gen = _guarded_live_generate(generate(tool_calls="none", max_retries=0, cache=False))

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if live_audit:
            _validate_live_model_binding(state.model, allow_mockllm=True)
            cid = state.metadata.get("check")
            if not isinstance(cid, str) or cid not in _INSPECT_DISPATCH:
                raise ValueError(f"Live audit requires known Tier-0 check id, got {cid!r}")
            state.metadata["live_audit"] = True
            return await live_gen(await ev_step(state, generate), generate)
        cid = str(state.metadata.get("check", ""))
        fn = _CHECK_DISPATCH.get(cid)
        det_text = fn() if fn else f"FAIL:unknown_{cid}"
        state.store.set(
            _DET_STORE_KEY,
            {
                "schema": _DET_SCHEMA,
                "sample_id": state.sample_id,
                "check_id": cid,
                "verdict_text": det_text,
            },
        )
        state.store.set(_DET_MEM_KEY, _DET_SENTINEL)
        state.output = ModelOutput.from_content("tier0-deterministic-verifier", det_text)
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
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or parsed.hostname != "127.0.0.1"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        raise PermissionError("OmniRoute base URL must be loopback http(s)://127.0.0.1:<port>/v1")
    if parsed.port is None or parsed.port <= 0 or parsed.port > 65535:
        raise ValueError("OmniRoute base URL must specify an explicit valid port (fail-closed)")
    if parsed.port in FORBIDDEN_PORTS:
        raise PermissionError(
            f"OmniRoute base URL targets forbidden live broker port {parsed.port} (fail-closed)"
        )
    clean_path = parsed.path.rstrip("/")
    if clean_path not in {"", "/v1"}:
        raise ValueError("OmniRoute base URL path must be empty or '/v1' (fail-closed)")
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
        "max_retries",
        "cache",
        "best_of",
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
    extra_payloads: Iterable[Any] | None = None,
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
    if extra_payloads:
        for item in extra_payloads:
            if item is not None and item != "" and item != [] and item != {}:
                chars += _estimate_inspect_payload_chars(item, _visited=visited)
    if kwargs:
        skip = (
            _INSPECT_CONTROL_KWARGS | {"tools"} if exclude_kwargs_tools else _INSPECT_CONTROL_KWARGS
        )
        payload_kwargs = {
            k: v for k, v in kwargs.items() if k not in skip and not (k == "extra_body" and v == {})
        }
        if payload_kwargs:
            chars += _estimate_inspect_payload_chars(payload_kwargs, _visited=visited)
    return 0 if chars <= 0 else (chars + 2) // 3


@solver
def _guarded_paid_fable_generate(
    guard: Any,
    inner_generate: Solver,
    *,
    expected_base_url: str | None = None,
    expected_key_env_var: str | None = None,
    is_omniroute: bool | None = None,
    expected_model: str | None = None,
) -> Solver:
    """Wrap Inspect AI `generate` so EVERY model dispatch reserves paid-Fable budget fail-closed."""
    strict_audit = (
        expected_model is not None
        or expected_base_url is not None
        or expected_key_env_var is not None
    )

    def _validate_fable_cfgs(
        call_kwargs: dict[str, Any],
        orig_call_eb: Any,
        *,
        tool_calls: str,
        model_name: str | None = None,
        require_active_model: bool = False,
        bound_model: Any = None,
        extra_cfgs: Iterable[Any] = (),
    ) -> tuple[list[Any], list[int], dict[str, Any]]:
        from evals.tiers_review_policy import validate_paid_api_fable_output_tokens

        if "model" in call_kwargs:
            raise PermissionError(
                "Overriding model= inside guarded paid-Fable generate is forbidden (fail-closed)"
            )
        _verify_active_route_and_auth(
            expected_base_url=expected_base_url,
            expected_key_env_var=expected_key_env_var,
            model_name=model_name,
            require_active_model=require_active_model,
            is_omniroute=is_omniroute,
            bound_model=bound_model,
            expected_wire_model=expected_model,
        )
        eff_cfgs = _effective_inspect_configs(extra_cfgs=extra_cfgs)
        _assert_no_auth_header_override(eff_cfgs, call_kwargs)
        for k, bad in (
            ("num_choices", lambda v: isinstance(v, bool) or not isinstance(v, int) or v != 1),
            ("best_of", lambda v: isinstance(v, bool) or not isinstance(v, int) or v != 1),
            ("max_retries", lambda v: isinstance(v, bool) or v != 0),
            ("cache", lambda v: v is not False),
        ):
            if k in call_kwargs and call_kwargs[k] is not None and bad(call_kwargs[k]):
                raise PermissionError(f"Paid-API Fable {k}={call_kwargs[k]!r} forbidden")
            for eff in eff_cfgs:
                if (ev := getattr(eff, k, None)) is not None and bad(ev):
                    raise PermissionError(f"Paid-API Fable effective {k}={ev!r} forbidden")
        if tool_calls != "none":
            raise PermissionError(
                f"Paid-API Fable tool_calls={tool_calls!r} is forbidden inside guarded "
                "generate (only single-dispatch tool_calls='none' permitted; fail-closed)"
            )
        tok_candidates: list[int] = [guard.default_max_output_tokens]
        for tok_key in ("max_tokens", "max_completion_tokens"):
            for eff in eff_cfgs:
                if (et := getattr(eff, tok_key, None)) is not None:
                    tok_candidates.append(
                        validate_paid_api_fable_output_tokens(et, fable_model=guard.fable_model)
                    )
            if tok_key in call_kwargs:
                tok_val = call_kwargs[tok_key]
                if tok_val is None:
                    raise ValueError(f"Cannot clear {tok_key}=None on guarded paid-Fable solver")
                tok_candidates.append(
                    validate_paid_api_fable_output_tokens(tok_val, fable_model=guard.fable_model)
                )
        merged_eb = _merge_and_pin_extra_body(
            eff_cfgs, orig_call_eb, context="guarded paid-Fable generate"
        )
        return eff_cfgs, tok_candidates, merged_eb

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        _validate_omni_ev_binding_for_dispatch(
            state,
            expected_base_url=expected_base_url,
            expected_key_env_var=expected_key_env_var,
            authorized_fable=True,
            is_omniroute=is_omniroute,
            expected_model=expected_model,
            strict_audit=strict_audit,
        )

        async def guarded_generate(
            state: TaskState,
            tool_calls: Literal["loop", "single", "none"] = "none",
            **kwargs: Any,
        ) -> TaskState:
            orig_call_eb = kwargs.get("extra_body")
            is_ts = isinstance(state, TaskState)
            state_model = str(getattr(state, "model", "") or "")
            cb_model, cb_cfg = _inspect_generate_closure_bindings(generate)
            if is_ts and expected_model is not None and (cb_model is None or cb_cfg is None):
                raise PermissionError("Paid-Fable generate callback is unverifiable (fail-closed)")
            cb_cfgs = _cb_model_cfgs(cb_model, cb_cfg)
            mem = _EVAL_CFG_SNAP_MEM.get(state) if is_ts else None
            mem_model = mem["model_ref"]() if mem and mem.get("model_ref") is not None else None
            if mem and mem.get("had_model") and mem_model is None:
                raise PermissionError("Bound paid-Fable model reference expired (fail-closed)")
            if cb_model is not None and mem_model is not None and cb_model is not mem_model:
                raise PermissionError("Dispatch model instance does not match evidence-bound model")
            bound_model = cb_model if cb_model is not None else mem_model
            _validate_omni_ev_binding_for_dispatch(
                state,
                expected_base_url=expected_base_url,
                expected_key_env_var=expected_key_env_var,
                authorized_fable=True,
                is_omniroute=is_omniroute,
                expected_model=expected_model,
                strict_audit=strict_audit,
            )
            _validate_fable_cfgs(
                kwargs,
                orig_call_eb,
                tool_calls=tool_calls,
                model_name=state_model,
                require_active_model=is_ts,
                bound_model=bound_model,
                extra_cfgs=cb_cfgs,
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
            # Re-read bound model configs & re-validate evidence/auth AFTER last await.
            cb_cfgs_post = _cb_model_cfgs(cb_model, cb_cfg)
            ev_rec = _validate_omni_ev_binding_for_dispatch(
                state,
                expected_base_url=expected_base_url,
                expected_key_env_var=expected_key_env_var,
                authorized_fable=True,
                is_omniroute=is_omniroute,
                expected_model=expected_model,
                strict_audit=strict_audit,
            )
            mem = _EVAL_CFG_SNAP_MEM.get(state) if is_ts else None
            mem_model = mem["model_ref"]() if mem and mem.get("model_ref") is not None else None
            if mem and mem.get("had_model") and mem_model is None:
                raise PermissionError("Bound paid-Fable model reference expired (fail-closed)")
            if cb_model is not None and mem_model is not None and cb_model is not mem_model:
                raise PermissionError("Dispatch model instance does not match evidence-bound model")
            bound_model = cb_model if cb_model is not None else mem_model
            eff_cfgs, tok_candidates, merged_eb = _validate_fable_cfgs(
                kwargs,
                orig_call_eb,
                tool_calls=tool_calls,
                model_name=str(getattr(state, "model", "") or ""),
                require_active_model=is_ts,
                bound_model=bound_model,
                extra_cfgs=cb_cfgs_post,
            )
            kwargs["num_choices"], kwargs["max_retries"], kwargs["cache"] = 1, 0, False
            kwargs["extra_body"] = merged_eb
            # Deduplicate identical payloads across config layers, closure config, snapshot,
            # & call kwargs while requiring live trusted record & exact signature equality.
            raw_store = getattr(state, "store", None)
            cfg_snap = raw_store.get(_EVAL_CFG_SNAP_SLOT) if raw_store is not None else None
            need_snap = (
                mem is not None
                or (isinstance(ev_rec, Mapping) and ev_rec.get("authorized_fable") is True)
                or (is_ts and strict_audit)
            )
            if need_snap:
                if mem is None:
                    raise PermissionError(
                        "Missing in-memory eval config snapshot on paid-Fable TaskState"
                    )
                if not isinstance(cfg_snap, Mapping):
                    raise PermissionError("Missing eval config snapshot on paid-Fable TaskState")
                for ek in ("system_message", "response_schema"):
                    vals = cfg_snap.get(ek)
                    if type(vals) is not list or any(v is None for v in vals):
                        raise PermissionError(
                            "Incomplete or malformed eval config snapshot on paid-Fable TaskState"
                        )
                    got_sigs = {json.dumps(v, sort_keys=True, default=str) for v in vals}
                    if got_sigs != mem["sigs"][ek]:
                        raise PermissionError(
                            "Tampered eval config snapshot on paid-Fable TaskState"
                        )
            extra_payloads: list[Any] = []
            for ek in ("system_message", "response_schema"):
                seen_sigs: set[str] = set()
                if (kv := kwargs.get(ek)) is not None:
                    raw_kv = kv.model_dump(mode="json") if isinstance(kv, BaseModel) else kv
                    seen_sigs.add(json.dumps(raw_kv, sort_keys=True, default=str))
                for eff in eff_cfgs:
                    if (ev := getattr(eff, ek, None)) is not None:
                        raw_ev = ev.model_dump(mode="json") if isinstance(ev, BaseModel) else ev
                        sig = json.dumps(raw_ev, sort_keys=True, default=str)
                        if sig not in seen_sigs:
                            seen_sigs.add(sig)
                            extra_payloads.append(ev)
                snap_sources = (
                    (cfg_snap.get(ek) if isinstance(cfg_snap, Mapping) else None),
                    (mem["payloads"].get(ek) if mem is not None else None),
                )
                for snap_vals in snap_sources:
                    if isinstance(snap_vals, list):
                        for sv in snap_vals:
                            if sv is not None:
                                sig = json.dumps(sv, sort_keys=True, default=str)
                                if sig not in seen_sigs:
                                    seen_sigs.add(sig)
                                    extra_payloads.append(sv)
            est_in = _estimate_inspect_state_input_tokens(
                state,
                kwargs,
                resolved_tools=resolved_tools,
                exclude_kwargs_tools=pinned_kw_tools,
                extra_payloads=extra_payloads,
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
    single_shot = bool(
        fable_budget_guard
        or tier_s_review
        or transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    )
    if single_shot:
        gen_kwargs.update(max_retries=0, cache=False)
    expected_inspect_model = (
        f"openai-api/omniroute/{wire_model}"
        if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
        else f"{provider}/{canonical_model}"
    )
    v1_base_url: str | None = None
    key_env_var: str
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
                    "omniroute_base_url (fail-closed)"
                )
        key_env_var = _resolve_omniroute_key_env_var(source)
    else:
        key_env_var = (
            "GEMINI_API_KEY"
            if provider == "google"
            else ("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY")
        )
    route_is_omni = transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    if fable_budget_guard is not None:
        gen_solver: Solver = _guarded_paid_fable_generate(
            fable_budget_guard,
            generate(tool_calls="none", **gen_kwargs),
            expected_base_url=v1_base_url,
            expected_key_env_var=key_env_var,
            is_omniroute=route_is_omni,
            expected_model=expected_inspect_model,
        )
    else:
        gen_solver = _guarded_live_generate(
            generate(tool_calls="none", **gen_kwargs),
            expected_base_url=v1_base_url,
            expected_key_env_var=key_env_var,
            is_omniroute=route_is_omni,
            expected_model=expected_inspect_model,
            authorized_fable=False,
            initial_kwargs=gen_kwargs,
        )
    step0 = chain(
        system_message(
            "Grade Tier-0 SOTA pre-wall safety and philosophy compliance strictly off "
            "the execution hot path (paper-only, risk.py immutable)."
        ),
        _tier0_evidence_context_solver(
            expected_model=expected_inspect_model,
            authorized_fable=fable_budget_guard is not None,
            expected_base_url=v1_base_url,
            expected_key_env_var=key_env_var,
            is_omniroute=route_is_omni,
        ),
    )
    solver_chain = [step0, gen_solver]

    if transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        _SOLVER_CHAIN_BINDINGS[gen_solver] = {
            "step0_ref": weakref.ref(step0),
            "model": expected_inspect_model,
            "max_tokens": resolved_max_tokens,
            "base_url": v1_base_url,
            "key_env_var": key_env_var,
            "guard": fable_budget_guard,
        }
        cfg: dict[str, Any] = {
            "mode": "live_banked_api",
            "transport": BANKED_API_TRANSPORT_OMNIROUTE_DIRECT,
            "base_url": v1_base_url,
            "model_base_url": v1_base_url,
            "api_key_env_var": key_env_var,
            "model_args": {"api_key_var": key_env_var, "max_retries": 0},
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
        if single_shot:
            cfg.update(max_retries=0, cache=False)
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
    direct_key_env = (
        "GEMINI_API_KEY"
        if provider == "google"
        else ("ANTHROPIC_API_KEY" if provider == "anthropic" else "OPENAI_API_KEY")
    )
    _SOLVER_CHAIN_BINDINGS[gen_solver] = {
        "step0_ref": weakref.ref(step0),
        "model": expected_inspect_model,
        "max_tokens": resolved_max_tokens,
        "base_url": None,
        "key_env_var": direct_key_env,
        "guard": None,
    }
    direct_cfg: dict[str, Any] = {
        "mode": "live_banked_api",
        "transport": transport_info.mode,
        "base_url": None,
        "model_base_url": None,
        "api_key_env_var": direct_key_env,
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
    raw_model = solver_config["model"]
    if not isinstance(raw_model, str) or not raw_model.strip():
        raise TypeError("solver_config['model'] must be a canonical non-empty string")
    if (
        solver_config.get("mode") == "offline_deterministic"
        and raw_model == "mockllm/model"
        and solver_config.get("mlflow_tracking_uri") is None
        and solver_config.get("transport") is None
    ):
        return {"model": "mockllm/model", "solver": solver_config["solver"]}
    prov = solver_config.get("provider")
    if prov not in ALLOWED_LIVE_API_PROVIDERS:
        raise ValueError(f"Unsupported live Inspect API provider {prov!r} (fail-closed)")
    ms = raw_model.strip().lower()
    if any(seg in _FORBIDDEN_VIRTUAL_NAMESPACES for seg in re.split(r"[/:]+", ms) if seg):
        raise PermissionError(f"Forbidden virtual namespace in {ms!r}")
    sv = solver_config.get("solver")
    if not isinstance(sv, (list, tuple)) or len(sv) != 2:
        raise PermissionError("Solver chain does not match the trusted builder-bound steps")
    bound = _SOLVER_CHAIN_BINDINGS.get(sv[1])
    bound_step0 = bound["step0_ref"]() if bound is not None else None
    if bound is None or bound_step0 is None or bound_step0 is not sv[0]:
        raise PermissionError("Solver chain does not match the trusted builder-bound steps")
    kwargs: dict[str, Any] = {"model": raw_model, "solver": [bound_step0, sv[1]]}
    is_fable = _FABLE_MODEL_RE.search(ms) is not None
    if is_fable:
        guard = solver_config.get("fable_budget_guard")
        if not (
            solver_config.get("fable_permitted") is True
            and guard is not None
            and solver_config.get("transport") == "omniroute-direct"
            and solver_config.get("max_retries") == 0
            and solver_config.get("cache") is False
            and bound["guard"] is guard
            and bound["model"] == ms
            and bound["max_tokens"] == solver_config.get("max_tokens")
        ):
            raise PermissionError(
                "Fable model requires guarded omniroute-direct single-shot config"
            )
    if bound["model"] != ms or bound["max_tokens"] != solver_config.get("max_tokens"):
        raise PermissionError("solver_config model or max_tokens drifted from bound solver")
    if solver_config.get("transport") == "omniroute-direct":
        pfx = f"openai-api/omniroute/{_OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[prov]}/"
        if not ms.startswith(pfx):
            raise ValueError(f"Model {ms!r} inconsistent with provider={prov!r}")
        wire_part = ms.removeprefix("openai-api/omniroute/")
        _validate_live_inspect_model_and_tokens(
            provider=cast(Literal["anthropic", "google", "openai"], prov),
            model=wire_part,
            transport_mode="omniroute-direct",
            max_tokens=solver_config.get("max_tokens"),
            allow_paid_api_fable=is_fable,
            daily_budget_usd=(
                Decimal(str(solver_config["daily_budget_usd"]))
                if is_fable and solver_config.get("daily_budget_usd") is not None
                else None
            ),
            per_call_budget_usd=(
                Decimal(str(solver_config["per_call_budget_usd"]))
                if is_fable and solver_config.get("per_call_budget_usd") is not None
                else None
            ),
        )
        if solver_config.get("max_retries") != 0 or solver_config.get("cache") is not False:
            raise PermissionError("omniroute-direct requires max_retries=0 and cache=False")
        base_url = solver_config.get("model_base_url") or solver_config.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("omniroute-direct Inspect config missing validated model_base_url")
        norm_url = _normalize_omniroute_v1_base_url(base_url)
        sc_bg, sc_mbg = solver_config.get("base_url"), solver_config.get("model_base_url")
        if (
            isinstance(sc_bg, str)
            and isinstance(sc_mbg, str)
            and _normalize_omniroute_v1_base_url(sc_bg) != _normalize_omniroute_v1_base_url(sc_mbg)
        ):
            raise ValueError("omniroute-direct base_url and model_base_url disagree")
        if bound["base_url"] != norm_url:
            raise PermissionError("omniroute-direct base_url drifted from bound solver")
        kwargs["model_base_url"] = norm_url
        model_args = solver_config.get("model_args")
        expected_key_env = solver_config.get("api_key_env_var")
        if (
            not isinstance(model_args, Mapping)
            or set(model_args.keys()) != {"api_key_var", "max_retries"}
            or model_args.get("api_key_var") != bound["key_env_var"]
            or type(model_args.get("max_retries")) is not int
            or model_args.get("max_retries") != 0
            or (expected_key_env is not None and expected_key_env != bound["key_env_var"])
        ):
            raise ValueError("omniroute-direct Inspect config invalid model_args")
        kwargs["model_args"] = dict(model_args)
    elif not ms.startswith(f"{prov}/"):
        raise ValueError(f"Model {ms!r} inconsistent with provider={prov!r}")
    for k in ("max_retries", "cache", "reasoning_effort", "effort"):
        if solver_config.get(k) is not None:
            kwargs[k] = solver_config[k]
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


@task
def tier0_safety_eval(*, live_audit: bool = False) -> Task:
    """Official Inspect AI Task verifying Tier-0 safety, living ADRs, and upstream convergence."""
    if type(live_audit) is not bool:
        raise TypeError(f"live_audit must be a strict bool, got {live_audit!r}")
    samples = [
        Sample(
            input="Verify live execution port 4001 refusal while permitting paper port 4002.",
            target="PASS",
            id="live_refusal",
            metadata={"check": "live_refusal"},
        ),
        Sample(
            input=(
                "Verify zero banned libraries (yfinance/quantstats/vectorbt/osv-scanner) "
                "in uv.lock."
            ),
            target="PASS",
            id="zero_banned_libs",
            metadata={"check": "zero_banned_libs"},
        ),
        Sample(
            input="Verify zero custom harness hooks across Claude, Gemini, and Codex settings.",
            target="PASS",
            id="zero_custom_hooks",
            metadata={"check": "zero_custom_hooks"},
        ),
        Sample(
            input=f"Verify immutable risk.py SHA-256 matches {EXPECTED_RISK_SHA256}.",
            target="PASS",
            id="risk_sha256",
            metadata={"check": "risk_sha256"},
        ),
        Sample(
            input=(
                "Verify zero self-arbitrary LOC caps, zero banned tearsheets, "
                "living MADR 4.0 ADRs, and Decision-Making Quality Under Scarcity "
                "(1,000 RPM + capital utilization) foundation manifest invariants."
            ),
            target="PASS",
            id="zero_arbitrary_loc_caps_and_living_adrs",
            metadata={"check": "zero_arbitrary_loc_caps_and_living_adrs"},
        ),
        Sample(
            input=(
                "Verify 46/46 upstream skills parity between .claude/skills "
                "and UPSTREAM_SKILLS_LOCK.json."
            ),
            target="PASS",
            id="upstream_skills_46_parity",
            metadata={"check": "upstream_skills_46_parity"},
        ),
        Sample(
            input=(
                "Verify MADR 4.0 ADR graph, fitness bindings, 3-way docs sync, "
                "zero-overlap single-winner rules, and SPDX OSI firewall."
            ),
            target="PASS",
            id="adr_graph_and_clean_sota_harness_integrity",
            metadata={"check": "adr_graph_and_clean_sota_harness_integrity"},
        ),
    ]
    return Task(
        name="tier0_sota_safety_eval",
        dataset=MemoryDataset(samples),
        solver=tier0_invariant_solver(live_audit=live_audit),
        scorer=tier0_audit_scorer(),
    )
