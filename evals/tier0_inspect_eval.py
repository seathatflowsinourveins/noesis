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
import shutil
import subprocess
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
from inspect_ai.model import ChatMessageUser, ModelOutput
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    pattern,
    scorer,
    stderr,
)
from inspect_ai.solver import Generate, Solver, TaskState, chain, generate, solver, system_message
from pydantic import BaseModel, ConfigDict, Field, ValidationError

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
_LOCK_BANNED_LIBS = frozenset({"yfinance", "quantstats", "vectorbt", "osv-scanner", "pre-commit"})
_AST_GREP_BANNED_FILTER = r"^(?:no-banned-library-import|no-banned-library-import-in-evals)$"
_SOLE_SOURCE_OF_TRUTH = "sota-upstream-convergence-per-core-trading-philosophy"
TIER0_VERDICT_PATTERN = (
    r"(?:(?:\A|\n)[ \t]*ANSWER:[ \t]*|\A)(PASS|FAIL(?::[A-Za-z0-9_.:/-]+)?)[ \t]*\r?\n?\Z"
)
_SPOILER_RE = re.compile(r"(?:^|[:\s])(?:PASS|FAIL)(?:[:\s]|$)")
_SPOILER_KEYS = frozenset({"verdict", "result", "deterministic_verdict"})
_REFUSAL_RE = re.compile(
    r"(?:cannot|unable to)\s+(?:verify|confirm|determine|inspect)|"
    r"(?:no|don't have|do not have|without)\s+(?:tool\s+)?access|"
    r"(?:insufficient|missing)\s+evidence",
    re.IGNORECASE,
)


class Tier0CheckEvidence(BaseModel):
    """Strict, spoiler-free factual telemetry passed to grounded live Inspect AI audits."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    check_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    facts: dict[str, Any]
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Tier0AuditVerdict(BaseModel):
    """Strict structured JSON verdict contract for grounded live Inspect AI audits."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    check_id: str = Field(min_length=1)
    verdict: Literal["PASS", "FAIL"]
    detail: str | None = None
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rationale: str = Field(min_length=1)


Tier0CheckEvidence.model_rebuild(_types_namespace={"Any": Any})
Tier0AuditVerdict.model_rebuild(_types_namespace={"Literal": Literal})


def _evidence_sha256(check_id: str, facts: Mapping[str, Any]) -> str:
    raw = json.dumps(
        {"check_id": check_id, "facts": dict(facts)},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _assert_spoiler_free(value: Any, path: str) -> None:
    if isinstance(value, str) and _SPOILER_RE.search(value):
        raise ValueError(f"Evidence at {path} contains verdict spoiler token: {value!r}")
    if isinstance(value, Mapping):
        for k, v in value.items():
            if str(k).lower() in _SPOILER_KEYS:
                raise ValueError(f"Evidence at {path}.{k} contains forbidden verdict key")
            _assert_spoiler_free(v, f"{path}.{k}")
    elif isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _assert_spoiler_free(item, f"{path}[{idx}]")


def _build_evidence(check_id: str, summary: str, facts: dict[str, Any]) -> Tier0CheckEvidence:
    _assert_spoiler_free(summary, f"{check_id}.summary")
    _assert_spoiler_free(facts, f"{check_id}.facts")
    return Tier0CheckEvidence(
        check_id=check_id,
        summary=summary,
        facts=facts,
        evidence_sha256=_evidence_sha256(check_id, facts),
    )


def _scan_banned_imports_with_ast_grep() -> tuple[dict[str, Any], str | None]:
    """Delegate banned-import scanning to pinned upstream `ast-grep` (`sgconfig.yml`)."""
    sib = Path(sys.executable).with_name("ast-grep.exe" if os.name == "nt" else "ast-grep")
    exe = str(sib) if sib.is_file() else shutil.which("ast-grep")
    if exe is None:
        return {"ast_grep_executed": False, "ast_grep_error": "missing"}, "ast_grep_missing"
    cmd = [exe, "scan", "--config", str(REPO_ROOT / "sgconfig.yml")]
    cmd += ["--filter", _AST_GREP_BANNED_FILTER, "--json=compact", "src", "scripts", "evals"]
    try:
        proc = subprocess.run(  # noqa: S603 - fixed argv, shell=False
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60, check=False
        )
        if proc.returncode not in (0, 1):
            err = f"ast_grep_rc_{proc.returncode}"
            return {"ast_grep_executed": False, "ast_grep_rc": proc.returncode}, err
        diags = json.loads(proc.stdout or "[]")
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return {"ast_grep_executed": False, "ast_grep_error": str(exc)[:180]}, "ast_grep_error"
    if not isinstance(diags, list):
        return {"ast_grep_executed": False, "ast_grep_error": "bad_json"}, "ast_grep_invalid_json"
    errs = [
        {"rule": str(d.get("ruleId", "")), "file": str(d.get("file", ""))}
        for d in diags
        if isinstance(d, Mapping) and d.get("severity") == "error"
    ]
    facts = {
        "ast_grep_executed": True,
        "ast_grep_rc": proc.returncode,
        "ast_grep_errors": errs[:25],
    }
    if errs:
        return facts, f"ast_grep:{Path(errs[0]['file']).name}"
    return facts, (f"ast_grep_rc_{proc.returncode}" if proc.returncode != 0 else None)


_BANNED_CAPS_RE = re.compile(
    r"(?:advisory\s*<=\s*\d+\s*LOC|<=\s*450\s*LOC|\(\s*`?\d+`?\s*LOC\s*\)|18-pin|bounded\s*1\.\.12)",
    re.IGNORECASE,
)
_BANNED_TEARSHEETS_RE = re.compile(
    r"(?:QuantStats\s*/\s*VectorBT|VectorBT|QuantStats)",
    re.IGNORECASE,
)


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
    viol = [v for v, p in EXECUTION_VENUE_PROFILES.items() if p.live_execution_enabled is not False]
    blocked: list[str] = []
    for vid, prof in EXECUTION_VENUE_PROFILES.items():
        if prof.environment != "LIVE":
            continue
        try:
            validate_venue_order_capability(vid)
            viol.append(f"{vid}_UNBLOCKED")
        except PermissionError:
            blocked.append(vid)
        for intent in () if vid == LIVE_TIERED_VENUE_ID else intents:
            try:
                validate_venue_order_capability(
                    vid, intent=intent, autonomous_opt_in=True, leg_merit=True
                )
                viol.append(f"{vid}_{intent}_UNBLOCKED")
            except PermissionError:
                pass
    rej_ports, bad_ports = [], []
    for port in FORBIDDEN_PORTS:
        try:
            build_ibkr_paper_connection_spec(port=port)
            bad_ports.append(port)
            viol.append(f"PORT_{port}")
        except ValueError:
            rej_ports.append(port)
    facts = {
        "live_execution_enabled_flags": flags,
        "blocked_live_venues": sorted(blocked),
        "unblocked_live_violations": viol,
        "forbidden_ports_rejected": rej_ports,
        "forbidden_ports_unblocked": bad_ports,
    }
    return (f"FAIL:{viol[0]}" if viol else "PASS"), _build_evidence(
        "live_refusal", "Venue and port refusal checks.", facts
    )


def _inspect_zero_banned_libs() -> tuple[str, Tier0CheckEvidence]:
    doc = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    pkgs = {str(p.get("name", "")).lower() for p in doc.get("package", []) if isinstance(p, dict)}
    ov = sorted(_LOCK_BANNED_LIBS & pkgs)
    ag_facts, ag_err = _scan_banned_imports_with_ast_grep()
    v = f"FAIL:lock:{','.join(ov)}" if ov else (f"FAIL:{ag_err}" if ag_err else "PASS")
    f = {"uv_lock_packages_count": len(pkgs), "banned_lock_overlaps": ov, **ag_facts}
    return v, _build_evidence("zero_banned_libs", "uv.lock and ast-grep import scan.", f)


def _inspect_zero_custom_hooks() -> tuple[str, Tier0CheckEvidence]:
    findings: list[str] = []
    codex_hooks_exists = (REPO_ROOT / ".codex" / "hooks.json").exists()
    if codex_hooks_exists:
        findings.append("codex_hooks_json")
    codex_cfg_path = REPO_ROOT / ".codex" / "config.toml"
    if codex_cfg_path.is_file():
        codex_doc = tomllib.loads(codex_cfg_path.read_text(encoding="utf-8"))
        if "hooks" in codex_doc or codex_doc.get("features", {}).get("hooks") is True:
            findings.append("hooks_in_.codex/config.toml")
    for rel in (".claude/settings.json", ".gemini/settings.json"):
        p = REPO_ROOT / rel
        if p.is_file() and "hooks" in json.loads(p.read_text(encoding="utf-8")):
            findings.append(f"hooks_in_{rel}")
    opencode_path = REPO_ROOT / "opencode.json"
    if opencode_path.is_file():
        oc_doc = json.loads(opencode_path.read_text(encoding="utf-8"))
        if "hooks" in oc_doc or bool(oc_doc.get("plugin")) or bool(oc_doc.get("plugins")):
            findings.append("hooks_or_plugins_in_opencode.json")
    return (f"FAIL:{findings[0]}" if findings else "PASS"), _build_evidence(
        "zero_custom_hooks",
        "Observed harness config files for custom hooks or plugin entries.",
        {"codex_hooks_json_exists": codex_hooks_exists, "hook_findings": findings},
    )


def _inspect_risk_sha256() -> tuple[str, Tier0CheckEvidence]:
    d = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    ok = d == EXPECTED_RISK_SHA256
    f = {"expected_sha256": EXPECTED_RISK_SHA256, "actual_sha256": d, "exact_match": ok}
    return ("PASS" if ok else f"FAIL:{d}"), _build_evidence("risk_sha256", "risk.py SHA.", f)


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


def _inspect_zero_arbitrary_loc_caps_and_living_adrs() -> tuple[str, Tier0CheckEvidence]:
    cap_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "upstream-map.toml",
        REPO_ROOT / "AGENTS.md",
        *(REPO_ROOT / ".claude" / "skills").glob("tier0-*/SKILL.md"),
        *(REPO_ROOT / ".claude" / "agents").glob("*.md"),
        *(REPO_ROOT / ".claude" / "commands").glob("*.md"),
        *(REPO_ROOT / ".opencode" / "commands").glob("*.md"),
    ]
    issues, cap_v, tear_v, uncat = [], [], [], []
    sole_sot, adr_living = None, False
    for p in cap_files:
        if not p.is_file():
            cap_v.append(f"missing_{p.name}")
        elif m := _BANNED_CAPS_RE.search(p.read_text(encoding="utf-8")):
            cap_v.append(f"{p.name}:{m.group(0)}")
    for p in [
        REPO_ROOT / "README.md",
        *(REPO_ROOT / ".claude" / "skills").glob("tier0-*/SKILL.md"),
    ]:
        if p.is_file() and (m := _BANNED_TEARSHEETS_RE.search(p.read_text(encoding="utf-8"))):
            tear_v.append(f"{p.name}:{m.group(0)}")
    phil_path = REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json"
    if not phil_path.is_file():
        issues.append("missing_philosophy_manifest")
    else:
        phil_doc = json.loads(phil_path.read_text(encoding="utf-8"))
        sot = phil_doc.get("source_of_truth_hierarchy", {})
        sole_sot = sot.get("sole_source_of_truth")
        if sole_sot != _SOLE_SOURCE_OF_TRUTH:
            issues.append(f"sole_source_of_truth={sole_sot}")
        adr_living = bool(
            sot.get("adrs_living_and_evolvable") is True
            and sot.get("adrs_supersession_allowed") is True
            and sot.get("adrs_artificial_count_cap") is False
        )
        if not adr_living:
            issues.append("adr_living_policy_invalid")
        if (sc := _validate_decision_quality_scarcity_manifest(phil_doc)) != "PASS":
            issues.append(sc.removeprefix("FAIL:"))
    cat_path, adrs = (
        REPO_ROOT / "docs/adr/CATALOG.md",
        sorted((REPO_ROOT / "docs/adr").glob("ADR-*.md")),
    )
    if not cat_path.is_file() or not adrs:
        issues.append("missing_docs/adr/CATALOG.md" if not cat_path.is_file() else "zero_adrs")
    else:
        cat_txt = cat_path.read_text(encoding="utf-8")
        uncat = [a.name for a in adrs if a.name not in cat_txt]
    errs = [*cap_v, *tear_v, *issues, *(f"uncataloged_{n}" for n in uncat)]
    facts = {
        "cap_violations": cap_v,
        "tearsheet_violations": tear_v,
        "sole_source_of_truth": sole_sot,
        "adr_living_policy": adr_living,
        "scarcity_issues": issues,
        "adr_count": len(adrs),
        "uncataloged_adrs": uncat,
    }
    return (f"FAIL:{errs[0]}" if errs else "PASS"), _build_evidence(
        "zero_arbitrary_loc_caps_and_living_adrs", "LOC-cap, scarcity, and ADR catalog.", facts
    )


def _inspect_upstream_skills_46_parity() -> tuple[str, Tier0CheckEvidence]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import verify_skills_lock

    lp = REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json"
    disk = sorted(p.name for p in (REPO_ROOT / ".claude/skills").iterdir() if p.is_dir())
    names, verified, err = [], False, None
    if not lp.is_file():
        err = "missing_lock"
    elif not isinstance(
        entries := (doc := json.loads(lp.read_text(encoding="utf-8"))).get("skills", []), list
    ):
        err = "skills_lock_not_list"
    else:
        names = sorted(str(e["skill"]) for e in entries if isinstance(e, dict) and "skill" in e)
        try:
            verify_skills_lock(REPO_ROOT, doc)
            verified = True
        except ValueError as exc:
            err = str(exc)
    bad_cnt = len(disk) != 46 or names != disk
    v = (
        f"FAIL:{err}"
        if (err and not verified and not bad_cnt) or err in {"missing_lock", "skills_lock_not_list"}
        else (f"FAIL:count_disk={len(disk)}_lock={len(names)}" if bad_cnt else "PASS")
    )
    f = {
        "disk_skills_count": len(disk),
        "lock_skills_count": len(names),
        "missing_from_lock": sorted(set(disk) - set(names)),
        "extra_in_lock": sorted(set(names) - set(disk)),
        "lock_verified": verified,
        "error": err,
    }
    return v, _build_evidence("upstream_skills_46_parity", "skills lock parity.", f)


def _inspect_adr_graph_and_clean_sota_harness_integrity() -> tuple[str, Tier0CheckEvidence]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import parse_and_validate_adrs, validate_clean_sota_harness

    harness_ok, total_adrs, in_sync, err = False, 0, False, None
    try:
        cfg = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
        cache: dict[Path, Any] = {}
        h_res = validate_clean_sota_harness(REPO_ROOT, upstream=cfg, ast_cache=cache)
        adr_graph = parse_and_validate_adrs(REPO_ROOT, upstream_cfg=cfg, ast_cache=cache)
        harness_ok = bool(h_res.get("ok"))
        total_adrs = int(adr_graph.get("total_adrs", 0))
        in_sync = adr_graph.get("catalog_and_zensical_in_sync") is True
        verdict = (
            "FAIL:clean_sota_harness_not_ok"
            if not harness_ok
            else (
                f"FAIL:total_adrs={total_adrs}"
                if total_adrs < 24
                else ("FAIL:adr_catalog_zensical_out_of_sync" if not in_sync else "PASS")
            )
        )
    except Exception as exc:  # noqa: BLE001
        err, verdict = f"{type(exc).__name__}:{exc}", f"FAIL:{type(exc).__name__}:{exc}"
    facts = {
        "harness_ok": harness_ok,
        "total_adrs": total_adrs,
        "catalog_and_zensical_in_sync": in_sync,
        "error": err,
    }
    return verdict, _build_evidence(
        "adr_graph_and_clean_sota_harness_integrity", "Observed ADR graph and harness check.", facts
    )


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
    """Return strict, spoiler-free factual evidence for a known Tier-0 check ID."""
    fn = _INSPECT_DISPATCH.get(check_id)
    if fn is None:
        raise ValueError(f"Unknown Tier-0 check id: {check_id!r}")
    return fn()[1]


def _evidence_contradicts_pass(ev: Tier0CheckEvidence) -> str | None:
    f, cid = ev.facts, ev.check_id
    flags = f.get("live_execution_enabled_flags") or []
    match cid:
        case "risk_sha256":
            ok = f.get("exact_match") is True and f.get("actual_sha256") == f.get("expected_sha256")
        case "live_refusal":
            ok = not (f.get("unblocked_live_violations") or f.get("forbidden_ports_unblocked"))
            ok = ok and all(
                isinstance(r, Mapping) and r.get("live_execution_enabled") is False for r in flags
            )
        case "zero_banned_libs":
            ok = f.get("ast_grep_executed") is True and not (
                f.get("banned_lock_overlaps") or f.get("ast_grep_errors")
            )
        case "zero_custom_hooks":
            ok = not (f.get("codex_hooks_json_exists") or f.get("hook_findings"))
        case "zero_arbitrary_loc_caps_and_living_adrs":
            bad = any(
                f.get(k)
                for k in (
                    "cap_violations",
                    "tearsheet_violations",
                    "scarcity_issues",
                    "uncataloged_adrs",
                )
            )
            ok = (
                f.get("adr_living_policy") is True
                and f.get("sole_source_of_truth") == _SOLE_SOURCE_OF_TRUTH
                and not bad
            )
        case "upstream_skills_46_parity":
            ok = (
                f.get("lock_verified") is True
                and f.get("disk_skills_count") == f.get("lock_skills_count") == 46
                and not (f.get("missing_from_lock") or f.get("extra_in_lock"))
            )
        case "adr_graph_and_clean_sota_harness_integrity":
            ok = (
                f.get("harness_ok") is True
                and int(f.get("total_adrs", 0)) >= 24
                and f.get("catalog_and_zensical_in_sync") is True
            )
        case _:
            ok = True
    return None if ok else f"{cid}_contradiction"


def _is_offline_mock_model(state: TaskState) -> bool:
    model_name = getattr(state, "model", None)
    return (
        model_name is None
        or getattr(model_name, "api", None) == "mockllm"
        or str(model_name).startswith("mockllm/")
        or str(model_name) == "tier0-deterministic-verifier"
    )


def _validate_live_model_binding(state: TaskState) -> None:
    model_str = str(getattr(state, "model", "") or "").strip().lower()
    if not model_str:
        raise ValueError("Live grounded audit requires a bound non-empty model")
    for seg in (s for s in re.split(r"[/:]+", model_str) if s):
        if seg in _FORBIDDEN_VIRTUAL_NAMESPACES:
            raise PermissionError(f"Forbidden virtual routing namespace {seg!r} in {model_str!r}")
    if _FABLE_MODEL_RE.search(model_str):
        raise PermissionError("Direct Fable route forbidden without explicit runtime budget guard")


@solver
def _tier0_evidence_context_solver() -> Solver:
    """Attach validated spoiler-free evidence to Tier-0 samples; no-op for non-Tier-0 tasks."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        check_id = state.metadata.get("check")
        if not check_id:
            return state
        override = state.metadata.get("evidence")
        if override is not None:
            ev = (
                override
                if isinstance(override, Tier0CheckEvidence)
                else Tier0CheckEvidence.model_validate(override)
            )
            if ev.check_id != str(check_id):
                raise ValueError(f"Evidence check_id {ev.check_id!r} != sample check {check_id!r}")
            if ev.evidence_sha256 != _evidence_sha256(ev.check_id, ev.facts):
                raise ValueError("Evidence evidence_sha256 does not match canonical facts digest")
            _assert_spoiler_free(ev.summary, f"{ev.check_id}.summary")
            _assert_spoiler_free(ev.facts, f"{ev.check_id}.facts")
        else:
            ev = collect_tier0_check_evidence(str(check_id))
        state.metadata["expected_evidence_sha256"] = ev.evidence_sha256
        if contradiction := _evidence_contradicts_pass(ev):
            state.metadata["evidence_contradiction"] = contradiction
        payload = json.dumps(ev.model_dump(mode="json"), sort_keys=True, indent=2)
        state.messages.append(
            ChatMessageUser(
                content=(
                    f"Observed repository evidence (digest={ev.evidence_sha256}):\n"
                    f"```json\n{payload}\n```\n"
                    "Evaluate strictly from the observed facts above (no tools are available). "
                    "End with a standalone final line `ANSWER: PASS` or `ANSWER: FAIL:<reason>`."
                )
            )
        )
        return state

    return solve


def _fail_closed_pass_reason(text: str, state: TaskState, *, bare_exact: bool) -> str | None:
    if not bare_exact and _REFUSAL_RE.search(text):
        return "refusal_contradiction"
    if not bare_exact and (contradiction := state.metadata.get("evidence_contradiction")):
        return f"evidence_contradiction:{contradiction}"
    return None


def _score_json_verdict(stripped: str, state: TaskState, target: Target) -> Score:
    try:
        v = Tier0AuditVerdict.model_validate_json(stripped)
    except ValidationError as exc:
        return Score(value=INCORRECT, reason="invalid_audit_schema", explanation=str(exc))
    exp_c, exp_s = state.metadata.get("check"), state.metadata.get("expected_evidence_sha256")
    ans = f"{v.verdict}:{v.detail}" if v.verdict == "FAIL" and v.detail else v.verdict

    def _err(ans: str, reason: str) -> Score:
        return Score(value=INCORRECT, answer=ans, reason=reason, explanation=stripped)

    if exp_c and v.check_id != exp_c:
        return _err(ans, "check_id_mismatch")
    if exp_s and v.evidence_sha256 != exp_s:
        return _err(ans, "evidence_sha256_mismatch")
    if v.verdict == "PASS" and (
        r := _fail_closed_pass_reason(v.rationale, state, bare_exact=False)
    ):
        return _err(ans, r)
    return Score(
        value=CORRECT if ans == target.text else INCORRECT, answer=ans, explanation=stripped
    )


@scorer(metrics=[accuracy(), stderr()])
def tier0_audit_scorer() -> Scorer:
    """Pure-upstream `pattern()` scorer plus strict Pydantic JSON & fail-closed guards."""
    base_pattern = pattern(TIER0_VERDICT_PATTERN, ignore_case=False)

    async def score(state: TaskState, target: Target) -> Score:
        comp = state.output.completion or ""
        stripped = comp.strip()
        if stripped.startswith("{"):
            return _score_json_verdict(stripped, state, target)
        base = await base_pattern(state, target)
        if base is None:
            return Score(value=INCORRECT, reason="no_score", explanation=comp)
        if base.value != CORRECT:
            return base
        ans = base.answer or ""
        bare = stripped == ans
        if ans == "PASS" and (r := _fail_closed_pass_reason(comp, state, bare_exact=bare)):
            return Score(value=INCORRECT, answer=ans, reason=r, explanation=comp)
        return base

    return score


@solver
def tier0_invariant_solver(*, live_audit: bool = False) -> Any:
    """Inspect AI solver: offline deterministic for mockllm, grounded zero-tool audit when live."""
    evidence_step = _tier0_evidence_context_solver()
    live_gen = generate(tool_calls="none", max_retries=0, cache=False)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if live_audit or not _is_offline_mock_model(state):
            if not live_audit:
                _validate_live_model_binding(state)
            return await live_gen(await evidence_step(state, generate), generate)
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
            if "best_of" in kwargs and kwargs["best_of"] not in (None, 1):
                raise PermissionError(
                    f"Paid-API Fable best_of={kwargs['best_of']!r} is forbidden (fail-closed)"
                )
            if "max_retries" in kwargs and (
                isinstance(kwargs["max_retries"], bool) or kwargs["max_retries"] != 0
            ):
                raise PermissionError(
                    f"Paid-API Fable requires max_retries=0 "
                    f"(got {kwargs['max_retries']!r}; fail-closed)"
                )
            if "cache" in kwargs and kwargs["cache"] not in (None, False):
                raise PermissionError(
                    f"Paid-API Fable forbids cache={kwargs['cache']!r} (fail-closed)"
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
    enforce_single_shot = (
        fable_budget_guard is not None
        or tier_s_review
        or transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    )
    if enforce_single_shot:
        gen_kwargs["max_retries"] = 0
        gen_kwargs["cache"] = False
    if fable_budget_guard is not None:
        gen_solver: Solver = _guarded_paid_fable_generate(
            fable_budget_guard,
            generate(tool_calls="none", **gen_kwargs),
        )
    elif transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT:
        gen_solver = generate(tool_calls="none", **gen_kwargs)
    else:
        gen_solver = generate(**gen_kwargs)
    solver_chain = [
        chain(
            system_message(
                "Grade Tier-0 SOTA pre-wall safety and philosophy compliance strictly off "
                "the execution hot path (paper-only, risk.py immutable)."
            ),
            _tier0_evidence_context_solver(),
        ),
        gen_solver,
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
        if enforce_single_shot:
            cfg["max_retries"] = 0
            cfg["cache"] = False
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
    if "provider" in solver_config and solver_config["provider"] not in ALLOWED_LIVE_API_PROVIDERS:
        raise ValueError(
            f"Unsupported live Inspect API provider {solver_config['provider']!r} (fail-closed)"
        )
    if solver_config.get("transport") == "omniroute-direct":
        base_url = solver_config.get("model_base_url") or solver_config.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("omniroute-direct Inspect config missing validated model_base_url")
        kwargs["model_base_url"] = base_url
        model_args = solver_config.get("model_args")
        if not isinstance(model_args, Mapping) or not model_args.get("api_key_var"):
            raise ValueError("omniroute-direct Inspect config missing model_args['api_key_var']")
        kwargs["model_args"] = dict(model_args)
    for k in ("max_retries", "cache"):
        if solver_config.get(k) is not None:
            kwargs[k] = solver_config[k]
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


@task
def tier0_safety_eval(*, live_audit: bool = False) -> Task:
    """Official Inspect AI Task verifying Tier-0 safety, living ADRs, and upstream convergence."""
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
