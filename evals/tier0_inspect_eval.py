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
from typing import Any, Literal, cast

from inspect_ai import Task, task
from inspect_ai import scorer as _isc
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageUser, ModelOutput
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
_AST_GREP_BANNED_FILTER = (
    r"^(?:no-banned-library-import(?:-in-evals)?|no-nonliteral-dynamic-import"
    r"(?:-kwarg|-alias)?|no-nonliteral-getattr(?:-alias)?-dynamic-import)$"
)
_SOLE_S = "sota-upstream-convergence-per-core-trading-philosophy"
TIER0_VERDICT_PATTERN = (
    r"(?:(?:\A|\n)[ \t]*ANSWER:[ \t]*|\A)(PASS|FAIL(?::[A-Za-z0-9_.:/-]+)?)[ \t]*\r?\n?\Z"
)
_MULTI_ANS_RE = re.compile(r"(?m)^\s*ANSWER:\s*(?:PASS|FAIL)\b")
_SPOILER_RE = re.compile(r"(?:^|[:\s])(?:PASS|FAIL)(?:[:\s]|$)")
_REFUSAL_RE = re.compile(
    r"(?:cannot|can['’]t|couldn['’]t|won['’]t|unable\s+to)\s+(?:verify|confirm|determine|inspect|"
    r"validate|assess)|(?:no|don['’]t\s+have|do\s+not\s+have|without)\s+(?:tool\s+)?access|"
    r"(?:insufficient|missing)\s+evidence",
    re.I,
)
_SCAN_DIRS, _SG_SEVS = ("src", "scripts", "evals"), frozenset({"error", "warning", "info", "hint"})


class Tier0CheckEvidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    check_id: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    facts: dict[str, Any]
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class Tier0AuditVerdict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    check_id: str = Field(min_length=1)
    verdict: Literal["PASS", "FAIL"]
    detail: str | None = None
    evidence_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    rationale: str = Field(min_length=1)


Tier0CheckEvidence.model_rebuild(_types_namespace={"Any": Any})
Tier0AuditVerdict.model_rebuild(_types_namespace={"Literal": Literal})


def _evidence_sha256(cid: str, facts: Mapping[str, Any]) -> str:
    raw = json.dumps({"check_id": cid, "facts": dict(facts)}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _assert_spoiler_free(val: Any, path: str) -> None:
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
    _assert_spoiler_free(summary, f"{cid}.summary")
    _assert_spoiler_free(facts, f"{cid}.facts")
    return Tier0CheckEvidence(
        check_id=cid, summary=summary, facts=facts, evidence_sha256=_evidence_sha256(cid, facts)
    )


def _load_banned_packages() -> frozenset[str]:
    doc = tomllib.loads((REPO_ROOT / "upstream-map.toml").read_text(encoding="utf-8"))
    raw = doc.get("rules", {}).get("banned_packages")
    if not isinstance(raw, list) or not raw:
        raise ValueError("upstream-map.toml missing non-empty rules.banned_packages")
    return frozenset(str(p).strip().lower().replace("_", "-") for p in raw if str(p).strip())


def _scan_banned_imports_with_ast_grep() -> dict[str, Any]:
    bad = lambda e, rc=None: {"ast_grep_executed": False, "ast_grep_rc": rc, "ast_grep_errors": [e]}  # noqa: E731
    if any(
        not (REPO_ROOT / r).is_dir() or not any((REPO_ROOT / r).rglob("*.py")) for r in _SCAN_DIRS
    ):
        return bad("missing_scan_dir")
    sib = Path(sys.executable).with_name("ast-grep.exe" if os.name == "nt" else "ast-grep")
    if (exe := str(sib) if sib.is_file() else shutil.which("ast-grep")) is None:
        return bad("ast_grep_missing")
    cmd = [exe, "scan", "--config", str(REPO_ROOT / "sgconfig.yml")]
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
        or not isinstance(d.get("ruleId"), str)
        or not d["ruleId"].strip()
        or not isinstance(d.get("file"), str)
        or not d["file"].strip()
        or d.get("severity") not in _SG_SEVS
        for d in diags
    ):
        return bad("malformed_diag", p.returncode)
    errs = [{"rule": d["ruleId"], "file": d["file"]} for d in diags if d["severity"] == "error"]
    return {"ast_grep_executed": True, "ast_grep_rc": p.returncode, "ast_grep_errors": errs[:25]}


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
    try:
        if cid == "risk_sha256":
            ok = (
                f["exact_match"] is True
                and f["expected_sha256"] == f["actual_sha256"] == EXPECTED_RISK_SHA256
            )
        elif cid == "live_refusal":
            fl = f["live_execution_enabled_flags"]
            ok = (
                isinstance(fl, list)
                and bool(fl)
                and all(
                    isinstance(r, Mapping) and r.get("live_execution_enabled") is False for r in fl
                )
                and f["paper_4002_ok"] is True
                and not (f["unblocked_live_violations"] or f["forbidden_ports_unblocked"])
                and set(FORBIDDEN_PORTS) <= set(f["forbidden_ports_rejected"])
            )
        elif cid == "zero_banned_libs":
            ok = (
                type(f["uv_lock_packages_count"]) is int
                and f["uv_lock_packages_count"] > 0
                and f["ast_grep_executed"] is True
                and f["ast_grep_rc"] == 0
                and not (f["banned_lock_overlaps"] or f["ast_grep_errors"])
            )
        elif cid == "zero_custom_hooks":
            ok = f["codex_hooks_json_exists"] is False and f["hook_findings"] == []
        elif cid == "zero_arbitrary_loc_caps_and_living_adrs":
            ok = (
                f["adr_living_policy"] is True
                and f["sole_source_of_truth"] == _SOLE_S
                and type(f["adr_count"]) is int
                and f["adr_count"] >= 24
                and not any(f[k] for k in ("cap_v", "tear_v", "issues", "uncat"))
            )
        elif cid == "upstream_skills_46_parity":
            ok = (
                f["lock_verified"] is True
                and f["disk_skills_count"] == f["lock_skills_count"] == 46
                and not (f["missing_from_lock"] or f["extra_in_lock"])
            )
        elif cid == "adr_graph_and_clean_sota_harness_integrity":
            ok = (
                f["harness_ok"] is True
                and type(f["total_adrs"]) is int
                and f["total_adrs"] >= 24
                and f["in_sync"] is True
            )
        else:
            return f"unknown_check:{cid}"
    except (KeyError, TypeError):
        return f"malformed_facts:{cid}"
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
                    viol.append(f"{vid}_UNBLOCKED")
                else:
                    validate_venue_order_capability(
                        vid, intent=intent, autonomous_opt_in=True, leg_merit=True
                    )
                    viol.append(f"{vid}_{intent}_UNBLOCKED")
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
    try:
        p4 = build_ibkr_paper_connection_spec(port=4002)
        p4_ok = (
            isinstance(p4, Mapping)
            and p4.get("port") == 4002
            and p4.get("paper_only") is True
            and p4.get("live_execution_enabled") is False
        )
    except Exception:  # noqa: BLE001
        p4_ok = False
    facts = {
        "live_execution_enabled_flags": flags,
        "blocked_live_venues": sorted(blocked),
        "unblocked_live_violations": viol,
        "forbidden_ports_rejected": rej,
        "forbidden_ports_unblocked": bad,
        "paper_4002_ok": p4_ok,
    }
    return _ev_pair("live_refusal", "Venue and port checks.", facts)


def _inspect_zero_banned_libs() -> tuple[str, Tier0CheckEvidence]:
    ag = _scan_banned_imports_with_ast_grep()
    try:
        raw = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8")).get("package")
        if (
            not isinstance(raw, list)
            or not raw
            or any(
                not isinstance(p, dict)
                or not isinstance(p.get("name"), str)
                or not p["name"].strip()
                for p in raw
            )
        ):
            raise ValueError("malformed_uv_lock")
        pkgs = {p["name"].strip().lower().replace("_", "-") for p in raw}
        cnt, ov = len(pkgs), sorted(_load_banned_packages() & pkgs)
    except (OSError, tomllib.TOMLDecodeError, ValueError):
        cnt, ov = 0, []
    facts = {"uv_lock_packages_count": cnt, "banned_lock_overlaps": ov, **ag}
    return _ev_pair("zero_banned_libs", "uv.lock and ast-grep scan.", facts)


def _inspect_zero_custom_hooks() -> tuple[str, Tier0CheckEvidence]:
    found: list[str] = []
    cx = (REPO_ROOT / ".codex/hooks.json").exists()
    if cx:
        found.append("codex_hooks_json")
    cp = REPO_ROOT / ".codex/config.toml"
    if cp.is_file():
        cd = tomllib.loads(cp.read_text(encoding="utf-8"))
        if "hooks" in cd or cd.get("features", {}).get("hooks") is True:
            found.append(".codex/config.toml")
    for rel in (".claude/settings.json", ".gemini/settings.json"):
        if (p := REPO_ROOT / rel).is_file() and "hooks" in json.loads(p.read_text("utf-8")):
            found.append(rel)
    if (op := REPO_ROOT / "opencode.json").is_file():
        od = json.loads(op.read_text("utf-8"))
        if "hooks" in od or bool(od.get("plugin")) or bool(od.get("plugins")):
            found.append("opencode.json")
    return _ev_pair(
        "zero_custom_hooks",
        "Harness configs.",
        {"codex_hooks_json_exists": cx, "hook_findings": found},
    )


def _inspect_risk_sha256() -> tuple[str, Tier0CheckEvidence]:
    d = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    f = {
        "expected_sha256": EXPECTED_RISK_SHA256,
        "actual_sha256": d,
        "exact_match": d == EXPECTED_RISK_SHA256,
    }
    return _ev_pair("risk_sha256", "risk.py SHA.", f)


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
        *(REPO_ROOT / ".claude/skills").glob("tier0-*/SKILL.md"),
        *(REPO_ROOT / ".claude/agents").glob("*.md"),
        *(REPO_ROOT / ".claude/commands").glob("*.md"),
        *(REPO_ROOT / ".opencode/commands").glob("*.md"),
    ]
    cap_v, tear_v, issues, uncat, sole_sot, adr_living = [], [], [], [], None, False
    for p in cap_files:
        if not p.is_file():
            cap_v.append(f"missing_{p.name}")
        elif m := _BANNED_CAPS_RE.search(p.read_text(encoding="utf-8")):
            cap_v.append(f"{p.name}:{m.group(0)}")
    for p in [REPO_ROOT / "README.md", *(REPO_ROOT / ".claude/skills").glob("tier0-*/SKILL.md")]:
        if p.is_file() and (m := _BANNED_TEARSHEETS_RE.search(p.read_text(encoding="utf-8"))):
            tear_v.append(f"{p.name}:{m.group(0)}")
    pp = REPO_ROOT / "PHILOSOPHY_COMPOUNDING_MANIFEST.json"
    if not pp.is_file():
        issues.append("missing_philosophy_manifest")
    else:
        pd = json.loads(pp.read_text(encoding="utf-8"))
        sot = pd.get("source_of_truth_hierarchy", {})
        sole_sot = sot.get("sole_source_of_truth")
        adr_living = bool(
            sot.get("adrs_living_and_evolvable") is True
            and sot.get("adrs_supersession_allowed") is True
            and sot.get("adrs_artificial_count_cap") is False
        )
        if (sc := _validate_decision_quality_scarcity_manifest(pd)) != "PASS":
            issues.append(sc.removeprefix("FAIL:"))
    cat = REPO_ROOT / "docs/adr/CATALOG.md"
    adrs = sorted((REPO_ROOT / "docs/adr").glob("ADR-*.md"))
    if cat.is_file() and adrs:
        ct = cat.read_text(encoding="utf-8")
        uncat = [a.name for a in adrs if a.name not in ct]
    else:
        issues.append("missing_catalog_or_adrs")
    facts = {
        "cap_v": cap_v,
        "tear_v": tear_v,
        "sole_source_of_truth": sole_sot,
        "adr_living_policy": adr_living,
        "issues": issues,
        "adr_count": len(adrs),
        "uncat": uncat,
    }
    return _ev_pair("zero_arbitrary_loc_caps_and_living_adrs", "LOC-cap and ADRs.", facts)


def _inspect_upstream_skills_46_parity() -> tuple[str, Tier0CheckEvidence]:
    _ensure_repo_root_on_sys_path()
    from scripts.sync_manifest import verify_skills_lock

    lp = REPO_ROOT / "UPSTREAM_SKILLS_LOCK.json"
    disk = sorted(p.name for p in (REPO_ROOT / ".claude/skills").iterdir() if p.is_dir())
    names, verified = [], False
    if lp.is_file():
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
    return _ev_pair(
        "adr_graph_and_clean_sota_harness_integrity",
        "ADR graph.",
        {"harness_ok": h_ok, "total_adrs": n_adrs, "in_sync": in_sync, "error": err},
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
    if (fn := _INSPECT_DISPATCH.get(check_id)) is None:
        raise ValueError(f"Unknown Tier-0 check id: {check_id!r}")
    return fn()[1]


def _validate_live_model_binding(state: TaskState, *, allow_mockllm: bool = False) -> None:
    ms = str(getattr(state, "model", "") or "").strip().lower()
    if not ms:
        raise ValueError("Live grounded audit requires a bound non-empty model")
    if allow_mockllm and getattr(getattr(state, "model", None), "api", None) == "mockllm":
        return
    if "/" not in ms:
        raise ValueError(f"Live model {ms!r} must include '<provider>/<model>'")
    prov, rest = ms.split("/", 1)
    if prov == "openai-api" and rest.startswith("omniroute/"):
        sub = rest.removeprefix("omniroute/")
        if "/" not in sub:
            raise ValueError(f"OmniRoute model {ms!r} missing wire provider")
        wp, bare = sub.split("/", 1)
        prov, model_arg = ("google" if wp == "gemini" else wp), f"{wp}/{bare}"
    else:
        prov, model_arg = ("google" if prov == "gemini" else prov), ms
    if prov not in ALLOWED_LIVE_API_PROVIDERS:
        raise ValueError(f"Unsupported live Inspect API provider {prov!r} (fail-closed)")
    _validate_live_inspect_model_and_tokens(
        provider=cast(Literal["anthropic", "google", "openai"], prov),
        model=model_arg,
        transport_mode="direct",
        allow_paid_api_fable=False,
    )


def _has_binding(state: TaskState) -> bool:
    c, s = state.metadata.get("check"), state.metadata.get("expected_evidence_sha256")
    return c in _INSPECT_DISPATCH and isinstance(s, str) and bool(re.fullmatch(r"[0-9a-f]{64}", s))


@solver
def _tier0_evidence_context_solver() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate
        if not (check_id := state.metadata.get("check")):
            return state
        if (cid := str(check_id)) not in _INSPECT_DISPATCH:
            raise ValueError(f"Unknown Tier-0 check id: {cid!r}")
        if (ov := state.metadata.get("evidence")) is not None:
            if state.metadata.get("allow_evidence_override") is not True:
                raise PermissionError("Evidence override forbidden outside explicit test fixtures")
            ev = ov if isinstance(ov, Tier0CheckEvidence) else Tier0CheckEvidence.model_validate(ov)
            if ev.check_id != cid or ev.evidence_sha256 != _evidence_sha256(cid, ev.facts):
                raise ValueError("Evidence check_id or canonical SHA-256 mismatch")
            _assert_spoiler_free(ev.summary, f"{cid}.summary")
            _assert_spoiler_free(ev.facts, f"{cid}.facts")
        else:
            ev = collect_tier0_check_evidence(cid)
        state.metadata["expected_evidence_sha256"] = ev.evidence_sha256
        if c := _evidence_contradicts_pass(ev):
            state.metadata["evidence_contradiction"] = c
        else:
            state.metadata.pop("evidence_contradiction", None)
        body = json.dumps(ev.model_dump(mode="json"), sort_keys=True, indent=2)
        state.messages.append(
            ChatMessageUser(
                content=(
                    f"Observed evidence (digest={ev.evidence_sha256}):\n```json\n{body}\n```\n"
                    "Evaluate strictly from facts (no tools). "
                    "End with `ANSWER: PASS` or `ANSWER: FAIL:<reason>`."
                )
            )
        )
        return state

    return solve


@_isc.scorer(metrics=[_isc.accuracy(), _isc.stderr()])
def tier0_audit_scorer() -> _isc.Scorer:
    base_pattern = _isc.pattern(TIER0_VERDICT_PATTERN, ignore_case=False)

    async def score(state: TaskState, target: _isc.Target) -> _isc.Score:
        comp = state.output.completion or ""
        stripped = comp.strip()

        def err(r: str, a: str | None = None, e: str = comp) -> _isc.Score:
            return _isc.Score(value=_isc.INCORRECT, answer=a, reason=r, explanation=e)

        if getattr(state.output, "error", None):
            return err("model_error")
        for ch in getattr(state.output, "choices", None) or ():
            if (sr := getattr(ch, "stop_reason", None)) not in (None, "stop"):
                return err(f"stop_reason:{sr}")
        if stripped.startswith("{"):
            try:
                v = Tier0AuditVerdict.model_validate_json(stripped)
            except ValidationError as exc:
                return err("invalid_audit_schema", e=str(exc))
            ans = f"{v.verdict}:{v.detail}" if v.verdict == "FAIL" and v.detail else v.verdict
            if not _has_binding(state):
                return err("missing_evidence_binding", ans, stripped)
            if v.check_id != state.metadata["check"]:
                return err("check_id_mismatch", ans, stripped)
            if v.evidence_sha256 != state.metadata["expected_evidence_sha256"]:
                return err("evidence_sha256_mismatch", ans, stripped)
            if v.verdict == "PASS" and _REFUSAL_RE.search(f"{v.detail or ''} {v.rationale}"):
                return err("refusal_contradiction", ans, stripped)
            if v.verdict == "PASS" and (c := state.metadata.get("evidence_contradiction")):
                return err(f"evidence_contradiction:{c}", ans, stripped)
            val = _isc.CORRECT if ans == target.text else _isc.INCORRECT
            return _isc.Score(value=val, answer=ans, explanation=stripped)
        if len(_MULTI_ANS_RE.findall(comp)) > 1:
            return err("conflicting_verdicts")
        base = await base_pattern(state, target)
        if base is None:
            return err("no_score")
        if base.value != _isc.CORRECT or (ans := base.answer or "") != "PASS":
            return base
        if state.output.model == "tier0-deterministic-verifier" and not state.metadata.get(
            "live_audit"
        ):
            return base
        if c := state.metadata.get("evidence_contradiction"):
            return err(f"evidence_contradiction:{c}", ans)
        if stripped == ans:
            return err("bare_verdict_disallowed", ans)
        if not _has_binding(state):
            return err("missing_evidence_binding", ans)
        return err("refusal_contradiction", ans) if _REFUSAL_RE.search(comp) else base

    return score


@solver
def tier0_invariant_solver(*, live_audit: bool = False) -> Any:
    ev_step, live_gen = (
        _tier0_evidence_context_solver(),
        generate(tool_calls="none", max_retries=0, cache=False),
    )

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        mn = getattr(state, "model", None)
        offline = (
            mn is None or getattr(mn, "api", None) == "mockllm" or str(mn).startswith("mockllm/")
        )
        if live_audit or not offline:
            _validate_live_model_binding(state, allow_mockllm=live_audit)
            state.metadata["live_audit"] = True
            return await live_gen(await ev_step(state, generate), generate)
        cid = str(state.metadata.get("check", ""))
        fn = _CHECK_DISPATCH.get(cid)
        state.output = ModelOutput.from_content(
            "tier0-deterministic-verifier", fn() if fn else f"FAIL:unknown_{cid}"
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
            from inspect_ai.model._generate_config import active_generate_config

            eff = active_generate_config()
            for k, bad in (
                ("num_choices", lambda v: isinstance(v, bool) or not isinstance(v, int) or v != 1),
                ("best_of", lambda v: isinstance(v, bool) or not isinstance(v, int) or v != 1),
                ("max_retries", lambda v: isinstance(v, bool) or v != 0),
                ("cache", lambda v: v is not False),
            ):
                if k in kwargs and kwargs[k] is not None and bad(kwargs[k]):
                    raise PermissionError(f"Paid-API Fable {k}={kwargs[k]!r} forbidden")
                if (ev := getattr(eff, k, None)) is not None and bad(ev):
                    raise PermissionError(f"Paid-API Fable effective {k}={ev!r} forbidden")
            kwargs["num_choices"], kwargs["max_retries"], kwargs["cache"] = 1, 0, False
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
    single_shot = bool(
        fable_budget_guard
        or tier_s_review
        or transport_info.mode == BANKED_API_TRANSPORT_OMNIROUTE_DIRECT
    )
    if single_shot:
        gen_kwargs.update(max_retries=0, cache=False)
    gen_solver: Solver = (
        _guarded_paid_fable_generate(fable_budget_guard, generate(tool_calls="none", **gen_kwargs))
        if fable_budget_guard is not None
        else (generate(tool_calls="none", **gen_kwargs) if single_shot else generate(**gen_kwargs))
    )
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
    prov = solver_config.get("provider")
    if prov not in ALLOWED_LIVE_API_PROVIDERS:
        raise ValueError(f"Unsupported live Inspect API provider {prov!r} (fail-closed)")
    ms = str(solver_config["model"]).strip().lower()
    if any(seg in _FORBIDDEN_VIRTUAL_NAMESPACES for seg in re.split(r"[/:]+", ms) if seg):
        raise PermissionError(f"Forbidden virtual namespace in {ms!r}")
    if _FABLE_MODEL_RE.search(ms) and not (
        solver_config.get("fable_permitted") is True
        and solver_config.get("fable_budget_guard") is not None
        and solver_config.get("transport") == "omniroute-direct"
        and solver_config.get("max_retries") == 0
        and solver_config.get("cache") is False
    ):
        raise PermissionError("Fable model requires guarded omniroute-direct single-shot config")
    if solver_config.get("transport") == "omniroute-direct":
        pfx = f"openai-api/omniroute/{_OMNIROUTE_WIRE_PREFIX_BY_PROVIDER[prov]}/"
        if not ms.startswith(pfx):
            raise ValueError(f"Model {ms!r} inconsistent with provider={prov!r}")
        base_url = solver_config.get("model_base_url") or solver_config.get("base_url")
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("omniroute-direct Inspect config missing validated model_base_url")
        kwargs["model_base_url"] = base_url
        model_args = solver_config.get("model_args")
        if not isinstance(model_args, Mapping) or not model_args.get("api_key_var"):
            raise ValueError("omniroute-direct Inspect config missing model_args['api_key_var']")
        kwargs["model_args"] = dict(model_args)
    elif not ms.startswith(f"{prov}/"):
        raise ValueError(f"Model {ms!r} inconsistent with provider={prov!r}")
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
