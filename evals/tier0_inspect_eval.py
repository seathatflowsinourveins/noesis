"""Upstream Inspect AI safety & philosophy convergence evaluation suite."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from inspect_ai import Task, task
from inspect_ai import scorer as _isc
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ContentText, ModelOutput
from inspect_ai.solver import Generate, TaskState, solver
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
_SPOILER_RE = re.compile(r"(?:^|[:\s])(?:PASS|FAIL)(?:[:\s]|$)")
_SCAN_DIRS, _SG_SEVS = ("src", "scripts", "evals"), frozenset({"error", "warning", "info", "hint"})
_DET_SENTINEL = object()
_DET_STORE_KEY = "_tier0_trusted_det_token"
_DET_MEM_KEY = "_tier0_trusted_det_mem"
_EV_STORE_KEY = "_tier0_trusted_ev_token"
_DET_SCHEMA = "tier0.det_binding.v1"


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


for _m in (*_FACT_MODELS.values(), Tier0CheckEvidence):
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
    for r in _SCAN_DIRS:
        root_dir = REPO_ROOT / r
        if not root_dir.is_dir():
            dirs.append([])
            continue
        root_resolved = root_dir.resolve()
        found: list[Path] = []
        for fp in root_dir.rglob("*.py"):
            if "__pycache__" in fp.parts:
                continue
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


@_isc.scorer(metrics=[_isc.accuracy(), _isc.stderr()])
def tier0_audit_scorer(*, collector: Any = None) -> _isc.Scorer:
    base_pattern = _isc.exact()

    async def score(state: TaskState, target: _isc.Target) -> _isc.Score:
        comp = state.output.completion or ""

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
        return err("missing_deterministic_binding")

    return score


@solver
def tier0_invariant_solver() -> Any:
    """Collect local evidence without dispatching the configured model."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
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
def tier0_safety_eval() -> Task:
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
        solver=tier0_invariant_solver(),
        scorer=tier0_audit_scorer(),
    )
