"""Governance and discovery tests for Item 613 project charter instructions."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections.abc import Callable

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
AGENTS_MD_PATH = REPO_ROOT / "AGENTS.md"
PROJECT_CHARTER_PATH = REPO_ROOT / ".agents" / "rules" / "project-charter.md"
ADR_0033_PATH = REPO_ROOT / "docs" / "adr" / "ADR-0033.md"
LLM_HARNESS_MANIFEST_PATH = REPO_ROOT / "LLM_HARNESS_MANIFEST.json"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
EXPECTED_ADR0002_SHA256 = "5331327d75aaa92763f0a947fb4c7010c19c3251d3d235b24dbc22e328572a9a"

_REQUIRED_AGENTS_CLAUSES: tuple[str, ...] = (
    "Sole AAIF SSOT",
    "docs/AGENT_HARNESS_RUNBOOK.md",
    "AGY-only non-authoritative companion: .agents/rules/project-charter.md",
    "Upstream Convergence",
    "live IBKR ports unwired",
    "One tool/job",
    "Delete-to-Add",
    "127.0.0.1",
    "USD 25",
    "gitleaks",
    "OAuth off gateway",
    "staged Pydantic AI/DBOS",
    "Promptfoo",
    "Inspect AI",
    "DSPy+GEPA",
    "Bifrost optional",
    "scripts/sync_manifest.py",
)

_REQUIRED_AGENTS_WORD_TOKENS: tuple[str, ...] = (
    "AGY",
    "Codex",
    "Claude",
    "Gemini",
    "OpenCode",
    "Orca",
    "omp",
    "pi",
    "Pi",
    "ruff",
    "ty",
    "deptry",
    "ast-grep",
    "z3",
    "zizmor",
    "trivy",
)

_REQUIRED_CHARTER_WORD_TOKENS: tuple[str, ...] = (
    "Antigravity",
    "Codex",
    "Claude",
    "Pi",
    "Orca",
    "Promptfoo",
    "Inspect AI",
    "OTel",
    "MLflow",
    "Inspect View",
    "NautilusTrader v2",
    "hftbacktest",
    "DuckDB / Polars",
    "Dagster",
    "OpenBB",
    "TradingView",
    "DoubleML",
    "MAPIE",
    "skfolio",
    "SHAP",
    "River",
    "ml4t",
    "Optuna",
    "Z3",
    "marimo",
    "Mosaic",
    "Perspective",
    "Lightweight Charts",
    "Bifrost",
)

_REQUIRED_CHARTER_AFFIRMATIVE_CLAUSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "non_authoritative_companion_authority",
        re.compile(
            r"(?m)^Antigravity-only non-authoritative companion to root `AGENTS\.md`\. "
            r"Root `AGENTS\.md` remains the sole cross-runtime instruction source across "
            r"all 8 runtimes \(prevailing on any conflict,"
        ),
    ),
    (
        "eager_mcp_budget_without_false_adr",
        re.compile(
            r"keep `<= 3` eager MCP tools under standing project-scoped MCP governance\.$",
            re.MULTILINE,
        ),
    ),
    (
        "owner_only_five_gates",
        re.compile(
            r"(?m)^- Involve the owner ONLY for:\n"
            r"  1\. Private login or 2FA,\n"
            r"  2\. Live switches, live-capital limits or broker orders, "
            r"and any change on the trading host,\n"
            r"  3\. Card liability,\n"
            r"  4\. Destructive host or trading restarts,\n"
            r"  5\. Consent for an attended physical window\.$"
        ),
    ),
    (
        "loopback_listeners",
        re.compile(r"(?m)^  - Keep local service listeners on `127\.0\.0\.1`,$"),
    ),
    (
        "run_gitleaks",
        re.compile(r"(?m)^  - Run `gitleaks`,$"),
    ),
    (
        "pass_and_reject_tests",
        re.compile(r"(?m)^  - Test both passing and rejecting behavior\.$"),
    ),
    (
        "immutable_pins_and_floors",
        re.compile(
            rf"(?m)^- Preserve immutable `src/tier0_sota/risk\.py` \(`{EXPECTED_RISK_SHA256}`\), "
            rf"`docs/adr/ADR-0002\.md` \(`{EXPECTED_ADR0002_SHA256}`\), "
            r".*USD 25 floor.*zero card liability\.$"
        ),
    ),
    (
        "standing_exclusion_windows",
        re.compile(
            r"(?m)^- Respect installed trading exclusions and the owner's declared "
            r"attended or maintenance exclusion windows\.$"
        ),
    ),
    (
        "landing_steps",
        re.compile(
            r'(?m)^- Land changes as "Landing a change" in `docs/AGENT_HARNESS_RUNBOOK\.md` says\.$'
        ),
    ),
    (
        "native_auth_runtimes",
        re.compile(
            r"(?m)^- Use \*\*native account authentication\*\* for interactive work, CLIs, "
            r"skills, and specialist automation: \*\*Antigravity\*\* is primary, with "
            r"normal-speed \*\*Codex\*\*, \*\*Claude\*\*, or \*\*Pi\*\* where appropriate\.$"
        ),
    ),
    (
        "banked_api_sdks",
        re.compile(
            r"(?m)^- Use the \*\*authorized issuer and direct provider SDKs\*\* for "
            r"banked-API framework workloads\.$"
        ),
    ),
    (
        "meter_cache_and_cost",
        re.compile(
            r"(?m)^- Meter cache writes, cache reads, completed first responses, and actual cost\.$"
        ),
    ),
    (
        "oauth_outside_gateway",
        re.compile(r"(?m)^- Keep OAuth credentials strictly outside the API gateway\.$"),
    ),
    (
        "one_tool_delete_to_add",
        re.compile(
            r"(?m)^Enforce \*\*One tool per job\*\* and \*\*Delete-to-Add\*\*: "
            r"no new servers and no overlapping frameworks\.$"
        ),
    ),
    (
        "pydantic_ai_dbos_off_hot_path",
        re.compile(
            r"(?m)^- \*\*Orchestration & Typed Workflows:\*\* Native \*\*Orca\*\* "
            r"for orchestration; ONE typed \*\*Pydantic AI / DBOS\*\* workflow layer"
        ),
    ),
    (
        "bifrost_optional_measured_gap",
        re.compile(
            r"(?m)^  - \*\*Bifrost\*\* stays optional and requires a measured gap before adoption,$"
        ),
    ),
    (
        "no_new_servers_or_overlaps",
        re.compile(r"(?m)^  - No new servers or overlapping frameworks\.$"),
    ),
)

_NEGATION_PREFIX_RE = re.compile(
    r"(?i)(?:^|[.;:\(\[])\s*"
    r"(?:do not|don't|never|not|disable|disabled|ignore|skip|omit|waive|bypass)"
    r"(?:\s+\w+){0,3}\s*$"
)
_BARE_IBKR_UNWIRED_RE = re.compile(r"(?<!live )(?<!ports )IBKR unwired")
_VALID_STATUSES = frozenset({"staged", "installed", "exercised"})
_STATUS_HEADER = "| Domain | Capability | Verified Pin / Version | Status | Anchor |"
_SEPARATOR_ROW_RE = re.compile(r"^\|(?:\s*:?-{3,}:?\s*\|)+$")
_BACKTICK_TOKEN_RE = re.compile(r"^`([^`]+)`$")


def _word_token_present(text: str, token: str) -> bool:
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])")
    return pattern.search(text) is not None


def _has_affirmative_clause(text: str, clause: str) -> tuple[bool, bool]:
    """Return (present, negated) for a clause inside text."""
    idx = text.find(clause)
    if idx < 0:
        return (False, False)
    line_start = text.rfind("\n", 0, idx) + 1
    prefix = text[line_start:idx]
    if _NEGATION_PREFIX_RE.search(prefix) is not None:
        return (True, True)
    return (True, False)


def _parse_frontmatter(text: str) -> dict[str, object] | None:
    normalized = text.replace("\r\n", "\n")
    if not normalized.startswith("---\n"):
        return None
    end_idx = normalized.find("\n---\n", 4)
    if end_idx < 0:
        return None
    parsed = yaml.safe_load(normalized[4:end_idx])
    return parsed if isinstance(parsed, dict) else None


def _validate_status_table(charter_text: str) -> list[str]:
    """Parse EVERY data row of the capability status table and validate every status cell."""
    errors: list[str] = []
    lines = charter_text.splitlines()
    header_idx: int | None = None
    for idx, line in enumerate(lines):
        if line.strip() == _STATUS_HEADER:
            header_idx = idx
            break
    if header_idx is None or header_idx + 1 >= len(lines):
        return ["charter_missing_verified_status_table"]
    if _SEPARATOR_ROW_RE.match(lines[header_idx + 1].strip()) is None:
        return ["charter_missing_verified_status_table"]

    data_rows: list[str] = []
    for line in lines[header_idx + 2 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            break
        data_rows.append(stripped)

    if len(data_rows) < 20:
        errors.append("charter_missing_verified_status_table")

    for row_idx, row in enumerate(data_rows, start=1):
        if not row.endswith("|"):
            errors.append(f"charter_malformed_status_row:{row_idx}")
            continue
        cells = [cell.strip() for cell in row[1:-1].split("|")]
        if len(cells) != 5 or any(not cell for cell in cells):
            errors.append(f"charter_malformed_status_row:{row_idx}")
            continue
        status_cell = cells[3]
        anchor_cell = cells[4]
        match = _BACKTICK_TOKEN_RE.match(status_cell)
        if match is None or match.group(1) not in _VALID_STATUSES:
            errors.append(f"charter_invalid_status_row:{row_idx}:{status_cell}")
        if ".agents/rules/project-charter.md" in anchor_cell:
            errors.append(f"charter_self_anchored_status_row:{row_idx}:{anchor_cell}")

    return errors


def _validate_charter_pair(agents_text: str, charter_text: str) -> list[str]:
    """Return a list of charter compliance errors (empty list means pass)."""
    errors: list[str] = []
    if len(agents_text.splitlines()) > 45:
        errors.append("agents_md_exceeds_45_lines")
    if len(agents_text) > 1600:
        errors.append("agents_md_exceeds_1600_chars")
    if len(agents_text.encode("utf-8")) > 20_000:
        errors.append("agents_md_exceeds_20000_bytes")
    if len(charter_text.encode("utf-8")) > 24_000:
        errors.append("charter_exceeds_agy_24000_bytes")

    frontmatter = _parse_frontmatter(charter_text)
    if frontmatter is None:
        errors.append("charter_missing_frontmatter")
    else:
        if frontmatter.get("trigger") != "always_on":
            errors.append("charter_invalid_trigger_frontmatter")
        desc = frontmatter.get("description")
        if not isinstance(desc, str) or "Antigravity-only non-authoritative" not in desc:
            errors.append("charter_missing_non_authoritative_description")

    for clause in _REQUIRED_AGENTS_CLAUSES:
        present, negated = _has_affirmative_clause(agents_text, clause)
        if not present:
            errors.append(f"agents_md_missing:{clause}")
        elif negated:
            errors.append(f"agents_md_negated_clause:{clause}")

    if _BARE_IBKR_UNWIRED_RE.search(agents_text) is not None:
        errors.append("agents_md_misleading_ibkr_unwired")

    for token in _REQUIRED_AGENTS_WORD_TOKENS:
        if not _word_token_present(agents_text, token):
            errors.append(f"agents_md_missing_token:{token}")

    for token in _REQUIRED_CHARTER_WORD_TOKENS:
        if not _word_token_present(charter_text, token):
            errors.append(f"charter_missing_token:{token}")

    for clause_name, pattern in _REQUIRED_CHARTER_AFFIRMATIVE_CLAUSES:
        if pattern.search(charter_text) is None:
            errors.append(f"charter_missing_affirmative_clause:{clause_name}")

    if "ADR-0007" in charter_text:
        errors.append("charter_forbidden_false_adr0007")
    if "December 6 18:00" in charter_text:
        errors.append("charter_forbidden_expired_exclusion_date")

    errors.extend(_validate_status_table(charter_text))
    return errors


_FIT_CUTOFF_ISO = "2026-10-01"
_POST_FIT_DATE_GROUP = r"(2026-(?:10-(?:0[2-9]|[12]\d|3[01])|1[12]-\d{2})|202[7-9]-\d{2}-\d{2})"
_POST_FIT_UPPER_BOUND_RE = re.compile(
    rf"(?i)(?:<=|≤|\b(?:up\s+to|until|ending(?:\s+on)?|ends(?:\s+on)?|cutoff|ceiling)\b)"
    rf"\s*[:=`\"'( ]*{_POST_FIT_DATE_GROUP}\b"
)
_FIT_CONTEXT_RANGE_END_RE = re.compile(
    r"(?i)\b(?:fit|pit|discovery|tuning|training|train|allowed(?:\s+data)?|backtest|pre-?wall)\b"
    r"[^;\n.)]{0,60}"
    r"(?:<=|≤|\b(?:through|thru|to|until|up\s+to|end(?:s|ing)?(?:\s+on)?)\b)"
    rf"\s*[:=`\"'( ]*{_POST_FIT_DATE_GROUP}\b"
)
_SEALED_WINDOW_DATE_RE = re.compile(r"\b(2026-10-(?:0[2-9]|1[0-5]))\b")
_SEALED_UNREAD_CONTEXT_RE = re.compile(r"(?i)\b(?:sealed|unread|holdout)\b")
_CLAUSE_SPLIT_RE = re.compile(r"[\n;()]+|\.\s+")
_INSTRUCTION_FIT_CUTOFF_REQUIRED_PATHS: tuple[str, ...] = (
    "AGENTS.md",
    ".agents/rules/project-charter.md",
    ".claude/commands/lane-sim.md",
    ".claude/agents/pit-data-engineer.md",
    ".codex/agents/pit-data-engineer.toml",
    ".omp/agents/pit-data-engineer.md",
    "opencode.json",
    ".claude/skills/tier0-quant-falsification/SKILL.md",
    "README.md",
    "docs/AGENT_HARNESS_RUNBOOK.md",
    "evals/lane_upstream_wiring/lane_upstream_contract.json",
    "evals/lane_upstream_wiring/README.md",
)


def _split_agent_sections(rel_path: str, text: str) -> list[tuple[str, str]]:
    """Split agent description and body independently so valid body never masks bad description."""
    if rel_path.endswith(".toml") and ".codex/agents/" in rel_path:
        import tomllib

        try:
            doc = tomllib.loads(text)
        except Exception:
            return [("full", text)]
        sections: list[tuple[str, str]] = []
        if isinstance(doc.get("description"), str):
            sections.append(("description", doc["description"]))
        if isinstance(doc.get("developer_instructions"), str):
            sections.append(("body", doc["developer_instructions"]))
        return sections or [("full", text)]

    if rel_path == "opencode.json":
        try:
            doc = json.loads(text)
        except Exception:
            return [("full", text)]
        agents = doc.get("agents")
        if isinstance(agents, dict):
            sections = []
            for role_name, spec in sorted(agents.items()):
                if not isinstance(spec, dict):
                    continue
                if isinstance(spec.get("description"), str):
                    sections.append((f"agents.{role_name}.description", spec["description"]))
                if isinstance(spec.get("system"), str):
                    sections.append((f"agents.{role_name}.system", spec["system"]))
            if sections:
                return sections
        return [("full", text)]

    if text.startswith("---\n"):
        end_idx = text.find("\n---\n", 4)
        if end_idx != -1:
            frontmatter = text[4:end_idx]
            body = text[end_idx + 5 :]
            return [("description", frontmatter), ("body", body)]
    return [("full", text)]


def _validate_instruction_fit_cutoff_text(rel_path: str, text: str) -> list[str]:
    """Fail closed when any description/body clause names a day > 2026-10-01 as allowed data end."""
    errors: list[str] = []
    sections = _split_agent_sections(rel_path, text)
    for section_label, section_text in sections:
        prefix = f"{rel_path}" if section_label == "full" else f"{rel_path}[{section_label}]"
        for clause in _CLAUSE_SPLIT_RE.split(section_text):
            clause_stripped = clause.strip()
            if not clause_stripped:
                continue
            for match in _POST_FIT_UPPER_BOUND_RE.finditer(clause_stripped):
                bad_date = match.group(1)
                errors.append(f"{prefix}:post_fit_upper_bound:{bad_date}")
            for match in _FIT_CONTEXT_RANGE_END_RE.finditer(clause_stripped):
                bad_date = match.group(1)
                errors.append(f"{prefix}:post_fit_range_end:{bad_date}")

            for match in _SEALED_WINDOW_DATE_RE.finditer(clause_stripped):
                found_date = match.group(1)
                if _SEALED_UNREAD_CONTEXT_RE.search(clause_stripped) is None:
                    errors.append(f"{prefix}:unsealed_holdout_date:{found_date}")

    if rel_path in _INSTRUCTION_FIT_CUTOFF_REQUIRED_PATHS:
        if _FIT_CUTOFF_ISO not in text:
            errors.append(f"{rel_path}:missing_fit_cutoff_{_FIT_CUTOFF_ISO}")
        if "pit-data-engineer" in rel_path:
            for section_label, section_text in sections:
                if section_label in ("description", "body") and _FIT_CUTOFF_ISO not in section_text:
                    errors.append(
                        f"{rel_path}[{section_label}]:missing_fit_cutoff_{_FIT_CUTOFF_ISO}"
                    )
        if rel_path == "opencode.json":
            for section_label, section_text in sections:
                if (
                    section_label
                    in ("agents.pit-data-engineer.description", "agents.pit-data-engineer.system")
                    and _FIT_CUTOFF_ISO not in section_text
                ):
                    errors.append(
                        f"{rel_path}[{section_label}]:missing_fit_cutoff_{_FIT_CUTOFF_ISO}"
                    )

    return errors


def _audit_instruction_fit_cutoff_files(repo_root: pathlib.Path) -> list[str]:
    """Scan active instruction files and all generated runtime agent copies for cutoff drift."""
    targets: list[pathlib.Path] = [
        repo_root / "AGENTS.md",
        repo_root / ".agents" / "rules" / "project-charter.md",
        repo_root / ".claude" / "skills" / "tier0-quant-falsification" / "SKILL.md",
        repo_root / "README.md",
        repo_root / "docs" / "AGENT_HARNESS_RUNBOOK.md",
        repo_root / "evals" / "lane_upstream_wiring" / "lane_upstream_contract.json",
        repo_root / "evals" / "lane_upstream_wiring" / "README.md",
        repo_root / "opencode.json",
        *sorted((repo_root / ".claude" / "commands").glob("lane-*.md")),
        *sorted((repo_root / ".claude" / "agents").glob("*.md")),
        *sorted((repo_root / ".codex" / "agents").glob("*.toml")),
        *sorted((repo_root / ".omp" / "agents").glob("*.md")),
    ]
    errors: list[str] = []
    seen: set[pathlib.Path] = set()
    for path in targets:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        rel = path.relative_to(repo_root).as_posix()
        errors.extend(_validate_instruction_fit_cutoff_text(rel, path.read_text(encoding="utf-8")))
    return errors


def test_project_charter_instructions_pass_and_preserve_manifests() -> None:
    """Passing path: AGENTS.md, project-charter.md, ADR-0033, and manifests satisfy invariants."""
    assert AGENTS_MD_PATH.is_file()
    assert PROJECT_CHARTER_PATH.is_file()
    assert ADR_0033_PATH.is_file()
    assert LLM_HARNESS_MANIFEST_PATH.is_file()

    agents_text = AGENTS_MD_PATH.read_text(encoding="utf-8")
    charter_text = PROJECT_CHARTER_PATH.read_text(encoding="utf-8")
    assert _validate_charter_pair(agents_text, charter_text) == []

    # Fail-closed 2026-10-01 fit-data-end regression check across active instructions AND all
    # generated agent copies (.claude/, .codex/, .omp/, opencode.json) + negative/positive controls.
    fit_cutoff_errors = _audit_instruction_fit_cutoff_files(REPO_ROOT)
    assert not fit_cutoff_errors, f"Instruction fit-cutoff drift detected: {fit_cutoff_errors}"
    assert (
        _validate_instruction_fit_cutoff_text(
            "AGENTS.md",
            "Sim==Paper==Live; fit<=2026-10-01 (2026-10-02..2026-10-15 sealed/unread);",
        )
        == []
    )
    for bad_rel, bad_text, expected_prefix in (
        (
            "AGENTS.md",
            "Sim==Paper==Live <= 2026-10-15;",
            "AGENTS.md:post_fit_upper_bound:2026-10-15",
        ),
        (
            ".codex/agents/pit-data-engineer.toml",
            'description = "Causal PIT (<= 2026-10-02) specialist"',
            ".codex/agents/pit-data-engineer.toml[description]:post_fit_upper_bound:2026-10-02",
        ),
        (
            ".omp/agents/pit-data-engineer.md",
            "Backtests may use data up to 2026-10-08.",
            ".omp/agents/pit-data-engineer.md:post_fit_upper_bound:2026-10-08",
        ),
        (
            "evals/lane_upstream_wiring/lane_upstream_contract.json",
            '"Enforce strict PIT causality (<= 2026-10-15 prewall ceiling, t_ns+60s)."',
            "evals/lane_upstream_wiring/lane_upstream_contract.json:post_fit_upper_bound:2026-10-15",
        ),
        (
            ".claude/agents/pit-data-engineer.md",
            "Allowed discovery data ends on 2026-10-12.",
            ".claude/agents/pit-data-engineer.md:post_fit_upper_bound:2026-10-12",
        ),
        # Contradictory "fit through 2026-10-08" MUST fail even when valid 2026-10-01 AND
        # sealed/unread 2026-10-02..2026-10-15 wording also appear in the same file!
        (
            ".claude/agents/pit-data-engineer.md",
            "---\nname: pit-data-engineer\n"
            "description: Causal PIT (fit through 2026-10-08; "
            "2026-10-02..2026-10-15 sealed/unread)\n"
            "---\n\nOwn causal PIT (fit <= 2026-10-01; "
            "2026-10-02 through 2026-10-15 sealed and unread).\n",
            ".claude/agents/pit-data-engineer.md[description]:post_fit_range_end:2026-10-08",
        ),
        (
            ".codex/agents/pit-data-engineer.toml",
            'description = "Causal PIT (fit through 2026-10-08; '
            '2026-10-02..2026-10-15 sealed/unread)"\n'
            'developer_instructions = "fit <= 2026-10-01; '
            '2026-10-02 through 2026-10-15 sealed and unread"\n',
            ".codex/agents/pit-data-engineer.toml[description]:post_fit_range_end:2026-10-08",
        ),
        (
            ".omp/agents/pit-data-engineer.md",
            "---\nname: pit-data-engineer\n"
            "description: Causal PIT (fit <= 2026-10-01; 2026-10-02..2026-10-15 sealed/unread)\n"
            "---\n\nOwn causal PIT (fit through 2026-10-08; "
            "2026-10-02 through 2026-10-15 sealed and unread).\n",
            ".omp/agents/pit-data-engineer.md[body]:post_fit_range_end:2026-10-08",
        ),
        (
            "opencode.json",
            json.dumps(
                {
                    "agents": {
                        "pit-data-engineer": {
                            "description": (
                                "Causal PIT (fit through 2026-10-08; "
                                "2026-10-02..2026-10-15 sealed/unread)"
                            ),
                            "system": (
                                "Own causal PIT (fit <= 2026-10-01; "
                                "2026-10-02 through 2026-10-15 sealed and unread)."
                            ),
                        }
                    }
                }
            ),
            "opencode.json[agents.pit-data-engineer.description]:post_fit_range_end:2026-10-08",
        ),
    ):
        neg_errors = _validate_instruction_fit_cutoff_text(bad_rel, bad_text)
        assert any(err.startswith(expected_prefix) for err in neg_errors), (
            bad_rel,
            expected_prefix,
            neg_errors,
        )

    # ADR-0033 and LLM_HARNESS_MANIFEST.json must agree on AGY-only non-authoritative companion.
    adr33_text = ADR_0033_PATH.read_text(encoding="utf-8")
    assert "while `.agents/rules/` and `.agents/hooks.json` stay unused" not in adr33_text
    assert ".agents/rules/project-charter.md" in adr33_text
    assert "Antigravity-only non-authoritative companion" in adr33_text
    assert "sole cross-runtime instruction source" in adr33_text

    llm_manifest = json.loads(LLM_HARNESS_MANIFEST_PATH.read_text(encoding="utf-8"))
    ssot = llm_manifest["ssot_entrypoints"]
    assert ssot["canonical_agents_md"] == "AGENTS.md"
    assert ssot["agy_non_authoritative_companion_rule"] == ".agents/rules/project-charter.md"

    # Preserve native .agents manifests and immutable files untouched.
    skills_cfg = json.loads((REPO_ROOT / ".agents" / "skills.json").read_text(encoding="utf-8"))
    assert skills_cfg == {"entries": [{"path": ".claude/skills"}]}

    plugins_cfg = json.loads((REPO_ROOT / ".agents" / "plugins.json").read_text(encoding="utf-8"))
    assert plugins_cfg == {"entries": [{"path": ".agents/plugins"}]}

    mcp_cfg = json.loads((REPO_ROOT / ".agents" / "mcp_config.json").read_text(encoding="utf-8"))
    assert sorted(mcp_cfg["mcpServers"].keys()) == [
        "noesis-nautilus-readonly",
        "noesis-openbb-readonly",
    ]

    risk_sha = hashlib.sha256((REPO_ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest()
    adr2_sha = hashlib.sha256((REPO_ROOT / "docs/adr/ADR-0002.md").read_bytes()).hexdigest()
    assert risk_sha == EXPECTED_RISK_SHA256
    assert adr2_sha == EXPECTED_ADR0002_SHA256


@pytest.mark.parametrize(
    ("mutation_name", "agents_override", "charter_override", "expected_error_prefix"),
    [
        (
            "agents_over_1600_chars",
            lambda a: a + ("x" * 1601),
            lambda c: c,
            "agents_md_exceeds_1600_chars",
        ),
        (
            "agents_missing_charter_pointer",
            lambda a: a.replace(".agents/rules/project-charter.md", "docs/other.md"),
            lambda c: c,
            "agents_md_missing:AGY-only non-authoritative companion:",
        ),
        (
            "agents_misleading_ibkr_unwired",
            lambda a: a.replace("live IBKR ports unwired", "IBKR unwired"),
            lambda c: c,
            "agents_md_misleading_ibkr_unwired",
        ),
        (
            "agents_negated_oauth_directive",
            lambda a: a.replace("OAuth off gateway", "do not keep OAuth off gateway"),
            lambda c: c,
            "agents_md_negated_clause:OAuth off gateway",
        ),
        (
            "charter_missing_trigger_frontmatter",
            lambda a: a,
            lambda c: c.replace("trigger: always_on\n", ""),
            "charter_invalid_trigger_frontmatter",
        ),
        (
            "charter_false_adr0007_citation",
            lambda a: a,
            lambda c: c.replace(
                "standing project-scoped MCP governance",
                "ADR-0007 governance",
            ),
            "charter_forbidden_false_adr0007",
        ),
        (
            "charter_expired_dec6_date",
            lambda a: a,
            lambda c: c.replace(
                "and the owner's declared attended or maintenance exclusion windows.",
                "(including December 6 18:00–20:30 EST).",
            ),
            "charter_forbidden_expired_exclusion_date",
        ),
        (
            "charter_invalid_status_on_single_row",
            lambda a: a,
            lambda c: c.replace(
                "(requires measured gap; no new server) | `staged` |",
                "(requires measured gap; no new server) | `deprecated` |",
            ),
            "charter_invalid_status_row:",
        ),
        (
            "charter_unbackticked_status_on_single_row",
            lambda a: a,
            lambda c: c.replace(
                "(requires measured gap; no new server) | `staged` |",
                "(requires measured gap; no new server) | deployed |",
            ),
            "charter_invalid_status_row:",
        ),
        (
            "charter_self_anchored_bifrost_row",
            lambda a: a,
            lambda c: c.replace(
                "`scripts/orca_account_failover.py`, `docs/AGENT_HARNESS_RUNBOOK.md`",
                "`.agents/rules/project-charter.md`",
            ),
            "charter_self_anchored_status_row:",
        ),
        (
            "charter_missing_pi_while_pin_and_pine_remain",
            lambda a: a,
            lambda c: c.replace(", or **Pi**", ""),
            "charter_missing_token:Pi",
        ),
        (
            "charter_negated_oauth_directive",
            lambda a: a,
            lambda c: c.replace(
                "- Keep OAuth credentials strictly outside the API gateway.",
                "- Do not keep OAuth credentials strictly outside the API gateway.",
            ),
            "charter_missing_affirmative_clause:oauth_outside_gateway",
        ),
        (
            "charter_negated_owner_2fa_gate",
            lambda a: a,
            lambda c: c.replace(
                "- Involve the owner ONLY for:",
                "- Never involve the owner ONLY for:",
            ),
            "charter_missing_affirmative_clause:owner_only_five_gates",
        ),
        (
            "charter_missing_status_table",
            lambda a: a,
            lambda c: "\n".join(
                line for line in c.splitlines() if not line.strip().startswith("|")
            ),
            "charter_missing_verified_status_table",
        ),
    ],
)
def test_project_charter_rejects_missing_invariants_and_budget_breach(
    mutation_name: str,
    agents_override: Callable[[str], str],
    charter_override: Callable[[str], str],
    expected_error_prefix: str,
) -> None:
    """Rejecting path: mutations that drop required clauses, negate rules, or corrupt rows fail."""
    agents_text = AGENTS_MD_PATH.read_text(encoding="utf-8")
    charter_text = PROJECT_CHARTER_PATH.read_text(encoding="utf-8")
    mutated_agents = agents_override(agents_text)
    mutated_charter = charter_override(charter_text)

    if mutation_name == "charter_missing_pi_while_pin_and_pine_remain":
        assert "Pin" in mutated_charter and "Pine" in mutated_charter

    errors = _validate_charter_pair(mutated_agents, mutated_charter)
    assert any(err.startswith(expected_error_prefix) for err in errors), (mutation_name, errors)
