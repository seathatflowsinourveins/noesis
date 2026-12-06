"""Governance and discovery tests for Item 613 project charter instructions."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from collections.abc import Callable

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
AGENTS_MD_PATH = REPO_ROOT / "AGENTS.md"
PROJECT_CHARTER_PATH = REPO_ROOT / ".agents" / "rules" / "project-charter.md"
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
EXPECTED_ADR0002_SHA256 = "9ef91b5540e02e68b3716b9b1befb54c910b77ff680a67bda9ba7a0bb4b1c1f5"

_REQUIRED_AGENTS_SNIPPETS: tuple[str, ...] = (
    ".agents/rules/project-charter.md",
    "One tool/job",
    "Delete-to-Add",
    "127.0.0.1",
    "USD 25",
    "gitleaks",
    "OAuth off gateway",
    "Pydantic AI/DBOS",
    "Promptfoo",
    "Inspect AI",
    "DSPy+GEPA",
    "Bifrost optional",
)

_REQUIRED_CHARTER_SNIPPETS: tuple[str, ...] = (
    "Private login or 2FA",
    "Live-capital limits or broker orders",
    "Card liability",
    "Destructive host or trading restarts",
    "Consent for an attended physical window",
    "127.0.0.1",
    "gitleaks",
    "passing and rejecting behavior",
    EXPECTED_RISK_SHA256,
    EXPECTED_ADR0002_SHA256,
    "USD 25",
    "zero card liability",
    "December 6 18:00–20:30 EST",
    "serial PR slot",
    "Antigravity",
    "Codex",
    "Claude",
    "Pi",
    "authorized issuer and direct provider SDKs",
    "cache writes, cache reads, completed first responses, and actual cost",
    "OAuth credentials strictly outside the API gateway",
    "One tool per job",
    "Delete-to-Add",
    "Orca",
    "Pydantic AI / DBOS",
    "Promptfoo",
    "Inspect AI",
    "DSPy / GEPA",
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
    "No new servers or overlapping frameworks",
)

_VALID_STATUSES = frozenset({"staged", "installed", "exercised"})
_STATUS_ROW_RE = re.compile(
    r"^\|\s*[^|]+\|\s*[^|]+\|\s*[^|]+\|\s*`(staged|installed|exercised)`\s*\|"
)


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

    for snippet in _REQUIRED_AGENTS_SNIPPETS:
        if snippet not in agents_text:
            errors.append(f"agents_md_missing:{snippet}")

    for snippet in _REQUIRED_CHARTER_SNIPPETS:
        if snippet not in charter_text:
            errors.append(f"charter_missing:{snippet}")

    status_matches = [
        m.group(1)
        for line in charter_text.splitlines()
        if (m := _STATUS_ROW_RE.match(line)) is not None
    ]
    if len(status_matches) < 20 or not set(status_matches).issubset(_VALID_STATUSES):
        errors.append("charter_missing_verified_status_table")

    return errors


def test_project_charter_instructions_pass_and_preserve_manifests() -> None:
    """Passing path: root AGENTS.md and .agents/rules/project-charter.md satisfy all invariants."""
    assert AGENTS_MD_PATH.is_file()
    assert PROJECT_CHARTER_PATH.is_file()

    agents_text = AGENTS_MD_PATH.read_text(encoding="utf-8")
    charter_text = PROJECT_CHARTER_PATH.read_text(encoding="utf-8")
    assert _validate_charter_pair(agents_text, charter_text) == []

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
            "agents_md_missing:.agents/rules/project-charter.md",
        ),
        (
            "charter_missing_oauth_boundary",
            lambda a: a,
            lambda c: c.replace("OAuth credentials strictly outside the API gateway", "redacted"),
            "charter_missing:OAuth credentials strictly outside the API gateway",
        ),
        (
            "charter_missing_owner_2fa_gate",
            lambda a: a,
            lambda c: c.replace("Private login or 2FA", "redacted"),
            "charter_missing:Private login or 2FA",
        ),
        (
            "charter_missing_status_table",
            lambda a: a,
            lambda c: "\n".join(
                line for line in c.splitlines() if _STATUS_ROW_RE.match(line) is None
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
    """Rejecting path: mutations that drop required charter clauses or breach budgets fail."""
    agents_text = AGENTS_MD_PATH.read_text(encoding="utf-8")
    charter_text = PROJECT_CHARTER_PATH.read_text(encoding="utf-8")
    mutated_agents = agents_override(agents_text)
    mutated_charter = charter_override(charter_text)

    errors = _validate_charter_pair(mutated_agents, mutated_charter)
    assert any(err.startswith(expected_error_prefix) for err in errors), (mutation_name, errors)
