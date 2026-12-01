"""Verify the repository's Claude Code model tiers and their documented default."""

import json
from pathlib import Path

from scripts.sync_manifest import _parse_markdown_frontmatter

ROOT = Path(__file__).resolve().parents[1]
SUBAGENT_MODEL = "CLAUDE_CODE_SUBAGENT_MODEL"


def test_project_default_preserves_session_and_role_model_choices() -> None:
    settings = json.loads((ROOT / ".claude/settings.json").read_text(encoding="utf-8"))
    assert settings["env"][SUBAGENT_MODEL] == "opus"
    assert "CLAUDE_CODE_SUBAGENT_MODEL_FORCE" not in settings["env"]
    assert "model" not in settings


def test_claude_role_models() -> None:
    roles = sorted((ROOT / ".claude/agents").glob("*.md"))
    assert roles
    for role in roles:
        assert _parse_markdown_frontmatter(role).get("model") in {"opus", "sonnet", "haiku"}, role


def test_manifest_matches_project_default() -> None:
    settings = json.loads((ROOT / ".claude/settings.json").read_text(encoding="utf-8"))
    manifest = json.loads((ROOT / "LLM_HARNESS_MANIFEST.json").read_text(encoding="utf-8"))
    claude = manifest["cross_session_messaging"]["tier2_intra_family"]["claude_code"]
    assert claude["subagent_model"] == settings["env"][SUBAGENT_MODEL]


def test_runbook_names_subagent_default() -> None:
    runbook = (ROOT / "docs/AGENT_HARNESS_RUNBOOK.md").read_text(encoding="utf-8")
    assert SUBAGENT_MODEL + "=opus" in runbook
