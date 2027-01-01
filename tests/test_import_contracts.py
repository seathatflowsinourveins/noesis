"""Negative controls for the import contracts in pyproject.toml (`[tool.importlinter]`)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"

# Written out here as well: taking a name out of a contract must fail a test.
FORBIDDEN = (
    "anthropic, autogen, claude_agent_sdk, crewai, dagster, dbos, dspy, evals, google, httpx2, "
    "inspect_ai, langchain, langgraph, litellm, mcp, openai, pydantic_ai, scripts, "
    "tier0_sota.catalyst_research, tier0_sota.decision_quality_calibration, "
    "tier0_sota.definitions, tier0_sota.openbb_backend, tier0_sota.paper_jev_shadow_advisor, "
    "tier0_sota.research, tier0_sota.table2_event_enrichment"
)


def _lint_imports(src: Path) -> subprocess.CompletedProcess[str]:
    """Run the command of the CI step `Import contracts` on the code in `src`."""
    command = shutil.which("lint-imports", path=str(Path(sys.executable).parent))
    assert command, "import-linter is not installed; run: uv sync --frozen --inexact"
    return subprocess.run(
        [command, "--no-cache", str(REPO_ROOT / "pyproject.toml")],
        cwd=src.parent,
        env=os.environ | {"PYTHONPATH": str(src), "COLUMNS": "200", "LINES": "50"},
        capture_output=True,
        text=True,
        check=False,
    )


def _lint_with_import(names: str, planted: str, tmp_path: Path) -> str:
    src = tmp_path / "src"
    shutil.copytree(SRC, src, ignore=shutil.ignore_patterns("__pycache__"))
    with (src / planted).open("a", encoding="utf-8") as file:
        file.write(f"\nimport {names}\n")
    proc = _lint_imports(src)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    return proc.stdout


def test_current_code_keeps_the_import_contracts() -> None:
    proc = _lint_imports(SRC)
    assert proc.returncode == 0, proc.stdout


@pytest.mark.parametrize(
    ("planted", "source"),
    [
        ("tier0_sota/sim_modules.py", "tier0_sota.engine"),
        ("tier0_sota/sim_modules.py", "tier0_sota.live"),
        ("tier0_sota/live/planted.py", "tier0_sota.live"),
        # Python runs these files without an import statement. openbb_backend is forbidden itself.
        *(
            (path.relative_to(SRC).as_posix(), ".".join(path.parent.relative_to(SRC).parts))
            for path in sorted(SRC.rglob("__init__.py"))
            if path.parent.name != "openbb_backend"
        ),
    ],
)
def test_each_forbidden_import_is_reported(planted: str, source: str, tmp_path: Path) -> None:
    """A new folder in src/tier0_sota fails here until a contract names it."""
    output = _lint_with_import(FORBIDDEN, planted, tmp_path)
    names = FORBIDDEN.split(", ")
    assert [m for m in names if f"{source} is not allowed to import {m}:" not in output] == []


def test_a_dashboard_file_in_a_package_file_is_reported(tmp_path: Path) -> None:
    """The third contract names the files of openbb_backend in a line of its own."""
    file = "tier0_sota.openbb_backend.display_store"
    output = _lint_with_import(file, "tier0_sota/tv/__init__.py", tmp_path)
    assert f"tier0_sota.tv is not allowed to import {file}:" in output


def test_every_source_folder_has_a_package_file_and_ruff_asks_for_it() -> None:
    """Import Linter does not read other folders. Ruff skips some names, such as ``dist``."""
    folders = {SRC / part for p in SRC.rglob("*.py") for part in p.relative_to(SRC).parents} - {SRC}
    assert [str(folder) for folder in folders if not (folder / "__init__.py").is_file()] == []
    planted = "src/tier0_sota/planted/helper.py"
    proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--stdin-filename", planted, "-"],
        cwd=REPO_ROOT,
        input="",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1 and "INP001" in proc.stdout, proc.stderr
