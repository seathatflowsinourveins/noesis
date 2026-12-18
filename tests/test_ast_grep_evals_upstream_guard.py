"""ast-grep upstream-only guardrails for ``evals/**/*.py``."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _ast_grep() -> str:
    exe = shutil.which("ast-grep")
    assert exe, "ast-grep CLI (ast-grep-cli in the dev dependency group) must be on PATH"
    return exe


def _scan(project: Path, target: str) -> tuple[int, list[dict[str, Any]], str]:
    proc = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [
            _ast_grep(),
            "scan",
            "--config",
            str(project / "sgconfig.yml"),
            "--json=compact",
            target,
        ],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr
    diagnostics = list(json.loads(proc.stdout or "[]"))
    return proc.returncode, diagnostics, proc.stderr


@pytest.fixture
def isolated_sg_project(tmp_path: Path) -> Path:
    shutil.copy2(REPO_ROOT / "sgconfig.yml", tmp_path / "sgconfig.yml")
    shutil.copytree(REPO_ROOT / "rules", tmp_path / "rules")
    (tmp_path / "evals").mkdir()
    return tmp_path


def test_live_evals_pass_ast_grep_scan() -> None:
    rc, diagnostics, stderr = _scan(REPO_ROOT, "evals")
    errors = [d for d in diagnostics if d.get("severity") == "error"]
    assert rc == 0, f"ast-grep exited {rc}: {stderr}\n{errors}"
    assert errors == []


@pytest.mark.parametrize(
    ("filename", "source", "expected_rule"),
    [
        (
            "bad_litellm_import.py",
            "import litellm\n",
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_multi_import_litellm.py",
            "import os, litellm\n",
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_backslash_multi_import_litellm.py",
            "import os, \\\n    litellm\n",
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_backslash_import_litellm.py",
            "import \\\n    litellm\n",
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_langchain_from_import.py",
            "from langchain.chat_models import init_chat_model\n",
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_yfinance_import.py",
            "import yfinance\n",
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_import_module_litellm.py",
            'import importlib\n\nmod = importlib.import_module("litellm")\n',
            "no-banned-library-import-in-evals",
        ),
        (
            "bad_nonliteral_import_module.py",
            "import importlib\n\nvar_name = 'os'\nmod = importlib.import_module(var_name)\n",
            "no-nonliteral-dynamic-import",
        ),
        (
            "bad_live_exec_true.py",
            "live_execution_enabled = True\n",
            "no-hardcoded-live-execution-true",
        ),
        (
            "bad_aliased_eval.py",
            "runner = eval\n",
            "no-aliased-exec-eval",
        ),
        (
            "bad_nonliteral_exec.py",
            "payload = 'pass'\nexec(payload)\n",
            "no-nonliteral-exec-eval",
        ),
        (
            "bad_getattr_alias_import_module.py",
            'import importlib\n\nfn = getattr(importlib, "import" + "_module")\n',
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_getattr_alias_split_imp.py",
            'import importlib as il\n\nfn = getattr(il, "imp" + "ort_module")\n',
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_getattr_alias_fstring.py",
            "import importlib as il\n\nfn = getattr(il, f\"{'imp'}ort_module\")\n",
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_getattr_alias_join_list.py",
            'import importlib as il\n\nfn = getattr(il, "".join(["imp", "ort_module"]))\n',
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_getattr_alias_join_suffix.py",
            'import importlib as il\n\nfn = getattr(il, "ort_module".join(["imp", ""]))\n',
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_getattribute_alias_split.py",
            'import importlib as il\n\nfn = il.__getattribute__("imp" + "ort_module")\n',
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_sys_modules_alias.py",
            "import sys\n\ntarget_module = 'os'\nm = sys.modules[target_module]\n",
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
        (
            "bad_getattr_x_module_import_module.py",
            'fn = getattr(x_module, "import_module")\n',
            "no-nonliteral-getattr-alias-dynamic-import",
        ),
    ],
)
def test_evals_ast_grep_detects_forbidden_patterns(
    isolated_sg_project: Path,
    filename: str,
    source: str,
    expected_rule: str,
) -> None:
    sample = isolated_sg_project / "evals" / filename
    sample.write_text(source, encoding="utf-8")
    rc, diagnostics, _ = _scan(isolated_sg_project, str(Path("evals") / filename))
    assert rc == 1, f"Expected ast-grep error for {filename}, got rc={rc}"
    matched_rules = {str(d.get("ruleId")) for d in diagnostics if d.get("severity") == "error"}
    assert expected_rule in matched_rules, (
        f"Expected {expected_rule} for {filename}, got {sorted(matched_rules)}"
    )


def test_evals_ast_grep_allows_pinned_upstreams_and_httpx2(
    isolated_sg_project: Path,
) -> None:
    sample = isolated_sg_project / "evals" / "clean_upstreams.py"
    sample.write_text(
        "import importlib\n"
        "import httpx2\n"
        "import inspect_ai\n"
        "import pydantic\n"
        "import foo.panel\n"
        "\n"
        'client_mod = importlib.import_module("httpx2")\n'
        'flush = getattr(mlflow_module, "flush_trace_async_logging", None)\n',
        encoding="utf-8",
    )
    rc, diagnostics, stderr = _scan(isolated_sg_project, str(Path("evals") / "clean_upstreams.py"))
    errors = [d for d in diagnostics if d.get("severity") == "error"]
    assert rc == 0, f"Unexpected ast-grep error: {stderr}\n{errors}"
    assert errors == []
