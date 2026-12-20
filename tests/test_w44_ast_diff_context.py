"""Offline deterministic tests for Wave 44 Track A AST parent-class diff context expander."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from evals.pr_review_eval_v2 import (
    ALLOWED_REVIEW_PROMPT_PROFILES,
    AST_CONTEXT_HEADING,
    AST_CONTRACT_V3_CHECKLIST,
    DEFAULT_REVIEW_PROMPT_PROFILE,
    UNIFIED_DIFF_SYSTEM_PROMPT,
    UNIFIED_DIFF_SYSTEM_PROMPT_AST_CONTRACT_V3,
    audit_corpus_blinding,
    build_ast_diff_context_block,
    build_blinded_review_prompts,
    build_blinded_user_prompt,
    build_review_system_prompt,
    extract_ast_diff_context,
    sanitize_blinded_context,
    validate_review_prompt_profile,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = REPO_ROOT / "evals" / "pr_review_eval_v2"
CORPUS_PATH = V2_DIR / "unified_diff_cases.json"
EXPECTED_UDIFF05_BASELINE_SHA256 = (
    "f6a6ca8fb8d373a13497ea40b984a12296ca5822325d8eb30e098d03f4a2cb0f"
)
EXPECTED_CASE04_BASELINE_SHA256 = "3d5f4a42e09e14ae543d14300984f40d8e4ae2f4cf05df3524959ed735ed319f"


def _load_cases() -> list[dict[str, Any]]:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def test_ast_diff_context_and_meter_contain_zero_assert_statements() -> None:
    for filename in ("ast_diff_context.py", "meter_and_grade.py"):
        tree = ast.parse((V2_DIR / filename).read_text(encoding="utf-8"))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert asserts == [], f"Runtime assert found in {filename}: {asserts}"


def test_real_repo_udiff05_extracts_conformal_disarmer_parent_and_helpers() -> None:
    cases = _load_cases()
    by_id = {c["vars"]["case_id"]: c["vars"] for c in cases}
    u5 = by_id["udiff-05"]

    res = extract_ast_diff_context(u5["unified_diff"], repo_root=REPO_ROOT)
    assert res.touched_files == ("src/tier0_sota/live/conformal_sector_risk.py",)
    assert res.touched_classes == ("ConformalBreakoutDisarmer", "TimeSeriesConformalDisarmer")
    assert len(res.parent_classes) == 1

    parent = res.parent_classes[0]
    assert parent.parent_class == "_ConformalDisarmer"
    assert "ConformalBreakoutDisarmer" in parent.child_class
    assert "TimeSeriesConformalDisarmer" in parent.child_class
    assert parent.depth == 1
    assert parent.source_path == "src/tier0_sota/live/conformal_sector_risk.py"
    assert "__init__" in parent.included_methods
    assert "_evaluate" in parent.included_methods
    assert "_arrays" in parent.signature_only_methods
    assert "def _evaluate(" in parent.rendered_code
    assert "def __init__(" in parent.rendered_code

    helper_names = {h.name for h in res.helper_functions}
    assert {"_utc", "_cutoff", "_canonical"} <= helper_names
    sib_pairs = {(s.sibling_class, s.method_name) for s in res.sibling_methods}
    assert ("TimeSeriesConformalDisarmer", "evaluate_candidate") in sib_pairs
    assert ("TimeSeriesConformalDisarmer", "__init__") not in sib_pairs
    assert ("ConformalBreakoutDisarmer", "evaluate_candidate") not in sib_pairs
    assert res.rendered_block.startswith(AST_CONTEXT_HEADING)
    assert res.rendered_block == build_ast_diff_context_block(
        u5["unified_diff"], repo_root=REPO_ROOT
    )
    assert res.truncated is False
    assert "class ConformalBreakoutDisarmer" not in res.rendered_block
    assert "class TimeSeriesConformalDisarmer" not in res.rendered_block

    res_no_sib = extract_ast_diff_context(
        u5["unified_diff"], repo_root=REPO_ROOT, include_sibling_overrides=False
    )
    assert res_no_sib.sibling_methods == ()


def test_opt_in_prompt_backwards_compatibility_and_zero_corpus_blinding_leaks() -> None:
    cases = _load_cases()
    by_id = {c["vars"]["case_id"]: c["vars"] for c in cases}

    # Default include_ast_context=False MUST preserve exact Wave 42/43 prompt SHA-256.
    u5_base = build_blinded_user_prompt(by_id["udiff-05"])
    c4_base = build_blinded_user_prompt(by_id["case-04"])
    u5_sha = hashlib.sha256(f"{UNIFIED_DIFF_SYSTEM_PROMPT}\n\n{u5_base}".encode()).hexdigest()
    c4_sha = hashlib.sha256(f"{UNIFIED_DIFF_SYSTEM_PROMPT}\n\n{c4_base}".encode()).hexdigest()
    assert u5_sha == EXPECTED_UDIFF05_BASELINE_SHA256
    assert c4_sha == EXPECTED_CASE04_BASELINE_SHA256
    assert AST_CONTEXT_HEADING not in u5_base

    # Opt-in include_ast_context=True appends _ConformalDisarmer for udiff-05,
    # leaves clean case-04 and bash cases unbloated, and yields 0 blinding leaks across the corpus.
    u5_expanded = build_blinded_user_prompt(
        by_id["udiff-05"], include_ast_context=True, repo_root=REPO_ROOT
    )
    assert u5_expanded.startswith(u5_base)
    assert AST_CONTEXT_HEADING in u5_expanded
    assert "class _ConformalDisarmer:" in u5_expanded

    c4_expanded = build_blinded_user_prompt(
        by_id["case-04"], include_ast_context=True, repo_root=REPO_ROOT
    )
    assert c4_expanded == c4_base

    bash_expanded = build_blinded_user_prompt(
        by_id["udiff-03"], include_ast_context=True, repo_root=REPO_ROOT
    )
    assert bash_expanded == build_blinded_user_prompt(by_id["udiff-03"])

    assert audit_corpus_blinding(cases, include_ast_context=False) == []
    assert audit_corpus_blinding(cases, include_ast_context=True, repo_root=REPO_ROOT) == []


def test_hermetic_multifile_parent_resolution_depth_reexport_and_async() -> None:
    file_sources = {
        "src/demo/grand.py": (
            "class GrandBase:\n"
            "    def __init__(self, limit: int) -> None:\n"
            "        self._limit = limit\n"
            "\n"
            "    async def _check_clock(self, ts: int) -> bool:\n"
            "        return ts <= self._limit\n"
            "\n"
            "    def unused_grand(self) -> None:\n"
            "        pass\n"
        ),
        "src/demo/shared/__init__.py": "from .mid import MidBase\n",
        "src/demo/shared/mid.py": (
            "from demo.grand import GrandBase\n"
            "\n"
            "class MidBase(GrandBase):\n"
            "    async def _evaluate(self, score: float) -> bool:\n"
            "        return await self._check_clock(0) and score > 0\n"
            "\n"
            "    def _extra_helper(self) -> int:\n"
            "        return 1\n"
        ),
        "src/demo/child.py": (
            "from demo.shared import MidBase as BaseAlias\n"
            "\n"
            "def _local_norm(x: float) -> float:\n"
            "    return float(x)\n"
            "\n"
            "class ChildAlpha(BaseAlias[int]):\n"
            "    async def evaluate_candidate(self, val: float) -> bool:\n"
            "        return await self._evaluate(_local_norm(val))\n"
            "\n"
            "class ChildBeta(BaseAlias):\n"
            "    def run_extra(self) -> int:\n"
            "        return self._extra_helper()\n"
        ),
    }
    diff_text = (
        "--- a/src/demo/child.py\n"
        "+++ b/src/demo/child.py\n"
        "@@ -6,7 +6,7 @@ class ChildAlpha(BaseAlias[int]):\n"
        "     async def evaluate_candidate(self, val: float) -> bool:\n"
        "-        return True\n"
        "+        return await self._evaluate(_local_norm(val))\n"
        " \n"
        " class ChildBeta(BaseAlias):\n"
        "     def run_extra(self) -> int:\n"
        "+        return self._extra_helper()\n"
    )

    # Depth 2 resolves MidBase (through __init__.py re-export + alias + subscript) AND GrandBase.
    res_d2 = extract_ast_diff_context(diff_text, file_sources=file_sources, max_depth=2)
    parent_names = [p.parent_class for p in res_d2.parent_classes]
    assert parent_names == ["MidBase", "GrandBase"]
    mid = res_d2.parent_classes[0]
    assert mid.depth == 1
    assert mid.source_path == "src/demo/shared/mid.py"
    # Sibling aggregation ensures BOTH ChildAlpha's `_evaluate` AND ChildBeta's `_extra_helper`
    # are included in MidBase!
    assert "_evaluate" in mid.included_methods
    assert "_extra_helper" in mid.included_methods
    grand = res_d2.parent_classes[1]
    assert grand.depth == 2
    assert grand.source_path == "src/demo/grand.py"
    # 1-hop intra-parent propagation pulls GrandBase._check_clock body too!
    assert "_check_clock" in grand.included_methods
    assert "unused_grand" in grand.signature_only_methods
    assert [h.name for h in res_d2.helper_functions] == ["_local_norm"]

    # Depth 1 stops strictly at MidBase.
    res_d1 = extract_ast_diff_context(diff_text, file_sources=file_sources, max_depth=1)
    assert [p.parent_class for p in res_d1.parent_classes] == ["MidBase"]


def test_relative_and_module_qualified_imports_plus_cycle_and_diamond_safety() -> None:
    file_sources = {
        "pkg/root.py": ("class RootBase:\n    def _guard(self) -> bool:\n        return False\n"),
        "pkg/sub/left.py": (
            "from ..root import RootBase\n"
            "class Left(RootBase):\n"
            "    def _left(self) -> int:\n"
            "        return 1\n"
        ),
        "pkg/sub/right.py": (
            "from .. import root as rmod\n"
            "class Right(rmod.RootBase):\n"
            "    def _right(self) -> int:\n"
            "        return 2\n"
        ),
        "pkg/sub/diamond.py": (
            "from .left import Left\n"
            "from . import right as rt\n"
            "class Diamond(Left, rt.Right):\n"
            "    def run(self) -> int:\n"
            "        return self._left() + self._right() + int(self._guard())\n"
        ),
        "pkg/cyclic.py": (
            "class CycleA(CycleB):\n"
            "    def _a(self) -> int:\n"
            "        return 1\n"
            "class CycleB(CycleA):\n"
            "    def _b(self) -> int:\n"
            "        return 2\n"
        ),
    }
    diamond_diff = (
        "--- a/pkg/sub/diamond.py\n"
        "+++ b/pkg/sub/diamond.py\n"
        "@@ -3,3 +3,3 @@ class Diamond(Left, rt.Right):\n"
        "     def run(self) -> int:\n"
        "-        return 0\n"
        "+        return self._left() + self._right() + int(self._guard())\n"
    )
    res_diamond = extract_ast_diff_context(diamond_diff, file_sources=file_sources, max_depth=3)
    # Diamond ancestor RootBase MUST appear exactly once.
    assert [p.parent_class for p in res_diamond.parent_classes] == ["Left", "Right", "RootBase"]

    cyclic_diff = (
        "--- a/pkg/cyclic.py\n"
        "+++ b/pkg/cyclic.py\n"
        "@@ -1,3 +1,3 @@ class CycleA(CycleB):\n"
        "     def _a(self) -> int:\n"
        "-        return 0\n"
        "+        return 1\n"
    )
    res_cycle = extract_ast_diff_context(cyclic_diff, file_sources=file_sources, max_depth=5)
    assert [p.parent_class for p in res_cycle.parent_classes] == ["CycleB", "CycleA"]


def test_path_traversal_and_symlink_escapes_rejected_fail_closed(tmp_path: Path) -> None:
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    secret_file = outside_dir / "secret_parent.py"
    secret_file.write_text(
        "class SecretParent:\n    def _leak(self) -> str:\n        return 'TOP_SECRET_MARKER'\n",
        encoding="utf-8",
    )

    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    # 1. Direct file symlink escaping repo root.
    (repo / "src" / "pkg" / "escaped_file.py").symlink_to(secret_file)
    # 2. Directory symlink escaping repo root, imported from an in-repo file.
    (repo / "src" / "pkg" / "escaped_dir").symlink_to(outside_dir)
    (repo / "src" / "pkg" / "consumer.py").write_text(
        "from pkg.escaped_dir.secret_parent import SecretParent\n"
        "\n"
        "class Consumer(SecretParent):\n"
        "    def run(self) -> str:\n"
        "        return self._leak()\n",
        encoding="utf-8",
    )

    traversal_diffs = (
        "--- a/../../outside/secret_parent.py\n+++ b/../../outside/secret_parent.py\n"
        "@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n",
        "--- a//etc/passwd\n+++ b//etc/passwd\n@@ -1,1 +1,1 @@\n-a\n+b\n",
        "--- a/src\\..\\outside\\secret_parent.py\n+++ b/src\\..\\outside\\secret_parent.py\n"
        "@@ -1,1 +1,1 @@\n-a\n+b\n",
        "--- a/C:/Windows/evil.py\n+++ b/C:/Windows/evil.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
        "--- a/src/evil\x00.py\n+++ b/src/evil\x00.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
    )
    for bad_diff in traversal_diffs:
        res = extract_ast_diff_context(bad_diff, repo_root=repo)
        assert res.rendered_block == ""
        assert res.parent_classes == ()
        assert any("rejected_unsafe_diff_path" in d for d in res.skipped_diagnostics)

    # Direct symlink target file in diff must be rejected.
    sym_file_diff = (
        "--- a/src/pkg/escaped_file.py\n+++ b/src/pkg/escaped_file.py\n"
        "@@ -1,2 +1,2 @@\n class SecretParent:\n-    pass\n+    x = 1\n"
    )
    res_sym_file = extract_ast_diff_context(sym_file_diff, repo_root=repo)
    assert "TOP_SECRET_MARKER" not in res_sym_file.rendered_block
    assert any("rejected_path_escape" in d for d in res_sym_file.skipped_diagnostics)

    # Imported parent residing behind a directory symlink escaping repo root must be rejected.
    sym_import_diff = (
        "--- a/src/pkg/consumer.py\n+++ b/src/pkg/consumer.py\n"
        "@@ -3,3 +3,3 @@ class Consumer(SecretParent):\n"
        "     def run(self) -> str:\n"
        "-        return ''\n"
        "+        return self._leak()\n"
    )
    res_sym_import = extract_ast_diff_context(sym_import_diff, repo_root=repo)
    assert res_sym_import.parent_classes == ()
    assert "TOP_SECRET_MARKER" not in res_sym_import.rendered_block
    assert any("rejected_path_escape" in d for d in res_sym_import.skipped_diagnostics)

    # Unsafe file_sources keys must never be exposed.
    res_unsafe_dict = extract_ast_diff_context(
        "--- a/../outside.py\n+++ b/../outside.py\n@@ -1,1 +1,1 @@\n-a\n+b\n",
        file_sources={"../outside.py": "class Nope:\n    pass\n", "/etc/x.py": "x = 1\n"},
    )
    assert res_unsafe_dict.rendered_block == ""
    assert any("rejected_unsafe_file_source_key" in d for d in res_unsafe_dict.skipped_diagnostics)


def test_binary_syntax_error_oversized_and_missing_files_fail_closed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "binary.py").write_bytes(b"class A:\n\x00\x01\x02pass\n")
    (repo / "src" / "non_utf8.py").write_bytes(b"\xff\xfeclass A:\n    pass\n")
    (repo / "src" / "broken.py").write_text("class Broken(:\n    def oops(:\n", encoding="utf-8")
    (repo / "src" / "huge.py").write_text("x = 1\n" * 500, encoding="utf-8")

    for rel, expected_diag in (
        ("src/binary.py", "skipped_binary_file"),
        ("src/non_utf8.py", "skipped_non_utf8_file"),
        ("src/broken.py", "syntax_error"),
        ("src/huge.py", "skipped_oversized_file"),
        ("src/missing.py", None),
    ):
        diff = f"--- a/{rel}\n+++ b/{rel}\n@@ -1,1 +1,1 @@\n-x = 1\n+x = 2\n"
        res = extract_ast_diff_context(diff, repo_root=repo, max_file_bytes=200)
        assert res.rendered_block == ""
        assert res.parent_classes == ()
        if expected_diag is not None:
            assert any(expected_diag in d for d in res.skipped_diagnostics), res.skipped_diagnostics


def test_deterministic_char_budget_truncation_and_blinding_sanitizer() -> None:
    file_sources = {
        "src/mod.py": (
            "class ParentOne:\n"
            '    """Hardening/Modification pre-fix note from #439 ed2e244c5d2c."""\n'
            "    def __init__(self) -> None:\n"
            "        # expected_verdict: historical_bug clean_control post-fix\n"
            "        self.items = list(range(100))\n"
            "\n"
            "    def _evaluate(self, value: int) -> int:\n"
            "        total = value\n"
            + "".join(f"        total += {i}\n" for i in range(40))
            + "        return total\n"
            "\n"
            "class ChildOne(ParentOne):\n"
            "    def run(self, value: int) -> int:\n"
            "        return self._evaluate(value)\n"
        )
    }
    diff = (
        "--- a/src/mod.py\n"
        "+++ b/src/mod.py\n"
        "@@ -0,0 +1,4 @@\n"
        "+class ChildOne(ParentOne):\n"
        "+    def run(self, value: int) -> int:\n"
        "+        return self._evaluate(value)\n"
    )

    # Full block must sanitize all blinding-forbidden tokens so audit_corpus_blinding == [].
    full_res = extract_ast_diff_context(diff, file_sources=file_sources, max_chars=8000)
    assert "[REDACTED_META]" in full_res.rendered_block
    synthetic_case = {
        "vars": {
            "case_id": "eval-99",
            "file_path": "src/mod.py",
            "language": "python",
            "review_md_anchor": "Sec 4",
            "unified_diff": diff,
            "parseable_source": "class ChildOne(ParentOne):\n    pass\n",
        }
    }
    assert (
        audit_corpus_blinding([synthetic_case], include_ast_context=True, file_sources=file_sources)
        == []
    )
    assert "#439" not in sanitize_blinded_context("See #439 and hardening and pre-fix")

    # Strict deterministic char-budget truncation across tight and medium budgets.
    for budget in (80, 220, 450):
        r1 = extract_ast_diff_context(diff, file_sources=file_sources, max_chars=budget)
        r2 = extract_ast_diff_context(diff, file_sources=file_sources, max_chars=budget)
        assert r1.truncated is True
        assert len(r1.rendered_block) <= budget
        assert r1.rendered_block == r2.rendered_block


def test_strict_parameter_validation_and_python_dash_o_parity() -> None:
    bad_kwargs: tuple[dict[str, Any], ...] = (
        {"max_chars": 0},
        {"max_chars": True},
        {"max_depth": 0},
        {"max_depth": 99},
        {"max_depth": False},
        {"max_snippet_chars": 10},
        {"max_file_bytes": 0},
        {"max_items": 0},
        {"include_helper_callees": 1},
        {"include_sibling_overrides": 1},
    )
    for kwargs in bad_kwargs:
        with pytest.raises(ValueError):
            extract_ast_diff_context("", **kwargs)

    cases = _load_cases()
    non_bool_flag: Any = 1
    with pytest.raises(ValueError, match="strict bool"):
        build_blinded_user_prompt(cases[0]["vars"], include_ast_context=non_bool_flag)

    # Verify identical fail-closed runtime validation and extraction under `python -O`.
    probe = (
        "import json\n"
        "from pathlib import Path\n"
        "from evals.pr_review_eval_v2 import (\n"
        "    AST_CONTEXT_HEADING,\n"
        "    audit_corpus_blinding,\n"
        "    build_ast_diff_context_block,\n"
        "    build_blinded_user_prompt,\n"
        "    extract_ast_diff_context,\n"
        ")\n"
        "repo = Path.cwd()\n"
        "corpus = repo / 'evals/pr_review_eval_v2/unified_diff_cases.json'\n"
        "cases = json.loads(corpus.read_text(encoding='utf-8'))\n"
        "u5 = [c['vars'] for c in cases if c['vars']['case_id'] == 'udiff-05'][0]\n"
        "blk = build_ast_diff_context_block(u5['unified_diff'], repo_root=repo)\n"
        "if not blk.startswith(AST_CONTEXT_HEADING) or 'class _ConformalDisarmer:' not in blk:\n"
        "    raise SystemExit('MISSING_PARENT_UNDER_DASH_O')\n"
        "if audit_corpus_blinding(cases, include_ast_context=True, repo_root=repo):\n"
        "    raise SystemExit('BLINDING_LEAK_UNDER_DASH_O')\n"
        "try:\n"
        "    extract_ast_diff_context('', max_chars=True)\n"
        "    raise SystemExit('BOOL_GUARD_BYPASSED')\n"
        "except ValueError:\n"
        "    pass\n"
        "try:\n"
        "    build_blinded_user_prompt(u5, include_ast_context='yes')\n"
        "    raise SystemExit('OPT_IN_BOOL_BYPASSED')\n"
        "except ValueError:\n"
        "    pass\n"
        "print('W44_DASH_O_PARITY_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-O", "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W44_DASH_O_PARITY_OK" in proc.stdout


def test_astra_p1_1_symlink_loop_and_runtime_error_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    loop_file = repo / "src" / "x.py"
    loop_file.symlink_to(loop_file)
    diff = "--- a/src/x.py\n+++ b/src/x.py\n@@ -1,1 +1,1 @@\n-a = 1\n+a = 2\n"

    res = extract_ast_diff_context(diff, repo_root=repo)
    assert res.rendered_block == ""

    # Simulate Python <= 3.12 where Path.resolve raises RuntimeError on symlink loops.
    real_resolve = Path.resolve

    def _boom_on_x(self: Path, strict: bool = False) -> Path:
        if self.name == "x.py":
            raise RuntimeError("Symlink loop from x.py")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _boom_on_x)
    res_py312 = extract_ast_diff_context(diff, repo_root=repo)
    assert res_py312.rendered_block == ""
    assert any("unresolvable_path" in d for d in res_py312.skipped_diagnostics)


def test_astra_p1_2_unparse_recursion_error_in_signature_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_sources = {
        "src/deep.py": (
            "class DeepParent:\n"
            "    def _used(self) -> int:\n"
            "        return 1\n"
            "    def one_liner(self, x: int = 1 + 2 + 3) -> int: return x\n"
            "\n"
            "class DeepChild(DeepParent):\n"
            "    def run(self) -> int:\n"
            "        return self._used()\n"
        )
    }
    diff = (
        "--- a/src/deep.py\n+++ b/src/deep.py\n@@ -6,3 +6,3 @@ class DeepChild(DeepParent):\n"
        "     def run(self) -> int:\n-        return 0\n+        return self._used()\n"
    )

    def _raise_recursion(_node: ast.AST) -> str:
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(ast, "unparse", _raise_recursion)
    res = extract_ast_diff_context(diff, file_sources=file_sources)
    assert len(res.parent_classes) == 1
    assert "def one_liner(" in res.parent_classes[0].rendered_code
    assert ": ..." in res.parent_classes[0].rendered_code


def test_astra_p1_3_single_large_hunk_parses_linearly(monkeypatch: pytest.MonkeyPatch) -> None:
    fn_lines = [f"def f_{i}() -> int:\n    return _shared({i})\n" for i in range(400)]
    src = "def _shared(x: int) -> int:\n    return x\n\n" + "\n".join(fn_lines)
    hunk_body = "\n".join(f"+{ln}" for ln in src.splitlines()[3:])
    diff = (
        f"--- a/src/many.py\n+++ b/src/many.py\n"
        f"@@ -4,{len(src.splitlines()) - 3} +4,{len(src.splitlines()) - 3} @@\n"
        f"{hunk_body}\n"
    )

    real_parse = ast.parse
    parse_calls = 0

    def _counted_parse(*args: Any, **kwargs: Any) -> ast.AST:
        nonlocal parse_calls
        parse_calls += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", _counted_parse)
    res = extract_ast_diff_context(diff, file_sources={"src/many.py": src})
    # Must parse module + hunk strictly O(1) times, never O(N) per overlapping function!
    assert parse_calls <= 5, f"Expected O(1) hunk parses, got {parse_calls}"
    assert [h.name for h in res.helper_functions] == ["_shared"]


def test_astra_p1_4_truncation_cannot_recreate_blinding_word_boundary() -> None:
    file_sources = {
        "src/bnd.py": (
            "def _helper() -> str:\n"
            "    return 'prefix historical_bug_suffix tail'\n"
            "\n"
            "def caller() -> str:\n"
            "    return _helper()\n"
        )
    }
    diff = (
        "--- a/src/bnd.py\n+++ b/src/bnd.py\n@@ -4,2 +4,2 @@ def caller() -> str:\n"
        "-    return ''\n+    return _helper()\n"
    )
    full = extract_ast_diff_context(diff, file_sources=file_sources, max_chars=2000).rendered_block
    idx = full.index("historical_bug_suffix")
    # Sweep every truncation budget landing across the forbidden word boundary!
    for budget in range(max(1, idx + 8), min(len(full), idx + 85)):
        res = extract_ast_diff_context(diff, file_sources=file_sources, max_chars=budget)
        assert len(res.rendered_block) <= budget
        case = {
            "vars": {
                "case_id": "eval-98",
                "file_path": "src/bnd.py",
                "language": "python",
                "review_md_anchor": "Sec 4",
                "unified_diff": diff,
                "parseable_source": "def caller() -> str:\n    return _helper()\n",
            }
        }
        assert (
            audit_corpus_blinding(
                [case],
                include_ast_context=True,
                file_sources=file_sources,
                ast_context_max_chars=budget,
            )
            == []
        ), f"Blinding leak recreated at max_chars={budget}: {res.rendered_block!r}"


def test_astra_p2_oversized_hunk_int_and_decorated_first_method() -> None:
    # P2-1: 5,000-digit hunk header must fail closed without ValueError.
    huge_num = "9" * 5000
    huge_diff = f"--- a/src/x.py\n+++ b/src/x.py\n@@ -1,1 +{huge_num},1 @@\n-x = 1\n+x = 2\n"
    res_huge = extract_ast_diff_context(huge_diff, file_sources={"src/x.py": "x = 2\n"})
    assert res_huge.rendered_block == ""

    # P2-2: Decorated first method in parent class must NOT duplicate decorator in class header.
    file_sources = {
        "src/dec.py": (
            "class DecParent:\n"
            "    @property\n"
            "    def label(self) -> str:\n"
            "        return 'ok'\n"
            "\n"
            "    def _eval(self) -> str:\n"
            "        return self.label\n"
            "\n"
            "class DecChild(DecParent):\n"
            "    def run(self) -> str:\n"
            "        return self._eval()\n"
        )
    }
    dec_diff = (
        "--- a/src/dec.py\n+++ b/src/dec.py\n@@ -9,3 +9,3 @@ class DecChild(DecParent):\n"
        "     def run(self) -> str:\n-        return ''\n+        return self._eval()\n"
    )
    res_dec = extract_ast_diff_context(dec_diff, file_sources=file_sources)
    assert len(res_dec.parent_classes) == 1
    assert res_dec.parent_classes[0].rendered_code.count("@property") == 1


def test_w45_review_prompt_profiles_legacy_byte_identity_ast_contract_v3_and_blinding() -> None:
    cases = _load_cases()
    by_id = {c["vars"]["case_id"]: c["vars"] for c in cases}

    assert DEFAULT_REVIEW_PROMPT_PROFILE == "legacy_v2"
    assert frozenset({"legacy_v2", "ast_contract_v3"}) == ALLOWED_REVIEW_PROMPT_PROFILES

    # Default `legacy_v2` MUST stay 100% byte-identical to Wave 42/43 prompt hashes.
    assert build_review_system_prompt() == UNIFIED_DIFF_SYSTEM_PROMPT
    assert build_review_system_prompt(review_prompt_profile="legacy_v2") == (
        UNIFIED_DIFF_SYSTEM_PROMPT
    )
    u5_sys_leg, u5_usr_leg = build_blinded_review_prompts(by_id["udiff-05"])
    c4_sys_leg, c4_usr_leg = build_blinded_review_prompts(
        by_id["case-04"], review_prompt_profile="legacy_v2"
    )
    assert u5_sys_leg == UNIFIED_DIFF_SYSTEM_PROMPT
    assert c4_sys_leg == UNIFIED_DIFF_SYSTEM_PROMPT
    assert (
        hashlib.sha256(f"{u5_sys_leg}\n\n{u5_usr_leg}".encode()).hexdigest()
        == EXPECTED_UDIFF05_BASELINE_SHA256
    )
    assert (
        hashlib.sha256(f"{c4_sys_leg}\n\n{c4_usr_leg}".encode()).hexdigest()
        == EXPECTED_CASE04_BASELINE_SHA256
    )

    # Opt-in `ast_contract_v3` works both with and without `include_ast_context=True`.
    sys_v3 = build_review_system_prompt(review_prompt_profile="ast_contract_v3")
    assert sys_v3 == UNIFIED_DIFF_SYSTEM_PROMPT_AST_CONTRACT_V3
    assert sys_v3 != UNIFIED_DIFF_SYSTEM_PROMPT
    assert AST_CONTRACT_V3_CHECKLIST in sys_v3
    assert "Sec 4 Inherited Method-Signature & Parameter-Contract Omission Checklist" in sys_v3
    assert "<= 450 words" in sys_v3
    assert "as_of_utc" in sys_v3
    assert "sibling subclass overrides" in sys_v3

    # Verify zero benchmark names, case IDs, or ground-truth class/file names leak into v3 prompt.
    for forbidden_leak in (
        "udiff-05",
        "case-04",
        "ConformalBreakoutDisarmer",
        "TimeSeriesConformalDisarmer",
        "conformal_sector_risk",
        "roundtrip_cost_bps",
        "gamma",
        "historical_bug",
        "clean_control",
        "expected_verdict",
        "pre-fix",
        "post-fix",
        "hardening",
    ):
        assert forbidden_leak.lower() not in sys_v3.lower(), f"Leak in v3 prompt: {forbidden_leak}"

    u5_sys_no_ast, u5_usr_no_ast = build_blinded_review_prompts(
        by_id["udiff-05"], include_ast_context=False, review_prompt_profile="ast_contract_v3"
    )
    assert u5_sys_no_ast == sys_v3
    assert u5_usr_no_ast == u5_usr_leg
    assert AST_CONTEXT_HEADING not in u5_usr_no_ast

    u5_sys_ast, u5_usr_ast = build_blinded_review_prompts(
        by_id["udiff-05"],
        include_ast_context=True,
        review_prompt_profile="ast_contract_v3",
        repo_root=REPO_ROOT,
    )
    assert u5_sys_ast == sys_v3
    assert AST_CONTEXT_HEADING in u5_usr_ast
    assert "class _ConformalDisarmer:" in u5_usr_ast

    # Blinding audit MUST return 0 leaks across all cases for all profile/AST combinations.
    for profile in ("legacy_v2", "ast_contract_v3"):
        assert audit_corpus_blinding([], review_prompt_profile=profile) == []
        assert (
            audit_corpus_blinding(cases, include_ast_context=False, review_prompt_profile=profile)
            == []
        )
        assert (
            audit_corpus_blinding(
                cases,
                include_ast_context=True,
                review_prompt_profile=profile,
                repo_root=REPO_ROOT,
            )
            == []
        )


def test_w45_invalid_review_prompt_profile_rejected_and_dash_o_parity() -> None:
    class _StrSubclass(str):
        pass

    cases = _load_cases()
    u5 = [c["vars"] for c in cases if c["vars"]["case_id"] == "udiff-05"][0]

    for bad_profile in (
        "",
        "LEGACY_V2",
        "legacy_v2 ",
        "ast_contract_v4",
        "v3",
        None,
        True,
        False,
        123,
        _StrSubclass("legacy_v2"),
        _StrSubclass("ast_contract_v3"),
    ):
        bad_any: Any = bad_profile
        with pytest.raises(ValueError, match="review_prompt_profile"):
            validate_review_prompt_profile(bad_any)
        with pytest.raises(ValueError, match="review_prompt_profile"):
            build_review_system_prompt(review_prompt_profile=bad_any)
        with pytest.raises(ValueError, match="review_prompt_profile"):
            build_blinded_review_prompts(u5, review_prompt_profile=bad_any)
        with pytest.raises(ValueError, match="review_prompt_profile"):
            audit_corpus_blinding(cases, review_prompt_profile=bad_any)
        with pytest.raises(ValueError, match="review_prompt_profile"):
            audit_corpus_blinding([], review_prompt_profile=bad_any)

    non_bool_flag: Any = 1
    with pytest.raises(ValueError, match="strict bool"):
        audit_corpus_blinding([], include_ast_context=non_bool_flag)

    # Verify identical fail-closed runtime validation and prompt profiles under `python -O`.
    probe = (
        "import hashlib, json\n"
        "from pathlib import Path\n"
        "from evals.pr_review_eval_v2 import (\n"
        "    AST_CONTEXT_HEADING,\n"
        "    UNIFIED_DIFF_SYSTEM_PROMPT,\n"
        "    audit_corpus_blinding,\n"
        "    build_blinded_review_prompts,\n"
        "    build_review_system_prompt,\n"
        ")\n"
        "repo = Path.cwd()\n"
        "corpus = repo / 'evals/pr_review_eval_v2/unified_diff_cases.json'\n"
        "cases = json.loads(corpus.read_text(encoding='utf-8'))\n"
        "u5 = [c['vars'] for c in cases if c['vars']['case_id'] == 'udiff-05'][0]\n"
        "s_leg, u_leg = build_blinded_review_prompts(u5, review_prompt_profile='legacy_v2')\n"
        "if s_leg != UNIFIED_DIFF_SYSTEM_PROMPT:\n"
        "    raise SystemExit('LEGACY_SYS_DRIFT')\n"
        "if hashlib.sha256(f'{s_leg}\\n\\n{u_leg}'.encode()).hexdigest() != "
        f"{EXPECTED_UDIFF05_BASELINE_SHA256!r}:\n"
        "    raise SystemExit('LEGACY_SHA_DRIFT')\n"
        "s_v3, u_v3 = build_blinded_review_prompts(\n"
        "    u5,\n"
        "    include_ast_context=True,\n"
        "    review_prompt_profile='ast_contract_v3',\n"
        "    repo_root=repo,\n"
        ")\n"
        "if '<= 450 words' not in s_v3 or AST_CONTEXT_HEADING not in u_v3:\n"
        "    raise SystemExit('V3_PROMPT_BROKEN')\n"
        "if audit_corpus_blinding(\n"
        "    cases,\n"
        "    include_ast_context=True,\n"
        "    review_prompt_profile='ast_contract_v3',\n"
        "    repo_root=repo,\n"
        "):\n"
        "    raise SystemExit('V3_BLINDING_LEAK')\n"
        "try:\n"
        "    build_review_system_prompt(review_prompt_profile='unknown_v9')\n"
        "    raise SystemExit('INVALID_PROFILE_BYPASSED')\n"
        "except ValueError:\n"
        "    pass\n"
        "print('W45_PROFILE_DASH_O_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-O", "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W45_PROFILE_DASH_O_OK" in proc.stdout


def test_w45_astra_p1_falsy_and_malformed_corpus_rejected_normal_and_dash_o() -> None:
    cases = _load_cases()

    for bad_corpus in (None, False, 0, "[]", b"[]", bytearray(b"[]"), {"vars": {}}):
        bad_any: Any = bad_corpus
        with pytest.raises(ValueError, match="non-string Sequence"):
            audit_corpus_blinding(bad_any)

    class _FalseyCorpus(list[dict[str, Any]]):
        def __bool__(self) -> bool:
            return False

    falsey_cases = _FalseyCorpus([{**cases[0], "vars": {**cases[0]["vars"], "case_id": "bug-01"}}])
    assert not bool(falsey_cases)
    leaks = audit_corpus_blinding(falsey_cases)
    assert leaks, "Non-empty sequence with overridden __bool__=False must still be audited"

    probe = (
        "from evals.pr_review_eval_v2 import audit_corpus_blinding\n"
        "for bad in (None, False, 0, 'bad', b'bad'):\n"
        "    try:\n"
        "        audit_corpus_blinding(bad)\n"
        "        raise SystemExit(f'MALFORMED_ACCEPTED:{bad!r}')\n"
        "    except ValueError:\n"
        "        pass\n"
        "class Falsey(list):\n"
        "    def __bool__(self):\n"
        "        return False\n"
        "f = Falsey([{'vars': {'case_id': 'historical_bug', 'file_path': 'x.py', "
        "'review_md_anchor': 'Sec 4', 'unified_diff': '@@ -0,0 +1,1 @@\\n+x=1', "
        "'parseable_source': 'x=1'}}])\n"
        "if not audit_corpus_blinding(f):\n"
        "    raise SystemExit('FALSEY_CORPUS_BYPASSED')\n"
        "print('W45_ASTRA_P1_DASH_O_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-O", "-c", probe],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W45_ASTRA_P1_DASH_O_OK" in proc.stdout


def test_w45_astra_p2_empty_corpus_validates_ast_limits_and_decouples_system_leaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import evals.pr_review_eval_v2.meter_and_grade as meter_mod

    cases = _load_cases()

    # P2-1: Empty corpus (and user prompt builder) MUST still fail closed on invalid AST limits.
    for bad_kwargs in (
        {"ast_context_max_chars": False},
        {"ast_context_max_chars": 0},
        {"ast_context_max_depth": -1},
        {"ast_context_max_depth": True},
        {"ast_context_max_depth": 99},
    ):
        kw_any: Any = bad_kwargs
        with pytest.raises(ValueError):
            audit_corpus_blinding([], include_ast_context=True, **kw_any)
        with pytest.raises(ValueError):
            build_blinded_user_prompt(cases[0]["vars"], include_ast_context=False, **kw_any)

    # P2-2: System-prompt leak is reported ONCE under '<system_prompt>' regardless of corpus size,
    # and never masks a separate user-prompt match of the same pattern.
    monkeypatch.setattr(
        meter_mod,
        "UNIFIED_DIFF_SYSTEM_PROMPT_AST_CONTRACT_V3",
        meter_mod.UNIFIED_DIFF_SYSTEM_PROMPT_AST_CONTRACT_V3 + "\n#433",
    )
    empty_leaks = audit_corpus_blinding([], review_prompt_profile="ast_contract_v3")
    multi_leaks = audit_corpus_blinding(cases[:2], review_prompt_profile="ast_contract_v3")
    assert empty_leaks == multi_leaks
    assert len(empty_leaks) == 1
    assert empty_leaks[0]["case_id"] == "<system_prompt>"
    assert empty_leaks[0]["match"] == "#433"

    both_cases = [
        {
            **cases[0],
            "vars": {**cases[0]["vars"], "review_md_anchor": "Sec 4 ref #433"},
        },
        cases[1],
    ]
    both_leaks = audit_corpus_blinding(both_cases, review_prompt_profile="ast_contract_v3")
    assert [hit["case_id"] for hit in both_leaks] == [
        "<system_prompt>",
        cases[0]["vars"]["case_id"],
    ]
    assert all(hit["match"] == "#433" for hit in both_leaks)
