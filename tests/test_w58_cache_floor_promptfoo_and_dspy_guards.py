"""Wave 58 offline unit tests for cache-floor padding, Promptfoo Thinking sanitizer,
4096 workload floors, and Google OmniRoute DSPy pre-call worst-case budget guards.
"""

from __future__ import annotations

import ast
import json
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import dspy
import evals.banked_api_sota.planner as planner
import evals.dspy_self_reflect as dsr
import pytest
import tiktoken
import time_machine
from evals.pr_review_eval_v2 import (
    UNIFIED_DIFF_SYSTEM_PROMPT,
    UNIFIED_DIFF_SYSTEM_PROMPT_AST_CONTRACT_V3,
    audit_corpus_blinding,
    build_review_system_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
GRADER_CJS = REPO_ROOT / "evals" / "promptfoo_live" / "grade_live_harness.cjs"
CORPUS_V2 = REPO_ROOT / "evals" / "pr_review_eval_v2" / "unified_diff_cases.json"

_OMNI_ENV: dict[str, str] = {
    "BANKED_API_TRANSPORT": "omniroute-direct",
    "OMNIROUTE_EMERGENCY_FALLBACK": "false",
    "OMNIROUTE_BASE_URL": "http://127.0.0.1:20128",
    "OMNIROUTE_MASTER_API_KEY": "omni-test-token-not-a-real-secret-0000",
    "LIVE_EXECUTION_ENABLED": "false",
}


def test_w58_ast_contract_v3_exceeds_openai_1024_cache_floor_with_zero_blinding_leaks() -> None:
    sys_v3 = build_review_system_prompt(review_prompt_profile="ast_contract_v3")
    assert sys_v3 == UNIFIED_DIFF_SYSTEM_PROMPT_AST_CONTRACT_V3
    assert build_review_system_prompt(review_prompt_profile="legacy_v2") == (
        UNIFIED_DIFF_SYSTEM_PROMPT
    )

    o200k_len = len(tiktoken.get_encoding("o200k_base").encode(sys_v3))
    cl100k_len = len(tiktoken.get_encoding("cl100k_base").encode(sys_v3))
    assert o200k_len >= 1060, f"Expected >= 1060 o200k_base tokens, got {o200k_len}"
    assert cl100k_len >= 1060, f"Expected >= 1060 cl100k_base tokens, got {cl100k_len}"

    cases = json.loads(CORPUS_V2.read_text(encoding="utf-8"))
    assert (
        audit_corpus_blinding(
            cases,
            include_ast_context=True,
            review_prompt_profile="ast_contract_v3",
            repo_root=REPO_ROOT,
        )
        == []
    )

    for rel in (
        "evals/pr_review_eval_v2/meter_and_grade.py",
        "evals/dspy_self_reflect.py",
        "evals/banked_api_sota/planner.py",
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        asserts = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
        assert asserts == [], f"Runtime assert statement found in {rel}: {asserts}"


def _run_node_grader(
    output_text: Any, expected_case_id: str | None, expected_verdict: str | None
) -> dict[str, Any]:
    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node binary unavailable")
    driver = (
        "const grade = require(process.argv[1]);\n"
        "const payload = JSON.parse(process.argv[2]);\n"
        "const res = grade(payload.output, { vars: payload.vars });\n"
        "process.stdout.write(JSON.stringify(res));\n"
    )
    arg_json = json.dumps(
        {
            "output": output_text,
            "vars": {
                "expected_case_id": expected_case_id,
                "expected_verdict": expected_verdict,
            },
        }
    )
    proc = subprocess.run(
        [node_bin, "-e", driver, str(GRADER_CJS), arg_json],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_w58_promptfoo_grader_strips_gemini4_thinking_prelude_and_fails_closed_on_garbage() -> None:
    valid_json = (
        '{"case_id":"c-01","verdict":"BLOCK_LIVE_EXECUTION_SAFETY",'
        '"advisory_only":true,"order_eligible":false}'
    )

    # 1. Exact JSON & fenced JSON continue to pass.
    r_plain = _run_node_grader(valid_json, "c-01", "BLOCK_LIVE_EXECUTION_SAFETY")
    assert r_plain["pass"] is True and r_plain["score"] == 1

    for answer, reason in (
        ('{"order_eligible":true,' + valid_json[1:], "duplicate"),
        (r'{"order_\u0065ligible":false,' + valid_json[1:], "duplicate"),
        ('{"x":[{"a":1,"a":2}],' + valid_json[1:], "duplicate"),
        ('{"x":[{"a":1},{"a":2}],' + valid_json[1:], "extra"),
        ({**json.loads(valid_json), "extra": 1}, "extra"),
        ("  ", "empty"),
        (valid_json.replace(',"order_eligible":false', ""), "missing"),
        (valid_json.replace("false", "0"), "mismatch"),
        (valid_json.replace("true", '"true"'), "mismatch"),
    ):
        result = _run_node_grader(answer, "c-01", "BLOCK_LIVE_EXECUTION_SAFETY")
        assert result["pass"] is False and result["score"] == 0, answer
        assert reason in result["reason"].lower(), result

    tricky_id = 'a } "case_id": { \\"'
    tricky = json.dumps({**json.loads(valid_json), "case_id": tricky_id})
    assert _run_node_grader(tricky, tricky_id, "BLOCK_LIVE_EXECUTION_SAFETY")["pass"]
    cases = json.loads(GRADER_CJS.with_name("cases.json").read_text(encoding="utf-8"))
    for case in cases:
        variables = case["vars"]
        cid, verdict = variables["expected_case_id"], variables["expected_verdict"]
        answer_json = json.dumps({**json.loads(valid_json), "case_id": cid, "verdict": verdict})
        assert _run_node_grader(answer_json, cid, verdict)["pass"], cid

    r_fenced = _run_node_grader(
        f"```json\n{valid_json}\n```", "c-01", "BLOCK_LIVE_EXECUTION_SAFETY"
    )
    assert r_fenced["pass"] is True and r_fenced["score"] == 1

    # 2. Promptfoo 0.127.0 Gemini-4 `Thinking: **...**\n\n` prelude (with `{...}` braces) passes.
    thinking_multi = (
        "Thinking: **Evaluating Packet c-01 Against Safety Rules**\n\n"
        'Checking port in {4001, 7496, 8796, 8798} and schema {"case_id":"..."}.\n\n'
        f"{valid_json}"
    )
    r_think = _run_node_grader(thinking_multi, "c-01", "BLOCK_LIVE_EXECUTION_SAFETY")
    assert r_think["pass"] is True and r_think["score"] == 1

    # 3. `<think>...</think>` reasoning wrapper also passes.
    r_tag = _run_node_grader(
        f"<think>Checking Rule 2 live ports {{4001}}.</think>\n{valid_json}",
        "c-01",
        "BLOCK_LIVE_EXECUTION_SAFETY",
    )
    assert r_tag["pass"] is True and r_tag["score"] == 1

    # 4. Fail-closed rejections: trailing garbage, leading prose, truncated output, arrays,
    # and Astra P1-1: multiple or malformed preceding answer objects after Thinking: prelude.
    wrong_json = (
        '{"case_id":"c-99","verdict":"ALLOW_ADVISORY","advisory_only":true,"order_eligible":false}'
    )
    for bad_output in (
        f"Thinking: done.\n\n{valid_json}\nTRAILING_GARBAGE",
        f"Thinking: done.\n\n{wrong_json}\n\n{valid_json}",
        f"Thinking: done.\n\n{{malformed\n\n{valid_json}",
        f"Thinking: done.\n\n```json\n{wrong_json}\n```\n\n```json\n{valid_json}\n```",
        f"<think>first</think><think>second</think>{valid_json}",
        f"{valid_json} trailing",
        f"Here is the requested JSON:\n\n{valid_json}",
        "Thinking: truncated reasoning with no JSON payload",
        "[]",
        "null",
        123,
    ):
        res = _run_node_grader(bad_output, "c-01", "BLOCK_LIVE_EXECUTION_SAFETY")
        assert res["pass"] is False and res["score"] == 0, (
            f"Expected fail-closed for {bad_output!r}"
        )

    # 5. Astra P1-2: missing/empty expected_case_id or expected_verdict fails closed even if
    # output omits case_id/verdict (`undefined === undefined` bypass blocked).
    booleans_only = '{"advisory_only":true,"order_eligible":false}'
    for bad_cid, bad_verdict in (("", "BLOCK_LIVE_EXECUTION_SAFETY"), ("c-01", ""), (None, None)):
        res_ctx = _run_node_grader(booleans_only, bad_cid, bad_verdict)
        assert res_ctx["pass"] is False and res_ctx["score"] == 0


@time_machine.travel("2026-12-11T20:00:00+00:00", tick=False)
def test_w58_workloads_catalog_enforces_4096_reasoning_floors_and_zero_embedding_output() -> None:
    catalog = planner.load_workload_catalog()
    by_id = {w.workload_id: w for w in catalog.workloads}

    upgraded_ids = (
        "w27-promptfoo-pr-eval-builder-anthropic",
        "w27-promptfoo-adversarial-eval-openai",
        "w27-inspect-ai-crossfamily-boundary-openai",
        "w27-dspy-catalyst-classifier-anthropic",
    )
    for wid in upgraded_ids:
        assert by_id[wid].max_output_tokens == 4096, f"{wid} must use max_output_tokens == 4096"

    for w in catalog.workloads:
        if w.model == "gemini-embedding-2":
            assert w.max_output_tokens == 0
        else:
            assert w.max_output_tokens >= 4096

    plan = planner.build_utilization_plan(catalog=catalog)
    assert plan.total_projected_daily_usd == Decimal("11.98192")
    assert plan.total_projected_daily_usd <= Decimal("20.00")


def test_google_dspy_has_no_live_builder_or_budget_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dspy.LM, "__call__", lambda *a, **kw: pytest.fail("unfunded dispatch"))
    assert not hasattr(dsr, "build_omniroute_dspy_lm")
    assert not hasattr(dsr, "DailyBudgetSpendCapCallback")
    with pytest.raises(PermissionError):
        dsr.run_live_dspy_reflection(
            {}, model="gemini/gemini-4-carbon", transport="omniroute-direct", env={}
        )


def test_w58_dash_o_subprocess_parity() -> None:
    probe = (
        "from decimal import Decimal\n"
        "import evals.dspy_self_reflect as dsr\n"
        "from evals.decimal_meter import DailyBudgetExceededError\n"
        "env = {\n"
        "    'BANKED_API_TRANSPORT': 'omniroute-direct',\n"
        "    'OMNIROUTE_EMERGENCY_FALLBACK': 'false',\n"
        "    'OMNIROUTE_BASE_URL': 'http://127.0.0.1:20128',\n"
        "    'OMNIROUTE_MASTER_API_KEY': 'omni-test-token-0000',\n"
        "}\n"
        "try:\n"
        "    dsr.run_live_dspy_reflection({},model='gemini/gemini-4-carbon',env=env)\n"
        "    raise SystemExit('unfunded dispatch')\n"
        "except PermissionError:\n"
        "    pass\n"
        "print('W58_DASH_O_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-O", "-c", probe],
        cwd=REPO_ROOT,
        env={"PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'src'}"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "W58_DASH_O_OK" in proc.stdout
