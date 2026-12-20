"""Wave 36B contract tests: zero-legacy ratchet, frontier Promptfoo configs, and eval-builder CI.

Strictly offline, zero-network, deterministic, and safe under both normal and `python -O` runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_RISK_SHA256 = "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"

LEGACY_MODEL_RE = re.compile(
    r"\b(?:gemini-2\.5[\w.\-]*|gemini-3\.[0-9][\w.\-]*|gemini-3-[\w.\-]*|"
    r"gpt-6\.2[\w.\-]*|gpt-5\.[0-9][\w.\-]*|gpt-5-[\w.\-]*|"
    r"claude-3\.[0-9][\w.\-]*|claude-3-[\w.\-]*|claude-4\.[0-9][\w.\-]*|claude-4-[\w.\-]*|"
    r"claude-(?:opus|sonnet|haiku)-[34][\w.\-]*)\b",
    re.IGNORECASE,
)

# Canonical sota-harness-guardrails.md banned third-party wrappers only
# (oh-my-*, BMAD-METHOD, ruflo, claude-flow, hcom — never ban superpowers).
BANNED_WRAPPER_RE = re.compile(
    r"\b(?:oh-my-[a-z0-9_-]+|bmad-method|claude-flow|ruflo|hcom)\b",
    re.IGNORECASE,
)

ACTIVE_AUTO_OR_COMBO_SLUG_RE = re.compile(
    r"""(?:["'])(?:[a-z0-9_.-]+/)?(?:auto|combo)/[a-z0-9][a-z0-9._:-]*(?:["'])""",
    re.IGNORECASE,
)

# Verified negative-test / denylist-constant files explicitly exempted from the
# active `auto/*` / `combo/*` slug ratchet (empty today; add ONLY verified denylists).
EXEMPT_AUTO_OR_COMBO_DENYLIST_FILES: frozenset[str] = frozenset(
    {
        # Intentional Dec-17 /eval-builder negative regression corpus testing rejection
        # of banned 'auto/best-reasoning' and 'combo/default' slugs (#499).
        "evals/pr_review_eval_v2/dec17_regression_cases.json",
    }
)

FULL_SHA_RE = re.compile(r"@[0-9a-f]{40}$")
EXPR_INJECTION_RE = re.compile(r"\$\{\{")

# Intentional historical pricing lookup, telemetry allowlist, and OPA policy testdata.
# All prior transition exemptions (#429/#430/#442/W29/W41) are purged: ANY other
# tracked non-test/non-ADR file introducing a legacy model ID fails closed.
TRANSITION_AND_EXEMPT_LEGACY_FILES = frozenset(
    {
        # Intentional historical pricing lookup & telemetry allowlist
        "evals/decimal_meter.py",
        "src/tier0_sota/live/genai_model_labels.py",
        # Intentional OPA policy negative-control testdata fixture
        "policy/testdata/launch/justfile",
    }
)


def _load_yaml(path: pathlib.Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise AssertionError(f"Expected YAML mapping in {path}")
    return raw


def test_risk_kernel_sha256_immutable() -> None:
    actual = hashlib.sha256((REPO_ROOT / "src" / "tier0_sota" / "risk.py").read_bytes()).hexdigest()
    assert actual == EXPECTED_RISK_SHA256


def test_frontier_promptfoo_configs_are_zero_legacy_and_schema_valid() -> None:
    neon_path = REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.neon.yaml"
    hydrogen_path = REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.hydrogen.yaml"
    assert neon_path.is_file()
    assert hydrogen_path.is_file()

    expected_specs = (
        (neon_path, "google:gemini-4-neon", 5120, {"thinkingBudget": 3072}),
        (hydrogen_path, "google:gemini-4-hydrogen", 4096, {"thinkingLevel": "LOW"}),
    )

    prompts_seen: list[str] = []
    for cfg_path, expected_id, min_output_tokens, expected_thinking in expected_specs:
        raw_text = cfg_path.read_text(encoding="utf-8")
        assert LEGACY_MODEL_RE.findall(raw_text) == [], f"Legacy model leaked in {cfg_path.name}"
        assert BANNED_WRAPPER_RE.findall(raw_text) == [], f"Banned wrapper in {cfg_path.name}"

        doc = _load_yaml(cfg_path)
        assert set(doc.keys()) == {"description", "providers", "prompts", "defaultTest", "tests"}

        providers = doc["providers"]
        assert isinstance(providers, list) and len(providers) == 1
        provider = providers[0]
        assert provider["id"] == expected_id
        cfg = provider["config"]
        assert set(cfg.keys()) == {"maxRetries", "generationConfig"}
        assert cfg["maxRetries"] == 0
        gen = cfg["generationConfig"]
        assert set(gen.keys()) == {"maxOutputTokens", "thinkingConfig"}
        assert isinstance(gen["maxOutputTokens"], int) and not isinstance(
            gen["maxOutputTokens"], bool
        )
        assert gen["maxOutputTokens"] >= min_output_tokens
        assert gen["thinkingConfig"] == expected_thinking

        prompts = doc["prompts"]
        assert isinstance(prompts, list) and len(prompts) == 1 and isinstance(prompts[0], str)
        messages = json.loads(prompts[0])
        assert isinstance(messages, list) and len(messages) == 2
        prompts_seen.append(prompts[0])

        assert doc["defaultTest"] == {
            "assert": [{"type": "javascript", "value": "file://grade_live_harness.cjs"}]
        }
        assert doc["tests"] == "file://cases.json"

    # Hydrogen and Neon suites must evaluate the exact same inline 6-rule governance prompt.
    assert prompts_seen[0] == prompts_seen[1]


def test_promptfoo_decision_and_api_bank_runbook_promote_frontier_models() -> None:
    decision_path = REPO_ROOT / "evals" / "promptfoo_live" / "DECISION.md"
    decision_text = decision_path.read_text(encoding="utf-8")
    assert LEGACY_MODEL_RE.findall(decision_text) == [], (
        f"Legacy model ID remains in DECISION.md: {LEGACY_MODEL_RE.findall(decision_text)}"
    )
    assert "google:gemini-4-neon" in decision_text
    assert "google:gemini-4-hydrogen" in decision_text
    assert "promptfooconfig.live.hydrogen.yaml" in decision_text

    runbook_path = REPO_ROOT / "docs" / "API_BANK_RUNBOOK.md"
    runbook_text = runbook_path.read_text(encoding="utf-8")
    assert LEGACY_MODEL_RE.findall(runbook_text) == [], (
        f"Legacy model ID remains in API_BANK_RUNBOOK.md: {LEGACY_MODEL_RE.findall(runbook_text)}"
    )
    assert "gemini-4-neon" in runbook_text
    assert "gemini-4-hydrogen" in runbook_text
    # Ensure gemini-embedding-2 is explicitly scoped to embedding/clustering, not EDGAR/Promptfoo.
    assert "embedding" in runbook_text.lower()
    assert "DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL" in runbook_text
    assert "DEFAULT_GOOGLE_LIVE_CONFIGS_BY_MODEL" in decision_text


def test_legacy_model_regex_catches_all_retired_families_and_allows_frontier() -> None:
    retired_samples = (
        "claude-opus-4-6",
        "claude-opus-4-5",
        "claude-sonnet-4-6",
        "claude-sonnet-4-5",
        "claude-haiku-4-5",
        "claude-3-5-sonnet",
        "claude-3.7-sonnet",
        "claude-opus-3",
        "gemini-2.5-pro",
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gpt-6.2-astra",
        "gpt-5-mini",
        "gpt-5.4-pro",
    )
    for sample in retired_samples:
        assert LEGACY_MODEL_RE.search(sample) is not None, (
            f"LEGACY_MODEL_RE failed to catch retired model: {sample!r}"
        )

    frontier_samples = (
        "gemini-4-neon",
        "gemini-4-hydrogen",
        "gemini-embedding-2",
        "gpt-6.3-astra",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-2",
    )
    for sample in frontier_samples:
        assert LEGACY_MODEL_RE.search(sample) is None, (
            f"LEGACY_MODEL_RE falsely flagged frontier model: {sample!r}"
        )


def test_zero_new_legacy_model_ratchet_across_repo() -> None:
    """Fail closed if any non-test/non-ADR file outside the transition set adds legacy models."""
    git_exe = shutil.which("git")
    assert git_exe is not None, "git executable required for repository legacy-model ratchet"
    proc = subprocess.run(
        [
            git_exe,
            "-C",
            str(REPO_ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            ".github/",
            "docs/",
            "evals/",
            "scripts/",
            "src/",
            "LLM_HARNESS_MANIFEST.json",
            "policy/",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    violations: list[str] = []
    for rel in proc.stdout.splitlines():
        if not rel or rel.startswith("docs/adr/"):
            continue
        # Mode B JUnit XML records parameterized test node IDs (incl. negative legacy-rejection
        # test names), not active runtime model configs.
        if rel == ".github/test-durations-delta.xml":
            continue
        if rel in TRANSITION_AND_EXEMPT_LEGACY_FILES:
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = sorted(set(LEGACY_MODEL_RE.findall(text)))
        if hits:
            violations.append(f"{rel}: {hits}")
    assert violations == [], f"New active legacy model references detected: {violations}"


def test_zero_active_auto_or_combo_routing_defaults_across_repo() -> None:
    """Fail closed if active src/, evals/, scripts/, or e2e fixtures default to auto/*/combo/*."""
    # Positive & negative sanity checks on the ratchet regex itself.
    for banned_sample in (
        'model: str = "auto/best-reasoning"',
        'DEFAULT_MODEL = "auto/best-coding"',
        'slug = "combo/default"',
        'slug = "openai/auto/best-reasoning"',
    ):
        assert ACTIVE_AUTO_OR_COMBO_SLUG_RE.search(banned_sample) is not None, banned_sample

    for allowed_denylist_sample in (
        'if "combo/" in lowered or "auto/" in lowered:',
        'if norm_model.startswith("combo/"):',
        'DEFAULT_MODEL = "gemini/gemini-4-carbon"',
        'DEFAULT_MODEL = "openai/gpt-6.3-astra"',
    ):
        assert ACTIVE_AUTO_OR_COMBO_SLUG_RE.search(allowed_denylist_sample) is None, (
            allowed_denylist_sample
        )

    git_exe = shutil.which("git")
    assert git_exe is not None, "git executable required for auto/combo default ratchet"
    proc = subprocess.run(
        [
            git_exe,
            "-C",
            str(REPO_ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "src/",
            "evals/",
            "scripts/",
            "tests/e2e_catalyst/fixtures/",
            "opencode.json",
            "LLM_HARNESS_MANIFEST.json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    violations: list[str] = []
    for rel in proc.stdout.splitlines():
        if not rel or rel in EXEMPT_AUTO_OR_COMBO_DENYLIST_FILES:
            continue
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        hits = sorted(set(ACTIVE_AUTO_OR_COMBO_SLUG_RE.findall(text)))
        if hits:
            violations.append(f"{rel}: {hits}")
    assert violations == [], f"Active auto/* or combo/* default slugs detected: {violations}"

    # Also verify resolved runtime defaults directly (immune to dynamic string construction).
    import inspect as py_inspect

    from scripts import orca_account_failover as failover_mod
    from tests.e2e_catalyst.fixtures import judge_rubrics as judge_mod

    judge_default = str(
        py_inspect.signature(judge_mod.probe_omniroute_llm_judge).parameters["model"].default
    )
    assert not judge_default.lower().startswith(("auto/", "combo/")), judge_default
    assert judge_default in judge_mod.APPROVED_OMNIROUTE_JUDGE_MODELS
    assert failover_mod.SOTA_STOCK_COMBOS == ()
    assert not failover_mod._ALLOWLISTED_STOCK_COMBOS
    opencode_doc = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    for slug in opencode_doc.get("providers", {}).get("omniroute", {}).get("models", {}):
        assert not str(slug).lower().startswith(("auto/", "combo/")), slug


def test_zero_banned_wrappers_in_workflows_and_new_eval_surfaces() -> None:
    targets = [
        *sorted((REPO_ROOT / ".github" / "workflows").glob("*.y*ml")),
        REPO_ROOT / "evals" / "promptfoo_live" / "promptfooconfig.live.hydrogen.yaml",
        REPO_ROOT / "evals" / "promptfoo_live" / "DECISION.md",
        REPO_ROOT / "docs" / "API_BANK_RUNBOOK.md",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        hits = BANNED_WRAPPER_RE.findall(text)
        assert hits == [], f"Banned wrapper hit in {path.relative_to(REPO_ROOT)}: {hits}"


def test_sota_eval_builder_workflow_security_and_contract(tmp_path: pathlib.Path) -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "sota-eval-builder-and-lane-convergence.yml"
    assert wf_path.is_file()
    raw_text = wf_path.read_text(encoding="utf-8")
    assert LEGACY_MODEL_RE.findall(raw_text) == []
    assert BANNED_WRAPPER_RE.findall(raw_text) == []

    doc = _load_yaml(wf_path)
    # PyYAML parses bare `on:` as boolean True.
    triggers = doc.get(True, doc.get("on"))
    assert isinstance(triggers, dict)
    assert {"pull_request", "push", "workflow_dispatch"} <= set(triggers.keys())
    assert "pull_request_target" not in triggers

    assert doc["permissions"] == {}
    assert "concurrency" in doc
    env = doc["env"]
    assert env["LIVE_EXECUTION_ENABLED"] == "false"
    assert env["DOTENV_PATH"] == "/dev/null"
    assert env["UV_NO_ENV_FILE"] == "1"

    jobs = doc["jobs"]
    assert set(jobs.keys()) == {
        "offline-zero-legacy-and-lane-convergence",
        "offline-eval-builder-benchmark-gate",
    }

    for job_id, job in jobs.items():
        assert job["permissions"] == {"contents": "read"}, job_id
        assert isinstance(job.get("timeout-minutes"), int) and job["timeout-minutes"] <= 15, job_id
        steps = job["steps"]
        assert isinstance(steps, list) and len(steps) >= 4
        # First step must be pinned step-security/harden-runner.
        assert str(steps[0].get("uses", "")).startswith("step-security/harden-runner@"), job_id
        saw_checkout = False
        for step in steps:
            if "uses" in step:
                uses_ref = str(step["uses"])
                assert FULL_SHA_RE.search(uses_ref), f"Unpinned action in {job_id}: {uses_ref}"
                if uses_ref.startswith("actions/checkout@"):
                    saw_checkout = True
                    assert step.get("with", {}).get("persist-credentials") is False, job_id
                if uses_ref.startswith("astral-sh/setup-uv@"):
                    assert step.get("with", {}).get("save-cache") is False, job_id
            if "run" in step:
                run_body = str(step["run"])
                assert not EXPR_INJECTION_RE.search(run_body), (
                    f"Direct template expression inside run: in {job_id}: {step.get('name')}"
                )
        assert saw_checkout, job_id

    assert "evals/lane_upstream_wiring/verify_lane_wiring.py" in raw_text
    assert "scripts/sync_manifest.py --check" in raw_text
    assert EXPECTED_RISK_SHA256 in raw_text
    assert (REPO_ROOT / "REVIEW.md").is_file()

    # Missing v2 files must fail collection or validation in both Python modes.
    steps = jobs["offline-eval-builder-benchmark-gate"]["steps"]
    (gate,) = [s["run"] for s in steps if "pr_review_eval_v2" in s["name"]]
    assert 'uv run --no-sync pytest -q "${tests[@]}"' in gate
    assert 'python -O -m pytest -q "${tests[@]}"' in gate
    for contract in (
        "test_promptfoo_live_assets_present_and_40_cases_well_formed",
        "test_corpus_structure_syntax_validity_and_zero_blinding_leaks",
        "test_review_md_upgrade_patch_doc_covers_all_three_target_contracts",
        "test_dec17_regression_corpus_syntax_blinding_and_zero_legacy",
    ):
        assert f"::{contract}" in gate

    # Run each workflow command separately so set -e cannot hide the second rejection.
    setup, normal, optimized = gate.rstrip().rsplit("\n", 2)
    for folder in ("promptfoo_live", "pr_review_eval_v2"):
        shutil.copytree(REPO_ROOT / "evals" / folder, tmp_path / "evals" / folder)
    for rel in (
        "pyproject.toml",
        "scripts/run_promptfoo_live.py",
        "scripts/sota_upstream_convergence_gate.py",
        *re.findall(r"tests/\w+\.py(?=::)", gate),
    ):
        (tmp_path / rel).parent.mkdir(exist_ok=True)
        shutil.copyfile(REPO_ROOT / rel, tmp_path / rel)
    for module in (REPO_ROOT / "evals").glob("*.py"):
        shutil.copyfile(module, tmp_path / "evals" / module.name)

    env = dict(os.environ, UV_OFFLINE="1", UV_PROJECT_ENVIRONMENT=sys.prefix)
    bash = shutil.which("bash")
    assert bash
    for expected_rc in (0, 1):
        if expected_rc:
            (tmp_path / "evals/pr_review_eval_v2/W37_REVIEW_MD_UPGRADE_PATCH.md").unlink()
        for mode, command in enumerate((normal, optimized)):
            env["PYTEST_ADDOPTS"] = (
                f"-p no:cacheprovider --color=no --basetemp=t-{expected_rc}-{mode}"
            )
            run = subprocess.run(
                [bash, "-c", setup + "\n" + command],
                cwd=tmp_path,
                env=env,
                text=True,
                capture_output=True,
                timeout=60,
                check=False,
            )
            assert run.returncode == expected_rc, run.stdout + run.stderr
            assert ("1 failed, 3 passed" if expected_rc else "4 passed") in run.stdout, run.stdout
