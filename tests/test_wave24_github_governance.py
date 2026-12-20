"""Offline CI contracts. Run in the frozen off-hot-path-llm group, outside timed shards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
import yaml

# The isolated CI step requires this SDK and rejects any skipped contracts.
pydantic_ai = pytest.importorskip("pydantic_ai")

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
BASH = shutil.which("bash")
POSIX = pytest.mark.skipif(os.name == "nt" or not BASH, reason="requires a POSIX runner")


def _jobs(workflow: str) -> dict[str, Any]:
    return yaml.safe_load((WORKFLOWS / f"{workflow}.yml").read_text())["jobs"]


def _run(script: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    assert BASH
    return subprocess.run(
        [BASH, "-euo", "pipefail", "-c", script],
        cwd=cwd,
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
    )


def test_credential_free_model_runs_with_provider_requests_disabled() -> None:
    models = pytest.importorskip("pydantic_ai.models")
    test_models = pytest.importorskip("pydantic_ai.models.test")

    with models.override_allow_model_requests(False):
        agent = pydantic_ai.Agent(test_models.TestModel(custom_output_text="offline"))
        assert agent.run_sync("CI fixture").output == "offline"


def test_required_checks_have_producers_on_the_right_events() -> None:
    ruleset = json.loads((ROOT / ".github/rulesets/protect-main.json").read_text())
    (checks,) = [r["parameters"] for r in ruleset["rules"] if r["type"] == "required_status_checks"]
    required = {c["context"] for c in checks["required_status_checks"]}
    ci = _jobs("ci")
    assert {j["name"] for j in ci.values()} & required == {
        ci["sota-quality-and-safety-gate"]["name"],
        ci["pr-lock-and-compose-proof"]["name"],
    }
    # Neither advisory event reports a check on the merge-group SHA.
    assert _jobs("policy-gate")["policy"]["name"] == "Live Surface Policy (base-anchored)"
    assert _jobs("dependency-review")["dependency-review"]["name"] == "Dependency Review"
    assert required.isdisjoint(
        {
            "Live Surface Policy (base-anchored)",
            "Dependency Review",
            "dependency-review",
            "uv lock --check",
        }
    )
    assert any(s.get("run") == "uv lock --check" for s in ci["pr-lock-and-compose-proof"]["steps"])


def test_change_scope_and_required_proof_are_independent() -> None:
    ci = _jobs("ci")
    assert not {"needs", "if"} & ci["change-scope"].keys()
    assert "merge-group-lock-and-compose-proof" not in ci
    job = ci["pr-lock-and-compose-proof"]
    assert job["name"] == "Lockfile No-Downgrade & Compose Config Proof"
    assert (
        job["if"] == """contains(fromJSON('["pull_request","merge_group"]'), github.event_name)"""
    )
    assert "needs" not in job
    assert job["permissions"] == {"contents": "read"}
    (checkout,) = [s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@")]
    assert checkout["with"]["fetch-depth"] == 0
    assert "ref" not in checkout["with"]  # Keep the proposed merge as HEAD.
    runs = [s["run"] for s in job["steps"] if "run" in s]
    assert "uv lock --check" in runs
    assert any("docker compose" in r and "docker buildx build --check" in r for r in runs)
    gate = ci["sota-quality-and-safety-gate"]
    assert {"change-scope", "formal-and-docs"} <= set(gate["needs"])
    assert any(
        "sync_manifest.py --check" in s.get("run", "") for s in ci["formal-and-docs"]["steps"]
    )


@POSIX
@pytest.mark.parametrize("event", ["pull_request", "merge_group"])
def test_lock_proof_requires_the_event_base_in_checkout(tmp_path: Path, event: str) -> None:
    job = _jobs("ci")["pr-lock-and-compose-proof"]
    (proof,) = [s for s in job["steps"] if "LOCK_PROOF_OK" in s.get("run", "")]
    assert proof["env"]["BASE_SHA"] == "${{ github.event.pull_request.base.sha }}"
    assert proof["env"]["MERGE_GROUP_BASE_SHA"] == "${{ github.event.merge_group.base_sha }}"
    repo = _run(
        "git init -q && git -c user.name=Test -c user.email=test@example.com "
        "commit -qm base --allow-empty && git rev-parse HEAD",
        tmp_path,
    )
    assert repo.returncode == 0, repo.stderr
    present = repo.stdout.strip()
    script = 'uv() { echo "called $*"; }\n' + proof["run"]
    for base in ("", "main", "0" * 40, "a" * 40, present):
        result = _run(
            script,
            tmp_path,
            GITHUB_EVENT_NAME=event,
            BASE_SHA=base if event == "pull_request" else "",
            MERGE_GROUP_BASE_SHA=base if event == "merge_group" else "",
            GITHUB_STEP_SUMMARY=os.devnull,
        )
        if base == present:
            assert result.returncode == 0 and f"python - {base}" in result.stdout
        else:
            assert result.returncode != 0 and "called" not in result.stdout


@POSIX
def test_offline_contracts_install_both_sdks_and_reject_skips(tmp_path: Path) -> None:
    ci = _jobs("ci")
    job = ci["safety-evals-and-containers"]
    assert "safety-evals-and-containers" in ci["sota-quality-and-safety-gate"]["needs"]
    assert "environment" not in job and "secrets." not in json.dumps(job)
    assert job["permissions"] == {"contents": "read"}
    runs = [s["run"] for s in job["steps"] if "run" in s]
    (llm,) = [r for r in runs if "--group off-hot-path-llm" in r]
    (mcp,) = [r for r in runs if "--group readonly-mcp" in r]
    for script in (llm, mcp):
        assert "uv run --frozen --isolated" in script and "--junitxml" in script
    for suite in (
        "edgar_catalyst_workflow",
        "item827_google_meter_and_jobs",
        "item827_edgar_google_sdk",
        "wave24_github_governance",
    ):
        assert f"tests/test_{suite}.py" in llm
    assert "--no-group research" in mcp
    assert "tests/test_mcp_server.py" in mcp and "tests/test_github_review_mcp_controls.py" in mcp
    assert "GITHUB_MCP_SERVER_BIN" in mcp and "releases/download/v2.3.0/" in mcp
    assert "--proto '=https' --proto-redir '=https'" in mcp
    assert "c420926e6a59bf29b18eb80c36f0f48fafb733c3c008bb1d487c294f4d3c6fd7" in mcp
    assert mcp.index("sha256sum -c") < mcp.index("tar -x") < mcp.index("uv run")
    (gate,) = [r for r in runs if "ElementTree" in r]
    for missing in (None, "llm", "mcp", "empty"):
        for name in ("llm", "mcp"):
            skip = "<skipped/>" if missing == name else ""
            case = "" if missing == "empty" else f"<testcase>{skip}</testcase>"
            (tmp_path / f"{name}.xml").write_text(
                f"<testsuites><testsuite>{case}</testsuite></testsuites>"
            )
        result = _run(gate, tmp_path, RUNNER_TEMP=str(tmp_path))
        assert (result.returncode == 0) == (missing is None), result.stderr


def test_only_explicit_protected_gemini_receives_the_google_key() -> None:
    jobs = _jobs("multi-model-sota")
    for name, job in jobs.items():
        if name == "gemini-google-banked":
            assert job["if"] == "inputs.provider == 'google-gemini'"
            assert job["environment"] == "sota-evals"
            assert "secrets.GEMINI_API_KEY" in json.dumps(job)
        else:
            assert job["environment"] == "sota-automation"
            assert "GEMINI_API_KEY" not in json.dumps(job)
        for step in job["steps"]:
            assert not re.search(r"\$\{\{\s*inputs\b", step.get("run", ""))


@POSIX
@pytest.mark.parametrize(
    "job_id",
    ["claude-omniroute-or-anthropic-banked", "codex-omniroute-or-openai", "gemini-omniroute"],
)
def test_actual_remote_route_selection(job_id: str, tmp_path: Path) -> None:
    job = _jobs("multi-model-sota")[job_id]
    (auth,) = [s for s in job["steps"] if s.get("id") == "auth-check"]
    env = {k: v for k, v in auth["env"].items() if "$" not in v}
    output = tmp_path / "output"
    for url in (
        "http://remote.example",
        "https://127.1",
        "https://LOCALHOST.",
        "https://[::ffff:127.0.0.1]",
        "https://user@remote.example",
        "https://%31%32%37.0.0.1",
        "https://remote.example/v1",
    ):
        output.write_text("")
        result = _run(
            auth["run"],
            tmp_path,
            **env,
            OMNIROUTE_BASE_URL=url,
            OMNIROUTE_API_KEY="fixture",
            PROVIDER_CHOICE="all-available",
            MODEL_INPUT="",
            EFFORT_INPUT="xhigh",
            GITHUB_OUTPUT=str(output),
            GITHUB_STEP_SUMMARY=os.devnull,
            ANTHROPIC_API_KEY="",
            OPENAI_API_KEY="",
        )
        assert result.returncode == 0, result.stderr
        enabled = url == "https://remote.example/v1"
        assert f"has_key={str(enabled).lower()}" in output.read_text().splitlines(), url
        assert f"use_omniroute={str(enabled).lower()}" in output.read_text().splitlines()


@POSIX
@pytest.mark.parametrize(
    ("job_id", "provider", "secret", "model", "expected"),
    [
        (
            "claude-omniroute-or-anthropic-banked",
            "anthropic-banked-sota",
            "ANTHROPIC_API_KEY",
            "opus[1m]",
            "claude_args_banked=--model opus[1m] --effort xhigh",
        ),
        (
            "codex-omniroute-or-openai",
            "openai-codex",
            "OPENAI_API_KEY",
            "gpt-6.3-astra",
            "codex_direct_model=gpt-6.3-astra",
        ),
    ],
)
def test_direct_model_override_and_no_fallback_to_plaintext(
    job_id: str, provider: str, secret: str, model: str, expected: str, tmp_path: Path
) -> None:
    job = _jobs("multi-model-sota")[job_id]
    (auth,) = [s for s in job["steps"] if s.get("id") == "auth-check"]
    output = tmp_path / "output"
    for choice, url, override in (
        (provider, "https://remote.example", model),
        ("all-available", "http://remote.example", model),
        (provider, "", "--other-option"),
        (provider, "", "model\nuse_omniroute=true"),
    ):
        output.write_text("")
        result = _run(
            auth["run"],
            tmp_path,
            FAMILY=auth["env"]["FAMILY"],
            PROVIDER_CHOICE=choice,
            OMNIROUTE_BASE_URL=url,
            OMNIROUTE_API_KEY="fixture",
            MODEL_INPUT=override,
            EFFORT_INPUT="xhigh",
            GITHUB_OUTPUT=str(output),
            GITHUB_STEP_SUMMARY=os.devnull,
            **{secret: "fixture"},
        )
        if override == model:
            assert result.returncode == 0, result.stderr
            assert {expected, "has_key=true", "use_omniroute=false"} <= set(
                output.read_text().splitlines()
            )
        else:
            assert result.returncode != 0 and output.read_text() == ""


@POSIX
def test_invalid_gemini_override_reports_error_before_routing(tmp_path: Path) -> None:
    job = _jobs("multi-model-sota")["gemini-omniroute"]
    (auth,) = [s for s in job["steps"] if s.get("id") == "auth-check"]
    output = tmp_path / "output"
    result = _run(
        auth["run"],
        tmp_path,
        FAMILY=auth["env"]["FAMILY"],
        MODEL_INPUT="--invalid",
        EFFORT_INPUT="high",
        GITHUB_OUTPUT=str(output),
    )
    assert result.returncode == 2 and "Invalid model override" in result.stderr
    assert not output.exists()


@POSIX
@pytest.mark.parametrize("status", [202, 422, 503])
def test_oldest_eligible_pr_consumes_one_update_attempt(tmp_path: Path, status: int) -> None:
    job = _jobs("pr-auto-update")["update-behind-prs"]
    prs = [
        {
            "number": n,
            "isDraft": n == 1,
            "isCrossRepository": n == 2,
            "mergeable": "MERGEABLE",
            "mergeStateStatus": "BEHIND",
            "headRefName": f"branch-{n}",
            "headRefOid": str(n) * 40,
        }
        for n in (5, 1, 2, 3)
    ]
    script = r"""
gh() {
  if [[ $1 == pr ]]; then echo "$ROWS"; return; fi
  echo "$*" >> calls
  if [[ $STATUS == 202 ]]; then
    printf 'HTTP/2 202\n\nHTTP/2 503 in body\n'
  else
    printf 'HTTP/2.0 %s\r\n\r\n{"message":"No merge needed"}\n' "$STATUS"
  fi
  [[ $STATUS == 202 ]]
}
""" + job["steps"][-1]["run"]
    result = _run(
        script,
        tmp_path,
        ROWS=json.dumps(prs),
        STATUS=str(status),
        GH_TOKEN="fixture",  # noqa: S106 - local shell function, no network
        REPO="example/test",
        GITHUB_STEP_SUMMARY=os.devnull,
    )
    assert (result.returncode == 0) == (status != 503), result.stderr
    assert (tmp_path / "calls").read_text().splitlines() == [
        "api -i -X PUT repos/example/test/pulls/3/update-branch -f expected_head_sha=" + "3" * 40
    ]


@POSIX
@pytest.mark.parametrize("fail", ["none", "provenance", "sbom"])
def test_draft_checks_attested_artifacts_before_publication(tmp_path: Path, fail: str) -> None:
    draft = _jobs("release")["draft-release"]
    assert draft["permissions"]["attestations"] == "read"
    steps = draft["steps"]
    (verify,) = [s for s in steps if "gh attestation verify" in s.get("run", "")]
    assert steps.index(verify) < next(
        i for i, s in enumerate(steps) if "gh release create" in s.get("run", "")
    )
    assert not {"if", "continue-on-error"} & verify.keys()
    dist = tmp_path / "dist"
    dist.mkdir()
    for asset in ("a.whl", "b.tar.gz", "noesis.sbom.cdx.json"):
        (dist / asset).touch()
    script = r"""
gh() {
  echo "$*" >> calls
  if [[ "$*" == *cyclonedx.org/bom* ]]; then [[ $FAIL != sbom ]]
  else [[ $FAIL != provenance ]]; fi
}
""" + verify["run"]
    result = _run(
        script,
        tmp_path,
        GITHUB_REPOSITORY="example/test",
        GITHUB_SHA="a" * 40,
        GITHUB_REF="refs/tags/v1",
        FAIL=fail,
    )
    assert (result.returncode == 0) == (fail == "none"), result.stderr
    if fail == "none":
        calls = (tmp_path / "calls").read_text().splitlines()
        for call in calls:
            assert "--signer-workflow example/test/.github/workflows/release.yml" in call
            assert "--source-ref refs/tags/v1" in call and "--source-digest " + "a" * 40 in call
        assert sorted((c.split()[2], "cyclonedx.org/bom" in c) for c in calls) == [
            ("dist/a.whl", False),
            ("dist/a.whl", True),
            ("dist/b.tar.gz", False),
            ("dist/b.tar.gz", True),
            ("dist/noesis.sbom.cdx.json", False),
        ]


def test_windows_scanner_verifies_locked_archive_before_extraction() -> None:
    (pin,) = tomllib.loads((ROOT / "mise.lock").read_text())["tools"]["gitleaks"]
    win = pin["platforms.windows-x64"]
    steps = _jobs("windows-hardening-ps-ci")["windows"]["steps"]
    (scan,) = [s["run"] for s in steps if "gitleaks.exe" in s.get("run", "")]
    assert win["url"] in scan and pin["version"] == "8.30.1"
    digest = win["checksum"].removeprefix("sha256:")
    assert scan.index("Get-FileHash") < scan.index(digest) < scan.index("Expand-Archive")
    assert f"gitleaks:v{pin['version']}@sha256:" in (WORKFLOWS / "security.yml").read_text()


def _wsl_path_check() -> str:
    checklist = (ROOT / "scripts/grand_reset/verify_e2e_grand_checklist.sh").read_text()
    return checklist.split("# Verify 0 retired/banned global binaries on PATH.", 1)[1].split(
        "# Zero-secret check:", 1
    )[0]


@POSIX
@pytest.mark.parametrize("tool", ["omp", "omc", "omx", "oh-my-codex", "ruflo", "claude-flow"])
def test_grand_checklist_blocks_legacy_binaries(tmp_path: Path, tool: str) -> None:
    (tmp_path / tool).touch(mode=0o755)
    result = _run(_wsl_path_check(), tmp_path, PATH=str(tmp_path))
    assert result.returncode != 0 and f"WSL PATH: {tool} ->" in result.stderr


@POSIX
def test_grand_checklist_binds_omp_to_active_upstream_without_running_it(tmp_path: Path) -> None:
    manifest = json.loads((ROOT / "LLM_HARNESS_MANIFEST.json").read_text())
    upstream = manifest["upstream_native_hooks"]["omp"]["upstream_package"]
    mise = tmp_path / "mise"
    mise.write_text(
        """#!/bin/sh
case "$*" in
  "which omp --plugin") echo oh-my-pi ;;
  "tool oh-my-pi --backend") echo "$BACKEND" ;;
  "which omp") echo "$PWD/installed/omp" ;;
  *) exit 1 ;;
esac
"""
    )
    mise.chmod(0o755)
    active = tmp_path / "installed/omp"
    active.parent.mkdir()
    active.write_text("#!/bin/sh\necho ran > invoked\n")
    active.chmod(0o755)
    hit = tmp_path / "omp"
    for target in (active, mise):
        hit.symlink_to(target)
        for backend in (f"github:{upstream}", "github:legacy/oh-my-pi"):
            result = _run(_wsl_path_check(), tmp_path, PATH=str(tmp_path), BACKEND=backend)
            assert (result.returncode == 0) == (backend == f"github:{upstream}"), result.stderr
        hit.unlink()
    # A different executable shadowing a valid install must still fail.
    hit.write_text(active.read_text())
    hit.chmod(0o755)
    result = _run(_wsl_path_check(), tmp_path, PATH=str(tmp_path), BACKEND=f"github:{upstream}")
    assert result.returncode != 0 and not (tmp_path / "invoked").exists()


def test_review_checklist_covers_each_regression() -> None:
    review = (ROOT / "REVIEW.md").read_text().split("## Historical Catch Checklist", 1)[1]
    checklist = review.split("\n## ", 1)[0]
    assert (
        "Reviewers MUST explicitly probe these empirically caught regression classes" in checklist
    )
    assert "/code-review" in checklist and "/eval-builder" in checklist
    items = dict(re.findall(r"^(\d+)\. (.+)$", checklist, re.MULTILINE))
    assert list(items) == [str(i) for i in range(1, 12)]
    assert all(":** " in item for item in items.values())
    for number, terms in {
        "6": ("#421", "5-pillar", "11-GICS", "Tab 6", "order_eligible"),
        "7": ("#423", "9-state", "BOATS", "SIP 23x5", "AVWAP", "provenance"),
        "8": (
            "#425",
            "structural disarm",
            "H130",
            "reverse-entry exemption",
            "NY",
            "4s",
            "TTL",
            "re-peg",
        ),
        "9": ("#427", "MAPIE", "skfolio", "arch", "[0,1]", "Decimal", "ROUND_DOWN"),
        "10": (
            "Wave 24",
            "decision lineage",
            "future",
            "cross-job",
            "daily cap",
            "known_at_ns",
            "ranking",
        ),
        "11": (
            "Wave 45",
            "substance",
            "tv_15",
            "tests/test_w61_pine_isticks_guard.py",
            "read_file",
        ),
    }.items():
        for term in terms:
            assert term in items[number], term


def test_risk_digest_is_unchanged() -> None:
    assert hashlib.sha256((ROOT / "src/tier0_sota/risk.py").read_bytes()).hexdigest() == (
        "ad8071dcd4196c4c529c02107114ebfdda6692bc9d7c220031f1b19ea3e4d847"
    )
