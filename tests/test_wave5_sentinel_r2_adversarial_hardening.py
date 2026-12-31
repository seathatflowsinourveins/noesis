"""Wave 5 Sentinel R2 regressions for the surviving counterexamples.

9. Catalyst research: explicit `omniroute-direct` accepting `"omniroute"`/`"changeme"` keys.
10. Lane wiring: `echo test`, unpinned image + `echo` digest, and `LOCKED_UPSTREAM_PINS = {}`.
11. DSPy CLI: Google Hydrogen & Anthropic Sonnet invocations verify requested `--model`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from evals.lane_upstream_wiring.verify_lane_wiring import (
    _verify_promptfoo_workflow_yaml,
    _verify_terminal_manifest_ast_pin,
)

from tier0_sota.catalyst_research import (
    OMNIROUTE_EMERGENCY_FALLBACK_ENV,
    OmniRouteDirectPolicyError,
    resolve_omniroute_direct_config,
    run_catalyst_dspy_reflection,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# --- #9: Explicit omniroute-direct rejects placeholder keys before reachability probe ----------


@pytest.mark.parametrize("placeholder_key", ["omniroute", "changeme", "dummy", "placeholder"])
def test_r2_p1_09_explicit_omniroute_direct_rejects_placeholder_keys(
    placeholder_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit `omniroute-direct` refuses placeholder keys unconditionally before socket probe."""
    env = {OMNIROUTE_EMERGENCY_FALLBACK_ENV: "false"}
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        resolve_omniroute_direct_config(api_key=placeholder_key, env=env)

    probe_called = False

    def _forbid_probe(*_args: Any, **_kwargs: Any) -> bool:
        nonlocal probe_called
        probe_called = True
        return True

    import evals.catalyst_research_eval as cat_eval

    monkeypatch.setattr(cat_eval, "endpoint_reachable", _forbid_probe)
    with pytest.raises(OmniRouteDirectPolicyError, match="placeholder"):
        run_catalyst_dspy_reflection(
            "earnings catalyst",
            offline=False,
            transport_mode="omniroute-direct",
            api_key=placeholder_key,
            env=env,
        )
    assert probe_called is False


# --- #10: Lane wiring rejects echo-wrapped CLI, unpinned image + echo digest, AST overwrite ----


def test_r2_p1_10_lane_wiring_rejects_echo_bypass_unpinned_image_and_ast_overwrite() -> None:
    """Promptfoo YAML check and terminal manifest AST check defeat adversarial spoof payloads."""
    real_wf = (REPO_ROOT / ".github/workflows/t4-promptfoo.yml").read_text(encoding="utf-8")
    assert (
        _verify_promptfoo_workflow_yaml(real_wf, package="promptfoo", pinned_version="0.128.0")
        is True
    )

    # Counterexample A: echo-wrapped `test "$(promptfoo --version)" = "0.128.0"`
    echo_cli_wf = real_wf.replace(
        'test "$(promptfoo --version)" = "0.128.0"',
        'echo test "$(promptfoo --version)" = "0.128.0"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(echo_cli_wf, package="promptfoo", pinned_version="0.128.0")
        is False
    )

    # Counterexample B: unpinned docker image paired with a separate `echo ...@sha256:...`
    digest_ref = (
        "ghcr.io/promptfoo/promptfoo@sha256:"
        "19b002614059f5bac94e987af2ee4b9ae6881b20aa3dd3de71808225a267abe8"
    )
    unpinned_plus_echo_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    container:\n"
        "      image: ghcr.io/promptfoo/promptfoo:latest\n"
        "    steps:\n"
        "      - run: |\n"
        f"          echo {digest_ref}\n"
        '          test "$(promptfoo --version)" = "0.128.0"\n'
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            unpinned_plus_echo_wf, package="promptfoo", pinned_version="0.128.0"
        )
        is False
    )

    unpinned_docker_run_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - run: |\n"
        f"          echo {digest_ref}\n"
        "          docker run --rm ghcr.io/promptfoo/promptfoo:latest /bin/sh -ec '\n"
        '            test "$(promptfoo --version)" = "0.128.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            unpinned_docker_run_wf, package="promptfoo", pinned_version="0.128.0"
        )
        is False
    )

    # Counterexample A2 (R3 P1 #2a): quoted `;` inside echo must not spoof standalone `test`
    quoted_semicolon_echo_wf = real_wf.replace(
        'test "$(promptfoo --version)" = "0.128.0"',
        'echo "skip; test $(promptfoo --version) = 0.128.0 ;"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            quoted_semicolon_echo_wf, package="promptfoo", pinned_version="0.128.0"
        )
        is False
    )

    # Counterexample B2 (R3 P1 #2b): shell override reassigning pinned image variable to `:latest`
    # after echoing its digest MUST fail closed!
    reassigned_image_var_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - env:\n"
        f"          PROMPTFOO_IMAGE: {digest_ref}\n"
        "        run: |\n"
        '          echo "$PROMPTFOO_IMAGE"\n'
        '          PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"\n'
        '          docker run --rm --entrypoint /bin/sh "$PROMPTFOO_IMAGE" -ec \'\n'
        '            test "$(promptfoo --version)" = "0.128.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            reassigned_image_var_wf, package="promptfoo", pinned_version="0.128.0"
        )
        is False
    )

    export_override_wf = reassigned_image_var_wf.replace(
        'PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"',
        'export PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"',
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            export_override_wf, package="promptfoo", pinned_version="0.128.0"
        )
        is False
    )

    # R4 P1 #2a: Trailing comment before variable override MUST preserve newline boundary!
    comment_before_override_wf = (
        "jobs:\n"
        "  spoof:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - env:\n"
        f"          PROMPTFOO_IMAGE: {digest_ref}\n"
        "        run: |\n"
        '          echo "$PROMPTFOO_IMAGE" # log digest\n'
        '          PROMPTFOO_IMAGE="ghcr.io/promptfoo/promptfoo:latest"\n'
        '          docker run --rm --entrypoint /bin/sh "$PROMPTFOO_IMAGE" -ec \'\n'
        '            test "$(promptfoo --version)" = "0.128.0"\n'
        "          '\n"
    )
    assert (
        _verify_promptfoo_workflow_yaml(
            comment_before_override_wf, package="promptfoo", pinned_version="0.128.0"
        )
        is False
    )

    # R4 P1 #2b: Appending `|| true` / `|| :` neutralizes the version check -> MUST fail closed!
    for neutralized_tail in ("|| true", "|| :"):
        neutralized_wf = real_wf.replace(
            'test "$(promptfoo --version)" = "0.128.0"',
            f'test "$(promptfoo --version)" = "0.128.0" {neutralized_tail}',
        )
        assert (
            _verify_promptfoo_workflow_yaml(
                neutralized_wf, package="promptfoo", pinned_version="0.128.0"
            )
            is False
        )

    # Counterexample C: subsequent `LOCKED_UPSTREAM_PINS = {}`, `.clear()`, nested `del`,
    # tuple unpacking, and chained `.get().pop()` MUST all fail closed!
    real_manifest = (REPO_ROOT / "src/tier0_sota/terminal/manifest.py").read_text(encoding="utf-8")
    assert (
        _verify_terminal_manifest_ast_pin(
            real_manifest, package="lightweight-charts", pinned_version="5.3.0"
        )
        is True
    )
    for bad_mutation in (
        "\nLOCKED_UPSTREAM_PINS = {}\n",
        "\nLOCKED_UPSTREAM_PINS.clear()\n",
        '\ndel LOCKED_UPSTREAM_PINS["lightweight-charts"]["version"]\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"]["version"] = "0.0.0"\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"].pop("version")\n',
        '\nLOCKED_UPSTREAM_PINS["lightweight-charts"]["version"], = ("0",)\n',
        '\nLOCKED_UPSTREAM_PINS.get("lightweight-charts").pop("version")\n',
    ):
        assert (
            _verify_terminal_manifest_ast_pin(
                real_manifest + bad_mutation, package="lightweight-charts", pinned_version="5.3.0"
            )
            is False
        )


# --- #11 (P2): DSPy CLI verifies the exact requested --provider / --model ----------------------


@pytest.mark.parametrize(
    ("provider", "model", "expected_direct_model", "expected_api_base"),
    [
        (
            "google",
            "gemini-4-hydrogen",
            "gemini/gemini-4-hydrogen",
            "https://generativelanguage.googleapis.com/v1beta",
        ),
        pytest.param(
            "anthropic",
            "claude-sonnet-5-6",
            "anthropic/claude-sonnet-5-6",
            "https://api.anthropic.com",
            # Keep the ID that .test_durations pins.
            id="anthropic-claude-sonnet-5-5-anthropic/claude-sonnet-5-5-https://api.anthropic.com",
        ),
    ],
)
def test_r2_p2_11_dspy_cli_verifies_requested_provider_and_model(
    provider: str,
    model: str,
    expected_direct_model: str,
    expected_api_base: str,
) -> None:
    """DSPy CLI wires `--provider`/`--model` into verified LM target & API base."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evals/dspy_self_reflect.py"),
            "--provider",
            provider,
            "--model",
            model,
            "--daily-budget-usd",
            "20.00",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["provider"] == provider
    assert payload["model"] == model
    assert payload["direct_model"] == expected_direct_model
    assert payload["direct_api_base"] == expected_api_base
