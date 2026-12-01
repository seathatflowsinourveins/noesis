"""Both checked-in launchers and either legal stage use the same launch contract."""

from __future__ import annotations

import subprocess
import textwrap
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
from tests import live_launch_flags as llf

from tier0_sota.live import paper_farm as pf

CAPS = {
    "TIER0_LIVE_MAX_NOTIONAL_PCT": "0.20",
    "TIER0_LIVE_RISK_PER_TRADE_PCT": "0.0050",
    "TIER0_LIVE_MAX_PORTFOLIO_NOTIONAL_PCT": "0.60",
}


def assert_launch_contract(manifest: llf.LiveE2EStageManifest, unit: str, recipe: str) -> None:
    flags = llf.unit_live_flags(unit)
    assert llf.recipe_live_flags(recipe) == flags, "unit and recipe flags disagree"
    expected = llf.STAGES[manifest.stage].flags
    assert flags.keys() == expected.keys() | CAPS.keys()
    assert {k: flags[k] for k in expected} == expected, (
        "launcher flags disagree with manifest stage"
    )
    for name, reader in (
        (llf.MICRO, pf.is_live_micro_1share_enabled),
        (llf.DYNAMIC, pf.is_live_dynamic_confidence_sizing_enabled),
        (llf.LEVERAGE, pf.is_live_auto_leverage_high_confidence_enabled),
    ):
        assert reader(flags) == (expected[name] == "true")
    for name, resolved in zip(CAPS, pf.resolve_live_confidence_bounds(flags), strict=True):
        assert Decimal(0) < Decimal(flags[name]) == resolved <= Decimal(CAPS[name])


def test_launchers_match_manifest() -> None:
    assert_launch_contract(
        llf.manifest(), llf.UNIT_PATH.read_text(encoding="utf-8"), llf.live_up_unix_body()
    )


def test_launch_flag_pins_require_just(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    try:
        with pytest.raises(AssertionError, match="pinned just is required for launch-flag pins"):
            llf.live_up_unix_body()
    except pytest.skip.Exception:
        pytest.fail("The missing Just prerequisite must raise an assertion")


def test_review_missing_just_guard_fails_on_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with (
        patch.object(
            llf, "live_up_unix_body", side_effect=pytest.skip.Exception("Just unavailable")
        ),
        pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as outcome,
    ):
        test_launch_flag_pins_require_just(monkeypatch, tmp_path)
    assert isinstance(outcome.value, pytest.fail.Exception)


def test_launcher_tools_have_a_timeout() -> None:
    with patch("subprocess.run", wraps=subprocess.run) as run:
        llf.recipe_live_flags(_fixture_launch("E2E"))
    assert run.call_args_list
    assert all(call.kwargs.get("timeout") == 60 for call in run.call_args_list)


def _fixture_launch(stage: llf.Stage) -> str:
    flags = llf.STAGES[stage].flags | CAPS
    words = " ".join(f"{name}={value}" for name, value in flags.items())
    return (
        "exec fnox exec --profile live --no-defaults -- env "
        "-u APCA_API_KEY_ID -u APCA_API_SECRET_KEY "
        f"{words} /venv/bin/python -P -B -m tier0_sota.live.runner --supervise-live"
    )


def _unit(script: str) -> str:
    # The outer systemd quotes must preserve the quotes belonging to sh -c.
    quote = '"' if "'" in script else "'"
    body = script.replace("\n", " \\\n    ")
    return f"[Service]\nExecStart=:/usr/bin/env bash -lc {quote}{body}{quote}\n"


def _recipe(script: str) -> str:
    return "[unix]\nlive-up *args:\n" + textwrap.indent(
        "#!/usr/bin/env bash\n" + script + "\n", "    "
    )


def test_review_wsl_venv_definition() -> None:
    launch = _fixture_launch("E2E").replace("/venv/bin/python", '"{{wsl_venv}}/bin/python"')
    recipe = _recipe(launch)
    llf.recipe_live_flags(
        llf.live_up_unix_body('wsl_venv := env("HOME", "") / "noesis/.venv"\n' + recipe)
    )
    with pytest.raises(AssertionError, match="unexpected wsl_venv definition"):
        llf.live_up_unix_body('wsl_venv := "/fixture/other"\n' + recipe)


@pytest.mark.parametrize("stage", llf.STAGES)
def test_fixture_launchers_match_manifest(stage: llf.Stage) -> None:
    manifest = llf.LiveE2EStageManifest.model_validate(llf.manifest_fixture(stage))
    launch = _fixture_launch(stage)
    assert_launch_contract(manifest, _unit(launch), llf.live_up_unix_body(_recipe(launch)))


@pytest.mark.parametrize(
    "stage", llf.STAGES, ids=lambda s: f"{s}|both|launchers from other stage|rejected"
)
def test_launchers_from_other_stage(stage: llf.Stage) -> None:
    manifest = llf.LiveE2EStageManifest.model_validate(llf.manifest_fixture(stage))
    launch = _fixture_launch("AUTOMATIC_SIZING" if stage == "E2E" else "E2E")
    with pytest.raises(AssertionError, match="launcher flags disagree with manifest stage"):
        assert_launch_contract(manifest, _unit(launch), llf.live_up_unix_body(_recipe(launch)))


def launcher_cases() -> Iterator[tuple[llf.Stage, str, str, str | None, str]]:
    for stage in llf.STAGES:
        launch = _fixture_launch(stage)
        flag = llf.DYNAMIC
        value = llf.STAGES[stage].flags[flag]
        word = f"{flag}={value}"
        other = "false" if value == "true" else "true"
        duplicate = f"{flag}={other}"
        for path, wrap in (("unit", _unit), ("recipe", _recipe)):
            outside = "live flag assigned outside the launch or more than once"
            unrecognized = "unrecognized command mentions a launch or governed assignment"
            hidden = "unparsed governed name"
            escape = "systemd escape in active directive"
            expansion = "unquoted expansion in launch"
            # A synthetic flag exercises word recognition without changing any sizing control.
            for label, operand, reason in (
                ("quote-removed name", 'X=${IFS}T""IER0_LIVE_FIXTURE_ONLY=sample', hidden),
                ("split name without expansion", 'X=T""IER0_LIVE_FIXTURE_ONLY=sample', hidden),
                ("unquoted simple expansion", "X=$fixture", expansion),
                ("unquoted parameter expansion", "X=${fixture:-sample}", expansion),
                ("unquoted command substitution", "X=$(true)", expansion),
                ("unquoted process substitution", "X=<(true)", expansion),
                ("ANSI-C word", "X=$'sample'", expansion),
            ):
                yield (
                    stage,
                    path,
                    "review " + label,
                    reason,
                    wrap(launch.replace("/venv", operand + " /venv")),
                )
            for marker in ("fnox exec", "--supervise-live", "tier0_sota.live.runner"):
                for position, script in (
                    ("before", f'fixture="{marker}";\n' + launch),
                    ("after", launch + f';\nexport fixture="{marker}"'),
                ):
                    yield (
                        stage,
                        path,
                        f"review stored {marker} {position}",
                        "launch marker in assignment",
                        wrap(script),
                    )
            for label, command, reason in (
                ("indirect command", "$fixture", "indirect shell command"),
                ("eval", "eval true", "indirect shell command"),
                ("delegated recipe", "just _fixture", "nested just invocation"),
            ):
                source = wrap(command + ";\n" + launch)
                if path == "recipe" and label == "delegated recipe":
                    source += "\n_fixture:\n    @true\n"
                yield stage, path, "review " + label, reason, source
            if path == "unit":
                yield (
                    stage,
                    path,
                    "review escape in ExecStart",
                    escape,
                    wrap(launch.replace("/venv", r"\x54IER0_LIVE_FIXTURE_ONLY=sample /venv")),
                )
                yield (
                    stage,
                    path,
                    "review escape in ExecStartPost",
                    escape,
                    wrap(launch) + r"ExecStartPost=/fixture/f\x6eox" + "\n",
                )
                yield (
                    stage,
                    path,
                    "review escape in Environment",
                    escape,
                    wrap(launch) + r"Environment=FIXTURE=\x41" + "\n",
                )
                for marker in ("fnox exec", "tier0_sota.live.runner", "--supervise-live"):
                    yield (
                        stage,
                        path,
                        "review Environment " + marker,
                        "launch marker in assignment",
                        wrap(launch) + f'Environment=A=1 "FIXTURE={marker}"\n',
                    )
                yield (
                    stage,
                    path,
                    "review Environment hidden name",
                    hidden,
                    wrap(launch) + "Environment=FIXTURE=TIER0_LIVE_FIXTURE_ONLY\n",
                )
            else:
                sized = _fixture_launch("AUTOMATIC_SIZING").replace(
                    "exec fnox", "exec /fixture/uninstalled/fnox"
                )
                yield (
                    stage,
                    path,
                    "review sized launch in heredoc",
                    "here-document in launcher",
                    wrap("bash <<'EOF'\n" + sized + "\nEOF\n" + launch),
                )
            for label, reason, script in (
                (
                    "quoted value duplicate",
                    outside,
                    launch.replace(word, f'{word} {flag}="{other}"'),
                ),
                (
                    "quoted whole word duplicate",
                    outside,
                    launch.replace(word, f'{word} "{duplicate}"'),
                ),
                (
                    "assignment before fnox",
                    outside,
                    launch.replace("exec fnox", f"{duplicate} exec fnox"),
                ),
                (
                    "second fnox invocation",
                    "unexpected fnox exec prefix",
                    launch + ";\nfnox  exec --profile live -- env python",
                ),
                (
                    "broken quote after assignments",
                    "bash -n syntax check failed",
                    launch.replace("/venv/bin/python", '"/venv/bin/python'),
                ),
                (
                    "wrong supervisor module",
                    "expected the live supervisor command",
                    launch.replace("tier0_sota.live.runner", "another.module"),
                ),
                (
                    "wrong supervisor mode",
                    "expected the live supervisor command",
                    launch.replace("--supervise-live", "--observe"),
                ),
                (
                    "different executable",
                    "expected the supervisor Python interpreter",
                    launch.replace("/venv/bin/python", "echo"),
                ),
                (
                    "command separator before interpreter",
                    "expected the supervisor Python interpreter",
                    launch.replace("/venv/bin/python", "; /venv/bin/python"),
                ),
                (
                    "mismatched sizing flag",
                    "unit and recipe flags disagree",
                    launch.replace(word, duplicate),
                ),
                ("assignment after launch", outside, launch + ";\n\nexport " + duplicate),
                (
                    "env assignment after launch",
                    unrecognized,
                    launch + ";\nenv -u UNUSED " + duplicate + " true",
                ),
                (
                    "IFS inside env operand",
                    hidden,
                    launch.replace("/venv", "X=${IFS}" + duplicate + " /venv"),
                ),
                (
                    "IFS through a variable",
                    hidden,
                    "p=${IFS}" + duplicate + ";\n" + launch.replace("/venv", "X=$p /venv"),
                ),
                (
                    "governed name in interpreter variable",
                    hidden,
                    f'p="/fixture/bin/env {duplicate} /venv/bin";\n'
                    + launch.replace("/venv/bin/python", "$p/python"),
                ),
                ("absolute fnox path", None, launch.replace("exec fnox", "exec /fixture/bin/fnox")),
            ):
                assert script != launch, label
                yield stage, path, label, reason, wrap(script)
            for label, operand in (
                ("fnox mention", "/fixture/bin/fnox"),
                ("runner mention", "tier0_sota.live.runner"),
                ("supervise option", "--supervise-live"),
                ("governed assignment", duplicate),
                ("live execution assignment", llf.LIVE + "=false"),
            ):
                yield stage, path, label, unrecognized, wrap(launch + ";\nprintf %s " + operand)
            decoy = launch.removeprefix("exec ").replace(word, duplicate)
            for label, command in (
                ("absolute fnox", "exec /fixture/bin/" + decoy),
                ("nice", "nice " + decoy),
                ("nohup", "nohup " + decoy),
                ("exec -a", "exec -a fixture " + decoy),
                ("command fnox", "command " + decoy),
                ("sh -c", "sh -c '" + decoy + "'"),
            ):
                reason = (
                    "expected exactly one active fnox exec launch"
                    if label == "absolute fnox"
                    else unrecognized
                )
                for position, script in (
                    ("before", command + ";\n" + launch),
                    ("after", launch + ";\n" + command),
                ):
                    yield stage, path, f"{label} decoy {position}", reason, wrap(script)
            note = f"# operator note: {duplicate} and fnox exec"
            if path == "unit":
                yield (
                    stage,
                    path,
                    "Environment assignment",
                    outside,
                    "[Service]\nEnvironment=" + duplicate + "\n" + wrap(launch),
                )
                yield (
                    stage,
                    path,
                    "ExecStartPost assignment",
                    outside,
                    wrap(launch) + f"ExecStartPost=/bin/bash -c 'export {duplicate}'\n",
                )
                yield (
                    stage,
                    path,
                    "systemd space escape in env operand",
                    escape,
                    wrap(launch.replace("/venv", r"X=x\s" + duplicate + " /venv")),
                )
                yield (
                    stage,
                    path,
                    "ExecStartPre shell launch",
                    "fnox exec outside ExecStart",
                    wrap(launch) + f"ExecStartPre=/bin/sh -c '{decoy}'\n",
                )
                yield (
                    stage,
                    path,
                    "ExecStartPost wrapped launch",
                    unrecognized,
                    wrap(launch) + "ExecStartPost=/bin/nice " + decoy + "\n",
                )
                yield stage, path, "operator comment", None, note + "\n" + wrap(launch)
            else:
                yield stage, path, "operator comment", None, wrap(launch + " " + note)
                yield stage, path, "blank line before launch", None, wrap("set -eu\n\n" + launch)
                yield stage, path, "recipe argument interpolation", None, wrap(launch + " {{args}}")


@pytest.mark.parametrize(
    ("stage", "path", "mutation", "reason", "text"),
    [
        pytest.param(
            *case, id=f"{case[0]}|{case[1]}|{case[2]}|{'rejected' if case[3] else 'accepted'}"
        )
        for case in launcher_cases()
    ],
)
def test_launcher_mutation(
    stage: llf.Stage, path: str, mutation: str, reason: str | None, text: str
) -> None:
    launch = _fixture_launch(stage)
    unit = text if path == "unit" else _unit(launch)
    recipe = text if path == "recipe" else _recipe(launch)
    assert text != (_unit(launch) if path == "unit" else _recipe(launch)), mutation
    manifest = llf.LiveE2EStageManifest.model_validate(llf.manifest_fixture(stage))
    body = llf.live_up_unix_body(recipe)
    if reason is None:
        assert_launch_contract(manifest, unit, body)
    else:
        with pytest.raises(AssertionError, match=reason):
            assert_launch_contract(manifest, unit, body)
