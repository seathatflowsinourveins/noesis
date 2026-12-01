"""Both checked-in launchers and either legal stage use the same launch contract."""

from __future__ import annotations

import textwrap
from collections.abc import Iterator
from decimal import Decimal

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
    assert llf.recipe_live_flags(recipe) == flags
    expected = llf.STAGES[manifest.stage].flags
    assert flags.keys() == expected.keys() | CAPS.keys()
    assert {k: flags[k] for k in expected} == expected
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


def _fixture_launch(stage: llf.Stage) -> str:
    flags = llf.STAGES[stage].flags | CAPS
    words = " ".join(f"{name}={value}" for name, value in flags.items())
    return (
        "exec fnox exec --profile live --no-defaults -- env "
        "-u APCA_API_KEY_ID -u APCA_API_SECRET_KEY "
        f"{words} /venv/bin/python -P -B -m tier0_sota.live.runner --supervise-live"
    )


def _unit(script: str) -> str:
    return (
        "[Service]\nExecStart=:/usr/bin/env bash -lc '" + script.replace("\n", " \\\n    ") + "'\n"
    )


def _recipe(script: str) -> str:
    return "[unix]\nlive-up:\n" + textwrap.indent("#!/usr/bin/env bash\n" + script + "\n", "    ")


@pytest.mark.parametrize("stage", llf.STAGES)
def test_fixture_launchers_match_manifest(stage: llf.Stage) -> None:
    manifest = llf.LiveE2EStageManifest.model_validate(llf.manifest_fixture(stage))
    launch = _fixture_launch(stage)
    assert_launch_contract(manifest, _unit(launch), llf.live_up_unix_body(_recipe(launch)))


def launcher_cases() -> Iterator[tuple[llf.Stage, str, str, bool, str]]:
    for stage in llf.STAGES:
        launch = _fixture_launch(stage)
        flag = llf.DYNAMIC
        value = llf.STAGES[stage].flags[flag]
        word = f"{flag}={value}"
        other = "false" if value == "true" else "true"
        duplicate = f"{flag}={other}"
        for path, wrap in (("unit", _unit), ("recipe", _recipe)):
            for label, script in (
                ("quoted value duplicate", launch.replace(word, f'{word} {flag}="{other}"')),
                ("quoted whole word duplicate", launch.replace(word, f'{word} "{duplicate}"')),
                ("assignment before fnox", launch.replace("exec fnox", f"{duplicate} exec fnox")),
                ("second fnox invocation", launch + ";\nfnox  exec --profile live -- env python"),
                (
                    "broken quote after assignments",
                    launch.replace("/venv/bin/python", '"/venv/bin/python'),
                ),
                (
                    "wrong supervisor module",
                    launch.replace("tier0_sota.live.runner", "another.module"),
                ),
                ("wrong supervisor mode", launch.replace("--supervise-live", "--observe")),
                ("different executable", launch.replace("/venv/bin/python", "echo")),
                (
                    "command separator before interpreter",
                    launch.replace("/venv/bin/python", "; /venv/bin/python"),
                ),
                ("mismatched sizing flag", launch.replace(word, duplicate)),
                ("assignment after launch", launch + ";\n\nexport " + duplicate),
                ("env assignment after launch", launch + ";\nenv -u UNUSED " + duplicate + " true"),
            ):
                assert script != launch, label
                yield stage, path, label, False, wrap(script)
            note = f"# operator note: {duplicate} and fnox exec"
            if path == "unit":
                yield (
                    stage,
                    path,
                    "Environment assignment",
                    False,
                    "[Service]\nEnvironment=" + duplicate + "\n" + wrap(launch),
                )
                yield (
                    stage,
                    path,
                    "ExecStartPost assignment",
                    False,
                    wrap(launch) + f"ExecStartPost=/bin/bash -c 'export {duplicate}'\n",
                )
                yield stage, path, "operator comment", True, note + "\n" + wrap(launch)
            else:
                yield stage, path, "operator comment", True, wrap(launch + " " + note)
                yield stage, path, "blank line before launch", True, wrap("set -eu\n\n" + launch)


@pytest.mark.parametrize(
    ("stage", "path", "mutation", "accepted", "text"),
    [pytest.param(*case, id=f"{case[0]}-{case[1]}-{case[2]}") for case in launcher_cases()],
)
def test_launcher_mutation(
    stage: llf.Stage, path: str, mutation: str, accepted: bool, text: str
) -> None:
    launch = _fixture_launch(stage)
    unit = text if path == "unit" else _unit(launch)
    recipe = text if path == "recipe" else _recipe(launch)
    assert text != (_unit(launch) if path == "unit" else _recipe(launch)), mutation
    manifest = llf.LiveE2EStageManifest.model_validate(llf.manifest_fixture(stage))
    if accepted:
        assert_launch_contract(manifest, unit, llf.live_up_unix_body(recipe))
    else:
        with pytest.raises((AssertionError, ValueError)):
            assert_launch_contract(manifest, unit, llf.live_up_unix_body(recipe))
