"""Validate the checked-out manifest and exercise the stage contract on independent fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from pydantic import ValidationError
from tests import live_launch_flags as llf

from tier0_sota.live.paper_farm import MICRO_LIVE_MAX_QTY


def test_manifest_is_valid_and_matches_the_supervisor_launch_flags() -> None:
    manifest = llf.manifest()
    unit = llf.unit_live_flags(llf.UNIT_PATH.read_text(encoding="utf-8"))
    assert {name: unit[name] for name in manifest.launch_flags} == llf.STAGES[manifest.stage].flags


def test_e2e_cap_matches_micro_path() -> None:
    assert llf.STAGES["E2E"].scanner_entry_max_qty == MICRO_LIVE_MAX_QTY == 1


def manifest_cases() -> Iterator[tuple[llf.Stage, str, bool, dict[str, Any]]]:
    """Each case changes an explicit fixture. Promotion of the checkout cannot change the oracle."""
    for stage in llf.STAGES:
        base = llf.manifest_fixture(stage)
        flags = base["launch_flags"]
        items = base["exit_checklist"]
        for dynamic in ("false", "true"):
            for leverage in ("false", "true"):
                changed = {**flags, llf.DYNAMIC: dynamic, llf.LEVERAGE: leverage}
                accepted = (
                    dynamic == leverage == ("true" if stage == "AUTOMATIC_SIZING" else "false")
                )
                yield (
                    stage,
                    f"dynamic sizing {dynamic}, auto-leverage {leverage}",
                    accepted,
                    {**base, "launch_flags": changed},
                )
        for name in flags:
            yield (
                stage,
                f"missing {name}",
                False,
                {**base, "launch_flags": {k: v for k, v in flags.items() if k != name}},
            )
        for label, change in (
            ("micro off", {llf.MICRO: "false"}),
            ("live execution on", {llf.LIVE: "true"}),
            ("extra launch flag", {"TIER0_LIVE_EXTRA": "false"}),
            ("non-boolean launch flag", {llf.DYNAMIC: "on"}),
        ):
            yield stage, label, False, {**base, "launch_flags": flags | change}
        for quantity in (None, 1, 2):
            yield (
                stage,
                f"scanner cap {quantity if quantity is not None else 'null'}",
                quantity == (1 if stage == "E2E" else None),
                {**base, "scanner_entry_max_qty": quantity},
            )
        yield stage, "extra manifest field", False, {**base, "extra": 1}
        yield (
            stage,
            "extra checklist field",
            False,
            {**base, "exit_checklist": [{**items[0], "extra": 1}, *items[1:]]},
        )
        yield (
            stage,
            "stage changed alone",
            False,
            {**base, "stage": "AUTOMATIC_SIZING" if stage == "E2E" else "E2E"},
        )
        yield (
            stage,
            "summary disagrees with items",
            False,
            {**base, "exit_checklist_passed": not base["exit_checklist_passed"]},
        )
        yield stage, "checklist item removed", False, {**base, "exit_checklist": items[:-1]}
        yield stage, "checklist items reordered", False, {**base, "exit_checklist": items[::-1]}

        # Keep the summary consistent to isolate the evidence validation.
        for label, evidence, accepted in (
            (
                "extra evidence field",
                [{"kind": "test", "ref": "fixture::record", "extra": 1}],
                False,
            ),
            ("passed item without evidence", [], False),
            ("artifact without sha256", [{"kind": "artifact", "ref": "fixture.json"}], False),
            (
                "artifact with malformed sha256",
                [{"kind": "artifact", "ref": "fixture.json", "sha256": "bad"}],
                False,
            ),
            (
                "artifact with sha256",
                [{"kind": "artifact", "ref": "fixture.json", "sha256": "a" * 64}],
                True,
            ),
        ):
            yield (
                stage,
                label,
                accepted,
                {
                    **base,
                    "exit_checklist": [
                        {**items[0], "passed": True, "evidence": evidence},
                        *items[1:],
                    ],
                },
            )
        if stage == "E2E":
            yield (
                stage,
                "all items passed before promotion",
                True,
                {
                    **base,
                    "exit_checklist": llf.manifest_fixture("AUTOMATIC_SIZING")["exit_checklist"],
                    "exit_checklist_passed": True,
                },
            )
        else:
            yield (
                stage,
                "one item pending",
                False,
                {
                    **base,
                    "exit_checklist": [{**items[0], "passed": False, "evidence": []}, *items[1:]],
                    "exit_checklist_passed": False,
                },
            )


@pytest.mark.parametrize(
    ("stage", "mutation", "accepted", "doc"),
    [
        pytest.param(
            *case, id=f"{case[0]}|manifest|{case[1]}|{'accepted' if case[2] else 'rejected'}"
        )
        for case in manifest_cases()
    ],
)
def test_manifest_mutation(
    stage: llf.Stage, mutation: str, accepted: bool, doc: dict[str, Any]
) -> None:
    if not accepted:
        assert doc != llf.manifest_fixture(stage), f"no-op mutation: {mutation}"
    if accepted:
        llf.LiveE2EStageManifest.model_validate(doc)
    else:
        with pytest.raises(ValidationError) as exc:
            llf.LiveE2EStageManifest.model_validate(doc)
        schema_errors = {
            "extra manifest field": (("extra",), "extra_forbidden"),
            "extra checklist field": (("exit_checklist", 0, "extra"), "extra_forbidden"),
            "extra evidence field": (
                ("exit_checklist", 0, "evidence", 0, "extra"),
                "extra_forbidden",
            ),
            "non-boolean launch flag": (("launch_flags", llf.DYNAMIC), "literal_error"),
        }
        if mutation in schema_errors:
            assert [(err["loc"], err["type"]) for err in exc.value.errors()] == [
                schema_errors[mutation]
            ]
