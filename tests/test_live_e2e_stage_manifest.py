"""ADR-0045: the live E2E stage manifest, its exit checklist and the launch flags must agree."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from tests import live_launch_flags as llf

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "LIVE_E2E_STAGE_MANIFEST.json"

CHECKLIST_IDS = ("record", "shared_sizer", "sim_e2e", "protection")
SIZING_FLAGS = (
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED",
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED",
)


class Evidence(BaseModel):
    """One pointer that proves a checklist item: a test, an artefact, a commit or an MLflow run."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["test", "artifact", "commit", "mlflow_run"]
    ref: str = Field(min_length=3)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class ChecklistItem(BaseModel):
    """One exit condition of the live E2E stage."""

    model_config = ConfigDict(extra="forbid")

    id: Literal["record", "shared_sizer", "sim_e2e", "protection"]
    requirement: str = Field(min_length=20)
    passed: bool
    evidence: list[Evidence]

    @model_validator(mode="after")
    def _passed_needs_evidence(self) -> ChecklistItem:
        if self.passed and not self.evidence:
            raise ValueError(f"checklist item {self.id!r} is passed without evidence")
        return self


class LiveE2EStageManifest(BaseModel):
    """tier0.live_e2e_stage.v1: which stage the live lane is in and why it may leave it."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tier0.live_e2e_stage.v1"]
    adr: Literal["ADR-0045"]
    stage: Literal["E2E", "AUTOMATIC_SIZING"]
    scanner_entry_max_qty: int | None
    launch_flags: dict[str, Literal["true", "false"]]
    exit_checklist: list[ChecklistItem]
    exit_checklist_passed: bool

    @model_validator(mode="after")
    def _truth_table(self) -> LiveE2EStageManifest:
        ids = tuple(item.id for item in self.exit_checklist)
        if ids != CHECKLIST_IDS:
            raise ValueError(f"exit_checklist ids must be exactly {CHECKLIST_IDS}, got {ids}")
        all_passed = all(item.passed for item in self.exit_checklist)
        if self.exit_checklist_passed != all_passed:
            raise ValueError("exit_checklist_passed must equal the conjunction of the items")
        if self.launch_flags.get("LIVE_EXECUTION_ENABLED") != "false":
            raise ValueError("LIVE_EXECUTION_ENABLED must stay false in both stages")
        sizing_on = [name for name in SIZING_FLAGS if self.launch_flags.get(name) == "true"]
        if self.stage == "E2E":
            if sizing_on:
                raise ValueError(f"E2E stage forbids sizing flags set to true: {sizing_on}")
            if self.launch_flags.get("TIER0_LIVE_MICRO_1SHARE_ENABLED") != "true":
                raise ValueError("E2E stage requires the 1-share micro path")
            if self.scanner_entry_max_qty != 1:
                raise ValueError("E2E stage pins scanner entries to 1 share")
        else:
            if not all_passed:
                raise ValueError("AUTOMATIC_SIZING requires every exit checklist item to pass")
            if self.scanner_entry_max_qty is not None:
                raise ValueError("AUTOMATIC_SIZING carries no fixed scanner entry quantity")
        for name in SIZING_FLAGS:
            if name not in self.launch_flags:
                raise ValueError(f"launch_flags must state {name}")
        return self


def _load_raw() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _unit_flags() -> dict[str, str]:
    return llf.unit_live_flags()


def test_manifest_is_valid_and_matches_the_supervisor_launch_flags() -> None:
    manifest = LiveE2EStageManifest.model_validate(_load_raw())
    unit_flags = _unit_flags()
    for name, value in manifest.launch_flags.items():
        assert unit_flags.get(name) == value, f"unit sets {name}={unit_flags.get(name)!r}"


def test_sizing_flags_in_the_unit_are_true_only_after_the_checklist_passes() -> None:
    manifest = LiveE2EStageManifest.model_validate(_load_raw())
    unit_flags = _unit_flags()
    sizing_on = [name for name in SIZING_FLAGS if unit_flags.get(name) == "true"]
    if sizing_on:
        assert manifest.stage == "AUTOMATIC_SIZING", f"{sizing_on} true while stage is E2E"
        assert manifest.exit_checklist_passed is True
    else:
        assert manifest.stage == "E2E"


def _all_passed(raw: dict[str, Any]) -> dict[str, Any]:
    doc = copy.deepcopy(raw)
    for item in doc["exit_checklist"]:
        item["passed"] = True
        item["evidence"] = [{"kind": "test", "ref": "tests/test_x.py::test_y", "sha256": None}]
    doc["exit_checklist_passed"] = True
    return doc


def test_truth_table_accepts_only_consistent_states() -> None:
    raw = _load_raw()

    # Ready to leave but not yet left: every item passed, stage and flags still E2E.
    LiveE2EStageManifest.model_validate(_all_passed(raw))

    # Left the stage: every item passed, sizing flags on, no fixed quantity.
    left = _all_passed(raw)
    left["stage"] = "AUTOMATIC_SIZING"
    left["scanner_entry_max_qty"] = None
    for name in SIZING_FLAGS:
        left["launch_flags"][name] = "true"
    LiveE2EStageManifest.model_validate(left)


def _mutations() -> list[tuple[str, Callable[[dict[str, Any]], None]]]:
    def sizing_on_in_e2e(doc: dict[str, Any]) -> None:
        doc["launch_flags"][SIZING_FLAGS[0]] = "true"

    def auto_leverage_on_in_e2e(doc: dict[str, Any]) -> None:
        doc["launch_flags"][SIZING_FLAGS[1]] = "true"

    def automatic_with_failing_item(doc: dict[str, Any]) -> None:
        doc["stage"] = "AUTOMATIC_SIZING"
        doc["scanner_entry_max_qty"] = None

    def passed_without_evidence(doc: dict[str, Any]) -> None:
        doc["exit_checklist"][0]["passed"] = True

    def summary_disagrees_with_items(doc: dict[str, Any]) -> None:
        doc["exit_checklist_passed"] = True

    def item_removed(doc: dict[str, Any]) -> None:
        doc["exit_checklist"].pop()

    def micro_path_off_in_e2e(doc: dict[str, Any]) -> None:
        doc["launch_flags"]["TIER0_LIVE_MICRO_1SHARE_ENABLED"] = "false"

    def live_execution_on(doc: dict[str, Any]) -> None:
        doc["launch_flags"]["LIVE_EXECUTION_ENABLED"] = "true"

    def quantity_above_one_in_e2e(doc: dict[str, Any]) -> None:
        doc["scanner_entry_max_qty"] = 2

    def sizing_flag_missing(doc: dict[str, Any]) -> None:
        del doc["launch_flags"][SIZING_FLAGS[1]]

    return [
        (fn.__name__, fn)
        for fn in (
            sizing_on_in_e2e,
            auto_leverage_on_in_e2e,
            automatic_with_failing_item,
            passed_without_evidence,
            summary_disagrees_with_items,
            item_removed,
            micro_path_off_in_e2e,
            live_execution_on,
            quantity_above_one_in_e2e,
            sizing_flag_missing,
        )
    ]


@pytest.mark.parametrize(("name", "mutate"), _mutations(), ids=[n for n, _ in _mutations()])
def test_truth_table_rejects_inconsistent_states(
    name: str, mutate: Callable[[dict[str, Any]], None]
) -> None:
    assert name
    doc = copy.deepcopy(_load_raw())
    mutate(doc)
    with pytest.raises(ValidationError):
        LiveE2EStageManifest.model_validate(doc)
