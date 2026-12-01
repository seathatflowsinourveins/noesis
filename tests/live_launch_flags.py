"""The ADR-0045 stage contract and static readers for the two supervisor launch paths."""

from __future__ import annotations

import json
import re
import shlex
import shutil
import subprocess
import textwrap
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[1]
UNIT_PATH = REPO_ROOT / "docker/systemd/tier0-live-supervisor.service"
JUSTFILE_PATH = REPO_ROOT / "justfile"
MANIFEST_PATH = REPO_ROOT / "LIVE_E2E_STAGE_MANIFEST.json"

Stage = Literal["E2E", "AUTOMATIC_SIZING"]
LIVE = "LIVE_EXECUTION_ENABLED"
MICRO = "TIER0_LIVE_MICRO_1SHARE_ENABLED"
DYNAMIC = "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED"
LEVERAGE = "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED"
CHECKLIST_IDS = ("record", "shared_sizer", "sim_e2e", "protection")


@dataclass(frozen=True)
class StageContract:
    scanner_entry_max_qty: int | None
    sizing: Literal["true", "false"]
    requires_exit_checklist: bool

    @property
    def flags(self) -> dict[str, str]:
        return {LIVE: "false", MICRO: "true", DYNAMIC: self.sizing, LEVERAGE: self.sizing}


STAGES: dict[Stage, StageContract] = {
    "E2E": StageContract(1, "false", False),
    "AUTOMATIC_SIZING": StageContract(None, "true", True),
}


class Evidence(BaseModel):
    """A hand-entered pointer for a later verifier to resolve."""

    model_config = ConfigDict(extra="forbid", strict=True)
    kind: Literal["test", "artifact", "commit", "mlflow_run"]
    ref: str = Field(min_length=3)
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _artifact_needs_digest(self) -> Evidence:
        if self.kind == "artifact" and self.sha256 is None:
            raise ValueError("artifact evidence requires a sha256")
        return self


class ChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: Literal["record", "shared_sizer", "sim_e2e", "protection"]
    requirement: str = Field(min_length=20)
    passed: bool
    evidence: list[Evidence]

    @model_validator(mode="after")
    def _passed_needs_evidence(self) -> ChecklistItem:
        if self.passed and not self.evidence:
            raise ValueError(f"checklist item {self.id!r} passed without evidence")
        return self


class LiveE2EStageManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal["tier0.live_e2e_stage.v1"]
    adr: Literal["ADR-0045"]
    stage: Stage
    scanner_entry_max_qty: int | None
    launch_flags: dict[str, Literal["true", "false"]]
    exit_checklist: list[ChecklistItem]
    exit_checklist_passed: bool

    @model_validator(mode="after")
    def _truth_table(self) -> LiveE2EStageManifest:
        contract = STAGES[self.stage]
        if self.launch_flags != contract.flags:
            raise ValueError(f"launch_flags must match the four governed flags for {self.stage}")
        if self.scanner_entry_max_qty != contract.scanner_entry_max_qty:
            raise ValueError(f"invalid scanner entry quantity for {self.stage}")
        if tuple(item.id for item in self.exit_checklist) != CHECKLIST_IDS:
            raise ValueError(f"exit_checklist ids must be exactly {CHECKLIST_IDS}")
        if self.exit_checklist_passed != all(item.passed for item in self.exit_checklist):
            raise ValueError("exit_checklist_passed must equal the conjunction of the items")
        if contract.requires_exit_checklist and not self.exit_checklist_passed:
            raise ValueError(f"{self.stage} requires the completed exit checklist")
        return self


def manifest() -> LiveE2EStageManifest:
    return LiveE2EStageManifest.model_validate_json(MANIFEST_PATH.read_bytes())


def manifest_fixture(stage: Stage) -> dict[str, Any]:
    """Build a fresh pending E2E or completed promoted document independently of the checkout."""
    contract = STAGES[stage]
    passed = contract.requires_exit_checklist
    return {
        "schema_version": "tier0.live_e2e_stage.v1",
        "adr": "ADR-0045",
        "stage": stage,
        "scanner_entry_max_qty": contract.scanner_entry_max_qty,
        "launch_flags": contract.flags,
        "exit_checklist": [
            {
                "id": item,
                "requirement": f"Fixture requirement for {item}",
                "passed": passed,
                "evidence": [{"kind": "test", "ref": f"fixture::{item}"}] if passed else [],
            }
            for item in CHECKLIST_IDS
        ],
        "exit_checklist_passed": passed,
    }


def _read(argv: list[str], source: str | None = None) -> str:
    result = subprocess.run(
        argv, cwd=REPO_ROOT, input=source, capture_output=True, text=True, check=False, timeout=60
    )
    tool = "bash -n syntax check" if argv[0] == "bash" else argv[0]
    assert result.returncode == 0, f"{tool} failed ({result.returncode}): {result.stderr}"
    return result.stdout


def live_up_unix_body(justfile: str | None = None) -> str:
    """Ask Just for the complete recipe, including statements after unindented blank lines."""
    assert shutil.which("just"), (
        "pinned just is required for launch-flag pins (mise install --locked just)"
    )
    path = str(JUSTFILE_PATH) if justfile is None else "-"
    rendered = _read(["just", "--justfile", path, "--show", "live-up"], justfile)
    header = re.search(r"(?m)^\[unix\]\nlive-up(?: [^:\n]+)?:\n", rendered)
    assert header, "Just did not return the Unix live-up recipe"
    body = textwrap.dedent(rendered[header.end() :])
    assert body.startswith("#!/usr/bin/env bash\n"), "expected live-up to use Bash"
    if "{{ wsl_venv }}" in body:
        dump = json.loads(
            _read(["just", "--justfile", path, "--dump", "--dump-format", "json"], justfile)
        )
        assert dump["assignments"]["wsl_venv"]["value"] == [
            "join",
            ["call", "env", "HOME", ""],
            "noesis/.venv",
        ], "unexpected wsl_venv definition"
    return body


_FNOX = [
    "fnox",
    "exec",
    "--profile",
    "live",
    "--no-defaults",
    "--",
    "env",
    "-u",
    "APCA_API_KEY_ID",
    "-u",
    "APCA_API_SECRET_KEY",
]
_SUPERVISOR = ["-P", "-B", "-m", "tier0_sota.live.runner", "--supervise-live"]
_GOVERNED_NAMES = (LIVE, "TIER0_LIVE_")
_ASSIGNMENT = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.DOTALL)
_STORED_LAUNCH = re.compile(r"tier0_sota\.live\.runner|--supervise-live|\bfnox\s+exec\b")
# The pinned ast-grep Bash grammar supplies actual command boundaries and standalone/export
# assignments on either side of shell operators. Comments are separate nodes.
_SHELL_NODES = """id: command
language: Bash
rule: {kind: command}
---
id: assignment
language: Bash
rule:
  kind: variable_assignment
  not: {inside: {kind: command}}
---
id: heredoc
language: Bash
rule: {kind: heredoc_redirect}
---
id: unquoted-expansion
language: Bash
rule:
  kind: command
  has:
    stopBy: end
    any:
      - {kind: simple_expansion}
      - {kind: expansion}
      - {kind: ansi_c_string}
      - {kind: command_substitution}
      - {kind: process_substitution}
    not: {inside: {kind: string, stopBy: end}}
"""


def _assignments(words: list[str], counts: Counter[str]) -> tuple[dict[str, str], list[str]]:
    flags: dict[str, str] = {}
    for index, word in enumerate(words):
        match = _ASSIGNMENT.fullmatch(word)
        if not match:
            return flags, words[index:]
        name, value = match.groups()
        assert not _STORED_LAUNCH.search(value), "launch marker in assignment value"
        if name == LIVE or name.startswith("TIER0_LIVE_"):
            counts[name] += 1
            flags[name] = value
    return flags, []


def _env_command(argv: list[str], counts: Counter[str]) -> list[str]:
    """Consume the env options used by the launchers, then its assignment operands."""
    while argv[:1] == ["-u"]:
        assert len(argv) >= 2, "missing env -u operand"
        argv = argv[2:]
    if argv[:1] == ["--"]:
        argv = argv[1:]
    assert not argv or not argv[0].startswith("-"), "unexpected env options"
    return _assignments(argv, counts)[1]


def _assert_unrelated(words: list[str]) -> None:
    markers = ("fnox", "tier0_sota.live.runner", "--supervise-live", *_GOVERNED_NAMES)
    assert not any(marker in word for word in words for marker in markers), (
        "unrecognized command mentions a launch or governed assignment"
    )


def _command_launch(words: list[str], counts: Counter[str]) -> dict[str, str] | None:
    _, command = _assignments(words, counts)
    if command[:1] == ["exec"]:
        command = command[1:]
    if command and Path(command[0]).name == "env":
        command = _env_command(command[1:], counts)
    if command:
        # The unit runs its preflight with this literal path under HOME.
        executable = command[0]
        assert Path(executable).name != "eval" and (
            not executable.startswith("$") or executable == "$HOME/noesis/.venv/bin/python"
        ), "indirect shell command"
        assert not any(Path(word).name == "just" for word in command), "nested just invocation"
        command[0] = Path(command[0]).name
    if command[:2] != _FNOX[:2]:
        _assert_unrelated(words)
        return None
    assert command[: len(_FNOX)] == _FNOX, "unexpected fnox exec prefix"
    flags, argv = _assignments(command[len(_FNOX) :], counts)
    assert argv and Path(argv[0]).name == "python", "expected the supervisor Python interpreter"
    assert argv[1 : 1 + len(_SUPERVISOR)] == _SUPERVISOR, "expected the live supervisor command"
    assert argv[1 + len(_SUPERVISOR) :] in ([], ["{{", "args", "}}"]), (
        "unexpected supervisor arguments"
    )
    return flags


def _check_governed_names(raw: str, words: list[str], parsed: Counter[str]) -> None:
    raw_count = sum(raw.count(name) for name in _GOVERNED_NAMES)
    word_count = sum(word.count(name) for word in words for name in _GOVERNED_NAMES)
    assert raw_count == word_count == parsed.total(), "unparsed governed name"


def _shell_launches(body: str, counts: Counter[str]) -> list[dict[str, str]]:
    _read(["bash", "--noprofile", "--norc", "-n"], body)
    nodes = json.loads(
        _read(
            ["ast-grep", "scan", "--inline-rules", _SHELL_NODES, "--stdin", "--json=compact"], body
        )
    )
    assert not any(node["ruleId"] == "heredoc" for node in nodes), "here-document in launcher"
    unquoted_commands = {
        node["range"]["byteOffset"]["start"]
        for node in nodes
        if node["ruleId"] == "unquoted-expansion"
    }
    launches = []
    launch_offsets = set()
    for node in nodes:
        if node["ruleId"] == "unquoted-expansion":
            continue
        raw = node["text"]
        words = shlex.split(raw.replace("\\\n", ""))
        parsed: Counter[str] = Counter()
        if node["ruleId"] == "assignment":
            _assignments(words, parsed)
        elif (flags := _command_launch(words, parsed)) is not None:
            launches.append(flags)
            launch_offsets.add(node["range"]["byteOffset"]["start"])
        _check_governed_names(raw, words, parsed)
        counts.update(parsed)
    assert launch_offsets.isdisjoint(unquoted_commands), "unquoted expansion in launch"
    return launches


def _checked(launches: list[dict[str, str]], counts: Counter[str]) -> dict[str, str]:
    assert len(launches) == 1, "expected exactly one active fnox exec launch"
    flags = launches[0]
    assert counts == Counter(flags.keys()), (
        "live flag assigned outside the launch or more than once"
    )
    return flags


def recipe_live_flags(body: str) -> dict[str, str]:
    counts: Counter[str] = Counter()
    return _checked(_shell_launches(body, counts), counts)


def unit_live_flags(text: str) -> dict[str, str]:
    """Read active [Service] directives only. Never resolve environment files or run a unit."""
    active = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(("#", ";"))
    )
    counts: Counter[str] = Counter()
    launches = []
    starts = 0
    section = ""
    for line in active.replace("\\\n", " ").splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line
        elif section == "[Service]" and line:
            assert "\\" not in line, "systemd escape in active directive"
            key, separator, value = line.partition("=")
            assert separator, "malformed systemd directive"
            key = key.strip()
            if key == "Environment":
                words = shlex.split(value)
                parsed: Counter[str] = Counter()
                _, rest = _assignments(words, parsed)
                assert not rest, "unexpected Environment operand"
                _check_governed_names(value, words, parsed)
                counts.update(parsed)
            elif key.startswith("Exec"):
                argv = shlex.split(value)
                if key == "ExecStart":
                    starts += 1
                    assert argv[:3] == [":/usr/bin/env", "bash", "-lc"] and len(argv) == 4, (
                        "unexpected ExecStart"
                    )
                    launches.extend(_shell_launches(argv[3], counts))
                elif argv:
                    argv[0] = argv[0].lstrip(":-+!@")
                    if Path(argv[0]).name == "env":
                        argv = _env_command(argv[1:], counts)
                    if argv and Path(argv[0]).name in {"bash", "sh"}:
                        assert len(argv) == 3 and argv[1] in {"-c", "-lc"}, "unexpected shell argv"
                        assert not _shell_launches(argv[2], counts), "fnox exec outside ExecStart"
                    else:
                        _assert_unrelated(argv)
    assert starts == 1, "expected exactly one ExecStart"
    return _checked(launches, counts)
