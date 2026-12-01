"""Exercise the base workflow's jq/OPA boundary with real launcher files as inert data."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNIT = "docker/systemd/tier0-live-supervisor.service"
MANIFEST = "LIVE_E2E_STAGE_MANIFEST.json"
SIZING = (
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED",
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED",
)
EDITS = json.loads((ROOT / "policy/testdata/review-launch-edits.json").read_text())[
    "review_regressions"
]
DIFFERENT = "launch text differs from the base beyond the seven governed values"
BEHIND = "branch is behind main's launcher"


@pytest.fixture
def files() -> dict[str, str]:
    return {
        key: (ROOT / path).read_text()
        for key, path in (("unit", UNIT), ("justfile", "justfile"), ("manifest", MANIFEST))
    }


def evaluate(
    tmp_path: Path,
    base: dict[str, str],
    head: dict[str, str],
    *,
    previous: dict[str, str] | None = None,
    paths: tuple[str, ...] = (),
) -> list[str]:
    jq, opa = shutil.which("jq"), shutil.which("opa")
    assert jq, "jq is required to test the live-surface workflow"
    assert opa, (
        "pinned OPA is required to test the live-surface workflow (mise install --locked opa)"
    )
    ancestor = base if previous is None else previous
    raw = {
        "unit": head["unit"],
        "justfile": head["justfile"],
        "head_manifest": head["manifest"],
        "base_unit": base["unit"],
        "base_justfile": base["justfile"],
        "base_manifest": base["manifest"],
        "previous_unit": ancestor["unit"],
        "previous_justfile": ancestor["justfile"],
        "previous_manifest": ancestor["manifest"],
        "paths": "".join(p + "\0" for p in paths),
    }
    args = [jq, "-n", "-f", str(ROOT / "policy/input.jq")]
    for key, value in raw.items():
        path = tmp_path / key
        path.write_bytes(value.encode())
        args.extend(["--rawfile", key, str(path)])
    data = subprocess.run(args, capture_output=True, check=True, timeout=60).stdout
    result = subprocess.run(
        [
            opa,
            "eval",
            "--strict-builtin-errors",
            "--fail",
            "--format",
            "raw",
            "--data",
            str(ROOT / "policy/live_surface.rego"),
            "--stdin-input",
            "data.live_surface.deny",
        ],
        input=data,
        capture_output=True,
        check=True,
        timeout=60,
    )
    return json.loads(result.stdout)


def test_checked_in_launch(tmp_path: Path, files: dict[str, str]) -> None:
    assert evaluate(tmp_path, files, files) == []


@pytest.mark.parametrize("case", sorted(EDITS))
def test_review_inputs(case: str, tmp_path: Path, files: dict[str, str]) -> None:
    head = files.copy()
    for edit in EDITS[case]:
        key, old, new = edit["file"], edit["from"], edit["to"]
        assert head[key].count(old) == 1, case
        head[key] = head[key].replace(old, new)
    changed = (UNIT,) if head["unit"] != files["unit"] else ("justfile",)
    assert any(DIFFERENT in msg for msg in evaluate(tmp_path, files, head, paths=changed))


def test_stage_contract_head(tmp_path: Path, files: dict[str, str]) -> None:
    # d0bb0ba's only changed governed blob. Keep the historical case reproducible
    # in a shallow CI checkout without fetching another branch.
    doc = json.loads(files["manifest"])
    protection = next(item for item in doc["exit_checklist"] if item["id"] == "protection")
    protection["requirement"] = (
        "Protection-gap history is recorded, supervisor restarts go through a drain switch, "
        "the known causes of long holds are fixed, and a recorded observation interval during "
        "the stage shows no scanner-originated protection gap over 60 s. This retrospective "
        "measure supplements the continuous unprotected_shares_count == 0 invariant."
    )
    head = files | {"manifest": json.dumps(doc)}
    assert evaluate(tmp_path, files, head, paths=(MANIFEST,)) == []


def promotion(files: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    doc = json.loads(files["manifest"])
    for item in doc["exit_checklist"]:
        item.update(passed=True, evidence=[{"kind": "test", "ref": "tests/replay"}])
    doc["exit_checklist_passed"] = True
    base = files | {"manifest": json.dumps(doc)}
    head = base.copy()
    for key in SIZING:
        for surface in ("unit", "justfile"):
            head[surface] = head[surface].replace(key + "=false", key + "=true")
        doc["launch_flags"][key] = "true"
    doc.update(stage="AUTOMATIC_SIZING", scanner_entry_max_qty=None)
    head["manifest"] = json.dumps(doc)
    return base, head


def test_evidenced_promotion(tmp_path: Path, files: dict[str, str]) -> None:
    base, head = promotion(files)
    assert evaluate(tmp_path, base, head, paths=(UNIT, "justfile", MANIFEST)) == []


@pytest.mark.parametrize(
    ("key", "old", "new", "allowed"),
    [
        ("unit", "    cd -P ", "    # operator note\n    cd -P ", False),
        ("unit", "[Install]", "[Install]\nPassEnvironment=EXAMPLE", False),
        ("unit", "[Install]", "[Install]\nUnsetEnvironment=EXAMPLE", False),
        ("unit", "Description=", "Description=Updated ", True),
        ("unit", "[Service]", "# operator note\n[Service]", True),
        ("unit", "ExecStart=", "ExecStartPost=/bin/true\nExecStart=", False),
        ("unit", "ExecStart=", "EnvironmentFile=/example\nExecStart=", False),
        ("unit", "--supervise-live", "--observe", False),
        ("justfile", "[unix]\nlive-up *args:", "[unix]\nlive-up *args: prepare", False),
        ("justfile", "[windows]\nlive-up *args:", "[linux]\nlive-up *args:", False),
        ("justfile", "[unix]\nlive-up *args:", "[private]\n[unix]\nlive-up *args:", False),
        (
            "justfile",
            "[unix]\nlive-up *args:",
            "import? 'example.just'\n[unix]\nlive-up *args:",
            False,
        ),
        ("justfile", "[unix]\nlive-up *args:", "mod? example\n[unix]\nlive-up *args:", False),
        ("justfile", "[unix]\nlive-up *args:", "# unrelated note\n[unix]\nlive-up *args:", True),
        ("justfile", "set windows-shell :=", "set windows-shell  :=", False),
    ],
)
def test_protected_text(
    key: str, old: str, new: str, allowed: bool, tmp_path: Path, files: dict[str, str]
) -> None:
    assert old in files[key]
    head = files | {key: files[key].replace(old, new)}
    denied = evaluate(tmp_path, files, head, paths=(UNIT if key == "unit" else "justfile",))
    assert (denied == []) == allowed


@pytest.mark.parametrize("key", ["unit", "justfile"])
def test_event_base_moved(key: str, tmp_path: Path, files: dict[str, str]) -> None:
    base = files | {key: files[key].replace("--supervise-live", "--observe")}
    assert any(BEHIND in msg for msg in evaluate(tmp_path, base, files, previous=files))


@pytest.mark.parametrize("key", ["unit", "justfile"])
@pytest.mark.parametrize("form", ["duplicate", "quoted duplicate", "missing", "untyped"])
def test_unusable_base_hole(key: str, form: str, tmp_path: Path, files: dict[str, str]) -> None:
    name = SIZING[0]
    word = name + "=" + json.loads(files["manifest"])["launch_flags"][name]
    replacement = {
        "duplicate": word + " " + word,
        "quoted duplicate": f'{word} "{word}"',
        "missing": "",
        "untyped": name + "=unknown",
    }[form]
    assert word in files[key]
    base = files | {key: files[key].replace(word, replacement)}
    for head in (files, base):
        denied = evaluate(tmp_path, base, head, previous=base)
        assert any("base launch must have exactly one typed assignment" in msg for msg in denied)


@pytest.mark.parametrize(
    "path",
    [UNIT + ".d/override.conf", UNIT + ".backup", UNIT.removesuffix(".service") + "-other.timer"],
)
def test_live_unit_sibling(path: str, tmp_path: Path, files: dict[str, str]) -> None:
    assert evaluate(tmp_path, files, files, paths=(path,))


@pytest.mark.parametrize("stage", ["E2E", "promoted"])
@pytest.mark.parametrize(
    ("key", "mutation", "old", "new"),
    [
        ("unit", "absolute fnox path", "exec fnox exec", "exec /fixture/bin/fnox exec"),
        (
            "justfile",
            "absolute fnox path",
            " fnox exec --profile live",
            " /fixture/bin/fnox exec --profile live",
        ),
        (
            "justfile",
            "operator comment",
            "--supervise-live {{args}}",
            "--supervise-live {{args}} # operator note",
        ),
        ("justfile", "blank line before launch", "\n      exec env ", "\n\n      exec env "),
        (
            "justfile",
            "recipe argument interpolation",
            "--supervise-live {{args}}",
            "--supervise-live {{args}} {{args}}",
        ),
    ],
)
def test_python_accepted_text_changes(
    stage: str, key: str, mutation: str, old: str, new: str, tmp_path: Path, files: dict[str, str]
) -> None:
    base = promotion(files)[1] if stage == "promoted" else files
    assert old in base[key], mutation
    head = base | {key: base[key].replace(old, new)}
    messages = evaluate(tmp_path, base, head, paths=(UNIT if key == "unit" else "justfile",))
    assert any(DIFFERENT in msg for msg in messages), mutation


def test_referenced_multiline_definition(tmp_path: Path, files: dict[str, str]) -> None:
    justfile = files["justfile"].replace("{{wsl_venv}}", "{{venv_dir}}")
    justfile = (
        "venv_dir := if os() == 'linux' {\n  '/example'\n} else {\n  '/other'\n}\n" + justfile
    )
    base = files | {"justfile": justfile}
    assert evaluate(tmp_path, base, base) == []
    head = base | {"justfile": justfile.replace("'/other'", "'/other2'")}
    assert any(DIFFERENT in s for s in evaluate(tmp_path, base, head, paths=("justfile",)))


def test_value_only_stale_branch(tmp_path: Path, files: dict[str, str]) -> None:
    name = "TIER0_LIVE_MAX_NOTIONAL_PCT"
    base = files.copy()
    for key in ("unit", "justfile"):
        assert name + "=0.20" in base[key]
        base[key] = base[key].replace(name + "=0.20", name + "=0.10")
    messages = evaluate(tmp_path, base, files, previous=files)
    assert len(messages) == 2 and all(BEHIND in m for m in messages)
