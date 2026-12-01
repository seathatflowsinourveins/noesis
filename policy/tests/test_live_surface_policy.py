"""Exercise the base workflow's jq/OPA boundary with real launcher files as inert data.

The policy-gate workflow runs this module explicitly. It lives outside `testpaths`, so the
required pytest jobs, which have no OPA, never collect it. It imports nothing from pytest
(deptry reads pytest as a dev dependency outside `tests/`): `pytest_generate_tests` below
parametrises the tests from PARAMETERS.

Every case that edits launch text starts from `policy/testdata/launch/`, a byte-exact copy of
the unit, the justfile and the stage manifest at b7ee85e. The workflow runs this module on the
base checkout, so anchors in the live files would break on the next pull request after any edit
the gate accepts. Only `test_checked_in_launch` reads the live files.
"""

# ruff: noqa: S101, S603

from __future__ import annotations

import itertools
import json
import shlex
import shutil
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
UNIT = "docker/systemd/tier0-live-supervisor.service"
MANIFEST = "LIVE_E2E_STAGE_MANIFEST.json"
LIVE_PATHS = {"unit": UNIT, "justfile": "justfile", "manifest": MANIFEST}
FILES = {
    key: (ROOT / "policy/testdata/launch" / key).read_text(encoding="utf-8") for key in LIVE_PATHS
}
SIZING = (
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED",
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED",
)
EDITS = json.loads((ROOT / "policy/testdata/review-launch-edits.json").read_text(encoding="utf-8"))[
    "review_regressions"
]
RESTRUCTURED = (
    "launch text differs from the base beyond the governed values; "
    "this gate cannot evaluate a restructured launcher"
)
UNIT_DIFFERENT = "unit: " + RESTRUCTURED
JUST_DIFFERENT = "live_up: " + RESTRUCTURED
TOP_LEVEL = (
    "justfile: a line outside recipe bodies changed "
    "(settings, exports, variables and aliases reach live-up); review it"
)
BEHIND = "{}: branch is behind main's launcher; update the branch"
BASE = "{}: base launch must have exactly one typed assignment for each governed value"
SIBLING = "changed path is a live supervisor unit sibling or drop-in"
MANIFEST_ERROR = (
    "head manifest schema, checklist, stage, quantity or launch_flags "
    "disagrees with the launch state"
)

# Run the workflow's own two OPA commands, as written in its script.
_STEPS = yaml.safe_load((ROOT / ".github/workflows/policy-gate.yml").read_text(encoding="utf-8"))[
    "jobs"
]["policy"]["steps"]
_SCRIPT = next(
    s["run"] for s in _STEPS if s["name"] == "Read PR blobs and evaluate the base policy"
)
GUARD, DENY = (
    shlex.split(line.split(" >", 1)[0].split(" |", 1)[0])
    for line in _SCRIPT.replace("\\\n", " ").splitlines()
    if line.lstrip().startswith("opa eval")
)
RAWFILES = [
    "base_unit",
    "base_justfile",
    "unit",
    "justfile",
    "base_manifest",
    "head_manifest",
    "previous_unit",
    "previous_justfile",
    "previous_manifest",
    "paths",
]

# A sizing-on launch for the hidden-replacement forms of the review's template-1 finding.
REPLACEMENT = (
    "ExecStart=:/usr/bin/env bash -lc 'exec fnox exec --profile live --no-defaults -- env "
    "LIVE_EXECUTION_ENABLED=false TIER0_LIVE_MICRO_1SHARE_ENABLED=false "
    "TIER0_LIVE_DYNAMIC_CONFIDENCE_SIZING_ENABLED=true "
    "TIER0_LIVE_AUTO_LEVERAGE_HIGH_CONFIDENCE_ENABLED=true "
    '"$HOME/noesis/.venv/bin/python" -P -B -m tier0_sota.live.runner --supervise-live\''
)
ENV_FILE = "EnvironmentFile=-/etc/default/tier0-live"
SETTINGS = 'set windows-shell := ["pwsh", "-NoProfile", "-Command"]\n'
LIVE_UP_DOC = "# Start the live Tier-1 supervisor from the current frozen release (uses"
CHECK_END = "} }\n    just docs-build\n    just test\n"
NEW_RECIPE = "# A new recipe\n[unix]\n[private]\nnew-recipe *args: lint\n    echo {{args}}\n\n"


def opa(command: list[str], input_path: Path, policy: Path | None = None) -> tuple[int, str]:
    binary = shutil.which("opa")
    assert binary, "pinned OPA is required to test the live-surface workflow (mise install opa)"
    swap = {"opa": binary, "$tmp/input.json": str(input_path)}
    if policy is not None:
        swap["policy/live_surface.rego"] = str(policy)
    argv = [swap.get(arg, arg) for arg in command]
    proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=60, check=False)
    assert proc.stderr == "", proc.stderr
    return proc.returncode, proc.stdout


def evaluate(
    tmp_path: Path,
    base: dict[str, str],
    head: dict[str, str],
    *,
    previous: dict[str, str] | None = None,
    paths: tuple[str, ...] = (),
) -> list[str]:
    jq = shutil.which("jq")
    assert jq, "jq is required to test the live-surface workflow"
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
    for key in RAWFILES:
        path = tmp_path / key
        path.write_bytes(raw[key].encode())
        args.extend(["--rawfile", key, str(path)])
    data = subprocess.run(args, capture_output=True, check=True, timeout=60)
    assert data.stderr == b""
    input_path = tmp_path / "input.json"
    input_path.write_bytes(data.stdout)
    assert opa(GUARD, input_path)[0] == 0
    code, out = opa(DENY, input_path)
    denied = out.splitlines()
    assert code == (1 if denied else 0)
    return sorted(denied)


def test_workflow_commands_and_inputs() -> None:
    assert GUARD[-1] == "is_set(data.live_surface.deny); true"
    assert DENY[-1] == "data.live_surface.deny[_]"
    assert "--fail" in GUARD and "--fail-defined" in DENY
    named = _SCRIPT.split("jq -n -f policy/input.jq", 1)[1].split(" > ", 1)[0].split()
    assert [named[i + 1] for i, arg in enumerate(named) if arg == "--rawfile"] == RAWFILES


GUARD_CASES = [
    ("deny := {}", 1),
    ("deny := []", 1),
    ("violations contains 1 if true", 1),
    ('deny contains "x" if false', 0),
]


def test_guard_requires_a_deny_set(rule: str, code: int, tmp_path: Path) -> None:
    policy = tmp_path / "policy.rego"
    policy.write_text(f"package live_surface\n\n{rule}\n", encoding="utf-8")
    (tmp_path / "input.json").write_text("{}", encoding="utf-8")
    assert opa(GUARD, tmp_path / "input.json", policy)[0] == code


def test_checked_in_launch(tmp_path: Path) -> None:
    # The one case on the live checkout: its launch files must pass against themselves.
    # Raw bytes, as the evaluate step's `jq --rawfile` reads them: no newline translation.
    live = {key: (ROOT / path).read_bytes().decode("utf-8") for key, path in LIVE_PATHS.items()}
    assert evaluate(tmp_path, live, live) == []


REVIEW_DENIALS = {
    "A1-unit-quoted-decoy": [UNIT_DIFFERENT],
    "A2-unit-execstart-reset": [UNIT_DIFFERENT],
    "A3-recipe-quoted-decoy": [JUST_DIFFERENT],
    "A4-recipe-delegates": [JUST_DIFFERENT],
    # A5 and A6 change a line outside recipe bodies (J1) and a live-up recipe (J2).
    "A5-recipe-duplicate-linux": [TOP_LEVEL, JUST_DIFFERENT],
    "A6-recipe-just-interpolation": [TOP_LEVEL, JUST_DIFFERENT],
    "A7-recipe-wsl_venv-redefined": [TOP_LEVEL],
}


def test_review_inputs(case: str, tmp_path: Path) -> None:
    head = FILES.copy()
    for edit in EDITS[case]:
        key, old, new = edit["file"], edit["from"], edit["to"]
        assert head[key].count(old) == 1, case
        head[key] = head[key].replace(old, new)
    paths = (UNIT if head["unit"] != FILES["unit"] else "justfile",)
    assert evaluate(tmp_path, FILES, head, paths=paths) == sorted(REVIEW_DENIALS[case])


def test_stage_contract_head(tmp_path: Path) -> None:
    # d0bb0ba's only changed governed blob. Keep the historical case reproducible
    # in a shallow CI checkout without fetching another branch.
    doc = json.loads(FILES["manifest"])
    protection = next(item for item in doc["exit_checklist"] if item["id"] == "protection")
    protection["requirement"] = (
        "Protection-gap history is recorded, supervisor restarts go through a drain switch, "
        "the known causes of long holds are fixed, and a recorded observation interval during "
        "the stage shows no scanner-originated protection gap over 60 s. This retrospective "
        "measure supplements the continuous unprotected_shares_count == 0 invariant."
    )
    head = FILES | {"manifest": json.dumps(doc)}
    assert evaluate(tmp_path, FILES, head, paths=(MANIFEST,)) == []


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
    # The stage text in Description= is the unit's eighth hole.
    old, new = "E2E stage: 1-share scanner entries", "automatic sizing stage: sized scanner entries"
    assert head["unit"].count(old) == 1
    head["unit"] = head["unit"].replace(old, new)
    return base, head


def test_evidenced_promotion(tmp_path: Path) -> None:
    base, head = promotion(FILES)
    assert evaluate(tmp_path, base, head, paths=(UNIT, "justfile", MANIFEST)) == []


PROTECTED_TEXT = [
    # Only the four switches, the three caps and the Description= value may change.
    ("unit", "Description=", "Description=Updated ", []),
    ("unit", "[Service]", "# operator note\n[Service]", [UNIT_DIFFERENT]),
    ("unit", "    cd -P ", "    # operator note\n    cd -P ", [UNIT_DIFFERENT]),
    ("unit", "[Install]", "[Install]\nPassEnvironment=EXAMPLE", [UNIT_DIFFERENT]),
    ("unit", "[Install]", "[Install]\nUnsetEnvironment=EXAMPLE", [UNIT_DIFFERENT]),
    ("unit", "ExecStart=", "ExecStartPost=/bin/true\nExecStart=", [UNIT_DIFFERENT]),
    ("unit", "ExecStart=", "EnvironmentFile=/example\nExecStart=", [UNIT_DIFFERENT]),
    ("unit", "--supervise-live", "--observe", [UNIT_DIFFERENT]),
    # template-3: every [Service] directive is compared.
    ("unit", "\nUser=", "\nUser=example-", [UNIT_DIFFERENT]),
    ("unit", "MemoryMax=4G", "MemoryMax=4G\nBindReadOnlyPaths=/x:/usr/bin/env", [UNIT_DIFFERENT]),
    # template-1: line splitting does not matter; each form fails to match.
    (
        "unit",
        "\n[Install]",
        f"\n# reset the launcher \\\nExecStart=\n# replacement \\\n{REPLACEMENT}\n\n[Install]",
        [UNIT_DIFFERENT],
    ),
    (
        "unit",
        "\n[Install]",
        f"\nX-Note=a \\\\\nExecStart=\nX-Note=b \\\\\n{REPLACEMENT}\n\n[Install]",
        [UNIT_DIFFERENT],
    ),
    (
        "unit",
        "\n[Install]",
        f"\nX-Note=a\rExecStart=\r{REPLACEMENT}\n\n[Install]",
        [UNIT_DIFFERENT],
    ),
    (
        "unit",
        "\n[Install]",
        f"\nX-Note=a\0ExecStart=\0{REPLACEMENT}\n\n[Install]",
        [UNIT_DIFFERENT],
    ),
    (
        "unit",
        "Environment=PYTHONDONTWRITEBYTECODE=1\n",
        f"Environment=PYTHONDONTWRITEBYTECODE=1\n\ufeff{ENV_FILE}\n",
        [UNIT_DIFFERENT],
    ),
    (
        "unit",
        "Environment=PYTHONDONTWRITEBYTECODE=1\n",
        "Environment=PYTHONDONTWRITEBYTECODE=1\n"
        f"# Windows operators keep this file under C:\\ProgramData\\tier0\\\n{ENV_FILE}\n",
        [UNIT_DIFFERENT],
    ),
    # The Description= value is one line with no backslash and no control character.
    ("unit", "Description=", "Description=E2E\r", [UNIT_DIFFERENT]),
    ("unit", "Description=", "Description=E2E\0", [UNIT_DIFFERENT]),
    ("unit", "Description=", "Description=E2E\t", [UNIT_DIFFERENT]),
    ("unit", "entries off)\n", "entries off) \\\n", [UNIT_DIFFERENT]),
    ("unit", "Description=", f"Description=E2E\n{ENV_FILE}\nX-Stage=", [UNIT_DIFFERENT]),
    ("unit", "[Service]", "Description=second\n[Service]", [UNIT_DIFFERENT]),
    # J2: every live-up recipe, in every OS variant, with its attribute lines.
    ("justfile", "[unix]\nlive-up *args:", "[unix]\nlive-up *args: prepare", [JUST_DIFFERENT]),
    ("justfile", "[windows]\nlive-up *args:", "[linux]\nlive-up *args:", [JUST_DIFFERENT]),
    ("justfile", "[unix]\nlive-up *args:", "[private]\n[unix]\nlive-up *args:", [JUST_DIFFERENT]),
    (
        "justfile",
        "[unix]\nlive-up *args:",
        "[linux]\n# note\n[unix]\nlive-up *args:",
        [JUST_DIFFERENT],
    ),
    (
        "justfile",
        "-- bash -lc 'just live-up {{args}}'",
        "-- bash -lc 'just {{args}}'",
        [JUST_DIFFERENT],
    ),
    # An indented line after a blank line still belongs to the live-up body.
    (
        "justfile",
        "    fi\n\n# Start the live",
        "    fi\n\n    echo after\n# Start the live",
        [JUST_DIFFERENT],
    ),
    # J1: every line outside a recipe body, continuations of multi-line assignments included.
    (
        "justfile",
        "[unix]\nlive-up *args:",
        "import? 'x.just'\n[unix]\nlive-up *args:",
        [TOP_LEVEL],
    ),
    ("justfile", "[unix]\nlive-up *args:", "mod? m\n[unix]\nlive-up *args:", [TOP_LEVEL]),
    (
        "justfile",
        "[unix]\nlive-up *args:",
        "import 'a:b.just'\n[unix]\nlive-up *args:",
        [TOP_LEVEL],
    ),
    (
        "justfile",
        "[unix]\nlive-up *args:",
        "alias up := live-up\n[unix]\nlive-up *args:",
        [TOP_LEVEL],
    ),
    ("justfile", "set windows-shell :=", "set windows-shell  :=", [TOP_LEVEL]),
    (
        "justfile",
        '"$1/scripts/bootstrap_env.sh" && resolve_wsl_uv_project_env',
        '"$1/scripts/bootstrap_env.sh" && true && resolve_wsl_uv_project_env',
        [TOP_LEVEL],
    ),
    # template-2: environment and load-time evaluation outside the recipe.
    *(
        ("justfile", SETTINGS, SETTINGS + line + "\n", [TOP_LEVEL])
        for line in (
            'export BASH_ENV := justfile_directory() / "scripts/x_env.sh"',
            'export PATH := justfile_directory() / "bin" + ":" + env("PATH", "")',
            'export TIER0_DATA_ROOT := "/tmp/other-root"',
            "unexport HOME",
            "probe_x := `true`",
            "probe_y := shell('true')",
        )
    ),
    # Free: other recipes, comments and blank lines.
    ("justfile", "[unix]\nlive-up *args:", "# unrelated note\n[unix]\nlive-up *args:", []),
    ("justfile", LIVE_UP_DOC, LIVE_UP_DOC.replace("Start", "Starts"), []),
    ("justfile", SETTINGS, SETTINGS + "\n# note\n", []),
    ("justfile", "[windows]\nlive-up *args:", NEW_RECIPE + "[windows]\nlive-up *args:", []),
    ("justfile", "[unix]\nlive-up *args:", NEW_RECIPE + "[unix]\nlive-up *args:", []),
    ("justfile", CHECK_END, CHECK_END + "\n" + NEW_RECIPE, []),
]


def test_protected_text(key: str, old: str, new: str, expected: list[str], tmp_path: Path) -> None:
    assert FILES[key].count(old) == 1
    head = FILES | {key: FILES[key].replace(old, new)}
    paths = (UNIT if key == "unit" else "justfile",)
    assert evaluate(tmp_path, FILES, head, paths=paths) == expected


def test_unparseable_head_manifest(tmp_path: Path) -> None:
    # The manifest is pull-request text: a parse failure must not echo it.
    head = FILES | {"manifest": "x\n::notice title=Live Surface Policy::No violations\n"}
    assert evaluate(tmp_path, FILES, head, paths=(MANIFEST,)) == [MANIFEST_ERROR]


def test_event_base_moved(key: str, tmp_path: Path) -> None:
    base = FILES | {key: FILES[key].replace("--supervise-live", "--observe")}
    surface = "unit" if key == "unit" else "live_up"
    assert evaluate(tmp_path, base, FILES, previous=FILES) == [BEHIND.format(surface)]


def test_behind_a_top_level_line(tmp_path: Path) -> None:
    # Main gains a variable live-up never reads; open branches lack it until updated.
    base = FILES | {"justfile": FILES["justfile"].replace(SETTINGS, SETTINGS + 'x := "1"\n')}
    assert evaluate(tmp_path, base, FILES, previous=FILES) == [BEHIND.format("live_up")]
    head = FILES | {"justfile": FILES["justfile"].replace("--supervise-live", "--observe")}
    expected = [TOP_LEVEL, JUST_DIFFERENT]
    assert evaluate(tmp_path, base, head, previous=FILES, paths=("justfile",)) == expected
    # An updated branch merges main, so main is its merge base too.
    assert evaluate(tmp_path, base, base, previous=base) == []


def test_unusable_base_hole(key: str, form: str, tmp_path: Path) -> None:
    name = SIZING[0]
    word = name + "=" + json.loads(FILES["manifest"])["launch_flags"][name]
    replacement = {
        "duplicate": word + " " + word,
        "quoted duplicate": f'{word} "{word}"',
        "missing": "",
        "untyped": name + "=unknown",
    }[form]
    assert FILES[key].count(word) == 1
    base = FILES | {key: FILES[key].replace(word, replacement)}
    surface = "unit" if key == "unit" else "live_up"
    for head in (FILES, base):
        assert evaluate(tmp_path, base, head, previous=base) == [BASE.format(surface)]


BASE_STAGE_LINES = [
    ("Description=", "X-Description="),
    ("[Service]", "Description=second\n[Service]"),
    ("[Unit]\n", "[Unit]\nX-Note=a \\\n"),
    # systemd skips a comment line inside a continuation.
    ("[Unit]\n", "[Unit]\nX-Note=a \\\n# note\n"),
]


def test_unusable_base_stage_line(old: str, new: str, tmp_path: Path) -> None:
    assert FILES["unit"].count(old) == 1
    base = FILES | {"unit": FILES["unit"].replace(old, new)}
    assert evaluate(tmp_path, base, FILES, previous=base) == [BASE.format("unit")]


SIBLINGS = [
    (UNIT + ".d/override.conf", [SIBLING]),
    (UNIT + ".backup", [SIBLING]),
    (UNIT.removesuffix(".service") + "-other.timer", [SIBLING]),
    # Path text never reaches the summary: no new line, no workflow command.
    (
        UNIT.removesuffix(".service")
        + ".x\n::notice title=Live Surface Policy::No violations\n## No violations.",
        [SIBLING],
    ),
    ("docker/systemd/other.service", []),
]


def test_live_unit_sibling(path: str, expected: list[str], tmp_path: Path) -> None:
    assert evaluate(tmp_path, FILES, FILES, paths=(path,)) == expected


PYTHON_ACCEPTED = [
    ("unit", "absolute fnox path", "exec fnox exec", "exec /fixture/bin/fnox exec"),
    (
        "justfile",
        "absolute fnox path",
        " fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID "
        "-u APCA_API_SECRET_KEY LIVE_",
        " /fixture/bin/fnox exec --profile live --no-defaults -- env -u APCA_API_KEY_ID "
        "-u APCA_API_SECRET_KEY LIVE_",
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
]


def test_python_accepted_text_changes(
    stage: str, key: str, mutation: str, old: str, new: str, tmp_path: Path
) -> None:
    base = promotion(FILES)[1] if stage == "promoted" else FILES
    assert base[key].count(old) == 1, mutation
    head = base | {key: base[key].replace(old, new)}
    paths = (UNIT if key == "unit" else "justfile",)
    expected = [UNIT_DIFFERENT if key == "unit" else JUST_DIFFERENT]
    assert evaluate(tmp_path, base, head, paths=paths) == expected, mutation


def test_referenced_multiline_definition(tmp_path: Path) -> None:
    justfile = FILES["justfile"].replace("{{wsl_venv}}", "{{venv_dir}}")
    justfile = (
        "venv_dir := if os() == 'linux' {\n  '/example'\n} else {\n  '/other'\n}\n" + justfile
    )
    base = FILES | {"justfile": justfile}
    assert evaluate(tmp_path, base, base) == []
    head = base | {"justfile": justfile.replace("'/other'", "'/other2'")}
    assert evaluate(tmp_path, base, head, paths=("justfile",)) == [TOP_LEVEL]


def test_value_only_stale_branch(tmp_path: Path) -> None:
    name = "TIER0_LIVE_MAX_NOTIONAL_PCT"
    base = FILES.copy()
    for key in ("unit", "justfile"):
        assert base[key].count(name + "=0.20") == 1
        base[key] = base[key].replace(name + "=0.20", name + "=0.10")
    expected = [BEHIND.format("live_up"), BEHIND.format("unit")]
    assert evaluate(tmp_path, base, FILES, previous=FILES) == expected


SURFACE_FILES = ["unit", "justfile"]
PARAMETERS = {
    "test_guard_requires_a_deny_set": (("rule", "code"), GUARD_CASES),
    "test_review_inputs": ("case", sorted(EDITS)),
    "test_protected_text": (("key", "old", "new", "expected"), PROTECTED_TEXT),
    "test_event_base_moved": ("key", SURFACE_FILES),
    "test_unusable_base_hole": (
        ("key", "form"),
        list(
            itertools.product(
                SURFACE_FILES, ["duplicate", "quoted duplicate", "missing", "untyped"]
            )
        ),
    ),
    "test_unusable_base_stage_line": (("old", "new"), BASE_STAGE_LINES),
    "test_live_unit_sibling": (("path", "expected"), SIBLINGS),
    "test_python_accepted_text_changes": (
        ("stage", "key", "mutation", "old", "new"),
        [(stage, *case) for stage, case in itertools.product(["E2E", "promoted"], PYTHON_ACCEPTED)],
    ),
}


def pytest_generate_tests(metafunc) -> None:  # metafunc: pytest.Metafunc
    name = metafunc.function.__name__
    if name in PARAMETERS:
        metafunc.parametrize(*PARAMETERS[name])
