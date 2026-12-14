from __future__ import annotations

import ast
import contextlib
import os
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from importlib.machinery import all_suffixes
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_RELEASE_SCRIPT = REPO_ROOT / "scripts" / "live_release.sh"
RISK_PY = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
PREVIOUS_RELEASE_NAME = "20260101T000000Z-000000000000"


def _top_level_imports(root: Path) -> set[str]:
    """Include namespace packages, stubs and compiled extensions."""
    names = set()
    for entry in root.iterdir():
        if entry.is_dir():
            if entry.name.isidentifier() and entry.name != "__pycache__":
                names.add(entry.name)
        else:
            for suffix in [*all_suffixes(), ".pyi"]:
                if (
                    entry.name.endswith(suffix)
                    and (name := entry.name.removesuffix(suffix)).isidentifier()
                ):
                    names.add(name)
    return names


def _production_imports(root: Path) -> set[str]:
    # Include the whole venv, including packages imported dynamically by production.
    names = set(sys.stdlib_module_names)
    for path in {
        root,
        root / "src",
        Path(sysconfig.get_path("purelib")),
        Path(sysconfig.get_path("platlib")),
    }:
        names.update(_top_level_imports(path))
    return names


def test_ty_extra_path_cannot_shadow_production_imports() -> None:
    test_names = _top_level_imports(REPO_ROOT / "tests")
    assert {"conftest", "test_multi_runtime_convergence", "test_grand_reset_kit"} <= test_names
    assert not test_names & _production_imports(REPO_ROOT)


def _assert_no_test_only_imports(root: Path) -> None:
    test_only = _top_level_imports(root / "tests") - _production_imports(root)
    for path in (root / "src").rglob("*"):
        if path.suffix not in {".py", ".pyi"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                assert module.partition(".")[0] not in test_only, (
                    f"{path}:{node.lineno} imports test-only module {module}"
                )


def test_ty_src_does_not_rely_on_tests_search_path() -> None:
    _assert_no_test_only_imports(REPO_ROOT)


@pytest.mark.parametrize(
    "statement", ["import os, test_only_fixture as helper", "from test_only_fixture import helper"]
)
def test_ty_rejects_test_only_imports(tmp_path: Path, statement: str) -> None:
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_only_fixture.py").write_text("helper = 1\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "consumer.py").write_text(f"def run():\n    {statement}\n")
    with pytest.raises(
        AssertionError, match="consumer.py:2 imports test-only module test_only_fixture"
    ):
        _assert_no_test_only_imports(tmp_path)


def test_ty_release_pythonpath_resolves_sibling_tests() -> None:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required for the offline release type check")
    if not shutil.which("ty") and not shutil.which("ty", path=sysconfig.get_path("scripts")):
        pytest.skip("ty is missing from the release environment")
    result = subprocess.run(
        [
            uv,
            "run",
            "--no-sync",
            "ty",
            "check",
            "tests/test_gateway_projection.py",
            "tests/test_gateway_response_stage.py",
            "tests/test_multi_runtime_convergence.py",
            "tests/test_grand_reset_kit.py",
        ],
        cwd=REPO_ROOT,
        env={
            **os.environ,
            "PYTHONPATH": os.pathsep.join((str(REPO_ROOT / "src"), str(REPO_ROOT))),
            "TIER0_REPO_ROOT": str(REPO_ROOT),
            "UV_OFFLINE": "1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _make_writable_tree(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        with contextlib.suppress(OSError):
            current.chmod(stat.S_IMODE(current.stat().st_mode) | 0o700)
        for name in filenames:
            target = current / name
            if not target.is_symlink():
                with contextlib.suppress(OSError):
                    target.chmod(stat.S_IMODE(target.stat().st_mode) | 0o600)
        for name in dirnames:
            sub = current / name
            if not sub.is_symlink():
                with contextlib.suppress(OSError):
                    sub.chmod(stat.S_IMODE(sub.stat().st_mode) | 0o700)


def _write_executable(path: Path, body: str) -> None:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)


def _seed_previous_release(releases_root: Path) -> Path:
    releases_root.mkdir(parents=True, exist_ok=True)
    prev = releases_root / PREVIOUS_RELEASE_NAME
    risk_dst = prev / "src" / "tier0_sota" / "risk.py"
    risk_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RISK_PY, risk_dst)

    sha256_bin = shutil.which("sha256sum")
    assert sha256_bin is not None
    hashed = subprocess.run(
        [sha256_bin, "src/tier0_sota/risk.py"],
        cwd=prev,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (prev / "RELEASE_MANIFEST.sha256").write_text(
        f"# tier0-live-release v1\n{hashed}",
        encoding="utf-8",
    )
    risk_dst.chmod(0o444)
    (prev / "RELEASE_MANIFEST.sha256").chmod(0o444)
    risk_dst.parent.chmod(0o555)
    (prev / "src").chmod(0o555)
    prev.chmod(0o555)

    current = releases_root / "current"
    current.symlink_to(PREVIOUS_RELEASE_NAME)
    return prev


def _populate_disposable_repo(repo: Path, *, variant: str = "default") -> None:
    scripts_dir = repo / "scripts"
    scripts_dir.mkdir(parents=True)
    release_script = scripts_dir / "live_release.sh"
    shutil.copyfile(LIVE_RELEASE_SCRIPT, release_script)
    release_script.chmod(0o755)

    src_root = repo / "src" / "tier0_sota"
    nested = src_root / "nested"
    deep = nested / "deep"
    deep.mkdir(parents=True)

    risk_copy = src_root / "risk.py"
    shutil.copyfile(RISK_PY, risk_copy)
    risk_copy.chmod(0o644)

    file_0600 = src_root / "private_0600.py"
    file_0600.write_text(f"VALUE_0600 = {variant!r}\n", encoding="utf-8")
    file_0600.chmod(0o600)

    file_0644 = src_root / "standard_0644.py"
    file_0644.write_text(f"VALUE_0644 = {variant!r}\n", encoding="utf-8")
    file_0644.chmod(0o644)

    file_0755 = nested / "helper_0755.sh"
    file_0755.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    file_0755.chmod(0o755)

    file_nested_0600 = deep / "private_nested_0600.py"
    file_nested_0600.write_text("NESTED_0600 = 3\n", encoding="utf-8")
    file_nested_0600.chmod(0o600)

    tests_dir = repo / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_placeholder.py").write_text(
        "def test_ok() -> None:\n    assert True\n", encoding="utf-8"
    )


def _build_disposable_env(
    tmp_path: Path,
    *,
    fail_at: str = "",
) -> tuple[Path, Path, Path, Path, dict[str, str]]:
    repo = tmp_path / "repo"
    _populate_disposable_repo(repo)

    home = tmp_path / "home"
    releases_root = home / "tier0-live-releases"
    _seed_previous_release(releases_root)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gate_log = tmp_path / "gates.log"
    trace_log = tmp_path / "trace.log"

    real_sha256sum = shutil.which("sha256sum")
    real_mv = shutil.which("mv")
    real_chmod = shutil.which("chmod")
    real_ln = shutil.which("ln")
    real_stat = shutil.which("stat")
    assert all(p is not None for p in (real_sha256sum, real_mv, real_chmod, real_ln, real_stat))

    _write_executable(
        bin_dir / "uv",
        f"""#!/usr/bin/env bash
set -euo pipefail
printf '%s\\n' "$*" >> "{gate_log}"
if [[ "${{TEST_MUTATE_CURRENT_DURING_GATES:-}}" == "1" ]]; then
  rm -f "{releases_root}/current"
  printf 'not-a-symlink\\n' > "{releases_root}/current"
fi
if [[ -n "${{TEST_SYNC_DIR:-}}" && "$*" == *"pytest"* ]]; then
  pub_id="${{TEST_PUBLISHER_ID:-$$}}"
  printf '%s\\n' "$pub_id" > "${{TEST_SYNC_DIR}}/ready.${{pub_id}}"
  for _ in $(seq 1 300); do
    ready_count="$(find "${{TEST_SYNC_DIR}}" -maxdepth 1 -name 'ready.*' | wc -l)"
    if [[ "$ready_count" -ge "${{TEST_SYNC_EXPECTED:-2}}" ]]; then
      break
    fi
    sleep 0.01
  done
fi
exit 0
""",
    )

    _write_executable(
        bin_dir / "sha256sum",
        f"""#!/usr/bin/env bash
set -euo pipefail
for arg in "$@"; do
  if [[ "$arg" == "RELEASE_MANIFEST.sha256" ]]; then
    mode="$({real_stat} -c '%04a' "$PWD")"
    printf 'verify|%s|%s\\n' "$PWD" "$mode" >> "{trace_log}"
    if [[ "${{TEST_FAIL_AT:-}}" == "stage_verify" && "$PWD" == */.staging-* ]]; then
      echo "injected stage_verify failure" >&2
      exit 1
    fi
    if [[ "${{TEST_FAIL_AT:-}}" == "post_chmod_verify" && "$PWD" != */.staging-* ]]; then
      echo "injected post_chmod_verify failure" >&2
      exit 1
    fi
  fi
done
exec "{real_sha256sum}" "$@"
""",
    )

    _write_executable(
        bin_dir / "mv",
        f"""#!/usr/bin/env bash
set -euo pipefail
src=""
dst=""
if [[ "${{1:-}}" == "-T" && "$#" -eq 3 ]]; then
  src="$2"
  dst="$3"
  if [[ -e "$src" || -L "$src" ]]; then
    src_mode="$({real_stat} -c '%04a' "$src")"
  else
    src_mode="missing"
  fi
  printf 'mv|%s|%s|%s\\n' "$src" "$dst" "$src_mode" >> "{trace_log}"
  if [[ "${{TEST_FAIL_AT:-}}" == "switch_mv" && "$dst" == */current ]]; then
    echo "injected switch_mv failure" >&2
    exit 1
  fi
  if [[ "${{TEST_SIGNAL_AT:-}}" == "post_switch" && "$dst" == */current ]]; then
    "{real_mv}" "$@"
    kill -s "${{TEST_SIGNAL_NAME:-TERM}}" "$PPID"
    exit 0
  fi
fi
exec "{real_mv}" "$@"
""",
    )

    _write_executable(
        bin_dir / "chmod",
        f"""#!/usr/bin/env bash
set -euo pipefail
printf 'chmod|%s\\n' "$*" >> "{trace_log}"
if [[ "${{TEST_FAIL_AT:-}}" == "chmod_publish" ]]; then
  if [[ "$*" != *".staging-"* && "$*" != *"u+w"* && "$*" != *"u+rwX"* ]]; then
    echo "injected chmod_publish failure" >&2
    exit 1
  fi
fi
if [[ "${{TEST_FAIL_AT:-}}" == "chmod_root" && "${{1:-}}" == "0555" ]]; then
  echo "injected chmod_root failure" >&2
  exit 1
fi
exec "{real_chmod}" "$@"
""",
    )

    _write_executable(
        bin_dir / "ln",
        f"""#!/usr/bin/env bash
set -euo pipefail
printf 'ln|%s\\n' "$*" >> "{trace_log}"
if [[ "${{TEST_FAIL_AT:-}}" == "switch_ln" && "$*" == *".current-next"* ]]; then
  echo "injected switch_ln failure" >&2
  exit 1
fi
if [[ "${{TEST_SIGNAL_AT:-}}" == "pre_switch" && "$*" == *".current-next"* ]]; then
  "{real_ln}" "$@"
  kill -s "${{TEST_SIGNAL_NAME:-TERM}}" "$PPID"
  exit 0
fi
if [[ -n "${{TEST_SLEEP_AFTER_LN:-}}" && "$*" == *".current-next"* ]]; then
  "{real_ln}" "$@"
  sleep "${{TEST_SLEEP_AFTER_LN}}"
  exit 0
fi
exec "{real_ln}" "$@"
""",
    )

    env = os.environ.copy()
    env["HOME"] = str(home)
    env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
    if fail_at:
        env["TEST_FAIL_AT"] = fail_at
    else:
        env.pop("TEST_FAIL_AT", None)
    for var in (
        "TEST_MUTATE_CURRENT_DURING_GATES",
        "TEST_SIGNAL_AT",
        "TEST_SIGNAL_NAME",
        "TEST_SYNC_DIR",
        "TEST_SYNC_EXPECTED",
        "TEST_PUBLISHER_ID",
        "TEST_SLEEP_AFTER_LN",
    ):
        env.pop(var, None)
    return repo, releases_root, gate_log, trace_log, env


@pytest.fixture
def writable_tmp_path(tmp_path: Path) -> Iterator[Path]:
    try:
        yield tmp_path
    finally:
        _make_writable_tree(tmp_path)


@pytest.mark.parametrize("umask_val", [0o022, 0o077])
def test_live_release_private_0700_staging_then_traversable_0555_mixed_modes(
    writable_tmp_path: Path,
    umask_val: int,
) -> None:
    repo, releases_root, gate_log, trace_log, env = _build_disposable_env(writable_tmp_path)
    bash = shutil.which("bash")
    assert bash is not None

    release_script = repo / "scripts" / "live_release.sh"
    proc = subprocess.run(
        [
            bash,
            "-c",
            f'umask {umask_val:04o}; exec "$1" "$2"',
            "run-live-release",
            str(release_script),
            "tests/test_placeholder.py",
        ],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LIVE_RELEASE_VERIFIED " in proc.stdout
    assert "LIVE_RELEASE_OK " in proc.stdout

    # All 5 gates ran before staging/publish.
    gates = gate_log.read_text(encoding="utf-8").splitlines()
    assert len(gates) == 5
    assert "ruff format --check" in gates[0]
    assert "ruff check ." in gates[1]
    assert "ty check" in gates[2]
    assert "ast-grep scan" in gates[3]
    assert "pytest" in gates[4] and "tests/test_placeholder.py" in gates[4]

    current = releases_root / "current"
    assert current.is_symlink()
    new_name = os.readlink(current)
    assert new_name != PREVIOUS_RELEASE_NAME
    new_release = releases_root / new_name
    assert new_release.is_dir()

    # Trace assertions: private 0700 staging through initial verify and atomic mv,
    # then 0555 sealed root verified after chmod.
    trace_lines = trace_log.read_text(encoding="utf-8").splitlines()
    verify_events = [line.split("|") for line in trace_lines if line.startswith("verify|")]
    assert len(verify_events) == 2, trace_lines
    stage_verify_dir, stage_verify_mode = verify_events[0][1], verify_events[0][2]
    final_verify_dir, final_verify_mode = verify_events[1][1], verify_events[1][2]
    assert "/.staging-" in stage_verify_dir
    assert stage_verify_mode == "0700"
    assert Path(final_verify_dir) == new_release
    assert final_verify_mode == "0555"

    mv_events = [line.split("|") for line in trace_lines if line.startswith("mv|")]
    stage_mv = [e for e in mv_events if "/.staging-" in e[1]]
    assert len(stage_mv) == 1
    assert Path(stage_mv[0][2]) == new_release
    assert stage_mv[0][3] == "0700"

    # Sealed release permissions: traversable 0555 root/subdirs, readable non-writable files,
    # exec bit preserved only for executable input.
    assert stat.S_IMODE(new_release.stat().st_mode) == 0o555
    for subdir in (
        new_release / "src",
        new_release / "src" / "tier0_sota",
        new_release / "src" / "tier0_sota" / "nested",
        new_release / "src" / "tier0_sota" / "nested" / "deep",
    ):
        assert stat.S_IMODE(subdir.stat().st_mode) == 0o555, subdir

    for non_exec in (
        new_release / "RELEASE_MANIFEST.sha256",
        new_release / "src" / "tier0_sota" / "risk.py",
        new_release / "src" / "tier0_sota" / "private_0600.py",
        new_release / "src" / "tier0_sota" / "standard_0644.py",
        new_release / "src" / "tier0_sota" / "nested" / "deep" / "private_nested_0600.py",
    ):
        assert stat.S_IMODE(non_exec.stat().st_mode) == 0o444, non_exec

    exec_file = new_release / "src" / "tier0_sota" / "nested" / "helper_0755.sh"
    assert stat.S_IMODE(exec_file.stat().st_mode) == 0o555

    # No leftover staging or temporary symlink files.
    entries = {p.name for p in releases_root.iterdir()}
    assert entries == {PREVIOUS_RELEASE_NAME, new_name, "current", ".publish.lock"}

    # Standalone --verify passes on the published current symlink.
    verify_proc = subprocess.run(
        [bash, str(release_script), "--verify"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert "LIVE_RELEASE_VERIFIED " in verify_proc.stdout


def test_live_release_clears_inherited_setgid_on_release_root_and_subdirs(
    writable_tmp_path: Path,
) -> None:
    repo, releases_root, _, trace_log, env = _build_disposable_env(writable_tmp_path)
    releases_root.chmod(0o2755)
    bash = shutil.which("bash")
    assert bash is not None

    proc = subprocess.run(
        [bash, str(repo / "scripts" / "live_release.sh"), "tests/test_placeholder.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    new_release = releases_root / os.readlink(releases_root / "current")
    assert stat.S_IMODE(new_release.stat().st_mode) == 0o555
    for dirpath, _, _ in os.walk(new_release):
        assert stat.S_IMODE(Path(dirpath).stat().st_mode) == 0o555, dirpath

    verify_events = [
        line.split("|")
        for line in trace_log.read_text(encoding="utf-8").splitlines()
        if line.startswith("verify|")
    ]
    assert verify_events[0][2] == "0700"
    assert verify_events[1][2] == "0555"


@pytest.mark.parametrize(
    "fail_at",
    [
        "stage_verify",
        "chmod_publish",
        "chmod_root",
        "post_chmod_verify",
        "switch_ln",
        "switch_mv",
    ],
)
def test_live_release_failure_preserves_previous_current_and_cleans_partial(
    writable_tmp_path: Path,
    fail_at: str,
) -> None:
    repo, releases_root, _, trace_log, env = _build_disposable_env(
        writable_tmp_path, fail_at=fail_at
    )
    bash = shutil.which("bash")
    assert bash is not None
    release_script = repo / "scripts" / "live_release.sh"

    proc = subprocess.run(
        [bash, str(release_script), "tests/test_placeholder.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"expected failure at {fail_at}, got rc=0"

    # Confirm the failure actually fired at the targeted phase (not earlier).
    trace_lines = trace_log.read_text(encoding="utf-8").splitlines()
    if fail_at == "stage_verify":
        assert any(line.startswith("verify|") and "/.staging-" in line for line in trace_lines)
        assert not any(line.startswith("mv|") and "/.staging-" in line for line in trace_lines)
    else:
        assert any(line.startswith("mv|") and "/.staging-" in line for line in trace_lines)
    if fail_at == "switch_mv":
        assert any(line.startswith("ln|") and ".current-next" in line for line in trace_lines)

    # Previous current symlink stays intact and still verifies cleanly.
    current = releases_root / "current"
    assert current.is_symlink()
    assert os.readlink(current) == PREVIOUS_RELEASE_NAME

    # No partial staging dir, unverified release dir, or .current-next remains.
    entries = {p.name for p in releases_root.iterdir()}
    assert entries == {PREVIOUS_RELEASE_NAME, "current", ".publish.lock"}

    clean_env = env.copy()
    clean_env.pop("TEST_FAIL_AT", None)
    verify_proc = subprocess.run(
        [bash, str(release_script), "--verify"],
        cwd=repo,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert PREVIOUS_RELEASE_NAME in verify_proc.stdout


def test_live_release_refuses_non_symlink_current_created_during_gates(
    writable_tmp_path: Path,
) -> None:
    repo, releases_root, _, _, env = _build_disposable_env(writable_tmp_path)
    env["TEST_MUTATE_CURRENT_DURING_GATES"] = "1"
    bash = shutil.which("bash")
    assert bash is not None

    proc = subprocess.run(
        [bash, str(repo / "scripts" / "live_release.sh"), "tests/test_placeholder.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    current = releases_root / "current"
    assert not current.is_symlink()
    assert current.read_text(encoding="utf-8") == "not-a-symlink\n"

    entries = {p.name for p in releases_root.iterdir()}
    assert entries == {PREVIOUS_RELEASE_NAME, "current", ".publish.lock"}


def _parse_live_release_ok(stdout: str) -> dict[str, str]:
    matches = [line for line in stdout.splitlines() if line.startswith("LIVE_RELEASE_OK ")]
    assert len(matches) == 1, stdout
    fields: dict[str, str] = {}
    for token in matches[0].split()[1:]:
        key, _, value = token.partition("=")
        fields[key] = value
    return fields


def _assert_no_temp_artifacts(releases_root: Path) -> None:
    names = {p.name for p in releases_root.iterdir()}
    assert not any(
        name.startswith(".staging-") or name.startswith(".current-next") for name in names
    ), sorted(names)


@pytest.mark.parametrize(
    ("signal_name", "expected_rc"),
    [("TERM", 143), ("INT", 130)],
)
@pytest.mark.parametrize("side", ["pre_switch", "post_switch"])
def test_live_release_graceful_signal_around_current_switch(
    writable_tmp_path: Path,
    side: str,
    signal_name: str,
    expected_rc: int,
) -> None:
    repo, releases_root, _, trace_log, env = _build_disposable_env(writable_tmp_path)
    env["TEST_SIGNAL_AT"] = side
    env["TEST_SIGNAL_NAME"] = signal_name
    bash = shutil.which("bash")
    assert bash is not None
    release_script = repo / "scripts" / "live_release.sh"

    proc = subprocess.run(
        [bash, str(release_script), "tests/test_placeholder.py"],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == expected_rc, (
        f"side={side} sig={signal_name} rc={proc.returncode} "
        f"stdout={proc.stdout}\nstderr={proc.stderr}"
    )

    trace_lines = trace_log.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("ln|") and ".current-next" in line for line in trace_lines)
    current = releases_root / "current"
    assert current.is_symlink()
    target_name = os.readlink(current)

    clean_env = env.copy()
    clean_env.pop("TEST_SIGNAL_AT", None)
    clean_env.pop("TEST_SIGNAL_NAME", None)
    verify_proc = subprocess.run(
        [bash, str(release_script), "--verify"],
        cwd=repo,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )

    if side == "pre_switch":
        assert not any(
            line.startswith("mv|") and line.split("|")[2].endswith("/current")
            for line in trace_lines
        )
        assert target_name == PREVIOUS_RELEASE_NAME
        assert verify_proc.returncode == 0, verify_proc.stderr
        assert PREVIOUS_RELEASE_NAME in verify_proc.stdout
        _assert_no_temp_artifacts(releases_root)
        release_dirs = {
            p.name for p in releases_root.iterdir() if p.is_dir() and not p.is_symlink()
        }
        assert release_dirs == {PREVIOUS_RELEASE_NAME}
    else:
        assert any(
            line.startswith("mv|") and line.split("|")[2].endswith("/current")
            for line in trace_lines
        )
        assert target_name != PREVIOUS_RELEASE_NAME
        published = releases_root / target_name
        assert published.is_dir(), f"current -> {target_name} became dangling after {signal_name}"
        assert stat.S_IMODE(published.stat().st_mode) == 0o555
        assert stat.S_IMODE((published / "RELEASE_MANIFEST.sha256").stat().st_mode) == 0o444
        assert verify_proc.returncode == 0, verify_proc.stderr
        assert target_name in verify_proc.stdout
        _assert_no_temp_artifacts(releases_root)
        release_dirs = {
            p.name for p in releases_root.iterdir() if p.is_dir() and not p.is_symlink()
        }
        assert release_dirs == {PREVIOUS_RELEASE_NAME, target_name}


def test_live_release_concurrent_publishers_isolated_and_serialized(
    writable_tmp_path: Path,
) -> None:
    repo_a, releases_root, _, trace_log, base_env = _build_disposable_env(writable_tmp_path)
    repo_b = writable_tmp_path / "repo_b"
    _populate_disposable_repo(repo_b, variant="peer-b")

    sync_dir = writable_tmp_path / "sync"
    sync_dir.mkdir()
    bash = shutil.which("bash")
    assert bash is not None

    env_a = base_env.copy()
    env_a["TEST_SYNC_DIR"] = str(sync_dir)
    env_a["TEST_SYNC_EXPECTED"] = "2"
    env_a["TEST_PUBLISHER_ID"] = "pub_a"
    env_a["TEST_SLEEP_AFTER_LN"] = "0.15"

    env_b = base_env.copy()
    env_b["TEST_SYNC_DIR"] = str(sync_dir)
    env_b["TEST_SYNC_EXPECTED"] = "2"
    env_b["TEST_PUBLISHER_ID"] = "pub_b"

    proc_a = subprocess.Popen(
        [bash, str(repo_a / "scripts" / "live_release.sh"), "tests/test_placeholder.py"],
        cwd=repo_a,
        env=env_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc_b = subprocess.Popen(
        [bash, str(repo_b / "scripts" / "live_release.sh"), "tests/test_placeholder.py"],
        cwd=repo_b,
        env=env_b,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    out_a, err_a = proc_a.communicate(timeout=30)
    out_b, err_b = proc_b.communicate(timeout=30)
    assert proc_a.returncode == 0, f"pub_a failed: stdout={out_a}\nstderr={err_a}"
    assert proc_b.returncode == 0, f"pub_b failed: stdout={out_b}\nstderr={err_b}"

    ok_a = _parse_live_release_ok(out_a)
    ok_b = _parse_live_release_ok(out_b)
    assert ok_a["current"] != ok_b["current"]
    assert ok_a["files_sha256"] != ok_b["files_sha256"]
    assert Path(ok_a["release"]) == releases_root / ok_a["current"]
    assert Path(ok_b["release"]) == releases_root / ok_b["current"]

    # Unique per-invocation temporary symlinks and non-interleaved publication sections.
    trace_lines = trace_log.read_text(encoding="utf-8").splitlines()
    ln_targets = [
        line.split()[-1]
        for line in trace_lines
        if line.startswith("ln|") and ".current-next" in line
    ]
    assert len(ln_targets) == 2, trace_lines
    assert ln_targets[0] != ln_targets[1], f"publishers shared temp symlink: {ln_targets}"
    assert all(
        re.search(r"/\.current-next\.\d+\.[A-Za-z0-9]+$", target) for target in ln_targets
    ), ln_targets

    stage_mvs = [
        idx
        for idx, line in enumerate(trace_lines)
        if line.startswith("mv|") and "/.staging-" in line
    ]
    switch_mvs = [
        idx
        for idx, line in enumerate(trace_lines)
        if line.startswith("mv|") and line.split("|")[2].endswith("/current")
    ]
    assert len(stage_mvs) == 2 and len(switch_mvs) == 2, trace_lines
    assert stage_mvs[0] < switch_mvs[0] < stage_mvs[1] < switch_mvs[1], trace_lines

    # Both releases exist intact and verified; current matches the final committed publisher.
    current = releases_root / "current"
    assert current.is_symlink()
    current_name = os.readlink(current)
    assert current_name in {ok_a["current"], ok_b["current"]}
    final_switch_src = trace_lines[switch_mvs[1]].split("|")[1]
    assert final_switch_src in ln_targets
    ln_by_path = {
        line.split()[-1]: line.split()[-2]
        for line in trace_lines
        if line.startswith("ln|") and ".current-next" in line
    }
    assert ln_by_path[final_switch_src] == current_name
    reported_by_name = {ok_a["current"]: ok_a, ok_b["current"]: ok_b}
    winner_ok = reported_by_name[current_name]
    digest_proc = subprocess.run(
        [
            bash,
            str(repo_a / "scripts" / "live_release.sh"),
            "--print-files-sha256",
            str(releases_root / current_name),
        ],
        cwd=repo_a,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert digest_proc.returncode == 0, digest_proc.stderr
    assert digest_proc.stdout.strip() == winner_ok["files_sha256"]

    for release_name in (ok_a["current"], ok_b["current"]):
        verify_proc = subprocess.run(
            [
                bash,
                str(repo_a / "scripts" / "live_release.sh"),
                "--verify",
                str(releases_root / release_name),
            ],
            cwd=repo_a,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert verify_proc.returncode == 0, verify_proc.stderr
        assert release_name in verify_proc.stdout

    verify_current = subprocess.run(
        [bash, str(repo_a / "scripts" / "live_release.sh"), "--verify"],
        cwd=repo_a,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_current.returncode == 0, verify_current.stderr
    assert current_name in verify_current.stdout
    _assert_no_temp_artifacts(releases_root)


def test_live_release_concurrent_peer_failure_preserves_winner(
    writable_tmp_path: Path,
) -> None:
    repo_a, releases_root, _, _, base_env = _build_disposable_env(writable_tmp_path)
    repo_b = writable_tmp_path / "repo_b"
    _populate_disposable_repo(repo_b, variant="peer-winner")

    sync_dir = writable_tmp_path / "sync"
    sync_dir.mkdir()
    bash = shutil.which("bash")
    assert bash is not None

    env_a = base_env.copy()
    env_a["TEST_SYNC_DIR"] = str(sync_dir)
    env_a["TEST_SYNC_EXPECTED"] = "2"
    env_a["TEST_PUBLISHER_ID"] = "pub_fail"
    env_a["TEST_FAIL_AT"] = "switch_mv"
    env_a["TEST_SLEEP_AFTER_LN"] = "0.10"

    env_b = base_env.copy()
    env_b["TEST_SYNC_DIR"] = str(sync_dir)
    env_b["TEST_SYNC_EXPECTED"] = "2"
    env_b["TEST_PUBLISHER_ID"] = "pub_win"

    proc_a = subprocess.Popen(
        [bash, str(repo_a / "scripts" / "live_release.sh"), "tests/test_placeholder.py"],
        cwd=repo_a,
        env=env_a,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    proc_b = subprocess.Popen(
        [bash, str(repo_b / "scripts" / "live_release.sh"), "tests/test_placeholder.py"],
        cwd=repo_b,
        env=env_b,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    out_a, err_a = proc_a.communicate(timeout=30)
    out_b, err_b = proc_b.communicate(timeout=30)
    assert proc_a.returncode != 0, f"expected pub_fail to fail: stdout={out_a}\nstderr={err_a}"
    assert proc_b.returncode == 0, f"pub_win failed: stdout={out_b}\nstderr={err_b}"

    ok_b = _parse_live_release_ok(out_b)
    current = releases_root / "current"
    assert current.is_symlink()
    assert os.readlink(current) == ok_b["current"]

    verify_current = subprocess.run(
        [bash, str(repo_b / "scripts" / "live_release.sh"), "--verify"],
        cwd=repo_b,
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert verify_current.returncode == 0, verify_current.stderr
    assert ok_b["current"] in verify_current.stdout
    _assert_no_temp_artifacts(releases_root)
    release_dirs = {p.name for p in releases_root.iterdir() if p.is_dir() and not p.is_symlink()}
    assert release_dirs == {PREVIOUS_RELEASE_NAME, ok_b["current"]}
