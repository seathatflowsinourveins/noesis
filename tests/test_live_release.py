from __future__ import annotations

import contextlib
import os
import shutil
import stat
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_RELEASE_SCRIPT = REPO_ROOT / "scripts" / "live_release.sh"
RISK_PY = REPO_ROOT / "src" / "tier0_sota" / "risk.py"
PREVIOUS_RELEASE_NAME = "20260101T000000Z-000000000000"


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


def _build_disposable_env(
    tmp_path: Path,
    *,
    fail_at: str = "",
) -> tuple[Path, Path, Path, Path, dict[str, str]]:
    repo = tmp_path / "repo"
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
    file_0600.write_text("VALUE_0600 = 1\n", encoding="utf-8")
    file_0600.chmod(0o600)

    file_0644 = src_root / "standard_0644.py"
    file_0644.write_text("VALUE_0644 = 2\n", encoding="utf-8")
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
    env.pop("TEST_MUTATE_CURRENT_DURING_GATES", None)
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
    assert entries == {PREVIOUS_RELEASE_NAME, new_name, "current"}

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
    assert entries == {PREVIOUS_RELEASE_NAME, "current"}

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
    assert entries == {PREVIOUS_RELEASE_NAME, "current"}
