import shutil
import subprocess
from pathlib import Path

import pytest

from tier0_sota.release_digest import release_code_digest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = Path("tests/fixtures/release_digest")
FIXTURE_DIGEST = "c5f334493f9445e32777d9a1a20c4ad21ef40f4316e90a68aebd1e506a76d4e6"


def _shell_digest(root: Path) -> str:
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(
        [bash, "scripts/live_release.sh", "--print-files-sha256", str(root)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""
    return result.stdout


def test_fixture_golden() -> None:
    assert release_code_digest(str(REPO_ROOT / FIXTURE)) == FIXTURE_DIGEST
    assert _shell_digest(FIXTURE) == f"{FIXTURE_DIGEST}\n"


def test_current_tree_equals_release_pipeline() -> None:
    assert _shell_digest(Path(".")) == f"{release_code_digest(REPO_ROOT)}\n"


def test_order_paths_and_pycache_excluded(tmp_path: Path) -> None:
    fixture = REPO_ROOT / FIXTURE
    files = (p for p in fixture.rglob("*") if p.is_file())
    for source in sorted(files, key=Path.as_posix, reverse=True):
        target = tmp_path / source.relative_to(fixture)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    cache = tmp_path / "src/example/__pycache__"
    cache.mkdir()
    (cache / "x.pyc").write_bytes(b"cached")
    (cache / "other.txt").write_bytes(b"cached")
    (tmp_path / "src/loose.pyc").write_bytes(b"cached")
    assert release_code_digest(tmp_path) == FIXTURE_DIGEST
    assert _shell_digest(tmp_path) == f"{FIXTURE_DIGEST}\n"

    original = tmp_path / "src/example/inner/data.txt"
    original.rename(original.with_name("renamed.txt"))
    renamed = release_code_digest(tmp_path)
    assert renamed != FIXTURE_DIGEST
    assert _shell_digest(tmp_path) == f"{renamed}\n"


def test_missing_src_fails_and_empty_src_matches_pipeline(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        release_code_digest(tmp_path)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        _shell_digest(tmp_path)
    assert failure.value.stdout == ""

    (tmp_path / "src").mkdir()
    assert _shell_digest(tmp_path) == f"{release_code_digest(tmp_path)}\n"
