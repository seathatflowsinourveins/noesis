"""Read the files_sha256 produced by scripts/live_release.sh from a source tree."""

import hashlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path


def _source_files(path: Path) -> Iterator[Path]:
    mode = path.lstat().st_mode
    if stat.S_ISDIR(mode) and path.name != "__pycache__":
        for child in path.iterdir():
            yield from _source_files(child)
    elif stat.S_ISREG(mode) and not path.name.endswith(".pyc"):
        yield path


def release_code_digest(root: Path | str) -> str:
    """Hash regular files under root/src in the release script's C-locale path order."""
    root = Path(root)
    lines = []
    for path in sorted(_source_files(root / "src"), key=lambda p: os.fsencode(p.as_posix())):
        name = os.fsencode(path.relative_to(root).as_posix())
        if b"\n" in name:
            raise ValueError(f"newline in a release source path: {path!r}")
        with path.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest().encode("ascii")
        # sha256sum prefixes escaped records with a backslash.
        escaped = name.replace(b"\\", b"\\\\").replace(b"\r", b"\\r")
        prefix = b"\\" if escaped != name else b""
        lines.append(prefix + checksum + b"  " + escaped)
    # The shell's printf supplies one final newline even for an empty file list.
    return hashlib.sha256(b"\n".join(lines) + b"\n").hexdigest()
