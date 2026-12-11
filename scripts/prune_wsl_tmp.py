#!/usr/bin/env python3
"""Age-prune stale pytest and temp entries under a tmpfs root without touching a live session.

Run by `docker/systemd/tier0-wsl-tmp-prune.service` to keep the WSL `/tmp` tmpfs under 2 GiB.
Standard library only, so the unit can use the system interpreter.

An entry is removed only when all of these hold:
- it is one of the known kinds: a numbered or `garbage-*` directory under `pytest-of-<user>`, or
  a top-level entry whose name matches a prune pattern (Python's default `tmpXXXXXXXX` names and
  this repository's `noesis_promptfoo_*` / `noesis_dbos_*` temp files). Nothing else is listed,
  so agent, daemon and lock directories are never candidates;
- it is owned by the calling user, is not a symlink, and holds no mount point;
- its pytest `.lock` is absent, or names a process that no longer exists;
- nothing inside it changed within `--min-age-minutes`;
- no process has its working directory, root, an open file or a memory mapping inside it.

The last check reads `/proc`. If a process of the calling user cannot be inspected, and it is not
one of the known session helpers (`--ignore-uninspectable-comm`), nothing is pruned and the exit
status is 3: an unknown reader is treated as a reader.

Without `--apply` the run only reports. The report is one JSON line.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPORT_SCHEMA = "tier0.wsl-tmp-prune.v1"
DEFAULT_TARGET_BYTES = 2 * 1024**3
DEFAULT_MIN_AGE_MINUTES = 120.0
PYTEST_LOCK_STALE_SECONDS = 3 * 24 * 3600.0  # pytest's own dead-lock horizon
PYTEST_CHILD_RE = re.compile(r"^(?:pytest-\d+|garbage-[0-9A-Za-z-]+)$")
DEFAULT_TOP_LEVEL_PATTERNS: tuple[str, ...] = (
    r"tmp[a-z0-9_]{8}",
    r"noesis_promptfoo_[0-9a-f]{32}\.json",
    r"noesis_dbos_[A-Za-z0-9_]+",
)
# Session plumbing that the kernel hides from its own uid (the per-user service manager, its PAM
# helper, the SSH session) and that never opens test directories.
DEFAULT_IGNORED_UNINSPECTABLE_COMMS: tuple[str, ...] = (
    "systemd",
    "sshd",
    "sshd-session",
    "(sd-pam)",
    "ssh-agent",
    "gpg-agent",
)
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_UNINSPECTABLE = 3


@dataclass(frozen=True)
class Candidate:
    path: Path
    kind: str  # "pytest" or "temp"


@dataclass
class ProcScan:
    """Paths under the root that some process holds, and same-uid processes we could not read."""

    references: set[str] = field(default_factory=set)
    uninspectable: list[dict[str, object]] = field(default_factory=list)


def _strip_deleted(path: str) -> str:
    return path[: -len(" (deleted)")] if path.endswith(" (deleted)") else path


def _is_within(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent.rstrip(os.sep) + os.sep)


def scan_proc_references(
    proc_root: Path,
    *,
    root: Path,
    uid: int,
    ignored_comms: tuple[str, ...] = DEFAULT_IGNORED_UNINSPECTABLE_COMMS,
) -> ProcScan:
    """Collect every cwd, root, open-file and mapped path under `root` from `proc_root`."""
    scan = ProcScan()
    root_str = str(root)
    try:
        entries = [e for e in os.scandir(proc_root) if e.name.isdigit()]
    except OSError as exc:
        scan.uninspectable.append({"pid": None, "comm": f"<proc unreadable: {exc.strerror}>"})
        return scan

    for entry in entries:
        pid_dir = Path(entry.path)
        try:
            owner = os.stat(pid_dir).st_uid
        except OSError:
            continue  # the process exited while we were listing
        blocked = False

        def _note(raw: str) -> None:
            target = _strip_deleted(raw)
            if _is_within(target, root_str):
                scan.references.add(target)

        for link in ("cwd", "root"):
            try:
                _note(os.readlink(pid_dir / link))
            except FileNotFoundError:
                continue
            except OSError:
                blocked = True
        try:
            fd_names = os.listdir(pid_dir / "fd")
        except FileNotFoundError:
            fd_names = []
        except OSError:
            fd_names = []
            blocked = True
        for fd_name in fd_names:
            try:
                _note(os.readlink(pid_dir / "fd" / fd_name))
            except OSError:
                continue  # the descriptor closed between listing and reading
        try:
            with open(pid_dir / "maps", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    parts = line.rstrip("\n").split(None, 5)
                    if len(parts) == 6 and parts[5].startswith(os.sep):
                        _note(parts[5])
        except FileNotFoundError:
            pass
        except OSError:
            blocked = True

        if blocked and owner == uid:
            try:
                comm = (pid_dir / "comm").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                comm = "<unknown>"
            if comm not in ignored_comms:
                scan.uninspectable.append({"pid": int(entry.name), "comm": comm})
    return scan


def read_mount_points(proc_root: Path) -> list[str] | None:
    """Return every mount point from `self/mountinfo`, or None when it cannot be read."""
    try:
        text = (proc_root / "self" / "mountinfo").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    points: list[str] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 5:
            # mountinfo escapes space, tab, newline and backslash as three-digit octal.
            points.append(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4]))
    return points


def collect_candidates(
    root: Path, *, user: str, top_level_patterns: tuple[str, ...]
) -> list[Candidate]:
    """List prunable entries by name only; every safety check comes later."""
    compiled = [re.compile(p) for p in top_level_patterns]
    found: list[Candidate] = []
    pytest_base = root / f"pytest-of-{user}"
    if pytest_base.is_dir() and not pytest_base.is_symlink():
        for child in sorted(os.scandir(pytest_base), key=lambda e: e.name):
            if child.is_dir(follow_symlinks=False) and PYTEST_CHILD_RE.fullmatch(child.name):
                found.append(Candidate(Path(child.path), "pytest"))
    for child in sorted(os.scandir(root), key=lambda e: e.name):
        if child.is_symlink():
            continue
        if any(rx.fullmatch(child.name) for rx in compiled):
            found.append(Candidate(Path(child.path), "temp"))
    return found


def newest_change(path: Path) -> float:
    """Latest mtime of the entry or anything inside it (symlinks are not followed)."""
    newest = os.lstat(path).st_mtime
    if not stat.S_ISDIR(os.lstat(path).st_mode):
        return newest
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            children = list(os.scandir(current))
        except OSError:
            continue
        for child in children:
            try:
                info = child.stat(follow_symlinks=False)
            except OSError:
                continue
            newest = max(newest, info.st_mtime)
            if stat.S_ISDIR(info.st_mode):
                stack.append(Path(child.path))
    return newest


def lock_is_held(candidate: Path, *, proc_root: Path, now: float) -> bool:
    """True while a pytest lock for the directory names a live process (or cannot be judged)."""
    for lock in (candidate / ".lock", candidate.with_name(candidate.name + ".lock")):
        try:
            info = os.lstat(lock)
        except OSError:
            continue
        try:
            pid = int(lock.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            # An unreadable lock is a held lock until pytest itself would call it dead.
            if now - info.st_mtime < PYTEST_LOCK_STALE_SECONDS:
                return True
            continue
        if (proc_root / str(pid)).exists():
            return True
    return False


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        # pytest leaves some directories read-only; make each one writable before removal.
        for current, dirs, _files in os.walk(path):
            for name in [*dirs, "."]:
                target = os.path.join(current, name)
                try:
                    os.chmod(target, stat.S_IMODE(os.lstat(target).st_mode) | stat.S_IRWXU)
                except OSError:
                    continue
        shutil.rmtree(path)
    else:
        path.unlink()


def prune(
    root: Path,
    *,
    proc_root: Path = Path("/proc"),
    user: str | None = None,
    uid: int | None = None,
    min_age_seconds: float = DEFAULT_MIN_AGE_MINUTES * 60.0,
    target_bytes: int = DEFAULT_TARGET_BYTES,
    top_level_patterns: tuple[str, ...] = DEFAULT_TOP_LEVEL_PATTERNS,
    ignored_comms: tuple[str, ...] = DEFAULT_IGNORED_UNINSPECTABLE_COMMS,
    apply: bool = False,
    now: float | None = None,
) -> dict[str, object]:
    """Evaluate every candidate under `root` and, with `apply`, remove the stale unused ones."""
    root = Path(os.path.realpath(root))
    home = Path(os.path.realpath(Path.home()))
    if not root.is_dir() or root == Path(root.anchor) or root == home or root in home.parents:
        raise ValueError(f"refusing to prune root {str(root)!r}")
    resolved_user = user if user is not None else getpass.getuser()
    resolved_uid = os.getuid() if uid is None else uid
    clock = time.time() if now is None else now
    root_dev = os.lstat(root).st_dev

    used_before = shutil.disk_usage(root).used
    scan = scan_proc_references(proc_root, root=root, uid=resolved_uid, ignored_comms=ignored_comms)
    mount_points = read_mount_points(proc_root)
    candidates = collect_candidates(root, user=resolved_user, top_level_patterns=top_level_patterns)

    skipped: dict[str, int] = {}
    pruned: list[str] = []
    eligible: list[str] = []
    errors: list[str] = []

    def _skip(reason: str) -> None:
        skipped[reason] = skipped.get(reason, 0) + 1

    safe_to_prune = not scan.uninspectable and mount_points is not None
    for cand in candidates:
        path_str = str(cand.path)
        rel = os.path.relpath(path_str, root)
        try:
            info = os.lstat(cand.path)
        except OSError:
            _skip("vanished")
            continue
        if info.st_uid != resolved_uid:
            _skip("not_owned")
        elif info.st_dev != root_dev:
            _skip("other_filesystem")
        elif mount_points is not None and any(_is_within(mp, path_str) for mp in mount_points):
            _skip("contains_mount")
        elif cand.kind == "pytest" and lock_is_held(cand.path, proc_root=proc_root, now=clock):
            _skip("lock_held")
        elif clock - newest_change(cand.path) < min_age_seconds:
            _skip("too_recent")
        elif any(_is_within(ref, path_str) for ref in scan.references):
            _skip("open_reference")
        elif not safe_to_prune:
            _skip("unsafe_to_evaluate")
        else:
            eligible.append(rel)
            if apply:
                try:
                    _remove(cand.path)
                except OSError as exc:
                    errors.append(f"{rel}: {exc.strerror or type(exc).__name__}")
                    continue
                pruned.append(rel)

    used_after = shutil.disk_usage(root).used
    if scan.uninspectable:
        status = "blocked_uninspectable_process"
    elif mount_points is None:
        status = "blocked_mountinfo_unreadable"
    elif used_after > target_bytes:
        status = "warn_above_target"
    else:
        status = "ok"
    return {
        "schema_version": REPORT_SCHEMA,
        "root": str(root),
        "apply": apply,
        "min_age_minutes": min_age_seconds / 60.0,
        "target_bytes": target_bytes,
        "used_bytes_before": used_before,
        "used_bytes_after": used_after,
        "status": status,
        "candidates": len(candidates),
        "eligible": eligible,
        "pruned": pruned,
        "skipped": dict(sorted(skipped.items())),
        "uninspectable_processes": scan.uninspectable,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--root", type=Path, default=Path("/tmp"))  # noqa: S108
    parser.add_argument("--proc-root", type=Path, default=Path("/proc"))
    parser.add_argument("--min-age-minutes", type=float, default=DEFAULT_MIN_AGE_MINUTES)
    parser.add_argument("--target-bytes", type=int, default=DEFAULT_TARGET_BYTES)
    parser.add_argument(
        "--pattern",
        action="append",
        default=[],
        help="Extra top-level name regex (full match) to treat as a prunable temp entry.",
    )
    parser.add_argument(
        "--ignore-uninspectable-comm",
        action="append",
        default=[],
        help="Process name that may be uninspectable without blocking the prune.",
    )
    parser.add_argument("--apply", action="store_true", help="Remove; the default only reports.")
    args = parser.parse_args(argv)
    if args.min_age_minutes <= 0 or args.target_bytes <= 0:
        print("ERROR: --min-age-minutes and --target-bytes must be positive", file=sys.stderr)
        return EXIT_USAGE
    try:
        report = prune(
            args.root,
            proc_root=args.proc_root,
            min_age_seconds=args.min_age_minutes * 60.0,
            target_bytes=args.target_bytes,
            top_level_patterns=(*DEFAULT_TOP_LEVEL_PATTERNS, *args.pattern),
            ignored_comms=(*DEFAULT_IGNORED_UNINSPECTABLE_COMMS, *args.ignore_uninspectable_comm),
            apply=args.apply,
        )
    except (OSError, ValueError, re.error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(json.dumps(report, sort_keys=True))
    return EXIT_UNINSPECTABLE if str(report["status"]).startswith("blocked_") else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
