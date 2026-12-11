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
- its pytest `.lock` is absent, or names a process that no longer exists. A lock that cannot be
  examined is treated as held;
- every directory inside it can be read, and nothing inside it changed within
  `--min-age-minutes`. An unreadable directory may hold a file written a second ago, so such an
  entry is kept and counted as `unreadable`;
- no process that can be inspected has its working directory, root, an open file or a memory
  mapping inside it.

The last check reads `/proc`, once before the entries are judged and once more just before the
first removal. If a process of the calling user, or one whose owner cannot be read, cannot be
inspected, and it is not one of the known session helpers (`--ignore-uninspectable-comm`),
nothing is pruned and the exit status is 3: an unknown reader is treated as a reader. Two kinds
of process are skipped, because neither can hold anything: one that has gone away between
listing and reading, and a defunct one (state `Z` with no thread left), which stays listed, with
its descriptors unreadable, until its parent collects it. A process in state `Z` that still has
a running thread is not defunct and still blocks: that thread can hold files.

Limit of that check: an unprivileged run cannot inspect other users' processes (root daemons,
containers), and refusing to run while any exists would mean never running. Such a process is
therefore not treated as a reader, and an entry it uses is protected only by the ownership, lock
and age rules above. The report counts these processes, with their names, under
`other_user_uninspected`, so a run never presents a complete `/proc` check it did not make.

A removal that fails, in whole or in part, gives status `error_removal_failed` and exit status 4.
An entry that is already gone when its turn comes is not a failure: pytest removes its own
directories. It is listed under `vanished_before_removal` and the exit status stays 0.

Removal never acts through a symlink. A read-only directory is made writable through a descriptor
opened without following links, so nothing outside the entry has its mode or contents changed.

`--root` must be an absolute path: an empty or relative one would resolve against the working
directory. `--min-age-minutes` and `--target-bytes` must be positive and finite. Invalid input
exits with status 2 before anything is read or removed.

Without `--apply` the run only reports. The report is one line of strict JSON.
"""

from __future__ import annotations

import argparse
import contextlib
import getpass
import json
import math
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
# How many process names `other_user_uninspected` lists; the rest are counted as `not_listed`.
OTHER_USER_COMM_REPORT_LIMIT = 20
EXIT_OK = 0
EXIT_USAGE = 2
EXIT_UNINSPECTABLE = 3
EXIT_REMOVAL_FAILED = 4


@dataclass(frozen=True)
class Candidate:
    path: Path
    kind: str  # "pytest" or "temp"


@dataclass
class ProcScan:
    """Paths under the root that some process holds, and the processes we could not read.

    `uninspectable` holds this user's processes, and any whose owner is unknown: they block the
    prune. `other_user_uninspected` counts, by name, other users' processes that could not be
    read: they do not block, and the report says they were not checked.
    """

    references: set[str] = field(default_factory=set)
    uninspectable: list[dict[str, object]] = field(default_factory=list)
    other_user_uninspected: dict[str, int] = field(default_factory=dict)

    def other_user_summary(self) -> dict[str, object]:
        """Total, the most frequent names (bounded), and how many processes that list omits."""
        ranked = sorted(self.other_user_uninspected.items(), key=lambda item: (-item[1], item[0]))
        listed = dict(ranked[:OTHER_USER_COMM_REPORT_LIMIT])
        total = sum(self.other_user_uninspected.values())
        return {"count": total, "comms": listed, "not_listed": total - sum(listed.values())}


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
        entries = sorted(
            (e for e in os.scandir(proc_root) if e.name.isdigit()), key=lambda e: int(e.name)
        )
    except OSError as exc:
        scan.uninspectable.append({"pid": None, "comm": f"<proc unreadable: {exc.strerror}>"})
        return scan

    for entry in entries:
        pid_dir = Path(entry.path)
        owner: int | None
        try:
            owner = os.stat(pid_dir).st_uid
        except (FileNotFoundError, ProcessLookupError):
            continue  # the process exited while we were listing
        except OSError:
            owner = None  # whose process this is cannot be read, so it may be this user's
        blocked = owner is None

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
            except (FileNotFoundError, ProcessLookupError):
                continue  # the descriptor closed, or the process exited, after the listing
            except OSError:
                blocked = True  # an open file that cannot be named may be inside the root
        try:
            with open(pid_dir / "maps", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    parts = line.rstrip("\n").split(None, 5)
                    if len(parts) == 6 and parts[5].startswith(os.sep):
                        _note(parts[5])
        except (FileNotFoundError, ProcessLookupError):
            pass  # the process exited before or during the read; what was read still counts
        except OSError:
            blocked = True

        if not blocked or _is_defunct(pid_dir):
            continue
        try:
            comm = (pid_dir / "comm").read_text(encoding="utf-8", errors="replace").strip()
        except (FileNotFoundError, ProcessLookupError):
            continue  # gone by now, so whatever could not be read about it no longer matters
        except OSError:
            comm = "<unknown>"
        if owner is not None and owner != uid:
            scan.other_user_uninspected[comm] = scan.other_user_uninspected.get(comm, 0) + 1
        elif comm not in ignored_comms:
            scan.uninspectable.append({"pid": int(entry.name), "comm": comm})
    return scan


def _is_defunct(pid_dir: Path) -> bool:
    """True only for a process that has exited and has no thread left.

    Such a process holds no working directory, open file or mapping. The kernel keeps it
    listed, with its descriptors unreadable even to its owner, until its parent collects it,
    so without this check it would look like an unknown reader for as long as that takes.

    Read from `stat`: state `Z` in the first field after the last `)`, and a thread count of 1
    in the 18th. The last `)`, because the command name before it may itself hold spaces and
    parentheses. The thread count, because a process whose main thread has exited while other
    threads still run is also in state `Z`, and those threads can hold files. A `stat` that
    cannot be read or does not have this shape answers False, and the process stays blocked.
    """
    try:
        text = (pid_dir / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    _head, close_paren, tail = text.rpartition(")")
    fields = tail.split()
    return bool(close_paren) and len(fields) > 17 and fields[0] == "Z" and fields[17] == "1"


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


def newest_change(path: Path) -> float | None:
    """Latest mtime of the entry or anything inside it, or None when part of it cannot be read.

    Symlinks are not followed. A directory that cannot be listed, or a child that cannot be
    inspected, may be newer than everything that was seen, so the caller must keep the entry.
    """
    try:
        info = os.lstat(path)
        newest = info.st_mtime
        stack = [path] if stat.S_ISDIR(info.st_mode) else []
        while stack:
            with os.scandir(stack.pop()) as children:
                for child in children:
                    child_info = child.stat(follow_symlinks=False)
                    newest = max(newest, child_info.st_mtime)
                    if stat.S_ISDIR(child_info.st_mode):
                        stack.append(Path(child.path))
    except OSError:
        return None
    return newest


def lock_is_held(candidate: Path, *, proc_root: Path, now: float) -> bool:
    """True while a pytest lock for the directory names a live process (or cannot be judged)."""
    for lock in (candidate / ".lock", candidate.with_name(candidate.name + ".lock")):
        try:
            info = os.lstat(lock)
        except FileNotFoundError:
            continue  # no such lock
        except OSError:
            return True  # a lock that cannot be examined is treated as held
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


def _grant_owner_access(name: str, *, dir_fd: int | None = None) -> None:
    """Add owner read, write and search to one real directory, never to what a symlink names.

    The directory is opened without following a symlink and changed through that descriptor, so
    the mode that is read and the directory that is changed are always the same object.
    """
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError:
        return  # a symlink, not a directory, or not openable: left exactly as it is
    try:
        with contextlib.suppress(OSError):
            os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) | stat.S_IRWXU)
    finally:
        os.close(fd)


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        # pytest leaves some directories read-only; make each one writable before removal.
        _grant_owner_access(str(path))
        # Top-down, and never into a symlink: each directory is changed before the walk opens it.
        for _current, dirs, _files, dir_fd in os.fwalk(path):
            for name in dirs:
                _grant_owner_access(name, dir_fd=dir_fd)
        shutil.rmtree(path)
    else:
        path.unlink()


def _finite(value: object) -> float | None:
    """Return the value as a float when it is a real, finite number, otherwise None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # an integer too large to be a float
        return None
    return number if math.isfinite(number) else None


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
    """Evaluate every candidate under `root` and, with `apply`, remove the stale unused ones.

    Raises ValueError, before anything is read or removed, for a root that is not absolute or is
    too broad, and for an age, size target or clock that is not a finite number in range: a NaN
    age or clock would otherwise make every entry look stale.
    """
    if not os.path.isabs(root):
        # An empty or relative path would resolve against the caller's working directory.
        raise ValueError(f"refusing to prune root {os.fspath(root)!r}: not an absolute path")
    age = _finite(min_age_seconds)
    if age is None or age <= 0:
        raise ValueError(
            f"min_age_seconds must be a positive finite number, got {min_age_seconds!r:.80}"
        )
    if isinstance(target_bytes, bool) or not isinstance(target_bytes, int) or target_bytes <= 0:
        raise ValueError(f"target_bytes must be a positive integer, got {target_bytes!r:.80}")
    if now is not None and _finite(now) is None:
        raise ValueError(f"now must be a finite number, got {now!r:.80}")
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
    vanished: list[str] = []
    eligible: list[tuple[str, Candidate]] = []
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
        elif (newest := newest_change(cand.path)) is None:
            _skip("unreadable")
        elif clock - newest < min_age_seconds:
            _skip("too_recent")
        elif any(_is_within(ref, path_str) for ref in scan.references):
            _skip("open_reference")
        elif not safe_to_prune:
            _skip("unsafe_to_evaluate")
        else:
            eligible.append((rel, cand))

    if apply and eligible:
        # The first scan was taken before every candidate's tree was walked. Look once more
        # just before removing, and keep whatever a process has picked up in the meantime.
        scan = scan_proc_references(
            proc_root, root=root, uid=resolved_uid, ignored_comms=ignored_comms
        )
        still_eligible: list[tuple[str, Candidate]] = []
        for rel, cand in eligible:
            if scan.uninspectable:
                _skip("unsafe_to_evaluate")
            elif any(_is_within(ref, str(cand.path)) for ref in scan.references):
                _skip("open_reference")
            else:
                still_eligible.append((rel, cand))
        eligible = still_eligible
        for rel, cand in eligible:
            try:
                _remove(cand.path)
            except OSError as exc:
                if isinstance(exc, FileNotFoundError) and not os.path.lexists(cand.path):
                    # Something else removed it first, as pytest does with its own directories.
                    vanished.append(rel)
                else:
                    errors.append(f"{rel}: {exc.strerror or type(exc).__name__}")
                continue
            pruned.append(rel)

    used_after = shutil.disk_usage(root).used
    if scan.uninspectable:
        status = "blocked_uninspectable_process"
    elif mount_points is None:
        status = "blocked_mountinfo_unreadable"
    elif errors:
        # Part of an entry may already be gone: the run failed, whatever the space now is.
        status = "error_removal_failed"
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
        "eligible": [rel for rel, _cand in eligible],
        "pruned": pruned,
        "vanished_before_removal": vanished,
        "skipped": dict(sorted(skipped.items())),
        "uninspectable_processes": scan.uninspectable,
        "other_user_uninspected": scan.other_user_summary(),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--root", default="/tmp", help="Absolute path of the tmpfs root.")  # noqa: S108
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
    if not args.root.strip():
        # Path("") is the working directory; an empty root is never what the caller meant.
        print("ERROR: --root must not be empty", file=sys.stderr)
        return EXIT_USAGE
    if not math.isfinite(args.min_age_minutes) or args.min_age_minutes <= 0:
        print("ERROR: --min-age-minutes must be a positive finite number", file=sys.stderr)
        return EXIT_USAGE
    if args.target_bytes <= 0:
        print("ERROR: --target-bytes must be positive", file=sys.stderr)
        return EXIT_USAGE
    try:
        report = prune(
            Path(args.root),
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
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    status = str(report["status"])
    if status.startswith("blocked_"):
        return EXIT_UNINSPECTABLE
    return EXIT_REMOVAL_FAILED if status.startswith("error_") else EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
