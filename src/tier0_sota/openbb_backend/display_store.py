"""Private OpenBB display storage. No host paths or filenames come from widget requests."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sqlite3
import stat
import threading
from collections.abc import Generator, Sequence
from contextlib import closing, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from tier0_sota.live.stage_manifest import is_valid_sha256_hex

DISPLAY_ROOT = Path.home() / ".local/state/noesis-openbb"
DATABASE = "watched.sqlite3"
_DATABASE_LOCK = threading.Lock()
LISTING = "nasdaqtraded.txt"


@contextmanager
def directory(path: Path, *, create: bool = False) -> Generator[int]:
    """Walk from / with no link traversal, including ancestors of the source directory."""
    if path.anchor != "/" or ".." in path.parts:
        raise PermissionError("ambiguous directory")
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:]:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, mode=0o700, dir_fd=fd)
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def read_bytes(path: Path) -> bytes:
    with directory(path.parent) as parent:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path.name, flags, dir_fd=parent), "rb") as file:
            info = os.fstat(file.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or not info.st_mode & 0o444:
                raise PermissionError("unreadable or aliased file")
            return file.read()


def validate_root(protected: Sequence[Path]) -> None:
    root = Path(str(DISPLAY_ROOT).casefold())
    if root.anchor != "/" or ".." in root.parts or root.name != "noesis-openbb":
        raise PermissionError("invalid display root")
    for path in protected:
        other = Path(str(path).casefold())
        if not other.is_absolute() or other.anchor != "/" or ".." in other.parts:
            raise PermissionError("ambiguous protected root")
        if root.is_relative_to(other) or other.is_relative_to(root):
            raise PermissionError("display root overlaps a protected root")


def listings() -> tuple[dict[str, str], str]:
    """Only an explicitly pinned local Nasdaq Trader Symbol Directory types a stock."""
    digest = os.environ.get("NOESIS_OPENBB_NASDAQTRADED_SHA256")
    if not digest:
        return {}, "type unknown (no listing pin)"
    if not is_valid_sha256_hex(digest):
        raise ValueError("invalid listing pin")
    raw = read_bytes(DISPLAY_ROOT / LISTING)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("listing pin mismatch")
    lines = raw.decode("utf-8-sig").splitlines()
    if not lines or not lines[-1].startswith("File Creation Time:"):
        raise ValueError("undated listing")
    created = lines[-1].split("|")[0].removeprefix("File Creation Time:").strip()
    stamp = datetime.strptime(created.replace(":", ""), "%m%d%Y%H%M")  # noqa: DTZ007 (date only)
    types = {}
    for row in csv.DictReader(lines[:-1], delimiter="|"):
        if row["Test Issue"] != "N" or row["Nasdaq Traded"] != "Y":
            continue
        symbol = row["Symbol"]
        if not symbol or symbol in types:
            raise ValueError("ambiguous listing")
        kind = "type unknown"
        if row["ETF"] == "Y":
            kind = "ETF"
        elif row["ETF"] == "N" and re.search(
            r"\bCommon Stock$", row["Security Name"].strip(), re.IGNORECASE
        ):
            kind = "stock"
        types[symbol] = kind
    if not types:
        raise ValueError("empty listing")
    return types, f"Nasdaq Trader {LISTING} {stamp.date()} sha256:{digest}"


@contextmanager
def database(*, create: bool) -> Generator[sqlite3.Connection]:
    """One SQLite transaction per refresh. Publish a first database only after commit."""
    with _DATABASE_LOCK, directory(DISPLAY_ROOT, create=create) as parent:
        info = os.fstat(parent)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise PermissionError("display directory must be private")
        new = False
        for name in (DATABASE, DATABASE + "-journal", DATABASE + "-wal", DATABASE + "-shm"):
            try:
                info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                if name == DATABASE:
                    new = True
                continue
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.getuid()
                or not info.st_mode & 0o400
                or (name == DATABASE and info.st_size == 0)
                or (new and name != DATABASE)
            ):
                raise PermissionError("invalid display state")
        path = DISPLAY_ROOT / DATABASE
        if new:
            if not create:
                raise FileNotFoundError(DATABASE)
            with TemporaryDirectory(dir=DISPLAY_ROOT) as scratch:
                staged = Path(scratch) / DATABASE
                with closing(sqlite3.connect(staged)) as db, db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute("""CREATE TABLE alerts (
                        seq INTEGER PRIMARY KEY, identity TEXT UNIQUE NOT NULL,
                        emitted TEXT NOT NULL, feed TEXT NOT NULL, pool TEXT NOT NULL,
                        payload TEXT NOT NULL)""")
                    db.execute("""CREATE TABLE feed_windows (
                        scheduled TEXT PRIMARY KEY, first_scan TEXT NOT NULL)""")
                    db.execute("CREATE TABLE snapshot (id INTEGER PRIMARY KEY, rows TEXT NOT NULL)")
                    yield db
                # A simultaneous first reader must never replace an existing generation.
                os.link(staged, path)
            return
        mode = "rw" if create else "ro"
        with closing(sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("BEGIN IMMEDIATE" if create else "BEGIN")
            yield db


def previous(db: sqlite3.Connection) -> list[dict[str, Any]]:
    stored = db.execute("SELECT rows FROM snapshot WHERE id = 1").fetchone()
    if stored is None:
        return []
    rows = json.loads(stored[0])
    if (
        not isinstance(rows, list)
        or not rows
        or any(not isinstance(row, dict) or not row.get("symbol") for row in rows)
    ):
        raise ValueError("invalid prior snapshot")
    return rows


def append_alert(
    db: sqlite3.Connection,
    scan_id: str,
    emitted: str,
    feed: str,
    pool: str,
    row: dict[str, Any],
) -> None:
    identity = json.dumps([scan_id, feed, pool, row["symbol"], row["stage"]])
    payload = json.dumps(row, sort_keys=True, allow_nan=False)
    existing = db.execute("SELECT payload FROM alerts WHERE identity=?", (identity,)).fetchone()
    if existing is None:
        db.execute(
            "INSERT INTO alerts(identity, emitted, feed, pool, payload) VALUES(?,?,?,?,?)",
            (identity, emitted, feed, pool, payload),
        )
    elif existing[0] != payload:
        raise ValueError("conflicting alert replay")
