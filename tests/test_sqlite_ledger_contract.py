"""Properties that the SQLite ledger plan relies on, tested against the installed SQLite.

Plan: docs/evidence/live-ledger/sqlite-wal-plan-20261230.md. All rows are invented. Child processes
run this same file. Step 3 of the plan replaces `_open` and `_transaction` with the project's own.
"""

from __future__ import annotations

import faulthandler
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import islice
from pathlib import Path

import duckdb
import pytest

_SCHEMA = """
CREATE TABLE fills (
  id INTEGER PRIMARY KEY, execution_id TEXT NOT NULL UNIQUE,
  price ANY NOT NULL CHECK (
    typeof(price) = 'text' AND length(price) = octet_length(price)
    AND price GLOB '*[0-9].[0-9][0-9][0-9][0-9][0-9][0-9]'
    AND price NOT GLOB '*[^0-9.-]*' AND price NOT GLOB '*.*.*' AND price NOT GLOB '?*-*'
  ),
  closed_at TEXT CHECK (closed_at GLOB '????-??-??T??:??:??.??????+00:00')
) STRICT
"""


def _open(path: Path, *, wait_s: float = 5.0, mode: str = "rw") -> sqlite3.Connection:
    uri = f"{path.as_uri()}?mode={mode}"
    con = sqlite3.connect(uri, uri=True, autocommit=True, timeout=wait_s)
    con.execute("PRAGMA synchronous = FULL")
    return con


@contextmanager
def _transaction(con: sqlite3.Connection) -> Generator[None]:
    con.execute("BEGIN IMMEDIATE")
    try:
        yield
        con.execute("COMMIT")
    finally:
        if con.in_transaction:
            con.execute("ROLLBACK")


def _add(
    con: sqlite3.Connection, key: str, price: object = "10.000000", closed_at: str | None = None
) -> tuple[int] | None:
    """Return the id of the new row, or None if this fill is already stored."""
    return con.execute(
        "INSERT INTO fills (execution_id, price, closed_at) VALUES (?, ?, ?) "
        "ON CONFLICT (execution_id) DO NOTHING RETURNING id",
        (key, price, closed_at),
    ).fetchone()


def _store(path: Path, *keys: str, wait_s: float = 5.0) -> list[tuple[int] | None]:
    with closing(_open(path, wait_s=wait_s)) as con, _transaction(con):
        return [_add(con, key) for key in keys]


def _ids(con: sqlite3.Connection) -> list[int]:
    return [row[0] for row in con.execute("SELECT id FROM fills ORDER BY id")]


def _inspect(path: Path) -> list[int] | None:
    """All ids of a ledger that passes the integrity check, or None if it does not pass."""
    try:
        with closing(_open(path)) as db:
            return _ids(db) if db.execute("PRAGMA integrity_check").fetchone() == ("ok",) else None
    except sqlite3.DatabaseError:
        return None


def _utc_text(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _run_child(mode: str, path: Path, rows: float = 0, wait: float = 20, pause: float = 0) -> None:
    with closing(_open(path, wait_s=wait, mode=mode)) as con:
        if mode == "ro":  # count the rows twice in one transaction
            con.execute("BEGIN")
            print(len(_ids(con)), flush=True)
            sys.stdin.readline()
            print(len(_ids(con)))
        con.execute("PRAGMA wal_autocheckpoint = 20")
        for _ in range(int(rows)):
            with _transaction(con):
                row_id = (con.execute("SELECT max(id) FROM fills").fetchone()[0] or 0) + 1
                _add(con, f"fill-{row_id}")
                time.sleep(pause)
            time.sleep(pause)  # gives another writer its turn
            print(row_id, flush=True)  # only after the commit returned


def _child(mode: str, path: Path, *args: float) -> subprocess.Popen[str]:
    command = [sys.executable, __file__, mode, str(path), *map(str, args)]
    pipe = subprocess.PIPE
    return subprocess.Popen(command, stdin=pipe, stdout=pipe, stderr=pipe, text=True)


def _printed(child: subprocess.Popen[str], count: int | None = None) -> list[int]:
    assert child.stdout is not None
    return [int(line) for line in islice(child.stdout, count)]


def _finish(child: subprocess.Popen[str]) -> list[int]:
    printed, errors = child.communicate("\n", timeout=60)
    assert child.returncode == 0, errors
    return [int(word) for word in printed.split()]


@pytest.fixture
def ledger(tmp_path: Path) -> Path:
    path = tmp_path / "ledger.sqlite3"
    with closing(sqlite3.connect(path, autocommit=True)) as con:
        assert con.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
        con.execute(_SCHEMA)
    return path


def test_linked_sqlite_contains_the_wal_reset_fix() -> None:
    backports = {(3, 50): (3, 50, 7), (3, 44): (3, 44, 6)}
    fixed = [sqlite3.sqlite_version_info, (3, 44, 6), (3, 50, 7), (3, 51, 3)]
    broken = [(3, 44, 5), (3, 46, 1), (3, 50, 6), (3, 51, 2)]
    checked = [v >= backports.get(v[:2], (3, 51, 3)) for v in fixed + broken]
    assert checked == [True] * 4 + [False] * 4, sqlite3.sqlite_version


def test_every_connection_needs_its_own_settings(ledger: Path, tmp_path: Path) -> None:
    with closing(_open(ledger)) as first:
        assert first.execute("PRAGMA synchronous").fetchone() == (2,)  # 2 is FULL
        first.execute("PRAGMA synchronous = OFF")
        with closing(sqlite3.connect(ledger)) as second:  # the file does not store this setting
            assert second.execute("PRAGMA synchronous").fetchone() != (0,)
    with closing(sqlite3.connect(":memory:", autocommit=True)) as con:  # WAL is refused ...
        assert con.execute("PRAGMA journal_mode = WAL").fetchone() == ("memory",)  # ... quietly
    old = tmp_path / "old-mode.sqlite3"
    with closing(sqlite3.connect(old, autocommit=True)) as holder:
        holder.execute("CREATE TABLE t (i INTEGER)")
        holder.execute("BEGIN IMMEDIATE")
        with closing(_open(old, wait_s=0.0)) as con, pytest.raises(sqlite3.OperationalError):
            con.execute("PRAGMA journal_mode = WAL")  # with an error, because the file is locked


def test_missing_file_is_an_error_in_sqlite_but_a_new_ledger_in_duckdb(tmp_path: Path) -> None:
    new, old = tmp_path / "ledger.sqlite3", tmp_path / "ledger.duckdb"
    with pytest.raises(sqlite3.OperationalError, match="unable to open"):
        _open(new)
    assert not new.exists()
    with closing(duckdb.connect(str(old))) as duck:
        assert duck.execute("SHOW TABLES").fetchall() == []  # empty, and no error
    old.write_text("This ledger moved to SQLite.\n")  # with this file under the old name ...
    with pytest.raises(duckdb.IOException):  # ... a forgotten writer fails
        duckdb.connect(str(old))


def test_commit_while_others_read_works_only_in_sqlite(ledger: Path, tmp_path: Path) -> None:
    reader = _child("ro", ledger)
    assert _printed(reader, 1) == [0]
    assert _store(ledger, "fill-1", wait_s=0.0) == [(1,)]
    assert _finish(reader) == [0]  # its snapshot did not change
    with closing(_open(ledger, mode="ro")) as con, pytest.raises(sqlite3.OperationalError):
        _add(con, "written by a reader")
    assert _inspect(ledger) == [1]
    duck = str(tmp_path / "ledger.duckdb")
    duckdb.connect(duck).close()
    command = [sys.executable, "-c", "import duckdb, sys; duckdb.connect(sys.argv[1])", duck]
    with closing(duckdb.connect(duck, read_only=True)):
        refused = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    assert "IOException" in refused.stderr


def test_two_writer_processes_lose_no_row(ledger: Path) -> None:
    writers = [_child("rw", ledger, 100, 20, 0.005) for _ in range(2)]
    first, second = map(_finish, writers)
    assert sorted(first + second) == list(range(1, 201)) == _inspect(ledger)
    assert first[0] < second[-1] and second[0] < first[-1]  # both wrote at the same time


def test_every_snapshot_during_writes_is_complete(ledger: Path, tmp_path: Path) -> None:
    with _child("rw", ledger, 20_000) as writer, closing(_open(ledger, mode="ro")) as con:
        assert _printed(writer, 1) == [1]
        for number in range(60):
            before = _ids(con)
            con.execute("VACUUM INTO ?", (str(tmp_path / f"copy-{number}"),))
            assert set(before) <= set(_inspect(tmp_path / f"copy-{number}") or [])
        assert len(before) > 1 and writer.poll() is None  # it wrote between the copies
        writer.kill()


@pytest.mark.skipif(sys.platform == "win32", reason="needs the lock rules of Linux and macOS")
def test_reading_the_files_directly_loses_an_acknowledged_row(ledger: Path) -> None:
    with closing(_open(ledger)) as con, _transaction(con):
        _add(con, "ours")
        for suffix in ("", "-wal"):
            Path(f"{ledger}{suffix}").read_bytes()
        assert "locked" in _child("rw", ledger, 1, 0.1).communicate(timeout=60)[1]
        Path(f"{ledger}-shm").read_bytes()  # closing this file drops our write lock
        assert _finish(_child("rw", ledger, 1)) == [1]  # the other commit returned
    assert (_inspect(ledger), _store(ledger, "ours")) == ([1], [None])  # and so did ours


def test_transaction_that_reads_first_cannot_write_after_another_commit(ledger: Path) -> None:
    with closing(_open(ledger, wait_s=30.0)) as late, closing(_open(ledger)) as other:
        late.execute("BEGIN")
        assert _ids(late) == []
        _add(other, "fill-1")
        with pytest.raises(sqlite3.OperationalError) as failure:
            _add(late, "fill-2")
        assert failure.value.sqlite_errorname == "SQLITE_BUSY_SNAPSHOT"


def test_commit_call_and_with_block_store_nothing(ledger: Path) -> None:
    with closing(_open(ledger)) as con, con:  # the way today's writers end
        con.execute("BEGIN IMMEDIATE")
        assert _add(con, "fill-1") == (1,)  # reported as stored
        con.commit()
        assert con.in_transaction
    assert _inspect(ledger) == []
    assert _store(ledger, "fill-1", "fill-1") == [(1,), None]  # the same fill is stored once
    assert _inspect(ledger) == [1]


def test_refused_begin_ends_early_and_a_failed_block_frees_the_lock(ledger: Path) -> None:
    error = sqlite3.OperationalError
    with closing(_open(ledger)) as holder, closing(_open(ledger, wait_s=0.25)) as other:
        assert other.execute("PRAGMA busy_timeout").fetchone() == (250,)  # milliseconds
        holder.execute("BEGIN IMMEDIATE")
        with pytest.raises(error, match="locked") as failure, _transaction(other):
            pass
        assert not isinstance(failure.value, (OSError, duckdb.Error))  # today's handlers miss it
        with pytest.raises(error, match="no transaction is active"):
            other.execute("ROLLBACK")  # this would hide the first error
        holder.execute("ROLLBACK")
        with pytest.raises(error, match="within a transaction"), _transaction(holder):
            assert _add(holder, "order without its stop") == (1,)  # must not stay
            holder.execute("BEGIN IMMEDIATE")  # after this error the lock is still held ...
        assert _store(ledger, "fill-1", wait_s=0.0) == [(1,)]  # ... until the block rolls back


def test_threads_need_their_own_connections(ledger: Path) -> None:
    with ThreadPoolExecutor(2) as pool, closing(_open(ledger)) as own:
        with pytest.raises(sqlite3.ProgrammingError, match="thread"):
            pool.submit(_ids, own).result()
        assert sorted(pool.map(_store, [ledger, ledger], ["a", "b"])) == [[(1,)], [(2,)]]
        with closing(sqlite3.connect(ledger, autocommit=True, check_same_thread=False)) as shared:
            shared.execute("BEGIN IMMEDIATE")
            assert _add(shared, "c") == (3,)
            pool.submit(shared.execute, "ROLLBACK").result()  # cleans up after its own error
            assert (_ids(shared), shared.in_transaction) == ([1, 2], False)


@pytest.mark.parametrize(
    "value",
    [0.123456, 10, "10.5", b"10.000000", "x1.000000", "1.2.000000", "1-1.000000", "1.000000\0"],
    ids=["float", "integer", "short", "bytes", "letter", "two-points", "inner-minus", "nul"],
)
def test_price_column_refuses_inexact_values(ledger: Path, value: object) -> None:
    with closing(_open(ledger)) as con, pytest.raises(sqlite3.IntegrityError):
        _add(con, "fill-1", value)


def test_prices_are_rounded_as_duckdb_does_and_added_in_python() -> None:
    half = Decimal("-1.2345665")
    with closing(duckdb.connect()) as duck:
        today = duck.execute("SELECT CAST(? AS DECIMAL(18, 6))", [str(half)]).fetchall()
    assert today == [(half.quantize(Decimal("0.000001"), ROUND_HALF_UP),)]
    assert today != [(Decimal(format(half, ".6f")),)]
    with closing(sqlite3.connect(":memory:")) as con:
        total = con.execute("SELECT sum(column1) FROM (VALUES ('0.1'), ('0.2'))").fetchone()[0]
    assert (total == 0.3, Decimal("0.1") + Decimal("0.2")) == (False, Decimal("0.3"))


def test_sqlite_clock_text_breaks_the_check_for_recent_exits(ledger: Path) -> None:
    now = datetime.now(UTC).replace(microsecond=0)  # a full second still needs six decimals
    with closing(_open(ledger)) as con:
        clock = con.execute("SELECT current_timestamp").fetchone()[0]
        assert clock < f"{clock[:10]}T00:00:00"  # sorts before the first second of its own day
        with pytest.raises(sqlite3.IntegrityError):
            _add(con, "fill-1", closed_at=clock)
        _add(con, "fill-1", closed_at=_utc_text(now))
        recent = "SELECT count(*) FROM fills WHERE closed_at > ?"
        assert con.execute(recent, (_utc_text(now - timedelta(seconds=60)),)).fetchone() == (1,)


def test_data_version_reports_only_commits_of_other_connections(ledger: Path) -> None:
    with closing(_open(ledger)) as watcher, closing(_open(ledger)) as other:
        os.utime(ledger, (0, 0))
        before = watcher.execute("PRAGMA data_version").fetchone()
        _add(watcher, "fill-1")
        assert watcher.execute("PRAGMA data_version").fetchone() == before
        _add(other, "fill-2")
        assert watcher.execute("PRAGMA data_version").fetchone() != before
        busy, waiting, copied = other.execute("PRAGMA wal_checkpoint(NOOP)").fetchone()
        assert (busy, waiting > 0, copied) == (0, True, 0)
        assert ledger.stat().st_mtime == 0  # neither a commit nor NOOP touches the main file


@pytest.mark.parametrize("pause", [0, 0.002])  # without a pause, the kill mostly hits a commit
def test_killed_writer_keeps_confirmed_rows_and_leaves_no_lock(ledger: Path, pause: float) -> None:
    with _child("rw", ledger, 20_000, 20, pause) as writer:
        printed = _printed(writer, 50)
        writer.kill()
        printed += _printed(writer)
    assert len(printed) >= 50 and writer.returncode != 0  # it was at work when it was killed
    assert set(printed) <= set(_inspect(ledger) or [])
    assert _store(ledger, "after the kill", wait_s=0.0)


def test_writer_killed_inside_a_transaction_leaves_no_lock(ledger: Path) -> None:
    with _child("rw", ledger, 1, 20, 60) as writer, closing(_open(ledger, wait_s=0.0)) as con:
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            while writer.poll() is None:  # until the writer holds the lock, for a minute
                with _transaction(con):
                    pass
        writer.kill()
    assert _store(ledger, "fill-1", wait_s=0.0) == [(1,)]


def test_only_a_snapshot_in_an_empty_place_is_a_restore(ledger: Path, tmp_path: Path) -> None:
    backup, torn, crashed, restored = (tmp_path / name for name in ("b", "t", "c", "r"))
    with closing(_open(ledger)) as con:
        _store(ledger, *(f"fill-{number}" for number in range(1, 1001)))
        con.execute("VACUUM INTO ?", (str(backup),))
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        shutil.copyfile(ledger, torn)  # a file-by-file backup starts with the main file
        _store(ledger, *(f"fill-{number}" for number in range(1001, 1101)))
        for suffix in ("", "-wal"):  # what a crash leaves behind
            shutil.copyfile(f"{ledger}{suffix}", f"{crashed}{suffix}")
        con.execute("PRAGMA wal_checkpoint(RESTART)").fetchall()
        _add(con, "fill-1101")
        shutil.copyfile(f"{ledger}-wal", f"{torn}-wal")  # and ends with the -wal file
    assert _inspect(torn) != list(range(1, 1102))
    shutil.copyfile(backup, restored)
    assert _inspect(restored) == list(range(1, 1001))
    shutil.copyfile(f"{crashed}-wal", f"{restored}-wal")  # an old -wal next to the backup
    assert _inspect(restored) != list(range(1, 1001))
    assert _inspect(crashed) == list(range(1, 1101))  # that -wal held the newest fills


def test_rows_survive_the_move_and_the_way_back(ledger: Path, tmp_path: Path) -> None:
    moment = datetime(2026, 12, 30, 20, 59, 59, 123456, tzinfo=UTC)
    rows = [("a", Decimal("999999999999.999999"), moment), ("b", Decimal("-0.500000"), None)]
    table = "CREATE TABLE f (k VARCHAR PRIMARY KEY, p DECIMAL(18, 6), t TIMESTAMPTZ)"
    fill, read = "INSERT INTO f VALUES (?, ?, ?)", "SELECT * FROM f ORDER BY k"
    with closing(duckdb.connect(str(tmp_path / "old"))) as old, closing(_open(ledger)) as con:
        old.execute("SET TimeZone = 'America/New_York'")  # GitHub's computers use UTC
        old.execute(table).executemany(fill, rows)
        with _transaction(con):
            for key, price, closed in old.execute(read).fetchall():
                _add(con, key, format(price, "f"), closed and _utc_text(closed))
        stored = con.execute("SELECT execution_id, price, closed_at FROM fills").fetchall()
        above_zero = con.execute("SELECT count(*) FROM fills WHERE price > 0").fetchone()
        assert above_zero == (2,)  # -0.5 too: in SQL, text is greater than every number
    exported = [(k, Decimal(p), t and datetime.fromisoformat(t)) for k, p, t in stored]
    with closing(duckdb.connect(str(tmp_path / "new"))) as new:
        new.execute(table).executemany(fill, exported)
        assert new.execute(read).fetchall() == rows


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs folder rights")
def test_read_only_folder_is_readable_only_while_a_writer_stays_connected(ledger: Path) -> None:
    writer = _open(ledger)
    assert _add(writer, "fill-1") == (1,)
    try:
        ledger.parent.chmod(0o555)
        assert _finish(_child("ro", ledger)) == [1, 1]
        ledger.parent.chmod(0o755)
        writer.close()
        ledger.parent.chmod(0o555)
        refused = _child("ro", ledger).communicate(timeout=60)[1]
    finally:
        ledger.parent.chmod(0o755)
    assert "OperationalError" in refused


if __name__ == "__main__":
    faulthandler.dump_traceback_later(120, exit=True)  # a child that hangs ends itself
    _run_child(sys.argv[1], Path(sys.argv[2]), *map(float, sys.argv[3:]))
