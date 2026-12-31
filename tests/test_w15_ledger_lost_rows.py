"""Several processes share one ledger file: DuckDB must not read it before it holds the file lock.

DuckDB 2.0.0 and 2.0.1 look into a file of unknown type first and lock it later. Rows that another
process saves in between are then erased without an error (duckdb/duckdb#30939).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import duckdb
import pytest

from tier0_sota.live import ibkr_submitter, paper_farm


def _with_the_farm(path: Path) -> duckdb.DuckDBPyConnection:
    return paper_farm.open_bounded_duckdb(path, lock_attempts=1)


def _with_the_ibkr_submitter(path: Path) -> duckdb.DuckDBPyConnection:
    submitter = object.__new__(ibkr_submitter.IbkrNativePaperSubmitter)
    submitter.duckdb_path = path
    return submitter._connect_db()


both_writers = pytest.mark.parametrize("open_ledger", [_with_the_farm, _with_the_ibkr_submitter])


@both_writers
def test_a_ledger_is_not_read_before_it_is_locked(
    tmp_path: Path, open_ledger: Callable[[Path], duckdb.DuckDBPyConnection]
) -> None:
    """Only the early look recognizes SQLite's first bytes; after the lock the file is refused."""
    path = tmp_path / "lane.duckdb"
    path.write_bytes(b"SQLite format 3\0" + bytes(4080))
    with pytest.raises(duckdb.IOException, match="not a valid DuckDB database file"):
        open_ledger(path)


@both_writers
def test_a_ledger_in_the_home_folder_stays_there_and_spills_next_to_itself(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    open_ledger: Callable[[Path], duckdb.DuckDBPyConnection],
) -> None:
    """DuckDB would name the spill folder after the file with its type, which is no usable path."""
    monkeypatch.chdir(tmp_path)
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(tmp_path / "home"))
    monkeypatch.delenv("DUCKDB_TEMP_DIRECTORY", raising=False)
    (tmp_path / "home").mkdir()
    with open_ledger(Path("~/lane.duckdb")) as conn:
        spill = conn.execute("SELECT current_setting('temp_directory')").fetchone()
    assert (tmp_path / "home" / "lane.duckdb").is_file()
    assert spill == (str(tmp_path / "home" / "lane.duckdb.tmp"),)


@pytest.mark.parametrize("name", ["", ":memory:", "duckdb:lane.duckdb"])
def test_names_that_duckdb_defines_stay_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.chdir(tmp_path)
    with paper_farm.open_bounded_duckdb(name) as conn:
        conn.execute("CREATE TABLE t (x INTEGER)")
    assert [p.name for p in tmp_path.iterdir()] == (["lane.duckdb"] if "lane" in name else [])


@pytest.mark.parametrize("spelling", ["manifests/../lane.duckdb", "link/lane.duckdb", "//"])
def test_two_spellings_of_one_path_share_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "link").symlink_to(tmp_path)
    path = f"/{tmp_path}/lane.duckdb" if spelling == "//" else spelling
    with (
        paper_farm.open_bounded_duckdb(tmp_path / "lane.duckdb") as one,
        paper_farm.open_bounded_duckdb(path) as other,
    ):
        one.execute("CREATE TABLE t AS SELECT 1 AS x")
        assert other.execute("FROM t").fetchall() == [(1,)]
