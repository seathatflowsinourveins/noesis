"""H131: the trades in SQL. The other build is nautilus.py."""

from pathlib import Path

import duckdb


def load(candidates, bars, settled, *files):
    """A DuckDB session with the input as tables, after running the given .sql files."""
    con = duckdb.connect(
        config={"disabled_optimizers": "statistics_propagation"}
    )  # faulty in 2.0.1
    for name, table in {"candidates": candidates, "bars": bars, "settled": settled}.items():
        con.register(name, table)
    for name in files:
        con.execute(Path(__file__).with_name(name).read_text())
    if errors := con.sql("FROM input_errors()").fetchall():
        raise ValueError(errors[:5])
    return con
