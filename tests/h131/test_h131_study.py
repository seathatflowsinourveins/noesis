"""H131: the whole study on a small invented market."""

import datetime as dt
from functools import partial

import polars as pl
import pytest

from h131 import power, study
from h131.test_h131_costs import costs
from h131.test_h131_two_builds import invented
from h131.verdicts import CELLS

GROUPS = [*CELLS, "P_published"]


@pytest.fixture
def folder(tmp_path):
    """Five days of each period, with high costs, so that the account reaches its daily lines."""
    group = pl.col("symbol").str.slice(1).cast(pl.Int64) % len(GROUPS)
    cell = group.replace_strict(dict(enumerate(GROUPS)), return_dtype=pl.String)
    for name, start in (("tuning", dt.date(2024, 7, 8)), ("holdout", dt.date(2026, 7, 6))):
        (tmp_path / name).mkdir()
        for key, table in zip(study.INPUT, invented(days=5), strict=True):
            date = pl.col("date") - pl.col("date").min() + start
            table = table.with_columns(date=date.cast(pl.Date))
            table = table if key == "bars" else table.with_columns(cell=cell)
            table.write_parquet(tmp_path / name / f"{key}.parquet")
    high = costs(*GROUPS).select("cell", "type", "n", cost_bps=pl.col("bps") * 20)
    high.write_csv(tmp_path / "costs.csv")
    days = pl.date_range(dt.date(2024, 7, 1), dt.date(2026, 7, 31), eager=True)
    spy = pl.DataFrame({"date": days, "atr": range(len(days))})
    spy.write_csv(tmp_path / "spy.csv")
    return tmp_path


def test_registered_sessions():
    assert [len(study.sessions([name])) for name in ("tuning", "holdout")] == [447, 223]


@pytest.fixture
def run(folder, monkeypatch):
    short = {"tuning": ("2024-07-08", "2024-07-19"), "holdout": ("2026-07-06", "2026-07-10")}
    monkeypatch.setattr(study, "PERIODS", short)
    monkeypatch.setattr(study, "KNOWN", (-5, 5))
    return partial(study.main, folder, reps=100, histories=5, processes=2)


def test_the_known_answer_comes_first(run, folder, monkeypatch):
    monkeypatch.setattr(study, "KNOWN", (5, 6))
    with pytest.raises(SystemExit, match="The published rule earns"):
        run("tuning")
    assert [path.name for path in (folder / "results" / "tuning").iterdir()] == ["first.csv"]


def test_all_tables(run, folder):
    shown = ["groups", "random entries", "moves", "counts"]
    tuning = run("tuning")
    assert list(tuning) == ["first", "arms", "power", *shown]
    assert not {"holdout", "verdict", "named"} & set(tuning["arms"].columns)
    assert set(tuning["power"]["size"]) == {0.05}
    result = run("tuning", "holdout")
    names = ["first", "arms", "arms, other checks", "all arms together", "daily stop"]
    names += ["daily stop, without small caps", "daily stop, large only", "question 3"]
    assert list(result) == [*names, "daily lines", "daily stop, all arms together", *shown]
    assert {path.stem for path in (folder / "results" / "holdout").iterdir()} == set(result)
    assert result["arms"].height == 80 and result["arms"]["trades"].max() > 50
    assert result["daily stop"]["result"][0] == "only shown"
    lines = result["question 3"].filter(account="all four", cell="all", trades="taken")
    assert lines["after"].sum() > 0 and set(lines["unit"]) == {"net_r", "usd"}
    assert result["counts"]["trades"].sum() > 100


def test_builds_that_differ_stop_the_study(run, monkeypatch):
    real = study.load

    def other(*args):
        con = real(*args)
        con.execute("UPDATE follow_up SET gross_r = gross_r + 0.02")
        return con

    monkeypatch.setattr(study, "load", other)
    with pytest.raises(AssertionError, match="gross_r"):
        run("tuning")


def test_the_level_that_the_check_allows(monkeypatch):
    asked = []

    def check(*_, size, **__):
        asked.append(size)
        return {"named": 99, "sound": size < 0.035}, pl.DataFrame({"m": [0.1]})

    monkeypatch.setattr(power, "check", check)
    assert power.at_a_sound_level()["size"].to_list() == [0.03]
    assert asked == [0.05, 0.04, 0.03]
