"""Offline resource contracts for research, manifest scans, and spawn-based studies."""

import ast
import multiprocessing
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import duckdb
import polars as pl
import pytest
from scripts import build_persymbol_e2e_manifest as e2e
from scripts import build_persymbol_mtf_playback_manifest as mtf

from tier0_sota import research

ROOT = Path(__file__).resolve().parents[1]
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "TOKIO_WORKER_THREADS",
    "TIER0_DUCKDB_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def test_duckdb_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("TIER0_DUCKDB_THREADS", "TIER0_DUCKDB_MEMORY_LIMIT", "DUCKDB_TEMP_DIRECTORY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    spill = tmp_path / ".cache" / "duckdb-tmp"
    assert research.duckdb_runtime_config() == {
        "threads": 4,
        "memory_limit": "2GB",
        "temp_directory": str(spill),
        "preserve_insertion_order": False,
    }
    assert spill.is_dir()
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "-1")
    assert research.duckdb_runtime_config()["threads"] == 1
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "invalid")
    assert research.duckdb_runtime_config(default_threads=3)["threads"] == 3


@pytest.mark.parametrize("read_only", [False, True])
def test_duckdb_current_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only: bool
) -> None:
    spill = tmp_path / "spill"
    monkeypatch.setenv("DUCKDB_TEMP_DIRECTORY", str(spill))
    monkeypatch.setenv("TIER0_DUCKDB_THREADS", "3")
    monkeypatch.setenv("TIER0_DUCKDB_MEMORY_LIMIT", "128MiB")
    cfg = research.duckdb_runtime_config(preserve_insertion_order=read_only)
    path = str(tmp_path / "fixture.duckdb") if read_only else ":memory:"
    if read_only:
        with duckdb.connect(path, config=dict(cfg)) as con:
            con.execute("CREATE TABLE fixture(i INTEGER)")
    with duckdb.connect(path, read_only=read_only, config=dict(cfg)) as con:
        assert con.execute(
            "SELECT current_setting('threads'), current_setting('memory_limit'), "
            "current_setting('temp_directory'), current_setting('preserve_insertion_order')"
        ).fetchone() == (3, "128.0 MiB", str(spill), read_only)
    assert spill.is_dir()


def test_worker_limits_override_and_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in THREAD_VARS:
        monkeypatch.setenv(key, "12")
    monkeypatch.delenv("VECLIB_MAXIMUM_THREADS")
    assert pickle.dumps(research.configure_worker_thread_limits)
    with research.study_pool_environment():
        assert all(os.environ[key] == "1" for key in THREAD_VARS)
        with ProcessPoolExecutor(
            max_workers=1,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=research.configure_worker_thread_limits,
        ) as pool:
            assert pool.submit(pl.thread_pool_size).result(timeout=60) == 1
    assert "VECLIB_MAXIMUM_THREADS" not in os.environ
    assert all(os.environ[key] == "12" for key in THREAD_VARS[:-1])


def test_streaming_parquet_plans(tmp_path: Path) -> None:
    table = pl.DataFrame(
        {
            "day": ["2026-10-15", "2026-10-15", "2026-10-16"],
            "symbol": ["NVDA", "AMD", "NVDA"],
            "t_ns": [2, 1, 3],
            **{col: [1, 2, 3] for col in "ohlcv"},
        }
    )
    path = tmp_path / "bars.parquet"
    table.write_parquet(path, row_group_size=1)
    days, symbols, post = e2e._scan_parquet_dates_and_symbols_by_year(
        path,
        date_col="day",
        symbol_col="symbol",
        cutoff_date=date(2026, 10, 15),
    )
    assert (days[2026], symbols[2026], post) == (1, 2, 1)
    assert set(mtf._discover_lake_symbols([tmp_path], None)) == {"AMD", "NVDA"}
    frames = mtf._load_symbol_frames_from_lake(
        [tmp_path], ["NVDA"], cutoff_ns=mtf.BAR_DURATION_NS + 2
    )
    assert list(frames) == ["NVDA"]
    assert frames["NVDA"]["t_ns"].to_list() == [2]


STUDIES = [
    f"run_h{n}_prewall_study" for n in (109, 111, 112, 113, 114, 118, 119, 120, 121, 122)
] + [
    "run_h123_upstream_tv_parity_study",
    "run_h124_h126_positive_skew_study",
]
PIPELINES = [
    "build_persymbol_e2e_manifest",
    "build_persymbol_mtf_playback_manifest",
    "generate_ledger_broker_reconciliation",
    "generate_ml4t_and_shap_tearsheets",
    "run_stage4_drills",
]


@pytest.mark.parametrize(
    "path", ["src/tier0_sota/research.py", *(f"scripts/{s}.py" for s in STUDIES + PIPELINES)]
)
def test_compute_call_contract(path: str) -> None:
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call)):
        name = ast.unparse(call.func)
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        where = f"{path}:{call.lineno}"
        if name == "duckdb.connect":
            assert "config" in kwargs and not isinstance(
                kwargs["config"], (ast.Dict, ast.Constant)
            ), where
        elif name == "ProcessPoolExecutor":
            assert (
                ast.unparse(kwargs["initializer"]) == "research.configure_worker_thread_limits"
            ), where
        elif (
            name == "os.environ.get"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value in ("TIER0_LGBM_THREADS", "TIER0_CATBOOST_THREAD_COUNT")
        ):
            assert ast.literal_eval(call.args[1]) == "4", where
