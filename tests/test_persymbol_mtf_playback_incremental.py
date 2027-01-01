"""Incremental lake build of `scripts/build_persymbol_mtf_playback_manifest.py`.

The production lake is whole-market history on a slow mount, so the builder must open each
chunk only for the symbols it can hold, keep one batch in memory, survive its time budget with
its progress, and do nothing at all for inputs it has already profiled. These tests pin that
on a small synthetic pre-wall lake laid out like the real one: one directory per day, chunks
holding disjoint sorted symbol ranges.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_persymbol_mtf_playback_manifest as pb_builder  # noqa: E402

from tier0_sota.live import scanner  # noqa: E402

# Two chunks per day with disjoint sorted symbol ranges, as the lake writer cuts them.
CHUNK_SYMBOLS: tuple[tuple[str, ...], ...] = (("AAPL", "AMD", "BMMX"), ("NVDA", "SOXL", "TSLA"))
ALL_SYMBOLS: tuple[str, ...] = tuple(sym for chunk in CHUNK_SYMBOLS for sym in chunk)
LAKE_REL = Path("prewall-lake") / "alpaca-sip" / "raw"
MANIFEST_NAME = "persymbol_mtf_volume_playback_quality_manifest.json"


def _write_day_chunks(day_root: Path, frame: pl.DataFrame) -> None:
    for day_key, day_df in frame.partition_by("_day", as_dict=True).items():
        day_name = str(day_key[0] if isinstance(day_key, tuple) else day_key)
        day_dir = day_root / day_name
        day_dir.mkdir(parents=True, exist_ok=True)
        for idx, symbols in enumerate(CHUNK_SYMBOLS):
            chunk = day_df.filter(pl.col("symbol").is_in(list(symbols))).drop("_day")
            if chunk.height:
                chunk.sort(["symbol", "t_ns"]).write_parquet(
                    day_dir / f"chunk-{idx:03d}.parquet", statistics=True
                )


def _bars(symbols: tuple[str, ...], *, sessions: int, base_date_iso: str) -> pl.DataFrame:
    frames = [
        pb_builder._build_synthetic_prewall_1m_bars(
            sym,
            sessions=sessions,
            base_date_iso=base_date_iso,
            base_price=50.0 + 20.0 * idx,
            vol_scale=1.0 + idx,
        )
        for idx, sym in enumerate(symbols)
    ]
    return (
        pl.concat(frames)
        .drop("t_close_ns")
        .with_columns(
            pl.from_epoch("t_ns", time_unit="ns")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone("America/New_York")
            .dt.date()
            .cast(pl.String)
            .alias("_day")
        )
    )


def _make_lake(data_root: Path, *, sessions: int = 3) -> Path:
    """A pre-wall synthetic lake: `sessions` days of six symbols, plus a one-symbol bear lake."""
    bars_root = data_root / LAKE_REL / "bars-1min"
    _write_day_chunks(bars_root, _bars(ALL_SYMBOLS, sessions=sessions, base_date_iso="2026-10-12"))
    _write_day_chunks(
        data_root / LAKE_REL / "bars-1min-bear-2022-2023",
        _bars(("NVDA",), sessions=2, base_date_iso="2023-10-16"),
    )
    return bars_root


class _Calls:
    """Counts what a build did (symbols profiled, chunks opened) and drives its clock.

    Each profile costs 25 seconds on the builder's clock. A 50-second budget therefore
    finishes two symbols even if the loaded batch contains more of them.
    """

    TWO_SYMBOL_BUDGET = 50.0

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.profiled: list[str] = []
        self.chunks_opened: list[str] = []
        self.clock = 0.0
        monkeypatch.setattr(pb_builder, "_monotonic", lambda: self.clock)
        real_profile = pb_builder._evaluate_profile_for_symbol
        real_collect = pb_builder._collect_symbol_frames

        def _profile(sym: str, *args: Any, **kwargs: Any) -> Any:
            self.profiled.append(sym)
            self.clock += 25.0
            return real_profile(sym, *args, **kwargs)

        def _collect(sources: Any, symbols: Any, **kwargs: Any) -> Any:
            self.chunks_opened.extend(str(src) for src in sources)
            return real_collect(sources, symbols, **kwargs)

        monkeypatch.setattr(pb_builder, "_evaluate_profile_for_symbol", _profile)
        monkeypatch.setattr(pb_builder, "_collect_symbol_frames", _collect)

    def reset(self) -> None:
        self.profiled.clear()
        self.chunks_opened.clear()


def _profiles_without_build_meta(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in {"generated_at_utc"}}


# Each published rate and R multiple of a stock, and the playback's own name for it.
RESULT_SOURCES = {
    "early_extreme_volume_win_1r": "ignition_1r_hit_rate",
    "early_extreme_volume_decided_win_1r": "ignition_1r_decided_hit_rate",
    "early_extreme_volume_decided_base_1r": "ignition_1r_decided_base_rate",
    "early_extreme_volume_mfe_r": "median_ignition_mfe_r",
    "ignition_2r_hit_rate": "ignition_2r_hit_rate",
    "ignition_3r_hit_rate": "ignition_3r_hit_rate",
    "ignition_stop_survival_rate": "ignition_stop_survival_rate",
    "climax_reverse_win_1r": "reconcile_reversal_hit_rate",
    "climax_reverse_decided_win_1r": "reconcile_reversal_decided_hit_rate",
    "climax_reverse_decided_base_1r": "reconcile_reversal_decided_base_rate",
    "climax_reverse_median_mfe_r": "median_reconcile_mfe_r",
}


def _published_results(node: Any, path: str = "") -> dict[str, float]:
    """Every field named as a rate or an R multiple, at any depth of the manifest, by its path."""
    found: dict[str, float] = {}
    for key, value in node.items() if isinstance(node, dict) else enumerate(node):
        if isinstance(value, dict | list):
            found |= _published_results(value, f"{path}/{key}")
        elif re.search(r"_(\d*r|rate)$", str(key)):
            found[f"{path}/{key}"] = value
    return found


def test_budgeted_lake_build_resumes_without_profiling_any_symbol_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "sota-data"
    _make_lake(data_root)
    out_path = data_root / "manifests" / MANIFEST_NAME
    monkeypatch.setattr(pb_builder, "LAKE_SYMBOL_BATCH_SIZE", 2)
    calls = _Calls(monkeypatch)

    # Run 1 spends its budget on the first two profiles.
    first = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root, output_path=out_path, time_budget_secs=calls.TWO_SYMBOL_BUDGET
    )
    assert first.complete is False and first.skipped is False
    assert first.symbols_target_count == len(ALL_SYMBOLS)
    assert first.symbols_done_count == 2
    assert sorted(calls.profiled) == sorted(first.payload["per_symbol_profiles"])
    # No manifest was served before, so the partial one is published and says what it is.
    assert first.published is True
    partial_doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert partial_doc["build_complete"] is False
    assert partial_doc["symbols_pending_count"] == len(ALL_SYMBOLS) - 2
    assert partial_doc["strict_causal_pit"] is True and partial_doc["zero_postwall_data"] is True
    state_path = pb_builder._build_state_path(out_path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert sorted(state["profiles"]) == sorted(calls.profiled)
    assert state["inputs_fingerprint"] == partial_doc["inputs_fingerprint"]
    # A partial manifest is never "fresh": its age must not stop the build from finishing.
    assert (
        pb_builder._check_fresh_manifest(
            out_path,
            skip_if_fresh_secs=3600.0,
            cutoff_iso="2026-10-15",
            now_utc=pb_builder.datetime.now(pb_builder.UTC),
        )
        is None
    )
    done_in_first = set(calls.profiled)

    # Run 2 (no budget) finishes the rest and only the rest.
    calls.reset()
    second = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root, output_path=out_path, skip_if_fresh_secs=3600.0
    )
    assert second.complete is True and second.published is True and second.skipped is False
    assert set(calls.profiled) == set(ALL_SYMBOLS) - done_in_first
    assert len(calls.profiled) == len(set(calls.profiled))
    final_doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert final_doc["build_complete"] is True
    assert final_doc["symbols_pending_count"] == 0
    assert sorted(final_doc["per_symbol_profiles"]) == sorted(ALL_SYMBOLS)
    assert final_doc["bear_regime_2022_2023_crosscheck"]["symbols"] == ["NVDA"]

    # Run 3: same inputs. Nothing is opened or profiled, even with the age check off.
    calls.reset()
    third = pb_builder.run_persymbol_mtf_playback_build(data_root=data_root, output_path=out_path)
    assert third.skipped is True and third.complete is True and third.published is False
    assert calls.profiled == [] and calls.chunks_opened == []
    assert json.loads(out_path.read_text(encoding="utf-8")) == final_doc

    # The resumed build equals a build done in one go.
    calls.reset()
    one_shot_out = tmp_path / "one-shot" / MANIFEST_NAME
    one_shot = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root, output_path=one_shot_out
    )
    assert one_shot.complete is True
    assert _profiles_without_build_meta(one_shot.payload) == _profiles_without_build_meta(final_doc)


def test_cli_exit_code_tells_partial_progress_from_done(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_root = tmp_path / "sota-data"
    _make_lake(data_root)
    out_path = data_root / "manifests" / MANIFEST_NAME
    monkeypatch.setattr(pb_builder, "LAKE_SYMBOL_BATCH_SIZE", 4)
    calls = _Calls(monkeypatch)
    argv = ["--data-root", str(data_root), "--output-path", str(out_path)]

    budget = str(calls.TWO_SYMBOL_BUDGET)
    assert pb_builder.main([*argv, "--time-budget-secs", budget]) == pb_builder.EXIT_PARTIAL
    summary = json.loads(capsys.readouterr().out)
    assert summary["build_complete"] is False
    assert summary["symbols_done_count"] == 2
    assert summary["symbols_target_count"] == len(ALL_SYMBOLS)

    calls.clock = 0.0
    assert pb_builder.main([*argv, "--time-budget-secs", "100000"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["build_complete"] is True and summary["skipped_fresh"] is False
    assert summary["symbol_count"] == len(ALL_SYMBOLS)

    assert pb_builder.main(argv) == 0
    assert json.loads(capsys.readouterr().out)["skipped_fresh"] is True


def test_each_batch_opens_only_the_chunks_that_can_hold_its_symbols(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "sota-data"
    bars_root = _make_lake(data_root)
    out_path = data_root / "manifests" / MANIFEST_NAME
    monkeypatch.setattr(pb_builder, "LAKE_SYMBOL_BATCH_SIZE", 3)
    # No core-priority reordering: batches are then exactly the two alphabetical chunk ranges.
    monkeypatch.setattr(pb_builder, "CORE_PRIORITY_SYMBOLS", ())
    calls = _Calls(monkeypatch)

    result = pb_builder.run_persymbol_mtf_playback_build(data_root=data_root, output_path=out_path)
    assert result.complete is True
    day_count = len(list(bars_root.iterdir()))
    lake_opens = [p for p in calls.chunks_opened if "bars-1min/" in p.replace("\\", "/")]
    # Every lake chunk is read exactly once in the whole build: no rescans per batch.
    assert len(lake_opens) == len(set(lake_opens)) == day_count * len(CHUNK_SYMBOLS)

    index = json.loads(pb_builder._build_state_path(out_path).read_text("utf-8"))["file_index"]
    assert sorted(index) == sorted(p.name for p in bars_root.iterdir())
    first_day = sorted(index)[0]
    assert [entry[:3] for entry in index[first_day]] == [
        ["chunk-000.parquet", "AAPL", "BMMX"],
        ["chunk-001.parquet", "NVDA", "TSLA"],
    ]
    picked = pb_builder._select_batch_chunks(bars_root, index, ["AMD"])
    assert picked and all(path.endswith("chunk-000.parquet") for path in picked)
    assert pb_builder._select_batch_chunks(bars_root, index, ["ZZZZ"]) == []
    # A symbol between two chunk ranges is in neither; one inside a range selects that chunk.
    assert pb_builder._select_batch_chunks(bars_root, index, ["CAT"]) == []
    assert len(pb_builder._select_batch_chunks(bars_root, index, ["AAPL", "TSLA"])) == (
        day_count * len(CHUNK_SYMBOLS)
    )


def test_chunk_without_usable_symbol_statistics_is_read_for_every_batch(tmp_path: Path) -> None:
    table = pa.table({"symbol": ["AAA", "BBB"], "t_ns": [1, 2]})
    no_stats = tmp_path / "chunk-000.parquet"
    pq.write_table(table, no_stats, write_statistics=False)
    assert pb_builder._read_chunk_symbol_range(no_stats) == ["chunk-000.parquet", None, None, 2]

    # Bounds that are not normalized symbols cannot order a batch: treated as unknown too.
    odd = tmp_path / "chunk-001.parquet"
    pq.write_table(pa.table({"symbol": ["aaa", "BBB"], "t_ns": [1, 2]}), odd)
    assert pb_builder._read_chunk_symbol_range(odd) == ["chunk-001.parquet", None, None, 2]

    ok = tmp_path / "chunk-002.parquet"
    pq.write_table(table, ok)
    assert pb_builder._read_chunk_symbol_range(ok) == ["chunk-002.parquet", "AAA", "BBB", 2]

    index = {
        "2026-10-12": [
            ["chunk-000.parquet", None, None, 2],
            ["chunk-002.parquet", "AAA", "BBB", 2],
        ]
    }
    picked = pb_builder._select_batch_chunks(tmp_path, index, ["ZZZ"])
    assert [Path(p).name for p in picked] == ["chunk-000.parquet"]


def test_changed_lake_restarts_the_build_but_never_publishes_less_than_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "sota-data"
    bars_root = _make_lake(data_root, sessions=2)
    out_path = data_root / "manifests" / MANIFEST_NAME
    monkeypatch.setattr(pb_builder, "LAKE_SYMBOL_BATCH_SIZE", 2)
    full = pb_builder.run_persymbol_mtf_playback_build(data_root=data_root, output_path=out_path)
    assert full.complete is True
    served_bytes = out_path.read_bytes()
    old_fingerprint = full.payload["inputs_fingerprint"]

    # The lake gains a day: every profile is stale, the fingerprint says so.
    _write_day_chunks(bars_root, _bars(ALL_SYMBOLS, sessions=3, base_date_iso="2026-10-12"))
    calls = _Calls(monkeypatch)
    partial = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root,
        output_path=out_path,
        time_budget_secs=calls.TWO_SYMBOL_BUDGET,
        skip_if_fresh_secs=3600.0,
    )
    assert partial.complete is False and partial.symbols_done_count == 2
    # Two of six symbols are not a replacement for a manifest that serves six.
    assert partial.published is False
    assert out_path.read_bytes() == served_bytes
    assert partial.payload["inputs_fingerprint"] == old_fingerprint
    state = json.loads(pb_builder._build_state_path(out_path).read_text("utf-8"))
    assert state["inputs_fingerprint"] != old_fingerprint
    assert sorted(state["profiles"]) == sorted(calls.profiled)

    calls.reset()
    finished = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root, output_path=out_path
    )
    assert finished.complete is True and finished.published is True
    assert len(calls.profiled) == len(ALL_SYMBOLS) - 2
    new_doc = json.loads(out_path.read_text(encoding="utf-8"))
    assert new_doc["inputs_fingerprint"] == state["inputs_fingerprint"]
    assert new_doc["per_symbol_profiles"]["NVDA"]["session_count"] == 3

    # A forced rebuild must resume even with a current full manifest still being served.
    calls.reset()
    forced = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root,
        output_path=out_path,
        force_rebuild=True,
        time_budget_secs=calls.TWO_SYMBOL_BUDGET,
    )
    assert forced.complete is False and forced.published is False
    resumed = pb_builder.run_persymbol_mtf_playback_build(
        data_root=data_root, output_path=out_path, skip_if_fresh_secs=3600.0
    )
    assert resumed.complete is True and resumed.skipped is False
    assert sorted(calls.profiled) == sorted(ALL_SYMBOLS)


def test_a_replay_does_not_show_the_decided_rates_of_a_later_file(tmp_path: Path) -> None:
    names = {*RESULT_SOURCES, *RESULT_SOURCES.values()}
    rates = {name for name in names if "_decided_" in name}
    profile = dict.fromkeys(rates, 0.9) | {"max_bar_close_utc": "2026-10-15T15:05:00+00:00"}
    entry = {"symbol": "NVDA", "session": "RTH", "historical_context": profile}
    shown = {}
    for now in ("14:35", "15:10"):
        scan = {"generated_at_utc": f"2026-10-15T{now}:00+00:00", "entries": [entry]}
        bundle = scanner.build_live_lane_preset_bundle(scan, playback_manifest_dir=tmp_path)
        shown[now] = rates & bundle["top_potential_symbols"][0]["historical_context"].keys()
    assert shown == {"14:35": set(), "15:10": rates}


def test_every_published_result_is_the_one_the_playback_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_root = tmp_path / "sota-data"
    _make_lake(data_root)
    measured: dict[tuple[str, str], dict[str, float]] = {}
    step = itertools.count(1)
    real_playback = pb_builder.disc.evaluate_symbol_mtf_volume_playback

    def _playback(*args: Any, **kwargs: Any) -> dict[str, Any]:
        playback = real_playback(*args, **kwargs)
        # No two results are equal, so one from another field, stock or period shows.
        results = {
            name: round((playback[name] or 0.0) + 0.0001 * next(step), 4)
            for name in RESULT_SOURCES.values()
        }
        measured[kwargs["symbol"], kwargs["prewall_cutoff_date"]] = results
        return playback | results

    monkeypatch.setattr(pb_builder.disc, "evaluate_symbol_mtf_volume_playback", _playback)
    out_path = tmp_path / MANIFEST_NAME
    pb_builder.run_persymbol_mtf_playback_build(data_root=data_root, output_path=out_path)
    results = _published_results(json.loads(out_path.read_text(encoding="utf-8")))
    expected = {
        f"/per_symbol_profiles/{symbol}/{name}": measured[symbol, "2026-10-15"][source]
        for symbol in ALL_SYMBOLS
        for name, source in RESULT_SOURCES.items()
    }
    # The 2022-2023 part holds NVDA alone, with some of the results under the playback's own names.
    for place in (
        "/per_symbol_profiles/NVDA/bear_2022_2023_crosscheck/",
        "/bear_regime_2022_2023_crosscheck/per_symbol/NVDA/",
        "/bear_regime_2022_2023_crosscheck/aggregate/mean_",
    ):
        for name, value in measured["NVDA", "2023-12-31"].items():
            if place + name in results:
                expected[place + name] = value
    assert results == expected


@pytest.mark.parametrize(
    ("edited", "restarts"),
    [
        ("build_persymbol_mtf_playback_manifest.py", True),
        ("discovery.py", True),
        ("conviction.py", True),
        ("engine.py", False),
    ],
)
def test_only_an_edit_of_the_profile_logic_restarts_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, edited: str, restarts: bool
) -> None:
    data_root = tmp_path / "sota-data"
    _make_lake(data_root, sessions=2)
    out_path = data_root / "manifests" / MANIFEST_NAME
    pb_builder.run_persymbol_mtf_playback_build(data_root=data_root, output_path=out_path)

    real_sha = pb_builder._sha256_file
    monkeypatch.setattr(
        pb_builder, "_sha256_file", lambda path: "0" * 64 if path.name == edited else real_sha(path)
    )
    again = pb_builder.run_persymbol_mtf_playback_build(data_root=data_root, output_path=out_path)
    assert again.skipped is (not restarts)
