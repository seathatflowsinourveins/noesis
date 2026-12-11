"""Item 834: the scanner's edge bridge refuses the per-symbol summary file without a receipt.

The bridge takes nothing from ``persymbol_unified_summary.parquet`` unless the file's own
footer metadata carries a receipt that shows, for every input of the file, a cutoff day at or
before the fit end and an observed maximum at or before the close of the last fit session.
Today's builder writes no receipt, so today's file is refused. That is the intended first state.

Every file here is written by the test into its own temporary folder. Both paths of the loader
are passed explicitly, so no default path fixed at import is looked at.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from scripts import build_persymbol_e2e_manifest as e2e_manifest
from tests.summary_fit_receipt_fixtures import (
    FIT_END_CLOSE,
    RECEIPT_KEY,
    RECEIPT_SCHEMA_VERSION,
    SIM_INPUT,
    add_fit_end_receipt,
    fit_input,
    fit_receipt,
    with_simulation_rows,
    write_summary,
)

from tier0_sota import discovery
from tier0_sota.live import performance, scanner

_WINNING = {"sim_win_rate": 0.58, "sim_profit_factor": 1.60, "sim_trades_count": 40}
_LOSING = {"sim_win_rate": 0.35, "sim_profit_factor": 0.60, "sim_trades_count": 40}
# A summary file as the bridge reads it: a winner, a loser, and a symbol the calibration file
# does not list, which today takes its trail and its category from the summary row alone.
_ROWS: list[dict[str, Any]] = with_simulation_rows(
    [
        {"symbol": "WINR", "category": "FROM_SUMMARY", "rth_min_trailing_pct": 0.011, **_WINNING},
        {"symbol": "LOSR", "category": "FROM_SUMMARY", "rth_min_trailing_pct": 0.012, **_LOSING},
        {"symbol": "CALI", "category": "FROM_SUMMARY", "rth_min_trailing_pct": 0.013, **_WINNING},
    ]
)
_COLUMNS = tuple(_ROWS[0])


def _calibration(tmp_path: Path, *, accepted: bool = True) -> Path:
    """A calibration manifest cut at the fit end that lists CALI alone, or no file at all."""
    path = tmp_path / "historical_extreme_mover_calibration_manifest.json"
    if accepted:
        path.write_text(
            json.dumps(
                {
                    "prewall_cutoff_iso": "2026-10-01",
                    "fit_cutoff_iso": "2026-10-01",
                    "per_symbol_min_trailing_pct": {"CALI": 0.0065},
                    "per_symbol_indicator_interval_profiles": {
                        "CALI": {"category": "FROM_CALIBRATION"}
                    },
                }
            ),
            encoding="utf-8",
        )
    return path


def _load(summary: Path, calibration: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    return scanner.load_historical_edge_bridge(
        parquet_path=summary, calibration_manifest_path=calibration
    )


def _summary_path(tmp_path: Path) -> Path:
    return tmp_path / "bridge" / "persymbol_unified_summary.parquet"


def _calibration_only_row() -> dict[str, Any]:
    return {
        "prewall_cutoff_iso": "2026-10-15",
        "historical_sharpe": None,
        "historical_win_rate": None,
        "historical_profit_factor": None,
        "historical_trade_count": None,
        "calibrated_category": "FROM_CALIBRATION",
        "calibrated_min_trailing_pct": 0.0065,
        "historical_edge_tier": "CALIBRATED_ONLY",
        "playback_provenance": scanner.PLAYBACK_PROVENANCE_FROZEN_PREWALL,
    }


# --------------------------------------------------------------------------------------
# The refusal: today's file, which carries no receipt
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("calibration_accepted", [True, False])
def test_a_summary_file_without_a_receipt_gives_the_bridge_nothing(
    tmp_path: Path, calibration_accepted: bool, caplog: pytest.LogCaptureFixture
) -> None:
    """No row, no statistic, no label and no trail or category from an unreceipted file."""
    summary = write_summary(_summary_path(tmp_path), _ROWS, receipt=None)
    calibration = _calibration(tmp_path, accepted=calibration_accepted)
    with caplog.at_level(logging.WARNING, logger=scanner.__name__):
        by_sym, prov = _load(summary, calibration)

    # What is left is what an absent summary file leaves: the calibration file's own rows.
    absent_by_sym, absent_prov = _load(tmp_path / "no_such.parquet", calibration)
    assert by_sym == absent_by_sym
    assert by_sym == ({"CALI": _calibration_only_row()} if calibration_accepted else {})
    assert "WINR" not in by_sym and "LOSR" not in by_sym

    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "missing_fit_receipt"
    assert prov["summary_rows_taken"] == 0
    assert prov["parquet_exists"] is True
    assert prov["source_parquet"] == str(summary)
    assert prov["symbols_enriched_count"] == (1 if calibration_accepted else 0)
    assert prov["calibration_loaded"] is calibration_accepted
    # A refused file is told apart from an absent one.
    assert absent_prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ABSENT
    assert absent_prov[scanner.SUMMARY_GATE_REASON_FIELD] == "summary_file_absent"
    assert absent_prov["parquet_exists"] is False

    refusals = [r for r in caplog.records if "summary file refused" in r.getMessage()]
    assert len(refusals) == 1, "the refusal is logged once, the absent file not at all"
    assert "missing_fit_receipt" in refusals[0].getMessage()
    assert str(summary) in refusals[0].getMessage()


def test_a_summary_file_with_a_fit_end_receipt_is_taken(tmp_path: Path) -> None:
    """The control: the same rows under a receipt give their labels, statistics and fallbacks."""
    summary = write_summary(_summary_path(tmp_path), _ROWS)
    by_sym, prov = _load(summary, _calibration(tmp_path))

    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] is None
    assert prov["summary_rows_taken"] == 3
    assert prov["summary_rows_without_simulation"] == 0
    assert by_sym["WINR"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    assert by_sym["LOSR"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    assert by_sym["WINR"]["historical_win_rate"] == pytest.approx(0.58)
    assert by_sym["WINR"]["historical_trade_count"] == 40
    # The summary row's own trail and category serve a symbol the calibration file lacks.
    assert by_sym["WINR"]["calibrated_min_trailing_pct"] == pytest.approx(0.011)
    assert by_sym["WINR"]["calibrated_category"] == "FROM_SUMMARY"
    # The calibration file's values win for a symbol it lists.
    assert by_sym["CALI"]["calibrated_min_trailing_pct"] == pytest.approx(0.0065)
    assert by_sym["CALI"]["calibrated_category"] == "FROM_CALIBRATION"
    assert by_sym["CALI"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"


def _receipt_with(**changes: Any) -> dict[str, Any]:
    return fit_receipt(_COLUMNS) | changes


_LATE_DAY = "2026-10-02"
_JUST_AFTER_CLOSE = "2026-10-02T00:00:00.000001Z"
_FINER_THAN_A_MICROSECOND_AFTER = "2026-10-02T00:00:00.0000001Z"

# Each case: the receipt as written, and how the reason starts.
_REFUSED_RECEIPTS: dict[str, tuple[Any, str]] = {
    "not an object": (["a", "list"], "non_object_fit_receipt"),
    "another schema version": (
        _receipt_with(schema_version="tier0.persymbol-summary-fit-receipt.v0"),
        "fit_receipt_schema_version=",
    ),
    "no schema version": (
        {k: v for k, v in fit_receipt(_COLUMNS).items() if k != "schema_version"},
        "fit_receipt_schema_version=None",
    ),
    "no inputs": (
        {k: v for k, v in fit_receipt(_COLUMNS).items() if k != "inputs"},
        "fit_receipt_inputs_missing",
    ),
    "an empty list of inputs": (
        fit_receipt(_COLUMNS, inputs=[]),
        "fit_receipt_inputs_missing",
    ),
    "inputs as one string": (_receipt_with(inputs=SIM_INPUT), "fit_receipt_inputs_missing"),
    "inputs as an object": (
        _receipt_with(inputs={SIM_INPUT: fit_input()}),
        "fit_receipt_inputs_missing",
    ),
    "an input that is not an object": (
        _receipt_with(inputs=[SIM_INPUT]),
        "fit_receipt_input_malformed:[0]",
    ),
    "an input with no name": (
        _receipt_with(inputs=[fit_input(name="  ")]),
        "fit_receipt_input_unnamed:[0]",
    ),
    "an input named twice": (
        _receipt_with(inputs=[fit_input(), fit_input()]),
        f"fit_receipt_input_duplicate:{SIM_INPUT}",
    ),
    "an input with no cutoff": (
        _receipt_with(inputs=[fit_input(cutoff_iso=None)]),
        f"fit_receipt_input:{SIM_INPUT}:invalid_or_missing_cutoff:missing",
    ),
    "a cutoff that is not a day": (
        _receipt_with(inputs=[fit_input(cutoff_iso="20261001")]),
        # The reason names the key as the receipt carries it.
        f"fit_receipt_input:{SIM_INPUT}:invalid_or_missing_cutoff:cutoff_iso='20261001'",
    ),
    "a cutoff one day after the fit end": (
        _receipt_with(inputs=[fit_input(cutoff_iso=_LATE_DAY)]),
        f"fit_receipt_input:{SIM_INPUT}:post_fit_cutoff_or_postwall_date:cutoff_iso={_LATE_DAY}",
    ),
    "a cutoff at the wall": (
        _receipt_with(inputs=[fit_input(cutoff_iso="2026-10-15")]),
        f"fit_receipt_input:{SIM_INPUT}:post_fit_cutoff_or_postwall_date:cutoff_iso=2026-10-15",
    ),
    "no observed maximum": (
        _receipt_with(inputs=[fit_input(max_observed_close_utc=None)]),
        f"fit_receipt_input:{SIM_INPUT}:missing_observed_close:",
    ),
    "an observed maximum that is only a day": (
        _receipt_with(inputs=[fit_input(max_observed_close_utc="2026-10-01")]),
        f"fit_receipt_input:{SIM_INPUT}:unparseable_observed_close:",
    ),
    "an observed maximum with no time zone": (
        _receipt_with(inputs=[fit_input(max_observed_close_utc="2026-10-01T20:00:00")]),
        f"fit_receipt_input:{SIM_INPUT}:unparseable_observed_close:",
    ),
    "an observed maximum just after the fit close": (
        _receipt_with(inputs=[fit_input(max_observed_close_utc=_JUST_AFTER_CLOSE)]),
        f"fit_receipt_input:{SIM_INPUT}:observed_close_after_fit_end:",
    ),
    "an observed maximum after the fit close by less than a microsecond": (
        _receipt_with(inputs=[fit_input(max_observed_close_utc=_FINER_THAN_A_MICROSECOND_AFTER)]),
        f"fit_receipt_input:{SIM_INPUT}:observed_close_after_fit_end:",
    ),
    "an observed maximum after the close of the input's own earlier cutoff day": (
        _receipt_with(
            inputs=[fit_input(cutoff_iso="2026-09-15", max_observed_close_utc="2026-09-20T20:00Z")]
        ),
        f"fit_receipt_input:{SIM_INPUT}:observed_close_after_own_cutoff:",
    ),
    "one late input beside one inside the fit": (
        fit_receipt(
            _COLUMNS,
            inputs=[
                fit_input(),
                fit_input("paper_fills", max_observed_close_utc="2026-12-01T20:00Z"),
            ],
        ),
        "fit_receipt_input:paper_fills:observed_close_after_fit_end:",
    ),
    "no column map": (
        {k: v for k, v in fit_receipt(_COLUMNS).items() if k != "columns"},
        "fit_receipt_columns_missing",
    ),
    "a column map that is a list": (
        _receipt_with(columns=list(_COLUMNS)),
        "fit_receipt_columns_missing",
    ),
    "one column of the file not attributed": (
        _receipt_with(columns={c: [SIM_INPUT] for c in _COLUMNS if c != "sim_win_rate"}),
        "fit_receipt_column_unattributed:sim_win_rate",
    ),
    "a column attributed to no input": (
        fit_receipt(_COLUMNS, column_inputs={"sim_win_rate": []}),
        "fit_receipt_column_unattributed:sim_win_rate",
    ),
    "a column attributed by a bare string": (
        fit_receipt(_COLUMNS, column_inputs={"sim_win_rate": SIM_INPUT}),
        "fit_receipt_column_unattributed:sim_win_rate",
    ),
    "a column attributed to an input the receipt does not bound": (
        fit_receipt(_COLUMNS, column_inputs={"sim_win_rate": [SIM_INPUT, "paper_fills"]}),
        "fit_receipt_column_names_unknown_input:sim_win_rate:'paper_fills'",
    ),
    "a column attributed to something that is not a name": (
        fit_receipt(_COLUMNS, column_inputs={"sim_win_rate": [["nested"]]}),
        "fit_receipt_column_names_unknown_input:sim_win_rate:",
    ),
}


@pytest.mark.parametrize("case", sorted(_REFUSED_RECEIPTS))
def test_a_receipt_that_does_not_bound_every_input_refuses_the_file(
    tmp_path: Path, case: str
) -> None:
    """One defect in the receipt is enough: the whole file is refused and nothing is taken."""
    receipt, reason_start = _REFUSED_RECEIPTS[case]
    summary = write_summary(_summary_path(tmp_path), _ROWS, receipt=receipt)
    by_sym, prov = _load(summary, _calibration(tmp_path))

    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD].startswith(reason_start), prov
    assert by_sym == {"CALI": _calibration_only_row()}
    assert prov["summary_rows_taken"] == 0


def test_a_receipt_that_is_not_json_refuses_the_file(tmp_path: Path) -> None:
    summary = write_summary(_summary_path(tmp_path), _ROWS, raw_receipt="{not json")
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "unparseable_fit_receipt"
    assert by_sym == {"CALI": _calibration_only_row()}


def test_a_receipt_nested_too_deep_to_parse_refuses_the_file_as_a_receipt(tmp_path: Path) -> None:
    """The parser gives up on such a text with its own error; the reason still names the receipt."""
    summary = write_summary(_summary_path(tmp_path), _ROWS, raw_receipt="[" * 200_000)
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "unparseable_fit_receipt"
    assert by_sym == {"CALI": _calibration_only_row()}


def test_a_receipt_under_another_key_is_no_receipt(tmp_path: Path) -> None:
    """The receipt is read under its one key; a JSON written anywhere else does not pass."""
    frame = pl.DataFrame(_ROWS)
    summary = _summary_path(tmp_path)
    summary.parent.mkdir(parents=True)
    frame.write_parquet(summary, metadata={"fit_receipt": json.dumps(fit_receipt(frame.columns))})
    by_sym, prov = _load(summary, _calibration(tmp_path, accepted=False))
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "missing_fit_receipt"
    assert by_sym == {}


_ACCEPTED_BOUNDS: dict[str, dict[str, Any]] = {
    "the fit end day and its close": fit_input(max_observed_close_utc=FIT_END_CLOSE),
    "the close written with another offset": fit_input(
        max_observed_close_utc="2026-10-01T20:00:00-04:00"
    ),
    "an earlier cutoff with a maximum inside its own day": fit_input(
        cutoff_iso="2026-09-15", max_observed_close_utc="2026-09-15T20:00:00Z"
    ),
}


@pytest.mark.parametrize("case", sorted(_ACCEPTED_BOUNDS))
def test_an_input_at_the_bound_is_accepted(tmp_path: Path, case: str) -> None:
    """The bound is the playback gate's own: at the instant of the fit close is inside."""
    receipt = fit_receipt(_COLUMNS, inputs=[_ACCEPTED_BOUNDS[case]])
    summary = write_summary(_summary_path(tmp_path), _ROWS, receipt=receipt)
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED, prov
    assert by_sym["LOSR"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"


def test_the_receipts_bound_is_the_fit_close_of_the_playback_gate() -> None:
    """The fixtures' fit close is the instant the code compares with, not a copy that drifts."""
    assert scanner.STRICT_FIT_CUTOFF_ISO == "2026-10-01"
    assert int(scanner.STRICT_FIT_END_CLOSE_UTC.timestamp()) * 1_000_000_000 == (
        discovery.FIT_END_CLOSE_UTC_NS
    )
    assert scanner._parse_utc_iso_opt(FIT_END_CLOSE) == scanner.STRICT_FIT_END_CLOSE_UTC
    assert scanner.SUMMARY_RECEIPT_METADATA_KEY == RECEIPT_KEY
    assert scanner.SUMMARY_RECEIPT_SCHEMA_VERSION == RECEIPT_SCHEMA_VERSION


def test_two_inputs_both_inside_the_fit_are_accepted_with_their_own_columns(
    tmp_path: Path,
) -> None:
    receipt = fit_receipt(
        _COLUMNS,
        inputs=[
            fit_input(),
            fit_input(
                "calibration",
                cutoff_iso="2026-09-30",
                max_observed_close_utc="2026-09-30T20:00:00Z",
            ),
        ],
        column_inputs={"rth_min_trailing_pct": ["calibration"], "category": ["calibration"]},
    )
    summary = write_summary(_summary_path(tmp_path), _ROWS, receipt=receipt)
    _, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED, prov


# --------------------------------------------------------------------------------------
# A file that cannot be read
# --------------------------------------------------------------------------------------


def test_a_summary_file_that_is_not_a_parquet_is_refused_and_the_load_goes_on(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A damaged file is a refusal with its own reason, not an exception out of the scan."""
    summary = _summary_path(tmp_path)
    summary.parent.mkdir(parents=True)
    summary.write_bytes(b"this is not a parquet file")
    with caplog.at_level(logging.WARNING, logger=scanner.__name__):
        by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD].startswith("unreadable_summary_file:")
    assert prov["parquet_exists"] is True
    assert by_sym == {"CALI": _calibration_only_row()}
    assert any("unreadable_summary_file" in r.getMessage() for r in caplog.records)


def test_a_folder_that_cannot_be_looked_into_is_a_refusal_not_an_absent_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = _summary_path(tmp_path)

    def _denied(self: Path) -> bool:
        if self == summary:
            raise PermissionError("denied")
        return original(self)

    original = Path.is_file
    monkeypatch.setattr(Path, "is_file", _denied)
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "unreadable_summary_file:PermissionError"
    assert prov["parquet_exists"] is False
    assert by_sym == {"CALI": _calibration_only_row()}


def test_a_column_of_the_wrong_type_is_a_failure_of_the_file_not_of_a_row(tmp_path: Path) -> None:
    """The pre-wall filter fails on the column's type before any row is read."""
    rows = [{**row, "sim_prewall_only": "yes"} for row in _ROWS]
    summary = write_summary(_summary_path(tmp_path), rows)
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == (
        "unreadable_summary_file:InvalidOperationError"
    )
    assert by_sym == {"CALI": _calibration_only_row()}
    assert prov["summary_rows_taken"] == 0


def test_a_failure_while_the_rows_are_read_leaves_none_of_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows read before a failure are not kept beside a file reported as refused.

    Neither are the rows counted before it: a row with no simulation row comes first here and
    is counted, and the count is back at zero when the file is reported as refused.
    """
    no_simulation_row = {**_ROWS[0], "symbol": "AAAA", "sim_rows_count": 0}
    summary = write_summary(_summary_path(tmp_path), [no_simulation_row, *_ROWS])
    real = scanner._safe_finite

    def _fails_on_the_second_row(val: Any) -> float | None:
        if val == 0.012:  # LOSR's own trail, read after WINR's row is complete
            raise ValueError("a value that cannot be read")
        return real(val)

    monkeypatch.setattr(scanner, "_safe_finite", _fails_on_the_second_row)
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    # The file was read and accepted; a row of it failed. The reason says which step.
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "unreadable_summary_rows:ValueError"
    assert by_sym == {"CALI": _calibration_only_row()}, "WINR was read before the failure"
    assert prov["summary_rows_taken"] == 0
    assert prov["summary_rows_without_simulation"] == 0, "AAAA was counted before the failure"


# --------------------------------------------------------------------------------------
# No label without a simulation row, in any accepted file
# --------------------------------------------------------------------------------------


def test_a_row_with_no_simulation_row_carries_no_label_in_an_accepted_file(
    tmp_path: Path,
) -> None:
    """Whatever put the symbol into the file: no simulation row, nothing taken from the row."""
    rows = [
        {"symbol": "SIMD", "sim_rows_count": 3, "rth_min_trailing_pct": 0.011, **_WINNING},
        # In the file through its paper fills or a staged preset: no simulation row at all.
        {
            "symbol": "PAPR",
            "sim_rows_count": 0,
            "rth_min_trailing_pct": 0.012,
            "sim_win_rate": None,
            "sim_profit_factor": None,
            "sim_trades_count": None,
        },
        # Statistics on the row do not stand in for a simulation row.
        {"symbol": "STAT", "sim_rows_count": 0, "rth_min_trailing_pct": 0.013, **_WINNING},
        {"symbol": "NULL", "sim_rows_count": None, "rth_min_trailing_pct": 0.014, **_WINNING},
        # Listed in the calibration file as well: it keeps the calibration file's own row.
        {"symbol": "CALI", "sim_rows_count": 0, "rth_min_trailing_pct": 0.015, **_LOSING},
    ]
    summary = write_summary(_summary_path(tmp_path), rows)
    by_sym, prov = _load(summary, _calibration(tmp_path))

    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED
    assert prov["summary_rows_taken"] == 1
    assert prov["summary_rows_without_simulation"] == 4
    assert by_sym["SIMD"]["historical_edge_tier"] == "PROVEN_POSITIVE_EDGE"
    for sym in ("PAPR", "STAT", "NULL"):
        assert sym not in by_sym, f"{sym} has no simulation row and still got a bridge row"
    assert by_sym["CALI"] == _calibration_only_row()


def test_a_symbol_in_the_file_by_the_staging_pack_alone_carries_no_label(tmp_path: Path) -> None:
    """The real builder puts a staged symbol into the file; the bridge gives it no label.

    The summary file is built by the builder itself from generated inputs: one symbol has a
    simulation row, the other is named by the TradingView staging pack and by nothing else.
    The builder writes no receipt, so the bridge refuses its file as built. Under a receipt
    added by the test the file is taken, and the staged symbol still gets nothing.
    """
    root = tmp_path / "data-root"
    manifests = root / "manifests"
    (manifests / "tv_sota_pack").mkdir(parents=True)
    (manifests / "tv_sota_pack" / "staged_tv_presets.json").write_text(
        json.dumps({"presets": [{"symbol": "STGD"}]}), encoding="utf-8"
    )
    (manifests / "sim_backtest_coverage_manifest.json").write_text(
        json.dumps(
            {
                "empirical_backtest": {
                    "r_lock_preset": "default_tight",
                    "per_strategy": {
                        "SIMD": {
                            "closed_positions_count": 20,
                            "winning_positions": 5,
                            "losing_positions": 15,
                            "win_rate": 0.25,
                            "pnl_total_usd": -420.0,
                            "profit_factor": 0.45,
                            "bars_processed": 1000,
                        }
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    e2e_manifest.build_persymbol_e2e_manifest(data_root=root)
    summary = manifests / "persymbol_unified_summary.parquet"
    built = {row["symbol"]: row for row in pl.read_parquet(summary).to_dicts()}
    assert built["STGD"]["sim_rows_count"] == 0
    assert built["STGD"]["sim_prewall_only"] is True, "the builder's flag does not tell them apart"
    assert built["SIMD"]["sim_rows_count"] >= 1
    calibration = _calibration(tmp_path, accepted=False)

    by_sym, prov = _load(summary, calibration)
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "missing_fit_receipt"
    assert by_sym == {}

    add_fit_end_receipt(summary)
    by_sym, prov = _load(summary, calibration)
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED, prov
    assert by_sym["SIMD"]["historical_edge_tier"] == "NEGATIVE_PREWALL_EDGE"
    assert "STGD" not in by_sym
    assert prov["summary_rows_taken"] == 1
    assert prov["summary_rows_without_simulation"] == 1


def test_a_true_or_false_in_the_count_column_is_no_simulation_row(tmp_path: Path) -> None:
    rows = [{"symbol": "FLAG", "sim_rows_count": True, **_WINNING}]
    summary = write_summary(_summary_path(tmp_path), rows)
    by_sym, prov = _load(summary, _calibration(tmp_path, accepted=False))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_ACCEPTED
    assert by_sym == {}
    assert prov["summary_rows_without_simulation"] == 1


def test_an_accepted_receipt_on_a_file_with_no_simulation_count_column_is_refused(
    tmp_path: Path,
) -> None:
    """Without the column no row can show a simulation row, so the file gives nothing."""
    rows = [{k: v for k, v in row.items() if k != "sim_rows_count"} for row in _ROWS]
    summary = write_summary(_summary_path(tmp_path), rows)
    by_sym, prov = _load(summary, _calibration(tmp_path))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert prov[scanner.SUMMARY_GATE_REASON_FIELD] == "missing_column:sim_rows_count"
    assert by_sym == {"CALI": _calibration_only_row()}


# --------------------------------------------------------------------------------------
# The performance module is untouched
# --------------------------------------------------------------------------------------


def test_the_performance_module_still_takes_the_paper_cost_columns_of_a_refused_file(
    tmp_path: Path,
) -> None:
    """The bridge refuses the file; the performance module's own read of it is unchanged.

    The performance module reads the paper cost columns from the summary file only when the
    JSON beside it carries no paper rows, so the JSON here carries none.
    """
    manifest_dir = tmp_path / "manifests"
    rows = [
        {
            "symbol": "COST",
            "sim_rows_count": 1,
            **_LOSING,
            "paper_fills_count": 14,
            "paper_mean_is_bps": 13.5,
            "paper_p95_is_bps": 31.0,
            "paper_mean_markout_60s_bps": -9.25,
        },
        {
            "symbol": "IDLE",
            "sim_rows_count": 1,
            **_WINNING,
            "paper_fills_count": 0,
            "paper_mean_is_bps": None,
            "paper_p95_is_bps": None,
            "paper_mean_markout_60s_bps": None,
        },
    ]
    summary = write_summary(manifest_dir / "persymbol_unified_summary.parquet", rows, receipt=None)
    (manifest_dir / "persymbol_e2e_2020_2026_manifest.json").write_text(
        json.dumps({"postwall_paper_tca_by_symbol": {}}), encoding="utf-8"
    )

    by_sym, prov = _load(summary, _calibration(tmp_path, accepted=False))
    assert prov[scanner.SUMMARY_GATE_STATUS_FIELD] == scanner.PLAYBACK_GATE_REFUSED
    assert by_sym == {}

    telemetry = performance._collect_persymbol_telemetry(manifest_dir, {}, [])
    assert telemetry["paper_tca"] == [
        {
            "symbol": "COST",
            "fills_count": 14.0,
            "mean_is_bps": 13.5,
            "p95_is_bps": 31.0,
            "markout_60s_bps": -9.25,
        }
    ]
