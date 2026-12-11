"""Synthetic per-symbol summary parquets, with and without the fit-end receipt (Item 834).

The edge bridge takes nothing from ``persymbol_unified_summary.parquet`` unless the file's own
footer metadata carries a receipt that bounds every input of the file at the fit end. No builder
writes that receipt yet, so a test that needs an accepted summary file writes one here. The
receipt is assembled by hand, not through the scanner's reader, so a fault in the reader cannot
agree with itself.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl

RECEIPT_KEY = "tier0.persymbol-summary-fit-receipt"
RECEIPT_SCHEMA_VERSION = "tier0.persymbol-summary-fit-receipt.v1"
SIM_INPUT = "sim_backtest"
FIT_END_DAY = "2026-10-01"
# The close of the last fit session, as the playback gate bounds it.
FIT_END_CLOSE = "2026-10-02T00:00:00Z"


def fit_input(
    name: str = SIM_INPUT,
    *,
    cutoff_iso: Any = FIT_END_DAY,
    max_observed_close_utc: Any = "2026-10-01T20:00:00Z",
) -> dict[str, Any]:
    """One input of a receipt: its name, its cutoff day and its observed maximum."""
    return {
        "name": name,
        "cutoff_iso": cutoff_iso,
        "max_observed_close_utc": max_observed_close_utc,
    }


def fit_receipt(
    columns: Sequence[str],
    *,
    inputs: Sequence[Any] | None = None,
    column_inputs: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A receipt that attributes every column to the first input, unless told otherwise."""
    eff_inputs = [fit_input()] if inputs is None else list(inputs)
    first = eff_inputs[0]["name"] if eff_inputs and isinstance(eff_inputs[0], Mapping) else None
    attributed: dict[str, Any] = {col: [first] for col in columns}
    attributed.update(column_inputs or {})
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "inputs": eff_inputs,
        "columns": attributed,
    }


def with_simulation_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The rows, each stating one simulation row unless it states a count of its own."""
    return [{"sim_rows_count": 1, **row} for row in rows]


def write_summary(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    receipt: Any = "fit_end",
    raw_receipt: str | None = None,
) -> Path:
    """Write a summary parquet.

    ``receipt="fit_end"`` writes a receipt that bounds one simulation input at the fit end and
    attributes every column to it. ``receipt=None`` writes the file as today's builder does,
    with no receipt. Any other value is written as the receipt as given. ``raw_receipt`` puts a
    string under the receipt key without encoding it.
    """
    frame = pl.DataFrame(list(rows))
    metadata: dict[str, str] = {}
    if raw_receipt is not None:
        metadata[RECEIPT_KEY] = raw_receipt
    elif receipt == "fit_end":
        metadata[RECEIPT_KEY] = json.dumps(fit_receipt(frame.columns))
    elif receipt is not None:
        metadata[RECEIPT_KEY] = json.dumps(receipt)
    path.parent.mkdir(parents=True, exist_ok=True)
    if metadata:
        frame.write_parquet(path, metadata=metadata)
    else:
        frame.write_parquet(path)
    return path


def add_fit_end_receipt(path: Path) -> Path:
    """Rewrite a summary parquet in place with a fit-end receipt for all its columns.

    A file with no simulation row count of its own gets one simulation row for every symbol,
    as a hand-written fixture means it. A count the file already states is left as it is.
    """
    frame = pl.read_parquet(path)
    if "sim_rows_count" not in frame.columns:
        frame = frame.with_columns(pl.lit(1).alias("sim_rows_count"))
    frame.write_parquet(path, metadata={RECEIPT_KEY: json.dumps(fit_receipt(frame.columns))})
    return path
