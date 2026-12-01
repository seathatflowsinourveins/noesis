"""Tests for scoreboard entry/breaker hardening and locked monotonic trial ledger appends."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import duckdb

from tier0_sota.live.performance import PaperPerformanceAggregator
from tier0_sota.provenance import (
    append_trial_ledger_entry,
    read_trial_ledger_cumulative_k,
)


def test_scoreboard_historical_wire_entries_and_entries_60s_separation(tmp_path: Path) -> None:
    """Historical entries include wire orders (excluding EXIT/STOP) and stay separate from 60s."""
    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True)

    # PA1: paper_wire_orders has 3 entries and 2 exit/stop orders; status reports entries=1, 60s=2
    pa1_db = m_dir / "paper_lane_pa1.duckdb"
    con1 = duckdb.connect(str(pa1_db))
    try:
        con1.execute(
            "CREATE TABLE paper_wire_orders ("
            "account VARCHAR, broker_order_id VARCHAR, session VARCHAR, order_type VARCHAR)"
        )
        con1.executemany(
            "INSERT INTO paper_wire_orders VALUES (?, ?, ?, ?)",
            [
                ("ALPACA_PA1", "ord-1", "RTH", "LIMIT"),
                ("ALPACA_PA1", "ord-2", "PRE_MARKET", "LIMIT_EXTENDED"),
                ("ALPACA_PA1", "ord-3", "RTH", "MARKET"),
                ("ALPACA_PA1", "ord-4", "RTH", "STOP_LIMIT_EXIT"),
                ("ALPACA_PA1", "ord-5", "RTH", "stop_market"),
            ],
        )
    finally:
        con1.close()
    (m_dir / "alpaca_pa1_live_automation_status.json").write_text(
        json.dumps({"entries": 1, "entries_60s": 2, "orders_submitted": 2}),
        encoding="utf-8",
    )

    # PA2: paper_wire_orders absent, falls back to paper_entry_decisions
    pa2_db = m_dir / "paper_lane_pa2.duckdb"
    con2 = duckdb.connect(str(pa2_db))
    try:
        con2.execute("CREATE TABLE paper_entry_decisions (client_order_id VARCHAR, symbol VARCHAR)")
        con2.executemany(
            "INSERT INTO paper_entry_decisions VALUES (?, ?)",
            [("cid-1", "NVDA"), ("cid-2", "TQQQ")],
        )
    finally:
        con2.close()
    (m_dir / "alpaca_pa2_live_automation_status.json").write_text(
        json.dumps({"entries": 0, "entries_60s": 1}),
        encoding="utf-8",
    )

    agg = PaperPerformanceAggregator(manifest_dir=m_dir)
    pa1 = agg.collect_lane_metrics("ALPACA_PA1")
    assert pa1["duckdb_entries"] == 3
    assert pa1["entries"] == 3
    assert pa1["entries_60s"] == 2
    assert pa1["duckdb_orders"] == 5
    assert pa1["orders_submitted"] == 5

    pa2 = agg.collect_lane_metrics("ALPACA_PA2")
    assert pa2["duckdb_entries"] == 2
    assert pa2["entries"] == 2
    assert pa2["entries_60s"] == 1


def test_scoreboard_breaker_latched_fallbacks_without_paper_daily_fuse(tmp_path: Path) -> None:
    """breaker_latched triggers on breaker_tripped and +/-0.015 drawdown without DuckDB fuse."""
    m_dir = tmp_path / "manifests"
    m_dir.mkdir(parents=True)

    # PA1: explicit breaker_tripped flag with zero drawdown
    (m_dir / "alpaca_pa1_live_automation_status.json").write_text(
        json.dumps({"breaker_tripped": True, "daily_drawdown_pct": 0.0}),
        encoding="utf-8",
    )
    # PA2: positive drawdown convention (+0.015368 >= 0.015)
    (m_dir / "alpaca_pa2_live_automation_status.json").write_text(
        json.dumps({"daily_drawdown_pct": 0.015368}),
        encoding="utf-8",
    )
    # PA3: negative drawdown convention (-0.015 <= -0.015)
    (m_dir / "alpaca_pa3_live_automation_status.json").write_text(
        json.dumps({"daily_drawdown_pct": -0.015}),
        encoding="utf-8",
    )
    # IBKR: below threshold (0.014999) and no tripped flags
    (m_dir / "ibkr_du_4002_live_automation_status.json").write_text(
        json.dumps({"daily_drawdown_pct": 0.014999}),
        encoding="utf-8",
    )

    agg = PaperPerformanceAggregator(manifest_dir=m_dir)
    pa1 = agg.collect_lane_metrics("ALPACA_PA1")
    pa2 = agg.collect_lane_metrics("ALPACA_PA2")
    pa3 = agg.collect_lane_metrics("ALPACA_PA3")
    ibkr = agg.collect_lane_metrics("IBKR_DU_4002")

    assert pa1["breaker_latched"] is True
    assert pa2["breaker_latched"] is True
    assert pa3["breaker_latched"] is True
    assert ibkr["breaker_latched"] is False


def test_trial_ledger_strictly_monotonic_stale_prior_and_concurrent_appends(
    tmp_path: Path,
) -> None:
    """append_trial_ledger_entry prevents K regression under stale prior_k and concurrency."""
    ledger = tmp_path / "manifests" / "prewall_trial_ledger.jsonl"

    first = append_trial_ledger_entry(
        ledger,
        study_id="S1",
        trials_evaluated=5,
        prior_k=100,
        compounding_run_id="run-1",
    )
    assert first["record"]["prior_cumulative_K"] == 100
    assert first["record"]["cumulative_K_after"] == 105
    assert read_trial_ledger_cumulative_k(ledger) == 105

    # Stale prior_k=50 must advance from observed cumulative K (105), never regress.
    second = append_trial_ledger_entry(
        ledger,
        study_id="S2",
        trials_evaluated=3,
        prior_k=50,
        compounding_run_id="run-2",
    )
    assert second["record"]["prior_cumulative_K"] == 105
    assert second["record"]["cumulative_K_after"] == 108
    assert read_trial_ledger_cumulative_k(ledger) == 108

    # Legacy/uncounted record with cumulative_K_after=200 sets floor for later reads/writes.
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"row_type": "SNAPSHOT", "cumulative_K_after": 200}) + "\n")
    assert read_trial_ledger_cumulative_k(ledger) == 200

    n_workers = 12
    trials_per_worker = 4

    def _worker(idx: int) -> dict[str, Any]:
        return append_trial_ledger_entry(
            ledger,
            study_id=f"CONC-{idx}",
            trials_evaluated=trials_per_worker,
            prior_k=0,
            compounding_run_id=f"conc-{idx}",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(n_workers)))

    priors = sorted(int(r["record"]["prior_cumulative_K"]) for r in results)
    afters = sorted(int(r["record"]["cumulative_K_after"]) for r in results)
    expected_priors = [200 + i * trials_per_worker for i in range(n_workers)]
    expected_afters = [200 + (i + 1) * trials_per_worker for i in range(n_workers)]
    assert priors == expected_priors
    assert afters == expected_afters
    assert read_trial_ledger_cumulative_k(ledger) == 200 + n_workers * trials_per_worker
