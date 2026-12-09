"""Item 665 Bug 9: parked-fill resolver, caught-up cursor liveness and paper hardening."""

from __future__ import annotations

import inspect
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import duckdb
import pytest

from tier0_sota.live import paper_farm, performance, runner

LANE = "ALPACA_PA2"


def _seed_parked(db: Path, rows: list[tuple[str, str]]) -> None:
    conn = duckdb.connect(str(db))
    try:
        paper_farm.ensure_parked_fills_table(conn)
        for exec_id, tx_time in rows:
            conn.execute(
                "INSERT INTO paper_parked_fills (lane, execution_id, order_id, tx_time, reason, "
                "parked_at_utc) VALUES (?, ?, 'o1', ?, 'unattributed', ?)",
                [LANE, exec_id, tx_time, "2026-11-01T00:00:00+00:00"],
            )
    finally:
        conn.close()


def _rows(db: Path) -> dict[str, tuple[Any, ...]]:
    conn = duckdb.connect(str(db))
    try:
        return {
            str(r[0]): tuple(r[1:])
            for r in conn.execute(
                "SELECT execution_id, resolved, resolved_at_utc, resolution_reason, "
                "resolution_audit_ref FROM paper_parked_fills ORDER BY execution_id"
            ).fetchall()
        }
    finally:
        conn.close()


@pytest.fixture
def parked_db(tmp_path: Path) -> Path:
    db = tmp_path / "lane.duckdb"
    _seed_parked(
        db,
        [
            ("old-1", "2026-11-10T14:00:00+00:00"),
            ("old-2", "2026-11-11T14:00:00+00:00"),
            ("new-1", "2026-12-05T14:00:00+00:00"),
        ],
    )
    return db


def test_resolver_updates_only_rows_before_cutoff(parked_db: Path) -> None:
    now = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    out = runner.resolve_parked_fills(
        parked_db,
        lane_account=LANE.lower(),
        reason="Audit 730 cleared",
        audit_ref="AUDIT-730",
        before_utc="2026-12-01T00:00:00Z",
        now_utc=now,
    )
    assert out == ["old-1", "old-2"]
    rows = _rows(parked_db)
    assert len(rows) == 3  # never inserts or deletes
    assert rows["old-1"] == (True, now.isoformat(), "Audit 730 cleared", "AUDIT-730")
    assert rows["new-1"][1] is None  # parked after the audit stays unresolved
    conn = duckdb.connect(str(parked_db))
    try:
        assert runner._count_unresolved_parked_fills(conn, LANE) == 1
    finally:
        conn.close()


def test_resolver_is_idempotent(parked_db: Path) -> None:
    kw: dict[str, Any] = {
        "lane_account": LANE,
        "reason": "r",
        "audit_ref": "a",
        "before_utc": "2026-12-01T00:00:00+00:00",
    }
    assert runner.resolve_parked_fills(parked_db, **kw) == ["old-1", "old-2"]
    assert runner.resolve_parked_fills(parked_db, **kw) == []


@pytest.mark.parametrize(
    ("reason", "audit_ref", "before", "ids"),
    [
        ("", "AUDIT-730", "2026-12-01T00:00:00Z", None),
        ("   ", "AUDIT-730", "2026-12-01T00:00:00Z", None),
        ("why", "", "2026-12-01T00:00:00Z", None),
        ("why", "AUDIT-730", None, None),  # no selector: never sweep everything
        ("why", "AUDIT-730", "2026-12-01T00:00:00", None),  # naive timestamp
        ("why", "AUDIT-730", None, ["  "]),
    ],
)
def test_resolver_fails_closed(
    parked_db: Path, reason: str, audit_ref: str, before: str | None, ids: list[str] | None
) -> None:
    with pytest.raises(ValueError):
        runner.resolve_parked_fills(
            parked_db,
            lane_account=LANE,
            reason=reason,
            audit_ref=audit_ref,
            before_utc=before,
            activity_ids=ids,
        )
    assert all(r[1] is None for r in _rows(parked_db).values())


def test_resolver_missing_activity_id_aborts_whole_call(parked_db: Path) -> None:
    with pytest.raises(ValueError, match="missing-x"):
        runner.resolve_parked_fills(
            parked_db,
            lane_account=LANE,
            reason="r",
            audit_ref="a",
            activity_ids=["old-1", "missing-x"],
        )
    assert all(r[1] is None for r in _rows(parked_db).values())


def test_resolver_missing_db_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        runner.resolve_parked_fills(
            tmp_path / "absent.duckdb",
            lane_account=LANE,
            reason="r",
            audit_ref="a",
            before_utc="2026-12-01T00:00:00Z",
        )
    assert not (tmp_path / "absent.duckdb").exists()


def test_resolver_cli_entry_point(
    parked_db: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        [
            "runner",
            "--resolve-parked-fills",
            LANE,
            "--duckdb-path",
            str(parked_db),
            "--reason",
            "Audit 730 cleared",
            "--audit-ref",
            "AUDIT-730",
            "--activity-id",
            "old-2",
        ],
    )
    runner.main()
    out = capsys.readouterr().out
    assert '"resolved_count": 1' in out
    assert _rows(parked_db)["old-2"][0] is True


def test_resolver_cli_refuses_unknown_lane(
    parked_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "sys.argv",
        ["runner", "--resolve-parked-fills", "LIVE_X", "--duckdb-path", str(parked_db)],
    )
    with pytest.raises(PermissionError):
        runner.main()


def _cursor_db(tmp_path: Path, **cols: str | None) -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(str(tmp_path / "cur.duckdb"))
    conn.execute(
        "CREATE TABLE paper_activity_cursor (account VARCHAR PRIMARY KEY, page_token VARCHAR, "
        "updated_at_utc VARCHAR, last_tx_utc VARCHAR, last_reconcile_ok_utc VARCHAR, "
        "last_caught_up_utc VARCHAR)"
    )
    conn.execute(
        "INSERT INTO paper_activity_cursor VALUES (?, '', ?, ?, ?, ?)",
        [
            LANE,
            cols.get("updated_at_utc"),
            cols.get("last_tx_utc"),
            cols.get("last_reconcile_ok_utc"),
            cols.get("last_caught_up_utc"),
        ],
    )
    return conn


def test_cursor_liveness_includes_caught_up_stamp(tmp_path: Path) -> None:
    conn = _cursor_db(
        tmp_path,
        updated_at_utc="2026-11-01T00:00:00+00:00",
        last_caught_up_utc="2026-12-09T12:00:00+00:00",
    )
    out: dict[str, Any] = {}
    performance._populate_duckdb_counts(conn, out, date(2026, 12, 9))
    conn.close()
    assert str(out["activity_cursor_updated_at_utc"]).startswith("2026-12-09T12:00:00")


def test_cursor_liveness_failing_control_without_caught_up(tmp_path: Path) -> None:
    conn = _cursor_db(tmp_path, updated_at_utc="2026-11-01T00:00:00+00:00")
    out: dict[str, Any] = {}
    performance._populate_duckdb_counts(conn, out, date(2026, 12, 9))
    conn.close()
    assert str(out["activity_cursor_updated_at_utc"]).startswith("2026-11-01")


class _Lane:
    """Weak-referenceable stand-in for the reconcile-outcome registry."""


@pytest.mark.parametrize(
    ("outcome", "blocks"),
    [
        ({"reconcile_clean": False, "error": "unresolved_parked_fills=189"}, False),
        ({"deferred": True}, True),
        ({"zero_progress_deferral": True}, True),
        ({"backlog_remaining": True}, True),
    ],
)
def test_parked_fills_never_block_markout_refresh(outcome: dict[str, Any], blocks: bool) -> None:
    lane: Any = _Lane()
    runner._set_last_reconcile_outcome(lane, outcome)
    assert runner._reconcile_blocks_markout_refresh(lane) is blocks


def test_markout_refresh_is_bounded_newest_first() -> None:
    src = inspect.getsource(runner.refresh_markouts)
    assert "ORDER BY CAST(ts_utc AS TIMESTAMPTZ) DESC" in src
    assert runner._DEFAULT_MARKOUT_MAX_FILLS_PER_LANE == 16


def test_record_only_flag_read_from_lane_status() -> None:
    src = inspect.getsource(performance.PaperPerformanceAggregator)
    assert '"paper_breaker_record_only": True' not in src
    assert 'status.get("paper_breaker_record_only")' in src
    assert '"unresolved_parked_fills_count": parked_fills_n' in src


def test_paper_record_only_trip_falls_back_to_base_sizing() -> None:
    src = inspect.getsource(paper_farm.resolve_lane_entry_plan)
    assert "is_under_paper_breaker_override" in src
    assert "and not paper_record_only_trip" in src


def test_status_payload_exposes_cycle_fields() -> None:
    src = inspect.getsource(paper_farm.AlpacaPaperLane)
    for key in (
        "unresolved_parked_fills_count",
        "reconcile_cycle_over_budget_deferred",
        "reconcile_cycle_deferred_by_deadline",
        "reconcile_cycle_backlog_remaining",
        "reconcile_caught_up",
    ):
        assert f'"{key}"' in src
