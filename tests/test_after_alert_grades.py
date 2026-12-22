"""Synthetic one-minute SIP observations. No providers or workstation state."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Self

import pytest
from scripts import run_wsl_24x5_daemon as daemon

from tier0_sota.live.sip_outcome_grader import (
    SipAlertEvent,
    SipBar,
    compute_et_rth_close_utc,
    grade_sip_forward_outcomes,
    simulate_counterfactual_rule612_exit,
)

T = datetime(2025, 7, 3, 16, 59, tzinfo=UTC)
MINUTE = timedelta(minutes=1)


def _alert(stamp: datetime = T, **kwargs: Any) -> SipAlertEvent:
    return SipAlertEvent(
        case_id="sample", symbol="AAA", alert_ts_utc=stamp, entry_price=Decimal(100), **kwargs
    )


def _bar(stamp: datetime, **kwargs: Any) -> SipBar:
    return SipBar(symbol="AAA", bar_ts_utc=stamp, close=Decimal(100), **kwargs)


@pytest.mark.parametrize("missing", ["entry", "exit", "fee", "all", "none", "zero"])
def test_net_requires_both_spreads_and_explicit_fee(missing: str) -> None:
    normal_close = datetime(2025, 7, 2, 20, tzinfo=UTC)
    inputs = {}
    if missing not in {"entry", "all"}:
        inputs["entry_spread_bps"] = Decimal(0 if missing == "zero" else 6)
    if missing not in {"fee", "all"}:
        inputs["cost_bps_per_side"] = Decimal(0 if missing == "zero" else 1)
    spread = None if missing in {"exit", "all"} else Decimal(0 if missing == "zero" else 4)
    (out,), summary = grade_sip_forward_outcomes(
        [_alert(normal_close - MINUTE, **inputs)],
        [_bar(normal_close, spread_bps=spread)],
        mode="prewall_pit",
    )
    assert out.counterfactual_gross_return_bps == out.fwd_1m_bps == out.fwd_eod_bps == 0
    expected = {"none": Decimal(-7), "zero": Decimal(0)}.get(missing)
    assert out.net_return_bps == out.counterfactual_net_return_bps == expected
    assert summary.mean_net_expectancy_bps == expected
    assert (out.net_1m_bps, out.net_5m_bps, out.net_15m_bps, out.net_60m_bps, out.net_eod_bps) == (
        expected,
    ) * 5


def test_partial_costs_do_not_reprice_other_exits_or_the_cohort() -> None:
    known = _alert(entry_spread_bps=Decimal(6), cost_bps_per_side=Decimal(1))
    unknown = _alert().model_copy(update={"case_id": "missing"})
    bars = [_bar(T + MINUTE, spread_bps=Decimal(4))]
    exits, cohort = grade_sip_forward_outcomes([known, unknown], bars, mode="prewall_pit")
    assert simulate_counterfactual_rule612_exit(alert=known, causal_bars=bars).net_return_bps == -7
    assert [row.net_return_bps for row in exits] == [-7, None]
    assert cohort.mean_net_expectancy_bps is None and cohort.net_profit_factor is None


def test_half_day_excludes_later_stop() -> None:
    close = T + MINUTE
    assert compute_et_rth_close_utc(T) == close
    (out,), _ = grade_sip_forward_outcomes(
        [_alert()], [_bar(close), _bar(close + MINUTE, low=Decimal(90))], mode="prewall_pit"
    )
    assert out.counterfactual_exit_reason == "EOD_CLOSE"
    assert out.counterfactual_exit_ts_utc == out.fwd_60m_bar_ts_utc == close
    assert out.rth_clamped_60m and out.mae_bps == 0


@pytest.mark.parametrize(
    "stamp",
    [
        datetime(2025, 7, 4, 12, tzinfo=UTC),
        datetime(2025, 7, 2, 0, tzinfo=UTC),
        datetime(2025, 7, 5, 12, tzinfo=UTC),
        datetime(2025, 7, 2, 20, tzinfo=UTC),
        T + MINUTE,
    ],
    ids=["holiday", "2000-new-york", "weekend", "normal-close", "at-close"],
)
def test_no_session_has_no_close(stamp: datetime) -> None:
    alert = _alert(stamp)
    bars = [_bar(stamp + MINUTE, low=Decimal(90))]
    assert compute_et_rth_close_utc(stamp) is None
    (out,), _ = grade_sip_forward_outcomes([alert], bars, mode="prewall_pit")
    assert out.rth_close_utc is None and out.right_censored and out.fwd_eod_bps is None
    assert (
        simulate_counterfactual_rule612_exit(alert=alert, causal_bars=bars).exit_reason == "NO_BARS"
    )


@pytest.mark.parametrize(
    ("day", "hour", "minute", "second", "end"),
    [
        (2, 2, 0, 0, 16),
        (2, 4, 0, 0, 16),
        (2, 8, 0, 0, 16),
        (2, 9, 29, 59, 16),
        (2, 9, 30, 0, 16),
        (3, 8, 0, 0, 13),
    ],
    ids=["0200", "0400", "0800", "092959", "0930", "half-day-0800"],
)
def test_alert_before_close_gets_same_day_close_and_path(
    day: int, hour: int, minute: int, second: int, end: int
) -> None:
    stamp = datetime(2025, 7, day, hour + 4, minute, second, tzinfo=UTC)
    close = datetime(2025, 7, day, end + 4, tzinfo=UTC)
    assert compute_et_rth_close_utc(stamp) == close
    first_open = stamp.replace(second=0) + (MINUTE if second else timedelta())
    bars = [
        _bar(first_open, high=Decimal(120), low=Decimal(80)),
        _bar(first_open + MINUTE, high=Decimal(101), low=Decimal(97)),
        _bar(stamp.replace(second=0) + 5 * MINUTE),
        _bar(close),
    ]
    (out,), _ = grade_sip_forward_outcomes([_alert(stamp)], bars, mode="prewall_pit")
    assert out.rth_close_utc == close and not out.right_censored
    assert out.fwd_5m_bps == out.fwd_eod_bps == 0
    assert (out.mfe_bps, out.mae_bps) == (100, -300)
    assert out.counterfactual_exit_reason == "RULE_612_STOP"
    assert out.counterfactual_exit_ts_utc == first_open + MINUTE


def test_straddling_bar_is_close_only_for_horizons_and_excluded_from_path() -> None:
    alert = _alert(T - timedelta(seconds=30))
    bars = [_bar(T, high=Decimal(110), low=Decimal(90)), _bar(T + MINUTE)]
    (out,), _ = grade_sip_forward_outcomes([alert], bars, mode="prewall_pit")
    assert out.fwd_1m_bps == 0
    assert out.mfe_bps == out.mae_bps == 0
    assert (
        simulate_counterfactual_rule612_exit(alert=alert, causal_bars=bars).exit_reason
        == "EOD_CLOSE"
    )


def test_daemon_preserves_active_and_pending_ohlc(monkeypatch: pytest.MonkeyPatch) -> None:
    class Bars:
        def get_stock_bars(self, request_params: Any) -> dict[str, Any]:
            return {
                sym: [
                    dict(t=stamp.isoformat(), o=99, h=101, l=97, c=100, v=10)
                    for stamp in (T - timedelta(days=1), T)
                ]
                for sym in request_params.symbol_or_symbols
            }

    monkeypatch.setattr(daemon, "resolve_alpaca_env_creds", lambda _: ("fake", "fake"))
    _, active = daemon.fetch_alpaca_sip_bars(
        ["AAA", "BBB", "CCC", "DDD", "EEE"],
        now_utc=T + MINUTE,
        previous_close=datetime(2025, 7, 2, 20, tzinfo=UTC),
        bars_client_factory=lambda *_: Bars(),
    )
    pending = daemon._fetch_pending_grading_sip_bars(
        ["AAA"],
        now_utc=T + MINUTE,
        earliest_bar_utc=T - MINUTE,
        client=Bars(),
    )
    for batch in (active, pending):
        bar = next(b for b in batch if b.symbol == "AAA" and b.bar_ts_utc == T)
        assert (bar.open, bar.high, bar.low, bar.close) == (99, 101, 97, 100)
        (out,), _ = grade_sip_forward_outcomes(
            [_alert()], daemon._closed_sip_bars(batch, T + MINUTE), mode="prewall_pit"
        )
        assert out.counterfactual_exit_reason == "RULE_612_STOP"
        assert out.counterfactual_gross_return_bps == -200
        assert out.net_return_bps is None


def test_grades_page_distinguishes_open_empty_unreadable_and_gross_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from tier0_sota.openbb_backend import main

    db = tmp_path / "alerts.sqlite3"
    monkeypatch.setattr(main, "_resolve_alert_ledger_sqlite_path", lambda: db)
    client = TestClient(main.app)
    monkeypatch.setattr(main, "datetime", _AtAlert)

    def row() -> dict[str, Any]:
        response = client.get("/tier0/sip-alert-grades")
        assert response.status_code == 200
        data = response.json()
        assert {"Gross (bps)", "Side", "Session"} <= {
            col["headerName"] for col in data["columnDefs"]
        }
        (single,) = data["rowData"]
        return single

    assert row() == {"status": "unavailable (unreadable ledger)"}
    assert not db.exists()
    db.write_bytes(b"corrupt")
    assert row() == {"status": "unavailable (unreadable ledger)"}
    db.unlink()
    ledger = daemon.AppendOnlyAlertLedger(db)
    assert row() == {"status": "unavailable (no alerts)"}
    alert = _alert()
    ledger.append_alerts(
        records=[(alert, {})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=T,
    )
    pending = row()
    assert pending["status"] == "open alert"
    assert (pending["side"], pending["session"]) == ("LONG", "regular session")
    with closing(sqlite3.connect(db)) as con, con:
        for invalid in ("", "unexpected"):
            con.execute("UPDATE alert_grading_queue SET side=?", (invalid,))
            con.commit()
            assert row()["side"] == "unknown"
        con.execute("UPDATE alert_grading_queue SET side='LONG'")
    assert pending["gross_bps"] == pending["net_bps"] == "unavailable"
    outcomes, _ = grade_sip_forward_outcomes([alert], [_bar(T + MINUTE)], mode="prewall_pit")
    assert ledger.record_graded_outcomes(outcomes, graded_at_utc=T + MINUTE) == 1
    monkeypatch.setattr(main, "datetime", datetime)
    graded = row()
    assert graded["status"] == "bar-close grade, not yet checked, not E56"
    assert Decimal(graded["gross_bps"]) == 0 and graded["net_bps"] == "unavailable"
    with closing(sqlite3.connect(db)) as con, con:
        for field, alternate in [
            ("side", ""),
            ("side", "SHORT"),
            ("symbol", "BBB"),
            ("entry_price", "99"),
            ("right_censored", 1),
            ("alert_ts_utc", (T - MINUTE).isoformat()),
        ]:
            con.execute(f"UPDATE alert_grading_queue SET {field}=?", (alternate,))  # noqa: S608
            con.commit()
            damaged = row()
            assert damaged["status"] == "unavailable (inconsistent ledger)"
            if alternate == "":
                assert damaged["side"] == "unknown" and damaged["gross_bps"] == "unavailable"
            con.execute(
                "UPDATE alert_grading_queue SET side='LONG', symbol='AAA', entry_price='100', "
                "right_censored=0, alert_ts_utc=?",
                (T.isoformat(),),
            )
            con.commit()
        con.execute("UPDATE alert_horizon_outcomes SET fwd_bps='20' WHERE horizon='5m'")
    assert row()["status"] == "unavailable (inconsistent ledger)"
    db.unlink()
    assert row() == {"status": "unavailable (unreadable ledger)"}


@pytest.mark.parametrize(
    ("day", "hour", "side", "session", "gross"),
    [
        (2, 8, "LONG", "before open", 100),
        (2, 10, "LONG", "regular session", 100),
        (2, 10, "SHORT", "regular session", -100),
        (2, 17, "LONG", "after close", None),
        (3, 13, "SHORT", "after close", None),
        (4, 8, "LONG", "no session", None),
    ],
    ids=["premarket", "regular-long", "regular-short", "after-close", "half-day-close", "holiday"],
)
def test_page_shows_side_session_and_signed_grade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    day: int,
    hour: int,
    side: str,
    session: str,
    gross: int | None,
) -> None:
    from tier0_sota.openbb_backend import main

    stamp = datetime(2025, 7, day, hour + 4, tzinfo=UTC)
    alert = _alert(stamp, side=side)
    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(main, "_resolve_alert_ledger_sqlite_path", lambda: ledger.db_path)
    ledger.append_alerts(
        records=[(alert, {})],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=stamp,
    )
    bars = [SipBar(symbol="AAA", bar_ts_utc=stamp + 5 * MINUTE, close=Decimal(101))]
    outcomes, _ = grade_sip_forward_outcomes([alert], bars, mode="prewall_pit")
    assert ledger.record_graded_outcomes(outcomes, graded_at_utc=stamp + 5 * MINUTE) == 1
    (row,) = main.sip_alert_grades()["rowData"]
    assert (row["side"], row["session"]) == (side, session)
    if gross is None:
        assert row["gross_bps"] == "unavailable"
        assert row["status"] == "unavailable (right censored)"
    else:
        assert Decimal(row["gross_bps"]) == gross
        assert row["status"] == "bar-close grade, not yet checked, not E56"


@pytest.mark.parametrize("day", [2, 3, 4], ids=["normal", "half-day", "holiday"])
def test_old_premarket_receipt_counts_only_with_matching_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, day: int
) -> None:
    from tier0_sota.live import sip_outcome_grader as grader
    from tier0_sota.openbb_backend import main

    stamp = datetime(2025, 7, day, 12, tzinfo=UTC)
    at = stamp + 5 * MINUTE
    alert = _alert(stamp)
    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "alerts.sqlite3")
    monkeypatch.setattr(main, "_resolve_alert_ledger_sqlite_path", lambda: ledger.db_path)
    with monkeypatch.context() as old:
        for module in (grader, daemon):
            old.setattr(module, "compute_et_rth_close_utc", lambda ts: ts.replace(hour=20))
        ledger.append_alerts(
            records=[(alert, {})],
            emitted_at_utc=stamp,
            mode="prospective_paper",
            feed="alpaca_sip",
            scan_code_digest="a" * 64,
        )
        outcomes, _ = grade_sip_forward_outcomes([alert], [_bar(at)], mode="prewall_pit")
        assert ledger.record_graded_outcomes(outcomes, graded_at_utc=at) == 1

    summary = ledger.summarize_committed_outcomes(mode="prospective_paper", feed="alpaca_sip")
    (row,) = main.sip_alert_grades()["rowData"]
    if day == 2:
        assert summary.horizon_5m.n_graded == 1
        assert ledger.list_pending_symbols_and_earliest_ts(mode="prospective_paper") == (
            ("AAA",),
            stamp,
        )
        assert row["status"] == "bar-close grade, not yet checked, not E56"
        assert row["session"] == "before open" and Decimal(row["gross_bps"]) == 0
    else:
        assert summary.horizon_5m.n_graded == 0
        assert row["status"] == "old grade, fixed 16:00 close, not used"
        assert row["gross_bps"] == row["net_bps"] == "unavailable"

    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        db.execute("UPDATE alert_horizon_outcomes SET fwd_bps='1' WHERE horizon='5m'")
    (contradiction,) = main.sip_alert_grades()["rowData"]
    assert contradiction["status"] == "unavailable (inconsistent ledger)"


def test_shared_gate_matches_base_for_radar_and_paper_cases() -> None:
    """Whole raw and parsed results from 121cdb30, including eligibility and reasons."""
    from tests.test_wave2_after_alert_live_rank_finos629b_mcp16906 import (
        _make_deterministic_clock_pair,
    )

    from tier0_sota.live.after_alert_manifest import (
        evaluate_shared_ranking_gate_unified,
        parse_shared_ranking_gate_result,
    )
    from tier0_sota.live.ranking_contract import RISK_KERNEL_SHA256, WHOLE_MARKET_MOVERS_SCHEMA

    digest = "a" * 64
    clock, observer = _make_deterministic_clock_pair(T, digest)
    common = dict(
        generated_at_utc=T.isoformat(),
        scan_code_digest=digest,
        scan_clock_evidence=clock,
        paper_only=True,
        live_execution_enabled=False,
    )
    candidate = dict(
        symbol="AAA",
        grand_rank=1,
        grand_rank_score=91.0,
        side="LONG",
        eligible=True,
        extreme_mover_eligible=True,
    )
    ranking = dict(
        common,
        schema_version="tier0.grand-market-ranking.v1",
        risk_kernel_sha256=RISK_KERNEL_SHA256,
        universe_scanned=50,
        top_candidates=[candidate],
        disarmed_symbols=[],
        disarmed_candidates=[],
    )
    movers = dict(
        common,
        schema_version=WHOLE_MARKET_MOVERS_SCHEMA,
        active_session="RTH",
        entries=[dict(symbol="AAA", last_price=100.0, extreme_mover_eligible=True)],
    )
    cases = [
        {},
        {"disarmed_symbols": ["AAA"]},
        {"tracks": {"early_ignition": [False]}},
        {"leaders": [{"symbol": "AAA", "disarm_reasons": ["DILUTION_RISK"]}]},
        {"grand_market_ranking": dict(ranking, top_candidates=[])},
    ]
    results = []
    for patch in cases:
        raw = evaluate_shared_ranking_gate_unified(
            ranking_doc=ranking,
            movers_doc={**movers, **patch},
            observed_clock=observer,
            expected_code_digest=digest,
        )
        parsed = parse_shared_ranking_gate_result(raw)
        results.append((raw, parsed))
    assert results[0][0]["rows"][0]["eligible"] is True
    # R17 and R19 were previously exercised only through the removed projection.
    for invalid in (False, [], 42, "bad"):
        for observed in (None, observer):
            bad: Any = invalid
            rejected = evaluate_shared_ranking_gate_unified(
                ranking_doc=bad,
                movers_doc=movers,
                observed_clock=observed,
                expected_code_digest=digest,
            )
            assert rejected["source_unavailable_reason"] == "UNAVAILABLE_INVALID"
            assert parse_shared_ranking_gate_result(rejected)["source_available"] is False
    from unittest.mock import patch

    from tier0_sota.live import after_alert_manifest as gate

    with patch.object(
        gate, "evaluate_shared_ranking_gate", wraps=gate.evaluate_shared_ranking_gate
    ) as native:
        as_tuple = evaluate_shared_ranking_gate_unified(
            ranking_doc=dict(ranking, top_candidates=(candidate,)),
            movers_doc=movers,
            observed_clock=observer,
            expected_code_digest=digest,
        )
        assert native.call_args.kwargs["ranking_doc"]["top_candidates"] == [candidate]
    assert as_tuple == results[0][0]
    assert (
        parse_shared_ranking_gate_result(
            dict(results[0][0], source_unavailable_reason="UNAVAILABLE_INVALID")
        )["source_available"]
        is False
    )
    wire = json.dumps(results, default=sorted, sort_keys=True, separators=(",", ":"))
    assert (
        hashlib.sha256(wire.encode()).hexdigest()
        == "5ebe17798da9beb383d6fd4cb647f76fc439634198745ffa549308abd3da5a92"
    )


@pytest.mark.parametrize("hour", [13, 16], ids=["premarket", "half-day"])
def test_old_close_cannot_block_new_alerts_or_resume_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hour: int
) -> None:
    from tier0_sota.live import sip_outcome_grader as grader

    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "advisory.sqlite3")
    stamp = T.replace(hour=hour, minute=0)
    event = _alert(stamp)
    feed = "offline_synthetic"
    with monkeypatch.context() as old:
        # Reproduce a partial receipt made under the previous fixed-close rule.
        for module in (grader, daemon):
            old.setattr(module, "compute_et_rth_close_utc", lambda ts: ts.replace(hour=20))
        ledger.append_alerts(
            records=[(event, {})],
            emitted_at_utc=stamp,
            mode="prewall_pit",
            feed=feed,
            scan_code_digest="a" * 64,
        )
        at = stamp + 5 * MINUTE
        outcomes, _ = grade_sip_forward_outcomes([event], [_bar(at)], mode="prewall_pit")
        assert ledger.record_graded_outcomes(outcomes, graded_at_utc=at) == 1

    fresh = _alert().model_copy(update={"case_id": "fresh", "symbol": "BBB"})
    assert (
        ledger.append_alerts(
            records=[(fresh, {})],
            emitted_at_utc=T,
            mode="prewall_pit",
            feed=feed,
            scan_code_digest="b" * 64,
        )
        == 1
    )
    assert ledger.list_pending_symbols_and_earliest_ts(mode="prewall_pit") == (("BBB",), T)
    pending, _, _ = ledger.load_mature_alerts_for_grading(
        mode="prewall_pit", eval_now_utc=T + MINUTE, max_bar_ts_utc=T + MINUTE
    )
    assert [item.case_id for item in pending] == ["fresh"]
    with pytest.raises(RuntimeError, match="Cannot extend a superseded SIP grade"):
        ledger.record_graded_outcomes(outcomes, graded_at_utc=T + MINUTE)
    summary = ledger.summarize_committed_outcomes(mode="prewall_pit", feed=feed)
    assert summary.n_total == 2 and summary.horizon_5m.n_graded == 0
    assert summary.n_horizon_shortfall == 1
    with closing(sqlite3.connect(ledger.db_path)) as db:
        assert db.execute("SELECT case_id, status FROM alert_horizon_outcomes").fetchall() == [
            ("sample", "GRADED")
        ]


class _AtAlert(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> Self:
        return cls.fromtimestamp(T.timestamp(), tz=tz)


def test_disarm_clears_both_side_permissions(monkeypatch: pytest.MonkeyPatch) -> None:
    from tier0_sota.live import after_alert_manifest as gate

    row = dict(symbol="AAA", eligible=True, entry_authorized_by_side={"LONG": True, "SHORT": True})
    monkeypatch.setattr(gate, "evaluate_shared_ranking_gate", lambda **_: {"rows": [row]})
    result = gate.evaluate_shared_ranking_gate_unified(
        ranking_doc={}, movers_doc={"disarmed_symbols": ["AAA"]}
    )
    assert result["rows"][0]["entry_authorized_by_side"] == {"LONG": False, "SHORT": False}


@pytest.fixture
def old_ledger(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Unedited rows from 121cdb30 append_alerts and record_graded_outcomes at +5m."""
    from tier0_sota.openbb_backend import main

    path = tmp_path / "legacy.sqlite3"
    daemon.AppendOnlyAlertLedger(path)
    source = Path(__file__).parent / "fixtures" / "alert-ledger-121cdb30.json"
    tables = json.loads(source.read_text())
    with closing(sqlite3.connect(path)) as db, db:
        for table in ("alerts", "alert_grading_queue", "alert_horizon_outcomes"):
            rows = tables[table]
            placeholders = ",".join("?" for _ in rows[0])
            db.executemany(
                f"INSERT INTO {table} VALUES ({placeholders})",  # noqa: S608
                [tuple(r.values()) for r in rows],
            )

    class OldClock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> Self:
            return cls(2025, 12, 26, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(main, "datetime", OldClock)
    monkeypatch.setattr(main, "_resolve_alert_ledger_sqlite_path", lambda: path)
    return path


def _page() -> dict[str, Any]:
    from tier0_sota.openbb_backend import main

    return {r["symbol"]: r for r in main.sip_alert_grades()["rowData"]}


def test_real_121cdb30_records(old_ledger: Path) -> None:
    rows = _page()
    for symbol in ("CLOSE", "LATE", "NIGHT"):
        assert rows[symbol]["status"] == "unavailable (right censored)"
    for symbol in ("PRE", "REG"):
        assert rows[symbol]["gross_bps"] == "25.00"
    assert rows["HOL"]["status"] == "old grade, fixed 16:00 close, not used"
    with closing(sqlite3.connect(old_ledger)) as db, db:
        db.execute("UPDATE alert_grading_queue SET right_censored=1 WHERE case_id='PRE'")
        db.execute("UPDATE alert_grading_queue SET right_censored=0 WHERE case_id='LATE'")
        db.execute("""UPDATE alert_grading_queue SET outcome_json=json_set(outcome_json,
            '$.sip_forward_outcome.rth_close_utc', NULL) WHERE case_id='NIGHT'""")
    damaged = _page()
    for symbol in ("PRE", "LATE", "NIGHT"):
        assert damaged[symbol]["status"] == "unavailable (inconsistent ledger)"


def test_old_record_without_sip_is_distinct(old_ledger: Path) -> None:
    with closing(sqlite3.connect(old_ledger)) as db, db:
        db.execute("""UPDATE alert_grading_queue SET outcome_json=json_remove(outcome_json,
            '$.sip_forward_outcome') WHERE case_id='REG'""")
    assert _page()["REG"]["status"] == "old record without a grade"


@pytest.mark.parametrize("damage", ["broken", "duplicate", "outside"])
def test_broken_row_does_not_hide_neighbors(old_ledger: Path, damage: str) -> None:
    with closing(sqlite3.connect(old_ledger)) as db, db:
        if damage == "outside":
            db.execute(
                "UPDATE alert_grading_queue SET alert_ts_utc='1900-01-01T15:00:00Z' "
                "WHERE case_id='REG'"
            )
        else:
            db.execute(
                "UPDATE alert_grading_queue SET outcome_json=? WHERE case_id='REG'",
                ("{" if damage == "broken" else '{"x":1,"x":2}',),
            )
    rows = _page()
    assert len(rows) == 6 and rows["REG"]["status"] == "unreadable record"
    assert rows["PRE"]["gross_bps"] == "25.00"


@pytest.mark.parametrize("fault", ["premature", "future", "early-bar", "clamp", "wrong-close"])
def test_grade_rejects_invalid_evidence(old_ledger: Path, fault: str) -> None:
    with closing(sqlite3.connect(old_ledger)) as db, db:
        doc = json.loads(
            db.execute(
                "SELECT outcome_json FROM alert_grading_queue WHERE case_id='REG'"
            ).fetchone()[0]
        )
        obs = doc["horizons"]["5m"]
        if fault == "premature":
            obs["recorded_at_utc"] = "2025-12-16T15:04:59+00:00"
        elif fault == "future":
            obs["recorded_at_utc"] = "2025-12-27T00:00:00+00:00"
        elif fault == "early-bar":
            obs["bar_ts_utc"] = "2025-12-16T15:03:59+00:00"
        elif fault == "clamp":
            obs["rth_clamped"] = True
        else:
            doc["sip_forward_outcome"]["rth_close_utc"] = "2025-12-16T22:00:00Z"
        db.execute(
            "UPDATE alert_grading_queue SET outcome_json=? WHERE case_id='REG'", (json.dumps(doc),)
        )
        db.execute(
            """UPDATE alert_horizon_outcomes SET outcome_json=?,recorded_at_utc=?
                    WHERE case_id='REG' AND horizon='5m'""",
            (json.dumps(obs), obs["recorded_at_utc"]),
        )
    assert _page()["REG"]["status"] == "unavailable (inconsistent ledger)"
    if fault == "wrong-close":
        with pytest.raises(RuntimeError, match="Corrupt stored SIP session close"):
            daemon.AppendOnlyAlertLedger(old_ledger).summarize_committed_outcomes(
                mode="prospective_paper"
            )


@pytest.mark.parametrize("scope", ["newest", "mode", "feed"])
def test_latest_hundred_only_from_advisory_sip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    from tier0_sota.openbb_backend import main

    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "alerts.db")
    monkeypatch.setattr(main, "_resolve_alert_ledger_sqlite_path", lambda: ledger.db_path)
    records = [
        (_alert(T - i * MINUTE).model_copy(update={"case_id": str(i), "symbol": f"S{i}"}), {})
        for i in range(103)
    ]
    ledger.append_alerts(
        records=records,
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=T,
    )
    with closing(sqlite3.connect(ledger.db_path)) as db, db:
        if scope == "mode":
            db.execute("UPDATE alert_grading_queue SET mode='prewall_pit' WHERE case_id='0'")
        elif scope == "feed":
            db.execute("UPDATE alert_grading_queue SET feed='offline_synthetic' WHERE case_id='0'")
    offset = int(scope != "newest")
    assert list(_page()) == [f"S{i}" for i in range(offset, 100 + offset)]


def test_missing_five_minute_bar_and_rounded_gross(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tier0_sota.openbb_backend import main

    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "grades.db")
    monkeypatch.setattr(main, "_resolve_alert_ledger_sqlite_path", lambda: ledger.db_path)
    start = T - 120 * MINUTE
    alerts = [
        _alert(start).model_copy(update={"case_id": s, "symbol": s}) for s in ("AAA", "BBB", "CCC")
    ]
    ledger.append_alerts(
        records=[(a, {}) for a in alerts],
        mode="prospective_paper",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=start,
    )
    bars = [_bar(start + i * MINUTE) for i in (15, 60)]
    bars.append(
        SipBar(symbol="BBB", bar_ts_utc=start + 5 * MINUTE, close=Decimal("100.72999901351484"))
    )
    outcomes, _ = grade_sip_forward_outcomes(alerts, bars, mode="prewall_pit")
    ledger.record_graded_outcomes(outcomes, graded_at_utc=T)
    rows = _page()
    assert rows["AAA"]["status"] == "missing 5m bar (15m, 60m graded)"
    assert rows["CCC"]["status"] == "missing 5m bar"
    assert rows["BBB"]["gross_bps"] == "73.00"
    with closing(sqlite3.connect(ledger.db_path)) as db:
        value = db.execute(
            "SELECT fwd_bps FROM alert_horizon_outcomes WHERE case_id='BBB'"
        ).fetchone()[0]
        assert Decimal(value) == outcomes[1].fwd_5m_bps and Decimal(value) != 73


def test_unfinished_minute_cannot_be_graded() -> None:

    bar = _bar(T, open=Decimal(99), high=Decimal(101), low=Decimal(97))
    assert daemon._closed_sip_bars([bar], T + MINUTE - timedelta(microseconds=1)) == []
    assert len(daemon._closed_sip_bars([bar], T + MINUTE)) == 1


def test_input_digest_covers_each_ohlc_field() -> None:
    import polars as pl

    bar = _bar(T, open=Decimal(99), high=Decimal(101), low=Decimal(97))
    frame = pl.DataFrame({"bar_ts_utc": [T], "symbol": ["AAA"]})
    digests = {
        daemon._compute_input_provenance(frame, [b])[0]
        for b in [
            bar,
            *(
                bar.model_copy(update={k: Decimal(v)})
                for k, v in [("open", 98), ("high", 102), ("low", 96), ("close", 101)]
            ),
        ]
    }
    assert len(digests) == 5


def test_offline_excursions_stop_at_half_day_close() -> None:
    from tier0_sota.live.alert_after_manifest import AlertAfterBar, _compute_excursions_and_reversal

    (out,), _ = grade_sip_forward_outcomes([_alert()], [_bar(T + MINUTE)], mode="prewall_pit")
    bars = [
        AlertAfterBar(symbol="AAA", bar_ts_utc=T + MINUTE * i, close=Decimal(price))
        for i, price in [(1, 101), (2, 110)]
    ]
    result, _ = _compute_excursions_and_reversal(
        alert_ts_utc=T,
        side="LONG",
        entry_price=Decimal(100),
        stop_price=Decimal(98),
        outcome=out,
        causal_bars=bars,
    )
    assert result.mfe_bps is not None and Decimal(result.mfe_bps) == 100


def test_pending_ohlc_rejections_preserve_missing_horizon(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    start = T - 90 * MINUTE
    good = dict(o=100, h=101, l=99, c=100)

    class Client:
        def get_stock_bars(self, request: Any) -> dict[str, Any]:
            rows = [dict(good, t=(start + i * MINUTE).isoformat()) for i in range(15)]
            for i, key in enumerate(("o", "h", "l")):
                del rows[i][key]
            rows[4]["h"] = 99
            rows[5]["l"] = 101
            rows[6]["o"] = 120
            return {"AAA": rows}

    rejected: set[tuple[str, datetime]] = set()
    bars = daemon._fetch_pending_grading_sip_bars(
        ["AAA"], now_utc=T, earliest_bar_utc=start, client=Client(), rejected_closes=rejected
    )
    assert json.loads(capsys.readouterr().err) == {"pending_ohlc_rejected": {"AAA": 6}}
    assert len(bars) == 9 and rejected == {("AAA", start + i * MINUTE) for i in [1, 2, 3, 5, 6, 7]}
    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "pending.db")
    event = _alert(start)
    ledger.append_alerts(
        records=[(event, {})],
        mode="prewall_pit",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=start,
    )
    outcomes, _ = grade_sip_forward_outcomes(
        [event], daemon._closed_sip_bars(bars, T), mode="prewall_pit"
    )
    assert outcomes[0].fwd_5m_bar_ts_utc == start + 4 * MINUTE
    ledger.record_graded_outcomes_detailed(outcomes, graded_at_utc=T, rejected_closes=rejected)
    summary = ledger.summarize_committed_outcomes(mode="prewall_pit")
    assert summary.horizon_5m.n_graded == 0 and summary.horizon_15m.n_graded == 1
    retry, _ = grade_sip_forward_outcomes([event], [_bar(start + 5 * MINUTE)], mode="prewall_pit")
    assert ledger.record_graded_outcomes(retry, graded_at_utc=T + MINUTE) == 1
    assert ledger.summarize_committed_outcomes(mode="prewall_pit").horizon_5m.n_graded == 1
    good["c"] = 0
    with pytest.raises(daemon.AlpacaSipBarsError, match="invalid c"):
        daemon._fetch_pending_grading_sip_bars(
            ["AAA"], now_utc=T, earliest_bar_utc=start, client=Client()
        )


def test_validation_caches_only_session_dates_and_parses_queue_once(old_ledger: Path) -> None:
    from unittest.mock import patch

    ledger = daemon.AppendOnlyAlertLedger(old_ledger)
    daemon._session_close.cache_clear()
    with patch.object(
        daemon, "_parse_strict_json_object", wraps=daemon._parse_strict_json_object
    ) as parse:
        ledger.summarize_committed_outcomes(mode="prospective_paper")
        queue_reads = [
            c
            for c in parse.call_args_list
            if c.kwargs["field_name"].startswith("alert_grading_queue.outcome_json")
        ]
        assert len(queue_reads) == 6
    info = daemon._session_close.cache_info()
    assert info.misses == 2 and info.maxsize is not None
    with closing(sqlite3.connect(old_ledger)) as db, db:
        db.execute("UPDATE alert_grading_queue SET outcome_json='{' WHERE case_id='REG'")
    with pytest.raises(RuntimeError, match="outcome_json"):
        ledger.summarize_committed_outcomes(mode="prospective_paper")


# Monday at 15:45 New York. The prior-close lookback contains this minute
# until the following Tuesday's close.
_BAD_OPEN = datetime(2025, 12, 22, 20, 45, tzinfo=UTC)
_SYMBOLS = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")


class _MinuteClient:
    def __init__(self, active: str, pending: str) -> None:
        self.active = active
        self.pending = pending

    def get_stock_bars(self, request_params: Any) -> dict[str, Any]:
        start = request_params.start.replace(tzinfo=UTC)
        end = request_params.end.replace(tzinfo=UTC).replace(second=0, microsecond=0)
        response = {}
        symbols = request_params.symbol_or_symbols
        for i, symbol in enumerate(symbols):
            rows = []
            # Previous close, recent ranking history and the original alert window.
            times = {
                start,
                *(end - n * MINUTE for n in range(1, 17)),
                *(_BAD_OPEN + n * MINUTE for n in range(-6, 15)),
            }
            for stamp in sorted(t for t in times if start <= t < end):
                price = 100 + i + (i + 1) * stamp.minute / 100
                row = dict(
                    t=stamp.isoformat(),
                    o=price,
                    h=price + 1,
                    l=price - 1,
                    c=price,
                    v=2000 + i,
                    vw=price,
                )
                if symbol == "AAA" and stamp == _BAD_OPEN:
                    action = self.pending if len(symbols) == 1 else self.active
                    if action == "omit":
                        continue
                    if action in ("o", "h", "l"):
                        del row[action]
                    if action == "bad":
                        row["h"] = price - 0.1
                    if action == "corrected":
                        rows.append(dict(row, h=price - 0.1))
                rows.append(row)
            response[symbol] = rows
        return response


@pytest.fixture
def advisory_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> Any:
    from functools import partial

    from tier0_sota.live import sip_outcome_grader

    # The SIP CLI requires prospective mode. Move its start with the synthetic
    # clock so the entire fixture stays before the research cutoff.
    monkeypatch.setattr(
        sip_outcome_grader, "PROSPECTIVE_PAPER_START_UTC", _BAD_OPEN - timedelta(days=7)
    )

    class ClockType(type):
        def __instancecheck__(cls, obj: object) -> bool:
            return isinstance(obj, datetime)

    monkeypatch.setattr(daemon, "resolve_alpaca_env_creds", lambda *_: ("fake", "fake"))
    monkeypatch.setattr(
        daemon,
        "run_once",
        partial(
            daemon.run_once,
            sec_offline_filings={s: [] for s in _SYMBOLS},
            scan_code_digest="1" * 64,
        ),
    )

    def invoke(when: datetime, *, active: str, pending: str | None) -> tuple[str, dict[str, str]]:
        class Clock(datetime, metaclass=ClockType):
            @classmethod
            def now(cls, tz: Any = None) -> Self:
                return cls.fromtimestamp(when.timestamp(), tz)

        monkeypatch.setattr(daemon, "datetime", Clock)
        monkeypatch.setattr(
            daemon, "_default_bars_client", lambda *_: _MinuteClient(active, pending or "omit")
        )
        monkeypatch.setattr(
            daemon,
            "fetch_alpaca_sip_nbbo_quotes",
            lambda symbols, **_: (
                {s: 3.0 for s in symbols},
                {s: when - timedelta(milliseconds=100) for s in symbols},
            ),
        )
        db = tmp_path / daemon.ALERT_LEDGER_FILENAME
        if pending:
            alert = _alert(_BAD_OPEN - 4 * MINUTE)
            daemon.AppendOnlyAlertLedger(db).append_alerts(
                records=[(alert, {})],
                mode="prospective_paper",
                feed="alpaca_sip",
                scan_code_digest="a" * 64,
                emitted_at_utc=alert.alert_ts_utc,
            )
        rc = daemon.main(
            [
                "--once",
                "--bars-source",
                "alpaca_sip",
                "--manifest-dir",
                str(tmp_path),
                "--symbols",
                ",".join(_SYMBOLS),
            ]
        )
        err = capsys.readouterr().err
        assert rc == 0, err
        assert (tmp_path / daemon.MANIFEST_FILENAME).is_file()
        with closing(sqlite3.connect(db)) as con:
            grades = dict(
                con.execute(
                    "SELECT horizon, status FROM alert_horizon_outcomes WHERE case_id='sample'"
                )
            )
        return err, grades

    return invoke


@pytest.mark.parametrize("pending", [None, "bad"], ids=["active-only", "also-pending"])
@pytest.mark.parametrize(
    "day,hour,minute",
    [(22, 15, 46), (22, 16, 30), (23, 5, 0), (23, 10, 0), (23, 15, 59), (23, 16, 1)],
)
def test_active_impossible_minute_publishes(
    advisory_tick: Any, pending: str | None, day: int, hour: int, minute: int
) -> None:
    when = datetime(2025, 12, day, hour + 5, minute, 8, tzinfo=UTC)
    err, grades = advisory_tick(when, active="bad", pending=pending)
    assert ('"active_ohlc_rejected": {"AAA": 1}' in err) == (
        when < _BAD_OPEN + timedelta(days=1, minutes=15)
    )
    assert "5m" not in grades
    if pending and when > _BAD_OPEN + 15 * MINUTE:
        assert grades["15m"] == "GRADED"


@pytest.mark.parametrize(
    ("active", "pending", "graded"),
    [
        ("omit", "bad", False),
        ("bad", "omit", False),
        ("good", "bad", True),
        ("bad", "good", True),
        ("omit", "corrected", True),
    ],
)
def test_rejected_minute_handover(
    advisory_tick: Any, active: str, pending: str, graded: bool
) -> None:
    err, grades = advisory_tick(
        _BAD_OPEN + timedelta(minutes=12, seconds=8), active=active, pending=pending
    )
    assert grades["15m"] == "GRADED"
    if graded:
        assert grades["5m"] == "GRADED"
    else:
        assert "5m" not in grades
    assert ("pending_ohlc_rejected" in err) == (pending == "bad")


def test_active_rejection_only_excludes_grading_bar(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(daemon, "resolve_alpaca_env_creds", lambda *_: ("fake", "fake"))
    rejected: set[tuple[str, datetime]] = set()
    frame, bars = daemon.fetch_alpaca_sip_bars(
        _SYMBOLS,
        now_utc=_BAD_OPEN + MINUTE,
        bars_client_factory=lambda *_: _MinuteClient("bad", "omit"),
        rejected_closes=rejected,
    )
    row = frame.filter(symbol="AAA", bar_ts_utc=_BAD_OPEN).row(0, named=True)
    assert row["high"] < row["close"] == 100.45
    assert rejected == {("AAA", _BAD_OPEN + MINUTE)}
    assert {b.symbol for b in bars if b.bar_ts_utc == _BAD_OPEN} == set(_SYMBOLS) - {"AAA"}
    assert len(bars) == frame.height - 1


@pytest.mark.parametrize("missing", ["o", "h", "l"])
def test_active_ranking_still_requires_ohl(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    monkeypatch.setattr(daemon, "resolve_alpaca_env_creds", lambda *_: ("fake", "fake"))
    with pytest.raises(daemon.AlpacaSipBarsError, match=f"invalid {missing}"):
        daemon.fetch_alpaca_sip_bars(
            _SYMBOLS,
            now_utc=_BAD_OPEN + MINUTE,
            bars_client_factory=lambda *_: _MinuteClient(missing, "omit"),
        )


@pytest.mark.parametrize("clamped", [False, True], ids=["floor", "half-day"])
def test_rejected_minute_matches_effective_target(tmp_path: Path, clamped: bool) -> None:
    start = T - MINUTE if clamped else T - timedelta(minutes=30, seconds=30)
    target = T + MINUTE if clamped else start + 5 * MINUTE
    # An observation within the grader's 60-second tolerance would be accepted
    # if the ledger missed either the calendar clamp or the minute boundary.
    fallback = target - timedelta(seconds=45)
    alert = _alert(start)
    ledger = daemon.AppendOnlyAlertLedger(tmp_path / "pending.db")
    ledger.append_alerts(
        records=[(alert, {})],
        mode="prewall_pit",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=start,
    )
    outcomes, _ = grade_sip_forward_outcomes([alert], [_bar(fallback)], mode="prewall_pit")
    assert outcomes[0].fwd_5m_bar_ts_utc == fallback
    ledger.record_graded_outcomes_detailed(
        outcomes,
        graded_at_utc=target + MINUTE,
        rejected_closes={("AAA", target.replace(second=0, microsecond=0))},
    )
    assert ledger.summarize_committed_outcomes(mode="prewall_pit").horizon_5m.n_graded == 0


def test_stored_detail_omits_rejected_minute_returns(tmp_path: Path) -> None:
    start = T - 90 * MINUTE
    db = tmp_path / "detail.db"
    ledger = daemon.AppendOnlyAlertLedger(db)
    alert = _alert(start, entry_spread_bps=Decimal(6), cost_bps_per_side=Decimal(1))
    ledger.append_alerts(
        records=[(alert, {})],
        mode="prewall_pit",
        feed="alpaca_sip",
        scan_code_digest="a" * 64,
        emitted_at_utc=start,
    )
    bars = [_bar(start + i * MINUTE, spread_bps=Decimal(4)) for i in (1, 4, 15, 59, 90)]
    outcomes, _ = grade_sip_forward_outcomes([alert], bars, mode="prewall_pit")
    rejected = {("AAA", start + i * MINUTE) for i in (5, 60, 91)}
    ledger.record_graded_outcomes_detailed(
        outcomes, graded_at_utc=T + MINUTE, rejected_closes=rejected
    )
    with closing(sqlite3.connect(db)) as con:
        doc = json.loads(con.execute("SELECT outcome_json FROM alert_grading_queue").fetchone()[0])
    detail = doc["sip_forward_outcome"]
    assert list(doc["horizons"]) == ["15m"]
    for key in ("5m", "60m", "eod"):
        for field in (f"fwd_{key}_bps", f"net_{key}_bps", f"fwd_{key}_bar_ts_utc"):
            assert getattr(outcomes[0], field) is not None
            assert detail[field] is None
    assert detail["horizon_shortfall"] == ["+5m", "+60m"]
    assert detail["eod_shortfall"] is True
    assert Decimal(detail["fwd_15m_bps"]) == 0 and Decimal(detail["net_15m_bps"]) == -7
