"""Synthetic one-minute SIP observations. No providers or workstation state."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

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
        datetime(2025, 7, 4, 15, tzinfo=UTC),
        datetime(2025, 7, 2, 0, tzinfo=UTC),
        datetime(2025, 7, 2, 13, 29, tzinfo=UTC),
        T + MINUTE,
    ],
    ids=["holiday", "2000-new-york", "before-open", "at-close"],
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

    def row() -> dict[str, Any]:
        response = client.get("/tier0/sip-alert-grades")
        assert response.status_code == 200
        data = response.json()
        assert "Gross (bps)" in {col["headerName"] for col in data["columnDefs"]}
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
    assert pending["gross_bps"] == pending["net_bps"] == "unavailable"
    outcomes, _ = grade_sip_forward_outcomes([alert], [_bar(T + MINUTE)], mode="prewall_pit")
    assert ledger.record_graded_outcomes(outcomes, graded_at_utc=T + MINUTE) == 1
    graded = row()
    assert graded["status"] == "bar-close grade, not yet checked, not E56"
    assert Decimal(graded["gross_bps"]) == 0 and graded["net_bps"] == "unavailable"
    with closing(sqlite3.connect(db)) as con, con:
        for field, alternate in [
            ("side", "SHORT"),
            ("symbol", "BBB"),
            ("entry_price", "99"),
            ("right_censored", 1),
            ("alert_ts_utc", (T - MINUTE).isoformat()),
        ]:
            con.execute(f"UPDATE alert_grading_queue SET {field}=?", (alternate,))  # noqa: S608
            con.commit()
            assert row()["status"] == "unavailable (inconsistent ledger)"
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
